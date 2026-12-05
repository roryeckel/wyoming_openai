"""Streaming sample-peak limiter for the framed PCM of one TTS response."""

import math
import struct
from collections import deque
from collections.abc import Iterator

DEFAULT_TTS_PEAK_LIMIT_DBFS = -1.0
_LOOKAHEAD_MS = 5
_RELEASE_MS = 50
_MAX_LOOKAHEAD_BYTES = 16 * 1024


class PcmPeakLimiter:
    """Apply fixed gain with a channel-linked peak ceiling, without buffering the response."""

    def __init__(self, rate: int, width: int, channels: int, gain_db: float, limit_dbfs: float) -> None:
        self._channels = channels
        self._frame_size = width * channels
        sample_code = {1: "B", 2: "h", 4: "i"}.get(width)
        self._codec = struct.Struct(f"<{channels}{sample_code}") if sample_code else None
        self._bias = 128 if width == 1 else 0  # WAV PCM is unsigned at 8 bits, signed at wider widths
        full_scale = 1 << (8 * width - 1)
        self._ceiling = min(full_scale - 1, int(full_scale * 10 ** (limit_dbfs / 20)))
        self._gain = 10 ** (gain_db / 20)
        self._release = -math.expm1(-1000 / (_RELEASE_MS * rate))
        # Cap bytes as well as time: a WAV header can claim any sample rate and channel count.
        self.lookahead_frames = min(rate * _LOOKAHEAD_MS // 1000, _MAX_LOOKAHEAD_BYTES // self._frame_size)
        self._window = self.lookahead_frames + 1
        self._index = -1
        self._frames: deque[tuple[tuple[int, ...], float]] = deque()
        self._minima: deque[tuple[int, float]] = deque()
        self._smoothing: deque[float] = deque()
        self._sum = 0.0
        self._applied: float | None = None

    def feed(self, pcm: bytes) -> bytes:
        """Take complete PCM frames, returning all but the small amount still needed for lookahead."""
        output = bytearray()
        for frame in self._decode(pcm):
            peak = abs(frame[0]) if self._channels == 1 else max(map(abs, frame))
            allowed = min(self._gain, self._ceiling / peak) if peak else self._gain
            self._frames.append((frame, allowed))
            self._advance(allowed)
            if len(self._frames) > self.lookahead_frames:
                self._emit_frame(output)
        return bytes(output)

    def finish(self) -> bytes:
        """Use virtual silence as lookahead to emit held frames, without adding any samples."""
        output = bytearray()
        while self._frames:
            self._advance(self._gain)
            if self._index >= self.lookahead_frames:
                self._emit_frame(output)
        return bytes(output)

    def _advance(self, allowed: float) -> None:
        """Maintain the minimum gain of the current window and a moving mean of those minima."""
        self._index += 1
        minima = self._minima
        if minima and minima[0][0] <= self._index - self._window:
            minima.popleft()
        while minima and minima[-1][1] >= allowed:
            minima.pop()
        minima.append((self._index, allowed))

        minimum = minima[0][1]
        self._smoothing.append(minimum)
        self._sum += minimum
        if len(self._smoothing) > self._window:
            self._sum -= self._smoothing.popleft()

    def _emit_frame(self, output: bytearray) -> None:
        frame, allowed = self._frames.popleft()
        # All the windows in the mean include this frame. Smoothing anticipates peaks without allowing a
        # louder output, and the exponential release recovers more slowly than the lookahead attack.
        # Keep the individual bound too, to guard against floating-point drift in the rolling sum.
        target = max(0.0, min(allowed, self._sum / self._window))
        applied = self._applied
        if applied is not None and target > applied:
            target = applied + (target - applied) * self._release
        self._applied = target

        if self._codec is not None:
            if self._channels == 1:
                output.extend(self._codec.pack(round(frame[0] * target) + self._bias))
            else:
                output.extend(self._codec.pack(*(round(sample * target) + self._bias for sample in frame)))
        else:
            for sample in frame:
                output.extend(round(sample * target).to_bytes(3, "little", signed=True))

    def _decode(self, pcm: bytes) -> Iterator[tuple[int, ...]]:
        if self._codec is not None:
            frames = self._codec.iter_unpack(pcm)
            if self._bias:
                return (tuple(sample - self._bias for sample in frame) for frame in frames)
            return frames
        return (
            tuple(
                int.from_bytes(pcm[i : i + 3], "little", signed=True) for i in range(start, start + self._frame_size, 3)
            )
            for start in range(0, len(pcm), self._frame_size)
        )
