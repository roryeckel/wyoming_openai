import math
import random
import struct

import pytest

from wyoming_openai.tts_gain import PcmPeakLimiter


@pytest.mark.parametrize("gain_db", [-6, 6])
def test_unlimited_signal_gets_requested_gain(gain_db):
    pcm = struct.pack("<hhh", -1234, 0, 2345)
    limiter = PcmPeakLimiter(24000, 2, 1, gain_db, -1)
    assert limiter.feed(pcm) == b""  # even a response shorter than the lookahead plays in full
    assert struct.unpack("<hhh", limiter.finish()) == tuple(
        round(sample * 10 ** (gain_db / 20)) for sample in (-1234, 0, 2345)
    )
    assert limiter.finish() == b""


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_ceiling_is_linked_across_channels_and_preserves_pcm_format(width):
    full_scale = 1 << (width * 8 - 1)
    bias = full_scale if width == 1 else 0

    def encode(samples):
        return b"".join((sample + bias).to_bytes(width, "little", signed=width > 1) for sample in samples)

    pcm = encode((-full_scale, full_scale // 2, full_scale - 1, 0))
    limiter = PcmPeakLimiter(24000, width, 2, 8, -1)
    ceiling = int(full_scale * 10 ** (-1 / 20))
    assert limiter.feed(pcm) + limiter.finish() == encode(
        (-ceiling, round(ceiling / 2), round(ceiling * (full_scale - 1) / full_scale), 0)
    )


def test_limiter_anticipates_a_peak_and_releases_gradually():
    rate = 24000
    quiet, peak = 4000, 30000
    samples = [quiet] * 300 + [peak] + [quiet] * 2400
    limiter = PcmPeakLimiter(rate, 2, 1, 8, -1)
    pcm = struct.pack(f"<{len(samples)}h", *samples)
    result = [sample for (sample,) in struct.iter_unpack("<h", limiter.feed(pcm) + limiter.finish())]
    ceiling = int(32768 * 10 ** (-1 / 20))
    assert limiter.lookahead_frames == rate * 5 // 1000
    assert result[0] == round(quiet * 10 ** (8 / 20))
    assert result[181] > result[240] > result[299]  # attenuation starts before the peak
    assert result[300] == ceiling
    assert result[301] < result[900] < result[-1] < result[0]


def test_output_does_not_depend_on_feed_boundaries():
    rng = random.Random(150)
    pcm = struct.pack("<6401h", *(rng.randrange(-32768, 32768) for _ in range(6401)))

    whole = PcmPeakLimiter(44100, 2, 1, 8, -1)
    expected = whole.feed(pcm) + whole.finish()
    chunked = PcmPeakLimiter(44100, 2, 1, 8, -1)
    outputs = [chunked.feed(pcm[i : i + 74]) for i in range(0, len(pcm), 74)]
    assert len(b"".join(outputs)) == len(pcm) - 2 * chunked.lookahead_frames
    assert b"".join(outputs) + chunked.finish() == expected
    assert max(abs(sample) for (sample,) in struct.iter_unpack("<h", expected)) <= math.floor(32768 * 10 ** (-1 / 20))
