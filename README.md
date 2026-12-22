# Wyoming OpenAI

OpenAI-Compatible Proxy Middleware for the Wyoming Protocol

[![License](https://img.shields.io/github/license/roryeckel/wyoming_openai.svg)](https://github.com/roryeckel/wyoming_openai/blob/main/LICENSE) [![Python version](https://img.shields.io/pypi/pyversions/wyoming-openai.svg)](https://pypi.org/project/wyoming-openai/) [![GitHub issues](https://img.shields.io/github/issues/roryeckel/wyoming_openai.svg)](https://github.com/roryeckel/wyoming_openai/issues) [![Docker](https://img.shields.io/github/v/release/roryeckel/wyoming_openai?label=ghcr.io&logo=docker&logoColor=white&color=2496ED)](https://github.com/roryeckel/wyoming_openai/pkgs/container/wyoming_openai) [![PyPI version](https://badge.fury.io/py/wyoming-openai.svg)](https://pypi.org/project/wyoming-openai/)

**Author:** Rory Eckel

Note: This project is not affiliated with OpenAI or the Wyoming project.

## Overview

This project introduces a [Wyoming](https://github.com/OHF-Voice/wyoming) server that connects to OpenAI-compatible endpoints of your choice. Like a proxy, it enables Wyoming clients such as the [Home Assistant Wyoming Integration](https://www.home-assistant.io/integrations/wyoming/) to use the transcription (Automatic Speech Recognition - ASR) and text-to-speech synthesis (TTS) capabilities of various OpenAI-compatible projects. By acting as a bridge between the Wyoming protocol and OpenAI, you can consolidate the resource usage on your server and extend the capabilities of Home Assistant. The proxy now provides incremental TTS streaming compatibility by intelligently chunking text at sentence boundaries with [yasbd](https://github.com/speedyk-005/yasbd-lib) for responsive audio delivery. When streaming is enabled, Wyoming OpenAI prefetches several OpenAI synthesis requests in parallel while playing the audio sequentially, keeping latency low without breaking event order.

## Featured Models

This project features a variety of examples for using cutting-edge models in both Speech-to-Text (STT) and Text-to-Speech (TTS) scenarios:

- **`gpt-transcribe`**: OpenAI's recommended model for accurate transcription of recorded speech, with optional response streaming.
- **`gpt-live-transcribe`**: OpenAI's recommended low-latency model for Realtime transcription sessions with live transcript deltas.
- **`gpt-4o-mini-tts`**: A compact and efficient text-to-speech model from OpenAI, perfect for responsive vocalization.
- **`gpt-realtime-2.1-mini`**: OpenAI's stated replacement for its text-to-speech models, used here for [speech synthesis over the Realtime API](#openai-model-deprecations).
- **`voxtral-mini-latest`**: Mistral AI's multilingual Voxtral ASR, built for long-form audio (32k token context) and tested on up to ~30 minutes per file, available via [Mistral AI](#5-deploying-with-mistral-ai-voxtral) or self-hosted open weights.
- **`Qwen3-ASR`**: The Qwen team's open-weights speech recognition built on a Qwen3 language model, for 30 languages and 22 Chinese dialects, available for local deployment via [vLLM](#8-deploying-qwen3-asr-with-vllm).
- **`kokoro`**: A high-quality, open-source text-to-speech model, available for local deployment via [Speaches](#2-deploying-with-speaches-local-service) and [Kokoro-FastAPI](#4-deploying-with-kokoro-fastapi-and-speaches-local-services).
- **`piper`**: Fast, local neural text-to-speech system with multiple high-quality voices, available for local deployment via [LocalAI](#3-deploying-with-localai-local-service).
- **`whisper`**: The original renowned open-source transcription model from OpenAI, widely used for its accuracy and versatility.
- **`Chatterbox TTS`**: Self-hosted neural speech synthesis with voice cloning, easily deployable via included Docker Compose. See [Chatterbox TTS deployment guide](#6-deploying-with-chatterbox-tts) for details.
- **`orpheus`**: Canopy Labs' open-source LLM-based TTS built on Llama 3B, trained on 100,000+ hours of English speech with human-like intonation and emotion control via tags like `[cheerful]` or `[whisper]`, available via [Groq](#7-deploying-with-groq) for ultra-fast inference.

## Objectives

1. **Wyoming Server, OpenAI-compatible Client**: Function as an intermediary between the Wyoming protocol and OpenAI's ASR and TTS services.
2. **Service Consolidation**: Allow users of various programs to run inference on a single server without needing separate instances for each service.
Example: Sharing TTS/STT services between [Open WebUI](#open-webui) and [Home Assistant](#usage-in-home-assistant).
3. **Asynchronous Processing**: Enable efficient handling of multiple requests by supporting asynchronous processing of audio streams.
4. **Streaming Compatibility**: Bridge Wyoming's streaming TTS protocol with OpenAI-compatible APIs through intelligent sentence boundary chunking powered by [yasbd](https://github.com/speedyk-005/yasbd-lib), enabling responsive incremental audio delivery even when the underlying API doesn't support streaming text input. Concurrent pipelining (default limit of three in-flight requests) keeps playback smooth while ensuring events remain ordered.
5. **Simple Setup with Docker**: Provide a straightforward deployment process using [Docker and Docker Compose](#docker-recommended) for OpenAI and various popular open source projects.

## Terminology

- **TTS (Text-to-Speech)**: The process of converting text into audible speech output.
- **ASR (Automatic Speech Recognition) / STT (Speech-to-Text)**: Technologies that convert spoken language into written text. ASR and STT are often used interchangeably to describe this function.

## Installation (Local Development)

### Prerequisites

- Tested with Python 3.12 and 3.13
- Optional: OpenAI API key(s) if using proprietary models

### Instructions

1. **Clone the Repository**

   ```bash
   git clone https://github.com/roryeckel/wyoming_openai.git
   cd wyoming_openai
   ```

2. **Create a Virtual Environment** (optional but recommended)

   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install as a Development Package**

    ```bash
    pip install -e .
    ```
    Assuming you have activated a virtual environment, the wyoming_openai package will be installed into it. This will build and install the package in editable mode, allowing you to make changes to the code without needing to reinstall it each time.

    Or, if you prefer to install it as a regular (production) package:

    ```bash
    pip install .
    ```

    This is more suitable for a global installation.

4. **Configure Environment Variables or Command Line Arguments**

### Note on Symlinks

This repository uses symbolic links to keep AI agent configuration files tool-agnostic:

- `CLAUDE.md` → `AGENTS.md`
- `.claude/skills` → `.agents/skills`

On **Linux and macOS**, symlinks work out of the box. On **Windows**, git may check out symlinks as plain text files containing the target path instead of actual symlinks. If this happens, the AI agent configuration files will not function correctly.

To enable symlink support on Windows:

1. Enable **Developer Mode** in Windows Settings (Settings → System → For developers)
2. Either clone with symlinks enabled:
   ```bash
   git clone -c core.symlinks=true https://github.com/roryeckel/wyoming_openai.git
   ```
   Or, if you've already cloned, enable symlinks and re-checkout:
   ```bash
   git config core.symlinks true
   git checkout -- .
   ```
   > **Warning:** `git checkout -- .` will reset all working tree files — commit or stash any uncommitted changes first.

You can verify symlinks are working by checking that `CLAUDE.md` contains the full project instructions rather than just the text `AGENTS.md`.

## Installation from PyPI [![Publish to PyPI](https://github.com/roryeckel/wyoming_openai/actions/workflows/publish-to-pypi.yml/badge.svg)](https://github.com/roryeckel/wyoming_openai/actions/workflows/publish-to-pypi.yml)

Since v0.3.2, `wyoming-openai` is now available on [PyPI](https://pypi.org/project/wyoming-openai/). To install the latest release, run:

```bash
pip install wyoming-openai
```

This is useful for local deployment when you don't want to clone the repository or if you want to use the library components in your own projects.

To upgrade to the latest version, run:

```bash
pip install --upgrade wyoming-openai
```

## Command Line Arguments

The proxy server can be configured using several command line arguments to tailor its behavior to your specific needs.

### Example Usage

Assuming you have installed the package in your current environment, you can run the server with the following command:

```bash
python -m wyoming_openai \
  --uri tcp://0.0.0.0:10300 \
  --log-level INFO \
  --log-file /tmp/logs/wyoming_openai.log \
  --languages en \
  --stt-openai-key YOUR_STT_API_KEY_HERE \
  --stt-openai-url https://api.openai.com/v1 \
  --stt-streaming-models gpt-transcribe \
  --stt-realtime-models gpt-live-transcribe gpt-realtime-whisper \
  --stt-backend OPENAI \
  --tts-openai-key YOUR_TTS_API_KEY_HERE \
  --tts-openai-url https://api.openai.com/v1 \
  --tts-realtime-models gpt-realtime-2.1-mini \
  --tts-streaming-models gpt-realtime-2.1-mini \
  --tts-voices alloy ash coral echo sage shimmer \
  --tts-backend OPENAI \
  --tts-speed 1.0
```

## Configuration Options

In addition to using command-line arguments, you can configure the Wyoming OpenAI proxy server via environment variables. This is especially useful for containerized deployments.

### Table of Environment & Command Line Options

| **Command Line Argument**               | **Environment Variable**                   | **Default Value**                           | **Description**                                                      |
|-----------------------------------------|--------------------------------------------|-----------------------------------------------|----------------------------------------------------------------------|
| `--uri`                                 | `WYOMING_URI`                              | tcp://0.0.0.0:10300                           | The URI for the Wyoming server to bind to.                           |
| `--log-level`                           | `WYOMING_LOG_LEVEL`                        | INFO                                          | Sets the logging level (e.g., INFO, DEBUG). API keys and other credentials are censored on a best-effort basis, so check a DEBUG log before sharing it. A key that is an ordinary word is censored wherever that word is, so use a distinctive one. |
| `--log-file`                            | `WYOMING_LOG_FILE`                         | None                                          | Optional file path to additionally log to, in addition to stdout/stderr. Parent directories are created automatically if missing. The file is rotated once it reaches `--log-max-bytes`. |
| `--log-max-bytes`                       | `WYOMING_LOG_MAX_BYTES`                    | 10485760 (10 MiB)                             | Maximum size in bytes of the current log file before it is rotated. `0` disables rotation. Without a `--log-file` this setting has no effect. |
| `--log-backup-count`                    | `WYOMING_LOG_BACKUP_COUNT`                 | 5                                             | Number of rotated log files to keep (`.1` through the configured count). Older files are deleted, including leftovers from a previously larger count when the server starts. Without a `--log-file`, or with rotation disabled, this setting has no effect. |
| `--languages`                           | `WYOMING_LANGUAGES`                        | en                                            | Space-separated list of supported languages to advertise.            |
| `--stt-openai-key`                      | `STT_OPENAI_KEY`                           | None                                          | Optional API key for OpenAI-compatible speech-to-text services. Whitespace around it is ignored, and a line break in it is refused. |
| `--stt-openai-url`                      | `STT_OPENAI_URL`                           | https://api.openai.com/v1                     | The base URL for the OpenAI-compatible speech-to-text API. A user name, password, query or fragment in it is left out of the log and of what Wyoming clients are sent. Percent-encode special characters in a user name or password, and an `@` in the path. |
| `--stt-models`                          | `STT_MODELS`                               | None (this, `STT_STREAMING_MODELS` or `STT_REALTIME_MODELS` is required for STT) | Space-separated list of models to use for the STT service. Example: `gpt-transcribe` |
| `--stt-streaming-models`                | `STT_STREAMING_MODELS`                     | None                                          | Space-separated list of STT models that support streaming (e.g. `gpt-transcribe`). Only these models will use streaming mode. |
| `--stt-realtime-models`                 | `STT_REALTIME_MODELS`                      | None                                          | Space-separated list of STT models that use OpenAI Realtime transcription sessions (e.g. `gpt-live-transcribe gpt-realtime-whisper`). These models stream audio over `/v1/realtime` and emit Wyoming `TranscriptChunk` snapshots before the final transcript. Not commonly supported by community projects. |
| `--stt-backend`                         | `STT_BACKEND`                              | None (autodetected)                           | Enable unofficial API feature sets.          |
| `--stt-temperature`                     | `STT_TEMPERATURE`                          | None (autodetected)                           | Sampling temperature for speech-to-text (ranges from 0.0 to 1.0)               |
| `--stt-prompt`                          | `STT_PROMPT`                               | None                                          | Optional prompt for STT requests (Text to guide the model's style).   |
| `--stt-extra-body`                      | `STT_EXTRA_BODY`                           | None                                          | JSON object merged into the `/v1/audio/transcriptions` request body via `extra_body` for backend-specific fields. `response_format` must remain `json`, and `stream` may override the model-derived default when set to `true` or `false`. Not applied to `STT_REALTIME_MODELS`. |
| `--stt-realtime-extra-body`             | `STT_REALTIME_EXTRA_BODY`                  | None                                          | JSON object merged into the transcription settings (`session.audio.input.transcription`) of `STT_REALTIME_MODELS` sessions, for example `{"keywords": ["Wyoming"]}`. Unlike `TTS_REALTIME_EXTRA_BODY` it is not merged into the session itself, so session settings such as `noise_reduction` cannot be set. Sent for every Realtime model, so only set fields all of them accept. A `null` value drops a field the proxy would otherwise send, for example `{"prompt": null}`. `model` cannot be set; use `STT_REALTIME_MODELS`. |
| `--stt-prompt-max-chars`                | `STT_PROMPT_MAX_CHARS`                     | None                                          | Characters that the names sent with `transcribe` and read from Home Assistant may bring the STT prompt to, for any model. Names that do not fit are left out; `STT_PROMPT` is always kept whole. `0` sends every name. Not with `STT_PROMPT_MAX_WHISPER_TOKENS`: setting both stops the proxy at startup. With neither, no names are added, and a warning says so when names are turned on (see [Biasing Speech Recognition toward Names](#biasing-speech-recognition-toward-names)). |
| `--stt-prompt-max-whisper-tokens`       | `STT_PROMPT_MAX_WHISPER_TOKENS`            | None                                          | The same limit for a multilingual Whisper model, in the tokens it makes of the prompt, counted exactly with Whisper's own vocabulary. Whisper keeps at most 223 prompt tokens and drops the start of a longer prompt, so `200` leaves a margin; more than 223 logs a warning when names are on. `0` sends every name. Not with `STT_PROMPT_MAX_CHARS`. For any other model, the English-only Whisper ones (`.en`) included, the count is not that model's own. |
| `--stt-client-names`                    | `STT_CLIENT_NAMES`                         | false                                         | Add the `transcript_names`, then `transcript_terms`, a Wyoming client sends with `transcribe` to the STT prompt (see [Biasing Speech Recognition toward Names](#biasing-speech-recognition-toward-names)). Only for names a client sends: Home Assistant names need no `STT_CLIENT_NAMES` setting, just `STT_HASS_TOKEN`, `STT_HASS_URL` and one of the prompt limits. Off by default, so a client cannot change the prompt sent to a backend that takes none. |
| `--stt-hass-token`                      | `STT_HASS_TOKEN`                           | None                                          | Long-lived access token of a Home Assistant administrator. With `STT_HASS_URL`, the names Home Assistant exposes to Assist are added to the STT prompt (see [Biasing Speech Recognition toward Names](#biasing-speech-recognition-toward-names)). |
| `--stt-hass-url`                        | `STT_HASS_URL`                             | None                                          | Home Assistant URL, such as `http://homeassistant.local:8123`. The names are read over its websocket API (`/api/websocket`). Needed with `STT_HASS_TOKEN`: with only one of the two, the proxy logs a warning and reads no names. Percent-encode special characters in a user name or password, and an `@` after the host. |
| `--stt-concurrent-requests`             | `STT_CONCURRENT_REQUESTS`                  | 3                                             | Maximum number of STT requests in flight at once across all Wyoming connections, for a backend that can only transcribe so much in parallel (such as one GPU). Further requests wait for a free slot. Must be a whole number of at least 0; `0` means no limit. See [Concurrency Limits](#concurrency-limits). |
| `--tts-openai-key`                      | `TTS_OPENAI_KEY`                           | None                                          | Optional API key for OpenAI-compatible text-to-speech services. Whitespace around it is ignored, and a line break in it is refused. |
| `--tts-openai-url`                      | `TTS_OPENAI_URL`                           | https://api.openai.com/v1                     | The base URL for the OpenAI-compatible text-to-speech API. A user name, password, query or fragment in it is left out of the log and of what Wyoming clients are sent. Percent-encode special characters in a user name or password, and an `@` in the path. |
| `--tts-models`                          | `TTS_MODELS`                               | None (this, `TTS_STREAMING_MODELS` or `TTS_REALTIME_MODELS` is required for TTS) | Space-separated list of models to use for the TTS service. Example: `gpt-4o-mini-tts` |
| `--tts-voices`                          | `TTS_VOICES`                               | Empty (autodetected)                          | Space-separated list of voices for TTS.        |
| `--tts-voice-labels`                    | `TTS_VOICE_LABELS`                         | None                                          | JSON object mapping a voice name to the display name shown by Wyoming clients such as Home Assistant, e.g. `{"af_heart": "Heart"}`. Only the displayed name changes (see below). |
| `--tts-backend`                         | `TTS_BACKEND`                              | None (autodetected)                           | Enable unofficial API feature sets.          |
| `--tts-speed`                           | `TTS_SPEED`                                | None (autodetected)                           | Speed of the TTS output (ranges from 0.25 to 4.0; capped at 1.5 for `TTS_REALTIME_MODELS`). |
| `--tts-instructions`                    | `TTS_INSTRUCTIONS`                         | None                                          | Optional instructions for TTS requests (Control the voice).    |
| `--tts-gain-db`                         | `TTS_GAIN_DB`                              | 0                                             | Output gain for TTS, from the speech API and Realtime alike, from -60 to +60 dB. Zero bypasses processing. |
| `--tts-peak-limit-dbfs`                 | `TTS_PEAK_LIMIT_DBFS`                      | -1                                            | Maximum digital sample peak with nonzero `TTS_GAIN_DB`, from -60 to 0 dBFS. The default is 1 dB below clipping. |
| `--tts-extra-body`                      | `TTS_EXTRA_BODY`                           | None                                          | JSON object merged into the TTS request body via `extra_body` for backend-specific fields. Audio settings such as `response_format`, `speed`, and `instructions` may override top-level values, but `stream` and `stream_format` are rejected. |
| `--tts-streaming-models`                | `TTS_STREAMING_MODELS`                     | None                                          | Space-separated list of TTS models to enable incremental streaming via [yasbd](https://github.com/speedyk-005/yasbd-lib) sentence chunking that powers the TTS streaming pipeline (e.g. `gpt-4o-mini-tts`) with up to three concurrent synthesis requests across all connections by default (see `TTS_CONCURRENT_REQUESTS`). |
| `--tts-realtime-models`                 | `TTS_REALTIME_MODELS`                      | None                                          | Space-separated list of TTS models that synthesize over OpenAI's `/v1/realtime` API instead of `/v1/audio/speech` (e.g. `gpt-realtime-2.1-mini`). These are added to the TTS models and can also be listed in `TTS_STREAMING_MODELS`. Experimental; see [OpenAI Model Deprecations](#openai-model-deprecations). |
| `--tts-realtime-extra-body`             | `TTS_REALTIME_EXTRA_BODY`                  | None                                          | JSON object merged into the Realtime session of `TTS_REALTIME_MODELS`, for example `{"reasoning": {"effort": "low"}}`. `TTS_EXTRA_BODY` is not applied to Realtime models. `audio.output.format` must remain 24 kHz `audio/pcm`, and `audio.output.voice`, a top-level `voice` or `speed`, `model` and `instructions` cannot be set (use `TTS_INSTRUCTIONS` for the delivery style). |
| `--tts-streaming-min-words`             | `TTS_STREAMING_MIN_WORDS`                  | None                                          | Minimum words per text chunk for incremental TTS streaming (optional). |
| `--tts-streaming-max-chars`             | `TTS_STREAMING_MAX_CHARS`                  | None                                          | Maximum characters per text chunk for incremental TTS streaming (optional). |
| `--tts-concurrent-requests`             | `TTS_CONCURRENT_REQUESTS`                  | 3                                             | Maximum number of TTS requests in flight at once across all Wyoming connections; a streaming synthesis sends one request per text chunk, usually a sentence. Lower it for a backend that cannot serve parallel requests, raise it for one that can. Must be a whole number of at least 0; `0` means no limit. See [Concurrency Limits](#concurrency-limits). |

`STT_STREAMING_MODELS` and `STT_REALTIME_MODELS` select different STT transports. `STT_STREAMING_MODELS` still uses `/v1/audio/transcriptions` with response streaming after Wyoming `AudioStop`. `STT_REALTIME_MODELS` opens a `/v1/realtime` transcription session, sends 24 kHz mono PCM16 audio chunks as Wyoming audio arrives, commits on Wyoming `AudioStop`, and emits `TranscriptChunk` snapshots plus a final `Transcript`. Audio at another sample rate is resampled to 24 kHz continuously across chunks, so chunk boundaries do not change its timing; rates below 8 kHz are rejected. `audio-start` rate must be a whole number from 1 to 384000 Hz, channels a whole number from 1 to 65535, and width 1-4 bytes; anything else is rejected with an error event. Partial PCM frames at Wyoming chunk boundaries are buffered until the next chunk; an incomplete final frame is discarded when the session closes.

**Wyoming 1.11 streaming compatibility:** On both STT transports, each `TranscriptChunk.text` contains the entire transcript so far, replacing the previous chunk rather than appending to it. For example, backend deltas `"Hello"` and `" world"` produce Wyoming chunks `"Hello"` and `"Hello world"`. The final `Transcript` is authoritative and may correct earlier text. A backend that reports no text in its final event does not erase what it streamed: Speaches answers a streamed `/v1/audio/transcriptions` request with its deltas and an empty `transcript.text.done`, so the last chunk stands as the final transcript, as it did before this release. Custom clients using the pre-1.11 append semantics must be updated; there is no automatic negotiation of chunk semantics. Clients that only consume the final `Transcript`, including Home Assistant's current Wyoming STT integration, continue to work.

TTS requests can supply a voice name and text language together in `synthesize` and `synthesize-start`. Since wyoming 1.11 the language of a request that names a voice is no longer dropped, so it must be one the voice advertises, which every voice takes from `WYOMING_LANGUAGES`; otherwise the request fails. List every language your clients send in `WYOMING_LANGUAGES`. A regional tag matches its bare language either way (`en-US` and `en`), but two regions do not match each other (`en-GB` and `en-US`), and a tag with a script (`sr-Latn`) only matches itself. A `transcribe` language is matched against `WYOMING_LANGUAGES` the same way. The language also selects the sentence segmentation. A language-only request uses a voice of the selected program, or of the first program with voices when no program was selected, that supports the language, preferring the speech API over Realtime; if none does, the request fails. The proxy does not translate Wyoming `language` or `speaker` into backend-specific TTS request parameters.

Wyoming clients normally send `transcribe` before `audio-start`, as Home Assistant does, but it is optional. A stream without one uses the model of the last accepted `transcribe` on the connection, as long as the program chosen with `select-program` offers it, and otherwise the default model: the first model of that program, or of the first program. The transport (`/v1/audio/transcriptions` or `/v1/realtime`) is chosen at `audio-start` and kept until `audio-stop`. An `audio-start` before the previous stream's `audio-stop` abandons that stream, and so does a `transcribe` that is refused during it: the stream is not transcribed, a warning is logged, and a Realtime stream's transcript is closed with `transcript-stop` but no `transcript`. A refused `transcribe` also sends an `error` event and closes the connection, as it does outside a stream. Home Assistant 2026.8.2 to 2026.9, which upload all audio before reading, may hit the closed connection before reading that `error`; they report the failure either way. A `transcribe` that arrives during a `/v1/audio/transcriptions` recording can still change its model and language to another model of that transport, since the audio is only sent at `audio-stop`. Whether the response is streamed follows that model, so such a `transcribe` can change it, but a `select-program` cannot. A Realtime session keeps its model and language, and a recording never moves to the other transport. Whatever a `transcribe` cannot change is logged as a warning, and the selection applies from the next audio stream.

`STT_EXTRA_BODY`, `STT_REALTIME_EXTRA_BODY`, `TTS_EXTRA_BODY` and `TTS_REALTIME_EXTRA_BODY` must be valid JSON objects when used; empty or whitespace-only environment values are ignored. An explicit `--stt-extra-body`, `--stt-realtime-extra-body`, `--tts-extra-body` or `--tts-realtime-extra-body` overrides its environment value, even if that value is invalid. A `languages` override in either STT body must be a list of language codes. In `STT_REALTIME_EXTRA_BODY` it may also be `null`, which, like a `null` `language`, sends neither field, so every Realtime model detects the language itself. `--help` does not parse these environment values. The same holds for every other option read from the environment, such as `STT_BACKEND` or `TTS_SPEED`: an invalid value is reported as a usage error when it is used, and not at all when the option is given on the command line or with `--help`. `TTS_SPEED` and `STT_TEMPERATURE` must be finite numbers. The OpenAI client merges the values into the outgoing request body rather than sending a nested `extra_body` field. Supported overlaps still need to match Wyoming's transport expectations: STT continues to require `response_format="json"`, and a boolean `stream` override will update both the request body and the client's response parser for `/v1/audio/transcriptions`. TTS can override raw-audio fields such as `response_format`, `speed`, and `instructions`, but rejects `stream` and `stream_format` because the handler expects audio bytes instead of SSE-style framing.

TTS requests use `response_format="wav"` by default, and the proxy reads the sample rate, channels, and sample width from the WAV header. When `TTS_EXTRA_BODY` sets `{"response_format": "pcm"}`, there is no header, so the proxy treats the audio as **24 kHz, mono, 16-bit signed little-endian PCM**; it cannot detect a different sample rate from raw bytes. A backend that answers a `pcm` request with a WAV file anyway is still played correctly: the proxy reads the file's header and logs a warning that the response is a WAV file although `pcm` was requested. A backend that returns its voice's native rate instead will play at the wrong speed. If your backend's voices are not 24 kHz, leave `response_format` unset to keep WAV. For Speaches voices with a different native rate, you can instead request resampling with `TTS_EXTRA_BODY='{"response_format":"pcm","sample_rate":24000}'` (or the equivalent `--tts-extra-body` JSON). `sample_rate` is a Speaches request field, not part of the OpenAI API, and the proxy does not resample audio itself.

The proxy does not transcode TTS audio, other than converting WAV files with 32- or 64-bit IEEE float samples to 16-bit PCM and applying `TTS_GAIN_DB` when it is set, and not every backend returns the format it is asked for. Some ignore `response_format` and always send their own format, which may be compressed audio such as MP3. The proxy tells what a response is from its first bytes, whichever format was requested. A WAV response the proxy cannot play fails the synthesis, and the proxy logs an error naming the problem; the Wyoming client is only told that synthesis failed. That covers a compressed WAV codec (A-law, mu-law, ADPCM, MP3 in WAV), integer samples wider than 32 bits, an RF64, BW64 or big-endian RIFX file, and a header that is malformed or ends before the audio. ID3-tagged audio such as MP3, untagged MP3 at a standard bitrate and ADTS AAC that start at a frame header, FLAC, Ogg (Opus or Vorbis), WebM, MP4 (M4A), AIFF and CAF fail the same way. A `wav` response that is none of these is played as raw 24 kHz PCM, with the warning `TTS response is not a WAV file; playing it as raw PCM`, logged once per synthesis; with `pcm` that is what was asked for, so there is no warning. Anything else the proxy does not recognize is played this way too and sounds like static, for example a text error body sent with a success status, untagged free-format MP3, or untagged MP3 or AAC with other bytes before its first frame, or that ends before its second frame's header. A backend that ignores `response_format` and returns anything other than WAV or PCM is not supported for TTS.

`TTS_VOICE_LABELS` must be a valid JSON object whose values are non-empty strings. Wyoming clients such as Home Assistant show a voice's description in their voice picker, and this proxy uses the voice name as the description by default (for example `af_heart`). A label replaces the description (for example `Heart`) of the matching voice, whether the voice comes from `TTS_VOICES` or from the backend's voice list. The voice name that clients send back, and the name sent to the backend, do not change. A label is matched against the voice name first and then against the backend's voice name: when several TTS models offer the same voice, the voices are named like `af_heart (tts-1)`, so `{"af_heart": "Heart"}` labels all of them and keeps the model suffix so they stay distinguishable (`Heart (tts-1)`, `Heart (tts-1-hd)`), while `{"af_heart (tts-1)": "Heart (fast)"}` labels only that one, exactly as written. Surrounding whitespace in voice names and labels is ignored. A label that matches no voice is logged as a warning and ignored.

For a quiet fixed-volume speaker, try `--tts-gain-db 6` (or `TTS_GAIN_DB=6`) on
the proxy. The gain is applied to the speech the proxy sends over Wyoming, from
the speech API and Realtime alike, and is not sent to the provider. The limiter
uses up to 5 ms of lookahead per response, including each streamed sentence,
without waiting for the whole response. Leave `TTS_PEAK_LIMIT_DBFS` at its
default unless you need a different ceiling. It caps the digital sample peak
sent over Wyoming, not the reconstructed true peak. Later resampling or
re-encoding can change the peak again. This is not loudness normalization and
cannot undo audio that was already clipped upstream.

The gain helps most with a backend whose speech is quiet, with room below its
peaks. OpenAI's Realtime speech can peak near full scale: one reply from
`gpt-realtime-2.1-mini` peaked at about -2 dBFS, and at +8 dB the limiter
reduced the gain for over half of that reply, so its RMS level rose about 5 dB
instead of 8.

### Concurrency Limits

`STT_CONCURRENT_REQUESTS` and `TTS_CONCURRENT_REQUESTS` limit how many requests the proxy has in flight at its backends at once. Each limit is shared by all Wyoming connections, so it protects a backend that can only do so much in parallel, such as one GPU. Both default to 3, and `0` means no limit. A request over the limit waits for a free slot, in the order the requests arrived, with no time limit. A limit set explicitly while its service is not configured is reported as unused at startup.

How long a request holds its slot:

- **`/v1/audio/transcriptions`:** from the end of the audio until the response, streamed or not, has been read. The final transcript events are written after the slot is free.
- **`STT_REALTIME_MODELS`:** from `audio-start` until the session ends. Audio that arrives while a session waits for a slot waits in the connection.
- **TTS:** a streaming synthesis sends one request per text chunk: a sentence, or several sentences when `TTS_STREAMING_MIN_WORDS` or `TTS_STREAMING_MAX_CHARS` group them. Each holds a slot while its response is read, and so does a request that is not split. A synthesis requests every chunk of the text it has so far at once, so connections speaking at the same time share the slots, and the second one can wait behind the first one's chunks. With `0`, every chunk received so far is requested at once.

For Realtime models, STT and TTS, the limit counts requests rather than websockets: the websocket of a finished request may still be closing when the next one opens.

A stuck client cannot keep a slot from the other connections:

- **A client that stops reading:** a client that does not take an event of a request holding a slot within 10 seconds fails that request. The slot is freed at once for a `/v1/audio/transcriptions` request or a synthesis. A Realtime session frees it within another 10 seconds while the audio is still arriving, with its next audio chunk or by the idle limit; once its `audio-stop` has arrived, within the 30 seconds it has to deliver its transcript.
- **A Realtime session without audio:** a session that gets no audio for 10 seconds fails. Only chunks that contain audio count, so empty chunks do not keep a session open.

The log names the cause, for example `Client did not take its transcript-chunk event within 10 seconds` or `No audio for 10 seconds; ending the Realtime transcription session`. A request still waiting or in flight when the server shuts down is cancelled. A client that has not been sent its answer yet is sent an `error` event in its place, with a short time limit, so a client that stopped reading cannot hold up the shutdown.

### OpenAI Model Deprecations

OpenAI has announced shutdown dates for most of its older audio models. This only affects the official OpenAI API; local and third-party backends are unaffected, including ones that reuse names such as `tts-1` for their own models. The old model names keep working until the dates below.

| **Models** | **Shutdown** | **OpenAI's replacement** |
|------------|--------------|--------------------------|
| `whisper-1`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `gpt-4o-transcribe-diarize` | February 26, 2027 | `gpt-transcribe` (`STT_MODELS` / `STT_STREAMING_MODELS`) or `gpt-live-transcribe` (`STT_REALTIME_MODELS`) |
| `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`, `gpt-4o-mini-tts-2025-03-20`, `gpt-4o-mini-tts-2025-12-15` | January 6, 2027 | `gpt-realtime-2.1-mini` (`TTS_REALTIME_MODELS`) |

OpenAI's shutdown list includes the undated `gpt-4o-mini-tts` alias as well as both of its dated snapshots. The quick-start and default Compose configuration here use `gpt-realtime-2.1-mini` through `TTS_REALTIME_MODELS`; if you still use `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` or one of its snapshots, move to `TTS_REALTIME_MODELS` before January 6, 2027.

**Speech-to-text:** `gpt-transcribe` and `gpt-live-transcribe` take a `languages` list instead of the singular `language` field. On the `OPENAI` backend the proxy sends the Wyoming request language as `languages` for these models. A `languages` list in the extra body replaces the request language for every model that uses that body, on any backend, so the two fields are never sent together; only set it when all of those models accept `languages`. It is also how to use a differently named model that needs `languages`. Additional hints such as `{"keywords": ["Wyoming"]}` can be passed with `STT_EXTRA_BODY` for `/v1/audio/transcriptions` and with `STT_REALTIME_EXTRA_BODY` for `STT_REALTIME_MODELS` sessions; the two are kept separate because the Realtime API rejects fields it does not know. Each body is sent for every model on its transport, while the fields are model-specific: `keywords` and `languages` are for `gpt-transcribe` and `gpt-live-transcribe`, and `delay` is for the Realtime models `gpt-live-transcribe` and `gpt-realtime-whisper`. Only list the Realtime models that accept the fields you set. `STT_PROMPT` is left out of `gpt-realtime-whisper` Realtime sessions on the `OPENAI` backend, where it is not supported; for any other Realtime model that takes no prompt, set `{"prompt": null}` in `STT_REALTIME_EXTRA_BODY`. Since `gpt-realtime-whisper` accepts neither a prompt nor `keywords`, prefer `gpt-live-transcribe` when spoken commands include names a model could mishear, such as areas or devices. A Realtime session that delivers no final transcript within 30 seconds of the end of the audio fails like any other transcription (see [Failed Speech Recognition in Home Assistant](#failed-speech-recognition-in-home-assistant)).

**Text-to-speech:** OpenAI's replacement is not available on `/v1/audio/speech`, so `TTS_REALTIME_MODELS` opens a `/v1/realtime` session per synthesis request instead, or one per sentence chunk when the model is also listed in `TTS_STREAMING_MODELS`. Things to know before switching:

- Realtime models are conversational. The proxy instructs the model to read the text word for word, but this is not guaranteed; a warning is logged when the spoken transcript differs from the requested text (only at debug level when the text contains numbers or symbols, which a transcript spells out). Long text is the most likely to drift, so also list the model in `TTS_STREAMING_MODELS` to have it synthesized sentence by sentence. This applies to both plain `synthesize` requests and `synthesize-start/chunk/stop`, using the configured chunking limits and request concurrency.
- The voices are `alloy`, `ash`, `ballad`, `coral`, `echo`, `sage`, `shimmer`, `verse`, `marin` and `cedar`. `fable`, `onyx` and `nova` are not available on the official OpenAI Realtime API. Only on the official API are those three skipped for Realtime models when listed in `TTS_VOICES`, with a startup error if none remain; `ballad`, `verse`, `marin` and `cedar` are skipped for `tts-1` and `tts-1-hd` the same way, since those models do not offer them. Every other server keeps all configured voices, because it may offer voices of its own under those names, and a proxy on the `OPENAI` backend logs a warning when speech-only names are configured for Realtime models. Any other name in `TTS_VOICES` is passed through, so a voice OpenAI adds later can be used without an update.
- `TTS_INSTRUCTIONS` is appended to the read-aloud instructions as a delivery style, and `TTS_SPEED` is capped at 1.5.
- `TTS_EXTRA_BODY` only applies to `/v1/audio/speech`. Use `TTS_REALTIME_EXTRA_BODY` for the Realtime session, for example `{"reasoning": {"effort": "low"}}`. An `audio.output.format` other than 24 kHz `audio/pcm`, an `audio.output.voice`, a top-level `voice` or `speed` (use `audio.output.speed`), or an override of `type`, `output_modalities`, `tool_choice`, `tools`, `model` or `instructions` causes a startup error.
- A request that names no voice uses a voice of the program chosen with `select-program`, or else of the first program, which is the only one Home Assistant shows: the streaming program when `TTS_STREAMING_MODELS` is set. Within that program it takes the first voice of a `/v1/audio/speech` model, and a Realtime voice only when the program has no other. So with a Realtime model as the only streaming model, a request without a voice is spoken by it, sentence by sentence. A `synthesize-start` without a voice resolves it right away, so its sentences are spoken as they arrive when that voice's model is listed in `TTS_STREAMING_MODELS`, like those of a named voice.
- Voice names change with the number of TTS models. With one model a voice is advertised as `alloy`; with several, shared voices become `alloy (gpt-4o-mini-tts)` and `alloy (gpt-realtime-2.1-mini)`. A suffixed name that is no longer advertised still resolves to the matching voice with a warning, but re-select the voice in your Wyoming client after adding or removing models.
- A Realtime request that produces no audio, or stalls for 30 seconds, fails the synthesis. Text with nothing to read aloud, such as punctuation or emoji on their own, is skipped instead of being sent to the model; symbols with a spoken name, such as `+`, `&` or a currency sign, are still read. During sentence playback on `/v1/audio/speech`, a response without audio is skipped, with a warning if the sentence has speakable text. Later sentences continue playing, but the synthesis fails if no sentence produces audio and speakable text was skipped. An unsplit request without audio still fails for speakable text. A WAV that declares samples and delivers none always fails; partially delivered audio plays with a warning. A synthesis with nothing to read aloud at all, including one without any text, still ends as an empty audio stream.

```bash
python -m wyoming_openai \
  --tts-openai-key YOUR_TTS_API_KEY_HERE \
  --tts-realtime-models gpt-realtime-2.1-mini \
  --tts-streaming-models gpt-realtime-2.1-mini
```

## Docker (Recommended) [![Docker Image CI](https://github.com/roryeckel/wyoming_openai/actions/workflows/docker-image.yml/badge.svg)](https://github.com/roryeckel/wyoming_openai/actions/workflows/docker-image.yml)

### Prerequisites

- Ensure you have [Docker](https://www.docker.com/products/docker-desktop) and [Docker Compose](https://docs.docker.com/compose/install/) installed on your system.

### Deployment Options

You can deploy the Wyoming OpenAI proxy server in different environments depending on whether you are using official OpenAI services or a local alternative like Speaches. You can even run multiple wyoming_openai instances on different ports for different purposes. Below are example scenarios:

Every example takes its secrets from a `.env` file next to its compose file: copy `.env.example` to `.env` and fill in the API keys, and `STT_HASS_TOKEN` for the [Home Assistant names](#biasing-speech-recognition-toward-names). Docker Compose, not the shell, puts each one where the compose file names it, as in `${STT_OPENAI_KEY}`, so it works the same on Linux, macOS and Windows. Nothing else in `.env` reaches the proxy: every other setting goes in the compose file's `environment`. The local examples name no API key until you uncomment its line, and need no `.env` unless you use a key or the token. An environment variable of the same name wins over `.env`. Put a value with a `$` in it in single quotes.

> **Upgrading:** the examples used to pass everything in `.env` to the proxy. Move any setting you have there that is not one of these secrets to `environment`, or it no longer applies.

#### 1. Deploying with Official OpenAI Services

To set up the Wyoming OpenAI proxy to work with official OpenAI APIs, follow these steps:

- **Environment Variables**: Create a `.env` file in your project directory with your API key as `STT_OPENAI_KEY` and `TTS_OPENAI_KEY`. Docker Compose reports a missing one.

- **Docker Compose Configuration**: Use the provided `docker-compose.yml` template. This setup binds a Wyoming server to port 10300 and uses environment variables for OpenAI URLs, model configurations, and voices as specified in the compose file.

- **Command**:
  
  ```bash
  docker compose -f docker-compose.yml up -d
  ```

#### 2. Deploying with Speaches Local Service

If you prefer using a local service like Speaches instead of official OpenAI services, follow these instructions:

- **Docker Compose Configuration**: Use the `docker-compose.speaches.yml` template which includes configuration for both the Wyoming OpenAI proxy and the Speaches service.

- **Speaches Setup**:
  - The Speaches container is configured with specific model settings (`deepdml/faster-whisper-large-v3-turbo-ct2`, a conversion of OpenAI's Whisper large-v3-turbo for faster-whisper, for STT and `speaches-ai/Kokoro-82M-v1.0-ONNX` for TTS).
  - It uses a local port (8000) to expose the Speaches service.
  - NVIDIA GPU support is enabled, so ensure your system has an appropriate setup if you plan to utilize GPU resources.
  - Whisper large-v3-turbo takes a prompt of [Home Assistant names](#biasing-speech-recognition-toward-names). Distil-Whisper models, such as `Systran/faster-distil-whisper-large-v3`, are about as fast and are not helped by one
  - Note: wyoming_openai disables Speaches VAD (Voice Activity Detection) by default, as it is not yet compatible with the Wyoming protocol.
  - [Learn more about Speaches](https://speaches.ai/)

- **Command**:
  
  ```bash
  docker compose -f docker-compose.speaches.yml up -d
  ```

#### 3. Deploying with LocalAI Local Service

LocalAI is a drop-in replacement for OpenAI API that runs completely locally, supporting both Whisper (STT) and Piper (TTS). This setup provides excellent privacy and performance without requiring external API keys.

- **LocalAI Setup**:
  - The provided example compose uses LocalAI's GPU-accelerated image with NVIDIA CUDA 12 support, but you can adjust things as needed.
  - The `init-localai` container installs the `whisper-small-q5_1` model, multiple Piper TTS voices and the backends they run on, which takes several minutes on first run. If an install fails, so does the container: `docker compose -f docker-compose.localai.yml logs init-localai` says which. Models, backends and data, which include the audio of spoken replies, are kept in named volumes, but each `up` sets the settings of these models back to the gallery's.
  - The backends are built for the kind of LocalAI image they were installed with, so to change it, or to refresh them, remove their volume first: `docker compose -f docker-compose.localai.yml down`, then `docker volume rm <project>_localai-backends`, where `<project>` is the folder's name unless you set another, then `up -d`. `down -v` would remove the models and data too.
  - LocalAI doesn't delete the audio of spoken replies. To delete what is older than an hour: `docker compose -f docker-compose.localai.yml exec localai sh -c "find /data/generated/audio -type f -name 'tts*' -mmin +60 -delete"`.
  - Provides OpenAI-compatible endpoints for seamless integration
  - No API keys required since everything runs locally
  - [Learn more about LocalAI](https://localai.io/)

- **Docker Compose Configuration**: Use the `docker-compose.localai.yml` template which includes configuration for both the Wyoming OpenAI proxy and LocalAI service.

- **Command**:

  ```bash
  docker compose -f docker-compose.localai.yml up -d
  ```

#### 4. Deploying with Kokoro-FastAPI and Speaches Local Services

For users preferring a setup that leverages Kokoro-FastAPI for TTS and Speaches for STT, follow these instructions:

- **Docker Compose Configuration**: Use the `docker-compose.kokoro-fastapi.yml` template which includes configuration for both the Wyoming OpenAI proxy and Kokoro-FastAPI TTS service (Kokoro).

- **Speaches Setup**:
  - Use it in combination with the Speaches container for access to STT.

- **Kokoro Setup**:
  - The Kokoro-FastAPI container provides TTS capabilities.
  - It uses a local port (8880) to expose the Kokoro service.
  - NVIDIA GPU support is enabled, so ensure your system has an appropriate setup if you plan to utilize GPU resources.
  - [Learn more about Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI)

- **Command**:

  ```bash
  docker compose -f docker-compose.speaches.yml -f docker-compose.kokoro-fastapi.yml up -d
  ```

#### 5. Deploying with Mistral AI Voxtral

For users who want high-quality multilingual speech transcription using Mistral AI's Voxtral model, this setup provides an excellent STT-only solution and strong multilingual accuracy with an option for self-hosting the model weights.

- **Mistral AI Voxtral Setup**:
  - Uses Mistral AI's Voxtral speech transcription API (requires Mistral API key, free tier available)
  - Supports multilingual transcription with high accuracy
  - Designed for long-form inputs (32k token context)
  - STT-only service (no TTS capabilities - combine with other services for TTS)
  - OpenAI-compatible API endpoints for seamless integration
  - [Learn more about Mistral AI](https://docs.mistral.ai/capabilities/audio_transcription)

- **Docker Compose Configuration**: Use the `docker-compose.voxtral.yml` template which includes configuration for the Wyoming OpenAI proxy with Mistral AI Voxtral backend.

- **Command**:
  
  ```bash
  docker compose -f docker-compose.voxtral.yml up -d
  ```

#### 6. Deploying with Chatterbox TTS

For users who want high-quality local text-to-speech with voice cloning capabilities, Chatterbox TTS provides an OpenAI-compatible API with advanced voice cloning features. This setup runs completely locally and supports custom voice training.

- **Chatterbox TTS Setup**:
  - Local OpenAI-compatible text-to-speech API with voice cloning capabilities
  - Supports custom voice samples for personalized speech generation
  - Advanced voice library management with persistent storage
  - FastAPI-powered with real-time status monitoring and streaming support
  - GPU acceleration support for faster processing
  - No external API dependencies - runs completely offline
  - [Learn more about Chatterbox TTS API](https://github.com/travisvn/chatterbox-tts-api)

- **Docker Compose Configuration**: Use the `docker-compose.chatterbox.yml` template which includes configuration for both the Wyoming OpenAI proxy and Chatterbox TTS service.

- **Command**:
  
  ```bash
  docker compose -f docker-compose.chatterbox.yml up -d
  ```

#### 7. Deploying with Groq

For users who want to use Groq's fast inference cloud API, this setup provides access to high-performance Whisper models for speech recognition and Orpheus TTS for text-to-speech. Groq offers extremely fast inference speeds with their LPU (Language Processing Unit) architecture and a generous free tier that supports up to 2,000 STT requests and 100 TTS requests per day.

- **Groq Setup**:
  - Cloud-based OpenAI-compatible API with ultra-fast inference
  - Supports Whisper Large V3 for highly accurate speech recognition
  - Provides access to [Orpheus TTS](https://github.com/canopyai/Orpheus-TTS) by Canopy Labs - an open-source LLM-based TTS with human-like intonation
  - Orpheus supports emotion control via inline tags like `[cheerful]` or `[whisper]` embedded in the input text; for Home Assistant, this means prompting your LLM to include these tags in its responses
  - Generous free tier: 2,000 STT requests/day (up to 8 hours of audio) and 100 TTS requests/day
  - Requires Groq API key (sign up at [groq.com](https://groq.com))
  - No local infrastructure required
  - [Learn more about Groq](https://groq.com/)

- **Docker Compose Configuration**: Use the `docker-compose.groq.yml` template which includes configuration for the Wyoming OpenAI proxy connecting to Groq's API endpoints.

- **Environment Variables**: Create a `.env` file with your Groq API key as `STT_OPENAI_KEY` and/or `TTS_OPENAI_KEY`.

- **Command**:

  ```bash
  docker compose -f docker-compose.groq.yml up -d
  ```

#### 8. Deploying Qwen3-ASR with vLLM

For users who want local speech recognition from a model built on a language model, vLLM serves Qwen3-ASR with an OpenAI-compatible transcription endpoint.

- **vLLM Setup**:
  - Serves `Qwen/Qwen3-ASR-1.7B` as `qwen3-asr`, downloading its 4.7 GB on first start; the proxy waits up to 30 minutes for that
  - Requires an NVIDIA GPU; vLLM reserves 85% of its memory (`--gpu-memory-utilization`), so lower that to share the GPU with other services
  - Limits the context to 8,192 tokens (`--max-model-len`) to save memory, plenty for voice commands and the prompt of names
  - STT-only service (no TTS capabilities - combine with other services for TTS)
  - Sets `STT_PROMPT_MAX_CHARS` to 4,000 in the compose file, since Qwen3-ASR takes the prompt as context with far more room than Whisper; it matters once [names are turned on](#biasing-speech-recognition-toward-names). With `0`, every name must fit in `--max-model-len` along with the audio and the transcript, or vLLM rejects the request
  - [Learn more about Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) and [vLLM](https://docs.vllm.ai/)

- **Docker Compose Configuration**: Use the `docker-compose.qwen3-asr.yml` template which includes configuration for both the Wyoming OpenAI proxy and the vLLM service.

- **Environment Variables**: vLLM needs no API key, so `.env` is optional. To bias transcription toward your Home Assistant names, put `STT_HASS_TOKEN` in it and set `STT_HASS_URL` in the compose file.

- **Command**:

  ```bash
  docker compose -f docker-compose.qwen3-asr.yml up -d
  ```

#### 9. Development with Docker

If you are developing the Wyoming OpenAI proxy server and want to build it from source, use the `docker-compose.dev.yml` file along with the base configuration.

- **Command**:
  
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --build
  ```

#### 10. Example: Development with Additional Local Service

For a development setup using the Speaches local service, combine `docker-compose.speaches.yml` and `docker-compose.dev.yml`. This also works for `docker-compose.kokoro-fastapi.yml`, `docker-compose.localai.yml`, `docker-compose.voxtral.yml`, `docker-compose.groq.yml`, `docker-compose.chatterbox.yml`, and `docker-compose.qwen3-asr.yml`.

- **Command**:
  
  ```bash
  docker compose -f docker-compose.speaches.yml -f docker-compose.dev.yml up -d --build
  ```

#### 11. Docker Tags

We follow specific tagging conventions for our Docker images. These tags help in identifying the version and branch of the code that a particular Docker image is based on.

- **`latest`**: This tag always points to the latest stable release of the Wyoming OpenAI proxy server. It is recommended for users who want to run the most recent, well-tested version without worrying about specific versions.

- **`main`**: This tag points to the latest commit on the main code branch. It is suitable for users who want to experiment with the most up-to-date features and changes, but may include unstable or experimental code.

- **`major.minor.patch version`**: Specific version tags (e.g., `0.11.0`) correspond to specific stable releases of the Wyoming OpenAI proxy server. These tags are ideal for users who need a consistent, reproducible environment and want to avoid breaking changes introduced in newer versions.

- **`major.minor version`**: Tags that follow the `major.minor` format (e.g., `0.11`) represent a range of patch-level updates within the same minor version series. These tags are useful for users who want to stay updated with bug fixes and minor improvements without upgrading to a new major or minor version.

- **`pr-{number}`**: Pull request tags (e.g., `pr-123`) are automatically created for each pull request to allow testing of proposed changes before they are merged. These tags are automatically cleaned up when the pull request is closed or merged.

#### 12. Pull Request Docker Images

For contributors and maintainers who want to test changes from pull requests before they are merged, we automatically build and push Docker images for each pull request.

**How it works:**
- When a pull request is opened or updated, a Docker image is automatically built and pushed with the tag `pr-{pr_number}`
- Only pull requests from the main repository (not forks) will trigger image builds for security reasons
- When a pull request is closed or merged, the corresponding Docker image is automatically deleted to save storage space

**Using PR images:**
```bash
# Example: Test PR #123
docker run --rm -p 10300:10300 ghcr.io/roryeckel/wyoming_openai:pr-123

# Or with docker-compose, update your docker-compose.yml:
# image: ghcr.io/roryeckel/wyoming_openai:pr-123
```

**For contributors:**
- PR images are built automatically - no action needed
- Images are available within minutes of opening/updating a PR
- Check the Actions tab to see build status
- Images are automatically cleaned up when the PR is closed

### General Deployment Steps

1. **Start Services**: Run the appropriate Docker Compose command based on your deployment option.
2. **Verify Deployment**: Ensure that all services are running by checking the logs with `docker compose logs -f` or accessing the Wyoming OpenAI proxy through its exposed port (e.g., 10300) to ensure it responds as expected.
3. **Configuration Changes**: Adjust settings such as languages, models, and voices in the `environment` of your Docker Compose file, and keep `.env` for the secrets the compose file names: anything else in it is ignored. Run the same `docker compose ... up -d` command again to apply the change; nothing needs rebuilding.

## Usage in Home Assistant

1. Install & set up your Wyoming OpenAI instance using one of the [deployment options](#deployment-options) above.
2. In HA, Go to Settings, Devices & Services, Add Integration, and search for Wyoming Protocol. Add the Wyoming Protocol integration with the URI of your Wyoming OpenAI instance.
3. The hard part is over! Configure your Voice Assistant pipeline to use the STT/TTS services provided by your new Wyoming OpenAI instance.

#### Reloading Configuration Changes in Home Assistant

When you make changes to your configuration such as updating models, voices, or URLs, it's important to reload the Wyoming OpenAI integration in Home Assistant to apply these changes. Here's how to do it:

1. Go to **Settings** > **Devices & Services**
2. Find and select your **Wyoming OpenAI** integration
3. Click on **Reload**

#### Biasing Speech Recognition toward Names

A speech model has never heard of your thermostat: "What's the temperature of the Ecobee?" can come back as "What's the temperature of the incubi?". The proxy can add names to the STT `prompt` of both `/v1/audio/transcriptions` and `/v1/realtime` sessions, so the model has a reason to write them. They come after `STT_PROMPT`, in this order:

1. With `STT_CLIENT_NAMES` set, the `transcript_names` a Wyoming client sends with `transcribe`, then its `transcript_terms`, up to 1,000 names and 20,000 characters in all. Home Assistant does not send these; a proxy in front of this one can. This setting does not affect the next source: Home Assistant names need `STT_HASS_TOKEN` and `STT_HASS_URL`, with no `STT_CLIENT_NAMES` setting, and a prompt limit like any names.
2. With `STT_HASS_TOKEN` and `STT_HASS_URL` set, the names Home Assistant exposes to Assist.

The names are sent to your STT provider with every transcription, including any person's name in an entity's name.

To use the Home Assistant names:

1. In Home Assistant, open your user profile, go to **Security**, and create a **long-lived access token**. The user must be an administrator, since Home Assistant only lists the exposed entities to administrators.
2. Set `STT_HASS_TOKEN` and `STT_HASS_URL`, the URL of your Home Assistant, such as `http://homeassistant.local:8123`. With the Docker Compose examples, the token goes in `.env` and the URL in the compose file, where it is commented out. An example whose URL is left commented out starts without the names and logs a warning. A URL ending in `/api`, as wyoming-faster-whisper's `--hass-api` takes, works too. The connection does not go through a proxy set in `HTTP_PROXY` or `HTTPS_PROXY`.

Only entities exposed to Assist (**Settings** > **Voice assistants** > **Expose**) are used, with their aliases, plus the names and aliases of areas and floors, in this order:

1. Areas and floors that hold an exposed entity
2. Entities that spoken commands usually control (`light`, `switch`, `fan`, `media_player`, `climate`, `scene`, `todo`, `cover`, `lock`), first one of each domain, then the others with a new word
3. Entities of every other domain, such as vacuums, scripts and sensors, with a new word
4. The rest of the entities in the second group
5. Areas and floors with no exposed entity
6. The rest of the entities of other domains
7. Entities that are unavailable, so they are the first left out

A new word is one, in a name or an alias, that nothing before it has: "Living Room Lights" has none after "Living Room" and "Kitchen Lights". A model is helped by names it does not know, such as "Roborock", and little by common words it has already been given, so an entity without a new word waits even if commands usually control it. The digits in a name do not count, so "Motion Sensor 2" has no new word after "Motion Sensor 1", and neither does a serial number in hexadecimal of 6 characters or more (`0x00158d01`, `12ab34`). In each group of entities but the last, the domains take turns, the first light, the first lock, the first switch and so on, so a home with many lights still gets its locks, switches and scenes in, and one with many sensors its vacuum.

A name that looks like a machine's comes last in the fourth and sixth groups, whatever its words, unless it has an alias, or is the first of a domain in the second group that has only such names: one with an underscore or one of `{ } | < > \`, or with a model code in capitals with at least 2 letters and 3 digits (`XQ-ZB4500`). A name written without spaces or symbols, as in Chinese, counts as one word.

Names are added in this order while they fit in the limit you set, keeping each entity, area or floor whole with its aliases, and skipping a name already added. One that does not fit is left out, and a shorter one after it can still take the room left. `STT_PROMPT` always comes first and is never shortened, giving a prompt like `Smart home commands. Living Room, Kitchen, Ecobee, Thermostat.`. Without any names, the prompt is `STT_PROMPT` as given. The prompt sent is logged at the `DEBUG` level, and a warning at startup says when `STT_PROMPT` alone leaves no room for names.

The proxy has no limit of its own, since the right one depends on a model it only knows by the name you gave it. Set one of two, or no names are added and a warning at startup says so:

- `STT_PROMPT_MAX_WHISPER_TOKENS` for a multilingual Whisper model, such as `200`. Whisper has room for 223 prompt tokens: faster-whisper (Speaches) and whisper.cpp drop the start of a longer prompt, which holds `STT_PROMPT` and the most useful names, and vLLM rejects a Whisper request whose prompt does not leave room for the transcript in 448 tokens. The proxy counts the prompt, with the space Whisper puts before it, as OpenAI's reference tokenizer does, from the vocabulary that every multilingual Whisper model shares, so the limit is filled and not passed. A server with a tokenizer of its own, such as whisper.cpp, can count a few tokens more or fewer, which the margin under 223 is for.
- `STT_PROMPT_MAX_CHARS` for any other model, such as `4000` for Qwen3-ASR served by vLLM. Models built on a language model take the prompt as context with room for many thousands of tokens, and each has its own tokenizer, which the proxy does not have; characters mean the same for all of them. How many tokens a character makes depends on the model and the language: for Whisper, about 3.6 characters make a token in English names, 2.2 in Russian and 0.7 in Chinese, which is why a limit in characters does not suit it.

With either set to `0`, every name is sent, and the server's context must hold them all along with the audio and the transcript, such as vLLM's `--max-model-len`, or each request fails. Each name is still one more the model can write without hearing it.

On the `OPENAI` backend, `gpt-transcribe` and `gpt-live-transcribe` get the names in `keywords` instead, the field OpenAI provides for terms to expect, and `STT_PROMPT` alone as the prompt, which OpenAI keeps for context about the recording. The names are picked in the same order, within the same limit for the names alone, each counted with the `, ` that would follow it in a prompt, and characters OpenAI rejects in a keyword (`<`, `>` and line breaks) are left out. `keywords` set in `STT_EXTRA_BODY` or `STT_REALTIME_EXTRA_BODY` replaces them. Other backends, and other OpenAI models, get the names in the prompt. The keywords sent are logged at the `DEBUG` level.

The proxy keeps one websocket connection open to Home Assistant, opened in the background at startup. It reads the names when it connects, logging how many it read, again once Home Assistant finishes starting, for a connection made while it started, and again a second after a registry change that can affect them: an entity, device, area or floor that is added, removed or renamed, an entity or device moved to another area, or an entity exposed to Assist or hidden from it. A steady stream of changes delays the read by 10 seconds at most. Other changes, such as a device's firmware version, do not cause a read. What no registry event reports, such as an entity becoming unavailable, a name set in `customize`, or a change to an entity that is not in the entity registry, such as one set up in YAML without a unique id, is picked up within 5 minutes, when the names are read again anyway. When the connection fails or closes, as when Home Assistant restarts, the names read before are used, or none if none were ever read, and transcription goes on; a warning is logged once per outage, and the proxy connects again every 30 seconds. A token that Home Assistant rejects is not tried again, since Home Assistant counts each attempt as a failed login and can ban the address after a few, and neither is the token of a user who is not an administrator, since Home Assistant logs an error for each attempt; fix it and restart the proxy. Home Assistant before 2024.4 has no floors, so its names come without them.

How much a prompt helps depends on the model; a model that ignores the prompt is not affected. A model that does take it can also write a name it did not hear, most often for silence or noise, so check the transcripts after turning names on. Distil-Whisper models, such as `Systran/faster-distil-whisper-large-v3`, are not helped by a prompt: wyoming-faster-whisper measured `distil-large-v3` ignoring the names and `distil-small.en` truncating or repeating the transcript, and on 240 recordings of short commands here, `distil-large-v3` wrote exactly what it writes without a prompt up to 171 Whisper tokens of names, wrote a command twice from about 185, and got 21 wrong at 198, while Whisper large-v3, large-v3-turbo and small did not get worse up to 221 and the names corrected 5 to 7 of the smallest model's mistakes, so a warning at startup suggests a standard Whisper model. Names are not added when the prompt would not reach the model: `gpt-realtime-whisper` Realtime sessions on the `OPENAI` backend take no prompt, so prefer `gpt-live-transcribe` or a `/v1/audio/transcriptions` model; Voxtral takes none, as Mistral's API biases with its own `context_bias` field, which the proxy does not send, and vLLM's Voxtral ignores the prompt; `gpt-4o-transcribe-diarize` on the `OPENAI` backend takes none; and a `prompt` set in `STT_EXTRA_BODY` or `STT_REALTIME_EXTRA_BODY` replaces the proxy's prompt for the models on that transport (`{"prompt": null}` in `STT_REALTIME_EXTRA_BODY` drops it).

#### Failed Speech Synthesis in Home Assistant

A synthesis that fails, or is cut short because the server shuts down, sends a Wyoming `error` event before the connection closes. A client that does not take the `audio-start` or a chunk of audio of a synthesis within 10 seconds fails it too, so it cannot keep a TTS slot from other connections (see [Concurrency Limits](#concurrency-limits)). A failed `synthesize` request also ends without `audio-stop`, so the audio it got as far as sending is not taken for a complete result and cached. Home Assistant reports the `error` event from version 2026.8.2. Older versions ignore it: they still see a failed `synthesize` request as a lost connection, but cannot tell a failed `synthesize-start/chunk/stop` synthesis (used for models in `TTS_STREAMING_MODELS`) from one that ended early.

#### Failed Speech Recognition in Home Assistant

A transcription that fails sends a Wyoming `error` event and closes the connection. This covers a `transcribe` that names an unknown model or a language the model does not list, a failed `/v1/audio/transcriptions` request or response stream, a Realtime session that fails or delivers no final transcript within 30 seconds of the end of the audio, and a Realtime session that cannot be opened, that gets no audio for 10 seconds, or that the server rejects or closes while the audio is still arriving (for example over a field in `STT_REALTIME_EXTRA_BODY` the model does not accept). Those Realtime failures are reported as soon as they are known rather than when the audio ends; the rest of the audio is dropped, and the connection is closed when it ends. A client that does not take the `transcript-start` or a `transcript-chunk` of a streamed or Realtime transcription within 10 seconds fails it too, so it cannot keep an STT slot from other connections (see [Concurrency Limits](#concurrency-limits)). The cause is only written to this server's log. Every Home Assistant version takes the closed connection as a failed transcription, so the Assist pipeline fails with `stt-stream-failed` rather than reporting that nothing was said. From 2026.8.2 Home Assistant also reads the `error` event, which appears in its log, and from 2026.10 a Realtime session that fails while the audio is arriving ends the request without waiting for the speaker to finish.

### Sequence Diagrams

#### Home Assistant

Home Assistant uses the Wyoming Protocol integration to communicate with the Wyoming OpenAI proxy server. The proxy server then communicates with the OpenAI API to perform the requested ASR or TTS tasks. The results are then sent back to Home Assistant.

```mermaid
sequenceDiagram
  participant HA as Home Assistant
  participant WY as wyoming_openai Proxy
  participant OAPI as OpenAI-Compatible API
  
  Note over HA,OAPI: **Speech-to-Text (STT/ASR) Flow**
  HA->>WY: Transcribe event (initiate transcription)
  HA->>WY: AudioStart event (begin sending audio)
  loop While capturing microphone audio
    HA->>WY: AudioChunk events (WAV data)
    Note over WY: Accumulates/buffers WAV PCM chunks
  end
  HA->>WY: AudioStop event (end of input)
  
  alt Non-Streaming Transcription
    WY->>OAPI: Upload complete audio file
    OAPI-->>WY: Full text transcript
    WY->>HA: TranscriptStart event
    WY->>HA: Transcript event (full text result)
    WY->>HA: TranscriptStop event
  else Streaming Transcription
    WY->>OAPI: Send audio with `stream=true`
    WY->>HA: TranscriptStart event
    loop As partial results are returned
      OAPI-->>WY: Transcript delta
      WY-->>HA: TranscriptChunk event (transcript so far)
    end
    WY->>HA: Transcript event (final text)
    WY->>HA: TranscriptStop event
  end
  
  Note over HA,OAPI: **Text-to-Speech (TTS) Flow**
  
  alt Non-Streaming TTS (Synthesize)
    HA->>WY: Synthesize event (text + voice)
    WY->>OAPI: Speech synthesis request
    WY->>HA: AudioStart event
    loop While receiving audio data
      OAPI-->>WY: Audio stream chunks
      WY-->>HA: AudioChunk events
    end
    WY->>HA: AudioStop event
  else Streaming TTS (SynthesizeStart/Chunk/Stop)
    HA->>WY: SynthesizeStart event (voice config)
    Note over WY: Initialize incremental synthesis<br/>with yasbd-powered sentence boundary detection<br/>and up to three concurrent OpenAI TTS requests by default
    WY->>HA: AudioStart event
    loop Sending text chunks
      HA->>WY: SynthesizeChunk events
      Note over WY: Accumulate text and detect<br/>complete sentences using yasbd sentence chunking<br/>while prefetching audio in parallel (max 3 concurrent requests by default)
      alt Complete sentences detected
        loop For each complete sentence
          WY->>OAPI: Speech synthesis request
          loop While receiving audio data
            OAPI-->>WY: Audio stream chunks
            WY-->>HA: AudioChunk events (incremental)
          end
        end
      end
    end
    HA->>WY: SynthesizeStop event
    Note over WY: Process any remaining text<br/>and finalize synthesis
    WY->>HA: AudioStop event
    WY->>HA: SynthesizeStopped event
  end
```

#### Open WebUI

No proxy is needed for Open WebUI, because it has native support for OpenAI-compatible endpoints.

```mermaid
sequenceDiagram
    participant OW as Open WebUI
    participant OAPI as OpenAI API

    Note over OW,OAPI: Speech-to-Text (STT/ASR) Flow
    OW->>OAPI: Direct audio transcription request
    OAPI-->>OW: Text transcript response
    
    Note over OW,OAPI: Text-to-Speech (TTS) Flow
    OW->>OAPI: Direct speech synthesis request
    OAPI-->>OW: Audio stream response
    
```

## Contributing

Contributions are welcome! Please review [CONTRIBUTING.md](CONTRIBUTING.md) before opening an issue or submitting a pull request. For major changes, please first discuss the proposed changes in an issue.

For setup help and general support, use [GitHub Discussions](https://github.com/roryeckel/wyoming_openai/discussions). Use [GitHub Issues](https://github.com/roryeckel/wyoming_openai/issues) for reproducible bugs, compatibility reports, and scoped feature requests. Wyoming OpenAI targets OpenAI-compatible APIs and the Wyoming protocol; see [COMPATIBILITY.md](COMPATIBILITY.md) for the project scope and compatibility policy.

## Quality Assurance

### Linting (Ruff) [![Lint](https://github.com/roryeckel/wyoming_openai/actions/workflows/lint.yml/badge.svg)](https://github.com/roryeckel/wyoming_openai/actions/workflows/lint.yml)

This project uses [Ruff](https://github.com/astral-sh/ruff) for linting and code quality checks. Ruff is a fast Python linter written in Rust that can replace multiple tools like flake8, isort, and more.

To use Ruff during development:

1. Create and activate a virtual environment, then install development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```

2. Run Ruff to check your code:
   ```bash
   ruff check .
   ```

A GitHub Action automatically runs Ruff on all pull requests and branch pushes to ensure code quality.

### Type Checking (Pyright)

This project uses [Pyright](https://github.com/microsoft/pyright) for static type checking. Pyright is a fast, full-featured Python type checker from Microsoft that helps catch type errors before runtime.

To use Pyright during development:

1. Create and activate a virtual environment, then install development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```

2. Run Pyright to type-check your code:
   ```bash
   pyright
   ```

Pyright configuration is defined in `pyproject.toml` under `[tool.pyright]`.

### Testing (Pytest) [![Test](https://github.com/roryeckel/wyoming_openai/actions/workflows/test.yml/badge.svg)](https://github.com/roryeckel/wyoming_openai/actions/workflows/test.yml)

Unit tests run with `pytest`. [tests/README.md](tests/README.md) covers every suite: the unit tests, the Wyoming integration suite, the scripted and live Home Assistant suites, what each needs, and how to run it.
