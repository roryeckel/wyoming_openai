import argparse
import asyncio
import contextlib
import logging
import os
import sys
import traceback
from collections.abc import Iterable
from contextlib import AsyncExitStack
from functools import partial
from logging.handlers import RotatingFileHandler

from wyoming.server import AsyncServer

from .compatibility import (
    CustomAsyncOpenAI,
    OpenAIBackend,
    apply_tts_voice_labels,
    asr_model_to_string,
    create_asr_programs,
    create_info,
    create_tts_programs,
    create_tts_voices,
    tts_voice_to_string,
    uses_openai_realtime_voices,
)
from .concurrency import ConcurrencyLimit
from .const import (
    DEFAULT_LOG_BACKUP_COUNT,
    DEFAULT_LOG_MAX_BYTES,
    DEFAULT_OPENAI_BASE_URL,
    DISTIL_WHISPER_MODEL_NAME_PART,
    OPENAI_KEYWORD_STT_MODEL_PREFIXES,
    REALTIME_TTS_MAX_SPEED,
    REALTIME_TTS_MIN_SPEED,
    WHISPER_MAX_PROMPT_TOKENS,
    __version__,
)
from .handler import STT_CONCURRENT_REQUESTS, TTS_CONCURRENT_REQUESTS, OpenAIEventHandler
from .home_assistant import HomeAssistantNames
from .tts_gain import DEFAULT_TTS_PEAK_LIMIT_DBFS
from .utilities import (
    PromptBudget,
    PromptUnit,
    clamp_realtime_tts_speed,
    create_enum_parser,
    create_json_object_parser,
    get_realtime_tts_speed,
    parse_bool,
    parse_finite_float,
    parse_non_negative_int,
    parse_positive_int,
    parse_voice_labels,
    prompt_has_room_for_names,
    public_url,
    validate_api_key,
    validate_base_url,
    validate_realtime_stt_extra_body,
    validate_realtime_tts_extra_body,
    validate_stt_extra_body,
    validate_tts_extra_body,
    without_credentials,
)
from .whisper_tokens import load_vocabulary


def _prune_stale_log_backups(log_file, backup_count):
    """Remove contiguous numbered backups left behind by a previously larger backup count."""
    next_index = backup_count + 1
    while True:
        stale = f"{log_file}.{next_index}"
        # RotatingFileHandler always creates a contiguous .1..N sequence, so stop at the first gap to avoid
        # deleting an archive such as the log file suffixed with a date
        if not os.path.isfile(stale):
            return
        try:
            os.remove(stale)
        except OSError:
            # Best effort: an undeletable stale backup must not stop the server from logging
            return
        next_index += 1


class _CredentialFreeFormatter(logging.Formatter):
    """
    The default log format, without credentials in a message or a traceback. At INFO httpx2 logs the URL of each
    request, and a failed one's error quotes it. At DEBUG websockets logs the headers of a request, with the API key.
    """

    def __init__(self, secrets: Iterable[str | None]):
        super().__init__(logging.BASIC_FORMAT)
        self._secrets = tuple(secrets)

    def format(self, record):
        return without_credentials(super().format(record), self._secrets)


def _censored[HandlerT: logging.Handler](handler: HandlerT, secrets: Iterable[str | None]) -> HandlerT:
    """Keep credentials out of what a handler logs, and of what it prints when it cannot log."""

    def handle_error(record: logging.LogRecord) -> None:
        # What logging.Handler.handleError() prints, censored: that one writes to sys.stderr itself, which every thread
        # shares. The arguments of the message are left out, as the repr() of an error can quote a key
        if not logging.raiseExceptions or not sys.stderr:
            return
        parts = ["--- Logging error ---\n", *traceback.format_exception(sys.exception())]
        parts += ["Call stack:\n", *traceback.format_stack(), f"Message: {record.msg!r}\n"]
        with contextlib.suppress(OSError):
            sys.stderr.write(without_credentials("".join(parts), secrets))

    handler.handleError = handle_error
    handler.setFormatter(_CredentialFreeFormatter(secrets))
    return handler


def configure_logging(
    level,
    log_file=None,
    max_bytes=DEFAULT_LOG_MAX_BYTES,
    backup_count=DEFAULT_LOG_BACKUP_COUNT,
    secrets=(),
):
    """
    Configure logging based on a string level, optionally also logging to a size-rotated file. The secrets, and what
    looks like a credential, are censored at every level, so libraries can log at DEBUG as well.
    """
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {level}")

    secrets = tuple(secrets)
    handlers: list[logging.Handler] = [_censored(logging.StreamHandler(), secrets)]
    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        # RotatingFileHandler only manages the backups within its own count, so lower a leftover larger count here
        if max_bytes > 0:
            _prune_stale_log_backups(log_file, backup_count)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        handlers.append(_censored(file_handler, secrets))

    logging.basicConfig(level=numeric_level, handlers=handlers, force=True)


async def main():
    """Main entry point for the Wyoming OpenAI server."""
    parser = argparse.ArgumentParser()

    # Create reusable enum parser for backend arguments
    backend_parser = create_enum_parser(OpenAIBackend)
    stt_extra_body_parser = create_json_object_parser("STT extra body")
    tts_extra_body_parser = create_json_object_parser("TTS extra body")
    stt_realtime_extra_body_parser = create_json_object_parser("STT Realtime extra body")
    tts_realtime_extra_body_parser = create_json_object_parser("TTS Realtime extra body")

    def env_default(name: str) -> str | None:
        """An environment value left raw: argparse converts a string default with the option's type only when the
        option is absent, so an explicit CLI option and --help never parse an invalid environment value. A blank
        (whitespace-only) value is treated as unset, as an empty one already is."""
        return (os.getenv(name) or "").strip() or None

    # General configuration
    parser.add_argument(
        "--uri", default=os.getenv("WYOMING_URI", "tcp://0.0.0.0:10300"), help="This Wyoming Server URI"
    )
    parser.add_argument(
        "--log-level",
        default=os.getenv("WYOMING_LOG_LEVEL", "INFO"),
        help="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )
    parser.add_argument(
        "--log-file",
        default=os.getenv("WYOMING_LOG_FILE", None),
        help="Optional file path to additionally log to (created if missing)",
    )
    parser.add_argument(
        "--log-max-bytes",
        type=parse_non_negative_int,
        default=os.getenv("WYOMING_LOG_MAX_BYTES") or DEFAULT_LOG_MAX_BYTES,
        help=(
            "Maximum size of the log file in bytes before it is rotated "
            f"(default: {DEFAULT_LOG_MAX_BYTES}; 0 disables rotation)"
        ),
    )
    parser.add_argument(
        "--log-backup-count",
        type=parse_positive_int,
        default=os.getenv("WYOMING_LOG_BACKUP_COUNT") or DEFAULT_LOG_BACKUP_COUNT,
        help=f"Number of rotated log files to keep next to the current log file (default: {DEFAULT_LOG_BACKUP_COUNT})",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=os.getenv("WYOMING_LANGUAGES", "en").split(),
        help="List of languages supported by BOTH STT AND TTS (example: en, fr)",
    )

    # STT configuration
    parser.add_argument(
        "--stt-openai-key",
        type=str.strip,  # A secret file ends in a newline, for example, which cannot be sent in a header
        required=False,
        default=os.getenv("STT_OPENAI_KEY", None),
        help="OpenAI API key for speech-to-text",
    )
    parser.add_argument(
        "--stt-openai-url",
        default=os.getenv("STT_OPENAI_URL", DEFAULT_OPENAI_BASE_URL),
        help="Custom OpenAI API base URL for STT",
    )
    parser.add_argument(
        "--stt-models",
        nargs="+",  # Use nargs to accept multiple values
        default=os.getenv("STT_MODELS", "").split(),
        help="List of STT model identifiers",
    )
    parser.add_argument(
        "--stt-backend",
        type=backend_parser,
        required=False,
        choices=list(OpenAIBackend),
        default=env_default("STT_BACKEND"),
        help="Backend for speech-to-text (OPENAI, SPEACHES, KOKORO_FASTAPI, LOCALAI, or None)",
    )
    parser.add_argument(
        "--stt-temperature",
        type=parse_finite_float,
        default=env_default("STT_TEMPERATURE"),
        help="Sampling temperature for speech-to-text (0.0 to 1.0, default is None for OpenAI default)",
    )
    parser.add_argument("--stt-prompt", default=os.getenv("STT_PROMPT", None), help="Optional prompt for STT requests")
    parser.add_argument(
        "--stt-prompt-max-chars",
        type=parse_non_negative_int,
        default=env_default("STT_PROMPT_MAX_CHARS"),
        help=(
            "Characters the names sent with transcribe and read from Home Assistant may bring the STT prompt to, for "
            "any model; names that do not fit are left out, while --stt-prompt is always kept whole. 0 sends every "
            "name. Not with --stt-prompt-max-whisper-tokens; without either, no names are added (default: None)"
        ),
    )
    parser.add_argument(
        "--stt-prompt-max-whisper-tokens",
        type=parse_non_negative_int,
        default=env_default("STT_PROMPT_MAX_WHISPER_TOKENS"),
        help=(
            "The same limit for a multilingual Whisper model, in the tokens it makes of the prompt, counted exactly: "
            f"Whisper keeps at most {WHISPER_MAX_PROMPT_TOKENS} and drops the start of a longer prompt. 0 sends every "
            "name. Not with --stt-prompt-max-chars; without either, no names are added (default: None)"
        ),
    )
    parser.add_argument(
        "--stt-transcript-names",
        type=parse_bool,
        nargs="?",
        const=True,
        default=env_default("STT_TRANSCRIPT_NAMES") or False,
        help=(
            "Add the transcript_names, then transcript_terms, a Wyoming client sends with transcribe to the STT "
            "prompt (default: false)"
        ),
    )
    parser.add_argument(
        "--stt-extra-body",
        type=stt_extra_body_parser,
        default=env_default("STT_EXTRA_BODY"),
        help=(
            "Optional JSON object merged into the STT request body via extra_body; "
            "overlapping keys override top-level request fields. "
            "'response_format' must remain 'json' and 'stream' must be a boolean. "
            "Incompatible values cause a startup error"
        ),
    )
    parser.add_argument(
        "--stt-streaming-models",
        nargs="+",
        default=os.getenv("STT_STREAMING_MODELS", "").split(),
        help="Space-separated list of STT model names that support streaming (e.g. gpt-transcribe)",
    )
    parser.add_argument(
        "--stt-realtime-models",
        nargs="+",
        default=os.getenv("STT_REALTIME_MODELS", "").split(),
        help="Space-separated list of STT model names that use Realtime transcription (e.g. gpt-live-transcribe)",
    )
    parser.add_argument(
        "--stt-concurrent-requests",
        type=parse_non_negative_int,
        # None when not given, so a limit set for a service that is not configured can be reported
        default=env_default("STT_CONCURRENT_REQUESTS"),
        help=(
            "Maximum number of STT requests in flight at once across all connections; further requests wait for a "
            "free slot. A Realtime session holds its slot from audio-start until it ends "
            f"(default: {STT_CONCURRENT_REQUESTS}; 0 means no limit)"
        ),
    )
    parser.add_argument(
        "--stt-realtime-extra-body",
        type=stt_realtime_extra_body_parser,
        default=env_default("STT_REALTIME_EXTRA_BODY"),
        help=(
            "Optional JSON object merged into the transcription settings of --stt-realtime-models sessions; "
            "it cannot set the model (--stt-extra-body only applies to /v1/audio/transcriptions)"
        ),
    )

    # Home Assistant names for the STT prompt
    parser.add_argument(
        "--stt-hass-token",
        type=str.strip,
        default=env_default("STT_HASS_TOKEN"),
        help=(
            "Long-lived access token of a Home Assistant administrator. With --stt-hass-url, the names of the "
            "entities, areas and floors exposed to Assist are added to the STT prompt after --stt-prompt"
        ),
    )
    parser.add_argument(
        "--stt-hass-url",
        default=env_default("STT_HASS_URL"),
        help="Home Assistant URL, such as http://homeassistant.local:8123; needed with --stt-hass-token to read names",
    )

    # TTS configuration
    parser.add_argument(
        "--tts-openai-key",
        type=str.strip,
        required=False,
        default=os.getenv("TTS_OPENAI_KEY", None),
        help="OpenAI API key for text-to-speech",
    )
    parser.add_argument(
        "--tts-openai-url",
        default=os.getenv("TTS_OPENAI_URL", DEFAULT_OPENAI_BASE_URL),
        help="Custom OpenAI API base URL for TTS",
    )
    parser.add_argument(
        "--tts-models", nargs="+", default=os.getenv("TTS_MODELS", "").split(), help="List of TTS model identifiers"
    )
    parser.add_argument(
        "--tts-voices",
        nargs="+",
        default=os.getenv("TTS_VOICES", "").split(),
        required=False,
        help="List of available TTS voices",
    )
    parser.add_argument(
        "--tts-voice-labels",
        type=parse_voice_labels,
        default=env_default("TTS_VOICE_LABELS"),
        help=(
            "Optional JSON object mapping a TTS voice name to the display name shown by Wyoming clients such as "
            'Home Assistant, for example \'{"af_heart": "Heart"}\'. Only the displayed name changes'
        ),
    )
    parser.add_argument(
        "--tts-backend",
        type=backend_parser,
        required=False,
        choices=list(OpenAIBackend),
        default=env_default("TTS_BACKEND"),
        help="Backend for text-to-speech (OPENAI, SPEACHES, KOKORO_FASTAPI, LOCALAI, or None)",
    )
    parser.add_argument(
        "--tts-speed",
        type=parse_finite_float,
        default=env_default("TTS_SPEED"),
        help=(
            "Speed of the TTS output (0.25 to 4.0, capped at 1.5 for Realtime models; "
            "default is None for OpenAI default)"
        ),
    )
    parser.add_argument(
        "--tts-instructions", default=os.getenv("TTS_INSTRUCTIONS", None), help="Optional instructions for TTS requests"
    )
    parser.add_argument(
        "--tts-gain-db",
        type=parse_finite_float,
        default=env_default("TTS_GAIN_DB") or 0.0,
        help="TTS output gain in dB, for the speech API and Realtime (-60 to 60; default 0 bypasses processing)",
    )
    parser.add_argument(
        "--tts-peak-limit-dbfs",
        type=parse_finite_float,
        default=env_default("TTS_PEAK_LIMIT_DBFS") or DEFAULT_TTS_PEAK_LIMIT_DBFS,
        help=(
            "Maximum digital sample peak with nonzero --tts-gain-db "
            f"(-60 to 0 dBFS; default {DEFAULT_TTS_PEAK_LIMIT_DBFS}, 1 dB below clipping)"
        ),
    )
    parser.add_argument(
        "--tts-extra-body",
        type=tts_extra_body_parser,
        default=env_default("TTS_EXTRA_BODY"),
        help=(
            "Optional JSON object merged into the TTS request body via extra_body; "
            "overlapping keys override top-level request fields. "
            "'stream' and 'stream_format' are not allowed; "
            "'response_format' is limited to 'pcm' or 'wav'. "
            "Incompatible values cause a startup error"
        ),
    )
    parser.add_argument(
        "--tts-streaming-models",
        nargs="+",
        default=os.getenv("TTS_STREAMING_MODELS", "").split(),
        help="Space-separated list of TTS model names that support streaming synthesis (e.g. gpt-4o-mini-tts)",
    )
    parser.add_argument(
        "--tts-realtime-models",
        nargs="+",
        default=os.getenv("TTS_REALTIME_MODELS", "").split(),
        help=(
            "Space-separated list of TTS model names that synthesize over the Realtime API "
            "instead of /v1/audio/speech (e.g. gpt-realtime-2.1-mini)"
        ),
    )
    parser.add_argument(
        "--tts-realtime-extra-body",
        type=tts_realtime_extra_body_parser,
        default=env_default("TTS_REALTIME_EXTRA_BODY"),
        help=(
            "Optional JSON object merged into the Realtime session of --tts-realtime-models "
            "(--tts-extra-body only applies to /v1/audio/speech). "
            "'audio.output.format' must remain 24 kHz 'audio/pcm'"
        ),
    )
    parser.add_argument(
        "--tts-streaming-min-words",
        type=int,
        default=env_default("TTS_STREAMING_MIN_WORDS"),
        help="Minimum words per chunk for streaming TTS (optional)",
    )
    parser.add_argument(
        "--tts-streaming-max-chars",
        type=int,
        default=env_default("TTS_STREAMING_MAX_CHARS"),
        help="Maximum characters per chunk for streaming TTS (optional)",
    )
    parser.add_argument(
        "--tts-concurrent-requests",
        type=parse_non_negative_int,
        # None when not given, as for --stt-concurrent-requests
        default=env_default("TTS_CONCURRENT_REQUESTS"),
        help=(
            "Maximum number of TTS requests in flight at once across all connections, the sentences of a "
            "synthesis included; further requests wait for a free slot "
            f"(default: {TTS_CONCURRENT_REQUESTS}; 0 means no limit)"
        ),
    )

    args = parser.parse_args()
    if not -60 <= args.tts_gain_db <= 60:
        parser.error("--tts-gain-db must be between -60 and 60 dB")
    if not -60 <= args.tts_peak_limit_dbfs <= 0:
        parser.error("--tts-peak-limit-dbfs must be between -60 and 0 dBFS")

    stt_requested = bool(args.stt_models or args.stt_streaming_models or args.stt_realtime_models)
    # Realtime models only select a transport, so they are regular TTS models too
    tts_models = list(dict.fromkeys([*args.tts_models, *args.tts_realtime_models]))
    tts_requested = bool(tts_models or args.tts_streaming_models)
    tts_validation_deferred = tts_requested and not args.tts_voices

    try:
        if stt_requested:
            validate_api_key("--stt-openai-key", args.stt_openai_key)
            validate_base_url("--stt-openai-url", args.stt_openai_url)
            validate_stt_extra_body(args.stt_extra_body)
            validate_realtime_stt_extra_body(args.stt_realtime_extra_body)
        if tts_requested and args.tts_voices:
            validate_tts_extra_body(args.tts_extra_body)
        if tts_requested:
            validate_api_key("--tts-openai-key", args.tts_openai_key)
            validate_base_url("--tts-openai-url", args.tts_openai_url)
            # Checked even without Realtime models, so a misplaced body is reported instead of ignored
            validate_realtime_tts_extra_body(args.tts_realtime_extra_body)
    except ValueError as exc:
        parser.error(str(exc))

    if args.stt_prompt_max_chars is not None and args.stt_prompt_max_whisper_tokens is not None:
        parser.error(
            "--stt-prompt-max-chars (STT_PROMPT_MAX_CHARS) and --stt-prompt-max-whisper-tokens "
            "(STT_PROMPT_MAX_WHISPER_TOKENS) are two ways to set one limit: set only one of them"
        )
    stt_prompt_budget: PromptBudget | None = None
    if args.stt_prompt_max_chars is not None:
        stt_prompt_budget = PromptBudget(PromptUnit.CHARS, args.stt_prompt_max_chars)
    elif args.stt_prompt_max_whisper_tokens is not None:
        stt_prompt_budget = PromptBudget(PromptUnit.WHISPER_TOKENS, args.stt_prompt_max_whisper_tokens)

    hass_names: HomeAssistantNames | None = None
    if args.stt_hass_token and args.stt_hass_url and stt_requested:
        try:
            # Made without a budget too, so that a URL that is not valid is refused either way
            hass_names = HomeAssistantNames(args.stt_hass_token, args.stt_hass_url)
        except ValueError as exc:
            parser.error(str(exc))

    configure_logging(
        args.log_level,
        args.log_file,
        max_bytes=args.log_max_bytes,
        backup_count=args.log_backup_count,
        secrets=[args.stt_openai_key, args.tts_openai_key, args.stt_hass_token],
    )
    _logger = logging.getLogger(__name__)

    _logger.info("Starting Wyoming OpenAI %s", __version__)

    if args.tts_realtime_extra_body and not args.tts_realtime_models:
        _logger.warning("TTS Realtime extra body is set but unused: no --tts-realtime-models are configured")
    if args.stt_realtime_extra_body and not args.stt_realtime_models:
        _logger.warning("STT Realtime extra body is set but unused: no --stt-realtime-models are configured")
    http_stt_models = {*args.stt_models, *args.stt_streaming_models} - set(args.stt_realtime_models)
    if args.stt_extra_body and stt_requested and not http_stt_models:
        _logger.warning(
            "STT extra body is set but unused: every STT model is a Realtime model; use --stt-realtime-extra-body"
        )
    speech_api_tts_models = {*tts_models, *args.tts_streaming_models} - set(args.tts_realtime_models)
    if args.tts_gain_db and not tts_requested:
        _logger.warning("TTS output gain is set but unused: no TTS models are configured")
    if args.tts_extra_body and tts_requested and not speech_api_tts_models:
        _logger.warning(
            "TTS extra body is set but unused: every TTS model is a Realtime model; use --tts-realtime-extra-body"
        )

    if args.stt_hass_token and not stt_requested:
        _logger.warning("A Home Assistant token is set but unused: no STT models are configured")
    # Not an error: the compose examples share the token through .env, but each sets the URL itself
    if args.stt_hass_token and not args.stt_hass_url and stt_requested:
        _logger.warning(
            "--stt-hass-token (STT_HASS_TOKEN) is set without --stt-hass-url (STT_HASS_URL), so no Home Assistant "
            "names are read"
        )
    if args.stt_hass_url and not args.stt_hass_token and stt_requested:
        _logger.warning(
            "--stt-hass-url (STT_HASS_URL) is set without --stt-hass-token (STT_HASS_TOKEN), so no Home Assistant "
            "names are read"
        )
    stt_model_names = {*args.stt_models, *args.stt_streaming_models, *args.stt_realtime_models}
    names_asked_for = hass_names is not None or (args.stt_transcript_names and stt_requested)
    if stt_prompt_budget is None:
        # The right limit depends on the model, which the proxy only knows by name, so it does not pick one. Only
        # said when names were asked for, so a server that does not use them is not told about them
        if names_asked_for:
            _logger.warning(
                "Names for the STT prompt are turned on without a limit, so none are added: set "
                "--stt-prompt-max-whisper-tokens (STT_PROMPT_MAX_WHISPER_TOKENS) for a Whisper model, to 200 for "
                "instance, or --stt-prompt-max-chars (STT_PROMPT_MAX_CHARS) for another; 0 sets no limit"
            )
        # Home Assistant is not connected to for names that would not be used
        hass_names = None
    names_on = stt_prompt_budget is not None and names_asked_for
    # A limit that is set while names are off is not reported, this way or any other
    if (
        names_on
        and stt_prompt_budget is not None
        and stt_prompt_budget.unit is PromptUnit.WHISPER_TOKENS
        and stt_prompt_budget.limit > WHISPER_MAX_PROMPT_TOKENS
    ):
        _logger.warning(
            "--stt-prompt-max-whisper-tokens (STT_PROMPT_MAX_WHISPER_TOKENS) is %d, and Whisper keeps at most %d "
            "prompt tokens: it drops the start of a longer prompt, with --stt-prompt and the most useful names",
            stt_prompt_budget.limit,
            WHISPER_MAX_PROMPT_TOKENS,
        )
    if (
        names_on
        and stt_prompt_budget is not None
        and stt_prompt_budget.unit is PromptUnit.WHISPER_TOKENS
        and stt_prompt_budget.limit
    ):
        # Now, so the first transcription does not wait for it
        load_vocabulary()
    for model_name in sorted(stt_model_names):
        if names_on and DISTIL_WHISPER_MODEL_NAME_PART in model_name.casefold():
            _logger.warning(
                "STT model %s looks like a Distil-Whisper model, which a prompt does not help: the names in it are "
                "ignored, or truncate or repeat the transcript. Use a standard Whisper model for names",
                model_name,
            )

    def warn_unused_concurrency_limits(stt_configured: bool, tts_configured: bool) -> None:
        """
        Report a concurrency limit given explicitly, whatever its value, for a service that is not configured; a
        limit left at its default is not reported. Called on every way out of startup, the early exits included.
        """
        if args.stt_concurrent_requests is not None and not stt_configured:
            _logger.warning("STT concurrent requests is set but unused: STT is not configured")
        if args.tts_concurrent_requests is not None and not tts_configured:
            _logger.warning("TTS concurrent requests is set but unused: TTS is not configured")

    if not stt_requested and not tts_requested:
        warn_unused_concurrency_limits(stt_configured=False, tts_configured=False)
        _logger.error("No STT or TTS models specified. Exiting.")
        return

    stt_client: CustomAsyncOpenAI | None = None
    if stt_requested:
        if args.stt_backend is None:
            _logger.debug("STT backend is None, autodetecting...")
            stt_factory = CustomAsyncOpenAI.create_autodetected_factory()
        else:
            stt_factory = CustomAsyncOpenAI.create_backend_factory(args.stt_backend)

        stt_client = await stt_factory(api_key=args.stt_openai_key, base_url=args.stt_openai_url)
        _logger.debug("Detected STT backend: %s", stt_client.backend)

        # Keywords leave STT_PROMPT out of their budget, so only a model that gets the names in its prompt can lose them
        keyword_models_only = stt_client.backend == OpenAIBackend.OPENAI and all(
            model_name.startswith(OPENAI_KEYWORD_STT_MODEL_PREFIXES) for model_name in stt_model_names
        )
        if names_on and stt_prompt_budget is not None:
            # A limit too small for any name leaves keywords without names too
            if not prompt_has_room_for_names(None, stt_prompt_budget):
                no_room = "There is"
            elif not keyword_models_only and not prompt_has_room_for_names(args.stt_prompt, stt_prompt_budget):
                no_room = "--stt-prompt (STT_PROMPT) leaves"
            else:
                no_room = None
            if no_room is not None:
                _logger.warning(
                    "%s no room for a name in the limit (%s: %d), so no names are added; raise the limit, or set it "
                    "to 0 for no limit",
                    no_room,
                    stt_prompt_budget.unit.value,
                    stt_prompt_budget.limit,
                )

    tts_client: CustomAsyncOpenAI | None = None
    if tts_requested:
        if args.tts_backend is None:
            _logger.debug("TTS backend is None, autodetecting...")
            tts_factory = CustomAsyncOpenAI.create_autodetected_factory()
        else:
            tts_factory = CustomAsyncOpenAI.create_backend_factory(args.tts_backend)

        tts_client = await tts_factory(api_key=args.tts_openai_key, base_url=args.tts_openai_url)
        _logger.debug("Detected TTS backend: %s", tts_client.backend)

    # Use only configured clients in async context managers
    async with AsyncExitStack() as exit_stack:
        if stt_client is not None:
            stt_client = await exit_stack.enter_async_context(stt_client)
        if tts_client is not None:
            tts_client = await exit_stack.enter_async_context(tts_client)

        openai_realtime_tts_models: list[str] = []
        if args.tts_realtime_models and tts_client is not None:
            if uses_openai_realtime_voices(tts_client.backend):
                openai_realtime_tts_models = args.tts_realtime_models
            if not tts_client.is_official_openai:
                _logger.warning(
                    "TTS Realtime models are written for the official OpenAI Realtime API; "
                    "%s (%s backend) must implement /v1/realtime the same way for %s to work",
                    public_url(args.tts_openai_url),
                    tts_client.backend,
                    args.tts_realtime_models,
                )

            realtime_speed = get_realtime_tts_speed(args.tts_speed, args.tts_realtime_extra_body)
            if realtime_speed is not None and clamp_realtime_tts_speed(realtime_speed) != realtime_speed:
                _logger.warning(
                    "Realtime TTS speed must be between %s and %s; using %s instead of %s",
                    REALTIME_TTS_MIN_SPEED,
                    REALTIME_TTS_MAX_SPEED,
                    clamp_realtime_tts_speed(realtime_speed),
                    realtime_speed,
                )

        asr_programs = (
            create_asr_programs(
                args.stt_models,
                args.stt_streaming_models,
                public_url(args.stt_openai_url),
                args.languages,
                stt_realtime_models=args.stt_realtime_models,
            )
            if stt_requested
            else []
        )

        if not tts_requested:
            tts_voices = []
        elif args.tts_voices:
            # If TTS_VOICES is set, use that
            try:
                tts_voices = create_tts_voices(
                    tts_models,
                    args.tts_streaming_models,
                    args.tts_voices,
                    public_url(args.tts_openai_url),
                    args.languages,
                    openai_realtime_models=openai_realtime_tts_models,
                    official_openai=tts_client is not None and tts_client.is_official_openai,
                )
            except ValueError as exc:
                parser.error(str(exc))
        else:
            # Otherwise, list supported voices via backend (with streaming fallback)
            assert tts_client is not None
            tts_voices = await tts_client.list_supported_voices(
                tts_models,
                args.tts_streaming_models,
                args.languages,
                realtime_model_names=args.tts_realtime_models,
            )

        if args.tts_voice_labels:
            if tts_requested:
                apply_tts_voice_labels(tts_voices, args.tts_voice_labels)
            else:
                _logger.warning("TTS voice labels are set but TTS is not configured; ignoring them")

        tts_programs = create_tts_programs(tts_voices, tts_streaming_models=args.tts_streaming_models)

        if not asr_programs and not tts_programs:
            warn_unused_concurrency_limits(stt_configured=False, tts_configured=False)
            # Models were given (the case without any exits above), but none of them can be offered
            _logger.error(
                "None of the specified STT or TTS models can be offered: no ASR models or TTS voices are "
                "available (check TTS_VOICES or the backend's voice list). Exiting."
            )
            return

        try:
            if tts_validation_deferred and tts_programs:
                validate_tts_extra_body(args.tts_extra_body)
        except ValueError as exc:
            parser.error(str(exc))

        info = create_info(asr_programs, tts_programs)

        # Log the model configurations
        if asr_programs:
            streaming_asr_models_for_logging = []
            non_streaming_asr_models_for_logging = []

            for prog in asr_programs:
                for model in prog.models:
                    if prog.supports_transcript_streaming:
                        streaming_asr_models_for_logging.append(model)
                    else:
                        non_streaming_asr_models_for_logging.append(model)

            if streaming_asr_models_for_logging:
                _logger.info(
                    "*** Streaming ASR Models ***\n%s",
                    "\n".join(asr_model_to_string(x, is_streaming=True) for x in streaming_asr_models_for_logging),
                )
            else:
                _logger.info("No Streaming ASR models specified")

            if non_streaming_asr_models_for_logging:
                _logger.info(
                    "*** Non-Streaming ASR Models ***\n%s",
                    "\n".join(asr_model_to_string(x, is_streaming=False) for x in non_streaming_asr_models_for_logging),
                )
            else:
                _logger.info("No Non-Streaming ASR models specified")
        else:
            _logger.warning("No ASR models specified")

        if tts_programs:
            streaming_tts_voices_for_logging = []
            non_streaming_tts_voices_for_logging = []

            for prog in tts_programs:
                for voice in prog.voices:
                    if getattr(prog, "supports_synthesize_streaming", False):
                        streaming_tts_voices_for_logging.append(voice)
                    else:
                        non_streaming_tts_voices_for_logging.append(voice)

            if streaming_tts_voices_for_logging:
                _logger.info(
                    "*** Streaming TTS Voices ***\n%s",
                    "\n".join(tts_voice_to_string(x) for x in streaming_tts_voices_for_logging),
                )
            else:
                _logger.info("No Streaming TTS voices specified")

            if non_streaming_tts_voices_for_logging:
                _logger.info(
                    "*** Non-Streaming TTS Voices ***\n%s",
                    "\n".join(tts_voice_to_string(x) for x in non_streaming_tts_voices_for_logging),
                )
            else:
                _logger.info("No Non-Streaming TTS voices specified")
        else:
            _logger.warning("No TTS models specified")

        if hass_names is not None:
            # Connects in the background, so the server does not wait for Home Assistant; the result is logged
            hass_names.start()
            exit_stack.push_async_callback(hass_names.aclose)

        # Both limits take a whole number of at least 0, where 0 means no limit, and fall back to their own default
        # when not given
        warn_unused_concurrency_limits(stt_configured=bool(asr_programs), tts_configured=bool(tts_programs))
        stt_concurrent_requests = (
            STT_CONCURRENT_REQUESTS if args.stt_concurrent_requests is None else args.stt_concurrent_requests
        )
        tts_concurrent_requests = (
            TTS_CONCURRENT_REQUESTS if args.tts_concurrent_requests is None else args.tts_concurrent_requests
        )

        # One limit for the whole server, so it is shared by the handler of every connection
        stt_limit = ConcurrencyLimit(stt_concurrent_requests, name="STT request")
        if stt_concurrent_requests and asr_programs:
            _logger.info("Limiting STT to %d concurrent requests", stt_concurrent_requests)
        # Unnamed, so a sentence waiting for its turn, as most of a long synthesis does, is not logged
        tts_limit = ConcurrencyLimit(tts_concurrent_requests)
        if tts_concurrent_requests and tts_programs:
            _logger.info("Limiting TTS to %d concurrent requests", tts_concurrent_requests)

        # Create Wyoming server
        server = AsyncServer.from_uri(args.uri)

        # Run Wyoming server
        _logger.info("Starting server at %s", args.uri)
        await server.run(
            partial(
                OpenAIEventHandler,
                info=info,
                stt_client=stt_client,
                tts_client=tts_client,
                stt_temperature=args.stt_temperature,
                tts_speed=args.tts_speed,
                tts_instructions=args.tts_instructions,
                tts_gain_db=args.tts_gain_db,
                tts_peak_limit_dbfs=args.tts_peak_limit_dbfs,
                stt_prompt=args.stt_prompt,
                stt_hass_names=hass_names,
                stt_transcript_names=args.stt_transcript_names,
                stt_prompt_budget=stt_prompt_budget,
                stt_extra_body=args.stt_extra_body,
                stt_realtime_models=args.stt_realtime_models,
                stt_realtime_extra_body=args.stt_realtime_extra_body,
                tts_extra_body=args.tts_extra_body,
                tts_realtime_models=args.tts_realtime_models,
                tts_realtime_extra_body=args.tts_realtime_extra_body,
                tts_streaming_min_words=args.tts_streaming_min_words,
                tts_streaming_max_chars=args.tts_streaming_max_chars,
                stt_limit=stt_limit,
                tts_limit=tts_limit,
            )
        )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception:
        # Logged rather than left to the interpreter, which would print the credentials of a URL in the error
        logging.getLogger(__name__).critical("Wyoming OpenAI stopped on an error", exc_info=True)
        sys.exit(1)
