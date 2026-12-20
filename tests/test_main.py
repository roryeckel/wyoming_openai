import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from unittest.mock import ANY, Mock

import pytest
from conftest import WYOMING_CONFIG_ENV_PREFIXES

import wyoming_openai.__main__ as main_module
from wyoming_openai.__main__ import main
from wyoming_openai.compatibility import create_tts_voices
from wyoming_openai.concurrency import ConcurrencyLimit
from wyoming_openai.const import DEFAULT_LOG_BACKUP_COUNT, DEFAULT_LOG_MAX_BYTES
from wyoming_openai.utilities import PromptBudget, PromptUnit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "env_var,option",
    [
        ("STT_EXTRA_BODY", "--stt-extra-body"),
        ("TTS_EXTRA_BODY", "--tts-extra-body"),
        ("STT_REALTIME_EXTRA_BODY", "--stt-realtime-extra-body"),
        ("TTS_REALTIME_EXTRA_BODY", "--tts-realtime-extra-body"),
    ],
)
async def test_main_cli_extra_body_overrides_invalid_env(monkeypatch, env_var, option):
    monkeypatch.setenv(env_var, "{bad")
    kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch, option, '{"custom":true}')
    assert kwargs[env_var.lower()] == {"custom": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "env_var,option",
    [
        ("STT_EXTRA_BODY", "--stt-extra-body"),
        ("TTS_EXTRA_BODY", "--tts-extra-body"),
        ("STT_REALTIME_EXTRA_BODY", "--stt-realtime-extra-body"),
        ("TTS_REALTIME_EXTRA_BODY", "--tts-realtime-extra-body"),
    ],
)
async def test_main_invalid_extra_body_env_reports_option_and_full_usage(monkeypatch, capsys, env_var, option):
    monkeypatch.setenv(env_var, "{bad")
    monkeypatch.setattr(sys, "argv", ["wyoming_openai"])
    with pytest.raises(SystemExit) as exc_info:
        await main()
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert option in err
    assert "--stt-models" in err


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "env_var", ["STT_EXTRA_BODY", "TTS_EXTRA_BODY", "STT_REALTIME_EXTRA_BODY", "TTS_REALTIME_EXTRA_BODY"]
)
async def test_main_help_ignores_invalid_extra_body_env(monkeypatch, capsys, env_var):
    monkeypatch.setenv(env_var, "{bad")
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        await main()
    assert exc_info.value.code == 0
    assert "--stt-extra-body" in capsys.readouterr().out


INVALID_ENV_VALUES = [
    ("STT_BACKEND", "bogus", "--stt-backend"),
    ("TTS_BACKEND", "bogus", "--tts-backend"),
    ("STT_TEMPERATURE", "hot", "--stt-temperature"),
    ("TTS_SPEED", "fast", "--tts-speed"),
    ("TTS_SPEED", "inf", "--tts-speed"),
    ("TTS_GAIN_DB", "nan", "--tts-gain-db"),
    ("TTS_GAIN_DB", "61", "--tts-gain-db"),
    ("TTS_PEAK_LIMIT_DBFS", "inf", "--tts-peak-limit-dbfs"),
    ("TTS_PEAK_LIMIT_DBFS", "0.1", "--tts-peak-limit-dbfs"),
    ("TTS_STREAMING_MIN_WORDS", "two", "--tts-streaming-min-words"),
    ("TTS_STREAMING_MAX_CHARS", "many", "--tts-streaming-max-chars"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("env_var", "value", "option"), INVALID_ENV_VALUES)
async def test_main_help_ignores_invalid_env(monkeypatch, capsys, env_var, value, option):
    """Test --help works whatever the environment holds."""
    monkeypatch.setenv(env_var, value)
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        await main()
    assert exc_info.value.code == 0
    assert option in capsys.readouterr().out


@pytest.mark.asyncio
@pytest.mark.parametrize(("env_var", "value", "option"), INVALID_ENV_VALUES)
async def test_main_reports_invalid_env_as_a_usage_error(monkeypatch, capsys, env_var, value, option):
    """Test an invalid environment value names its option instead of ending in a traceback."""
    monkeypatch.setenv(env_var, value)
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--stt-models", "whisper-1"])
    with pytest.raises(SystemExit) as exc_info:
        await main()
    assert exc_info.value.code == 2
    assert option in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_cli_overrides_invalid_env(monkeypatch):
    """Test an explicit option wins over an invalid environment value for the same setting."""
    monkeypatch.setenv("TTS_SPEED", "fast")
    monkeypatch.setenv("TTS_STREAMING_MIN_WORDS", "two")

    kwargs = await _run_main_and_capture_handler_kwargs(
        monkeypatch, "--tts-speed", "1.25", "--tts-streaming-min-words", "3"
    )

    assert kwargs["tts_speed"] == 1.25
    assert kwargs["tts_streaming_min_words"] == 3


@pytest.mark.asyncio
async def test_main_reads_numeric_settings_from_env(monkeypatch):
    """Test numeric environment values still reach the handler, converted like their options."""
    monkeypatch.setenv("TTS_SPEED", "1.25")
    monkeypatch.setenv("STT_TEMPERATURE", "0.5")
    monkeypatch.setenv("TTS_STREAMING_MAX_CHARS", "120")
    monkeypatch.setenv("TTS_GAIN_DB", "8")
    monkeypatch.setenv("TTS_PEAK_LIMIT_DBFS", "-2.5")

    kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch)

    assert (kwargs["tts_speed"], kwargs["stt_temperature"], kwargs["tts_streaming_max_chars"]) == (1.25, 0.5, 120)
    assert (kwargs["tts_gain_db"], kwargs["tts_peak_limit_dbfs"]) == (8.0, -2.5)


@pytest.mark.asyncio
async def test_main_tts_gain_defaults_and_cli_override(monkeypatch):
    defaults = await _run_main_and_capture_handler_kwargs(monkeypatch)
    assert (defaults["tts_gain_db"], defaults["tts_peak_limit_dbfs"]) == (0.0, -1.0)

    monkeypatch.setenv("TTS_GAIN_DB", "bad")
    monkeypatch.setenv("TTS_PEAK_LIMIT_DBFS", "inf")
    kwargs = await _run_main_and_capture_handler_kwargs(
        monkeypatch, "--tts-gain-db", "6", "--tts-peak-limit-dbfs", "-3"
    )
    assert (kwargs["tts_gain_db"], kwargs["tts_peak_limit_dbfs"]) == (6.0, -3.0)


@pytest.mark.asyncio
async def test_main_rejects_a_non_finite_speed_option(monkeypatch, capsys):
    """Test a speed no request can carry fails at startup rather than at every synthesis."""
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--tts-models", "gpt-4o-mini-tts", "--tts-speed", "nan"])
    with pytest.raises(SystemExit) as exc_info:
        await main()
    assert exc_info.value.code == 2
    assert "expected a finite number" in capsys.readouterr().err


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "env_var", ["STT_EXTRA_BODY", "TTS_EXTRA_BODY", "STT_REALTIME_EXTRA_BODY", "TTS_REALTIME_EXTRA_BODY"]
)
@pytest.mark.parametrize("value", ["", " ", "\n"])
async def test_main_whitespace_extra_body_env_is_unset(monkeypatch, env_var, value):
    monkeypatch.setenv(env_var, value)
    kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch)
    assert kwargs[env_var.lower()] is None


@pytest.fixture(autouse=True)
def _clean_config_env(monkeypatch):
    """Keep proxy settings exported in the developer's shell out of main(); tests set the ones they need."""
    for env_var in list(os.environ):
        if env_var.startswith(WYOMING_CONFIG_ENV_PREFIXES):
            monkeypatch.delenv(env_var)


@pytest.mark.asyncio
async def test_main_rejects_non_object_stt_extra_body_env(monkeypatch, capsys):
    monkeypatch.setenv("STT_EXTRA_BODY", '["not-an-object"]')
    monkeypatch.setattr(sys, "argv", ["wyoming_openai"])

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "Invalid STT extra body: expected a JSON object" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_rejects_invalid_tts_extra_body_cli(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--tts-extra-body", '{"stream":'])

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "Invalid TTS extra body" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_rejects_invalid_stt_response_format_before_server_start(monkeypatch, capsys):
    async def fake_factory(*args, **kwargs):
        return _FakeClient()

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: _CapturingServer()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--stt-models",
            "whisper-1",
            "--stt-extra-body",
            '{"response_format":"text"}',
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "STT extra_body response_format must be one of 'json'" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_rejects_non_boolean_stt_stream_override_before_server_start(monkeypatch, capsys):
    async def fake_factory(*args, **kwargs):
        return _FakeClient()

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: _CapturingServer()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--stt-models",
            "whisper-1",
            "--stt-extra-body",
            '{"stream":"yes"}',
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "STT extra_body stream must be a boolean" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_rejects_tts_transport_override_before_server_start(monkeypatch, capsys):
    async def fake_factory(*args, **kwargs):
        return _FakeClient()

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: _CapturingServer()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--tts-models",
            "tts-1",
            "--tts-voices",
            "alloy",
            "--tts-extra-body",
            '{"stream":true}',
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "TTS extra_body does not support overriding 'stream'" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_validates_tts_extra_body_before_client_creation(monkeypatch, capsys):
    def unexpected_factory():
        async def should_not_be_called(*args, **kwargs):
            raise AssertionError("client factory should not be created for invalid extra_body")

        return should_not_be_called

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(unexpected_factory),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--tts-models",
            "tts-1",
            "--tts-voices",
            "alloy",
            "--tts-extra-body",
            '{"stream":true}',
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "TTS extra_body does not support overriding 'stream'" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_allows_invalid_unused_tts_extra_body_when_voice_discovery_returns_none(monkeypatch):
    async def fake_factory(*args, **kwargs):
        return _FakeClient()

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: _CapturingServer()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--stt-models",
            "whisper-1",
            "--tts-models",
            "tts-1",
            "--tts-extra-body",
            '{"stream":true}',
        ],
    )

    await main()


async def _advertised_tts_voices(monkeypatch, client, *cli_args):
    """Run main() with a fake TTS backend and return (name, description) of every voice the server advertises."""
    server = _CapturingServer()

    async def fake_factory(*args, **kwargs):
        return client

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: server),
    )
    for env_var in (
        "STT_MODELS",
        "STT_STREAMING_MODELS",
        "STT_REALTIME_MODELS",
        "STT_BACKEND",
        "STT_EXTRA_BODY",
        "TTS_MODELS",
        "TTS_STREAMING_MODELS",
        "TTS_VOICES",
        "TTS_BACKEND",
        "TTS_EXTRA_BODY",
        "TTS_CONCURRENT_REQUESTS",
    ):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--tts-models", "tts-1", *cli_args])

    await main()

    assert len(server.handlers) == 1
    info = server.handlers[0]._wyoming_info
    return [(voice.name, voice.description) for program in info.tts for voice in program.voices]


@pytest.mark.asyncio
async def test_main_keeps_voice_names_as_descriptions_by_default(monkeypatch):
    monkeypatch.delenv("TTS_VOICE_LABELS", raising=False)

    voices = await _advertised_tts_voices(monkeypatch, _FakeClient(), "--tts-voices", "alloy", "echo")

    assert voices == [("alloy", "alloy"), ("echo", "echo")]


@pytest.mark.asyncio
async def test_main_applies_tts_voice_labels_from_cli(monkeypatch):
    monkeypatch.delenv("TTS_VOICE_LABELS", raising=False)

    voices = await _advertised_tts_voices(
        monkeypatch, _FakeClient(), "--tts-voices", "alloy", "echo", "--tts-voice-labels", '{"alloy": "Allie"}'
    )

    assert voices == [("alloy", "Allie"), ("echo", "echo")]


@pytest.mark.asyncio
async def test_main_applies_tts_voice_labels_from_env(monkeypatch):
    monkeypatch.setenv("TTS_VOICE_LABELS", '{"echo": "Echo (low)"}')

    voices = await _advertised_tts_voices(monkeypatch, _FakeClient(), "--tts-voices", "alloy", "echo")

    assert voices == [("alloy", "alloy"), ("echo", "Echo (low)")]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["", " ", "\n"])
async def test_main_ignores_blank_tts_voice_labels_env(monkeypatch, value):
    monkeypatch.setenv("TTS_VOICE_LABELS", value)

    voices = await _advertised_tts_voices(monkeypatch, _FakeClient(), "--tts-voices", "alloy")

    assert voices == [("alloy", "alloy")]


@pytest.mark.asyncio
async def test_main_applies_tts_voice_labels_to_voices_listed_by_the_backend(monkeypatch):
    class VoiceListingClient(_FakeClient):
        async def list_supported_voices(
            self, model_names, streaming_model_names, languages, *, realtime_model_names=None
        ):
            voices = ["alloy", "echo"]
            return create_tts_voices(model_names, streaming_model_names, voices, "http://tts.test", languages)

    monkeypatch.delenv("TTS_VOICE_LABELS", raising=False)

    voices = await _advertised_tts_voices(
        monkeypatch, VoiceListingClient(), "--tts-voice-labels", '{"alloy": "Allie"}'
    )

    assert voices == [("alloy", "Allie"), ("echo", "echo")]


@pytest.mark.asyncio
async def test_main_rejects_invalid_tts_voice_labels(monkeypatch, capsys):
    monkeypatch.delenv("TTS_VOICE_LABELS", raising=False)
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--tts-voice-labels", '{"alloy": 3}'])

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "label for 'alloy' must be a non-empty string" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_rejects_invalid_tts_voice_labels_env(monkeypatch, capsys):
    monkeypatch.setenv("TTS_VOICE_LABELS", "not json")
    monkeypatch.setattr(sys, "argv", ["wyoming_openai"])

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "Invalid TTS voice labels" in capsys.readouterr().err


class _FakeClient:
    def __init__(self):
        self.backend: main_module.OpenAIBackend | None = None
        self.is_official_openai = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    async def list_supported_voices(self, *args, **kwargs):
        return []


class _CapturingServer:
    def __init__(self, connections=1):
        self.handlers = []
        self.connections = connections

    async def run(self, handler_factory):
        for _ in range(self.connections):
            self.handlers.append(handler_factory(Mock(name="reader"), Mock(name="writer")))


@pytest.mark.asyncio
async def test_main_allows_unused_tts_response_format_in_stt_only_mode(monkeypatch):
    async def fake_factory(*args, **kwargs):
        return _FakeClient()

    for env_var in ("TTS_MODELS", "TTS_STREAMING_MODELS", "TTS_VOICES"):
        monkeypatch.delenv(env_var, raising=False)

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: _CapturingServer()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--stt-models",
            "whisper-1",
            "--tts-extra-body",
            '{"response_format":"mp3"}',
        ],
    )

    await main()


@pytest.mark.asyncio
async def test_main_allows_unused_stt_response_format_in_tts_only_mode(monkeypatch):
    async def fake_factory(*args, **kwargs):
        return _FakeClient()

    for env_var in ("STT_MODELS", "STT_STREAMING_MODELS", "STT_REALTIME_MODELS"):
        monkeypatch.delenv(env_var, raising=False)

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: _CapturingServer()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--tts-models",
            "tts-1",
            "--tts-voices",
            "alloy",
            "--stt-extra-body",
            '{"response_format":"text"}',
        ],
    )

    await main()


@pytest.mark.asyncio
async def test_main_skips_tts_client_creation_in_stt_only_mode(monkeypatch):
    server = _CapturingServer()
    factory_calls = []

    async def fake_factory(*args, **kwargs):
        factory_calls.append(kwargs)
        return _FakeClient()

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: server),
    )
    for env_var in ("TTS_MODELS", "TTS_STREAMING_MODELS", "TTS_VOICES"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--stt-models",
            "whisper-1",
        ],
    )

    await main()

    assert len(factory_calls) == 1
    assert len(server.handlers) == 1
    assert server.handlers[0]._stt_client is not None
    assert server.handlers[0]._tts_client is None


@pytest.mark.asyncio
async def test_main_skips_stt_client_creation_in_tts_only_mode(monkeypatch):
    server = _CapturingServer()
    factory_calls = []

    async def fake_factory(*args, **kwargs):
        factory_calls.append(kwargs)
        return _FakeClient()

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: server),
    )
    for env_var in ("STT_MODELS", "STT_STREAMING_MODELS", "STT_REALTIME_MODELS"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--tts-models",
            "tts-1",
            "--tts-voices",
            "alloy",
        ],
    )

    await main()

    assert len(factory_calls) == 1
    assert len(server.handlers) == 1
    assert server.handlers[0]._stt_client is None
    assert server.handlers[0]._tts_client is not None


@pytest.mark.asyncio
async def test_main_configures_realtime_stt_models(monkeypatch):
    server = _CapturingServer()

    async def fake_factory(*args, **kwargs):
        return _FakeClient()

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: server),
    )
    for env_var in ("TTS_MODELS", "TTS_STREAMING_MODELS", "TTS_VOICES"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--stt-realtime-models",
            "gpt-realtime-whisper",
        ],
    )

    await main()

    assert len(server.handlers) == 1
    handler = server.handlers[0]
    assert handler._stt_client is not None
    assert handler._tts_client is None
    assert handler._stt_realtime_models == {"gpt-realtime-whisper"}


@pytest.mark.asyncio
async def test_main_treats_tts_realtime_models_as_tts_models(monkeypatch):
    server = _CapturingServer()
    listed = {}

    class _VoiceListingClient(_FakeClient):
        async def list_supported_voices(self, *args, **kwargs):
            listed["args"] = args
            listed["kwargs"] = kwargs
            return []

    async def fake_factory(*args, **kwargs):
        return _VoiceListingClient()

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: server),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--tts-realtime-models",
            "gpt-realtime-2.1-mini",
        ],
    )

    await main()

    assert listed["args"][0] == ["gpt-realtime-2.1-mini"]
    assert listed["kwargs"]["realtime_model_names"] == ["gpt-realtime-2.1-mini"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "official", "expected_voices", "expect_backend_warning"),
    [
        (main_module.OpenAIBackend.OPENAI, True, ["alloy"], False),
        # A proxy in front of OpenAI is classed as OPENAI without being the official API
        (main_module.OpenAIBackend.OPENAI, False, ["alloy", "fable"], True),
        (main_module.OpenAIBackend.SPEACHES, False, ["alloy", "fable"], True),
    ],
)
async def test_main_realtime_tts_voice_filter_and_warnings(
    monkeypatch, caplog, backend, official, expected_voices, expect_backend_warning
):
    server = _CapturingServer()

    async def fake_factory(*args, **kwargs):
        client = _FakeClient()
        client.backend = backend
        client.is_official_openai = official
        return client

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(main_module.AsyncServer, "from_uri", staticmethod(lambda uri: server))
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--tts-realtime-models",
            "gpt-realtime-2.1-mini",
            "--tts-voices",
            "alloy",
            "fable",
            "--tts-speed",
            "3.0",
            "--tts-extra-body",
            '{"lang_code":"en"}',
            "--tts-realtime-extra-body",
            '{"reasoning":{"effort":"low"}}',
            "--tts-gain-db",
            "6",
        ],
    )

    with caplog.at_level("WARNING"):
        await main()

    handler = server.handlers[0]
    assert [voice.name for voice in handler._wyoming_info.tts[0].voices] == expected_voices
    assert handler._tts_extra_body == {"lang_code": "en"}
    assert handler._tts_realtime_extra_body == {"reasoning": {"effort": "low"}}
    assert "Realtime TTS speed must be between" in caplog.text
    assert ("must implement /v1/realtime" in caplog.text) is expect_backend_warning
    # Every TTS model is a Realtime one, so the speech API body goes unused, but not the output gain
    assert "TTS extra body is set but unused" in caplog.text
    assert "TTS output gain is set but unused" not in caplog.text
    assert handler._tts_gain_db == 6


@pytest.mark.asyncio
async def test_main_rejects_incompatible_realtime_extra_body(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--tts-realtime-models",
            "gpt-realtime-2.1-mini",
            "--tts-realtime-extra-body",
            '{"audio":{"output":{"format":{"type":"audio/pcmu"}}}}',
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "audio.output.format" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_allows_unused_tts_realtime_extra_body_in_stt_only_mode(monkeypatch, caplog):
    """Test a Realtime TTS body is not validated without TTS, like the other bodies, only reported as unused."""

    async def fake_factory(*args, **kwargs):
        return _FakeClient()

    for env_var in ("TTS_MODELS", "TTS_STREAMING_MODELS", "TTS_REALTIME_MODELS", "TTS_VOICES"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI, "create_autodetected_factory", staticmethod(lambda: fake_factory)
    )
    monkeypatch.setattr(main_module.AsyncServer, "from_uri", staticmethod(lambda uri: _CapturingServer()))
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--stt-models",
            "whisper-1",
            "--tts-realtime-extra-body",
            '{"model":"x"}',
            "--tts-gain-db",
            "6",
        ],
    )

    with caplog.at_level("WARNING"):
        await main()

    assert "TTS Realtime extra body is set but unused" in caplog.text
    assert "TTS output gain is set but unused: no TTS models are configured" in caplog.text


@pytest.mark.asyncio
async def test_main_rejects_incompatible_realtime_extra_body_without_realtime_models(monkeypatch, capsys):
    """Test a Realtime extra body is validated even when no Realtime models would use it."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["wyoming_openai", "--tts-models", "gpt-4o-mini-tts", "--tts-realtime-extra-body", '{"model":"x"}'],
    )

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "'model'" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_warns_about_unused_realtime_extra_bodies(monkeypatch, caplog):
    """Test Realtime extra bodies without Realtime models are reported instead of silently ignored."""
    server = _CapturingServer()

    async def fake_factory(*args, **kwargs):
        return _FakeClient()

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI, "create_autodetected_factory", staticmethod(lambda: fake_factory)
    )
    monkeypatch.setattr(main_module.AsyncServer, "from_uri", staticmethod(lambda uri: server))
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--stt-models",
            "whisper-1",
            "--stt-realtime-extra-body",
            '{"keywords":["Wyoming"]}',
            "--tts-models",
            "gpt-4o-mini-tts",
            "--tts-voices",
            "alloy",
            "--tts-extra-body",
            '{"lang_code":"en"}',
            "--tts-realtime-extra-body",
            '{"reasoning":{"effort":"low"}}',
        ],
    )

    with caplog.at_level("WARNING"):
        await main()

    assert "TTS Realtime extra body is set but unused" in caplog.text
    assert "STT Realtime extra body is set but unused" in caplog.text
    # A speech API model is configured, so its extra body is in use
    assert "TTS extra body is set but unused" not in caplog.text
    assert "STT extra body is set but unused" not in caplog.text


@pytest.mark.asyncio
async def test_main_rejects_realtime_tts_model_left_without_voices(monkeypatch, capsys):
    async def fake_factory(*args, **kwargs):
        client = _FakeClient()
        client.backend = main_module.OpenAIBackend.OPENAI
        client.is_official_openai = True
        return client

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["wyoming_openai", "--tts-realtime-models", "gpt-realtime-2.1-mini", "--tts-voices", "onyx", "nova"],
    )

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "onyx" in error
    assert "marin" in error


@pytest.mark.asyncio
async def test_main_keeps_configured_voices_for_realtime_models_off_the_official_api(monkeypatch, caplog):
    """Test a server that only counts as OPENAI by default is not blocked over voice names it may offer itself."""
    server = _CapturingServer()

    async def fake_factory(*args, **kwargs):
        client = _FakeClient()
        client.backend = main_module.OpenAIBackend.OPENAI
        client.is_official_openai = False
        return client

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(main_module.AsyncServer, "from_uri", staticmethod(lambda uri: server))
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["wyoming_openai", "--tts-realtime-models", "gpt-realtime-2.1-mini", "--tts-voices", "onyx", "nova"],
    )

    with caplog.at_level("WARNING"):
        await main()

    handler = server.handlers[0]
    assert [voice.name for voice in handler._wyoming_info.tts[0].voices] == ["onyx", "nova"]
    assert "is not the official OpenAI API" in caplog.text


@pytest.mark.asyncio
async def test_main_passes_stt_realtime_extra_body(monkeypatch, caplog):
    server = _CapturingServer()

    async def fake_factory(*args, **kwargs):
        return _FakeClient()

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(main_module.AsyncServer, "from_uri", staticmethod(lambda uri: server))
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setenv("STT_REALTIME_EXTRA_BODY", '{"keywords":["Wyoming"]}')
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wyoming_openai",
            "--stt-realtime-models",
            "gpt-live-transcribe",
            "--stt-extra-body",
            '{"temperature":0.2}',
        ],
    )

    with caplog.at_level("WARNING"):
        await main()

    handler = server.handlers[0]
    assert handler._stt_extra_body == {"temperature": 0.2}
    assert handler._stt_realtime_extra_body == {"keywords": ["Wyoming"]}
    # The only STT model is a Realtime one, so the /v1/audio/transcriptions body goes unused
    assert "STT extra body is set but unused" in caplog.text


async def _run_main_and_capture_handler_kwargs(monkeypatch, *cli_args, backend=None):
    """
    Run main() against fake backends, detected as backend, and return the keyword arguments the handler factory was
    configured with.
    """
    created = []

    async def fake_factory(*args, **kwargs):
        client = _FakeClient()
        client.backend = backend
        return client

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(
        main_module.AsyncServer,
        "from_uri",
        staticmethod(lambda uri: _CapturingServer()),
    )
    monkeypatch.setattr(main_module, "OpenAIEventHandler", lambda *args, **kwargs: created.append(kwargs))
    for env_var in ("TTS_MODELS", "TTS_STREAMING_MODELS", "TTS_VOICES"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--stt-models", "whisper-1", *cli_args])

    await main()

    assert len(created) == 1
    return created[0]


@pytest.mark.asyncio
async def test_main_defaults_tts_concurrent_requests_to_three(monkeypatch):
    monkeypatch.delenv("TTS_CONCURRENT_REQUESTS", raising=False)

    handler_kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch)

    assert handler_kwargs["tts_limit"].limit == 3


@pytest.mark.asyncio
async def test_main_treats_empty_tts_concurrent_requests_env_as_unset(monkeypatch):
    monkeypatch.setenv("TTS_CONCURRENT_REQUESTS", "")

    handler_kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch)

    assert handler_kwargs["tts_limit"].limit == 3


@pytest.mark.asyncio
async def test_main_reads_tts_concurrent_requests_from_env(monkeypatch):
    monkeypatch.setenv("TTS_CONCURRENT_REQUESTS", "2")

    handler_kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch)

    assert handler_kwargs["tts_limit"].limit == 2


@pytest.mark.asyncio
async def test_main_cli_tts_concurrent_requests_overrides_env(monkeypatch):
    monkeypatch.setenv("TTS_CONCURRENT_REQUESTS", "2")

    handler_kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch, "--tts-concurrent-requests", "4")

    assert handler_kwargs["tts_limit"].limit == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["env", "cli"])
async def test_main_tts_concurrent_requests_zero_means_no_limit(monkeypatch, source):
    """As for STT_CONCURRENT_REQUESTS, 0 lifts the limit rather than being rejected."""
    if source == "env":
        monkeypatch.setenv("TTS_CONCURRENT_REQUESTS", "0")
        handler_kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch)
    else:
        monkeypatch.delenv("TTS_CONCURRENT_REQUESTS", raising=False)
        handler_kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch, "--tts-concurrent-requests", "0")

    assert handler_kwargs["tts_limit"].limit == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["-1", "two", "1.5"])
async def test_main_rejects_invalid_tts_concurrent_requests_cli(monkeypatch, capsys, value):
    monkeypatch.delenv("TTS_CONCURRENT_REQUESTS", raising=False)
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--tts-concurrent-requests", value])

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "--tts-concurrent-requests: expected a whole number of at least 0" in capsys.readouterr().err


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["-1", "two"])
async def test_main_rejects_invalid_tts_concurrent_requests_env(monkeypatch, capsys, value):
    monkeypatch.setenv("TTS_CONCURRENT_REQUESTS", value)
    monkeypatch.setattr(sys, "argv", ["wyoming_openai"])

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "--tts-concurrent-requests: expected a whole number of at least 0" in capsys.readouterr().err


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["0", "2"])
@pytest.mark.parametrize("source", ["env", "cli"])
async def test_main_warns_about_a_tts_limit_without_tts(monkeypatch, caplog, source, value):
    """A TTS limit given explicitly, even 0, is reported when only STT is configured."""
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    if source == "env":
        monkeypatch.setenv("TTS_CONCURRENT_REQUESTS", value)
        cli_args = ()
    else:
        monkeypatch.delenv("TTS_CONCURRENT_REQUESTS", raising=False)
        cli_args = ("--tts-concurrent-requests", value)

    with caplog.at_level(logging.WARNING):
        await _run_main_and_capture_handler_kwargs(monkeypatch, *cli_args)

    assert "TTS concurrent requests is set but unused: TTS is not configured" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["0", "2"])
async def test_main_warns_about_an_stt_limit_without_stt(monkeypatch, caplog, value):
    """An STT limit given explicitly, even 0, is reported when only TTS is configured."""
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setenv("STT_CONCURRENT_REQUESTS", value)

    with caplog.at_level(logging.WARNING):
        await _advertised_tts_voices(monkeypatch, _FakeClient(), "--tts-voices", "alloy")

    assert "STT concurrent requests is set but unused: STT is not configured" in caplog.text


@pytest.mark.asyncio
async def test_main_warns_about_concurrency_limits_when_nothing_is_requested(monkeypatch, caplog):
    """The early exit without any models still reports the limits that were given."""
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setenv("STT_CONCURRENT_REQUESTS", "2")
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--tts-concurrent-requests", "0"])

    with caplog.at_level(logging.WARNING):
        await main()

    assert "STT concurrent requests is set but unused" in caplog.text
    assert "TTS concurrent requests is set but unused" in caplog.text
    assert "No STT or TTS models specified" in caplog.text


@pytest.mark.asyncio
async def test_main_reports_requested_tts_without_voices_and_its_unused_limit(monkeypatch, caplog):
    """TTS requested but without any voice to offer is told apart from no models at all."""

    class _VoicelessClient(_FakeClient):
        async def list_supported_voices(self, *args, **kwargs):
            return []

    async def fake_factory(*args, **kwargs):
        return _VoicelessClient()

    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI, "create_autodetected_factory", staticmethod(lambda: fake_factory)
    )
    monkeypatch.setattr(main_module.AsyncServer, "from_uri", staticmethod(lambda uri: _CapturingServer()))
    for env_var in ("STT_MODELS", "STT_STREAMING_MODELS", "STT_REALTIME_MODELS", "TTS_VOICES", "TTS_STREAMING_MODELS"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(
        sys, "argv", ["wyoming_openai", "--tts-models", "tts-1", "--tts-concurrent-requests", "2"]
    )

    with caplog.at_level(logging.WARNING):
        await main()

    assert "TTS concurrent requests is set but unused" in caplog.text
    assert "None of the specified STT or TTS models can be offered" in caplog.text
    assert "No STT or TTS models specified" not in caplog.text


@pytest.mark.asyncio
async def test_main_does_not_warn_about_concurrency_limits_left_at_their_defaults(monkeypatch, caplog):
    """The defaults are not a setting, so an STT-only or TTS-only server reports neither limit."""
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.delenv("STT_CONCURRENT_REQUESTS", raising=False)
    monkeypatch.delenv("TTS_CONCURRENT_REQUESTS", raising=False)

    with caplog.at_level(logging.WARNING):
        # TTS-only first: the STT-only run replaces the handler class for the rest of the test
        await _advertised_tts_voices(monkeypatch, _FakeClient(), "--tts-voices", "alloy")
        await _run_main_and_capture_handler_kwargs(monkeypatch)

    assert "concurrent requests is set but unused" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(("env_value", "expected"), [(None, 3), ("", 3), ("0", 0)])
async def test_main_defaults_stt_concurrent_requests_to_three(monkeypatch, env_value, expected):
    """STT, like TTS, allows 3 requests across all connections by default; 0 lifts the limit."""
    if env_value is None:
        monkeypatch.delenv("STT_CONCURRENT_REQUESTS", raising=False)
    else:
        monkeypatch.setenv("STT_CONCURRENT_REQUESTS", env_value)

    handler_kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch)

    assert handler_kwargs["stt_limit"].limit == expected


@pytest.mark.asyncio
async def test_main_reads_stt_concurrent_requests_from_env(monkeypatch):
    monkeypatch.setenv("STT_CONCURRENT_REQUESTS", "2")

    handler_kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch)

    stt_limit = handler_kwargs["stt_limit"]
    assert isinstance(stt_limit, ConcurrencyLimit)
    assert stt_limit.limit == 2


@pytest.mark.asyncio
async def test_main_cli_stt_concurrent_requests_overrides_env(monkeypatch):
    monkeypatch.setenv("STT_CONCURRENT_REQUESTS", "2")

    handler_kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch, "--stt-concurrent-requests", "1")

    assert handler_kwargs["stt_limit"].limit == 1


@pytest.mark.asyncio
async def test_main_cli_stt_concurrent_requests_zero_overrides_env_limit(monkeypatch):
    monkeypatch.setenv("STT_CONCURRENT_REQUESTS", "2")

    handler_kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch, "--stt-concurrent-requests", "0")

    assert handler_kwargs["stt_limit"].limit == 0


@pytest.mark.asyncio
async def test_main_gives_every_connection_the_same_limits(monkeypatch):
    """The handler factory hands each connection's handler the one server-wide STT and TTS limit, not a copy."""
    server = _CapturingServer(connections=2)

    async def fake_factory(*args, **kwargs):
        return _FakeClient()

    monkeypatch.setattr(
        main_module.CustomAsyncOpenAI,
        "create_autodetected_factory",
        staticmethod(lambda: fake_factory),
    )
    monkeypatch.setattr(main_module.AsyncServer, "from_uri", staticmethod(lambda uri: server))
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    for env_var in (
        "TTS_MODELS", "TTS_STREAMING_MODELS", "TTS_VOICES", "STT_CONCURRENT_REQUESTS", "TTS_CONCURRENT_REQUESTS"
    ):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(
        sys, "argv", ["wyoming_openai", "--stt-models", "whisper-1", "--stt-concurrent-requests", "1"]
    )

    await main()

    first, second = server.handlers
    assert first._stt_limit is second._stt_limit
    assert first._stt_limit.limit == 1
    assert first._tts_limit is second._tts_limit
    assert first._tts_limit.limit == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["-1", "two", "1.5"])
async def test_main_rejects_invalid_stt_concurrent_requests_cli(monkeypatch, capsys, value):
    monkeypatch.delenv("STT_CONCURRENT_REQUESTS", raising=False)
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--stt-concurrent-requests", value])

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "--stt-concurrent-requests: expected a whole number of at least 0" in capsys.readouterr().err


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["-1", "two"])
async def test_main_rejects_invalid_stt_concurrent_requests_env(monkeypatch, capsys, value):
    monkeypatch.setenv("STT_CONCURRENT_REQUESTS", value)
    monkeypatch.setattr(sys, "argv", ["wyoming_openai"])

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "--stt-concurrent-requests: expected a whole number of at least 0" in capsys.readouterr().err


# Logging configuration


def _capture_basic_config(monkeypatch):
    """Intercept logging.basicConfig so a test never rewrites the root logger's real handlers."""
    configured = {}
    monkeypatch.setattr(main_module.logging, "basicConfig", lambda **kwargs: configured.update(kwargs))
    return configured


def _close_captured_handlers(configured):
    """Release the file handles of handlers that never reached the real root logger."""
    for handler in configured.get("handlers", []):
        handler.close()


def test_configure_logging_rotates_the_log_file(tmp_path, monkeypatch):
    configured = _capture_basic_config(monkeypatch)
    log_path = tmp_path / "logs" / "wyoming_openai.log"

    main_module.configure_logging("DEBUG", str(log_path), max_bytes=256, backup_count=1)

    assert configured["level"] == logging.DEBUG
    file_handler = next(handler for handler in configured["handlers"] if isinstance(handler, RotatingFileHandler))
    assert file_handler.maxBytes == 256
    assert file_handler.backupCount == 1

    logger = logging.getLogger("test_configure_logging_rotates_the_log_file")
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    logger.addHandler(file_handler)
    try:
        for index in range(20):
            logger.info("entry %02d %s", index, "x" * 40)
    finally:
        logger.removeHandler(file_handler)
        _close_captured_handlers(configured)

    assert (tmp_path / "logs" / "wyoming_openai.log.1").exists()
    assert log_path.stat().st_size <= 256


def test_configure_logging_defaults_to_rotating_the_log_file(tmp_path, monkeypatch):
    configured = _capture_basic_config(monkeypatch)

    try:
        main_module.configure_logging("INFO", str(tmp_path / "wyoming_openai.log"))

        file_handler = next(handler for handler in configured["handlers"] if isinstance(handler, RotatingFileHandler))
        assert file_handler.maxBytes == DEFAULT_LOG_MAX_BYTES
        assert file_handler.backupCount == DEFAULT_LOG_BACKUP_COUNT
    finally:
        _close_captured_handlers(configured)


def test_configure_logging_prunes_backups_above_the_configured_count(tmp_path, monkeypatch):
    configured = _capture_basic_config(monkeypatch)
    log_path = tmp_path / "wyoming_openai.log"
    for index in range(1, 6):
        log_path.with_name(f"{log_path.name}.{index}").write_text("stale", encoding="utf-8")
    unrelated = log_path.with_name(f"{log_path.name}.keep")
    unrelated.write_text("not a numbered backup", encoding="utf-8")

    try:
        main_module.configure_logging("INFO", str(log_path), max_bytes=1024, backup_count=2)
    finally:
        _close_captured_handlers(configured)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "wyoming_openai.log",
        "wyoming_openai.log.1",
        "wyoming_openai.log.2",
        "wyoming_openai.log.keep",
    ]


def test_configure_logging_keeps_old_backups_when_rotation_is_disabled(tmp_path, monkeypatch):
    configured = _capture_basic_config(monkeypatch)
    log_path = tmp_path / "wyoming_openai.log"
    stale = log_path.with_name(f"{log_path.name}.3")
    stale.write_text("kept", encoding="utf-8")

    try:
        main_module.configure_logging("INFO", str(log_path), max_bytes=0, backup_count=1)
    finally:
        _close_captured_handlers(configured)

    assert stale.exists()


def test_configure_logging_without_log_file_only_logs_to_the_stream(monkeypatch):
    configured = _capture_basic_config(monkeypatch)

    main_module.configure_logging("INFO")

    assert [type(handler) for handler in configured["handlers"]] == [logging.StreamHandler]


def test_configure_logging_rejects_an_unknown_level():
    with pytest.raises(ValueError, match="Invalid log level"):
        main_module.configure_logging("VERBOSE")


@pytest.mark.asyncio
async def test_main_passes_default_log_rotation_options(monkeypatch):
    calls = []
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: calls.append((args, kwargs)))

    await _run_main_and_capture_handler_kwargs(monkeypatch)

    assert calls == [
        (
            ("INFO", None),
            {"max_bytes": DEFAULT_LOG_MAX_BYTES, "backup_count": DEFAULT_LOG_BACKUP_COUNT, "secrets": ANY},
        )
    ]


@pytest.mark.asyncio
async def test_main_reads_log_rotation_from_env(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: calls.append((args, kwargs)))
    log_path = tmp_path / "wyoming_openai.log"
    monkeypatch.setenv("WYOMING_LOG_FILE", str(log_path))
    monkeypatch.setenv("WYOMING_LOG_MAX_BYTES", "4096")
    monkeypatch.setenv("WYOMING_LOG_BACKUP_COUNT", "2")

    await _run_main_and_capture_handler_kwargs(monkeypatch)

    assert calls == [(("INFO", str(log_path)), {"max_bytes": 4096, "backup_count": 2, "secrets": ANY})]


@pytest.mark.asyncio
async def test_main_cli_log_rotation_overrides_env(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: calls.append((args, kwargs)))
    log_path = tmp_path / "wyoming_openai.log"
    monkeypatch.setenv("WYOMING_LOG_MAX_BYTES", "4096")
    monkeypatch.setenv("WYOMING_LOG_BACKUP_COUNT", "2")

    await _run_main_and_capture_handler_kwargs(
        monkeypatch,
        "--log-file",
        str(log_path),
        "--log-max-bytes",
        "2048",
        "--log-backup-count",
        "3",
    )

    assert calls == [(("INFO", str(log_path)), {"max_bytes": 2048, "backup_count": 3, "secrets": ANY})]


@pytest.mark.asyncio
async def test_main_allows_disabling_log_rotation(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: calls.append((args, kwargs)))

    await _run_main_and_capture_handler_kwargs(
        monkeypatch, "--log-file", str(tmp_path / "wyoming_openai.log"), "--log-max-bytes", "0"
    )

    assert calls[0][1]["max_bytes"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["-1", "two", "1.5"])
async def test_main_rejects_invalid_log_max_bytes(monkeypatch, capsys, value):
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--log-max-bytes", value])

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "--log-max-bytes: expected a whole number of at least 0" in capsys.readouterr().err


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["0", "-1", "two"])
async def test_main_rejects_invalid_log_backup_count(monkeypatch, capsys, value):
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--log-backup-count", value])

    with pytest.raises(SystemExit) as exc_info:
        await main()

    assert exc_info.value.code == 2
    assert "--log-backup-count: expected a whole number of at least 1" in capsys.readouterr().err


def test_configure_logging_keeps_numeric_archives_after_a_gap(tmp_path, monkeypatch):
    configured = _capture_basic_config(monkeypatch)
    log_path = tmp_path / "wyoming_openai.log"
    for suffix in ("1", "2", "3", "20261018"):
        log_path.with_name(f"{log_path.name}.{suffix}").write_text("old", encoding="utf-8")

    try:
        main_module.configure_logging("INFO", str(log_path), max_bytes=1024, backup_count=1)
    finally:
        _close_captured_handlers(configured)

    # .2 and .3 form a contiguous run with the kept .1, but the date-stamped archive after the gap survives
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "wyoming_openai.log",
        "wyoming_openai.log.1",
        "wyoming_openai.log.20261018",
    ]


async def _capture_hass_settings(monkeypatch, *cli_args):
    """Run main() and return the handler's Home Assistant names and prompt budget, and the names started."""
    started = []
    monkeypatch.setattr(main_module.HomeAssistantNames, "start", lambda self: started.append(self))
    kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch, *cli_args)
    return kwargs["stt_hass_names"], kwargs["stt_prompt_budget"], started


@pytest.mark.asyncio
async def test_main_leaves_home_assistant_names_off_without_a_token(monkeypatch):
    names, budget, started = await _capture_hass_settings(monkeypatch)

    assert names is None
    # No limit is assumed: the right one depends on the model
    assert budget is None
    assert started == []


@pytest.mark.asyncio
async def test_main_connects_to_home_assistant_in_the_background_and_closes_the_connection(monkeypatch):
    closed = []

    async def aclose(names):
        closed.append(names)

    monkeypatch.setattr(main_module.HomeAssistantNames, "aclose", aclose)

    names, _, started = await _capture_hass_settings(
        monkeypatch, "--stt-hass-token", "token", "--stt-hass-url", "http://ha:8123", "--stt-prompt-max-chars", "500"
    )

    # Started, not awaited, so the server does not wait for Home Assistant
    assert started == [names]
    assert closed == [names]
    assert names.websocket_url == "ws://ha:8123/api/websocket"


@pytest.mark.asyncio
async def test_main_reads_home_assistant_settings_from_env(monkeypatch):
    monkeypatch.setenv("STT_HASS_TOKEN", "env-token")
    monkeypatch.setenv("STT_HASS_URL", "https://ha.example.com")
    monkeypatch.setenv("STT_PROMPT_MAX_WHISPER_TOKENS", "150")

    names, budget, _ = await _capture_hass_settings(monkeypatch)

    assert names._token == "env-token"
    assert names.websocket_url == "wss://ha.example.com/api/websocket"
    assert budget == PromptBudget(PromptUnit.WHISPER_TOKENS, 150)


@pytest.mark.asyncio
async def test_main_warns_of_a_home_assistant_url_without_a_token(monkeypatch, caplog):
    monkeypatch.delenv("STT_HASS_TOKEN", raising=False)
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)

    with caplog.at_level(logging.WARNING):
        names, _, started = await _capture_hass_settings(monkeypatch, "--stt-hass-url", "http://ha:8123")

    assert names is None
    assert started == []
    assert "is set without --stt-hass-token (STT_HASS_TOKEN)" in caplog.text


@pytest.mark.asyncio
async def test_main_warns_of_a_home_assistant_token_without_a_url(monkeypatch, caplog):
    """Test the proxy starts without names, as the compose examples share a token but not the URL."""
    monkeypatch.setenv("STT_HASS_TOKEN", "secret-token")
    monkeypatch.delenv("STT_HASS_URL", raising=False)
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)

    with caplog.at_level(logging.WARNING):
        names, _, started = await _capture_hass_settings(monkeypatch)

    assert names is None
    assert started == []
    assert "is set without --stt-hass-url (STT_HASS_URL)" in caplog.text
    assert "secret-token" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(("names_on", "warned"), [(True, True), (False, False)])
async def test_main_warns_of_names_for_a_distil_whisper_model(monkeypatch, caplog, names_on, warned):
    """Test a prompt of names is reported as unhelpful for Distil-Whisper, as wyoming-faster-whisper does."""
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    cli_args = ["--stt-models", "Systran/faster-distil-whisper-small.en", "--stt-prompt-max-whisper-tokens", "200"]

    with caplog.at_level(logging.WARNING):
        await _run_main_and_capture_handler_kwargs(
            monkeypatch, *cli_args, *(["--stt-transcript-names"] if names_on else [])
        )

    assert ("looks like a Distil-Whisper model" in caplog.text) is warned


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_args", "backend", "warned"),
    [
        # STT_PROMPT, of 34 characters and 7 Whisper tokens, takes the whole budget but for a name's worth
        (["--stt-prompt-max-whisper-tokens", "7"], None, True),
        (["--stt-prompt-max-chars", "36"], None, True),
        # A budget with room for a name, or no limit
        (["--stt-prompt-max-whisper-tokens", "8"], None, False),
        (["--stt-prompt-max-chars", "37"], None, False),
        (["--stt-prompt-max-whisper-tokens", "0"], None, False),
        (["--stt-prompt-max-chars", "0"], None, False),
        # Keywords, which leave STT_PROMPT out of their budget, are the only place the names go
        (["--stt-prompt-max-chars", "36", "--stt-models", "gpt-transcribe"], "OPENAI", False),
        (["--stt-prompt-max-chars", "36", "--stt-models", "gpt-transcribe", "whisper-1"], "OPENAI", True),
        # On another backend the same model gets the names in its prompt
        (["--stt-prompt-max-chars", "36", "--stt-models", "gpt-transcribe"], "SPEACHES", True),
    ],
)
async def test_main_warns_when_stt_prompt_leaves_no_room_for_names(monkeypatch, caplog, cli_args, backend, warned):
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    prompt = ["--stt-prompt", "Smart home commands for the house."]

    with caplog.at_level(logging.WARNING):
        await _run_main_and_capture_handler_kwargs(
            monkeypatch,
            "--stt-transcript-names",
            *prompt,
            *cli_args,
            backend=main_module.OpenAIBackend[backend] if backend else None,
        )

    assert ("leaves no room for a name" in caplog.text) is warned


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("option", "variable", "unit"),
    [
        ("--stt-prompt-max-chars", "STT_PROMPT_MAX_CHARS", PromptUnit.CHARS),
        ("--stt-prompt-max-whisper-tokens", "STT_PROMPT_MAX_WHISPER_TOKENS", PromptUnit.WHISPER_TOKENS),
    ],
)
async def test_main_reads_the_prompt_budget(monkeypatch, option, variable, unit):
    """Test either limit is read from the CLI and the environment, and 0, which sets no limit, is not taken as unset."""
    _, budget, _ = await _capture_hass_settings(monkeypatch, option, "300")
    assert budget == PromptBudget(unit, 300)
    _, budget, _ = await _capture_hass_settings(monkeypatch, option, "0")
    assert budget == PromptBudget(unit, 0)

    monkeypatch.setenv(variable, "0")
    _, budget, _ = await _capture_hass_settings(monkeypatch)
    assert budget == PromptBudget(unit, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_args", "warned"),
    [
        # Names asked for, and no limit to add them within
        (["--stt-transcript-names"], True),
        (["--stt-hass-token", "t", "--stt-hass-url", "http://ha:8123"], True),
        # A limit, of either kind
        (["--stt-transcript-names", "--stt-prompt-max-chars", "500"], False),
        (["--stt-transcript-names", "--stt-prompt-max-whisper-tokens", "0"], False),
        # No names asked for, so nothing to say about them: neither here nor with a token that lacks its URL
        ([], False),
        (["--stt-hass-token", "t"], False),
    ],
)
async def test_main_warns_of_names_without_a_limit_and_adds_none(monkeypatch, caplog, cli_args, warned):
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)

    with caplog.at_level(logging.WARNING):
        names, budget, started = await _capture_hass_settings(monkeypatch, *cli_args)

    assert ("turned on without a limit, so none are added" in caplog.text) is warned
    if warned:
        # Home Assistant is not connected to for names that would not be used
        assert (names, budget, started) == (None, None, [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_args", "loaded"),
    [
        # Read at startup, so the first transcription does not wait for it, when it is going to be used
        (["--stt-transcript-names", "--stt-prompt-max-whisper-tokens", "200"], True),
        (["--stt-prompt-max-whisper-tokens", "200"], False),
        # Nothing is counted without a limit
        (["--stt-transcript-names", "--stt-prompt-max-whisper-tokens", "0"], False),
        (["--stt-transcript-names", "--stt-prompt-max-chars", "500"], False),
        (["--stt-transcript-names"], False),
    ],
)
async def test_main_reads_whispers_vocabulary_at_startup_when_names_are_counted_with_it(monkeypatch, cli_args, loaded):
    load_vocabulary = Mock()
    monkeypatch.setattr(main_module, "load_vocabulary", load_vocabulary)

    await _capture_hass_settings(monkeypatch, *cli_args)

    assert load_vocabulary.called is loaded


@pytest.mark.asyncio
async def test_main_says_nothing_of_names_without_stt_or_of_a_model_that_gets_none(monkeypatch, caplog):
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)

    # Names without a limit are not added, so a Distil-Whisper model is not warned about
    with caplog.at_level(logging.WARNING):
        await _run_main_and_capture_handler_kwargs(
            monkeypatch, "--stt-models", "Systran/faster-distil-whisper-small.en", "--stt-transcript-names"
        )
    assert "turned on without a limit" in caplog.text
    assert "looks like a Distil-Whisper model" not in caplog.text

    # A server without STT has no prompt to add names to
    caplog.clear()
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--stt-transcript-names"])
    with caplog.at_level(logging.WARNING):
        await main()
    assert "No STT or TTS models specified" in caplog.text
    assert "turned on without a limit" not in caplog.text


@pytest.mark.asyncio
async def test_main_reads_the_prompt_budget_from_the_environment(monkeypatch, capsys):
    # A blank value is unset, as for the other settings, so the other limit can be given
    monkeypatch.setenv("STT_PROMPT_MAX_CHARS", " ")
    monkeypatch.setenv("STT_PROMPT_MAX_WHISPER_TOKENS", "120")
    _, budget, _ = await _capture_hass_settings(monkeypatch)
    assert budget == PromptBudget(PromptUnit.WHISPER_TOKENS, 120)

    # Both set is refused, whichever way each was given
    monkeypatch.setenv("STT_PROMPT_MAX_CHARS", "500")
    for cli_args in ([], ["--stt-prompt-max-whisper-tokens", "200"]):
        monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--stt-models", "whisper-1", *cli_args])
        with pytest.raises(SystemExit) as exc_info:
            await main()
        assert exc_info.value.code == 2
        assert "set only one of them" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_warns_of_a_limit_too_small_for_a_name_without_blaming_a_prompt(monkeypatch, caplog):
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)

    with caplog.at_level(logging.WARNING):
        await _run_main_and_capture_handler_kwargs(monkeypatch, "--stt-transcript-names", "--stt-prompt-max-chars", "1")

    assert "There is no room for a name in the limit (characters: 1)" in caplog.text
    assert "--stt-prompt (STT_PROMPT) leaves" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_args", "backend", "blamed"),
    [
        # A prompt of nothing but spaces takes no room, so it is not what leaves none
        (["--stt-prompt", "  ", "--stt-prompt-max-chars", "1"], None, "There is"),
        # A limit too small for any name leaves a model that takes keywords without names too
        (["--stt-prompt-max-chars", "1", "--stt-models", "gpt-transcribe"], "OPENAI", "There is"),
        (["--stt-prompt", "Smart home.", "--stt-prompt-max-chars", "13"], None, "--stt-prompt (STT_PROMPT) leaves"),
    ],
)
async def test_main_says_what_leaves_no_room_for_a_name(monkeypatch, caplog, cli_args, backend, blamed):
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)

    with caplog.at_level(logging.WARNING):
        await _run_main_and_capture_handler_kwargs(
            monkeypatch,
            "--stt-transcript-names",
            *cli_args,
            backend=main_module.OpenAIBackend[backend] if backend else None,
        )

    assert f"{blamed} no room for a name in the limit" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_args", "warned"),
    [
        (["--stt-transcript-names", "--stt-prompt-max-whisper-tokens", "223"], False),
        (["--stt-transcript-names", "--stt-prompt-max-whisper-tokens", "224"], True),
        (["--stt-transcript-names", "--stt-prompt-max-whisper-tokens", "0"], False),
        # A limit that is set while names are off is not reported
        (["--stt-prompt-max-whisper-tokens", "224"], False),
    ],
)
async def test_main_warns_of_more_whisper_tokens_than_whisper_keeps(monkeypatch, caplog, cli_args, warned):
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)

    with caplog.at_level(logging.WARNING):
        await _capture_hass_settings(monkeypatch, *cli_args)

    assert ("Whisper keeps at most 223 prompt tokens" in caplog.text) is warned


@pytest.mark.asyncio
async def test_main_makes_no_names_connection_and_no_url_warning_without_stt_models(monkeypatch, caplog):
    """Test Home Assistant settings without any STT model are reported once, as unused, and nothing connects."""
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    names_class = Mock()
    monkeypatch.setattr(main_module, "HomeAssistantNames", names_class)

    hass = ["--stt-hass-token", "t", "--stt-hass-url", "http://ha:8123"]
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", *hass, "--stt-prompt-max-chars", "500"])
    with caplog.at_level(logging.WARNING):
        await main()
    assert not names_class.called
    assert "Home Assistant token is set but unused" in caplog.text

    caplog.clear()
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--stt-hass-url", "http://ha:8123"])
    with caplog.at_level(logging.WARNING):
        await main()
    assert "is set without --stt-hass-token" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_args", "message"),
    [
        (["--stt-hass-token", "t", "--stt-hass-url", "ftp://ha"], "Home Assistant URL must be"),
        (["--stt-prompt-max-chars", "-1"], "--stt-prompt-max-chars"),
        (["--stt-prompt-max-chars", "lots"], "--stt-prompt-max-chars"),
        (["--stt-prompt-max-whisper-tokens", "-1"], "--stt-prompt-max-whisper-tokens"),
        (["--stt-prompt-max-whisper-tokens", "2.5"], "--stt-prompt-max-whisper-tokens"),
        # Two ways to set one limit, even when both say none
        (["--stt-prompt-max-chars", "500", "--stt-prompt-max-whisper-tokens", "200"], "set only one of them"),
        (["--stt-prompt-max-chars", "0", "--stt-prompt-max-whisper-tokens", "0"], "set only one of them"),
        (["--stt-transcript-names", "maybe"], "--stt-transcript-names"),
    ],
)
async def test_main_rejects_invalid_home_assistant_settings(monkeypatch, capsys, cli_args, message):
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--stt-models", "whisper-1", *cli_args])
    with pytest.raises(SystemExit) as exc_info:
        await main()
    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.asyncio
async def test_main_warns_about_an_unused_home_assistant_token(monkeypatch, caplog):
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--stt-hass-token", "t"])
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    with caplog.at_level(logging.WARNING):
        await main()
    assert "Home Assistant token is set but unused" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cli_args", "env", "expected"),
    [
        # Off unless asked for, since a client's names would otherwise change the prompt without a config change
        ([], None, False),
        (["--stt-transcript-names"], None, True),
        (["--stt-transcript-names", "false"], "true", False),
        ([], "true", True),
        ([], "0", False),
    ],
)
async def test_main_reads_whether_to_use_transcript_names(monkeypatch, cli_args, env, expected):
    if env is not None:
        monkeypatch.setenv("STT_TRANSCRIPT_NAMES", env)

    kwargs = await _run_main_and_capture_handler_kwargs(monkeypatch, *cli_args)

    assert kwargs["stt_transcript_names"] is expected


@pytest.mark.asyncio
async def test_main_rejects_an_invalid_transcript_names_environment_value(monkeypatch, capsys):
    monkeypatch.setenv("STT_TRANSCRIPT_NAMES", "sometimes")
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--stt-models", "whisper-1"])
    with pytest.raises(SystemExit) as exc_info:
        await main()
    assert exc_info.value.code == 2
    assert "expected true or false, got 'sometimes'" in capsys.readouterr().err
