"""Tests that a credential in the configuration does not reach the log, what the server prints, or Wyoming clients."""

import http.server
import logging
import os
import re
import subprocess
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from unittest.mock import Mock

import pytest
from conftest import WYOMING_CONFIG_ENV_PREFIXES

import wyoming_openai.__main__ as main_module
from wyoming_openai.compatibility import CustomAsyncOpenAI
from wyoming_openai.utilities import public_url, validate_base_url, without_url_credentials

SECRET = "fakesecret"


@pytest.fixture(autouse=True)
def default_configuration(monkeypatch):
    for name in [name for name in os.environ if name.startswith(WYOMING_CONFIG_ENV_PREFIXES)]:
        monkeypatch.delenv(name)


@pytest.fixture
def failing_backend():
    """An HTTP server that answers every request with a 404. Yields its port and the headers of each request."""
    received = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - the name http.server looks for
            received.append((self.path, self.headers))
            self.send_error(404)

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server.server_address[1], received
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _run_server(log_path, *cli_args):
    """Run the server as a user does, until it exits by itself. Returns its exit code and all it logged or printed."""
    env = os.environ | {"no_proxy": "127.0.0.1"}
    process = subprocess.run(
        [sys.executable, "-m", "wyoming_openai", "--uri", "tcp://127.0.0.1:0", "--log-file", str(log_path), *cli_args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=20,
    )
    log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    return process.returncode, process.stdout, log


@pytest.mark.parametrize("level", ["INFO", "DEBUG"])
@pytest.mark.parametrize("url", [f"http://user:{SECRET}@127.0.0.1:%d/v1", f"http://127.0.0.1:%d/v1?api-key={SECRET}"])
def test_server_leaves_url_credentials_out_of_the_log_and_a_crash(tmp_path, failing_backend, url, level):
    """Listing the voices logs each request, then its failure with a traceback, and then ends the startup with it."""
    port, received = failing_backend

    returncode, printed, log = _run_server(
        tmp_path / "wyoming_openai.log",
        *("--log-level", level, "--tts-models", "kokoro", "--tts-backend", "KOKORO_FASTAPI"),
        *("--tts-openai-url", url % port),
    )

    assert returncode == 1
    for text in (printed, log):
        assert re.search(rf"HTTP Request: GET http://(\.\.\.@)?127\.0\.0\.1:{port}/v1", text)
        assert "Failed to fetch /audio/voices" in text
        assert "Wyoming OpenAI stopped on an error" in text
        assert text.count("HTTPStatusError: Client error '404") == 2
        assert [line for line in text.splitlines() if SECRET in line] == []
    # The request itself still had them
    path, headers = received[0]
    assert SECRET in path or headers["Authorization"] == "Basic dXNlcjpmYWtlc2VjcmV0"


@pytest.mark.asyncio
async def test_main_leaves_url_credentials_out_of_the_info_event(monkeypatch, caplog):
    """
    The URLs are the attribution of every model and voice, which each Wyoming client that asks is sent. They are the
    configured ones, where a space is not percent-encoded, so the log's own redaction would not find the password.
    """
    caplog.set_level(logging.INFO)
    clients = []
    infos = []

    class FakeClient:
        backend = main_module.OpenAIBackend.OPENAI
        is_official_openai = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

    async def fake_factory(**kwargs):
        clients.append(kwargs)
        return FakeClient()

    class FakeServer:
        async def run(self, handler_factory):
            handler_factory(Mock(), Mock())

    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_module.CustomAsyncOpenAI, "create_backend_factory", lambda backend: fake_factory)
    monkeypatch.setattr(main_module.AsyncServer, "from_uri", lambda uri: FakeServer())
    monkeypatch.setattr(main_module, "OpenAIEventHandler", lambda *args, **kwargs: infos.append(kwargs["info"]))
    url = f"http://user:a {SECRET}@127.0.0.1:1/v1?api-key={SECRET}#{SECRET}"
    monkeypatch.setattr(
        sys,
        "argv",
        ["wyoming_openai", "--stt-models", "a", "--stt-streaming-models", "b", "--stt-realtime-models", "c"]
        + ["--tts-models", "d", "--tts-streaming-models", "e", "--tts-realtime-models", "f", "--tts-voices", "marin"]
        + ["--stt-backend", "OPENAI", "--tts-backend", "OPENAI", "--stt-openai-url", url, "--tts-openai-url", url],
    )

    await main_module.main()

    assert [client["base_url"] for client in clients] == [url, url]
    sent = str(infos[0].event().data)
    assert "http://127.0.0.1:1/v1" in sent
    assert "TTS Realtime models are written for the official OpenAI Realtime API; http://127.0.0.1:1/v1" in caplog.text
    assert SECRET not in sent + caplog.text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("GET http://user:pw@host:80/v1/models", "GET http://...@host:80/v1/models"),
        ("GET http://token@host/v1", "GET http://...@host/v1"),
        ("GET https://user:p@w:'x,[y]@host/v1", "GET https://...@host/v1"),
        ("wss://user:pw@host/v1/realtime?model=m", "wss://...@host/v1/realtime?..."),
        ("socks5://user:pw@proxy:1080", "socks5://...@proxy:1080"),
        ("GET HTTP://host/v1?api-key=x models", "GET HTTP://host/v1?... models"),
        ("http://host/v1#pw@host?x", "http://host/v1#..."),
        ("http://a:b@one/ http://c:d@two/?e=f", "http://...@one/ http://...@two/?..."),
        ("http://one/,http://c:d@two/?e", "http://one/,http://...@two/?..."),
        ('{"url":"http://host","email":"me@example.com"}', '{"url":"http://host","email":"me@example.com"}'),
        ('<a href="http://h/?q">x</a><b>', '<a href="http://h/?...">x</a><b>'),
        ("http://host/v1/audio/speech", "http://host/v1/audio/speech"),
        ("http://host/users/me@example.com", "http://host/users/me@example.com"),
        ("me@example.com asked why? #1", "me@example.com asked why? #1"),
        ("", ""),
    ],
)
def test_without_url_credentials(text, expected):
    assert without_url_credentials(text) == expected


@pytest.mark.parametrize("piece", ["http://", "://", "http://a", "http:/", "?", "@", "http://@", "http://#"])
def test_without_url_credentials_takes_linear_time(piece):
    """A client decides on part of what is logged, so a message it makes long must not block the server."""
    started = time.perf_counter()
    without_url_credentials(piece * (300_000 // len(piece)))

    assert time.perf_counter() - started < 2  # Less than 0.1 seconds, but more than 30 when it is quadratic


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://host:80/v1", "http://host:80/v1"),
        ("http://user:my p@ss@host:80/v1", "http://host:80/v1"),
        ("http://user:p[w]@[::1]:80/v1", "http://[::1]:80/v1"),
        ("https://host/v1?api-key=x", "https://host/v1"),
        ("http://user:12#pw@host/v1", "http://user:12"),
        ("//user:pw@host/v1", "//host/v1"),
        ("://user:pw@host/v1", "://host/v1"),
        ("", ""),
    ],
)
def test_public_url(url, expected):
    assert public_url(url) == expected


@pytest.mark.asyncio
async def test_listed_voices_have_a_public_url():
    async with CustomAsyncOpenAI(base_url=f"http://user:{SECRET}@host/v1?api-key={SECRET}") as client:
        voices = await client.list_supported_voices(["tts-1"], [], ["en"])

    assert {voice.attribution.url for voice in voices} == {"http://host/v1/"}


async def _refusal(monkeypatch, capsys, *cli_args):
    """All that main() prints when it refuses its arguments, as it does before it configures logging."""
    monkeypatch.setattr(main_module, "configure_logging", Mock(side_effect=RuntimeError("past the checks")))
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", *cli_args])
    with pytest.raises(SystemExit) as exc_info:
        await main_module.main()
    assert exc_info.value.code == 2
    return "".join(capsys.readouterr())


@pytest.mark.asyncio
@pytest.mark.parametrize("service", ["stt", "tts"])
@pytest.mark.parametrize("separator", ["\n", "\r\n", "\v", "\f", "\0"])
async def test_main_refuses_a_key_with_a_line_break_without_printing_it(monkeypatch, capsys, service, separator):
    key = f"{SECRET}{separator}{SECRET}"

    printed = await _refusal(monkeypatch, capsys, f"--{service}-models", "m", f"--{service}-openai-key", key)

    assert f"--{service}-openai-key must not contain a line break or a NUL character" in printed
    assert SECRET not in printed


@pytest.mark.asyncio
@pytest.mark.parametrize("service", ["stt", "tts"])
@pytest.mark.parametrize(
    "url",
    [
        # A password with a special character: the host part of the URL ends there, and its start is taken for the port
        f"http://user:{SECRET}#x@127.0.0.1:1/v1",
        f"http://user:{SECRET}/x@127.0.0.1:1/v1",
        f"http://user:{SECRET}?x@127.0.0.1:1/v1",
        # No host, so the user name and password are not recognized
        f"user:{SECRET}@127.0.0.1:1/v1",
        f"http:/user:{SECRET}@127.0.0.1:1/v1",
        f" http://user:{SECRET}@127.0.0.1:1/v1",
        f"http://user:{SECRET}@/v1",
        # The log's redaction would take the URL to end at the quote
        f'http://host"/v1?api-key={SECRET}',
        f'http://[::1%"]/v1?api-key={SECRET}',
    ],
)
async def test_main_refuses_a_url_without_a_valid_host_without_printing_it(monkeypatch, capsys, service, url):
    printed = await _refusal(monkeypatch, capsys, f"--{service}-models", "m", f"--{service}-openai-url", url)

    assert f"--{service}-openai-url must be a URL with a valid host and port" in printed
    assert SECRET not in printed


@pytest.mark.parametrize(
    "url",
    [
        "http://host/v1",
        "http://user:pw@host:80/v1?a=b",
        "http://user:p[w@host/v1",
        "http://user:p@w＃@host/v1",
        "http://user:p@a:b@host/v1",
        "://host/v1",
        "http://[::1]:8000/v1",
        "http://[fe80::1%25eth0]:8000/v1",
        "http://host:/v1",
        "//host/v1",
        "",
        None,
    ],
)
def test_validate_base_url_accepts_what_the_client_does(url):
    if url:
        CustomAsyncOpenAI(base_url=url)

    validate_base_url("--stt-openai-url", url)


@pytest.mark.asyncio
async def test_main_ignores_the_key_and_url_of_a_service_that_is_not_requested(monkeypatch):
    monkeypatch.setattr(main_module, "configure_logging", Mock(side_effect=RuntimeError("past the checks")))
    monkeypatch.setenv("STT_OPENAI_URL", "http://your-host:port/v1")
    monkeypatch.setenv("STT_OPENAI_KEY", "two\nlines")
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--tts-models", "m"])

    with pytest.raises(RuntimeError, match="past the checks"):
        await main_module.main()


def test_server_exits_as_before_when_it_refuses_its_arguments(tmp_path):
    returncode, printed, _ = _run_server(tmp_path / "wyoming_openai.log", "--tts-concurrent-requests", "-1")

    assert returncode == 2
    assert "stopped on an error" not in printed


@pytest.mark.asyncio
async def test_main_passes_keys_without_the_whitespace_around_them(monkeypatch):
    keys = []

    async def stop_at_the_client(**kwargs):
        keys.append(kwargs["api_key"])
        if len(keys) == 2:
            raise SystemExit
        return Mock()

    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_module.CustomAsyncOpenAI, "create_backend_factory", lambda backend: stop_at_the_client)
    monkeypatch.setenv("STT_OPENAI_KEY", f"{SECRET}\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["wyoming_openai", "--stt-models", "a", "--tts-models", "b", "--tts-openai-key", f" {SECRET}2\t"]
        + ["--stt-backend", "OPENAI", "--tts-backend", "OPENAI"],
    )

    with pytest.raises(SystemExit):
        await main_module.main()

    assert keys == [SECRET, f"{SECRET}2"]


def test_configure_logging_formats_every_handler_without_url_credentials(tmp_path, monkeypatch):
    configured = {}
    monkeypatch.setattr(main_module.logging, "basicConfig", lambda **kwargs: configured.update(kwargs))
    main_module.configure_logging("INFO", str(tmp_path / "wyoming_openai.log"))
    record = logging.LogRecord("httpx2", logging.INFO, "", 0, "GET %s", (f"http://user:{SECRET}@host/",), None)

    try:
        assert [handler.format(record) for handler in configured["handlers"]] == [
            "INFO:httpx2:GET http://...@host/"
        ] * 2
    finally:
        for handler in configured["handlers"]:
            handler.close()


def _fail_to_log(tmp_path, monkeypatch, handler_type, record):
    """Have a handler that configure_logging sets up fail on a record, while an error that quotes a URL is handled."""
    configured = {}
    monkeypatch.setattr(main_module.logging, "basicConfig", lambda **kwargs: configured.update(kwargs))
    main_module.configure_logging("INFO", str(tmp_path / "wyoming_openai.log"))
    handler = next(handler for handler in configured["handlers"] if type(handler) is handler_type)
    monkeypatch.setattr(handler, "format", Mock(side_effect=OSError("the disk is full")))
    try:
        raise ValueError(f"failed for url 'http://user:{SECRET}@host/'")
    except ValueError:
        handler.emit(record)
    finally:
        for handler in configured["handlers"]:
            handler.close()


@pytest.mark.parametrize("handler_type", [logging.StreamHandler, RotatingFileHandler])
def test_a_handler_that_cannot_log_leaves_credentials_out_of_its_error(tmp_path, monkeypatch, capsys, handler_type):
    """Logging prints the message and its arguments, and with them every exception that was being handled."""
    error = UnicodeEncodeError("ascii", f"Bearer {SECRET}\u200b", 17, 18, "ordinal not in range(128)")
    record = logging.LogRecord("handler", logging.ERROR, "", 0, "Error: %s", (error,), None)

    _fail_to_log(tmp_path, monkeypatch, handler_type, record)

    printed = capsys.readouterr().err
    assert "--- Logging error ---" in printed
    assert "the disk is full" in printed
    assert "http://...@host/" in printed
    assert "Message: 'Error: %s'" in printed
    assert SECRET not in printed
    assert record.args == (error,)  # Another handler may still log it


class _BrokenStream:
    def write(self, text):
        raise OSError("broken pipe")


@pytest.mark.parametrize("stderr", [None, _BrokenStream()])
def test_a_handler_that_cannot_log_does_not_raise_without_stderr(tmp_path, monkeypatch, stderr):
    monkeypatch.setattr(sys, "stderr", stderr)
    record = logging.LogRecord("handler", logging.ERROR, "", 0, "Error", (), None)

    _fail_to_log(tmp_path, monkeypatch, RotatingFileHandler, record)
