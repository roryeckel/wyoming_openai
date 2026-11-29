"""Tests that a credential in the configuration does not reach the log, what the server prints, or Wyoming clients."""

import http.server
import logging
import os
import subprocess
import sys
import threading
from unittest.mock import Mock

import pytest
from conftest import WYOMING_CONFIG_ENV_PREFIXES

import wyoming_openai.__main__ as main_module
from wyoming_openai.compatibility import CustomAsyncOpenAI
from wyoming_openai.utilities import parse_api_key, parse_base_url, public_url, without_url_credentials

SECRET = "fakesecret"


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
    env = {name: value for name, value in os.environ.items() if not name.startswith(WYOMING_CONFIG_ENV_PREFIXES)}
    env["no_proxy"] = "127.0.0.1"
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
        assert f"HTTP Request: GET http://127.0.0.1:{port}/v1" in text
        assert "Failed to fetch /audio/voices" in text
        assert "Wyoming OpenAI stopped on an error" in text
        assert text.count("HTTPStatusError: Client error '404") == 2
        assert [line for line in text.splitlines() if SECRET in line] == []
    # The request itself still had them
    path, headers = received[0]
    assert SECRET in path or headers["Authorization"] == "Basic dXNlcjpmYWtlc2VjcmV0"


@pytest.mark.asyncio
async def test_main_leaves_url_credentials_out_of_the_info_event(monkeypatch):
    """The URLs are the attribution of every model and voice, which each Wyoming client that asks is sent."""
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
    for name in [name for name in os.environ if name.startswith(WYOMING_CONFIG_ENV_PREFIXES)]:
        monkeypatch.delenv(name)
    url = f"http://user:{SECRET}@127.0.0.1:1/v1?api-key={SECRET}"
    monkeypatch.setattr(
        sys,
        "argv",
        ["wyoming_openai", "--stt-models", "a", "--stt-streaming-models", "b", "--stt-realtime-models", "c"]
        + ["--tts-models", "d", "--tts-streaming-models", "e", "--tts-voices", "voice"]
        + ["--stt-backend", "OPENAI", "--tts-backend", "OPENAI", "--stt-openai-url", url, "--tts-openai-url", url],
    )

    await main_module.main()

    assert [client["base_url"] for client in clients] == [url, url]
    sent = str(infos[0].event().data)
    assert "http://127.0.0.1:1/v1" in sent
    assert SECRET not in sent


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("GET http://user:pw@host:80/v1/models", "GET http://host:80/v1/models"),
        ("GET http://token@host/v1", "GET http://host/v1"),
        ("GET https://user:p@w:'x@host/v1", "GET https://host/v1"),
        ("wss://user:pw@host/v1/realtime?model=m", "wss://host/v1/realtime?..."),
        ("socks5://user:pw@proxy:1080", "socks5://proxy:1080"),
        ("GET http://host/v1?api-key=x models", "GET http://host/v1?... models"),
        ("http://a:b@one/ http://c:d@two/?e=f", "http://one/ http://two/?..."),
        ("http://one/,http://c:d@two/", "http://one/,http://two/"),
        ("http://host/v1/audio/speech", "http://host/v1/audio/speech"),
        ("http://host/users/me@example.com", "http://host/users/me@example.com"),
        ("me@example.com asked why?", "me@example.com asked why?"),
        ("", ""),
    ],
)
def test_without_url_credentials(text, expected):
    assert without_url_credentials(text) == expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://host:80/v1", "http://host:80/v1"),
        ("http://user:my p@ss@host:80/v1", "http://host:80/v1"),
        ("https://host/v1?api-key=x", "https://host/v1"),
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


@pytest.mark.parametrize(
    ("value", "expected"),
    [("sk-key", "sk-key"), ("sk-key\n", "sk-key"), (" \tsk-key\r\n", "sk-key"), ("two words", "two words"), (" ", "")],
)
def test_parse_api_key_strips_whitespace(value, expected):
    assert parse_api_key(value) == expected


async def _refusal(monkeypatch, capsys, *cli_args):
    """All that main() prints when it refuses its arguments."""
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", *cli_args])
    with pytest.raises(SystemExit) as exc_info:
        await main_module.main()
    assert exc_info.value.code == 2
    return "".join(capsys.readouterr())


@pytest.mark.asyncio
@pytest.mark.parametrize("option", ["--stt-openai-key", "--tts-openai-key"])
@pytest.mark.parametrize("separator", ["\n", "\r\n", "\v", "\f", "\0"])
async def test_main_refuses_a_key_with_a_line_break_without_printing_it(monkeypatch, capsys, option, separator):
    printed = await _refusal(monkeypatch, capsys, option, f"{SECRET}{separator}{SECRET}")

    assert f"argument {option}: must not contain a line break or a NUL character" in printed
    assert SECRET not in printed


@pytest.mark.parametrize("url", ["http://host/v1", "http://user:pw@host:80/v1?a=b", "http://[::1]:8000/v1", ""])
def test_parse_base_url_keeps_the_url(url):
    assert parse_base_url(url) == url


@pytest.mark.asyncio
@pytest.mark.parametrize("option", ["--stt-openai-url", "--tts-openai-url"])
@pytest.mark.parametrize("password", [f"{SECRET}#x", f"{SECRET}/x", f"{SECRET}?x"])
async def test_main_refuses_a_url_with_an_unescaped_password_without_printing_it(
    monkeypatch, capsys, option, password
):
    """The host part of such a URL ends inside the password, whose start is taken for a port."""
    printed = await _refusal(monkeypatch, capsys, option, f"http://user:{password}@127.0.0.1:1/v1")

    assert f"argument {option}: not a valid URL" in printed
    assert SECRET not in printed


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
        assert [handler.format(record) for handler in configured["handlers"]] == ["INFO:httpx2:GET http://host/"] * 2
    finally:
        for handler in configured["handlers"]:
            handler.close()
