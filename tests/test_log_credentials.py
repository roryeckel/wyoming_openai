"""Tests that a credential in the configuration does not reach the log, what the server prints, or Wyoming clients."""

import asyncio
import base64
import contextlib
import http.server
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from unittest.mock import Mock

import openai
import pytest
from conftest import WYOMING_CONFIG_ENV_PREFIXES
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

import wyoming_openai.__main__ as main_module
from wyoming_openai.compatibility import CustomAsyncOpenAI
from wyoming_openai.home_assistant import HomeAssistantNames
from wyoming_openai.utilities import public_url, validate_base_url, without_credentials, without_url_credentials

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


@pytest.mark.parametrize(
    "piece",
    ["http://", "://", "http://a", "http:/", "?", "@", "http://@", "http://#", "//", "//a"]
    + ["> GET /", "> token", "> token: x", "(b'token", "(b'token', b'", "(b'token', b\\", '"token', '"token": "']
    + ['"a":', "auth=(b", "Illegal header value b", "token"]
    + ["DEBUG:websockets.client:> TEXT ", " [1 bytes", "... [1 bytes"],
)
def test_without_credentials_takes_linear_time(piece):
    """A client decides on part of what is logged, so a message it makes long must not block the server."""
    started = time.perf_counter()
    without_credentials(piece * (300_000 // len(piece)))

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


FAKE_API_KEY = "sk-fake-key-for-the-log-tests"
# As long as a real one, so websockets shortens the frame it is in, leaving 13 characters of its start and 21 of its end
FAKE_TOKEN_START, FAKE_TOKEN_END = "fakestart", "fakeend"
FAKE_TOKEN = FAKE_TOKEN_START + "x" * 160 + FAKE_TOKEN_END


@contextlib.contextmanager
def _configured_logging(level, log_path, secrets=()):
    """Run configure_logging for real, then put back the root logger's handlers and level, which are pytest's."""
    root = logging.getLogger()
    handlers, root_level = root.handlers, root.level
    root.handlers = []  # configure_logging closes the handlers it replaces
    try:
        main_module.configure_logging(level, str(log_path), secrets=secrets)
        yield
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers = handlers
        root.setLevel(root_level)


def _listening_port(server):
    """The port a server bound to port 0 got."""
    return next(iter(server.sockets)).getsockname()[1]


def _log_text(log_path):
    """The log written so far, after checking that it has this server's own DEBUG messages."""
    logging.getLogger("wyoming_openai.handler").debug("a DEBUG message of this server")
    text = log_path.read_text(encoding="utf-8")
    assert "a DEBUG message of this server" in text
    return text


@pytest.mark.asyncio
async def test_debug_log_leaves_out_the_api_key_of_a_realtime_connection(tmp_path, monkeypatch):
    """websockets logs the headers of the request that opens a connection at DEBUG."""
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    received = []

    async def record_authorization(connection):
        received.append(connection.request.headers["Authorization"])
        await connection.wait_closed()

    log_path = tmp_path / "wyoming_openai.log"
    with _configured_logging("DEBUG", log_path):
        async with serve(record_authorization, "127.0.0.1", 0) as server:
            port = _listening_port(server)
            async with CustomAsyncOpenAI(api_key=FAKE_API_KEY, base_url=f"http://127.0.0.1:{port}/v1") as client:
                async with client.realtime.connect(model="gpt-realtime"):
                    pass
        log = _log_text(log_path)

    assert received == [f"Bearer {FAKE_API_KEY}"]
    assert "DEBUG:websockets.client:> Authorization: ...\n" in log
    assert [line for line in log.splitlines() if FAKE_API_KEY in line] == []


@pytest.mark.asyncio
async def test_debug_log_leaves_out_a_websocket_frame_with_a_token(tmp_path):
    """websockets logs the start and end of each text frame at DEBUG, such as Home Assistant's auth message."""
    received = []

    async def record_message(connection):
        received.append(json.loads(await connection.recv()))

    log_path = tmp_path / "wyoming_openai.log"
    with _configured_logging("DEBUG", log_path):
        async with serve(record_message, "127.0.0.1", 0) as server:
            port = _listening_port(server)
            async with connect(f"ws://127.0.0.1:{port}", proxy=None) as connection:
                await connection.send(json.dumps({"type": "auth", "access_token": FAKE_TOKEN}))
                await connection.wait_closed()
        log = _log_text(log_path)

    assert received == [{"type": "auth", "access_token": FAKE_TOKEN}]
    assert """DEBUG:websockets.client:> TEXT '{"type": "auth", "access_token": "... [""" in log


@pytest.mark.asyncio
@pytest.mark.parametrize("encode", [str, str.encode])
async def test_debug_log_leaves_out_a_token_at_the_end_of_a_long_websocket_frame(tmp_path, encode):
    """websockets leaves out the middle of a long frame, and with it the name of the field the token is in."""
    message = json.dumps({"type": "session.updated", "x": "y" * 200, "client_secret": "fakeend"})
    log_path = tmp_path / "wyoming_openai.log"
    with _configured_logging("DEBUG", log_path):
        async with serve(lambda connection: connection.send(encode(message)), "127.0.0.1", 0) as server:
            async with connect(f"ws://127.0.0.1:{_listening_port(server)}", proxy=None) as connection:
                await connection.recv()
        log = _log_text(log_path)

    frame = next(line for line in log.splitlines() if re.match("DEBUG:websockets.client:< (TEXT|BINARY)", line))
    assert frame.endswith(f"... [{len(message)} bytes]")
    for leaked in ("fakeend", b"fakeend".hex(" ")):
        assert leaked not in log
    assert [line for line in log.splitlines() if FAKE_TOKEN_START in line or FAKE_TOKEN_END in line] == []


@pytest.mark.asyncio
async def test_debug_log_leaves_out_an_api_key_that_is_not_a_valid_header(tmp_path, monkeypatch):
    """The HTTP transport logs an error that quotes the header at DEBUG, as for a key with a newline at its end."""
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    log_path = tmp_path / "wyoming_openai.log"
    with _configured_logging("DEBUG", log_path):
        server = await asyncio.start_server(lambda reader, writer: writer.close(), "127.0.0.1", 0)
        async with server:
            port = _listening_port(server)
            client = CustomAsyncOpenAI(
                api_key=f"{FAKE_API_KEY}\n", base_url=f"http://127.0.0.1:{port}/v1", max_retries=0
            )
            async with client:
                with pytest.raises(openai.APIConnectionError) as exc_info:
                    await client.models.list()
        log = _log_text(log_path)

    # The transport's error quotes the key, so it would be in the log if the transport logged it
    assert FAKE_API_KEY in str(exc_info.value.__cause__)
    assert "DEBUG:httpcore2.http11:send_request_headers.failed" in log
    assert [line for line in log.splitlines() if FAKE_API_KEY in line] == []


@pytest.mark.asyncio
async def test_debug_log_leaves_out_the_credentials_of_a_realtime_url(tmp_path, monkeypatch):
    """websockets logs the path of the request that opens a connection, and a password as a second header."""
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    paths = []

    async def record_path(connection):
        paths.append(connection.request.path)
        await connection.wait_closed()

    log_path = tmp_path / "wyoming_openai.log"
    with _configured_logging("DEBUG", log_path):
        async with serve(record_path, "127.0.0.1", 0) as server:
            url = f"http://user:{SECRET}@127.0.0.1:{_listening_port(server)}/v1?api-key={SECRET}"
            async with CustomAsyncOpenAI(api_key=FAKE_API_KEY, base_url=url) as client:
                async with client.realtime.connect(model="gpt-realtime"):
                    pass
        log = _log_text(log_path)

    assert paths == [f"/v1/realtime?api-key={SECRET}&model=gpt-realtime"]
    assert "DEBUG:websockets.client:> GET /v1/realtime?... HTTP/1.1\n" in log
    assert log.count("DEBUG:websockets.client:> Authorization: ...\n") == 2
    for leaked in (SECRET, "dXNlcjpmYWtlc2VjcmV0", FAKE_API_KEY):
        assert leaked not in log


def test_without_credentials_finds_a_key_in_another_and_as_repr_and_json_show_it():
    short, long, odd = "sk-aaaaaaaaaaaaaaaa", "sk-aaaaaaaaaaaaaaaa-longer", "k'ey\\with\"quote\u200b12345"
    text = f"{short} {long} {odd!r} {json.dumps(odd)}"

    assert without_credentials(text, [short, long, odd]) == "... ... '...' \"...\""


@pytest.mark.parametrize(
    ("key", "text", "expected"),
    [
        ("abc123", "invalid key abc123", "invalid key ..."),
        ("abc123", "Bearer abc123, 'abc123' key=abc123.", "Bearer ..., '...' key=...."),
        ("1", "port 10300, key 1", "port 10300, key ..."),
        ("k.y", "key k.y, not kxy", "key ..., not kxy"),
        ("k'y", """{'x': "k'y"}""", """{'x': "..."}"""),
        ("sk-15-character", "wrong: sk-15-character", "wrong: ..."),
        # Where a longer key would be part of a longer word as well
        ("sk-16-characters", "xsk-16-charactersx", "x...x"),
        # A name that a rule goes by: what is censored by it has to be censored first
        ("token", '{"access_token": "abc"}', '{"access_token": "..."}'),
        ("Authorization", "> Authorization: Bearer abc", "> ...: ..."),
        ("GET", "> GET /v1?api-key=abc HTTP/1.1", "> ... /v1?... HTTP/1.1"),
        ("http", "http://user:pw@host/?a=b", "...://...@host/?..."),
    ],
)
def test_without_credentials_finds_a_key_of_any_length(key, text, expected):
    assert without_credentials(text, [key]) == expected


def test_without_credentials_finds_the_longer_of_two_short_keys_first():
    assert without_credentials("abc-1 abc", ["abc", "abc-1"]) == "... ..."


def test_debug_log_leaves_out_a_configured_key_wherever_it_is(tmp_path):
    log_path = tmp_path / "wyoming_openai.log"
    configured, short = "a-made-up-configured-value", "none"
    with _configured_logging("DEBUG", log_path, secrets=[configured, short, "", None]):
        logging.getLogger("a_library_added_later").debug("sending %r and 'none', nonetheless", {"x": configured})
        log = _log_text(log_path)

    assert "DEBUG:a_library_added_later:sending {'x': '...'} and '...', nonetheless\n" in log


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("DEBUG:websockets.client:> authorization: Bearer two words", "DEBUG:websockets.client:> authorization: ..."),
        ("< Set-Cookie: a=b; path=/\n< Date: today", "< Set-Cookie: ...\n< Date: today"),
        ("> X-Goog-Api-Key: x", "> X-Goog-Api-Key: ..."),
        ("> Sec-WebSocket-Version: 13", "> Sec-WebSocket-Version: 13"),
        ("< Location: /v1/realtime/z?api-key=x&model=m", "< Location: /v1/realtime/z?..."),
        (
            """DEBUG:websockets.client:< CONT 'a token' [text, 7 bytes, continued]\nnext...line""",
            "DEBUG:websockets.client:< CONT ... [text, 7 bytes, continued]\nnext...line",
        ),
        ("DEBUG:websockets.client:> BINARY 7b 7d [2 bytes]", "DEBUG:websockets.client:> BINARY ... [2 bytes]"),
        ("DEBUG:websockets.client:< TEXT '{}' [2 bytes]", "DEBUG:websockets.client:< TEXT '{}' [2 bytes]"),
        ("< Location: //user:pw@host/z?x=1", "< Location: //...@host/z?..."),
        ("[(b'Location', b'//user:pw@host/z'), (b'x', b'y')]", "[(b'Location', b'//...@host/z'), (b'x', b'y')]"),
        ("< Location: /v1/realtime/z", "< Location: /v1/realtime/z"),
        ("[(b'Location', b'http://h/?y=1'), (b'cookie', b's=1')]", "[(b'Location', b'http://h/?... (b'cookie', ...)]"),
        ("[(b'csp', b'uri https://h/?x=1'), (b'cookie', b's=1')]", "[(b'csp', b'uri https://h/?... (b'cookie', ...)]"),
        ("[(b'Location', b'/v1/z?api-key=x'), (b'x', b'y')]", "[(b'Location', b'/v1/z?...), (b'x', b'y')]"),
        ("> GET /v1/realtime?model=m HTTP/1.1", "> GET /v1/realtime?... HTTP/1.1"),
        ("[(b'Set-Cookie', b'a=\\'\"b'), (b'date', b'today')]", "[(b'Set-Cookie', ...), (b'date', b'today')]"),
        ("""[(b'cookie', b"a='b"), (b'x', b'y')]""", "[(b'cookie', ...), (b'x', b'y')]"),
        ("setup.started host='h' auth=(b'user', b'pw')", "setup.started host='h' auth=..."),
        ("LocalProtocolError: Illegal header value b'Bearer x y'", "LocalProtocolError: Illegal header value ..."),
        ("""{"access_token":"a\\"b","id":1}""", """{"access_token":"...","id":1}"""),
        ("""TEXT '{"client_secret": "start...""", """TEXT '{"client_secret": "..."""),
        ("""{"total_tokens": 12, "type": "auth"}""", """{"total_tokens": 12, "type": "auth"}"""),
        ("the token: is here, author says", "the token: is here, author says"),
    ],
)
def test_without_credentials(text, expected):
    assert without_credentials(text) == expected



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
        f"http://user:12/{SECRET}@127.0.0.1:1/v1",
        f"http://{SECRET}/x@127.0.0.1:1/v1",
        # No host, so the user name and password are not recognized
        f"user:{SECRET}@127.0.0.1:1/v1",
        f"http:/user:{SECRET}@127.0.0.1:1/v1",
        f" http://user:{SECRET}@127.0.0.1:1/v1",
        f"http://user:{SECRET}@/v1",
        # The log's redaction would take the URL to end at the quote, angle bracket or space
        f'http://host"/v1?api-key={SECRET}',
        f'http://[::1%"]/v1?api-key={SECRET}',
        f"http://[::1%<eth0>]/v1?api-key={SECRET}",
        f"http://[::1%a b]/v1?api-key={SECRET}#x",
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
        "http://host:80/%40scope/v1",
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


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [FAKE_TOKEN, "short"])
async def test_debug_log_leaves_out_the_home_assistant_token_and_password(tmp_path, token):
    """Both as main() configures logging, for a login that Home Assistant rejects with the token in its reply."""
    received = []

    async def reject(websocket):
        await websocket.send(json.dumps({"type": "auth_required"}))
        received.append((json.loads(await websocket.recv()), websocket.request.headers["Authorization"]))
        await websocket.send(json.dumps({"type": "auth_invalid", "message": f"Not a token: {token}"}))

    log_path = tmp_path / "wyoming_openai.log"
    async with serve(reject, "127.0.0.1", 0) as server:
        with _configured_logging("DEBUG", log_path, secrets=[None, None, token]):
            names = HomeAssistantNames(token, f"http://user:{SECRET}%2F@127.0.0.1:{_listening_port(server)}")
            names.start()
            async with asyncio.timeout(5):
                while "Not connecting to Home Assistant" not in (log := _log_text(log_path)):
                    await asyncio.sleep(0.01)
            await names.aclose()

    basic = base64.b64encode(f"user:{SECRET}/".encode()).decode()
    assert received == [({"type": "auth", "access_token": token}, f"Basic {basic}")]
    assert "rejected the access token: Not a token: ..." in log
    assert "> TEXT" in log
    for leaked in (token, FAKE_TOKEN_START, FAKE_TOKEN_END, SECRET, basic):
        assert leaked not in log


@pytest.mark.asyncio
async def test_main_has_the_log_leave_out_the_home_assistant_token(monkeypatch):
    configure_logging = Mock(side_effect=RuntimeError("past the checks"))
    monkeypatch.setattr(main_module, "configure_logging", configure_logging)
    monkeypatch.setenv("STT_HASS_TOKEN", f"{SECRET}\n")
    monkeypatch.setattr(sys, "argv", ["wyoming_openai", "--stt-models", "m", "--stt-hass-url", "http://ha:8123"])

    with pytest.raises(RuntimeError, match="past the checks"):
        await main_module.main()

    # Without the line break a secret file ends in
    assert SECRET in configure_logging.call_args.kwargs["secrets"]


@pytest.mark.asyncio
async def test_main_refuses_a_home_assistant_url_without_printing_it(monkeypatch, capsys):
    url = f"http://user:{SECRET}/x@ha:8123"

    printed = await _refusal(
        monkeypatch, capsys, "--stt-models", "m", "--stt-hass-token", "token", "--stt-hass-url", url
    )

    assert "Home Assistant URL must be an http or https URL with a valid host and port" in printed
    assert SECRET not in printed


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

    secrets = []
    monkeypatch.setattr(main_module, "configure_logging", lambda *args, **kwargs: secrets.extend(kwargs["secrets"]))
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
    assert secrets == [*keys, None]  # No Home Assistant token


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


def test_handlers_that_cannot_log_at_once_leave_stderr_as_it_is(tmp_path, monkeypatch):
    """Each handler has a lock of its own, so handlers can fail at the same time in different threads."""
    configured = {}
    monkeypatch.setattr(main_module.logging, "basicConfig", lambda **kwargs: configured.update(kwargs))
    main_module.configure_logging("INFO", str(tmp_path / "wyoming_openai.log"))
    stderr_seen = []
    stderr = Mock()
    stderr.write.side_effect = lambda text: stderr_seen.append(sys.stderr)
    monkeypatch.setattr(sys, "stderr", stderr)
    # While the first handler formats its error, the second one fails as well
    first, second = configured["handlers"]
    record = logging.LogRecord("handler", logging.ERROR, "", 0, "Error", (), None)

    class Message(str):
        def __repr__(self):
            assert sys.stderr is stderr
            thread = threading.Thread(target=second.handleError, args=(record,))
            thread.start()
            thread.join()
            return "'nested'"

    try:
        first.handleError(logging.LogRecord("handler", logging.ERROR, "", 0, Message("Error"), (), None))
    finally:
        for handler in configured["handlers"]:
            handler.close()

    assert sys.stderr is stderr
    assert stderr_seen == [stderr, stderr]
    assert "Message: 'nested'" in stderr.write.call_args.args[0]


class _BrokenStream:
    def write(self, text):
        raise OSError("broken pipe")


@pytest.mark.parametrize("stderr", [None, _BrokenStream()])
def test_a_handler_that_cannot_log_does_not_raise_without_stderr(tmp_path, monkeypatch, stderr):
    monkeypatch.setattr(sys, "stderr", stderr)
    record = logging.LogRecord("handler", logging.ERROR, "", 0, "Error", (), None)

    _fail_to_log(tmp_path, monkeypatch, RotatingFileHandler, record)
