"""Unit tests for Home Assistant API helpers that do not need a live stack."""

from __future__ import annotations

import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from ha_e2e import ha_api
from ha_e2e.config import load_live_settings
from ha_e2e.live_token import write_token


class _FakeConfigFlowRest:
    """Return scripted responses from the config-flow REST endpoints."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.flow_starts = 0
        self.submissions = 0

    def start_config_flow(self, handler: str) -> dict[str, Any]:
        self.flow_starts += 1
        return {"type": "form", "flow_id": f"flow-{self.flow_starts}"}

    def submit_config_flow(self, flow_id: str, data: dict[str, Any]) -> dict[str, Any]:
        self.submissions += 1
        return self._responses.pop(0)


def test_create_entry_via_flow_retries_connection_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ha_api.time, "sleep", lambda _seconds: None)
    rest: Any = _FakeConfigFlowRest(
        [
            {"type": "form", "errors": {"base": "cannot_connect"}},
            {"type": "create_entry", "result": {"entry_id": "entry-1"}},
        ]
    )

    result = ha_api._create_entry_via_flow(rest, "wyoming", {"host": "proxy", "port": 10300})

    assert result["result"]["entry_id"] == "entry-1"
    assert rest.submissions == 2


def test_live_settings_default_to_the_live_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HA_E2E_BASE_URL", "")
    monkeypatch.setenv("HA_E2E_STT_MODEL", "own-model")

    settings = load_live_settings()

    assert settings.base_url == "http://127.0.0.1:8124"
    assert settings.stt_model == "own-model"


def test_create_long_lived_token_uses_a_new_client_name_and_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []
    closed: list[bool] = []

    class FakeWs:
        def __init__(self, _settings: Any, token: str) -> None:
            assert token == "access"

        def command(self, command_type: str, **kwargs: Any) -> str:
            sent.append({"type": command_type, **kwargs})
            return "long-lived"

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(ha_api, "HaWsClient", FakeWs)
    credentials = ha_api.HarnessCredentials("user", "password", "client", "refresh")
    session = ha_api.HaSession(access_token="access", credentials=credentials)

    for _ in range(2):
        assert ha_api.create_long_lived_token(load_live_settings(), session) == "long-lived"

    assert {command["type"] for command in sent} == {"auth/long_lived_access_token"}
    assert len({command["client_name"] for command in sent}) == 2
    assert closed == [True, True]


def test_write_token_replaces_the_file_and_keeps_it_private(tmp_path: Path) -> None:
    path = tmp_path / "state" / "hass.env"
    write_token(path, "first")
    path.chmod(0o644)

    write_token(path, "second")

    assert path.read_text(encoding="utf-8") == "HA_LIVE_HASS_TOKEN=second\n"
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
