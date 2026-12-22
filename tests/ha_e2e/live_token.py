"""Write a Home Assistant access token for the live stack's proxies, which turns their names on.

Run it with the live stack up, then recreate the proxies with the file it writes (tests/README.md, "Live Home
Assistant Tests"):

    python tests/ha_e2e/live_token.py

The token belongs to the administrator the harness creates when it onboards the stack's Home Assistant. It is never
printed, and it goes with the stack's volume.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ha_e2e.config import load_live_settings  # noqa: E402
from ha_e2e.ha_api import create_long_lived_token, ensure_session  # noqa: E402

LOGGER = logging.getLogger("ha_e2e.live_token")

TOKEN_VARIABLE = "HA_LIVE_HASS_TOKEN"


def write_token(path: Path, token: str) -> None:
    """Write a compose env file holding the token, readable only by its owner."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        file.write(f"{TOKEN_VARIABLE}={token}\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = load_live_settings()
    path = settings.state_dir / "hass.env"
    write_token(path, create_long_lived_token(settings, ensure_session(settings)))
    LOGGER.info("Wrote %s to %s", TOKEN_VARIABLE, path)


if __name__ == "__main__":
    main()
