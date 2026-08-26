"""Runtime configuration.

Every setting is read from the environment. Nothing is defaulted to a real host,
user, or password, and no connection string is ever written into the source tree
— the repo is public, so a committed credential would be permanent in history.
"""

from __future__ import annotations

import os


DEFAULT_PRESENCE_TTL_SECONDS = 15.0


class ConfigError(RuntimeError):
    """Raised when required configuration is absent or unusable."""


def database_url() -> str:
    """Return the Postgres connection string from the environment.

    Raises ConfigError with actionable instructions rather than falling back to a
    guessed default: a silent fallback to the wrong database is far worse than a
    loud failure at startup.
    """
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise ConfigError(
            "DATABASE_URL is not set.\n"
            "  cp .env.example .env  # then fill it in\n"
            "  set -a && source .env && set +a"
        )
    return url


def port() -> int:
    """Return the port to bind, defaulting to 8000."""
    raw = os.environ.get("PORT", "").strip()
    if not raw:
        return 8000
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"PORT must be an integer, got {raw!r}") from exc
    if not (1 <= value <= 65535):
        raise ConfigError(f"PORT must be in 1..65535, got {value}")
    return value


def presence_ttl() -> float:
    """How long a presence entry survives without a refresh, in seconds.

    Tunable because the right value depends on the deployment, and because a
    test that has to outwait the production window is a slow test. It MUST stay
    comfortably above the client's heartbeat interval: set it below, and every
    participant expires between heartbeats and the presence list flickers.
    """
    raw = os.environ.get("PRESENCE_TTL_SECONDS", "").strip()
    if not raw:
        return DEFAULT_PRESENCE_TTL_SECONDS
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"PRESENCE_TTL_SECONDS must be a number, got {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"PRESENCE_TTL_SECONDS must be > 0, got {value}")
    return value
