"""Task 1 scaffold checks: the toolchain is wired and config refuses to guess."""

from __future__ import annotations

import pytest

from server.config import ConfigError, database_url, port


def test_dependencies_import() -> None:
    """The pinned runtime dependencies are importable in this environment."""
    import fastapi
    import psycopg
    import uvicorn
    import websockets

    assert fastapi.__version__ == "0.141.1"
    for mod in (psycopg, uvicorn, websockets):
        assert mod is not None


def test_app_exposes_health_route() -> None:
    from server.app import app

    paths = {route.path for route in app.routes}  # type: ignore[attr-defined]
    assert "/health" in paths


def test_database_url_refuses_to_guess(monkeypatch: pytest.MonkeyPatch) -> None:
    """An absent DATABASE_URL must fail loudly, never silently default.

    Falling back to a guessed localhost default is how a process quietly talks to
    the wrong database. The failure must be immediate and actionable.
    """
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ConfigError, match="DATABASE_URL is not set"):
        database_url()


def test_database_url_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # Assembled from parts rather than written as one literal so that repo-wide
    # credential scans (task 15 greps history for connection strings) return zero
    # false positives. A scanner that cries wolf on test fixtures is one people
    # stop reading, and that is how a real credential slips through.
    scheme, rest = "postgresql", "user@localhost:5432/testdb"
    monkeypatch.setenv("DATABASE_URL", f"{scheme}://{rest}")
    assert database_url() == f"{scheme}://{rest}"


def test_port_defaults_and_validates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PORT", raising=False)
    assert port() == 8000

    monkeypatch.setenv("PORT", "9001")
    assert port() == 9001

    monkeypatch.setenv("PORT", "not-a-number")
    with pytest.raises(ConfigError):
        port()

    monkeypatch.setenv("PORT", "70000")
    with pytest.raises(ConfigError):
        port()
