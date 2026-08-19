"""FastAPI application.

Task 1 scaffold: the process starts, serves the client, and reports whether its
dependencies are actually reachable. The CRDT (task 2), the WebSocket transport
(task 4) and persistence (task 9) land on top of this.
"""

from __future__ import annotations

from pathlib import Path

import psycopg
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import ConfigError, database_url

app = FastAPI(title="collab-editor", version="0.1.0")

CLIENT_DIR = Path(__file__).resolve().parent.parent / "client"


@app.get("/health")
def health() -> JSONResponse:
    """Liveness + dependency check.

    Returns 200 only when Postgres actually answers a query. A health endpoint
    that reports "ok" without touching its dependencies tells you nothing, so
    this one runs a real round-trip and reports the failure verbatim when it
    cannot.
    """
    try:
        with psycopg.connect(database_url(), connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("select 1")
                row = cur.fetchone()
        db_ok = row == (1,)
    except ConfigError as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "misconfigured", "database": False, "detail": str(exc)},
        )
    except psycopg.Error as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "database": False, "detail": str(exc)},
        )

    return JSONResponse(
        status_code=200,
        content={"status": "ok", "database": db_ok, "version": app.version},
    )


# Serve the editor client. Mounted last so it cannot shadow an API route.
if CLIENT_DIR.is_dir():
    app.mount("/", StaticFiles(directory=CLIENT_DIR, html=True), name="client")
