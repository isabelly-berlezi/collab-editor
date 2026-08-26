"""Shared fixtures: a built client and a real server, once per session.

Both are session-scoped because both are expensive and neither carries state
between tests. Document ids are unique per test instead, which is what keeps the
tests independent while the server is shared.
"""

from __future__ import annotations

import socket
import os

# Shorten the presence window for the whole test session, BEFORE the app is
# imported or the server thread starts.
#
# 8 seconds, not 2: it has to stay above the client's 5 second heartbeat, or
# every participant expires between beats and presence flickers for reasons that
# have nothing to do with the code under test. The production default is 15.
os.environ.setdefault("PRESENCE_TTL_SECONDS", "8")

import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn

from server.app import STORE, app

REPO_ROOT = Path(__file__).resolve().parent.parent
CLIENT_DIR = REPO_ROOT / "client"


@pytest.fixture(scope="session")
def built_client() -> Path:
    """Compile the TypeScript client, installing its toolchain if needed.

    The suite builds rather than assuming a build, because `client/dist` is
    generated and gitignored. Task 15's gate is an interviewer cloning fresh and
    running the tests, and a suite that silently tests a stale or absent bundle
    would pass for them while proving nothing.
    """
    if not (CLIENT_DIR / "node_modules").is_dir():
        subprocess.run(
            ["npm", "ci", "--no-audit", "--no-fund"],
            cwd=CLIENT_DIR,
            check=True,
            capture_output=True,
            text=True,
        )
    result = subprocess.run(
        ["npm", "run", "build"], cwd=CLIENT_DIR, capture_output=True, text=True
    )
    if result.returncode != 0:
        pytest.fail(f"client build failed:\n{result.stdout}\n{result.stderr}")

    bundle = CLIENT_DIR / "dist" / "main.js"
    if not bundle.is_file():
        pytest.fail(f"client build produced no {bundle}")
    return CLIENT_DIR / "dist"


@pytest.fixture(scope="session")
def server_address(built_client: Path) -> Iterator[str]:
    """Run the app under uvicorn in a background thread; yield host:port.

    The listening socket is bound here and handed to uvicorn rather than letting
    uvicorn pick a port. Asking the OS for a free port and then binding it in
    another thread leaves a window for something else to take it, and a suite
    that fails once a fortnight on a port race is worse than no suite.
    """
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()

    deadline = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start within 15s")
        time.sleep(0.01)

    yield f"127.0.0.1:{port}"

    server.should_exit = True
    thread.join(timeout=15)


@pytest.fixture(scope="session")
def server_url(server_address: str) -> str:
    """The websocket base, e.g. ws://127.0.0.1:54321"""
    return f"ws://{server_address}"


@pytest.fixture(scope="session")
def http_url(server_address: str) -> str:
    """The HTTP base, e.g. http://127.0.0.1:54321"""
    return f"http://{server_address}"


@pytest.fixture
def doc(request: pytest.FixtureRequest) -> str:
    """A document id unique to each test, and empty when the test starts.

    Two different leaks to close, and the second only appeared once task 9 made
    documents durable.

    WITHIN a run, the hub is process-global and outlives a single test, so a
    shared id would let one test's operations into another's assertions. The
    unique name handles that.

    ACROSS runs, the database outlives the whole session, so a stable name now
    means every run reloads the previous run's document and builds on it. That
    is not hypothetical: enabling persistence turned twenty passing tests red at
    once with doubled text, because each was asserting on its own history plus
    the last run's. A unique name is not enough; the document has to be wiped.
    """
    doc_id = f"doc-{request.node.name}"
    if STORE is not None:
        # By PREFIX, because tests derive further ids from this one, such as
        # f"{doc}-a" and f"{doc}-b" for an isolation test. Wiping only the exact
        # id leaves those behind and they accumulate across runs.
        STORE.delete_documents_with_prefix(doc_id)
    return doc_id
