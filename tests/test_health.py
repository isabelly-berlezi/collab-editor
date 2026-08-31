"""/health tells the truth about the mode the node is actually serving in.

This endpoint was wrong in production, not in theory. The live demo answered

    503 {"status": "misconfigured", "database": false,
         "detail": "DATABASE_URL is not set.\\n  cp .env.example .env  ..."}

while the editor worked perfectly, because `/health` predates the in-memory mode
and did not know an absent DATABASE_URL was a supported way to run. The one
endpoint a recruiter or an uptime check would hit reported the headline project
as broken, and handed a stranger local setup instructions.

Three things are therefore pinned here: the ephemeral mode reports success, a
configured-but-unreachable database is the only thing that reports failure, and
no public body leaks a path, a command, or a database address.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

import pytest

from server.app import STORE, _health_payload
from server.store import Store


# A host that refuses immediately rather than hanging until a connect timeout:
# port 1 on loopback is reserved and nothing listens there, so the failure is
# fast and does not depend on the network.
UNREACHABLE_URL = "postgresql://postgres@127.0.0.1:1/nope"


def _unreachable_store() -> Store:
    """A Store pointed at nothing. Constructing one connects to nothing yet."""
    return Store(UNREACHABLE_URL)


# -- the mode decision ---------------------------------------------------


def test_ephemeral_node_reports_ok_and_names_its_mode() -> None:
    """No database configured is a supported mode, so it answers 200."""
    status, body = _health_payload(None)

    assert status == 200
    assert body["status"] == "ok"
    assert body["mode"] == "ephemeral"
    assert body["database"] is False


def test_ephemeral_node_is_never_reported_as_misconfigured() -> None:
    """The exact regression: the old code called this mode a misconfiguration.

    Pinned by name because "misconfigured" is what the live demo was returning,
    and a rename that quietly reintroduced it would otherwise pass every other
    assertion in this file.
    """
    _, body = _health_payload(None)

    assert body["status"] != "misconfigured"
    assert "detail" not in body, "a healthy node has nothing to explain"


def test_unreachable_database_is_the_one_thing_that_fails() -> None:
    """Configured and not answering is a real fault: 503 degraded."""
    status, body = _health_payload(_unreachable_store())

    assert status == 503
    assert body["status"] == "degraded"
    assert body["mode"] == "durable", "it was asked for durability and cannot give it"
    assert body["database"] is False


def test_reachable_database_reports_durable() -> None:
    """With a real database the report says so, and it is a real round-trip."""
    if STORE is None:
        pytest.skip("no DATABASE_URL configured in this environment")

    status, body = _health_payload(STORE)

    assert status == 200
    assert body["status"] == "ok"
    assert body["mode"] == "durable"
    assert body["database"] is True


def test_ping_is_a_real_round_trip_not_an_assumption() -> None:
    """`ping` reports False for a database that is not there.

    Without this, `_health_payload` could be satisfied by a store that merely
    exists, and the endpoint would be back to reporting "ok" without touching
    its dependency.
    """
    assert _unreachable_store().ping() is False


def test_ping_recovers_rather_than_latching_false() -> None:
    """A failed ping must not poison the store for every later call.

    The failure path closes the cached connection. If it left a broken one
    behind, a node would stay degraded after its database came back and need a
    manual restart.
    """
    if STORE is None:
        pytest.skip("no DATABASE_URL configured in this environment")

    assert STORE.ping() is True
    STORE.close()  # simulate the connection going away underneath us
    assert STORE.ping() is True, "the store should reconnect on demand"


# -- what a public body may not contain ----------------------------------


# A filesystem path: a slash-led run of path characters, not preceded by a
# colon (which would make it part of a URL scheme like postgresql://).
PATH_PATTERN = re.compile(r"(?<![:\w])/[\w.-]+(?:/[\w.-]+)*")

SHELL_MARKERS = ("cp ", "source ", "export ", "set -a", "&&", "$", ".env", "sudo")


def test_failure_body_carries_no_path_and_no_shell_command() -> None:
    """The plan's hard rule, and the sharpest half of the original bug.

    The old 503 body handed a public reader `cp .env.example .env` -- setup
    instructions for a machine they do not have, on an endpoint anyone can
    reach. Whatever the detail says, it may not say that.
    """
    _, body = _health_payload(_unreachable_store())
    text = json.dumps(body)

    found = PATH_PATTERN.search(text)
    assert found is None, f"the public failure body leaks a path: {found!r}"

    for marker in SHELL_MARKERS:
        assert marker not in text, f"the public failure body leaks a shell fragment: {marker!r}"


def test_failure_body_does_not_leak_the_database_address() -> None:
    """psycopg names the host and port it tried. A stranger may not have those.

    Reporting the driver's message verbatim is how an internal hostname ends up
    in a body served to the public internet.
    """
    _, body = _health_payload(_unreachable_store())
    text = json.dumps(body)

    assert "127.0.0.1" not in text
    assert ":1" not in text
    assert "postgres" not in text.lower()
    assert "nope" not in text


# -- over a real HTTP round-trip -----------------------------------------


def test_health_over_http_agrees_with_the_node_it_describes(http_url: str) -> None:
    """R-VERIFY-03: call it, do not read it.

    Asserted against the mode this process is REALLY in, so the test is honest
    whether or not the machine running it has a database -- rather than passing
    for the wrong reason in one of the two configurations.
    """
    try:
        with urllib.request.urlopen(f"{http_url}/health", timeout=10) as response:
            status = response.status
            body = json.loads(response.read())
    except urllib.error.HTTPError as exc:  # pragma: no cover - only on a real fault
        pytest.fail(f"/health returned {exc.code}: {exc.read()!r}")

    assert status == 200
    assert body["status"] == "ok"
    assert body["mode"] == ("durable" if STORE is not None else "ephemeral")
    assert body["database"] is (STORE is not None)
    assert body["version"]
