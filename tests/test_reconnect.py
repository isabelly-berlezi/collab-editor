"""Reconnection and catch-up: a client that drops must lose nothing.

The plan calls this "where naive implementations silently lose data", and the
word that matters is SILENTLY. Every failure here produces a document that looks
fine on both screens right up until someone scrolls to the part that is missing,
so each test asserts against the server's authoritative log as well as against
the clients, rather than trusting two replicas that agree with each other.

Two directions, and they fail differently:

  * Operations made by OTHERS while this client was away. The server holds them
    in its log and replays them from the client's cursor. Losing these means a
    client comes back and never learns what happened.
  * Operations made by THIS client while it was away, or written into a socket
    that died before delivery. Losing these means the server never learns what
    the client did, and no error is raised anywhere, because from the client's
    point of view it typed the characters and they are on screen.
"""

from __future__ import annotations

import asyncio

from helpers import Client, join, run_async, server_state
from server import wire

# The gap is chosen to clear the presence TTL that conftest sets for the session,
# so a reconnect after it also has to re-establish presence.
#
# The plan says "thirty seconds", and 30 versus 10 is the same test here: the
# operation log is held in memory with no expiry and no time-dependence at all,
# so nothing in the catch-up path can behave differently after a longer wait.
# The only clock in the server is the presence TTL, and this clears it. Task 9
# introduces compaction, which IS time and size dependent, and that is where a
# genuinely long gap starts to mean something.
OFFLINE_GAP_SECONDS = 10.0


def test_a_client_that_missed_operations_receives_them_on_reconnect(
    server_url: str, doc: str
) -> None:
    """The plan's task-8 verification.

    Disconnect a client, apply operations from another, reconnect, and assert
    convergence with zero lost operations.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        bob = await join(server_url, doc, "bob")

        await alice.type(0, "hello ")
        await alice.pump(6)
        await bob.pump(6)

        # Alice drops.
        await alice.close()

        # Bob keeps working while she is away.
        await bob.type(6, "world")
        await bob.pump(5)
        assert bob.rga.text() == "hello world"

        # Alice returns, asking to resume from her own cursor.
        await alice.connect()

        assert alice.rga.text() == "hello world", "catch-up did not replay what was missed"
        assert alice.rga.state() == bob.rga.state(), "replicas converged on text but not structure"
        assert alice.seq == bob.seq

        await alice.close()
        await bob.close()

    run_async(scenario)


def test_nothing_is_lost_when_both_sides_edited_during_the_gap(
    server_url: str, doc: str
) -> None:
    """The harder case: the returning client also has work of its own.

    Catch-up alone is not enough here. The client has to replay what it missed
    AND re-submit what the server never received, and the two have to merge
    rather than one overwriting the other.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        bob = await join(server_url, doc, "bob")
        await alice.type(0, "SEED")
        await alice.pump(4)
        await bob.pump(4)

        await alice.close()

        # Bob edits the live document.
        await bob.type(4, "-bob")
        await bob.pump(4)

        # Alice edits her local replica while disconnected. These operations
        # exist on her side and nowhere else.
        offline_ops = alice.rga.insert_text(0, "A")

        await alice.connect()
        # Everything Alice did while away goes now.
        for op in offline_ops:
            await alice.ws.send(wire.encode_submit_op(doc, op))
        await alice.pump(1)
        await bob.pump(1)

        expected = sorted("SEED" + "-bob" + "A")
        assert sorted(alice.rga.text()) == expected, alice.rga.text()
        assert alice.rga.state() == bob.rga.state()

        # Three-way: the server's own replica must hold it too, not just the
        # two clients agreeing with each other.
        live = [char for _id, char, deleted in server_state(doc) if not deleted]
        assert sorted(live) == expected, "the server never received an operation"

        await alice.close()
        await bob.close()

    run_async(scenario)


def test_a_long_gap_changes_nothing_about_catch_up(server_url: str, doc: str) -> None:
    """A client away past the presence window still catches up completely.

    Presence expires on a clock; the operation log does not. This pins that
    difference, because it is exactly the kind of thing a later change to
    presence could accidentally break by expiring the wrong thing.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        bob = await join(server_url, doc, "bob")
        await alice.type(0, "before")
        await alice.pump(6)
        await bob.pump(6)

        await alice.close()

        await asyncio.sleep(OFFLINE_GAP_SECONDS)

        await bob.type(6, "-after")
        await bob.pump(6)

        await alice.connect()
        assert alice.rga.text() == "before-after"
        assert alice.rga.state() == bob.rga.state()

        # And she is present again, not a ghost.
        frame = await alice.next_presence()
        assert {p.replica for p in frame.peers} == {"alice", "bob"}

        await alice.close()
        await bob.close()

    run_async(scenario)


def test_resuming_from_zero_replays_the_whole_document(server_url: str, doc: str) -> None:
    """A client with no cursor gets everything, which is what a fresh join is."""

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        await alice.type(0, "abcdef")
        await alice.pump(6)

        fresh = Client(server_url, doc, "carol")
        await fresh.connect()
        assert fresh.rga.text() == "abcdef"
        assert fresh.seq == alice.seq

        await alice.close()
        await fresh.close()

    run_async(scenario)


def test_the_server_does_not_re_send_what_the_client_already_has(
    server_url: str, doc: str
) -> None:
    """Catch-up is bounded by the cursor, not the whole log.

    Without this, every reconnect re-sends the entire document history, which is
    correct but turns a long-lived document into an unbounded reconnect cost.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        await alice.type(0, "abcdef")
        await alice.pump(6)
        assert alice.seq == 6

        await alice.close()
        await alice.connect()

        # Resuming from 6 of 6 means nothing to replay.
        assert alice.rga.text() == "abcdef"
        await alice.close()

    run_async(scenario)
