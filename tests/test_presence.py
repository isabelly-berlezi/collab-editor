"""Presence: who is in the document, and where their caret is.

Presence is EPHEMERAL, and every test here is really about that one word. It
broadcasts rather than persists, it expires on its own rather than waiting to be
deleted, and it must never reach the operation log, because the log is replayed
to every client that joins and a stranger's cursor from an hour ago is not
document state.

The expiry tests drive the clock rather than sleeping. `Room.peers` takes `now`
and `ttl` explicitly for exactly this reason: a test that slept for the real TTL
would be slow and, worse, flaky on a loaded machine.
"""

from __future__ import annotations

import asyncio

from server import wire
from server.crdt import OpId
from server.hub import PRESENCE_TTL_SECONDS, Room

from helpers import join, run_async

# ----------------------------------------------------------------------
# The room, without a socket in sight
# ----------------------------------------------------------------------


class TestRoomPresence:
    def test_a_participant_is_present_once_noted(self) -> None:
        room = Room("d")
        room.note_presence("alice", None, now=100.0)
        assert [entry.replica for entry in room.peers(now=100.0)] == ["alice"]

    def test_presence_expires_without_a_refresh(self) -> None:
        room = Room("d")
        room.note_presence("alice", None, now=100.0)

        # Still inside the window.
        assert room.peers(now=100.0 + PRESENCE_TTL_SECONDS - 0.01) != []
        # Past it.
        assert room.peers(now=100.0 + PRESENCE_TTL_SECONDS + 0.01) == []

    def test_a_refresh_keeps_a_participant_alive_indefinitely(self) -> None:
        """The caret announcement IS the heartbeat; there is no second mechanism."""
        room = Room("d")
        now = 100.0
        room.note_presence("alice", None, now=now)
        for _ in range(20):
            now += PRESENCE_TTL_SECONDS / 2
            room.note_presence("alice", None, now=now)
            assert [e.replica for e in room.peers(now=now)] == ["alice"]

    def test_one_participant_expiring_does_not_evict_another(self) -> None:
        room = Room("d")
        room.note_presence("alice", None, now=100.0)
        room.note_presence("bob", None, now=100.0 + PRESENCE_TTL_SECONDS)
        peers = room.peers(now=100.0 + PRESENCE_TTL_SECONDS + 0.01)
        assert [entry.replica for entry in peers] == ["bob"]

    def test_peers_are_sorted_so_a_broadcast_is_deterministic(self) -> None:
        room = Room("d")
        for name in ("zoe", "alice", "mallory"):
            room.note_presence(name, None, now=1.0)
        assert [e.replica for e in room.peers(now=1.0)] == ["alice", "mallory", "zoe"]

    def test_the_caret_is_carried_as_an_identifier(self) -> None:
        room = Room("d")
        caret = OpId(ts=7, replica="alice")
        room.note_presence("alice", caret, now=1.0)
        assert room.peers(now=1.0)[0].caret == caret

    def test_presence_never_reaches_the_operation_log(self) -> None:
        """The load-bearing separation. Presence is not document state."""
        room = Room("d")
        room.note_presence("alice", OpId(ts=1, replica="alice"), now=1.0)
        room.note_presence("bob", OpId(ts=2, replica="bob"), now=1.0)
        assert room.doc.seq == 0
        assert room.doc.since(0) == []
        assert room.doc.replica.text() == ""


# ----------------------------------------------------------------------
# Over a real socket
# ----------------------------------------------------------------------


def test_a_second_client_appears_in_the_first_clients_presence_list(
    server_url: str, doc: str
) -> None:
    """The plan's task-7 verification, server side."""

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        first = await alice.next_presence()
        assert [p.replica for p in first.peers] == ["alice"]

        bob = await join(server_url, doc, "bob")
        after_join = await alice.next_presence()
        assert [p.replica for p in after_join.peers] == ["alice", "bob"]

        await bob.close()
        after_leave = await alice.next_presence()
        assert [p.replica for p in after_leave.peers] == ["alice"]
        await alice.close()

    run_async(scenario)


def test_a_caret_announcement_reaches_the_other_client(server_url: str, doc: str) -> None:
    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        bob = await join(server_url, doc, "bob")

        await alice.type(0, "hello")
        await alice.pump(5)
        await bob.pump(5)

        # The identifier of a real character, taken from the replica itself
        # rather than guessed, so this test breaks if identifier assignment
        # ever changes shape.
        live = [op_id for op_id, _char, deleted in alice.rga.state() if not deleted]
        caret = live[2]
        await alice.announce_caret(caret)

        while True:
            frame = await bob.next_presence()
            found = {p.replica: p.caret for p in frame.peers}
            if found.get("alice") is not None:
                assert found["alice"] == caret
                break

        await alice.close()
        await bob.close()

    run_async(scenario)


def test_a_client_cannot_announce_presence_for_someone_else(
    server_url: str, doc: str
) -> None:
    """Identity comes from the socket, never from the payload.

    The presence frame has no replica field at all, which is the point: there is
    no field to lie in. This test pins that shape, so adding one later has to be
    a deliberate decision rather than an accident.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        await alice.announce_caret(None)
        frame = await alice.next_presence()
        assert [p.replica for p in frame.peers] == ["alice"]
        await alice.close()

    run_async(scenario)

    assert "replica" not in wire.encode_presence("d", None)


def test_presence_is_not_replayed_to_a_joining_client(server_url: str, doc: str) -> None:
    """A joining client gets document history, never presence history."""

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        await alice.announce_caret(None)
        await alice.next_presence()
        await alice.type(0, "hi")
        await alice.pump(2)

        # Bob's catch-up is operations only. join() already read the welcome
        # frame and applied its history, so if presence had been replayed as
        # history the text would not match.
        bob = await join(server_url, doc, "bob")
        assert bob.rga.text() == "hi"
        await alice.close()
        await bob.close()

    run_async(scenario)


def test_a_client_that_only_submits_operations_stays_present(
    server_url: str, doc: str
) -> None:
    """Someone visibly typing must not expire out of the participant list.

    Before `touch_presence`, only an explicit presence frame refreshed the
    clock, so a client submitting operations and nothing else vanished mid-edit.
    The browser client hid this, because it announces its caret on every
    keystroke; a client that speaks only operations did not.

    The session TTL is 8 seconds (see conftest), so the loop below spans it.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        bob = await join(server_url, doc, "bob")
        await bob.next_presence()

        # Alice types, slowly, for longer than the presence window, and never
        # sends a presence frame.
        for index in range(5):
            await alice.type(index, "x")
            await alice.pump(1)
            await bob.pump(1)
            await asyncio.sleep(2.2)

        # Force a sweep and look at who the server thinks is here.
        await bob.announce_caret(None)
        frame = await bob.next_presence()
        assert {p.replica for p in frame.peers} == {"alice", "bob"}, (
            "a client that was actively typing expired from presence"
        )

        await alice.close()
        await bob.close()

    run_async(scenario)
