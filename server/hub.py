"""Documents, their op logs, and who is currently connected to them.

Deliberately transport-agnostic. Nothing here imports FastAPI or touches a
socket; a member is anything with an awaitable `send_text`. That keeps the
interesting logic testable without standing up a server, and it is what makes
task 10 tractable: a pub/sub subscriber that forwards operations to a *peer
node* is just another member as far as this module is concerned.

What the server is, and what it is not
--------------------------------------
Each document holds a full RGA replica of its own plus an append-only log of
every operation admitted, in arrival order.

The replica is a convenience, not an authority. It exists so a joining client
can be answered immediately, so task 9 has a materialised state to snapshot, and
so task 11 has somewhere to validate an operation before it reaches anyone else.
Convergence does not depend on it and never will -- that is the property the
CRDT provides and the reason this design is not Operational Transformation,
which *does* need a central server to compute transforms and therefore cannot be
replicated the way task 10 is about to replicate this one.

Everything here is in memory. Task 9 replaces the log with Postgres and adds
snapshots plus compaction so replay is bounded; the shape of `Document` is
chosen so that change is a swap of the storage behind `admit` and `since`,
rather than a redesign.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Protocol

from .config import DEFAULT_PRESENCE_TTL_SECONDS
from .crdt import RGA, Delete, Insert, Op, OpId
from .store import Store

__all__ = [
    "Session",
    "LoggedOp",
    "Document",
    "Room",
    "Hub",
    "ReplicaTaken",
    "PresenceEntry",
    "PRESENCE_TTL_SECONDS",
    "SNAPSHOT_EVERY",
]


# Operations between snapshots. Small enough that a restart replays a trivial
# amount, large enough that the snapshot write is not on the hot path of every
# keystroke. The right value is a measurement, not a guess, and task 12 is where
# it gets one.
SNAPSHOT_EVERY = 50


# How long a presence entry survives without being refreshed. Generous relative
# to the client's heartbeat so an ordinary scheduling hiccup does not make a
# participant flicker out of the list and back in.
PRESENCE_TTL_SECONDS = DEFAULT_PRESENCE_TTL_SECONDS


class Session(Protocol):
    """Anything an operation can be delivered to."""

    async def send_text(self, text: str) -> None: ...


class ReplicaTaken(Exception):
    """Two live connections claimed the same replica id on one document.

    Not a cosmetic clash. A replica id is half of every `OpId`, and the total
    order over identifiers is what makes concurrent inserts converge. Two
    connections issuing operations under one id can mint the *same* identifier
    for different characters, at which point the second one is discarded as a
    duplicate and a keystroke disappears with no error anywhere.
    """


@dataclass(frozen=True, slots=True)
class PresenceEntry:
    """Where one participant's caret is, and when they last said so.

    EPHEMERAL, and that word is doing real work. This never enters the operation
    log, is never replayed to a joining client as history, and is not part of the
    document. Document state is durable and totally ordered; presence is a
    perishable hint about a person. Conflating the two is how editors end up
    replaying a stranger's cursor position from six months ago.

    `seen` is a monotonic timestamp, never a wall clock, because the only
    question ever asked of it is "how long ago", and a wall clock can move
    backwards under an NTP correction and resurrect an expired participant.
    """

    replica: str
    caret: OpId | None
    seen: float


@dataclass(frozen=True, slots=True)
class LoggedOp:
    """One operation and the position the server gave it in this document's log."""

    seq: int
    op: Op


class Document:
    """One document: an authoritative replica plus its ordered operation log."""

    def __init__(self, doc_id: str, store: Store | None = None) -> None:
        self.doc_id = doc_id
        # Optional so the pure logic stays testable without a database. When it
        # is absent the document behaves exactly as it did before task 9, which
        # is also what makes the persistence tests meaningful: they compare
        # against a version of the same class that is definitely not persisting.
        self._store = store
        # A replica id no client can claim: the wire format bounds a client's id
        # to printable text, and this one is namespaced anyway. The server never
        # originates an operation, so this id never actually reaches an OpId --
        # it is here so that if the server ever does, the identifier is
        # attributable rather than colliding with a participant.
        self.replica = RGA(f"server::{doc_id}")
        self._log: list[LoggedOp] = []
        self._seq = 0
        # Admitted inserts, by identifier. The CRDT already ignores a duplicate
        # insert, so this is not about correctness -- it stops a client that
        # retries after a dropped acknowledgement from appending the same
        # operation to the log twice and growing task 9's replay unboundedly.
        self._admitted_inserts: set[OpId] = set()
        self._admitted_deletes: set[OpId] = set()
        self._ops_since_snapshot = 0
        # How far along the SHARED log this node has consumed, contiguously.
        #
        # Deliberately NOT the same as `_seq`. `_seq` is a high-water mark: the
        # largest position this node has assigned or seen. Reading peers from it
        # loses data, and this took a failing convergence test to find. Assigning
        # position 8 to a local edit lifts the mark to 8 while a peer's positions
        # 5, 6 and 7 may not have been written yet, and a read "after 8" then
        # skips them for ever. Positions are allocated by the database in one
        # order and become visible in another.
        self._read_through = 0
        # The highest position compaction has deleted. Operations at or below it
        # no longer exist, so no client can be brought up to date by replaying
        # from before it.
        self._compacted_through = 0
        if store is not None:
            self._restore(store)

    def _restore(self, store: Store) -> None:
        """Rebuild from durable storage: snapshot first, then replay the tail.

        Replaying the tail through `apply` rather than trusting it blindly is
        deliberate. `apply` is idempotent and order-independent, so a log that
        somehow contains a duplicate or an operation whose dependency is missing
        is absorbed rather than corrupting the replica.
        """
        loaded = store.load(self.doc_id)
        # The counter, not the log, is authoritative for where numbering resumes:
        # compaction removes operations a snapshot absorbed, so the highest
        # surviving row understates what has been handed out.
        allocated = store.current_seq(self.doc_id)
        if loaded.snapshot is not None:
            self.replica = RGA.from_snapshot(loaded.snapshot)
        for seq, op in loaded.ops:
            self.replica.apply(op)
            if isinstance(op, Insert):
                self._admitted_inserts.add(op.id)
            else:
                self._admitted_deletes.add(op.target)
            self._log.append(LoggedOp(seq=seq, op=op))
        self._seq = max(loaded.seq, allocated)
        # Everything replayed above came from the log in order, so the contiguous
        # prefix consumed is wherever that replay ended.
        self._read_through = loaded.seq
        self._compacted_through = loaded.snapshot_seq

    @property
    def seq(self) -> int:
        """The highest sequence number assigned so far. 0 means empty."""
        return self._seq

    def admit(self, op: Op) -> LoggedOp | None:
        """Apply an operation and append it to the log.

        Returns the logged operation, or None when it was already admitted and
        there is nothing new to broadcast.

        Synchronous on purpose. Assigning `seq`, appending to the log and
        applying to the replica happen with no `await` between them, so no other
        coroutine can interleave and leave the log ordered differently from the
        sequence numbers stamped on it. The broadcast, which does await, happens
        strictly afterwards.
        """
        if isinstance(op, Insert):
            if op.id in self._admitted_inserts:
                return None
            self._admitted_inserts.add(op.id)
        elif isinstance(op, Delete):
            if op.target in self._admitted_deletes:
                return None
            self._admitted_deletes.add(op.target)
        else:
            raise TypeError(f"unknown operation type: {type(op).__name__}")

        # Where the sequence number comes from is what makes this single-node or
        # multi-node. In memory it is a local counter, which is correct for
        # exactly one process. With a store it is allocated by the DATABASE, so
        # two nodes serving the same document cannot both hand out the same
        # number for different operations.
        if self._store is not None:
            seq = self._store.next_seq(self.doc_id)
        else:
            seq = self._seq + 1

        self.replica.apply(op)
        self._seq = max(self._seq, seq)
        entry = LoggedOp(seq=seq, op=op)
        self._log.append(entry)

        if self._store is not None:
            # Durable BEFORE the caller broadcasts it. That ordering is what
            # lets a client treat the echo as an acknowledgement: an operation
            # that has been echoed has definitely been written down.
            self._store.append(self.doc_id, entry.seq, op)
            # Durable first, THEN tell the other nodes. A notification that
            # arrived before the row was visible would send every peer looking
            # for something not there yet, and they would find it only on the
            # next unrelated notification.
            self._store.notify(self.doc_id)
            self._ops_since_snapshot += 1
            if self._ops_since_snapshot >= SNAPSHOT_EVERY:
                self._snapshot()
        return entry

    def _snapshot(self) -> None:
        """Write a snapshot, then delete what it absorbed.

        Strictly in that order. Compacting first would leave a window in which a
        crash loses the document outright, and no amount of care elsewhere
        recovers from that.

        A replica with buffered operations refuses to snapshot, and that is
        survivable rather than fatal: the counter is left alone so the next
        admitted operation tries again, once the missing dependency has landed.
        """
        assert self._store is not None
        try:
            state = self.replica.snapshot()
        except ValueError:
            return
        self._store.write_snapshot(self.doc_id, self._seq, state)
        self._store.compact(self.doc_id, self._seq)
        self._compacted_through = self._seq
        self._ops_since_snapshot = 0

    def catch_up(self) -> list[LoggedOp]:
        """Apply everything the shared log holds that this node has not seen.

        This is the whole of the multi-node read path. A peer's operation is not
        delivered TO this node; this node goes and reads it, which is why a lost
        notification costs latency rather than correctness.

        Only operations after this node's own cursor are read, so an operation
        this node admitted itself is never re-applied: it advanced the cursor
        past its own sequence number on the way in.
        """
        if self._store is None:
            return []
        fresh: list[LoggedOp] = []
        for seq, op in self._store.ops_after(self.doc_id, self._read_through):
            if seq != self._read_through + 1:
                # A hole. Some other node allocated this position and has not
                # written the row yet. Stopping leaves the cursor before the gap
                # so the missing operation is read on the next pass; skipping
                # past it would drop it silently and for ever. Every append
                # notifies, so there is always another pass coming.
                break
            self._read_through = seq
            self._seq = max(self._seq, seq)
            if isinstance(op, Insert):
                if op.id in self._admitted_inserts:
                    continue  # this node admitted it; already applied and logged
                self._admitted_inserts.add(op.id)
            else:
                if op.target in self._admitted_deletes:
                    continue
                self._admitted_deletes.add(op.target)
            self.replica.apply(op)
            entry = LoggedOp(seq=seq, op=op)
            self._log.append(entry)
            fresh.append(entry)
        return fresh

    def history_from(self, seq: int) -> tuple[dict | None, list[LoggedOp]]:
        """What a client resuming from `seq` needs in order to reach current state.

        Returns a snapshot when replay cannot do the job, and operations when it
        can. Compaction deletes the operations a snapshot absorbed, so a client
        asking from before that point cannot be caught up by replaying: the
        operations it needs are gone, and the ones that survive anchor to
        characters it has never heard of.

        That failure is silent and total, which is why this exists. The server
        holds the document perfectly, sends the handful of operations it still
        has, and the client buffers every one of them waiting for origins that
        will never arrive, ending up with an EMPTY document while both sides
        believe the exchange succeeded.
        """
        if seq < self._compacted_through:
            return self.replica.snapshot(), []
        return None, self.since(seq)

    def since(self, seq: int) -> list[LoggedOp]:
        """Everything logged after `seq`, in order. `since(0)` is the whole log.

        A plain slice because sequence numbers are dense and start at 1, so entry
        `n` sits at index `n - 1`. Task 9 keeps that invariant when the log moves
        to Postgres; compaction changes where the replay *starts*, not whether
        the numbering has holes.
        """
        if seq < 0:
            raise ValueError(f"seq must not be negative, got {seq}")
        # Filtered and sorted rather than sliced. The slice assumed entry `n`
        # sits at index `n - 1`, which held while one process assigned every
        # position in order. With several nodes a local edit and a peer's edit
        # can enter this log out of order, and the slice would then return the
        # wrong operations rather than merely an odd order.
        return sorted((entry for entry in self._log if entry.seq > seq),
                      key=lambda entry: entry.seq)

    def __repr__(self) -> str:
        return (
            f"Document(doc_id={self.doc_id!r}, seq={self._seq}, "
            f"text={self.replica.text()!r}, tombstones={self.replica.tombstones})"
        )


class Room:
    """A document plus the connections currently editing it."""

    def __init__(self, doc_id: str, store: Store | None = None) -> None:
        self.doc = Document(doc_id, store)
        self._members: dict[str, Session] = {}
        # Deliberately NOT on Document. Presence has a different lifecycle from
        # document state and must not be reachable from anything that persists,
        # snapshots or replays. Task 9 moves the log to Postgres; this map stays
        # in memory and is correct to lose on restart, because a restart drops
        # every connection anyway and the survivors re-announce.
        self._presence: dict[str, PresenceEntry] = {}

    @property
    def members(self) -> frozenset[str]:
        return frozenset(self._members)

    def join(self, replica: str, session: Session) -> None:
        if replica in self._members:
            raise ReplicaTaken(replica)
        self._members[replica] = session

    def note_presence(self, replica: str, caret: OpId | None, now: float) -> None:
        """Record where a participant's caret is, and that they are still alive.

        Doubles as the heartbeat: a client that keeps announcing a caret keeps
        itself present, so there is no second liveness mechanism to keep in sync
        with this one.
        """
        self._presence[replica] = PresenceEntry(replica=replica, caret=caret, seen=now)

    def touch_presence(self, replica: str, now: float) -> None:
        """Refresh liveness WITHOUT changing where the caret is.

        Any frame from a connection proves that connection is alive, so a client
        busy submitting operations must not expire out of the participant list
        while it is demonstrably working. That was the behaviour before this
        existed: only an explicit presence frame refreshed the clock, so a client
        that submits operations and nothing else vanished mid-edit.

        Liveness and position are deliberately separated. Hearing from someone
        tells you they are there; it does not tell you where their cursor moved,
        and inventing a position from an operation would be a guess.
        """
        entry = self._presence.get(replica)
        if entry is None:
            return
        self._presence[replica] = PresenceEntry(
            replica=entry.replica, caret=entry.caret, seen=now
        )

    def drop_presence(self, replica: str) -> None:
        """Forget a participant immediately, on a clean disconnect."""
        self._presence.pop(replica, None)

    def peers(self, now: float, ttl: float = PRESENCE_TTL_SECONDS) -> list[PresenceEntry]:
        """Everyone still present, expiring anyone who has gone quiet.

        The sweep happens HERE, on read, rather than on a timer. A background
        task per room would have to be created, cancelled and awaited in step
        with the room's lifetime, and getting that wrong leaks a task per
        document forever. Reading is the only moment the answer matters, so an
        entry that expired in an idle room is simply never observed as present.

        Returns a stable, sorted list so a broadcast is deterministic and two
        clients cannot disagree about ordering.
        """
        expired = [r for r, entry in self._presence.items() if now - entry.seen > ttl]
        for replica in expired:
            del self._presence[replica]
        return sorted(self._presence.values(), key=lambda entry: entry.replica)

    def leave(self, replica: str, session: Session) -> None:
        """Remove a connection, but only if it is still the one registered.

        The identity check matters on reconnect: a client that drops and comes
        straight back can register its new connection before the old one's
        cleanup runs, and an unconditional delete would then evict the live
        connection instead of the dead one.
        """
        if self._members.get(replica) is session:
            del self._members[replica]
            # Only when this connection was the live one. A reconnect that
            # already re-registered must keep its presence, for the same reason
            # the membership delete is guarded.
            self.drop_presence(replica)

    async def broadcast(self, text: str) -> None:
        """Deliver to every member, including whoever sent it.

        Echoing to the sender looks wasteful -- it already applied the operation
        optimistically, and the CRDT discards the duplicate. It earns its keep by
        giving every client one identical, gap-free `seq` stream. A client whose
        cursor skipped its own operations would ask to resume from a sequence
        number that omits them and be re-sent its own history on every reconnect.

        Failures are collected rather than raised: one member with a broken pipe
        must not stop delivery to the rest of the room. The socket layer notices
        the disconnect on its own and cleans up.
        """
        members = list(self._members.values())
        if not members:
            return
        await asyncio.gather(
            *(member.send_text(text) for member in members), return_exceptions=True
        )


class Hub:
    """Every document this node is currently serving, created on first use."""

    def __init__(self, store: Store | None = None) -> None:
        self._rooms: dict[str, Room] = {}
        self._store = store

    def room(self, doc_id: str) -> Room:
        room = self._rooms.get(doc_id)
        if room is None:
            # First touch of a document in this process loads it from storage,
            # which is what makes a restart invisible to a returning client.
            room = Room(doc_id, self._store)
            self._rooms[doc_id] = room
        return room

    def existing_room(self, doc_id: str) -> Room | None:
        """The room if this node is already serving it, else None.

        Distinct from `room()` on purpose. A notification arrives for EVERY
        document any node touches, and creating a room for each one would make
        every node materialise every document in memory, which is the opposite
        of what running more than one node is for.
        """
        return self._rooms.get(doc_id)

    @property
    def documents(self) -> frozenset[str]:
        return frozenset(self._rooms)
