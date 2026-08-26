"""A sequence CRDT (RGA) as pure logic: no network, no database, no I/O.

Why this module exists
----------------------
Two people edit one document at the same time. The obvious way to describe an
edit is by index -- "insert 'x' at position 5" -- and it fails immediately,
because a concurrent edit shifts every index after it. Alice's "position 5" and
Bob's "position 5" stop meaning the same place the moment either one types, and
the two replicas end up holding different text.

RGA (Replicated Growable Array) fixes the addressing. Every inserted character
gets an identifier that is globally unique, never reused, and never changes.
Operations reference identifiers instead of positions:

    insert 'x' immediately after the character identified by 3@alice

That sentence means the same thing on every replica no matter what else has
happened, which is the whole trick.

The one genuinely hard case
---------------------------
Alice and Bob both insert after the same character. Both operations say "after
X", so both are correct, and the replicas must still agree on which of the two
lands first. RGA resolves it by giving identifiers a *total order* and placing
the larger identifier to the left. Because the order is total -- no two
identifiers ever compare equal -- every replica independently reaches the same
answer without talking to anyone.

That total order is the load-bearing part of this file. Weaken it (drop the
replica tie-break, so two identifiers can compare equal) and replicas diverge.
tests/test_convergence.py deliberately breaks it to prove the property test can
actually fail.

What it costs
-------------
Deletion cannot remove an element from the list, because an operation still in
flight may reference that element as its anchor. Removing it would orphan the
operation. So deleted characters are kept and marked -- tombstones -- and memory
grows with the number of deletions rather than with the visible length of the
document. That is the CRDT's real price, and `tombstones` exposes it so the
benchmark can report it honestly instead of hiding it.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["OpId", "Insert", "Delete", "Op", "Element", "RGA"]


@dataclass(frozen=True, order=True, slots=True)
class OpId:
    """A globally unique, totally ordered identifier for one inserted character.

    `ts` is a Lamport timestamp: a counter that advances past every timestamp the
    replica has ever observed, so an operation created after seeing another one
    always carries a strictly larger `ts`. It is a causality marker, not a wall
    clock -- clocks on separate machines disagree and cannot be trusted to order
    anything.

    `replica` breaks ties. Two replicas that have seen exactly the same history
    will pick the *same* `ts` for their next operation, so `ts` alone is a
    partial order. Comparing `replica` afterwards makes the order total, which is
    precisely what lets two disconnected replicas agree on placement.

    `order=True` with the fields declared in this sequence gives the comparison
    for free: by `ts` first, then `replica`.
    """

    ts: int
    replica: str

    def __str__(self) -> str:  # 3@alice -- readable in test failures and logs
        return f"{self.ts}@{self.replica}"


@dataclass(frozen=True, slots=True)
class Insert:
    """Place `value` immediately after `origin` (or at the head when None)."""

    id: OpId
    value: str
    origin: OpId | None


@dataclass(frozen=True, slots=True)
class Delete:
    """Tombstone the character `target`.

    Deliberately carries no identifier of its own. Deletion here is a grow-only
    set of targets -- applying it twice is the same as applying it once, so it
    needs neither a timestamp nor de-duplication. Task 9's op log wraps
    operations in an envelope when persistence actually needs one; adding it now
    would be structure without a reason.
    """

    target: OpId


Op = Insert | Delete


@dataclass(slots=True)
class Element:
    """One character in the sequence, alive or tombstoned."""

    id: OpId
    value: str
    deleted: bool = False


class RGA:
    """A replicated sequence of characters that converges without coordination.

    Local edits go through `insert` / `delete`, which take a visible index (what
    a user sees), return the operation to broadcast, and apply it locally first
    so typing feels instant. Remote operations go through `apply`, which is
    idempotent and order-independent: duplicates are ignored and an operation
    that arrives before its causal dependency is buffered until that dependency
    lands.
    """

    def __init__(self, replica_id: str) -> None:
        if not replica_id:
            raise ValueError("replica_id must be a non-empty string")
        self._replica = replica_id
        self._clock = 0
        # The sequence, tombstones included, in convergent order.
        self._elements: list[Element] = []
        self._by_id: dict[OpId, Element] = {}
        # Inserts already accounted for, whether placed or still buffered.
        self._seen: set[OpId] = set()
        # origin id -> inserts waiting for that origin to arrive.
        self._waiting: dict[OpId, list[Insert]] = {}
        # Deletes that outran the insert they target.
        self._pending_deletes: set[OpId] = set()

    # ------------------------------------------------------------------
    # Local edits -- produce an operation, apply it, hand it back to send
    # ------------------------------------------------------------------

    def insert(self, index: int, value: str) -> Insert:
        """Insert one character at a visible index and return the operation."""
        if len(value) != 1:
            raise ValueError("insert() takes exactly one character; use insert_text()")
        visible = self._visible()
        if not 0 <= index <= len(visible):
            raise IndexError(f"insert index {index} out of range for length {len(visible)}")
        # Anchor to the visible character on the left. Index 0 anchors to the
        # head of the document, which is why `origin` is nullable.
        origin = visible[index - 1].id if index > 0 else None
        op = Insert(id=self._next_id(), value=value, origin=origin)
        self.apply(op)
        return op

    def insert_text(self, index: int, text: str) -> list[Insert]:
        """Insert a run of characters left to right, one operation each."""
        return [self.insert(index + offset, char) for offset, char in enumerate(text)]

    def delete(self, index: int) -> Delete:
        """Tombstone the character at a visible index and return the operation."""
        visible = self._visible()
        if not 0 <= index < len(visible):
            raise IndexError(f"delete index {index} out of range for length {len(visible)}")
        op = Delete(target=visible[index].id)
        self.apply(op)
        return op

    def delete_range(self, index: int, count: int) -> list[Delete]:
        """Tombstone `count` characters starting at a visible index."""
        if count < 0:
            raise ValueError("count must not be negative")
        # Deleting repeatedly at the same index works because each delete hides
        # the character there and shifts the next one into its place.
        return [self.delete(index) for _ in range(count)]

    # ------------------------------------------------------------------
    # Remote operations
    # ------------------------------------------------------------------

    def apply(self, op: Op) -> None:
        """Apply a local or remote operation. Idempotent and order-independent."""
        if isinstance(op, Insert):
            self._apply_insert(op)
        elif isinstance(op, Delete):
            self._apply_delete(op)
        else:
            raise TypeError(f"unknown operation type: {type(op).__name__}")

    def _apply_insert(self, op: Insert) -> None:
        if op.id in self._seen:
            return  # a duplicate; re-delivery is normal on an unreliable link
        self._observe(op.id)
        self._seen.add(op.id)
        if op.origin is not None and op.origin not in self._by_id:
            # Causally not ready: the character this anchors to has not arrived.
            # Buffer rather than guess -- guessing a position is exactly the
            # index-based mistake this design exists to avoid.
            self._waiting.setdefault(op.origin, []).append(op)
            return
        self._place(op)
        self._flush_waiting(op.id)

    def _apply_delete(self, op: Delete) -> None:
        element = self._by_id.get(op.target)
        if element is None:
            # The delete outran its insert. Remember it; `_place` applies it the
            # moment the character shows up.
            self._pending_deletes.add(op.target)
            return
        # Idempotent by construction: setting a flag that is already set is a
        # no-op, so deletes need no de-duplication of their own.
        element.deleted = True

    # ------------------------------------------------------------------
    # Placement -- the convergent core
    # ------------------------------------------------------------------

    def _place(self, op: Insert) -> None:
        """Insert `op` at the one position every replica will independently pick.

        Start just right of the anchor, then walk right past every element whose
        identifier is *larger*, and stop at the first smaller one.

        Why that single comparison is enough, including for characters typed
        after a competing insert:

        1.  Everything sitting between the anchor and the stopping point was
            inserted after the anchor, directly or transitively. A character can
            only anchor to something it has already seen, and the Lamport clock
            guarantees it then carries a larger identifier. So a competing
            insert and everything typed after it form one contiguous run whose
            identifiers all exceed the competing insert's own -- skip the run's
            first element and the whole run is skipped with it.

        2.  The first element *outside* that run always compares smaller than
            this operation, so the walk cannot overrun into text that belongs
            further down the document. It sits to the right of the anchor's run
            only because its own identifier lost a comparison to the anchor's,
            and this operation's identifier is larger than the anchor's.

        Both halves rest on the order being *total*. If two identifiers can
        compare equal, the walk stops in an arrival-dependent place and the
        replicas diverge.
        """
        elements = self._elements
        i = 0 if op.origin is None else self._position_of(op.origin) + 1
        while i < len(elements) and elements[i].id > op.id:
            i += 1

        element = Element(id=op.id, value=op.value)
        if op.id in self._pending_deletes:
            # A delete arrived first; it has been waiting for this character.
            self._pending_deletes.discard(op.id)
            element.deleted = True
        elements.insert(i, element)
        self._by_id[op.id] = element

    def _flush_waiting(self, arrived: OpId) -> None:
        """Place everything unblocked by `arrived`, and whatever that unblocks.

        Iterative rather than recursive: a long chain of out-of-order inserts
        would otherwise be bounded by the interpreter's recursion limit, which
        is not a limit this data structure should inherit.
        """
        ready = [arrived]
        while ready:
            origin = ready.pop()
            # Sorting is not needed for correctness -- the walk in `_place`
            # decides placement on its own -- but it keeps behaviour identical
            # run to run, which matters when a property test reports a failure.
            for op in sorted(self._waiting.pop(origin, []), key=lambda o: o.id):
                self._place(op)
                ready.append(op.id)

    def _position_of(self, id: OpId) -> int:
        for i, element in enumerate(self._elements):
            if element.id == id:
                return i
        raise KeyError(f"origin {id} is not present")  # callers check first

    # ------------------------------------------------------------------
    # Clock
    # ------------------------------------------------------------------

    def _next_id(self) -> OpId:
        self._clock += 1
        return OpId(ts=self._clock, replica=self._replica)

    def _observe(self, id: OpId) -> None:
        """Advance past a remote timestamp so the next local one exceeds it."""
        if id.ts > self._clock:
            self._clock = id.ts

    # ------------------------------------------------------------------
    # Reading state
    # ------------------------------------------------------------------

    def _visible(self) -> list[Element]:
        return [e for e in self._elements if not e.deleted]

    def text(self) -> str:
        """The document as a user sees it, tombstones omitted."""
        return "".join(e.value for e in self._elements if not e.deleted)

    def snapshot(self) -> dict[str, object]:
        """A serialisable copy of the whole replica, for durable storage.

        Only meaningful when nothing is buffered. `_waiting` and
        `_pending_deletes` hold operations that arrived before the thing they
        depend on, and an operation that has not been placed yet has no position
        to record. Snapshotting mid-buffer would silently drop it, so this
        refuses instead: the caller snapshots from a consistent point or not at
        all.

        Tombstones are included. They are not decoration: an operation still in
        flight may anchor to a deleted character, so a snapshot that dropped them
        would lose the anchor and place a later insert somewhere else entirely.
        That is the CRDT's cost being paid on disk as well as in memory, and
        compaction is bounded by it rather than by visible length.
        """
        if self.pending:
            raise ValueError(
                f"refusing to snapshot with {self.pending} buffered operation(s): "
                "the state is not causally consistent"
            )
        return {
            "v": 1,
            "replica": self._replica,
            "clock": self._clock,
            "elements": [
                {"id": f"{e.id.ts}@{e.id.replica}", "c": e.value, "d": e.deleted}
                for e in self._elements
            ],
        }

    @classmethod
    def from_snapshot(cls, data: dict[str, object], replica_id: str | None = None) -> RGA:
        """Rebuild a replica from `snapshot()`.

        `replica_id` overrides the identity stored in the snapshot, and a client
        adopting a snapshot MUST pass its own. The identity in the file belongs
        to whoever wrote it, and taking it on would mean minting identifiers
        under someone else's name: two replicas would then issue the same
        identifier for different characters, which is the precise collision the
        whole design exists to prevent.

        The Lamport clock IS adopted, and that is correct rather than an
        oversight. A clock must advance past every timestamp the replica has
        observed, and adopting the state means observing all of it.

        The element order is taken as authoritative rather than recomputed. It
        was produced by the same total order this class implements, so sorting it
        again would be doing identical work to reach an identical answer, and any
        disagreement would mean the stored data was already corrupt.
        """
        version = data.get("v")
        if version != 1:
            raise ValueError(f"unsupported snapshot version: {version!r}")
        replica = data.get("replica")
        if not isinstance(replica, str) or not replica:
            raise ValueError("snapshot is missing a replica id")
        clock = data.get("clock")
        if not isinstance(clock, int) or clock < 0:
            raise ValueError(f"snapshot clock must be a non-negative integer, got {clock!r}")

        rga = cls(replica_id or replica)
        rga._clock = clock
        raw_elements = data.get("elements")
        if not isinstance(raw_elements, list):
            raise ValueError("snapshot elements must be a list")
        for raw in raw_elements:
            if not isinstance(raw, dict):
                raise ValueError("snapshot element must be an object")
            ts_text, _, id_replica = str(raw["id"]).partition("@")
            element = Element(
                id=OpId(ts=int(ts_text), replica=id_replica),
                value=str(raw["c"]),
                deleted=bool(raw["d"]),
            )
            rga._elements.append(element)
            rga._by_id[element.id] = element
            rga._seen.add(element.id)
        return rga

    def state(self) -> list[tuple[OpId, str, bool]]:
        """Full structural state, tombstones included.

        Convergence is asserted on this, not on `text()`. Two replicas can show
        identical text while holding different structure, and that difference
        surfaces as divergence on the very next operation -- so comparing the
        rendered string would let a real bug pass.
        """
        return [(e.id, e.value, e.deleted) for e in self._elements]

    @property
    def replica_id(self) -> str:
        return self._replica

    @property
    def tombstones(self) -> int:
        """Deleted characters still held in memory -- the CRDT's running cost."""
        return sum(1 for e in self._elements if e.deleted)

    @property
    def pending(self) -> int:
        """Inserts buffered awaiting a causal dependency."""
        return sum(len(queue) for queue in self._waiting.values())

    def __len__(self) -> int:
        return sum(1 for e in self._elements if not e.deleted)

    def __repr__(self) -> str:
        return (
            f"RGA(replica={self._replica!r}, text={self.text()!r}, "
            f"tombstones={self.tombstones}, pending={self.pending})"
        )
