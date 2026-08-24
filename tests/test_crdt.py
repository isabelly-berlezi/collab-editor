"""Task 2: the RGA sequence CRDT as pure logic.

Covers the four cases the plan names -- insert, delete, concurrent insert at the
same position, and delete of a concurrently-inserted character -- plus the
delivery hazards that make a naive implementation lose text: duplicate delivery,
an operation arriving before its causal dependency, and a delete outrunning its
insert.

The randomised proof of convergence is task 3. These are the hand-picked cases
that must hold before a property test is worth writing.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from server.crdt import Delete, Element, Insert, OpId, RGA


def sync(source: RGA, *targets: RGA, ops: list) -> None:
    """Deliver `ops` from one replica to the others."""
    for target in targets:
        for op in ops:
            target.apply(op)


# ----------------------------------------------------------------------
# Identifiers: the total order everything else rests on
# ----------------------------------------------------------------------


def test_opid_orders_by_timestamp_then_replica() -> None:
    assert OpId(1, "alice") < OpId(2, "alice")
    assert OpId(2, "zoe") > OpId(1, "alice")


def test_opid_breaks_timestamp_ties_on_replica() -> None:
    """Two replicas with identical history pick the same ts; the id still differs.

    This is the tie-break the whole design depends on. Without it the order is
    partial, two identifiers compare equal, and placement becomes dependent on
    arrival order.
    """
    alice, bob = OpId(3, "alice"), OpId(3, "bob")
    assert alice != bob
    assert alice < bob
    assert not (alice == bob)


def test_opid_is_hashable_and_immutable() -> None:
    """Identifiers key the element index and must never change under it."""
    assert len({OpId(1, "a"), OpId(1, "a")}) == 1
    with pytest.raises(Exception):
        OpId(1, "a").ts = 2  # type: ignore[misc]


# ----------------------------------------------------------------------
# Local editing
# ----------------------------------------------------------------------


def test_local_insert_builds_text_in_order() -> None:
    doc = RGA("alice")
    doc.insert_text(0, "hello")
    assert doc.text() == "hello"
    assert len(doc) == 5
    assert doc.tombstones == 0


def test_local_insert_in_the_middle_and_at_both_ends() -> None:
    doc = RGA("alice")
    doc.insert_text(0, "ac")
    doc.insert(1, "b")
    assert doc.text() == "abc"
    doc.insert(0, "-")
    doc.insert(4, "+")
    assert doc.text() == "-abc+"


def test_insert_rejects_multi_character_values_and_bad_indices() -> None:
    doc = RGA("alice")
    doc.insert_text(0, "abc")
    with pytest.raises(ValueError):
        doc.insert(0, "xy")
    with pytest.raises(IndexError):
        doc.insert(4, "x")
    with pytest.raises(IndexError):
        doc.insert(-1, "x")
    with pytest.raises(IndexError):
        doc.delete(3)


def test_replica_id_must_not_be_empty() -> None:
    with pytest.raises(ValueError):
        RGA("")


# ----------------------------------------------------------------------
# Deletion and its cost
# ----------------------------------------------------------------------


def test_delete_hides_the_character_but_retains_a_tombstone() -> None:
    """Removal is not an option: an in-flight insert may anchor to this element.

    Dropping it would orphan that insert, so the element stays and is marked.
    Memory therefore tracks total edits, not visible length -- the tradeoff the
    benchmark has to report rather than hide.
    """
    doc = RGA("alice")
    doc.insert_text(0, "hello")
    doc.delete(0)
    assert doc.text() == "ello"
    assert len(doc) == 4
    assert doc.tombstones == 1
    assert len(doc.state()) == 5  # still present, flagged deleted


def test_delete_range_removes_a_run() -> None:
    doc = RGA("alice")
    doc.insert_text(0, "abcdef")
    doc.delete_range(1, 3)
    assert doc.text() == "aef"
    assert doc.tombstones == 3


def test_delete_then_insert_at_the_same_visible_spot() -> None:
    doc = RGA("alice")
    doc.insert_text(0, "abc")
    doc.delete(1)
    doc.insert(1, "B")
    assert doc.text() == "aBc"


# ----------------------------------------------------------------------
# Replication: two replicas, no coordination
# ----------------------------------------------------------------------


def test_remote_operations_reproduce_the_document() -> None:
    alice, bob = RGA("alice"), RGA("bob")
    sync(alice, bob, ops=alice.insert_text(0, "hello"))
    assert bob.text() == "hello"
    assert alice.state() == bob.state()


def test_concurrent_insert_at_the_same_position_converges() -> None:
    """The case that breaks index-based addressing.

    Both replicas hold "hi" and both insert after 'h' without seeing each other.
    Both operations are correct and neither is lost; the replicas must simply
    agree on the order. They do, because the identifiers are totally ordered and
    the larger one is placed to the left -- 3@bob beats 3@alice, on both sides.
    """
    alice, bob = RGA("alice"), RGA("bob")
    sync(alice, bob, ops=alice.insert_text(0, "hi"))

    from_alice = alice.insert(1, "X")  # concurrent: neither has seen the other
    from_bob = bob.insert(1, "Y")

    assert from_alice.id.ts == from_bob.id.ts  # identical history -> same ts
    assert from_alice.id != from_bob.id  # ...and the replica breaks the tie

    alice.apply(from_bob)
    bob.apply(from_alice)

    assert alice.text() == bob.text()
    assert alice.state() == bob.state()  # structure, not just rendered text
    assert alice.text() == "hYXi"  # deterministic, not merely equal
    assert sorted(alice.text()) == sorted("hiXY")  # nothing was lost


def test_concurrent_inserts_converge_regardless_of_delivery_order() -> None:
    """Same operations, opposite arrival order, identical result."""
    def build(deliver_bob_first: bool) -> str:
        alice, bob = RGA("alice"), RGA("bob")
        sync(alice, bob, ops=alice.insert_text(0, "hi"))
        a_op, b_op = alice.insert(1, "X"), bob.insert(1, "Y")
        third = RGA("carol")
        sync(alice, third, ops=[])
        for op in ([b_op, a_op] if deliver_bob_first else [a_op, b_op]):
            third.apply(op)
        return third.text()

    # carol receives the base text plus the two concurrent inserts either way
    alice, bob, carol = RGA("alice"), RGA("bob"), RGA("carol")
    base = alice.insert_text(0, "hi")
    sync(alice, bob, carol, ops=base)
    a_op, b_op = alice.insert(1, "X"), bob.insert(1, "Y")

    forwards, backwards = RGA("d1"), RGA("d2")
    for replica in (forwards, backwards):
        for op in base:
            replica.apply(op)
    for op in (a_op, b_op):
        forwards.apply(op)
    for op in (b_op, a_op):
        backwards.apply(op)

    assert forwards.text() == backwards.text() == "hYXi"
    assert forwards.state() == backwards.state()


def test_three_way_concurrent_insert_at_the_same_position() -> None:
    replicas = {name: RGA(name) for name in ("alice", "bob", "carol")}
    base = replicas["alice"].insert_text(0, "hi")
    sync(replicas["alice"], replicas["bob"], replicas["carol"], ops=base)

    ops = [replica.insert(1, name[0].upper()) for name, replica in replicas.items()]
    for name, replica in replicas.items():
        for op in ops:
            replica.apply(op)

    texts = {replica.text() for replica in replicas.values()}
    assert len(texts) == 1, f"replicas diverged: {texts}"
    states = [replica.state() for replica in replicas.values()]
    assert all(state == states[0] for state in states)
    assert sorted(states[0][i][1] for i in range(len(states[0]))) == sorted("hiABC")


def test_interleaved_typing_at_different_positions_converges() -> None:
    alice, bob = RGA("alice"), RGA("bob")
    sync(alice, bob, ops=alice.insert_text(0, "the fox"))

    a_ops = alice.insert_text(4, "quick ")  # "the quick fox"
    b_ops = bob.insert_text(7, " jumps")  # "the fox jumps"

    for op in b_ops:
        alice.apply(op)
    for op in a_ops:
        bob.apply(op)

    assert alice.text() == bob.text()
    assert alice.state() == bob.state()
    assert alice.text() == "the quick fox jumps"


# ----------------------------------------------------------------------
# Delivery hazards
# ----------------------------------------------------------------------


def test_delete_of_a_concurrently_inserted_character_converges() -> None:
    """Alice inserts a character and deletes it before Bob has seen either.

    Bob receives them in the wrong order -- the delete first, naming a character
    he does not have. Dropping that delete would leave the character visible on
    Bob forever while Alice shows it gone: silent, permanent divergence. The
    delete is held instead and applied the instant the character arrives.
    """
    alice, bob = RGA("alice"), RGA("bob")
    sync(alice, bob, ops=alice.insert_text(0, "abc"))

    insert_op = alice.insert(3, "Z")
    delete_op = alice.delete(3)
    assert alice.text() == "abc"

    bob.apply(delete_op)  # arrives first, target unknown
    bob.apply(insert_op)

    assert bob.text() == "abc" == alice.text()
    assert alice.state() == bob.state()
    assert alice.tombstones == bob.tombstones == 1


def test_concurrent_delete_and_insert_after_the_same_character() -> None:
    """Alice deletes 'b'; Bob anchors a new character to it at the same moment.

    The tombstone is what keeps Bob's insert placeable. If deletion removed the
    element, Bob's operation would name an anchor that no longer exists.
    """
    alice, bob = RGA("alice"), RGA("bob")
    sync(alice, bob, ops=alice.insert_text(0, "abc"))

    delete_op = alice.delete(1)  # remove 'b'
    insert_op = bob.insert(2, "X")  # anchor to 'b', which bob still sees

    alice.apply(insert_op)
    bob.apply(delete_op)

    assert alice.text() == bob.text() == "aXc"
    assert alice.state() == bob.state()


def test_insert_that_outruns_its_origin_is_buffered_then_applied() -> None:
    """A whole chain arrives backwards and nothing is dropped or misplaced."""
    alice, bob = RGA("alice"), RGA("bob")
    first = alice.insert(0, "a")
    second = alice.insert(1, "b")
    third = alice.insert(2, "c")

    bob.apply(third)  # origin 'b' unknown
    assert bob.text() == "" and bob.pending == 1
    bob.apply(second)  # origin 'a' still unknown
    assert bob.text() == "" and bob.pending == 2

    bob.apply(first)  # unblocks the whole chain at once
    assert bob.text() == "abc"
    assert bob.pending == 0
    assert alice.state() == bob.state()


def test_duplicate_delivery_is_idempotent() -> None:
    """Re-delivery is normal on a lossy link and must not double-apply."""
    alice, bob = RGA("alice"), RGA("bob")
    insert_op = alice.insert(0, "x")
    for _ in range(3):
        bob.apply(insert_op)
    assert bob.text() == "x"
    assert len(bob.state()) == 1

    delete_op = alice.delete(0)
    for _ in range(3):
        bob.apply(delete_op)
    assert bob.text() == ""
    assert bob.tombstones == 1


def test_duplicate_delivery_of_a_buffered_insert_is_idempotent() -> None:
    alice, bob = RGA("alice"), RGA("bob")
    first = alice.insert(0, "a")
    second = alice.insert(1, "b")

    bob.apply(second)
    bob.apply(second)  # still buffered; must not queue twice
    assert bob.pending == 1

    bob.apply(first)
    assert bob.text() == "ab"
    assert len(bob.state()) == 2


def test_lamport_clock_advances_past_observed_remote_operations() -> None:
    """A replica's next operation must outrank everything it has already seen.

    Otherwise a replica that has been quiet keeps minting low timestamps and its
    edits sort to positions that have nothing to do with when they happened.
    """
    alice, bob = RGA("alice"), RGA("bob")
    ops = alice.insert_text(0, "abcde")
    assert ops[-1].id.ts == 5
    assert bob.insert(0, "z").id.ts == 1  # bob has seen nothing yet

    for op in ops:
        bob.apply(op)
    assert bob.insert(0, "y").id.ts == 6  # now past everything observed


def test_apply_rejects_unknown_operation_types() -> None:
    with pytest.raises(TypeError):
        RGA("alice").apply("insert an x please")  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# Convergence is asserted on structure, not on rendered text
# ----------------------------------------------------------------------


def test_identical_text_with_different_structure_is_caught_by_state() -> None:
    """`text()` is too weak an equality check to prove convergence.

    Two replicas can render the same string while holding different structure,
    and the difference only becomes visible text on some later operation. This
    is why every convergence assertion in this suite compares `state()`.
    """
    alice, bob = RGA("alice"), RGA("bob")
    a_op = alice.insert(0, "x")
    b_op = bob.insert(0, "x")  # same character, different identifier

    assert alice.text() == bob.text() == "x"
    assert alice.state() != bob.state()


# ----------------------------------------------------------------------
# Purity: this module is logic, and stays logic
# ----------------------------------------------------------------------


def test_crdt_module_imports_no_network_or_database_code() -> None:
    """The plan requires pure logic, so assert it rather than trusting review.

    Keeping the CRDT free of I/O is what makes it testable in microseconds and
    lets task 3 hammer it with thousands of randomised orderings.
    """
    import server.crdt

    source = pathlib.Path(server.crdt.__file__).read_text(encoding="utf-8")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    forbidden = {
        "asyncio", "fastapi", "http", "httpx", "psycopg", "requests",
        "socket", "sqlite3", "ssl", "urllib", "uvicorn", "websockets",
    }
    assert not (imported & forbidden), f"crdt.py must stay pure: {imported & forbidden}"


def test_crdt_module_imports_no_crdt_library() -> None:
    """The from-scratch implementation is the project; importing one guts it."""
    import server.crdt

    source = pathlib.Path(server.crdt.__file__).read_text(encoding="utf-8")
    lowered = source.lower()
    for library in ("yjs", "y_py", "ypy", "automerge", "pycrdt", "loro"):
        assert f"import {library}" not in lowered


def test_element_and_op_types_are_the_documented_shape() -> None:
    element = Element(id=OpId(1, "alice"), value="a")
    assert element.deleted is False
    assert Insert(id=OpId(1, "a"), value="x", origin=None).origin is None
    assert Delete(target=OpId(1, "a")).target == OpId(1, "a")
    assert str(OpId(3, "alice")) == "3@alice"
