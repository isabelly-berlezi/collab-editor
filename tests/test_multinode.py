"""Two server nodes, one document, clients that have never met converging.

This is the file the CV's "distributed systems" claim rests on. Until it passes,
there is exactly one node and the architecture REQUIRES one, because document
state lives in the process. So the tests here are deliberately unkind: every one
of them puts the two clients on DIFFERENT processes that share nothing but
Postgres, and asserts on structure rather than on rendered text.

Why the nodes are real processes
--------------------------------
Two app instances inside one interpreter would share module-level state, and the
hub is module-level. They would converge for reasons that have nothing to do with
the pub/sub and the test would prove nothing. `start_node` spawns uvicorn, so the
only thing the two share is the database.

What could pass here while still being wrong
--------------------------------------------
Two nodes agreeing on TEXT while holding different structure, which surfaces as
divergence on the next edit. So `state()` is compared, tombstones included. And
agreement reached because one node simply replayed the other's whole log on
connect, which would work for two clients and collapse the moment they overlap:
the concurrency test below has both sides edit before either has seen the other.
"""

from __future__ import annotations

import asyncio
import os

import pytest

from helpers import Client, free_port, join, run_async, start_node, stop_node
from server import wire

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="multiple nodes need a shared database to coordinate through",
)

# Propagation is a notification plus a read, both local. Generous enough not to
# be flaky on a loaded machine, tight enough that a broken bus fails rather than
# hangs.
PROPAGATION_TIMEOUT = 15.0


@pytest.fixture
def two_nodes():
    """Two independent server processes sharing only Postgres."""
    ports = [free_port(), free_port()]
    procs = [start_node(port) for port in ports]
    try:
        yield [f"ws://127.0.0.1:{port}" for port in ports]
    finally:
        for proc in procs:
            stop_node(proc)


@pytest.fixture
def mdoc(request: pytest.FixtureRequest):
    from server.store import Store

    store = Store(DATABASE_URL)
    store.migrate()
    doc_id = f"multinode-{request.node.name}"
    store.delete_document(doc_id)
    yield doc_id
    store.delete_document(doc_id)
    store.close()


async def _drain(client: Client, seconds: float = 0.5) -> None:
    """Read whatever is waiting and APPLY it.

    `next_frame` returns a frame without applying it; only `pump` applies, and
    `pump` needs to know how many to expect. Neither fits here, because the whole
    question is how many operations crossed from the other node. Reading without
    applying is the mistake that made the first run of these tests look like a
    broken bus when the bus was fine and the replica was simply never updated.
    """
    deadline = asyncio.get_running_loop().time() + seconds
    while asyncio.get_running_loop().time() < deadline:
        try:
            frame = await asyncio.wait_for(client.next_frame(), timeout=0.25)
        except (TimeoutError, asyncio.TimeoutError):
            continue
        if isinstance(frame, wire.OpBroadcast):
            client.rga.apply(frame.op)
            client.seq = frame.seq


async def _confirmed(client: Client, count: int) -> None:
    """Wait until the SERVER has echoed back `count` of this client's operations.

    Not the same as the text appearing locally. A client applies its own edits
    optimistically, so `client.rga.text()` is correct the instant it types and
    says nothing about whether anything left the machine. Asserting on it and
    then having a second client join is a race the author always wins locally and
    usually loses across nodes: the first version of these tests did exactly that
    and saw two characters of a seventeen character document.

    The echo is the acknowledgement, which is the same property the reconnect
    work relies on.
    """
    await client.pump(count)


async def _await_text(client: Client, expected: str) -> None:
    """Read and apply until this client's replica shows `expected`."""
    deadline = asyncio.get_running_loop().time() + PROPAGATION_TIMEOUT
    while client.rga.text() != expected:
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(
                f"{client.replica} never saw {expected!r}; it has {client.rga.text()!r}"
            )
        await _drain(client, 0.5)


def test_an_edit_on_one_node_reaches_a_client_on_the_other(two_nodes, mdoc) -> None:
    """The plan's task-10 verification, in its simplest form."""

    async def scenario() -> None:
        node_a, node_b = two_nodes
        alice = await join(node_a, mdoc, "alice")
        bob = await join(node_b, mdoc, "bob")

        await alice.type(0, "across nodes")
        await _confirmed(alice, len("across nodes"))
        await _await_text(bob, "across nodes")

        assert alice.rga.state() == bob.rga.state()
        await alice.close()
        await bob.close()

    run_async(scenario, timeout=90)


def test_clients_on_different_nodes_converge_under_concurrency(two_nodes, mdoc) -> None:
    """Both sides edit before either has seen the other.

    The case a naive implementation gets wrong. If node B simply replayed node
    A's log on connect, this would still pass for a single sequential edit and
    fail here, because neither client's operations were built against a replica
    that had seen the other's.
    """

    async def scenario() -> None:
        node_a, node_b = two_nodes
        alice = await join(node_a, mdoc, "alice")
        bob = await join(node_b, mdoc, "bob")

        # Seed, and let it settle so both start from the same place.
        await alice.type(0, "SEED")
        await _confirmed(alice, 4)
        await _await_text(bob, "SEED")

        # Now both edit at the same index having seen only the seed.
        await alice.type(0, "AAA")
        await bob.type(0, "BBB")

        expected = sorted("SEED" + "AAA" + "BBB")
        deadline = asyncio.get_running_loop().time() + PROPAGATION_TIMEOUT
        while True:
            if (
                sorted(alice.rga.text()) == expected
                and sorted(bob.rga.text()) == expected
            ):
                break
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError(
                    f"did not converge\n  alice: {alice.rga.text()!r}\n"
                    f"  bob:   {bob.rga.text()!r}"
                )
            for client in (alice, bob):
                await _drain(client, 0.4)

        assert alice.rga.state() == bob.rga.state(), (
            "identical text but different structure: they have not converged, "
            "they have coincided"
        )
        await alice.close()
        await bob.close()

    run_async(scenario, timeout=120)


def test_sequence_numbers_are_global_not_per_node(two_nodes, mdoc) -> None:
    """The bug that makes two nodes impossible if it is not fixed.

    Sequence numbers used to be assigned in memory. Two nodes would each hand out
    1, 2, 3 for DIFFERENT operations, and a client's catch-up cursor would then
    mean something different depending on which node it reached, silently
    replaying or skipping work. They come from the database now, so every
    operation on a document has one position no matter who admitted it.
    """

    async def scenario() -> None:
        node_a, node_b = two_nodes
        alice = await join(node_a, mdoc, "alice")
        bob = await join(node_b, mdoc, "bob")

        await alice.type(0, "ab")
        await _confirmed(alice, 2)
        await _await_text(bob, "ab")
        await bob.type(2, "cd")
        await _confirmed(bob, 2)
        await _await_text(alice, "abcd")

        # Four operations, four distinct positions, no repeats across nodes.
        seqs = sorted(entry.seq for entry in _log_of(mdoc))
        assert seqs == [1, 2, 3, 4], seqs
        await alice.close()
        await bob.close()

    run_async(scenario, timeout=90)


def _log_of(doc_id: str):
    """Read the shared log directly, from neither node's point of view."""
    from server.hub import LoggedOp
    from server.store import Store

    store = Store(DATABASE_URL)
    try:
        return [LoggedOp(seq=seq, op=op) for seq, op in store.ops_after(doc_id, 0)]
    finally:
        store.close()


def test_a_node_that_joins_late_serves_the_whole_document(two_nodes, mdoc) -> None:
    """A node with no history of a document still answers a client correctly.

    It has never seen an operation for this document and holds nothing in
    memory, so everything it serves comes from the shared log. This is also what
    a newly deployed node does on its first request.
    """

    async def scenario() -> None:
        node_a, node_b = two_nodes
        alice = await join(node_a, mdoc, "alice")
        await alice.type(0, "written on node a")
        await _confirmed(alice, len("written on node a"))

        # Node B has never touched this document.
        carol = await join(node_b, mdoc, "carol")
        assert carol.rga.text() == "written on node a"
        assert carol.rga.state() == alice.rga.state()

        await alice.close()
        await carol.close()

    run_async(scenario, timeout=90)
