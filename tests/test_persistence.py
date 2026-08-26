"""Durability: a document must outlive the process that was serving it.

Three layers, deliberately separate, because they fail for different reasons and
a single end-to-end test would not say which broke:

  1. The STORE on its own: append, snapshot, compact, reload.
  2. The DOCUMENT rebuilt from a store, which is the reload path a restart takes.
  3. A real server PROCESS killed and started again, which is the only test that
     proves the wiring rather than the pieces.

The assertion everywhere is on `state()`, not on `text()`. Two replicas can print
the same string while holding different structure, and that difference surfaces
as divergence on the very next operation, so comparing rendered text would let a
real bug through. Tombstones are part of that structure and are compared too:
losing them on reload would place a later insert somewhere else entirely.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

import pytest

from server.crdt import RGA
from server.hub import SNAPSHOT_EVERY, Document
from server.store import Store

from helpers import join, run_async

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="persistence needs DATABASE_URL"
)


@pytest.fixture
def store() -> Store:
    s = Store(DATABASE_URL)
    s.migrate()
    yield s
    s.close()


@pytest.fixture
def pdoc(request: pytest.FixtureRequest, store: Store) -> str:
    """A document id unique to the test, wiped before AND after it runs.

    The database outlives the test run, so a stable id without cleanup means
    every run appends to the last one's data. That is exactly what happened the
    first time these tests ran: sequence numbers, snapshot positions and the
    restored text were all doubled, and every assertion that pinned an exact
    number failed for a reason that had nothing to do with the code.

    Wiped on the way IN as well as out, so a run that crashed halfway does not
    poison the next one.
    """
    doc_id = f"persist-{request.node.name}"
    store.delete_document(doc_id)
    yield doc_id
    store.delete_document(doc_id)


# ----------------------------------------------------------------------
# 1. The store
# ----------------------------------------------------------------------


def test_operations_survive_and_replay_in_order(store: Store, pdoc: str) -> None:
    author = RGA("alice")
    for seq, op in enumerate(author.insert_text(0, "durable"), start=1):
        store.append(pdoc, seq, op)

    loaded = store.load(pdoc)
    assert loaded.snapshot is None, "nothing was snapshotted yet"
    assert loaded.seq == 7

    rebuilt = RGA("server")
    for _seq, op in loaded.ops:
        rebuilt.apply(op)
    assert rebuilt.text() == "durable"


def test_appending_the_same_position_twice_is_ignored(store: Store, pdoc: str) -> None:
    """An append-only log has to be idempotent at its own primary key.

    A client that retries after a dropped acknowledgement resubmits, and the log
    must absorb that rather than raise or double-count.
    """
    author = RGA("alice")
    op = author.insert(0, "x")
    store.append(pdoc, 1, op)
    store.append(pdoc, 1, op)
    assert len(store.load(pdoc).ops) == 1


def test_snapshot_then_replay_reconstructs_the_document(store: Store, pdoc: str) -> None:
    """The plan's named coverage: snapshot, then replay only what came after."""
    author = RGA("alice")
    seq = 0
    for op in author.insert_text(0, "hello world"):
        seq += 1
        store.append(pdoc, seq, op)
    # Delete inside the text so a tombstone has to survive the round trip.
    for op in author.delete_range(5, 1):
        seq += 1
        store.append(pdoc, seq, op)

    store.write_snapshot(pdoc, seq, author.snapshot())
    snapshot_seq = seq

    # More work happens AFTER the snapshot.
    for op in author.insert_text(len(author.text()), "!"):
        seq += 1
        store.append(pdoc, seq, op)

    loaded = store.load(pdoc)
    assert loaded.snapshot_seq == snapshot_seq
    assert len(loaded.ops) == 1, "only the tail after the snapshot should be replayed"

    rebuilt = RGA.from_snapshot(loaded.snapshot)
    for _seq, op in loaded.ops:
        rebuilt.apply(op)
    assert rebuilt.state() == author.state()
    assert rebuilt.tombstones == author.tombstones


def test_compaction_bounds_the_log_without_losing_the_document(
    store: Store, pdoc: str
) -> None:
    """A snapshot bounds REPLAY; deleting what it absorbed bounds STORAGE."""
    author = RGA("alice")
    seq = 0
    for op in author.insert_text(0, "compact me"):
        seq += 1
        store.append(pdoc, seq, op)

    assert len(store.load(pdoc).ops) == 10

    store.write_snapshot(pdoc, seq, author.snapshot())
    removed = store.compact(pdoc, seq)
    assert removed == 10

    loaded = store.load(pdoc)
    assert loaded.ops == [], "compaction should have removed everything absorbed"
    rebuilt = RGA.from_snapshot(loaded.snapshot)
    assert rebuilt.state() == author.state(), "the document survived compaction"


def test_a_replica_with_buffered_operations_refuses_to_snapshot() -> None:
    """A snapshot of an inconsistent replica would silently drop an operation.

    An insert whose origin has not arrived has no position yet, so there is
    nothing to record for it. Refusing is the only safe answer.
    """
    ghost = RGA("ghost")
    ghost.insert(0, "g")            # never delivered
    orphan = ghost.insert(1, "h")   # depends on the one above

    replica = RGA("bob")
    replica.apply(orphan)
    assert replica.pending == 1, "the orphan should be buffered, not placed"

    with pytest.raises(ValueError, match="buffered"):
        replica.snapshot()


# ----------------------------------------------------------------------
# 2. The document reload path
# ----------------------------------------------------------------------


def test_a_document_rebuilds_itself_from_storage(store: Store, pdoc: str) -> None:
    original = Document(pdoc, store)
    author = RGA("alice")
    for op in author.insert_text(0, "rebuilt from disk"):
        original.admit(op)

    # A brand new Document object, same id, same store: this is what a restart
    # does, minus the process boundary.
    reloaded = Document(pdoc, store)
    assert reloaded.replica.text() == "rebuilt from disk"
    assert reloaded.replica.state() == original.replica.state()
    assert reloaded.seq == original.seq, "the sequence must continue, not restart"


def test_a_reloaded_document_keeps_numbering_where_it_left_off(
    store: Store, pdoc: str
) -> None:
    """Restarting the numbering would corrupt every client's catch-up cursor."""
    first = Document(pdoc, store)
    author = RGA("alice")
    for op in author.insert_text(0, "abc"):
        first.admit(op)
    assert first.seq == 3

    second = Document(pdoc, store)
    entry = second.admit(author.insert(3, "d"))
    assert entry is not None and entry.seq == 4


def test_a_document_snapshots_itself_and_keeps_the_log_bounded(
    store: Store, pdoc: str
) -> None:
    """Snapshotting is automatic, and compaction follows it."""
    doc = Document(pdoc, store)
    author = RGA("alice")
    text = "x" * (SNAPSHOT_EVERY + 5)
    for op in author.insert_text(0, text):
        doc.admit(op)

    loaded = store.load(pdoc)
    assert loaded.snapshot is not None, "a snapshot should have been taken automatically"
    assert loaded.snapshot_seq == SNAPSHOT_EVERY
    assert len(loaded.ops) == 5, "only the tail after the snapshot should remain"

    reloaded = Document(pdoc, store)
    assert reloaded.replica.text() == text
    assert reloaded.seq == len(text)


def test_a_document_without_a_store_persists_nothing(store: Store, pdoc: str) -> None:
    """The in-memory mode the public demo runs in, pinned so it keeps working."""
    doc = Document(pdoc, None)
    author = RGA("alice")
    for op in author.insert_text(0, "ephemeral"):
        doc.admit(op)
    assert doc.replica.text() == "ephemeral"
    assert store.load(pdoc).ops == [], "nothing should have been written"


# ----------------------------------------------------------------------
# 3. A real process restart
# ----------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _start_server(port: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.app:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "error"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return proc
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError("server exited during start-up")
            time.sleep(0.1)
    proc.kill()
    raise RuntimeError("server did not start within 30s")


def test_a_document_survives_a_full_server_restart(pdoc: str) -> None:
    """The plan's task-9 verification, with a real process boundary.

    A separate uvicorn process, killed outright rather than shut down politely,
    because a graceful stop is the easy case and a crash is the one that loses
    data.
    """
    port = _free_port()
    url = f"ws://127.0.0.1:{port}"
    proc = _start_server(port)
    try:
        async def write() -> list:
            alice = await join(url, pdoc, "alice")
            await alice.type(0, "survives a restart")
            await alice.pump(18)
            state = alice.rga.state()
            await alice.close()
            return state

        before = run_async(write)
    finally:
        proc.kill()
        proc.wait(timeout=15)

    # A different process entirely, sharing only the database.
    proc = _start_server(port)
    try:
        async def read() -> list:
            carol = await join(url, pdoc, "carol")
            state = carol.rga.state()
            await carol.close()
            return state

        after = run_async(read)
    finally:
        proc.kill()
        proc.wait(timeout=15)

    assert after == before, "the document did not survive the restart byte for byte"
    assert "".join(char for _id, char, deleted in after if not deleted) == "survives a restart"


# ----------------------------------------------------------------------
# 4. Compaction must not strand a newcomer
# ----------------------------------------------------------------------


def test_a_new_client_joining_a_compacted_document_gets_all_of_it(
    server_url: str, store: Store, pdoc: str
) -> None:
    """The bug compaction introduced, and the reason welcome can carry state.

    Replay cannot catch up a client that starts before the compaction floor: the
    operations it would need are deleted, and the survivors anchor to characters
    it has never heard of. The failure is silent and total. The server holds the
    document perfectly, sends the few operations it still has, the client buffers
    every one of them waiting for origins that will never arrive, and both sides
    believe the exchange succeeded while the client shows an EMPTY document.

    Measured before the fix: 53 characters on the server, 3 operations sent, 0
    characters at the client.
    """
    author = RGA("alice")
    text = "c" * (SNAPSHOT_EVERY + 3)
    doc = Document(pdoc, store)
    for op in author.insert_text(0, text):
        doc.admit(op)

    # Compaction really did remove the history.
    loaded = store.load(pdoc)
    assert loaded.snapshot is not None
    assert len(loaded.ops) == 3, "the bulk of the log should be gone"

    async def scenario() -> None:
        newcomer = await join(server_url, pdoc, "newcomer")
        assert newcomer.rga.text() == text, "the newcomer did not receive the document"
        assert newcomer.rga.state() == doc.replica.state()
        # Its OWN identity, not the server's. Adopting the snapshot's replica id
        # would mint identifiers under the server's name and collide with it.
        assert newcomer.rga.replica_id == "newcomer"
        # And it can still edit, with identifiers that do not clash.
        op = newcomer.rga.insert(0, "!")
        assert op.id.replica == "newcomer"
        await newcomer.close()

    run_async(scenario)


def test_an_uncompacted_document_still_arrives_as_operations(
    server_url: str, store: Store, pdoc: str
) -> None:
    """The snapshot path is the exception, not the new normal.

    A short document must still be replayed, so the ordinary case keeps its
    smaller frame and the snapshot stays reserved for when replay cannot work.
    """
    author = RGA("alice")
    doc = Document(pdoc, store)
    for op in author.insert_text(0, "short"):
        doc.admit(op)

    async def scenario() -> None:
        newcomer = await join(server_url, pdoc, "newcomer")
        assert newcomer.rga.text() == "short"
        await newcomer.close()

    run_async(scenario)

    snapshot, history = Document(pdoc, store).history_from(0)
    assert snapshot is None, "a short document should not need a snapshot"
    assert len(history) == 5
