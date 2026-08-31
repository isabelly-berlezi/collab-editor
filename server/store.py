"""Durable storage for documents: an append-only operation log plus snapshots.

The log is the truth. A snapshot is a cache of "what the log up to seq N adds up
to", and can always be thrown away and rebuilt by replaying. That ordering
matters: it means a bug in snapshotting costs time on restart, not data.

Why snapshots exist at all
--------------------------
Without them, restarting a document means replaying every operation ever made to
it, so start-up cost grows without bound for the life of the document. A
snapshot lets replay begin near the end instead of at the beginning, and
compaction then deletes the operations the snapshot has already absorbed, so the
log itself stops growing without bound too.

Compaction is what makes the bound real. A snapshot alone bounds REPLAY; deleting
what it covers bounds STORAGE. Doing the first without the second just moves the
problem to the disk.

On writing synchronously
------------------------
`Document.admit` is deliberately synchronous, so that assigning a sequence
number, appending to the log and applying to the replica cannot be interleaved by
another coroutine. Persisting inside that window keeps the guarantee and makes an
operation durable BEFORE it is acknowledged to anyone, which is the property that
lets a client treat the echo as an acknowledgement.

The cost is a database round trip per operation, on the event loop. Against a
local Postgres that is a fraction of a millisecond and invisible at typing speed,
but it is a real ceiling and the honest next step is batching: accumulate
operations for a few milliseconds and write them in one statement, which trades a
little latency for a large throughput gain. Task 12 is where that would be
measured rather than guessed at.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass

import psycopg

from .crdt import Op
from .wire import decode_op, encode_op

__all__ = ["Store", "LoadedDocument", "SCHEMA"]


SCHEMA = """
CREATE TABLE IF NOT EXISTS operations (
    doc_id     text        NOT NULL,
    seq        bigint      NOT NULL,
    op         jsonb       NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (doc_id, seq)
);

-- The sequencer. A separate counter rather than MAX(seq) over operations,
-- because compaction deletes operations a snapshot has absorbed and the maximum
-- would then walk backwards and hand out numbers already used.
CREATE TABLE IF NOT EXISTS document_seq (
    doc_id text   NOT NULL PRIMARY KEY,
    seq    bigint NOT NULL
);

-- Which documents are protected, and by what.
--
-- The token is stored as a SHA-256 hash, never in the clear. A leaked backup or
-- an over-broad SELECT then yields nothing usable, which is the whole reason not
-- to store the secret itself. Absence of a row means the document is PUBLIC,
-- which is what keeps the open demo open.
CREATE TABLE IF NOT EXISTS document_acl (
    doc_id     text        NOT NULL PRIMARY KEY,
    token_hash text        NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS snapshots (
    doc_id     text        NOT NULL,
    seq        bigint      NOT NULL,
    state      jsonb       NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (doc_id, seq)
);
"""


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    """What a document looked like when it was last persisted.

    `snapshot` is None for a document that has never been snapshotted, in which
    case `ops` is its entire history and replay starts from an empty replica.
    """

    snapshot: dict | None
    snapshot_seq: int
    ops: list[tuple[int, Op]]

    @property
    def seq(self) -> int:
        """The highest sequence number this document had reached."""
        return self.ops[-1][0] if self.ops else self.snapshot_seq


class Store:
    """Postgres-backed persistence, one connection, reconnecting on demand.

    Sync rather than async on purpose; see the module docstring.
    """

    def __init__(self, url: str) -> None:
        self._url = url
        self._conn: psycopg.Connection | None = None

    # -- connection -----------------------------------------------------

    def _connection(self) -> psycopg.Connection:
        if self._conn is None or self._conn.closed:
            self._conn = psycopg.connect(self._url, autocommit=True, connect_timeout=5)
        return self._conn

    def close(self) -> None:
        if self._conn is not None and not self._conn.closed:
            self._conn.close()
        self._conn = None

    def ping(self) -> bool:
        """Round-trip a trivial query. True when the database actually answered.

        Deliberately goes through `_connection()` rather than opening a fresh
        socket, so what it checks is the connection the rest of the app is
        using. A probe that dials a brand new connection can report healthy
        while every real query fails on a cached socket that has gone away.

        Drops that cached connection on failure, so the next call reconnects.
        Without it a single blip latches the node into a permanent False, and a
        health check that can never recover is worse than none: it turns a
        transient outage into a manual restart.
        """
        try:
            with self._connection().cursor() as cur:
                cur.execute("select 1")
                return cur.fetchone() == (1,)
        except psycopg.Error:
            self.close()
            return False

    def migrate(self) -> None:
        """Create the tables if they are not there. Safe to run every start."""
        with self._connection().cursor() as cur:
            cur.execute(SCHEMA)

    # -- writing --------------------------------------------------------

    def append(self, doc_id: str, seq: int, op: Op) -> None:
        """Record one operation at its assigned position.

        `ON CONFLICT DO NOTHING` rather than an error: a client that retries after
        a dropped acknowledgement resubmits the same operation, the in-memory
        de-duplication already discards it, and this is the same defence one layer
        down. An append-only log should be idempotent at its own primary key.
        """
        with self._connection().cursor() as cur:
            cur.execute(
                "INSERT INTO operations (doc_id, seq, op) VALUES (%s, %s, %s) "
                "ON CONFLICT (doc_id, seq) DO NOTHING",
                (doc_id, seq, json.dumps(encode_op(op))),
            )

    # -- access control -------------------------------------------------

    @staticmethod
    def hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def protect_document(self, doc_id: str, token: str) -> None:
        """Require `token` to open this document from now on."""
        if not token:
            raise ValueError("a protecting token must not be empty")
        with self._connection().cursor() as cur:
            cur.execute(
                "INSERT INTO document_acl (doc_id, token_hash) VALUES (%s, %s) "
                "ON CONFLICT (doc_id) DO UPDATE SET token_hash = EXCLUDED.token_hash",
                (doc_id, self.hash_token(token)),
            )

    def unprotect_document(self, doc_id: str) -> None:
        with self._connection().cursor() as cur:
            cur.execute("DELETE FROM document_acl WHERE doc_id = %s", (doc_id,))

    def is_authorised(self, doc_id: str, token: str | None) -> bool:
        """True when this token may open this document.

        A document with no row is public, so the demo stays open to anyone. A
        protected document requires the token, compared with `compare_digest`:
        a plain `==` on secrets returns as soon as two bytes differ, and the time
        it takes leaks how much of a guess was right.
        """
        with self._connection().cursor() as cur:
            cur.execute("SELECT token_hash FROM document_acl WHERE doc_id = %s", (doc_id,))
            row = cur.fetchone()
        if row is None:
            return True
        if not token:
            return False
        return hmac.compare_digest(row[0], self.hash_token(token))

    def next_seq(self, doc_id: str) -> int:
        """Allocate the next position in this document's log, atomically.

        THE reason multiple nodes can serve one document. Sequence numbers were
        assigned in memory before this, which is correct for exactly one process
        and silently catastrophic for two: both would hand out 1, 2, 3 for
        DIFFERENT operations, and every client's catch-up cursor would then mean
        something different depending on which node it happened to reach.

        One statement, so two nodes racing cannot both receive the same number:
        the conflicting insert is serialised by the primary key and the update
        reads the row it just locked.
        """
        with self._connection().cursor() as cur:
            cur.execute(
                "INSERT INTO document_seq (doc_id, seq) VALUES (%s, 1) "
                "ON CONFLICT (doc_id) DO UPDATE SET seq = document_seq.seq + 1 "
                "RETURNING seq",
                (doc_id,),
            )
            return int(cur.fetchone()[0])

    def current_seq(self, doc_id: str) -> int:
        """The highest position handed out so far. 0 for an untouched document."""
        with self._connection().cursor() as cur:
            cur.execute("SELECT seq FROM document_seq WHERE doc_id = %s", (doc_id,))
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def notify(self, doc_id: str) -> None:
        """Wake every node serving this document.

        Carries NO payload, deliberately. The operation is already durable in the
        log, so the notification only has to say "there is something new for this
        document" and let each node read what it is missing. That makes a lost or
        coalesced notification harmless, keeps the 8000 byte payload limit
        irrelevant, and means a node that was down while the notification fired
        catches up the moment it reads the log again.
        """
        with self._connection().cursor() as cur:
            cur.execute("SELECT pg_notify('collab_doc', %s)", (doc_id,))

    def write_snapshot(self, doc_id: str, seq: int, state: dict) -> None:
        with self._connection().cursor() as cur:
            cur.execute(
                "INSERT INTO snapshots (doc_id, seq, state) VALUES (%s, %s, %s) "
                "ON CONFLICT (doc_id, seq) DO UPDATE SET state = EXCLUDED.state",
                (doc_id, seq, json.dumps(state)),
            )

    def compact(self, doc_id: str, through_seq: int) -> int:
        """Delete operations a snapshot has already absorbed, and older snapshots.

        Ordering is the whole safety argument: this is only ever called AFTER a
        snapshot at `through_seq` is committed, so everything removed here is
        already represented in durable state. Deleting first and snapshotting
        second would leave a window where a crash loses the document entirely.

        The snapshot at `through_seq` is kept; earlier ones are not, since a newer
        snapshot makes an older one unreachable.
        """
        with self._connection().cursor() as cur:
            cur.execute(
                "DELETE FROM operations WHERE doc_id = %s AND seq <= %s",
                (doc_id, through_seq),
            )
            removed = cur.rowcount
            cur.execute(
                "DELETE FROM snapshots WHERE doc_id = %s AND seq < %s",
                (doc_id, through_seq),
            )
        return removed

    # -- reading --------------------------------------------------------

    def load(self, doc_id: str) -> LoadedDocument:
        """The latest snapshot plus every operation after it, in order."""
        with self._connection().cursor() as cur:
            cur.execute(
                "SELECT seq, state FROM snapshots WHERE doc_id = %s "
                "ORDER BY seq DESC LIMIT 1",
                (doc_id,),
            )
            row = cur.fetchone()
            snapshot_seq = 0
            snapshot: dict | None = None
            if row is not None:
                snapshot_seq, snapshot = int(row[0]), row[1]

            cur.execute(
                "SELECT seq, op FROM operations WHERE doc_id = %s AND seq > %s "
                "ORDER BY seq ASC",
                (doc_id, snapshot_seq),
            )
            ops = [(int(seq), decode_op(raw)) for seq, raw in cur.fetchall()]

        return LoadedDocument(snapshot=snapshot, snapshot_seq=snapshot_seq, ops=ops)

    def ops_after(self, doc_id: str, seq: int) -> list[tuple[int, Op]]:
        """Everything logged after `seq`, in order. The multi-node read path."""
        with self._connection().cursor() as cur:
            cur.execute(
                "SELECT seq, op FROM operations WHERE doc_id = %s AND seq > %s "
                "ORDER BY seq ASC",
                (doc_id, seq),
            )
            return [(int(row[0]), decode_op(row[1])) for row in cur.fetchall()]

    def documents(self) -> list[str]:
        """Every document that has anything stored, snapshotted or logged."""
        with self._connection().cursor() as cur:
            cur.execute(
                "SELECT doc_id FROM operations "
                "UNION SELECT doc_id FROM snapshots ORDER BY 1"
            )
            return [row[0] for row in cur.fetchall()]

    def delete_document(self, doc_id: str) -> None:
        """Remove one document entirely. For tests and for an explicit delete."""
        with self._connection().cursor() as cur:
            cur.execute("DELETE FROM operations WHERE doc_id = %s", (doc_id,))
            cur.execute("DELETE FROM snapshots WHERE doc_id = %s", (doc_id,))
            cur.execute("DELETE FROM document_seq WHERE doc_id = %s", (doc_id,))
            cur.execute("DELETE FROM document_acl WHERE doc_id = %s", (doc_id,))

    def delete_documents_with_prefix(self, prefix: str) -> None:
        """Remove every document whose id starts with `prefix`.

        Uses `strpos` rather than `LIKE`, deliberately. A test-derived id such as
        `doc-test_documents_are_isolated` is full of underscores, and `_` is a
        single-character wildcard in `LIKE`, so the obvious version would match
        far more than intended and quietly delete other documents. `strpos(x, p)
        = 1` has no pattern language to get wrong.
        """
        with self._connection().cursor() as cur:
            cur.execute("DELETE FROM operations WHERE strpos(doc_id, %s) = 1", (prefix,))
            cur.execute("DELETE FROM snapshots WHERE strpos(doc_id, %s) = 1", (prefix,))
            cur.execute("DELETE FROM document_seq WHERE strpos(doc_id, %s) = 1", (prefix,))
            cur.execute("DELETE FROM document_acl WHERE strpos(doc_id, %s) = 1", (prefix,))

    def truncate(self) -> None:
        """Wipe everything. For tests only; never called by the application."""
        with self._connection().cursor() as cur:
            cur.execute("TRUNCATE operations, snapshots, document_seq, document_acl")
