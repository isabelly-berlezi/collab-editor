"""The wire format: how an operation is written down so it survives a network.

Why this is its own module
--------------------------
The CRDT in `crdt.py` is pure logic and knows nothing about bytes. The transport
in `app.py` knows about sockets and knows nothing about placement rules. This
module is the seam between them, and it is deliberately pure: no sockets, no
database, no async. That makes the format independently testable, which matters
because a wire format is the hardest thing in a distributed system to change
later. By the time tasks 8 (reconnect), 9 (persistence) and 10 (multi-node) are
built, three separate consumers depend on this shape.

The envelope
------------
Every frame is one JSON object carrying, at minimum::

    {"v": 1, "t": "op", ...}

`v` is the protocol version. It exists so that a client built against an old
server fails loudly with `unsupported_version` instead of silently
misinterpreting a field that changed meaning. Versioning a protocol after it has
shipped is not really possible, so it goes in from the first frame.

`doc` rides on the frames that carry an operation even though the document is
already fixed by the URL path. That is redundant on a single node and stops
being redundant at task 10, where an operation crosses a pub/sub boundary
between server nodes and arrives with no connection context attached to it. The
same redundancy is what lets task 9 store a frame in an op log and replay it
later without a second table to say which document it belonged to.

Sequence numbers are a cursor, not an order
-------------------------------------------
Server-to-client operation frames carry `seq`, a per-document counter the server
assigns on arrival. It is tempting to read that as "the order operations happened
in". It is not, and the distinction is the whole reason this project uses a CRDT.

`seq` answers exactly one question: *what have I not seen yet?* A client that has
applied up to `seq` 41 reconnects, says `since: 41`, and gets 42 onward. That is
its only job.

Convergence is decided somewhere else entirely -- by the total order on `OpId`
inside `crdt.py`. If placement depended on `seq`, the server would be a central
sequencer, which is precisely the Operational Transformation design this project
rejected: it makes the server load-bearing for correctness and impossible to
replicate. The proof that `seq` is not load-bearing arrives at task 10, where two
server nodes assign *different* `seq` values to the same operation and every
client still converges.

Strict in, tolerant out
-----------------------
Client-to-server frames are validated exhaustively and rejected on anything
unexpected. They arrive from outside the trust boundary, and a permissive parser
there is how a malformed payload reaches the CRDT and corrupts a document.

Server-to-client frames are decoded leniently: unknown fields are ignored rather
than rejected. That asymmetry is deliberate. It means a later version can add a
field -- task 9 will add a `snapshot` to `welcome` -- without every older client
breaking on contact.

Identifiers on the wire
-----------------------
An `OpId` is written as ``"3@alice"``: its own `__str__`. A two-field object
would be more conventional and a two-element array would be a few bytes smaller,
but this form is unambiguous to parse (split once on the first `@`, so a replica
id may itself contain `@`), compact enough for task 12's throughput numbers, and
readable in a log line or a browser network tab without tooling. Debuggability
wins here because the volume is one short string per keystroke.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .crdt import Delete, Insert, Op, OpId

__all__ = [
    "PROTOCOL_VERSION",
    "MAX_REPLICA_ID_LENGTH",
    "MAX_DOC_ID_LENGTH",
    "MAX_FRAME_BYTES",
    "WireError",
    "Hello",
    "SubmitOp",
    "Presence",
    "ClientFrame",
    "Welcome",
    "OpBroadcast",
    "ErrorFrame",
    "Peer",
    "PresenceBroadcast",
    "ServerFrame",
    "encode_op_id",
    "decode_op_id",
    "encode_op",
    "decode_op",
    "decode_client_frame",
    "decode_server_frame",
    "encode_hello",
    "encode_submit_op",
    "encode_welcome",
    "encode_op_broadcast",
    "encode_error",
    "encode_presence",
    "encode_presence_broadcast",
]

PROTOCOL_VERSION = 1

# A replica id is not free-form text: it is half of every OpId in the document
# and it is what makes the total order total. Bounding it keeps an op frame small
# and stops one client from inflating every identifier in the log.
MAX_REPLICA_ID_LENGTH = 64

# A document id is a dictionary key on every node and a primary key column in
# Postgres, so an unbounded one is a memory and index problem rather than a
# cosmetic one. 200 is far past anything a person would type and far short of
# anything that costs.
MAX_DOC_ID_LENGTH = 200

# The largest client frame that will be parsed at all.
#
# Checked BEFORE json.loads, which is the point: parsing is where an oversized
# frame becomes expensive, and a megabyte of nested arrays costs real CPU before
# a single field has been validated. One operation is a couple of hundred bytes,
# so this is roughly two hundred times the largest legitimate frame.
MAX_FRAME_BYTES = 64 * 1024


class WireError(Exception):
    """A frame that could not be trusted.

    Carries a stable machine-readable `code` alongside the human `detail`,
    because a client needs to branch on *what* went wrong -- an unsupported
    version is worth telling the user to reload, a rejected operation is not.
    """

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


# ----------------------------------------------------------------------
# Identifiers
# ----------------------------------------------------------------------


def encode_op_id(id: OpId) -> str:
    """Write an identifier as ``ts@replica``."""
    return f"{id.ts}@{id.replica}"


def decode_op_id(raw: Any, field: str) -> OpId:
    """Read ``ts@replica`` back, rejecting anything the CRDT could not hold."""
    if not isinstance(raw, str):
        raise WireError("bad_op", f"{field} must be a string like '3@alice'")
    ts_text, separator, replica = raw.partition("@")
    if not separator:
        raise WireError("bad_op", f"{field} must be 'ts@replica', got {raw!r}")
    # `isdigit` alone accepts non-ASCII digits such as '٣', which int() would
    # happily parse into a number no other replica would ever produce.
    if not ts_text.isascii() or not ts_text.isdigit():
        raise WireError("bad_op", f"{field} timestamp must be a decimal integer, got {raw!r}")
    ts = int(ts_text)
    if ts < 1:
        raise WireError("bad_op", f"{field} timestamp must be >= 1, got {ts}")
    _check_replica_id(replica, f"{field} replica")
    return OpId(ts=ts, replica=replica)


def _check_replica_id(replica: str, field: str) -> None:
    if not replica:
        raise WireError("bad_replica", f"{field} must not be empty")
    if len(replica) > MAX_REPLICA_ID_LENGTH:
        raise WireError(
            "bad_replica",
            f"{field} must be at most {MAX_REPLICA_ID_LENGTH} characters, got {len(replica)}",
        )
    # Control characters would corrupt any log line the id is printed into, and
    # they are never meaningful in an identifier.
    if not replica.isprintable():
        raise WireError("bad_replica", f"{field} must not contain control characters")


# ----------------------------------------------------------------------
# Operations
# ----------------------------------------------------------------------


def encode_op(op: Op) -> dict[str, Any]:
    """Serialise one operation to a plain JSON-ready dict."""
    if isinstance(op, Insert):
        return {
            "k": "ins",
            "id": encode_op_id(op.id),
            "v": op.value,
            "origin": None if op.origin is None else encode_op_id(op.origin),
        }
    if isinstance(op, Delete):
        # No id and no timestamp: deletion is a grow-only set, so it is
        # idempotent by construction and needs neither. Task 9's op log supplies
        # the persistence envelope where an identifier would actually be read.
        return {"k": "del", "target": encode_op_id(op.target)}
    raise TypeError(f"unknown operation type: {type(op).__name__}")


def decode_op(raw: Any, *, strict: bool = False) -> Op:
    """Read one operation, rejecting anything the CRDT could not apply.

    `strict` additionally rejects unknown fields. It is set on the client-to-
    server path and left off on the server-to-client path; see the module
    docstring on "strict in, tolerant out".
    """
    if not isinstance(raw, dict):
        raise WireError("bad_op", "op must be an object")
    kind = raw.get("k")
    if kind == "ins":
        if strict:
            _reject_unknown(raw, {"k", "id", "v", "origin"}, "insert")
        value = raw.get("v")
        if not isinstance(value, str):
            raise WireError("bad_op", "insert value must be a string")
        # The CRDT stores exactly one code point per element, so a multi-character
        # value is not a large insert -- it is an insert this structure cannot
        # represent. Rejecting it here keeps the invariant at the boundary rather
        # than discovering it half-applied.
        if len(value) != 1:
            raise WireError(
                "bad_op", f"insert value must be exactly one character, got {len(value)}"
            )
        origin_raw = raw.get("origin")
        origin = None if origin_raw is None else decode_op_id(origin_raw, "op.origin")
        return Insert(id=decode_op_id(raw.get("id"), "op.id"), value=value, origin=origin)
    if kind == "del":
        if strict:
            _reject_unknown(raw, {"k", "target"}, "delete")
        return Delete(target=decode_op_id(raw.get("target"), "op.target"))
    raise WireError("bad_op", f"unknown operation kind: {kind!r}")


# ----------------------------------------------------------------------
# Client -> server frames
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Hello:
    """The opening frame: which document, as whom, and from what point.

    `since` is the last `seq` this client has already applied. 0 means "I have
    nothing, send me everything". Task 8's reconnect is this field and nothing
    else, which is why it is in the protocol from the first version rather than
    added when reconnection is built.
    """

    doc: str
    replica: str
    since: int = 0
    # A capability, not an identity. It says "the bearer may open this
    # document", which is the right shape when there are no user accounts:
    # inventing a login system to demonstrate authorisation would be a much
    # larger claim than this project can defend.
    token: str | None = None


@dataclass(frozen=True, slots=True)
class SubmitOp:
    """A client offering one operation it has already applied locally."""

    doc: str
    op: Op


@dataclass(frozen=True, slots=True)
class Presence:
    """Where one client's caret is sitting, right now.

    Deliberately does NOT carry a replica id. The server attributes presence to
    the connection it arrived on, so a client cannot announce a position on
    somebody else's behalf. `SubmitOp` gets the same treatment for the same
    reason: identity comes from the socket, never from the payload.

    `caret` is an `OpId`, not an offset, because that is how the editor itself
    addresses the caret. An index would be stale the moment any peer inserted
    ahead of it, which is the exact bug the caret anchoring exists to avoid.
    `None` means the caret sits before the first character, which has no
    identifier to name.
    """

    doc: str
    caret: OpId | None


ClientFrame = Hello | SubmitOp | Presence


def decode_client_frame(text: str) -> ClientFrame:
    """Parse and fully validate one frame from outside the trust boundary.

    The size check comes first, and before parsing rather than after. Everything
    below this line trusts that the input is bounded; `json.loads` on an
    unbounded string is where a hostile client gets to spend the server's CPU
    and memory before a single field has been looked at.
    """
    if len(text) > MAX_FRAME_BYTES:
        raise WireError(
            "frame_too_large",
            f"frame must be at most {MAX_FRAME_BYTES} bytes, got {len(text)}",
        )
    payload = _parse_object(text)
    _check_version(payload)
    kind = payload.get("t")
    if kind == "hello":
        _reject_unknown(payload, {"v", "t", "doc", "replica", "since", "token"}, "hello")
        replica = payload.get("replica")
        if not isinstance(replica, str):
            raise WireError("bad_replica", "hello.replica must be a string")
        _check_replica_id(replica, "hello.replica")
        since = payload.get("since", 0)
        if isinstance(since, bool) or not isinstance(since, int):
            raise WireError("malformed_frame", "hello.since must be an integer")
        if since < 0:
            raise WireError("malformed_frame", f"hello.since must be >= 0, got {since}")
        token = payload.get("token")
        if token is not None and (not isinstance(token, str) or len(token) > 512):
            raise WireError("malformed_frame", "hello.token must be a string of at most 512 characters")
        return Hello(doc=_require_doc(payload), replica=replica, since=since, token=token)
    if kind == "op":
        _reject_unknown(payload, {"v", "t", "doc", "op"}, "op")
        return SubmitOp(doc=_require_doc(payload), op=decode_op(payload.get("op"), strict=True))
    if kind == "presence":
        _reject_unknown(payload, {"v", "t", "doc", "caret"}, "presence")
        raw_caret = payload.get("caret")
        caret = None if raw_caret is None else decode_op_id(raw_caret, "presence.caret")
        return Presence(doc=_require_doc(payload), caret=caret)
    raise WireError("unknown_type", f"unknown frame type: {kind!r}")


# ----------------------------------------------------------------------
# Server -> client frames
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Welcome:
    """The server's answer to `hello`: everything needed to start editing.

    `ops` is the document's history from `since` onward, in log order. Replaying
    it rebuilds the document and, as a side effect, drags the client's Lamport
    clock past every timestamp already in use -- which is what stops a
    reconnecting client from re-issuing an identifier that the CRDT would then
    silently discard as a duplicate.

    Sending the whole history is honest but unbounded, and it is exactly what
    task 9's snapshot plus compaction exists to fix. The field is a list rather
    than a scalar so that adding `snapshot` alongside it is an additive change.
    """

    doc: str
    replica: str
    seq: int
    ops: list[tuple[int, Op]]
    # Present only when replaying operations cannot get the client to current
    # state, which happens once compaction has deleted what a newcomer would
    # need. Then the state itself is sent instead of the history that built it.
    snapshot: dict | None = None


@dataclass(frozen=True, slots=True)
class OpBroadcast:
    """One operation, as the server relays it, stamped with its log position."""

    doc: str
    seq: int
    op: Op


@dataclass(frozen=True, slots=True)
class ErrorFrame:
    """A refusal the client can branch on."""

    code: str
    detail: str


@dataclass(frozen=True, slots=True)
class Peer:
    """One other participant, and where their caret is."""

    replica: str
    caret: OpId | None


@dataclass(frozen=True, slots=True)
class PresenceBroadcast:
    """Everyone currently present in the document, as a whole list.

    The whole set every time rather than a diff. Presence is small and changes
    rarely compared with keystrokes, and a full list is idempotent: a client that
    misses one broadcast is corrected by the next one instead of drifting, which
    a stream of joins and leaves would not guarantee. Task 8's reconnection work
    gets this property for free.

    This never enters the operation log. Presence is EPHEMERAL: it has a
    different lifecycle from document state, it is never replayed to a joining
    client as history, and it expires on its own if a client goes quiet.
    """

    doc: str
    peers: list[Peer]


ServerFrame = Welcome | OpBroadcast | ErrorFrame | PresenceBroadcast


def decode_server_frame(text: str) -> ServerFrame:
    """Parse a frame from the server.

    Lenient about unknown fields on purpose: a server one version ahead may send
    a field this client has never heard of, and ignoring it is the difference
    between a client that keeps working and one that breaks on deploy day.
    """
    payload = _parse_object(text)
    _check_version(payload)
    kind = payload.get("t")
    if kind == "welcome":
        raw_ops = payload.get("ops")
        if not isinstance(raw_ops, list):
            raise WireError("malformed_frame", "welcome.ops must be a list")
        ops: list[tuple[int, Op]] = []
        for entry in raw_ops:
            if not isinstance(entry, dict):
                raise WireError("malformed_frame", "welcome.ops entries must be objects")
            ops.append((_require_seq(entry), decode_op(entry.get("op"))))
        replica = payload.get("replica")
        if not isinstance(replica, str):
            raise WireError("bad_replica", "welcome.replica must be a string")
        raw_snapshot = payload.get("snapshot")
        if raw_snapshot is not None and not isinstance(raw_snapshot, dict):
            raise WireError("malformed_frame", "welcome.snapshot must be an object")
        return Welcome(
            doc=_require_doc(payload),
            replica=replica,
            seq=_require_seq(payload),
            ops=ops,
            snapshot=raw_snapshot,
        )
    if kind == "op":
        return OpBroadcast(
            doc=_require_doc(payload), seq=_require_seq(payload), op=decode_op(payload.get("op"))
        )
    if kind == "presence":
        raw_peers = payload.get("peers")
        if not isinstance(raw_peers, list):
            raise WireError("malformed_frame", "presence.peers must be a list")
        peers: list[Peer] = []
        for entry in raw_peers:
            if not isinstance(entry, dict):
                raise WireError("malformed_frame", "presence.peers entries must be objects")
            replica_id = entry.get("replica")
            if not isinstance(replica_id, str):
                raise WireError("bad_replica", "presence.peers[].replica must be a string")
            raw_caret = entry.get("caret")
            peers.append(
                Peer(
                    replica=replica_id,
                    caret=None if raw_caret is None else decode_op_id(raw_caret, "presence.caret"),
                )
            )
        return PresenceBroadcast(doc=_require_doc(payload), peers=peers)
    if kind == "error":
        code = payload.get("code")
        detail = payload.get("detail", "")
        if not isinstance(code, str) or not isinstance(detail, str):
            raise WireError("malformed_frame", "error.code and error.detail must be strings")
        return ErrorFrame(code=code, detail=detail)
    raise WireError("unknown_type", f"unknown frame type: {kind!r}")


# ----------------------------------------------------------------------
# Encoders
# ----------------------------------------------------------------------

# Compact separators and raw UTF-8 rather than \u escapes: a keystroke frame is
# mostly punctuation, and `ensure_ascii=False` keeps a non-Latin character one
# UTF-8 character instead of six ASCII ones. Task 12 measures bytes per op.
def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def encode_hello(doc: str, replica: str, since: int = 0, token: str | None = None) -> str:
    return _dumps(
        {
            "v": PROTOCOL_VERSION,
            "t": "hello",
            "doc": doc,
            "replica": replica,
            "since": since,
            **({"token": token} if token is not None else {}),
        }
    )


def encode_submit_op(doc: str, op: Op) -> str:
    return _dumps({"v": PROTOCOL_VERSION, "t": "op", "doc": doc, "op": encode_op(op)})


def encode_welcome(
    doc: str,
    replica: str,
    seq: int,
    ops: list[tuple[int, Op]],
    snapshot: dict | None = None,
) -> str:
    return _dumps(
        {
            "v": PROTOCOL_VERSION,
            "t": "welcome",
            "doc": doc,
            "replica": replica,
            "seq": seq,
            "ops": [{"seq": entry_seq, "op": encode_op(op)} for entry_seq, op in ops],
            # Omitted entirely when absent rather than sent as null, so an
            # ordinary welcome stays the same bytes it was before this existed.
            **({"snapshot": snapshot} if snapshot is not None else {}),
        }
    )


def encode_op_broadcast(doc: str, seq: int, op: Op) -> str:
    return _dumps(
        {"v": PROTOCOL_VERSION, "t": "op", "doc": doc, "seq": seq, "op": encode_op(op)}
    )


def encode_presence(doc: str, caret: OpId | None) -> str:
    return _dumps(
        {
            "v": PROTOCOL_VERSION,
            "t": "presence",
            "doc": doc,
            "caret": None if caret is None else encode_op_id(caret),
        }
    )


def encode_presence_broadcast(doc: str, peers: list[Peer]) -> str:
    return _dumps(
        {
            "v": PROTOCOL_VERSION,
            "t": "presence",
            "doc": doc,
            "peers": [
                {
                    "replica": peer.replica,
                    "caret": None if peer.caret is None else encode_op_id(peer.caret),
                }
                for peer in peers
            ],
        }
    )


def encode_error(code: str, detail: str) -> str:
    return _dumps({"v": PROTOCOL_VERSION, "t": "error", "code": code, "detail": detail})


# ----------------------------------------------------------------------
# Shared validation
# ----------------------------------------------------------------------


def _parse_object(text: str) -> dict[str, Any]:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise WireError("malformed_frame", f"not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise WireError("malformed_frame", "frame must be a JSON object")
    return payload


def _check_version(payload: dict[str, Any]) -> None:
    version = payload.get("v")
    # `isinstance(True, int)` is True in Python, so a bool would slip past a bare
    # int check and compare equal to version 1.
    if isinstance(version, bool) or not isinstance(version, int):
        raise WireError("malformed_frame", "frame must carry an integer 'v'")
    if version != PROTOCOL_VERSION:
        raise WireError(
            "unsupported_version",
            f"this server speaks protocol {PROTOCOL_VERSION}, frame declared {version}",
        )


def _reject_unknown(payload: dict[str, Any], allowed: set[str], where: str) -> None:
    """Refuse a client frame carrying a field this server does not know.

    Only ever applied to the client-to-server direction. Ignoring an unrecognised
    field there would mean silently accepting an operation that means something
    the server did not act on, and it is the seam a hostile payload would use to
    smuggle a field past validation. Protocol evolution is handled by `v`, not by
    tolerating stray keys on input.
    """
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise WireError("malformed_frame", f"{where} carries unknown field(s): {unknown}")


def _require_doc(payload: dict[str, Any]) -> str:
    doc = payload.get("doc")
    if not isinstance(doc, str) or not doc:
        raise WireError("malformed_frame", "frame must carry a non-empty 'doc'")
    if len(doc) > MAX_DOC_ID_LENGTH:
        raise WireError(
            "bad_doc",
            f"doc id must be at most {MAX_DOC_ID_LENGTH} characters, got {len(doc)}",
        )
    return doc


def _require_seq(payload: dict[str, Any]) -> int:
    seq = payload.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise WireError("malformed_frame", "frame must carry a non-negative integer 'seq'")
    return seq
