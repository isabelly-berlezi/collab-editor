"""FastAPI application: the HTTP surface and the WebSocket transport.

The transport is thin by design. It owns sockets, the handshake, and the
translation between frames and objects; it owns no placement logic and no
convergence rules. Those live in `crdt.py` (pure logic) and `hub.py` (documents
and rooms), neither of which knows a socket exists.

That separation is what makes the interesting parts testable without a network,
and it is what task 10 relies on: adding a second server node means giving `Hub`
another kind of member to broadcast to, not rewriting this file.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import ConfigError, database_url, presence_ttl
from .bus import Bus
from .hub import Hub, ReplicaTaken
from .limits import TokenBucket
from .store import Store
from .wire import (
    Hello,
    Peer,
    Presence,
    SubmitOp,
    WireError,
    decode_client_frame,
    encode_error,
    encode_op_broadcast,
    encode_presence_broadcast,
    encode_welcome,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Subscribe to the change bus for as long as this node is serving.

    Only when there is a database. Without one the node is the only node by
    definition, there is nothing to subscribe to, and the public demo runs in
    exactly that mode.
    """
    if STORE is not None and BUS is not None:
        await BUS.start(_on_document_changed)
    try:
        yield
    finally:
        if BUS is not None:
            await BUS.stop()


app = FastAPI(title="collab-editor", version="0.1.0", lifespan=lifespan)

CLIENT_DIR = Path(__file__).resolve().parent.parent / "client"

# One hub per process. Task 10 gives each node its own and joins them over a
# pub/sub; nothing here assumes it is the only one.
def _build_store() -> Store | None:
    """A store when the deployment has a database, None when it does not.

    Both are legitimate. The public demo runs deliberately without one, because
    only /health touched Postgres before this task and provisioning a database
    for a health check would have bought nothing. A document there lives for as
    long as the process does, which is honest for a demo and is exactly what the
    CV declines to claim.

    An ABSENT DATABASE_URL is therefore a supported mode. An unreachable one is
    not: that is a misconfiguration, and failing at start-up is far better than
    accepting keystrokes for an hour and losing them all on restart, which is
    what silently degrading to memory would do.
    """
    try:
        url = database_url()
    except ConfigError:
        return None
    store = Store(url)
    store.migrate()
    return store


STORE = _build_store()
HUB = Hub(STORE)
BUS = Bus(database_url()) if STORE is not None else None


async def _on_document_changed(doc_id: str) -> None:
    """A node somewhere appended to this document. Read it and pass it on.

    Ignores documents this node is not serving. The notification is broadcast to
    every node, but a node with nobody editing that document has no reason to
    load it, and doing so would put every document on every node.

    The operations are read from the log rather than taken from the
    notification, so this is also how a node recovers from a notification it
    never saw: any later one for the same document pulls the gap along with it.
    """
    room = HUB.existing_room(doc_id)
    if room is None:
        return
    for entry in room.doc.catch_up():
        await room.broadcast(encode_op_broadcast(doc_id, entry.seq, entry.op))

# RFC 6455 close codes. 1002 is a protocol violation -- the frame was not
# something this server can speak. 1008 is a policy violation -- the frame was
# well formed and refused anyway.
CLOSE_PROTOCOL_ERROR = 1002
CLOSE_POLICY_VIOLATION = 1008
CLOSE_UNAUTHORISED = 1008


# The public 503 body. Fixed text, never the driver's message: psycopg names the
# host, the port and the socket path it tried, and this endpoint is reachable by
# anyone. A health check tells a stranger WHETHER the node is serving; it does
# not tell them where its database lives.
DEGRADED_DETAIL = "the configured database did not answer"


def _health_payload(store: Store | None) -> tuple[int, dict[str, object]]:
    """The health report for a node backed by `store`, as (status, body).

    Split out from the route so both modes are testable without standing up a
    server in each, and because the mode decision is the whole of the logic --
    the HTTP wrapper is the uninteresting part.

    The mode is read from the store this process is ACTUALLY serving with, not
    from the environment at request time. The two can disagree: the store is
    built once at import, so an environment edited afterwards would have this
    endpoint describe a node that does not exist.
    """
    if store is None:
        # Serving without a database. A supported mode, not a fault: this is
        # what `_build_store` documents and what the public demo runs in. The
        # old code raised ConfigError here and answered 503 "misconfigured",
        # which told every reader and every uptime check that a perfectly
        # working node was broken.
        return 200, {
            "status": "ok",
            "mode": "ephemeral",
            "database": False,
            "version": app.version,
        }

    if store.ping():
        return 200, {
            "status": "ok",
            "mode": "durable",
            "database": True,
            "version": app.version,
        }

    # Configured with a database that did not answer. This is the only failure
    # a 503 should report: the node promised durability it cannot currently
    # deliver, which is a genuine fault rather than a chosen mode.
    return 503, {
        "status": "degraded",
        "mode": "durable",
        "database": False,
        "detail": DEGRADED_DETAIL,
    }


@app.get("/health")
def health() -> JSONResponse:
    """Liveness, plus a real round-trip to the database when there is one.

    There are two ways to get this endpoint wrong, and this one has now been
    both.

    It can report "ok" without touching its dependencies, which tells you
    nothing. So a configured database is genuinely queried, never assumed.

    Or it can report a fault for a dependency the deployment deliberately does
    not have. An absent DATABASE_URL is a SUPPORTED mode -- `_build_store`'s own
    docstring says so, and the public demo runs in exactly it -- so the answer is
    200 naming the mode, not a 503 handing a public reader instructions for
    setting up a database it was never meant to have.
    """
    status, body = _health_payload(STORE)
    return JSONResponse(status_code=status, content=body)


@app.websocket("/ws/{doc_id}")
async def document_socket(websocket: WebSocket, doc_id: str) -> None:
    """One client's connection to one document.

    The shape is: handshake once, then loop on operations.

    Errors are handled at two different severities, and the split is deliberate.
    A bad *handshake* is fatal -- the connection never became meaningful, so it
    is refused and closed. A bad frame *after* the handshake is reported and the
    connection survives: the operation was rejected before it reached the CRDT,
    so no state is at risk, and dropping a user's live editing session over one
    malformed message would turn a client-side bug into data loss. Task 11 adds
    the rate limiting that stops a hostile client from exploiting that patience.
    """
    await websocket.accept()
    room = HUB.room(doc_id)
    replica: str | None = None

    try:
        # ---- handshake -------------------------------------------------
        try:
            frame = decode_client_frame(await _receive_text(websocket))
        except WireError as exc:
            await _refuse(websocket, exc.code, exc.detail, CLOSE_PROTOCOL_ERROR)
            return

        if not isinstance(frame, Hello):
            await _refuse(
                websocket,
                "expected_hello",
                "the first frame on a connection must be 'hello'",
                CLOSE_PROTOCOL_ERROR,
            )
            return
        if frame.doc != doc_id:
            await _refuse(
                websocket,
                "doc_mismatch",
                f"connected to {doc_id!r} but hello names {frame.doc!r}",
                CLOSE_PROTOCOL_ERROR,
            )
            return

        # Authorisation before membership. Refusing the CONNECTION is what makes
        # read and write both impossible: there is no way to receive the welcome
        # frame and no way to submit an operation, because there is no socket.
        # Checking after joining would leak the document's existence and its
        # current sequence number to anyone who asked.
        if STORE is not None and not STORE.is_authorised(doc_id, frame.token):
            await _refuse(
                websocket,
                "unauthorized",
                "this document requires a token",
                CLOSE_UNAUTHORISED,
            )
            return

        try:
            room.join(frame.replica, websocket)
        except ReplicaTaken:
            await _refuse(
                websocket,
                "replica_taken",
                f"replica id {frame.replica!r} is already connected to this document",
                CLOSE_POLICY_VIOLATION,
            )
            return
        replica = frame.replica

        # Be current with the SHARED log before answering, not merely with what
        # this node happens to hold. A node that has not yet seen a peer's
        # operations would otherwise send a stale document as history, and the
        # client would believe it, because a welcome frame is authoritative. Which
        # node a client reaches is arbitrary, so any node answering from a
        # partial view makes the whole document arbitrary.
        room.doc.catch_up()

        # Catch-up before anything else, so the client's first broadcast cannot
        # arrive ahead of the history it depends on. The CRDT would buffer an
        # early operation rather than lose it, but keeping the stream ordered
        # means a client can trust `seq` to be gap-free from the first frame.
        snapshot, history = room.doc.history_from(frame.since)
        await websocket.send_text(
            encode_welcome(
                doc=doc_id,
                replica=replica,
                seq=room.doc.seq,
                ops=[(entry.seq, entry.op) for entry in history],
                snapshot=snapshot,
            )
        )

        # Presence starts the moment the handshake completes, with the caret
        # unknown until the client says otherwise. Announcing here means a
        # joining client appears to the room immediately rather than only after
        # it first moves its cursor.
        room.note_presence(replica, None, time.monotonic())
        await _broadcast_presence(room, doc_id)

        # One bucket per CONNECTION, not per replica id. A replica id is chosen
        # by the client and can be changed at will, so a per-id limit is a limit
        # an attacker opts out of by picking a new name.
        bucket = TokenBucket()

        # ---- steady state ----------------------------------------------
        while True:
            try:
                frame = decode_client_frame(await _receive_text(websocket))
            except WireError as exc:
                await websocket.send_text(encode_error(exc.code, exc.detail))
                continue

            # Any frame at all proves this connection is alive, so refresh the
            # presence clock before deciding what the frame actually is. A client
            # that only submits operations is obviously present, and used to
            # expire out of the list while visibly typing.
            room.touch_presence(replica, time.monotonic())

            if isinstance(frame, Hello):
                await websocket.send_text(
                    encode_error("already_joined", "'hello' may only be sent once")
                )
                continue
            if isinstance(frame, Presence):
                if frame.doc != doc_id:
                    await websocket.send_text(
                        encode_error(
                            "doc_mismatch",
                            f"connected to {doc_id!r} but presence names {frame.doc!r}",
                        )
                    )
                    continue
                # Attributed to THIS connection's replica, never to whatever the
                # payload might have claimed. Identity comes from the socket.
                room.note_presence(replica, frame.caret, time.monotonic())
                await _broadcast_presence(room, doc_id)
                continue
            if not isinstance(frame, SubmitOp):  # pragma: no cover - exhaustive
                await websocket.send_text(
                    encode_error("unknown_type", "unhandled frame type")
                )
                continue
            if frame.doc != doc_id:
                await websocket.send_text(
                    encode_error(
                        "doc_mismatch",
                        f"connected to {doc_id!r} but the operation names {frame.doc!r}",
                    )
                )
                continue

            if not bucket.allow(time.monotonic()):
                # Refused, not disconnected. A burst is what a paste looks like,
                # and dropping a live editing session over one is worse than the
                # flood. The client is holding the operation as unconfirmed and
                # will resend it, so a refusal here costs latency, not data.
                await websocket.send_text(
                    encode_error("rate_limited", "too many operations; slow down")
                )
                continue

            entry = room.doc.admit(frame.op)
            if entry is None:
                # Already in the log. A retry after a dropped acknowledgement
                # looks exactly like this, and it is not an error.
                continue
            await room.broadcast(encode_op_broadcast(doc_id, entry.seq, entry.op))

    except WebSocketDisconnect:
        pass
    finally:
        if replica is not None:
            room.leave(replica, websocket)
            # Best effort: the departing socket is already gone, and a failure
            # here must not mask whatever caused the disconnect.
            try:
                await _broadcast_presence(room, doc_id)
            except Exception:  # pragma: no cover - defensive
                pass


async def _broadcast_presence(room, doc_id: str) -> None:
    """Tell everyone who is present, as a whole list.

    Called on join, on every caret announcement and on leave. Sending the full
    set each time is idempotent: a client that misses one broadcast is corrected
    by the next, where a stream of joins and leaves would leave it permanently
    wrong. Presence frames are small and rare next to keystrokes, so the extra
    bytes buy real robustness cheaply.
    """
    entries = room.peers(time.monotonic(), ttl=presence_ttl())
    peers = [Peer(replica=entry.replica, caret=entry.caret) for entry in entries]
    await room.broadcast(encode_presence_broadcast(doc_id, peers))


async def _receive_text(websocket: WebSocket) -> str:
    """Read one text frame, treating a binary frame as a protocol error.

    Starlette's `receive_text` raises `KeyError` on a binary frame, which reads
    as a server bug rather than as the client mistake it is. Going through
    `receive` turns it into a `WireError` the caller already knows how to report.
    """
    message = await websocket.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    text = message.get("text")
    if text is None:
        raise WireError("binary_unsupported", "frames must be UTF-8 text, not binary")
    return text


async def _refuse(websocket: WebSocket, code: str, detail: str, close_code: int) -> None:
    """Tell the client why, then close.

    The error frame goes first: closing without one leaves the client with a
    numeric close code and no way to tell a version mismatch it should surface
    to the user from a duplicate replica id it should retry with a fresh one.
    """
    await websocket.send_text(encode_error(code, detail))
    await websocket.close(code=close_code, reason=code)


# Serve the editor client. Mounted last so it cannot shadow an API route --
# including /ws/{doc_id}, which a mount at "/" would otherwise swallow.
if CLIENT_DIR.is_dir():
    app.mount("/", StaticFiles(directory=CLIENT_DIR, html=True), name="client")
