"""The WebSocket transport, tested against a real server over a real socket.

Why not an in-process ASGI test client
--------------------------------------
`fastapi.testclient.TestClient` would be less code and it would prove less. It
calls the application directly, so no HTTP upgrade handshake happens, no frame
is ever serialised onto a socket, and uvicorn's WebSocket implementation -- the
one that actually runs in production -- is never exercised. For a project whose
whole claim is that clients converge across a network, testing the network is
not optional. It also costs nothing extra: `websockets` is already a pinned
dependency, so this needs no new package, where the test client would have
pulled in `httpx`.

Each test drives real clients that hold their own `RGA`, exactly as the browser
client will at task 5. Convergence is asserted on `state()` -- the full element
list including tombstones and identifiers -- and never on `text()`. Two replicas
can render identical text while holding different structure, and asserting on
the string is how a genuinely broken merge passes its own test suite. That is
not hypothetical; it is the finding recorded at task 3.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from collections.abc import Callable, Iterator

import pytest
import uvicorn
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from server import wire
from server.app import HUB, app
from server.crdt import RGA

RECV_TIMEOUT = 5.0


# ----------------------------------------------------------------------
# A real server, on a real port, for the duration of the module
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def server_url() -> Iterator[str]:
    """Run the app under uvicorn in a background thread.

    The listening socket is bound *here* and handed to uvicorn, rather than
    letting uvicorn pick a port. Asking the OS for a free port and then binding
    it in another thread leaves a window where something else can take it, and a
    test suite that fails once a fortnight on a port race is worse than no test.
    """
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()

    deadline = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start within 15s")
        time.sleep(0.01)

    yield f"ws://127.0.0.1:{port}"

    server.should_exit = True
    thread.join(timeout=15)


@pytest.fixture
def doc(request: pytest.FixtureRequest) -> str:
    """A document id unique to each test.

    The hub is process-global and outlives a single test, so sharing a document
    id would let one test's operations leak into another's assertions.
    """
    return f"doc-{request.node.name}"


# ----------------------------------------------------------------------
# A scripted participant
# ----------------------------------------------------------------------


class Client:
    """One participant: a replica of the document plus a socket to the server.

    Mirrors what the browser client does at task 5 -- apply locally first so
    typing is instant, then send. The local application is what makes an
    operation genuinely concurrent with another client's: it is created against
    this replica's view, without waiting to hear what anyone else did.
    """

    def __init__(self, url: str, doc: str, replica: str) -> None:
        self.url = url
        self.doc = doc
        self.replica = replica
        self.rga = RGA(replica)
        self.seq = 0
        self.ws: object = None

    async def connect(self) -> wire.Welcome:
        """Open a socket and catch up from this client's cursor."""
        self.ws = await connect(f"{self.url}/ws/{self.doc}")
        await self.ws.send(wire.encode_hello(self.doc, self.replica, since=self.seq))
        frame = wire.decode_server_frame(await self._recv())
        assert isinstance(frame, wire.Welcome), frame
        for seq, op in frame.ops:
            self.rga.apply(op)
            self.seq = seq
        return frame

    async def type(self, index: int, text: str) -> None:
        for op in self.rga.insert_text(index, text):
            await self.ws.send(wire.encode_submit_op(self.doc, op))

    async def erase(self, index: int, count: int = 1) -> None:
        for op in self.rga.delete_range(index, count):
            await self.ws.send(wire.encode_submit_op(self.doc, op))

    async def send_raw(self, payload: str | bytes) -> None:
        await self.ws.send(payload)

    async def pump(self, count: int) -> list[wire.OpBroadcast]:
        """Receive exactly `count` operation broadcasts and apply each."""
        received: list[wire.OpBroadcast] = []
        for _ in range(count):
            frame = wire.decode_server_frame(await self._recv())
            assert isinstance(frame, wire.OpBroadcast), frame
            self.rga.apply(frame.op)
            self.seq = frame.seq
            received.append(frame)
        return received

    async def next_frame(self) -> wire.ServerFrame:
        return wire.decode_server_frame(await self._recv())

    async def _recv(self) -> str:
        # Every read is bounded. An unbounded `recv` on a transport bug hangs the
        # suite instead of failing it.
        return await asyncio.wait_for(self.ws.recv(), RECV_TIMEOUT)

    async def close(self) -> None:
        if self.ws is not None:
            await self.ws.close()


async def join(url: str, doc: str, replica: str) -> Client:
    client = Client(url, doc, replica)
    await client.connect()
    return client


async def raw_socket(url: str, doc: str):
    """A connection with no handshake performed, for protocol-violation tests."""
    return await connect(f"{url}/ws/{doc}")


async def wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    """Poll a condition owned by the server's event loop, which is another thread."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met within timeout")
        await asyncio.sleep(0.01)


def server_state(doc: str) -> list[tuple[object, str, bool]]:
    """The authoritative replica's structure, for a three-way comparison."""
    return HUB.room(doc).doc.replica.state()


# ----------------------------------------------------------------------
# The headline: two clients, one document, convergent state
# ----------------------------------------------------------------------


def test_two_clients_converge_on_concurrent_edits(server_url: str, doc: str) -> None:
    """The plan's task-4 verification, and the hardest case in the protocol.

    Both clients type at index 0 having seen nothing from the other, so every
    one of the ten operations anchors against a view the other replica does not
    share. This is genuine concurrency, not two clients taking turns: each
    submits its full run before reading a single frame.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        bob = await join(server_url, doc, "bob")

        await alice.type(0, "hello")
        await bob.type(0, "world")

        # Ten operations exist; every client sees all ten, its own included.
        await alice.pump(10)
        await bob.pump(10)

        assert alice.rga.state() == bob.rga.state()
        assert alice.rga.state() == server_state(doc)

        # Nothing was lost or duplicated: every character from both authors
        # survives, and the text is an interleaving of the two runs.
        text = alice.rga.text()
        assert len(text) == 10
        assert sorted(text) == sorted("helloworld")
        assert "hello" in text and "world" in text

        await alice.close()
        await bob.close()

    asyncio.run(scenario())


def test_deletes_propagate_and_converge(server_url: str, doc: str) -> None:
    """A delete crossing the wire concurrently with an insert.

    The tombstone is the part that has to survive the trip: the character is
    still in every replica's element list, marked, which is why the assertion is
    on `state()` and `tombstones` rather than on the rendered string.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        bob = await join(server_url, doc, "bob")

        await alice.type(0, "hello")
        await alice.pump(5)
        await bob.pump(5)
        assert bob.rga.text() == "hello"

        # Concurrent: alice removes "ll" while bob appends, neither having seen
        # the other's operation.
        await alice.erase(2, 2)
        await bob.type(5, "!")

        await alice.pump(3)
        await bob.pump(3)

        assert alice.rga.state() == bob.rga.state() == server_state(doc)
        assert alice.rga.text() == "heo!"
        assert alice.rga.tombstones == 2

        await alice.close()
        await bob.close()

    asyncio.run(scenario())


def test_three_clients_converge(server_url: str, doc: str) -> None:
    """Two replicas agreeing can agree by luck; a third makes it a property."""

    async def scenario() -> None:
        clients = [await join(server_url, doc, name) for name in ("alice", "bob", "carol")]

        for index, client in enumerate(clients):
            await client.type(0, f"{index}")

        for client in clients:
            await client.pump(3)

        first = clients[0].rga.state()
        for client in clients[1:]:
            assert client.rga.state() == first
        assert first == server_state(doc)

        for client in clients:
            await client.close()

    asyncio.run(scenario())


# ----------------------------------------------------------------------
# The sequence cursor
# ----------------------------------------------------------------------


def test_the_sender_receives_its_own_operation(server_url: str, doc: str) -> None:
    """Echoing to the sender is what keeps every client's `seq` stream gap-free.

    Skipping the sender would look like an easy saving. It would leave that
    client's cursor missing its own operations, so on reconnect it would ask to
    resume from a sequence number that omits them and be handed back its own
    history every time.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        await alice.type(0, "ab")
        broadcasts = await alice.pump(2)

        assert [frame.seq for frame in broadcasts] == [1, 2]
        assert alice.seq == 2
        await alice.close()

    asyncio.run(scenario())


def test_a_late_joiner_receives_the_history_and_converges(server_url: str, doc: str) -> None:
    """Joining an in-progress document is a replay of its log, in order."""

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        await alice.type(0, "hello")
        await alice.pump(5)

        bob = await join(server_url, doc, "bob")
        assert bob.seq == 5
        assert bob.rga.state() == alice.rga.state()
        assert bob.rga.text() == "hello"

        # And the late joiner is a full participant, not a spectator.
        await bob.type(5, "!")
        await bob.pump(1)
        await alice.pump(1)
        assert alice.rga.state() == bob.rga.state() == server_state(doc)

        await alice.close()
        await bob.close()

    asyncio.run(scenario())


def test_a_reconnecting_client_catches_up_from_its_cursor(server_url: str, doc: str) -> None:
    """`since` sends only what was missed -- the mechanic task 8 is built on.

    Carol keeps her replica across the drop, so what she needs on return is the
    gap and nothing else. Asserting that the welcome carries *exactly* the missed
    operation is the point: replaying the whole log would also converge, and
    would quietly make reconnection cost more the longer a document lives.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        carol = await join(server_url, doc, "carol")

        await alice.type(0, "ab")
        await alice.pump(2)
        await carol.pump(2)
        assert carol.seq == 2

        await carol.close()
        await wait_until(lambda: "carol" not in HUB.room(doc).members)

        # Carol is offline for this one.
        await alice.type(2, "c")
        await alice.pump(1)

        welcome = await carol.connect()
        assert [seq for seq, _ in welcome.ops] == [3], "only the missed operation"
        assert carol.seq == 3
        assert carol.rga.state() == alice.rga.state() == server_state(doc)
        assert carol.rga.text() == "abc"

        await alice.close()
        await carol.close()

    asyncio.run(scenario())


def test_a_resubmitted_operation_is_not_logged_twice(server_url: str, doc: str) -> None:
    """A client retrying after a dropped acknowledgement must not grow the log.

    The CRDT would ignore the duplicate on its own, so this is not about
    correctness of the text. It is about task 9: a log that accepts duplicates
    makes replay cost grow with the number of retries rather than with the number
    of edits.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        op = alice.rga.insert(0, "x")
        await alice.send_raw(wire.encode_submit_op(doc, op))
        await alice.pump(1)

        await alice.send_raw(wire.encode_submit_op(doc, op))  # the retry

        # Force a round trip so the retry is definitely processed before the
        # assertion. A second, genuinely new operation is the ordering barrier.
        await alice.type(1, "y")
        broadcasts = await alice.pump(1)

        assert broadcasts[0].seq == 2, "the retry must not have consumed a sequence number"
        assert HUB.room(doc).doc.seq == 2
        assert alice.rga.text() == "xy"

        await alice.close()

    asyncio.run(scenario())


# ----------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------


def test_a_duplicate_replica_id_is_refused(server_url: str, doc: str) -> None:
    """Two live connections under one replica id would mint colliding OpIds.

    The second character issued would carry an identifier the CRDT has already
    seen, so it would be discarded as a duplicate and the keystroke would vanish
    with nothing logged anywhere. Refusing the connection is the only place this
    is catchable.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")

        impostor = await raw_socket(server_url, doc)
        await impostor.send(wire.encode_hello(doc, "alice"))
        frame = wire.decode_server_frame(await asyncio.wait_for(impostor.recv(), RECV_TIMEOUT))
        assert isinstance(frame, wire.ErrorFrame)
        assert frame.code == "replica_taken"

        with pytest.raises(ConnectionClosed):
            await asyncio.wait_for(impostor.recv(), RECV_TIMEOUT)

        # The original is untouched by the refusal.
        await alice.type(0, "a")
        await alice.pump(1)
        assert alice.rga.text() == "a"
        await alice.close()

    asyncio.run(scenario())


def test_a_replica_id_is_released_on_disconnect(server_url: str, doc: str) -> None:
    """Otherwise a dropped client could never come back under its own name."""

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        assert "alice" in HUB.room(doc).members
        await alice.close()
        await wait_until(lambda: "alice" not in HUB.room(doc).members)

        returning = await join(server_url, doc, "alice")
        assert "alice" in HUB.room(doc).members
        await returning.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        pytest.param("{not json", "malformed_frame", id="not-json"),
        pytest.param('{"v":99,"t":"hello","doc":"d","replica":"a"}', "unsupported_version", id="version"),
        pytest.param('{"v":1,"t":"nope"}', "unknown_type", id="unknown-type"),
        pytest.param(b"\x00\x01\x02", "binary_unsupported", id="binary"),
    ],
)
def test_a_bad_handshake_is_refused_by_name(
    server_url: str, doc: str, payload: str | bytes, expected_code: str
) -> None:
    """A refusal names its reason before closing.

    Closing with a bare numeric code would leave the client unable to tell a
    version mismatch it should surface to the user from a transient problem it
    should retry.
    """

    async def scenario() -> None:
        ws = await raw_socket(server_url, doc)
        await ws.send(payload)
        frame = wire.decode_server_frame(await asyncio.wait_for(ws.recv(), RECV_TIMEOUT))
        assert isinstance(frame, wire.ErrorFrame)
        assert frame.code == expected_code
        with pytest.raises(ConnectionClosed):
            await asyncio.wait_for(ws.recv(), RECV_TIMEOUT)

    asyncio.run(scenario())


def test_an_operation_before_hello_is_refused(server_url: str, doc: str) -> None:
    """The handshake establishes who is speaking; an operation cannot precede it."""

    async def scenario() -> None:
        ws = await raw_socket(server_url, doc)
        await ws.send(
            '{"v":1,"t":"op","doc":"%s","op":{"k":"ins","id":"1@ghost","v":"x","origin":null}}' % doc
        )
        frame = wire.decode_server_frame(await asyncio.wait_for(ws.recv(), RECV_TIMEOUT))
        assert isinstance(frame, wire.ErrorFrame)
        assert frame.code == "expected_hello"
        # And nothing reached the document.
        assert HUB.room(doc).doc.seq == 0

    asyncio.run(scenario())


def test_a_hello_naming_another_document_is_refused(server_url: str, doc: str) -> None:
    """The URL and the frame must agree, or one of the two is a lie.

    Accepting the mismatch would let a client edit a document it never connected
    to, which is the shape of the authorisation bypass task 11 has to prevent.
    """

    async def scenario() -> None:
        ws = await raw_socket(server_url, doc)
        await ws.send(wire.encode_hello("some-other-document", "alice"))
        frame = wire.decode_server_frame(await asyncio.wait_for(ws.recv(), RECV_TIMEOUT))
        assert isinstance(frame, wire.ErrorFrame)
        assert frame.code == "doc_mismatch"

    asyncio.run(scenario())


def test_a_malformed_frame_after_the_handshake_keeps_the_connection(
    server_url: str, doc: str
) -> None:
    """A bad frame mid-session is reported, not fatal.

    It was rejected before reaching the CRDT, so no state is at risk, and
    dropping a live editing session over one malformed message turns a
    client-side bug into lost work. Task 11 adds the rate limit that stops a
    hostile client from abusing the patience.
    """

    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")

        await alice.send_raw('{"v":1,"t":"op","doc":"%s","op":{"k":"ins","id":"nope"}}' % doc)
        frame = await alice.next_frame()
        assert isinstance(frame, wire.ErrorFrame)
        assert frame.code == "bad_op"

        # Still connected, and still able to edit.
        await alice.type(0, "ok")
        await alice.pump(2)
        assert alice.rga.text() == "ok"
        assert alice.rga.state() == server_state(doc)

        await alice.close()

    asyncio.run(scenario())


def test_a_second_hello_is_refused_without_dropping_the_connection(
    server_url: str, doc: str
) -> None:
    async def scenario() -> None:
        alice = await join(server_url, doc, "alice")
        await alice.send_raw(wire.encode_hello(doc, "alice"))
        frame = await alice.next_frame()
        assert isinstance(frame, wire.ErrorFrame)
        assert frame.code == "already_joined"

        await alice.type(0, "z")
        await alice.pump(1)
        assert alice.rga.text() == "z"
        await alice.close()

    asyncio.run(scenario())


def test_documents_are_isolated_from_each_other(server_url: str, doc: str) -> None:
    """One hub serves many documents; an operation must not leak between them."""

    async def scenario() -> None:
        alice = await join(server_url, f"{doc}-a", "alice")
        bob = await join(server_url, f"{doc}-b", "bob")

        await alice.type(0, "a")
        await alice.pump(1)

        await bob.type(0, "b")
        await bob.pump(1)

        assert alice.rga.text() == "a"
        assert bob.rga.text() == "b"
        assert HUB.room(f"{doc}-a").doc.seq == 1
        assert HUB.room(f"{doc}-b").doc.seq == 1

        await alice.close()
        await bob.close()

    asyncio.run(scenario())
