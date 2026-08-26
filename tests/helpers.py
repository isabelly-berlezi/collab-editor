"""A scripted participant, shared by the transport and editor suites.

Extracted so the browser tests can put a *real* second peer on a document
without a test hook in production code. The editor test needs a remote insert to
arrive while a caret sits in the page; this is what sends it.
"""

from __future__ import annotations

import sys

import subprocess

import socket

import asyncio
import threading
import time
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from websockets.asyncio.client import connect

from server import wire
from server.app import HUB
from server.crdt import RGA, OpId

RECV_TIMEOUT = 5.0

T = TypeVar("T")


def run_async(factory: Callable[[], Coroutine[Any, Any, T]], timeout: float = 30.0) -> T:
    """Run a coroutine from a synchronous test, whatever else the session has run.

    Every async test body in this suite goes through here rather than calling
    `asyncio.run` directly, and the reason is a genuinely nasty order-dependent
    failure.

    pytest-playwright's sync API is a facade over its async one: it drives an
    asyncio loop in the calling thread via greenlets, and its `playwright` and
    `browser` fixtures are session-scoped, so that loop stays alive in the main
    thread for the REST OF THE SESSION. Any later test calling `asyncio.run` then
    dies with "cannot be called from a running event loop".

    The transport suite passed alone and failed in the full run for exactly this
    reason, which is the worst shape a test failure can take: it looks like
    flakiness and it is really test ordering. Handing the coroutine to a fresh
    thread gives it a thread with no loop of its own and makes every suite immune
    to what ran before it.
    """
    box: dict[str, Any] = {}

    def runner() -> None:
        try:
            box["value"] = asyncio.run(factory())
        except BaseException as exc:  # re-raised on the calling thread below
            box["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        raise AssertionError(f"async helper did not finish within {timeout}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


class Client:
    """One participant: a replica of the document plus a socket to the server.

    Mirrors what the browser client does: apply locally first so typing is
    instant, then send. The local application is what makes an operation
    genuinely concurrent with another client's, since it is created against this
    replica's view without waiting to hear what anyone else did.
    """

    def __init__(self, url: str, doc: str, replica: str) -> None:
        self.url = url
        self.doc = doc
        self.replica = replica
        self.rga = RGA(replica)
        self.seq = 0
        self.ws: object = None
        # Latest presence list this client has been told about. Updated by any
        # helper that reads frames, so a test can assert on it without having to
        # know where in the stream the presence frame happened to land.
        self.peers: list[wire.Peer] = []

    async def connect(self) -> wire.Welcome:
        """Open a socket and catch up from this client's cursor."""
        self.ws = await connect(f"{self.url}/ws/{self.doc}")
        await self.ws.send(wire.encode_hello(self.doc, self.replica, since=self.seq))
        frame = wire.decode_server_frame(await self._recv())
        assert isinstance(frame, wire.Welcome), frame
        if frame.snapshot is not None:
            # The server could not replay us there, so it sent the state itself.
            # Our OWN replica id is kept: adopting the one in the snapshot would
            # mean minting identifiers under the server's name.
            self.rga = RGA.from_snapshot(frame.snapshot, replica_id=self.replica)
        for seq, op in frame.ops:
            self.rga.apply(op)
            self.seq = seq
        self.seq = max(self.seq, frame.seq) if frame.snapshot is not None else self.seq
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
        """Receive exactly `count` OPERATION broadcasts and apply each.

        Presence frames are consumed and recorded rather than counted. They can
        arrive at any point once task 7 landed, and a real client separates the
        two streams too: presence changes who is listed, operations change the
        document. A helper that choked on an interleaved presence frame would be
        testing the helper's assumptions rather than the server.
        """
        received: list[wire.OpBroadcast] = []
        while len(received) < count:
            frame = wire.decode_server_frame(await self._recv())
            if isinstance(frame, wire.PresenceBroadcast):
                self.peers = frame.peers
                continue
            assert isinstance(frame, wire.OpBroadcast), frame
            self.rga.apply(frame.op)
            self.seq = frame.seq
            received.append(frame)
        return received

    async def next_frame(self) -> wire.ServerFrame:
        """The next frame that is NOT presence.

        Presence is an out-of-band stream that can interleave anywhere, so it is
        recorded and skipped rather than returned. A caller that actually wants
        to observe presence asks for it by name with `next_presence`, which
        keeps a test's intent visible instead of depending on frame ordering.
        """
        while True:
            frame = wire.decode_server_frame(await self._recv())
            if isinstance(frame, wire.PresenceBroadcast):
                self.peers = frame.peers
                continue
            return frame

    async def announce_caret(self, caret: OpId | None = None) -> None:
        """Tell the server where this client's caret is.

        Takes an OpId, not an encoded string: the wire encoding belongs to
        wire.py and a helper that accepted both would make double-encoding easy.
        """
        await self.ws.send(wire.encode_presence(self.doc, caret))

    async def next_presence(self) -> wire.PresenceBroadcast:
        """Read frames until a presence broadcast arrives, and return it."""
        while True:
            frame = wire.decode_server_frame(await self._recv())
            if isinstance(frame, wire.PresenceBroadcast):
                self.peers = frame.peers
                return frame
            if isinstance(frame, wire.OpBroadcast):
                self.rga.apply(frame.op)
                self.seq = frame.seq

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
# Real server processes, for the multi-node and restart tests
# ----------------------------------------------------------------------


def free_port() -> int:
    """A port the OS says is free, released immediately for uvicorn to claim."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_node(port: int, timeout: float = 30.0) -> subprocess.Popen:
    """Run the app in a SEPARATE process, and wait until it accepts connections.

    A real process, not another app instance in this one. Two nodes in one
    interpreter would share module-level state, and the whole point of the
    multi-node tests is that they share nothing except Postgres.
    """
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "server.app:app",
            "--host", "127.0.0.1", "--port", str(port), "--log-level", "error",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return proc
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError(f"node on {port} exited during start-up")
            time.sleep(0.05)
    proc.kill()
    raise RuntimeError(f"node on {port} did not start within {timeout}s")


def stop_node(proc: subprocess.Popen) -> None:
    proc.kill()
    proc.wait(timeout=15)
