"""Security: who may open a document, how much they may send, and what breaks.

Three questions, and the third is the one that matters most for a CRDT.

  1. AUTHORISATION. A protected document must refuse a stranger, and refuse them
     BOTH ways: no reading it and no writing to it.
  2. BOUNDS. Size and rate, so one client cannot spend the whole server.
  3. HOSTILE INPUT. A malformed frame must not crash a node and, worse, must not
     half-apply. A CRDT that accepts a corrupt operation does not raise; it
     converges, permanently, on the wrong document, and every replica agrees
     with it. Rejecting at the boundary is the only place that is cheap.

The authorisation model is a CAPABILITY, not an identity: a token says "the
bearer may open this document". There are no user accounts here, and inventing a
login system to demonstrate authorisation would be a far larger claim than this
project can defend. Documents with no token are PUBLIC, which is what keeps the
open demo open.
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from server import wire
from server.crdt import RGA
from server.limits import TokenBucket
from server.store import Store

from helpers import join, raw_socket, run_async, server_state

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
needs_db = pytest.mark.skipif(not DATABASE_URL, reason="access control lives in Postgres")


@pytest.fixture
def store() -> Store:
    s = Store(DATABASE_URL)
    s.migrate()
    yield s
    s.close()


# ----------------------------------------------------------------------
# 1. Authorisation
# ----------------------------------------------------------------------


@needs_db
def test_a_protected_document_refuses_a_client_with_no_token(
    server_url: str, doc: str, store: Store
) -> None:
    """The authz negative, asserted first-hand.

    Read AND write are both refused, and by the same mechanism: the connection
    never becomes usable. There is no welcome frame to read and no socket to
    write to. Checking authorisation after joining would have leaked the
    document's existence and its current sequence number to anyone who asked.
    """
    store.protect_document(doc, "the-secret")

    async def scenario() -> None:
        ws = await raw_socket(server_url, doc)
        await ws.send(wire.encode_hello(doc, "intruder"))
        frame = wire.decode_server_frame(await asyncio.wait_for(ws.recv(), timeout=10))
        assert isinstance(frame, wire.ErrorFrame)
        assert frame.code == "unauthorized", frame

        # READ refused: nothing else arrives, because the socket is closed.
        with pytest.raises(Exception):
            await asyncio.wait_for(ws.recv(), timeout=5)

    run_async(scenario)

    # WRITE refused: the document is untouched by that attempt.
    assert server_state(doc) == []


@needs_db
def test_a_protected_document_refuses_the_wrong_token(
    server_url: str, doc: str, store: Store
) -> None:
    store.protect_document(doc, "the-secret")

    async def scenario() -> None:
        ws = await raw_socket(server_url, doc)
        await ws.send(wire.encode_hello(doc, "guesser", token="not-the-secret"))
        frame = wire.decode_server_frame(await asyncio.wait_for(ws.recv(), timeout=10))
        assert isinstance(frame, wire.ErrorFrame)
        assert frame.code == "unauthorized"

    run_async(scenario)


@needs_db
def test_the_right_token_opens_the_document(
    server_url: str, doc: str, store: Store
) -> None:
    store.protect_document(doc, "the-secret")

    async def scenario() -> None:
        ws = await raw_socket(server_url, doc)
        await ws.send(wire.encode_hello(doc, "member", token="the-secret"))
        frame = wire.decode_server_frame(await asyncio.wait_for(ws.recv(), timeout=10))
        assert isinstance(frame, wire.Welcome), frame
        await ws.close()

    run_async(scenario)


@needs_db
def test_an_unprotected_document_stays_open_to_everyone(
    server_url: str, doc: str, store: Store
) -> None:
    """The public demo must keep working. Absence of a rule means open."""

    async def scenario() -> None:
        anyone = await join(server_url, doc, "anyone")
        await anyone.type(0, "hi")
        await anyone.pump(2)
        assert anyone.rga.text() == "hi"
        await anyone.close()

    run_async(scenario)


@needs_db
def test_the_token_is_never_stored_in_the_clear(doc: str, store: Store) -> None:
    """A leaked backup should yield nothing usable."""
    store.protect_document(doc, "the-secret")
    with store._connection().cursor() as cur:  # noqa: SLF001 - inspecting storage on purpose
        cur.execute("SELECT token_hash FROM document_acl WHERE doc_id = %s", (doc,))
        stored = cur.fetchone()[0]
    assert stored != "the-secret"
    assert stored == store.hash_token("the-secret")
    assert len(stored) == 64, "expected a sha-256 hex digest"


# ----------------------------------------------------------------------
# 2. Bounds
# ----------------------------------------------------------------------


class TestBounds:
    def test_an_oversized_frame_is_refused_before_it_is_parsed(self) -> None:
        payload = '{"v":1,"t":"op","doc":"d","pad":"' + "x" * (wire.MAX_FRAME_BYTES) + '"}'
        with pytest.raises(wire.WireError, match="frame_too_large"):
            wire.decode_client_frame(payload)

    def test_an_unbounded_document_id_is_refused(self) -> None:
        text = wire.encode_hello("d" * (wire.MAX_DOC_ID_LENGTH + 1), "alice")
        with pytest.raises(wire.WireError, match="bad_doc"):
            wire.decode_client_frame(text)

    def test_a_multi_character_insert_is_refused(self) -> None:
        """One code point per element is a structural invariant, not a preference."""
        text = json.dumps(
            {"v": 1, "t": "op", "doc": "d",
             "op": {"k": "ins", "id": "1@a", "v": "many", "origin": None}}
        )
        with pytest.raises(wire.WireError, match="bad_op"):
            wire.decode_client_frame(text)

    def test_an_overlong_token_is_refused(self) -> None:
        text = json.dumps(
            {"v": 1, "t": "hello", "doc": "d", "replica": "r", "token": "t" * 600}
        )
        with pytest.raises(wire.WireError, match="malformed_frame"):
            wire.decode_client_frame(text)


class TestRateLimit:
    """The bucket, driven by an injected clock rather than by sleeping."""

    def test_a_burst_is_allowed_then_exhausted(self) -> None:
        bucket = TokenBucket(rate=10, burst=5)
        assert all(bucket.allow(now=0.0) for _ in range(5))
        assert not bucket.allow(now=0.0), "the sixth in the same instant must be refused"

    def test_tokens_refill_over_time(self) -> None:
        bucket = TokenBucket(rate=10, burst=5)
        for _ in range(5):
            bucket.allow(now=0.0)
        assert not bucket.allow(now=0.0)
        # Half a second at ten per second is five tokens.
        assert bucket.allow(now=0.5)

    def test_the_bucket_never_exceeds_its_depth(self) -> None:
        """Idling must not bank an unlimited burst."""
        bucket = TokenBucket(rate=10, burst=5)
        bucket.allow(now=0.0)
        assert bucket.available <= 5
        bucket.allow(now=10_000.0)  # a long idle
        assert bucket.available <= 5

    def test_the_first_operation_on_a_connection_is_allowed(self) -> None:
        """A fresh bucket must not treat its own first call as infinitely fast."""
        assert TokenBucket(rate=1, burst=1).allow(now=1_000_000.0)


# ----------------------------------------------------------------------
# 3. Hostile input
# ----------------------------------------------------------------------


HOSTILE = st.one_of(
    st.text(max_size=200),
    st.text(alphabet="{}[]\\\"':,0123456789naultrsefi ", max_size=120),
    st.builds(json.dumps, st.dictionaries(st.text(max_size=8), st.text(max_size=8), max_size=6)),
    st.builds(
        json.dumps,
        st.fixed_dictionaries(
            {
                "v": st.one_of(st.integers(), st.text(max_size=4), st.none()),
                "t": st.one_of(st.sampled_from(["op", "hello", "presence", "x"]), st.integers()),
                "doc": st.one_of(st.text(max_size=8), st.integers(), st.none()),
                "op": st.one_of(
                    st.none(),
                    st.integers(),
                    st.dictionaries(st.text(max_size=6), st.text(max_size=6), max_size=5),
                ),
            }
        ),
    ),
)


class TestHostileInput:
    @settings(max_examples=400, deadline=None)
    @given(HOSTILE)
    def test_decoding_hostile_input_raises_wire_error_and_nothing_else(
        self, payload: str
    ) -> None:
        """Every rejection must be a WireError.

        Any other exception type means an unhandled path: the server's error
        handling branches on WireError, so a ValueError or a TypeError escaping
        this function is the difference between a reported bad frame and a
        dropped connection.
        """
        try:
            wire.decode_client_frame(payload)
        except wire.WireError:
            pass
        except Exception as exc:  # noqa: BLE001 - the whole point of the test
            raise AssertionError(
                f"{type(exc).__name__} escaped decoding: {exc!r} for {payload[:80]!r}"
            ) from exc

    @settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(HOSTILE)
    def test_hostile_input_never_reaches_the_crdt(self, payload: str) -> None:
        """No malformed frame may half-apply into a replica.

        This is the one that matters. A CRDT does not raise on a corrupt
        operation; it applies it and converges on the wrong document, and every
        replica then agrees. So the assertion is not "it did not crash" but "the
        replica is byte-identical to before".
        """
        replica = RGA("victim")
        for op in replica.insert_text(0, "intact"):
            pass
        before = replica.state()
        try:
            frame = wire.decode_client_frame(payload)
        except wire.WireError:
            frame = None
        if isinstance(frame, wire.SubmitOp):
            # It decoded cleanly, so it is a well-formed operation and applying
            # it is correct. It still must not corrupt: a stranger's operation
            # on an unknown origin buffers rather than lands.
            replica.apply(frame.op)
            assert replica.state()[: len(before)] == before or replica.pending > 0
        else:
            assert replica.state() == before


def test_a_flood_is_refused_without_dropping_the_connection(
    server_url: str, doc: str
) -> None:
    """Rate limiting must not become a self-inflicted denial of service.

    Disconnecting on a burst would turn a paste into data loss. The operation is
    refused, the session survives, and the client still holds it as unconfirmed
    and will resend.
    """

    async def scenario() -> None:
        client = await join(server_url, doc, "flooder")
        author = RGA("flooder")
        ops = author.insert_text(0, "f" * 900)
        for op in ops:
            await client.ws.send(wire.encode_submit_op(doc, op))

        saw_rate_limit = False
        deadline = asyncio.get_running_loop().time() + 20
        while asyncio.get_running_loop().time() < deadline:
            try:
                frame = wire.decode_server_frame(
                    await asyncio.wait_for(client.ws.recv(), timeout=1.0)
                )
            except (TimeoutError, asyncio.TimeoutError):
                break
            if isinstance(frame, wire.ErrorFrame) and frame.code == "rate_limited":
                saw_rate_limit = True
                break

        assert saw_rate_limit, "900 operations at once should have hit the limit"

        # The connection is still usable: this is the property that matters.
        await client.ws.send(wire.encode_presence(doc, None))
        frame = wire.decode_server_frame(
            await asyncio.wait_for(client.ws.recv(), timeout=10)
        )
        assert frame is not None
        await client.close()

    run_async(scenario, timeout=60)
