"""The wire format, tested without a socket in sight.

Everything here is pure encode/decode, which is the point of keeping `wire.py`
free of I/O: the format can be pinned down exhaustively at unit-test speed, and
`test_transport.py` is then free to test the *transport* rather than re-testing
parsing through a network.

The bias throughout is toward the rejection cases. A serialiser that round-trips
its own output proves very little -- the interesting question is what happens
when a frame arrives that the server did not write.
"""

from __future__ import annotations

import json

import pytest

from server.crdt import RGA, Delete, Insert, OpId
from server.wire import (
    PROTOCOL_VERSION,
    ErrorFrame,
    Hello,
    OpBroadcast,
    SubmitOp,
    Welcome,
    WireError,
    decode_client_frame,
    decode_op,
    decode_op_id,
    decode_server_frame,
    encode_error,
    encode_hello,
    encode_op,
    encode_op_broadcast,
    encode_submit_op,
    encode_welcome,
)


def frame(**fields: object) -> str:
    """A frame with a valid version unless the test overrides it."""
    return json.dumps({"v": PROTOCOL_VERSION, **fields})


# ----------------------------------------------------------------------
# Identifiers
# ----------------------------------------------------------------------


class TestOpId:
    def test_round_trips(self) -> None:
        original = OpId(ts=3, replica="alice")
        assert decode_op_id("3@alice", "id") == original

    def test_a_replica_id_may_contain_an_at_sign(self) -> None:
        """The parse splits on the FIRST '@', so the replica half is unrestricted.

        Worth pinning: reading it as "split on '@'" would produce three parts here
        and either crash or silently truncate the identifier, and a truncated
        replica id collides with another replica's -- which breaks the total
        order that convergence depends on.
        """
        original = OpId(ts=7, replica="user@example.com")
        assert decode_op_id("7@user@example.com", "id") == original

    @pytest.mark.parametrize(
        "raw",
        [
            "alice",  # no separator at all
            "@alice",  # no timestamp
            "3@",  # no replica
            "x@alice",  # timestamp is not a number
            "3.5@alice",  # timestamp is not an integer
            "-1@alice",  # negative, so '-' is not a digit
            "0@alice",  # the clock starts at 1; 0 was never issued
            "٣@alice",  # a non-ASCII digit int() would happily accept
            "3@alice\n",  # a control character in the replica half
        ],
    )
    def test_rejects_malformed(self, raw: str) -> None:
        with pytest.raises(WireError):
            decode_op_id(raw, "id")

    def test_rejects_a_non_string(self) -> None:
        with pytest.raises(WireError, match="must be a string"):
            decode_op_id(["3", "alice"], "id")

    def test_rejects_an_over_long_replica_id(self) -> None:
        with pytest.raises(WireError, match="at most 64"):
            decode_op_id(f"1@{'a' * 65}", "id")


# ----------------------------------------------------------------------
# Operations
# ----------------------------------------------------------------------


class TestOp:
    def test_insert_round_trips_with_an_origin(self) -> None:
        op = Insert(id=OpId(2, "bob"), value="x", origin=OpId(1, "alice"))
        assert decode_op(encode_op(op)) == op

    def test_insert_round_trips_at_the_head(self) -> None:
        op = Insert(id=OpId(1, "alice"), value="h", origin=None)
        assert encode_op(op)["origin"] is None
        assert decode_op(encode_op(op)) == op

    def test_delete_round_trips_and_carries_nothing_but_its_target(self) -> None:
        op = Delete(target=OpId(4, "alice"))
        encoded = encode_op(op)
        assert set(encoded) == {"k", "target"}
        assert decode_op(encoded) == op

    @pytest.mark.parametrize("char", ["é", "日", "🙂", "́"])
    def test_carries_arbitrary_unicode_code_points(self, char: str) -> None:
        """One code point, not one byte.

        The CRDT stores a code point per element, so anything `len() == 1` in
        Python must survive the wire. An astral character such as an emoji is the
        case that breaks implementations counting UTF-16 units.
        """
        op = Insert(id=OpId(1, "alice"), value=char, origin=None)
        assert decode_op(json.loads(json.dumps(encode_op(op)))) == op

    @pytest.mark.parametrize("value", ["", "ab", "hello"])
    def test_rejects_an_insert_that_is_not_exactly_one_character(self, value: str) -> None:
        """A multi-character insert is not a big insert; it is unrepresentable.

        The CRDT gives every character its own identifier. A two-character value
        would have one identifier for two characters, so the second could never
        be addressed as an anchor or a delete target.
        """
        with pytest.raises(WireError, match="exactly one character"):
            decode_op({"k": "ins", "id": "1@alice", "v": value, "origin": None})

    @pytest.mark.parametrize(
        "raw",
        [
            {"k": "nope", "id": "1@alice"},
            {"id": "1@alice", "v": "x", "origin": None},  # no kind
            {"k": "ins", "v": "x", "origin": None},  # no id
            {"k": "del"},  # no target
            "not an object",
            None,
        ],
    )
    def test_rejects_malformed(self, raw: object) -> None:
        with pytest.raises(WireError):
            decode_op(raw)


# ----------------------------------------------------------------------
# Versioning
# ----------------------------------------------------------------------


class TestVersioning:
    def test_rejects_a_future_version_by_name(self) -> None:
        """The failure must be legible, not a mysterious missing field.

        This is the entire reason `v` exists: a client built against a later
        protocol is told so, instead of having a changed field silently
        misinterpreted by a server that still thinks it understands the frame.
        """
        with pytest.raises(WireError, match="unsupported_version") as caught:
            decode_client_frame(json.dumps({"v": 99, "t": "hello", "doc": "d", "replica": "a"}))
        assert caught.value.code == "unsupported_version"

    def test_rejects_a_missing_version(self) -> None:
        with pytest.raises(WireError, match="integer 'v'"):
            decode_client_frame(json.dumps({"t": "hello", "doc": "d", "replica": "a"}))

    def test_rejects_a_boolean_version(self) -> None:
        """`isinstance(True, int)` is True in Python, so `v: true` equals version 1.

        Without the explicit bool check this frame is accepted as protocol 1.
        """
        with pytest.raises(WireError, match="integer 'v'"):
            decode_client_frame(json.dumps({"v": True, "t": "hello", "doc": "d", "replica": "a"}))


# ----------------------------------------------------------------------
# Client -> server: strict
# ----------------------------------------------------------------------


class TestClientFrames:
    def test_hello_round_trips(self) -> None:
        assert decode_client_frame(encode_hello("doc-1", "alice", since=12)) == Hello(
            doc="doc-1", replica="alice", since=12
        )

    def test_hello_defaults_since_to_zero(self) -> None:
        """0 means "I have nothing"; it is what a first-time joiner sends."""
        decoded = decode_client_frame(frame(t="hello", doc="d", replica="alice"))
        assert decoded == Hello(doc="d", replica="alice", since=0)

    def test_op_round_trips(self) -> None:
        op = Insert(id=OpId(1, "alice"), value="h", origin=None)
        assert decode_client_frame(encode_submit_op("doc-1", op)) == SubmitOp(doc="doc-1", op=op)

    @pytest.mark.parametrize(
        "text",
        [
            "not json at all",
            "[1, 2, 3]",  # valid JSON, wrong shape
            '"a string"',
            "null",
        ],
    )
    def test_rejects_anything_that_is_not_a_json_object(self, text: str) -> None:
        with pytest.raises(WireError, match="malformed_frame"):
            decode_client_frame(text)

    def test_rejects_an_unknown_frame_type(self) -> None:
        # Deliberately a name no future version will claim. This test used to say
        # "presence", which was a fine stand-in until task 7 made presence a real
        # frame type and the assertion quietly stopped testing anything.
        with pytest.raises(WireError, match="unknown_type"):
            decode_client_frame(frame(t="no_such_frame_type", doc="d"))

    @pytest.mark.parametrize("doc", ["", None, 42])
    def test_rejects_a_missing_or_empty_doc(self, doc: object) -> None:
        with pytest.raises(WireError, match="non-empty 'doc'"):
            decode_client_frame(frame(t="hello", doc=doc, replica="alice"))

    @pytest.mark.parametrize("since", [-1, "3", 1.5, True])
    def test_rejects_a_bad_since(self, since: object) -> None:
        with pytest.raises(WireError, match="since"):
            decode_client_frame(frame(t="hello", doc="d", replica="alice", since=since))

    @pytest.mark.parametrize("replica", ["", "a" * 65, "bad\treplica", 7, None])
    def test_rejects_a_bad_replica_id(self, replica: object) -> None:
        with pytest.raises(WireError):
            decode_client_frame(frame(t="hello", doc="d", replica=replica))

    def test_rejects_an_unknown_field_on_hello(self) -> None:
        """Strict on input: a field the server does not act on is a refusal.

        Accepting it silently would mean the client believes it asked for
        something the server never did.
        """
        with pytest.raises(WireError, match="unknown field"):
            decode_client_frame(frame(t="hello", doc="d", replica="alice", admin=True))

    def test_rejects_an_unknown_field_inside_an_operation(self) -> None:
        with pytest.raises(WireError, match="unknown field"):
            decode_client_frame(
                frame(t="op", doc="d", op={"k": "ins", "id": "1@a", "v": "x", "origin": None, "z": 1})
            )


# ----------------------------------------------------------------------
# Server -> client: tolerant
# ----------------------------------------------------------------------


class TestServerFrames:
    def test_welcome_round_trips_with_history(self) -> None:
        ops = [
            (1, Insert(id=OpId(1, "alice"), value="h", origin=None)),
            (2, Insert(id=OpId(2, "alice"), value="i", origin=OpId(1, "alice"))),
            (3, Delete(target=OpId(2, "alice"))),
        ]
        decoded = decode_server_frame(encode_welcome("doc-1", "bob", seq=3, ops=ops))
        assert decoded == Welcome(doc="doc-1", replica="bob", seq=3, ops=ops)

    def test_welcome_round_trips_when_empty(self) -> None:
        decoded = decode_server_frame(encode_welcome("doc-1", "alice", seq=0, ops=[]))
        assert decoded == Welcome(doc="doc-1", replica="alice", seq=0, ops=[])

    def test_op_broadcast_round_trips(self) -> None:
        op = Delete(target=OpId(5, "bob"))
        decoded = decode_server_frame(encode_op_broadcast("doc-1", 9, op))
        assert decoded == OpBroadcast(doc="doc-1", seq=9, op=op)

    def test_error_round_trips_with_a_branchable_code(self) -> None:
        decoded = decode_server_frame(encode_error("replica_taken", "already connected"))
        assert decoded == ErrorFrame(code="replica_taken", detail="already connected")

    def test_tolerates_a_field_from_a_later_server(self) -> None:
        """The other half of "strict in, tolerant out".

        Task 9 adds `snapshot` to `welcome`. A client that refused unknown fields
        would break the moment that server deployed, so this asymmetry is not an
        oversight -- it is what makes the protocol extendable in one direction
        without a flag day.
        """
        payload = json.loads(encode_welcome("doc-1", "alice", seq=0, ops=[]))
        payload["snapshot"] = {"invented": "by a later version"}
        decoded = decode_server_frame(json.dumps(payload))
        assert isinstance(decoded, Welcome)
        assert decoded.seq == 0

    def test_still_rejects_a_broken_known_field(self) -> None:
        """Tolerant about unknown fields is not the same as tolerant about lies."""
        payload = json.loads(encode_op_broadcast("doc-1", 1, Delete(target=OpId(1, "a"))))
        payload["seq"] = "one"
        with pytest.raises(WireError, match="seq"):
            decode_server_frame(json.dumps(payload))


# ----------------------------------------------------------------------
# The format against the real CRDT
# ----------------------------------------------------------------------


def test_a_document_survives_a_round_trip_through_the_wire() -> None:
    """Serialise every operation, rebuild elsewhere, and compare structure.

    This is the format's actual job, and it is asserted on `state()` rather than
    `text()` deliberately: two replicas can render identical text while holding
    different structure, so comparing the string would let a real encoding bug
    through. That is not a hypothetical -- it is the finding recorded at task 3.
    """
    author = RGA("alice")
    ops = [*author.insert_text(0, "hello"), *author.delete_range(1, 2), *author.insert_text(1, "EY")]

    replayed = RGA("bob")
    for op in ops:
        replayed.apply(decode_op(json.loads(json.dumps(encode_op(op)))))

    assert replayed.state() == author.state()
    assert replayed.text() == author.text()
    assert replayed.tombstones == author.tombstones
