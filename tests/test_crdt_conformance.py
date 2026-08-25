"""The Python CRDT and the TypeScript CRDT must agree, character for character.

Why this suite exists
---------------------
Task 5 introduced a second implementation of the sequence CRDT, in TypeScript,
because the browser has to apply local edits optimistically and that is only
possible if it holds a replica of its own.

Two implementations of one convergent structure is a genuine hazard, and a
quiet one. If the two disagree on a tie-break, every replica still renders
plausible text and the divergence only shows up later, as "sometimes the
documents drift apart". Nothing throws. The convergence proof at task 3 covers
the Python implementation against itself and says nothing at all about the port.

So the port is held to the original by running identical operation sequences
through both and comparing full structure. Operations cross the boundary in the
real wire format, so this compares the two wire implementations at the same time.

The assertions are on `state()`, never on `text()`. Task 3 established that two
replicas can render identical text while holding different structure, and that
is exactly the failure mode a sloppy port would produce.
"""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import pytest

from server.crdt import RGA, Delete, Insert, Op
from server.wire import encode_op

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS = REPO_ROOT / "client" / "scripts" / "conformance.mjs"


def _run_harness(payload: dict) -> dict:
    result = subprocess.run(
        ["node", str(HARNESS)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        cwd=REPO_ROOT / "client",
    )
    if result.returncode != 0:
        pytest.fail(f"TypeScript harness failed:\n{result.stderr}")
    return json.loads(result.stdout)


def run_typescript(ops: list[Op], replica: str = "conformance") -> dict:
    """Feed REMOTE operations to the TypeScript RGA and return its structure."""
    return _run_harness({"replica": replica, "ops": [encode_op(op) for op in ops]})


def run_typescript_script(script: list[dict], replica: str = "conformance") -> dict:
    """Drive the TypeScript RGA through LOCAL edits by visible index.

    A separate mode because it is a separate code path. Remote delivery goes
    through `apply`; the textarea goes through `insertText` and `deleteRange`,
    whose index arithmetic is in code points. Comparing only the delivery path
    leaves every local edit in the browser unverified, which was a real hole
    here: a mutation swapping a code point count for a UTF-16 `.length` survived
    the whole suite until this mode existed.
    """
    return _run_harness({"replica": replica, "script": script})


def python_script(script: list[dict], replica: str = "conformance") -> dict:
    """The same local edits through the Python RGA."""
    rga = RGA(replica)
    for command in script:
        if command["do"] == "insertText":
            rga.insert_text(command["index"], command["text"])
        elif command["do"] == "deleteRange":
            rga.delete_range(command["index"], command["count"])
        else:
            raise AssertionError(f"unknown script command: {command['do']}")
    return {
        "state": [[str(id), value, deleted] for id, value, deleted in rga.state()],
        "text": rga.text(),
        "tombstones": rga.tombstones,
        "length": len(rga),
    }


def assert_scripts_agree(script: list[dict], label: str) -> None:
    expected = python_script(script)
    actual = run_typescript_script(script)
    assert actual["state"] == expected["state"], (
        f"{label}: structures differ\n  python: {expected['state']}\n  typescript: {actual['state']}"
    )
    assert actual["text"] == expected["text"], f"{label}: text differs"
    assert actual["length"] == expected["length"], f"{label}: visible length differs"


def python_state(ops: list[Op], replica: str = "conformance") -> dict:
    """The same operations through the Python RGA, in the harness's shape."""
    rga = RGA(replica)
    for op in ops:
        rga.apply(op)
    return {
        "state": [[str(id), value, deleted] for id, value, deleted in rga.state()],
        "text": rga.text(),
        "tombstones": rga.tombstones,
        "length": len(rga),
    }


def assert_agree(ops: list[Op], label: str) -> None:
    expected = python_state(ops)
    actual = run_typescript(ops)
    assert actual["state"] == expected["state"], (
        f"{label}: structures differ\n  python: {expected['state']}\n  typescript: {actual['state']}"
    )
    assert actual["text"] == expected["text"], f"{label}: text differs"
    assert actual["tombstones"] == expected["tombstones"], f"{label}: tombstone count differs"
    assert actual["length"] == expected["length"], f"{label}: visible length differs"


# ----------------------------------------------------------------------
# Sessions
# ----------------------------------------------------------------------


def concurrent_session(seed: int, authors: int = 3, edits: int = 24) -> list[Op]:
    """Generate a genuinely concurrent editing session.

    Each author is a separate replica, and before every edit it sees only a
    RANDOM SUBSET of the operations produced so far. That partial visibility is
    what produces the three hazards that matter at once: real concurrency, edits
    anchored to a remote character, and operations arriving before the character
    they anchor to.
    """
    rng = random.Random(seed)
    replicas = {f"r{i}": RGA(f"r{i}") for i in range(authors)}
    delivered: dict[str, set[int]] = {name: set() for name in replicas}
    log: list[Op] = []

    for _ in range(edits):
        name = rng.choice(list(replicas))
        replica = replicas[name]

        # Deliver a random subset of what this author has not yet seen.
        unseen = [i for i in range(len(log)) if i not in delivered[name]]
        for index in rng.sample(unseen, k=rng.randint(0, len(unseen))):
            replica.apply(log[index])
            delivered[name].add(index)

        visible = len(replica)
        if visible > 0 and rng.random() < 0.3:
            op: Op = replica.delete(rng.randrange(visible))
        else:
            char = rng.choice("abcdeé日🙂 \n")
            op = replica.insert(rng.randint(0, visible), char)
        delivered[name].add(len(log))
        log.append(op)

    return log


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------


@pytest.mark.usefixtures("built_client")
class TestConformance:
    def test_a_simple_document_agrees(self) -> None:
        author = RGA("alice")
        ops: list[Op] = [*author.insert_text(0, "hello world")]
        assert_agree(ops, "simple insert run")

    def test_deletions_and_tombstones_agree(self) -> None:
        author = RGA("alice")
        ops: list[Op] = [
            *author.insert_text(0, "hello world"),
            *author.delete_range(4, 3),
            *author.insert_text(4, "OO"),
        ]
        assert_agree(ops, "insert, delete, reinsert")

    def test_concurrent_inserts_at_one_position_agree(self) -> None:
        """The tie-break case. If the two orders disagree, they disagree here.

        Both authors insert at the head having seen nothing of each other, so
        placement is decided purely by the total order on identifiers, which is
        the single rule the port could get wrong.
        """
        alice, bob = RGA("alice"), RGA("bob")
        ops: list[Op] = [*alice.insert_text(0, "aaa"), *bob.insert_text(0, "bbb")]
        assert_agree(ops, "concurrent inserts at position 0")

    def test_a_delete_arriving_before_its_insert_agrees(self) -> None:
        """Both implementations must HOLD the delete, not drop it.

        Dropping it is a silent permanent divergence, and it is the kind of thing
        a port quietly omits because the code path looks like a no-op.
        """
        author = RGA("alice")
        inserts = author.insert_text(0, "xyz")
        delete = author.delete(1)
        # The delete is delivered first, naming a character that has not arrived.
        assert_agree([delete, *inserts], "delete before insert")

    def test_an_insert_arriving_before_its_anchor_agrees(self) -> None:
        """Reverse delivery order, so every insert buffers on a missing anchor."""
        author = RGA("alice")
        ops = list(author.insert_text(0, "abcdef"))
        assert_agree(list(reversed(ops)), "reversed delivery")

    def test_astral_characters_agree(self) -> None:
        """The one place the port could not be literal.

        Python indexes strings by code point, JavaScript by UTF-16 unit, and an
        emoji is one of the former and two of the latter. If the port used
        `.length` anywhere an index was meant, this is where it shows.
        """
        author = RGA("alice")
        ops: list[Op] = [*author.insert_text(0, "a🙂b🇯🇵c")]
        assert_agree(ops, "astral characters")

    def test_a_replica_id_ordering_edge_case_agrees(self) -> None:
        """Python compares strings by code point; JavaScript by UTF-16 unit.

        The two orders disagree exactly when an astral character meets one in
        U+E000..U+FFFF, because a surrogate pair sorts BELOW a high BMP character
        in UTF-16 and above it by code point. That difference would sit directly
        under the total order on identifiers, so a replica id containing an emoji
        would be placed one way by the browser and the other by the server.

        `compareByCodePoint` in the port exists for this case, and this is the
        test that would catch its removal.
        """
        low = RGA("\U0001f600")  # an astral character, code point 0x1F600
        high = RGA("")  # a BMP private-use character, code point 0xE000
        # Both insert at the head with the same timestamp, so placement is
        # decided entirely by comparing these two replica ids.
        ops: list[Op] = [low.insert(0, "L"), high.insert(0, "H")]
        assert_agree(ops, "astral vs BMP replica id ordering")

    # ------------------------------------------------------------------
    # The local editing path, which the textarea drives on every keystroke
    # ------------------------------------------------------------------

    def test_local_editing_by_index_agrees(self) -> None:
        """Insert and delete by VISIBLE INDEX, the path a keystroke takes.

        Distinct from every test above, which delivers ready-made operations
        through `apply`. Nothing above ever calls the TypeScript `insert`, so
        nothing above notices if its index arithmetic is wrong.
        """
        script = [
            {"do": "insertText", "index": 0, "text": "hello world"},
            {"do": "deleteRange", "index": 4, "count": 3},
            {"do": "insertText", "index": 4, "text": "OO"},
            {"do": "deleteRange", "index": 0, "count": 1},
        ]
        assert_scripts_agree(script, "local edits by index")

    def test_local_editing_with_astral_characters_agrees(self) -> None:
        """The regression this suite was missing.

        An emoji is one code point and two UTF-16 units. Every index here is a
        code point index in both implementations, so a port that reached for
        JavaScript's `.length` puts every later index out by one per emoji, or
        rejects the character outright. Verified by mutation: swapping
        `Array.from(value).length` for `value.length` in the port fails this test
        and passed the entire suite before it existed.
        """
        script = [
            {"do": "insertText", "index": 0, "text": "a🙂b"},
            # Index 2 is 'b' by code point and mid-emoji by UTF-16 unit.
            {"do": "insertText", "index": 2, "text": "X"},
            {"do": "deleteRange", "index": 1, "count": 1},
        ]
        assert_scripts_agree(script, "local edits around an astral character")

    @pytest.mark.parametrize("seed", range(12))
    def test_a_randomised_concurrent_session_agrees(self, seed: int) -> None:
        """Randomised sessions with partial visibility, the task 3 generator shape."""
        ops = concurrent_session(seed)
        assert_agree(ops, f"randomised session seed={seed}")

    def test_delivery_order_does_not_change_the_typescript_result(self) -> None:
        """The port must be order-independent in its own right, not just equal.

        Agreeing with Python on ONE delivery order would still allow the port to
        be order-dependent, which is the property the whole structure exists to
        provide. So the same operations are shuffled and re-run.
        """
        ops = concurrent_session(seed=99)
        baseline = run_typescript(ops)["state"]

        rng = random.Random(4242)
        for attempt in range(4):
            shuffled = ops[:]
            rng.shuffle(shuffled)
            assert run_typescript(shuffled)["state"] == baseline, (
                f"TypeScript RGA is delivery-order dependent (shuffle {attempt})"
            )
        # And that order-independent result is still the Python one.
        assert baseline == python_state(ops)["state"]
