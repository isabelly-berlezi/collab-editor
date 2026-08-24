"""Task 3: proof that the RGA converges under arbitrary delivery order.

The property
------------
Take any set of operations produced by any number of replicas editing
concurrently. Deliver that set to every replica **in a different order per
replica**. Every replica must end holding byte-identical structure.

That last clause is the whole point. A test that applies operations in one order
proves nothing -- it exercises a single path through a space of n! and would
stay green against an implementation that simply appends in arrival order.

What is asserted
----------------
Convergence is checked on `state()` (ids, values, tombstone flags, order), not
on `text()`. Two replicas can render an identical string while holding different
structure, and that difference only becomes visible text on some later
operation, so comparing the rendered string would let a real bug pass. Every
replica must also finish with `pending == 0`: a replica still holding a buffered
insert can match on text by accident, simply by missing a character that nobody
is showing yet.

Proving the test can fail
-------------------------
A property test nobody has seen fail is a property test nobody has verified.
`test_the_convergence_property_detects_a_broken_tie_break` removes the replica
tie-break from the identifier order -- the subtlest way to break this design --
and asserts the property goes red. It is a test about this test.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from server.crdt import RGA, Delete, Insert, OpId

# The plan requires at least 200 randomised seeds. The hypothesis properties
# below generate their own adversarial examples; this deterministic sweep runs a
# literal, reproducible seed count that does not depend on hypothesis internals,
# so the claim in BENCHMARK.md and on the CV is exact and re-runnable.
SEED_SWEEP = 250

ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789 \n"


# ----------------------------------------------------------------------
# Generating a concurrent editing session
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    """One edit by one author. Positions are raw and clamped when interpreted.

    Clamping rather than generating a valid index keeps the strategy independent
    of live document state, which is what lets hypothesis shrink a failure down
    to the few steps that actually matter.
    """

    author: int
    delete: bool
    position: int
    char: str


def step_strategy(max_authors: int) -> st.SearchStrategy[Step]:
    return st.builds(
        Step,
        author=st.integers(min_value=0, max_value=max_authors - 1),
        delete=st.booleans(),
        position=st.integers(min_value=0, max_value=64),
        char=st.sampled_from(ALPHABET),
    )


def session_strategy(
    max_authors: int = 4, max_steps: int = 40
) -> st.SearchStrategy[list[Step]]:
    return st.lists(step_strategy(max_authors), min_size=1, max_size=max_steps)


def author_session(steps: list[Step], rng, author_count: int) -> tuple[list[RGA], list]:
    """Run an editing session and return the authors plus every operation made.

    Authors see each other only *partially* as they type: before each edit a
    random subset of the operations made so far is delivered to that author.
    Partial visibility is what makes the session realistic and adversarial at
    once -- some edits anchor to characters another replica wrote, some are
    genuinely concurrent, and some inserts arrive before the character they
    anchor to and have to be buffered.
    """
    authors = [RGA(f"author{i}") for i in range(author_count)]
    ops: list = []

    for step in steps:
        author = authors[step.author % author_count]

        if ops:
            sample_size = rng.randrange(0, min(len(ops), 3) + 1)
            for op in rng.sample(ops, sample_size):
                author.apply(op)

        visible = len(author)
        if step.delete and visible > 0:
            ops.append(author.delete(step.position % visible))
        else:
            ops.append(author.insert(step.position % (visible + 1), step.char))

    return authors, ops


def deliver_in_distinct_orders(
    authors: list[RGA], ops: list, rng, observers: int = 3, duplicates: bool = False
) -> list[RGA]:
    """Deliver the full operation set to every replica, each in its own order.

    Observers are fresh replicas that saw none of the session; authors already
    hold their own edits. Both must reach the same state, which is what makes
    this a convergence check rather than a replay check.
    """
    replicas = list(authors) + [RGA(f"observer{i}") for i in range(observers)]
    for replica in replicas:
        order = ops * 2 if duplicates else list(ops)
        rng.shuffle(order)  # the point of the whole exercise
        for op in order:
            replica.apply(op)
    return replicas


def describe(replicas: list[RGA]) -> str:
    lines = ["replicas did not converge:"]
    for replica in replicas:
        lines.append(
            f"  {replica.replica_id:>10}  text={replica.text()!r}  "
            f"tombstones={replica.tombstones}  pending={replica.pending}"
        )
    return "\n".join(lines)


def assert_converged(replicas: list[RGA]) -> None:
    reference = replicas[0]
    for replica in replicas:
        assert replica.pending == 0, (
            f"{replica.replica_id} still holds {replica.pending} buffered insert(s); "
            "a replica missing a character can match on text by accident\n"
            + describe(replicas)
        )
    for replica in replicas[1:]:
        assert replica.state() == reference.state(), describe(replicas)
        assert replica.text() == reference.text(), describe(replicas)


def run_session(steps: list[Step], rng, author_count: int = 3, **kwargs) -> list[RGA]:
    authors, ops = author_session(steps, rng, author_count)
    replicas = deliver_in_distinct_orders(authors, ops, rng, **kwargs)
    assert_converged(replicas)
    return replicas


# ----------------------------------------------------------------------
# The properties
# ----------------------------------------------------------------------


@given(steps=session_strategy(), rng=st.randoms(use_true_random=False))
@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_replicas_converge_under_arbitrary_delivery_order(steps: list[Step], rng) -> None:
    """The headline property: same operations, different order, same result."""
    run_session(steps, rng)


@given(steps=session_strategy(), rng=st.randoms(use_true_random=False))
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_convergence_survives_duplicate_delivery(steps: list[Step], rng) -> None:
    """Every operation delivered twice, still shuffled per replica.

    Re-delivery is normal on an unreliable link and on reconnect (task 8), so
    idempotence has to hold across the whole operation set, not just per op.
    """
    run_session(steps, rng, duplicates=True)


@given(steps=session_strategy(), rng=st.randoms(use_true_random=False))
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_no_operation_is_lost_or_duplicated(steps: list[Step], rng) -> None:
    """Convergence alone is not enough -- replicas could agree on the wrong text.

    Converging on an empty document is perfect convergence and a total failure.
    This pins the content: every inserted character is still held, every deleted
    one is hidden, and the visible text is exactly the difference.
    """
    authors, ops = author_session(steps, rng, author_count=3)
    replicas = deliver_in_distinct_orders(authors, ops, rng)
    assert_converged(replicas)

    inserted = {op.id: op.value for op in ops if isinstance(op, Insert)}
    deleted = {op.target for op in ops if isinstance(op, Delete)}

    final = replicas[0]
    assert len(final.state()) == len(inserted), "an inserted character went missing"
    assert final.tombstones == len(deleted), "tombstone count does not match the deletes"
    assert len(final) == len(inserted) - len(deleted)

    survivors = sorted(value for op_id, value in inserted.items() if op_id not in deleted)
    assert sorted(final.text()) == survivors, "visible text is not inserts minus deletes"


@given(steps=session_strategy(max_authors=2, max_steps=25), rng=st.randoms(use_true_random=False))
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_convergence_is_independent_of_which_replica_is_asked(steps: list[Step], rng) -> None:
    """A fresh observer that saw none of the session reaches the same state.

    This separates convergence from replay: an author could agree with itself
    while the structure it built is unreachable from the operations alone.
    """
    authors, ops = author_session(steps, rng, author_count=2)
    replicas = deliver_in_distinct_orders(authors, ops, rng, observers=4)
    assert_converged(replicas)

    observers = [r for r in replicas if r.replica_id.startswith("observer")]
    assert len(observers) == 4
    for observer in observers:
        assert observer.state() == authors[0].state()


@given(
    text=st.text(alphabet=st.characters(exclude_categories=("Cs", "Cc")), min_size=1, max_size=25),
    rng=st.randoms(use_true_random=False),
)
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_convergence_holds_for_arbitrary_unicode(text: str, rng) -> None:
    """A text editor is not an ASCII editor.

    Each element holds one code point, so accents, CJK and emoji are ordinary
    inputs. Worth asserting rather than assuming -- an implementation that
    indexes bytes rather than code points passes every ASCII test and mangles
    the first non-Latin character it meets.
    """
    alice, bob = RGA("alice"), RGA("bob")
    ops = alice.insert_text(0, text)
    for op in ops:
        bob.apply(op)
    assert bob.text() == text

    tail = bob.insert(len(bob), "!")
    head = alice.insert(0, "?")
    alice.apply(tail)
    bob.apply(head)

    replicas = [alice, bob, RGA("observer")]
    for op in ops + [tail, head]:
        replicas[2].apply(op)
    assert_converged(replicas)
    assert alice.text() == f"?{text}!"


# ----------------------------------------------------------------------
# Deterministic seed sweep -- a literal, reproducible count
# ----------------------------------------------------------------------


def test_convergence_across_at_least_two_hundred_deterministic_seeds() -> None:
    """Run SEED_SWEEP independent sessions with fixed seeds and no divergence.

    Complements the hypothesis properties rather than repeating them: the seed
    count is exact, the run is reproducible on any machine, and it holds even if
    a future hypothesis release changes how examples are generated.
    """
    import random

    assert SEED_SWEEP >= 200, "the plan requires at least 200 randomised seeds"

    failures: list[tuple[int, str]] = []
    for seed in range(SEED_SWEEP):
        rng = random.Random(seed)
        steps = [
            Step(
                author=rng.randrange(3),
                delete=rng.random() < 0.3,
                position=rng.randrange(64),
                char=rng.choice(ALPHABET),
            )
            for _ in range(rng.randrange(5, 40))
        ]
        try:
            run_session(steps, rng)
        except AssertionError as exc:
            failures.append((seed, str(exc).splitlines()[0]))

    assert not failures, f"{len(failures)}/{SEED_SWEEP} seeds diverged: {failures[:3]}"


# ----------------------------------------------------------------------
# Proving this suite can fail
# ----------------------------------------------------------------------


def _ts_only_gt(self: OpId, other: OpId) -> bool:
    """The mutation: compare timestamps and ignore the replica tie-break.

    This is the subtlest possible break of the design. The order stops being
    total -- two identifiers from different replicas with the same timestamp now
    compare equal -- so `_place` stops the walk in an arrival-dependent position
    and replicas silently diverge. Nothing raises; the text is simply different
    in different browsers.
    """
    return self.ts > other.ts


def test_the_convergence_property_detects_a_broken_tie_break(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A property test nobody has seen fail is a property test nobody has verified.

    Remove the tie-break and the convergence property must go red. If this test
    ever fails, it means the suite above would stay green against a genuinely
    broken CRDT, and its passing means nothing.
    """
    import random

    monkeypatch.setattr(OpId, "__gt__", _ts_only_gt)
    assert not (OpId(3, "bob") > OpId(3, "alice")), "the mutation is not in effect"

    trials, diverged = 60, 0
    for seed in range(trials):
        rng = random.Random(seed)
        steps = [
            Step(
                author=rng.randrange(3),
                delete=rng.random() < 0.3,
                position=rng.randrange(64),
                char=rng.choice(ALPHABET),
            )
            for _ in range(rng.randrange(5, 40))
        ]
        try:
            run_session(steps, rng)
        except AssertionError:
            diverged += 1

    assert diverged > 0, (
        "the convergence property stayed green against a CRDT with no tie-break. "
        "It therefore proves nothing about convergence."
    )
    # A knife-edge detection rate would mean the suite catches this by luck.
    assert diverged >= trials // 4, (
        f"only {diverged}/{trials} seeds caught the broken tie-break; the property "
        "detects it too rarely to be trusted as a regression guard"
    )


def test_the_mutation_is_subtle_enough_to_ship(monkeypatch: pytest.MonkeyPatch) -> None:
    """The broken tie-break leaves sequential editing perfectly correct.

    This is why the property test has to exist. Single-replica behaviour, and
    every non-concurrent case, stays green under the mutation -- so a suite of
    hand-written examples would pass and the bug would reach production, where
    it shows up as two people seeing different text and no error anywhere.
    """
    monkeypatch.setattr(OpId, "__gt__", _ts_only_gt)

    doc = RGA("alice")
    doc.insert_text(0, "hello")
    doc.delete(0)
    doc.insert(4, "!")
    assert doc.text() == "ello!"  # sequential editing is untouched by the bug

    alice, bob = RGA("alice"), RGA("bob")
    for op in alice.insert_text(0, "shared"):
        bob.apply(op)
    assert alice.text() == bob.text() == "shared"  # so is plain replication


def test_the_minimal_divergence_is_two_characters_that_text_cannot_see(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The smallest possible failure, found by shrinking a 39-operation session.

    Hypothesis minimised a full randomised session down to this:

        author0 inserts 'a' at position 0
        author1 inserts 'a' at position 0

    Two operations. Under a broken tie-break every replica renders ``'aa'`` --
    byte-identical text on all six -- while the underlying sequences differ in
    which author's character came first. The next insert anchored to either one
    lands in a different place on different replicas, and the documents drift
    apart from there.

    This is the empirical case for asserting on ``state()``: a convergence suite
    that compared rendered text would pass right here, against a CRDT that is
    genuinely broken.
    """
    monkeypatch.setattr(OpId, "__gt__", _ts_only_gt)

    alice, bob = RGA("author0"), RGA("author1")
    from_alice = alice.insert(0, "a")
    from_bob = bob.insert(0, "a")
    alice.apply(from_bob)
    bob.apply(from_alice)

    assert alice.text() == bob.text() == "aa", "text() reports agreement..."
    assert alice.state() != bob.state(), "...but the structures have diverged"


def test_the_minimal_case_converges_with_the_tie_break_intact() -> None:
    """The same two operations, unmutated, agree on structure as well as text."""
    alice, bob = RGA("author0"), RGA("author1")
    from_alice = alice.insert(0, "a")
    from_bob = bob.insert(0, "a")
    alice.apply(from_bob)
    bob.apply(from_alice)

    assert alice.text() == bob.text() == "aa"
    assert alice.state() == bob.state()
