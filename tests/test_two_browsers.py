"""THE CHECKPOINT: two real browsers, one document, convergent text.

This is the line at which the project is demonstrable. Everything before it
builds toward two people editing one document and seeing the same thing;
everything after it is upside.

Contexts, not tabs
------------------
Every participant here is a separate `BrowserContext`, which is an isolated
profile inside one Chromium process: its own cookies, its own `localStorage`,
its own identity. Two *tabs* would share a profile, resolve to the same stored
replica id, and be refused by the server with `replica_taken` -- correctly, since
two connections minting identifiers under one replica id would collide and lose a
keystroke silently. A context is the closest honest simulation of a second person
on a second machine, and it is also the only shape that survives task 11, where
each client needs its own authorisation and two tabs physically cannot hold
different cookies.

Simultaneous, not alternating
-----------------------------
The word in the plan is "simultaneously" and it is load-bearing. Playwright's
sync API is sequential, so driving one page and then the other means the first
client's operations have already reached the second before it types. That is turn
taking. It converges trivially and proves nothing, because it never produces two
operations built against replicas that disagree -- the only case a CRDT exists
for.

So both pages are armed with an edit scheduled at a shared wall-clock deadline
and fire together, each against a replica that has not yet seen the other's work.
See `type_simultaneously` in `page_helpers.py`.

What "correct" means here
-------------------------
Identical is not sufficient: two clients that both lost the same characters are
identical and wrong. So each test also asserts the text against the server's
authoritative replica, and that every character both authors typed survives,
exactly once.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, expect

from page_helpers import (
    await_converged,
    await_server_seq,
    await_value,
    open_document,
    server_text,
    set_value,
    status_text,
    type_simultaneously,
    value,
)

pytestmark = pytest.mark.usefixtures("built_client")

ARTIFACTS = Path(__file__).resolve().parent.parent / "test-artifacts"


@pytest.fixture
def two_contexts(browser: Browser) -> Iterator[tuple[BrowserContext, BrowserContext]]:
    """Two isolated profiles: two different people, one browser process."""
    alice = browser.new_context(viewport={"width": 900, "height": 620})
    bob = browser.new_context(viewport={"width": 900, "height": 620})
    yield alice, bob
    alice.close()
    bob.close()


def replica_of(page: Page, doc: str) -> str:
    return page.evaluate(
        "doc => window.localStorage.getItem(`collab-editor:replica:${doc}`)", doc
    )


# ----------------------------------------------------------------------
# The checkpoint
# ----------------------------------------------------------------------


def test_two_browsers_typing_simultaneously_converge(
    two_contexts: tuple[BrowserContext, BrowserContext], http_url: str, doc: str
) -> None:
    """The plan's task-6 verification, and the point of the whole project.

    Both clients insert into the MIDDLE of the same document at the SAME index at
    the SAME moment. That is maximum contention: every one of the six operations
    anchors to a character the other client is simultaneously inserting after, so
    placement is decided purely by the total order on identifiers with no
    coordination between them.
    """
    alice_ctx, bob_ctx = two_contexts
    alice, bob = alice_ctx.new_page(), bob_ctx.new_page()
    open_document(alice, http_url, doc)
    open_document(bob, http_url, doc)

    # Two genuinely different participants, not two views of one.
    assert replica_of(alice, doc) != replica_of(bob, doc)

    # Seed the document from one side and let it reach the other.
    set_value(alice, "SEED")
    await_value(bob, "SEED")

    # Now both edit at index 2 at the same instant, neither having seen the other.
    type_simultaneously([(alice, 2, "aaa"), (bob, 2, "bbb")])

    await_server_seq(doc, 4 + 3 + 3)
    converged = await_converged([alice, bob], doc)

    # Identical...
    assert value(alice) == value(bob)
    # ...and correct: identical-but-wrong is the failure this guards against.
    assert converged == server_text(doc)
    assert len(converged) == 10
    assert sorted(converged) == sorted("SEEDaaabbb")
    assert converged.startswith("SE") and converged.endswith("ED")
    # Neither author's run was split or interleaved with itself.
    assert "aaa" in converged and "bbb" in converged


def test_both_directions_of_editing_converge(
    two_contexts: tuple[BrowserContext, BrowserContext], http_url: str, doc: str
) -> None:
    """Several concurrent rounds, so agreement cannot be a single lucky ordering.

    The invariant across rounds is that nothing is lost and nothing duplicated,
    NOT that each round's run stays contiguous. Later rounds pick random
    positions, so round 3 can legitimately land inside round 1's run, exactly as
    a user clicking into the middle of a word would. Asserting contiguity here
    would be asserting something the design does not promise, and this test did
    exactly that until the final text came back as 'A40AB301B42A23B045BA32A167B189':
    every character present, correct, and none of the runs whole.

    Contiguity IS a real property for a single concurrent burst, where each
    character anchors to the one before it and a peer inserting at the same
    position cannot split the run. That is asserted in the checkpoint test above,
    where it holds.
    """
    alice_ctx, bob_ctx = two_contexts
    alice, bob = alice_ctx.new_page(), bob_ctx.new_page()
    open_document(alice, http_url, doc)
    open_document(bob, http_url, doc)

    set_value(alice, "0123456789")
    await_value(bob, "0123456789")
    expected_ops = 10

    rng = random.Random(20260825)
    for round_number in range(5):
        length = len(server_text(doc))
        a_at = rng.randint(0, length)
        b_at = rng.randint(0, length)
        a_text = f"A{round_number}"
        b_text = f"B{round_number}"
        type_simultaneously([(alice, a_at, a_text), (bob, b_at, b_text)])
        expected_ops += len(a_text) + len(b_text)
        await_server_seq(doc, expected_ops)
        await_converged([alice, bob], doc)

    final = await_converged([alice, bob], doc)
    assert final == server_text(doc)
    assert len(final) == expected_ops

    # Nothing lost, nothing duplicated: compare the multiset of characters
    # against everything both authors actually typed.
    expected = Counter("0123456789")
    for round_number in range(5):
        expected.update(f"A{round_number}")
        expected.update(f"B{round_number}")
    assert Counter(final) == expected


def test_concurrent_delete_and_insert_converge(
    two_contexts: tuple[BrowserContext, BrowserContext], http_url: str, doc: str
) -> None:
    """One client removes text while the other adds, neither having seen the other.

    The tombstone count is asserted on both pages, because identical text can
    still hide different structure. It is the only structural signal the page
    exposes without adding a test hook to production code, and it is a real one:
    two replicas holding different element lists would report different counts.
    """
    alice_ctx, bob_ctx = two_contexts
    alice, bob = alice_ctx.new_page(), bob_ctx.new_page()
    open_document(alice, http_url, doc)
    open_document(bob, http_url, doc)

    set_value(alice, "hello world")
    await_value(bob, "hello world")

    # Simultaneously: alice deletes "hello ", bob appends "!!".
    deadline_edits = [(bob, 11, "!!")]
    type_simultaneously(deadline_edits, lead_ms=400)
    # Alice's delete is a separate local edit issued in the same window.
    alice.eval_on_selector(
        "#editor",
        "el => { el.value = el.value.slice(6); el.dispatchEvent(new Event('input', {bubbles: true})); }",
    )

    await_server_seq(doc, 11 + 2 + 6)
    converged = await_converged([alice, bob], doc)

    assert converged == server_text(doc) == "world!!"
    assert value(alice) == value(bob)
    # Both pages agree on what it cost, not just on what it shows.
    assert "6 tombstones" in status_text(alice)
    assert "6 tombstones" in status_text(bob)


def test_a_third_browser_joining_late_sees_the_same_document(
    two_contexts: tuple[BrowserContext, BrowserContext],
    browser: Browser,
    http_url: str,
    doc: str,
) -> None:
    """Two agreeing can agree by luck; a third arriving cold makes it a property."""
    alice_ctx, bob_ctx = two_contexts
    alice, bob = alice_ctx.new_page(), bob_ctx.new_page()
    open_document(alice, http_url, doc)
    open_document(bob, http_url, doc)

    set_value(alice, "SEED")
    await_value(bob, "SEED")
    type_simultaneously([(alice, 0, "xx"), (bob, 4, "yy")])
    await_server_seq(doc, 4 + 2 + 2)
    converged = await_converged([alice, bob], doc)

    carol_ctx = browser.new_context()
    try:
        carol = carol_ctx.new_page()
        open_document(carol, http_url, doc)
        await_value(carol, converged)
        assert value(carol) == converged == server_text(doc)
    finally:
        carol_ctx.close()


# ----------------------------------------------------------------------
# The artifact
# ----------------------------------------------------------------------


def test_capture_a_screenshot_of_both_windows(
    two_contexts: tuple[BrowserContext, BrowserContext], http_url: str, doc: str
) -> None:
    """The plan asks for a screenshot of both windows. This is that artifact.

    Kept as a test rather than a script so it cannot rot: it converges the same
    way the checkpoint does and fails if the picture would have been of a broken
    editor.
    """
    alice_ctx, bob_ctx = two_contexts
    alice, bob = alice_ctx.new_page(), bob_ctx.new_page()
    open_document(alice, http_url, doc)
    open_document(bob, http_url, doc)

    set_value(alice, "Two browsers, one document.\n")
    await_value(bob, "Two browsers, one document.\n")
    type_simultaneously(
        [
            (alice, 28, "Alice types here at the same moment as Bob. "),
            (bob, 28, "Bob types here at the same moment as Alice. "),
        ]
    )
    await_server_seq(doc, 28 + 44 + 44)
    converged = await_converged([alice, bob], doc)
    assert value(alice) == value(bob) == server_text(doc)

    ARTIFACTS.mkdir(exist_ok=True)
    alice.screenshot(path=str(ARTIFACTS / "two-browsers-alice.png"))
    bob.screenshot(path=str(ARTIFACTS / "two-browsers-bob.png"))
    assert (ARTIFACTS / "two-browsers-alice.png").is_file()
    assert (ARTIFACTS / "two-browsers-bob.png").is_file()
    assert len(converged) == 28 + 44 + 44


# ----------------------------------------------------------------------
# Task 7: presence
# ----------------------------------------------------------------------


def test_a_second_browser_appears_in_the_first_browsers_presence_list(
    two_contexts: tuple[BrowserContext, BrowserContext], http_url: str, doc: str
) -> None:
    """The plan's task-7 verification, in real browsers.

    Presence is asserted through the INTERFACE, not the socket. A server that
    tracks presence perfectly while the page never renders it has not delivered
    the feature, and the socket-level tests in `test_presence.py` already cover
    the protocol.
    """
    alice_ctx, bob_ctx = two_contexts
    alice = alice_ctx.new_page()
    open_document(alice, http_url, doc)

    # Alone to begin with.
    expect(alice.locator("#peers")).to_have_attribute("data-count", "0", timeout=10_000)
    assert "only you" in alice.inner_text("#peers")

    bob = bob_ctx.new_page()
    open_document(bob, http_url, doc)

    # Bob shows up in Alice's list, identified by a prefix of his replica id.
    expect(alice.locator("#peers")).to_have_attribute("data-count", "1", timeout=10_000)
    bob_replica = replica_of(bob, doc)
    assert bob_replica[:8] in alice.inner_text("#peers")

    # And Alice shows up in Bob's, so this is not one-directional.
    expect(bob.locator("#peers")).to_have_attribute("data-count", "1", timeout=10_000)

    # Bob leaves. Alice must notice, well inside the expiry window.
    bob.close()
    expect(alice.locator("#peers")).to_have_attribute("data-count", "0", timeout=10_000)
    assert "only you" in alice.inner_text("#peers")


def test_presence_survives_a_peer_sitting_idle(
    two_contexts: tuple[BrowserContext, BrowserContext], http_url: str, doc: str
) -> None:
    """A participant who stops typing must NOT expire.

    The heartbeat exists for exactly this: presence expires on silence, and a
    person reading rather than typing is silent. Without the heartbeat this test
    fails after the TTL, which is the bug it is here to prevent.

    The wait must EXCEED the presence TTL or this test proves nothing. conftest
    sets an 8 second TTL for the session precisely so that is affordable; at the
    15 second production default this test would have to run for 16 seconds.
    Confirmed to discriminate by mutation: disabling the client heartbeat turns
    it red.
    """
    alice_ctx, bob_ctx = two_contexts
    alice, bob = alice_ctx.new_page(), bob_ctx.new_page()
    open_document(alice, http_url, doc)
    open_document(bob, http_url, doc)
    expect(alice.locator("#peers")).to_have_attribute("data-count", "1", timeout=10_000)

    # Bob just sits there, past the presence window.
    alice.wait_for_timeout(11_000)

    # Alice then moves her own caret. This matters and is not incidental:
    # expiry is swept on READ, so it is Alice's announcement that forces the
    # server to re-evaluate who is still present and broadcast the answer.
    # Without this the page would simply keep rendering its last known list and
    # the assertion below would pass whether or not Bob's heartbeat existed,
    # which is exactly how the first version of this test fooled itself.
    alice.click("#editor")
    alice.keyboard.type("x")
    alice.wait_for_timeout(1_500)

    # Bob is still here, because his client kept announcing while idle.
    expect(alice.locator("#peers")).to_have_attribute("data-count", "1", timeout=5_000)


# ----------------------------------------------------------------------
# Task 8: reconnection
# ----------------------------------------------------------------------


def test_text_typed_while_offline_survives_the_reconnect(
    two_contexts: tuple[BrowserContext, BrowserContext], http_url: str, doc: str
) -> None:
    """A client whose network dies must NOTICE, reconnect, and converge.

    WHAT THIS TEST PROVES, confirmed by mutation: the dead-socket watchdog. Set
    the stale threshold out of reach and this test fails, because the socket
    never closes on its own. A dropped network does NOT close a WebSocket: the
    browser keeps it OPEN, every send succeeds into nothing, and without the
    watchdog the client reports "live" indefinitely and never reconnects.
    Measured directly while writing this: offline for six seconds, socket open,
    status "live", and the server received nothing.

    WHAT THIS TEST DOES NOT PROVE, stated because a reader would reasonably
    assume otherwise: the unconfirmed set. Removing operation tracking entirely
    still passes here, because Chromium BUFFERS the websocket frames written
    during the offline window and flushes them once connectivity returns, so
    nothing is actually lost for the resend logic to recover. Playwright's
    offline emulation cannot manufacture the loss it looks like it is
    manufacturing.

    The unconfirmed set is covered where the loss can be made real: the server
    side of catch-up in `test_reconnect.py`, and its de-duplication of a repeat
    submission, which is what makes re-sending safe.
    """
    alice_ctx, bob_ctx = two_contexts
    alice, bob = alice_ctx.new_page(), bob_ctx.new_page()
    open_document(alice, http_url, doc)
    open_document(bob, http_url, doc)

    set_value(alice, "online ")
    await_value(bob, "online ")

    # Alice's network dies. The socket does NOT close: the browser keeps it OPEN
    # and every send succeeds into nothing.
    alice_ctx.set_offline(True)

    # She types IMMEDIATELY, while the socket is still open and still reports
    # live. This ordering is the whole test. Typing after the watchdog has closed
    # the socket exercises the easy path, which even the old code handled, because
    # `send` could see there was no socket and buffer. The operations that used to
    # vanish are the ones written into a socket that looked perfectly healthy.
    set_value(alice, "online offline-work ")
    assert value(alice) == "online offline-work "
    assert alice.eval_on_selector("#status", "el => el.dataset.state") == "live", (
        "the socket should still look healthy at this point, or this test is "
        "exercising the wrong path"
    )
    # Bob cannot have it: nothing actually reached the server.
    assert "offline-work" not in value(bob)

    # Only now does the watchdog notice the silence.
    alice.wait_for_function(
        "() => document.getElementById('status').dataset.state !== 'live'", timeout=25_000
    )

    # The network comes back.
    alice_ctx.set_offline(False)
    expect(alice.locator("#status")).to_have_attribute("data-state", "live", timeout=30_000)

    # Everything Alice typed while away must reach Bob.
    await_value(bob, "online offline-work ")
    assert value(alice) == value(bob)
