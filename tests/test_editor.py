"""The editor in a real browser: optimistic local edits, and a caret that stays put.

The remote peer in these tests is a real websocket client, not a test hook in
the page. That keeps production code free of test seams and makes the scenario
honest: something genuinely else is editing the document, exactly as another
person would be.

Playwright's sync API cannot be called from inside an asyncio loop, so each test
alternates phases: drive the page synchronously, run the peer inside
`asyncio.run`, then come back to the page. The peer is closed before the page is
inspected, so nothing races.
"""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Page, expect

from helpers import join, run_async

pytestmark = pytest.mark.usefixtures("built_client")

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def open_document(page: Page, http_url: str, doc: str) -> None:
    """Load the editor and wait until it is actually synced, not merely painted."""
    page.goto(f"{http_url}/?doc={doc}")
    expect(page.locator("#status")).to_have_attribute("data-state", "live", timeout=10_000)


def set_value(page: Page, text: str) -> None:
    """Type by setting the value, which fires one input event the editor diffs."""
    page.fill("#editor", text)


def value(page: Page) -> str:
    return page.eval_on_selector("#editor", "el => el.value")


def caret(page: Page) -> int:
    """The caret as the DOM reports it: a UTF-16 offset."""
    return page.eval_on_selector("#editor", "el => el.selectionStart")


def text_before_caret(page: Page) -> str:
    """The text left of the caret, slicing in the units the caret is actually in.

    Worth its own function, because the obvious `value(page)[:caret(page)]` is
    wrong and wrong in a way that reads as correct. A DOM offset counts UTF-16
    units; a Python slice counts code points. They agree until an emoji appears
    anywhere earlier in the line, and then the assertion quietly measures the
    wrong thing.

    That is the same confusion the caret code under test exists to handle, which
    is a fair warning about how easily it is reintroduced: this helper was
    written after the naive slice failed a test whose subject had behaved
    perfectly.
    """
    offset = caret(page)
    return value(page).encode("utf-16-le")[: offset * 2].decode("utf-16-le")


def place_caret(page: Page, offset: int) -> None:
    page.eval_on_selector("#editor", f"el => {{ el.focus(); el.setSelectionRange({offset}, {offset}); }}")


def await_value(page: Page, expected: str) -> None:
    page.wait_for_function(
        "expected => document.getElementById('editor').value === expected",
        arg=expected,
        timeout=10_000,
    )


def remote_insert(server_url: str, doc: str, index: int, text: str, replica: str = "peer") -> None:
    """A different person inserts `text` at a visible index and disconnects."""

    async def scenario() -> None:
        peer = await join(server_url, doc, replica)
        await peer.type(index, text)
        # Wait for the peer's own echo, which is proof the server logged and
        # broadcast the operation rather than merely accepting the frame.
        await peer.pump(len(text))
        await peer.close()

    run_async(scenario)


def remote_delete(server_url: str, doc: str, index: int, count: int, replica: str = "peer") -> None:
    async def scenario() -> None:
        peer = await join(server_url, doc, replica)
        await peer.erase(index, count)
        await peer.pump(count)
        await peer.close()

    run_async(scenario)


def remote_text(server_url: str, doc: str, replica: str = "observer") -> str:
    """What a fresh participant sees, which is what the server actually holds."""

    async def scenario() -> str:
        peer = await join(server_url, doc, replica)
        text = peer.rga.text()
        await peer.close()
        return text

    return run_async(scenario)


# ----------------------------------------------------------------------
# Optimistic local editing
# ----------------------------------------------------------------------


def test_local_edits_appear_immediately_and_survive_the_echo(
    page: Page, http_url: str, server_url: str, doc: str
) -> None:
    """Typing shows up at once, and the server's echo does not disturb it.

    The echo is the part worth asserting. Every operation comes back to its
    sender, so a client that re-rendered on its own echo would visibly flicker or
    lose the caret on every keystroke. It must be a no-op.
    """
    open_document(page, http_url, doc)
    page.click("#editor")
    page.keyboard.type("hello world")

    # Immediately, with no waiting on a round trip.
    assert value(page) == "hello world"

    # The operations really did reach the server: a fresh participant sees them.
    assert remote_text(server_url, doc) == "hello world"

    # And the page is unchanged after its own echo came back.
    assert value(page) == "hello world"


def test_the_page_and_a_remote_peer_converge(
    page: Page, http_url: str, server_url: str, doc: str
) -> None:
    open_document(page, http_url, doc)
    set_value(page, "hello")
    await_value(page, "hello")

    remote_insert(server_url, doc, index=5, text=" world")
    await_value(page, "hello world")

    assert remote_text(server_url, doc, replica="observer2") == "hello world"


# ----------------------------------------------------------------------
# The caret
# ----------------------------------------------------------------------


def test_the_caret_survives_a_remote_insert_before_it(
    page: Page, http_url: str, server_url: str, doc: str
) -> None:
    """The plan's task-5 verification, and the case that separates right from naive.

    The caret sits after "hello" in "hello world", at offset 5. A remote peer
    inserts one character at the very start. Every character after it shifts
    right, so the caret must end at offset 6 to still be after "hello".

    An implementation that saves `selectionStart`, re-renders and restores the
    same integer lands on 5, which now sits inside "hello". That is the exact
    index-shifting failure the CRDT exists to prevent, reappearing in the caret,
    and it is why the caret is anchored to a character identity instead.
    """
    open_document(page, http_url, doc)
    set_value(page, "hello world")
    await_value(page, "hello world")

    place_caret(page, 5)
    assert caret(page) == 5

    remote_insert(server_url, doc, index=0, text="X")
    await_value(page, "Xhello world")

    assert caret(page) == 6, "the caret drifted: it is no longer just after 'hello'"
    # Said the other way, so the intent survives a future refactor of the numbers.
    assert text_before_caret(page) == "Xhello"


def test_a_remote_insert_after_the_caret_leaves_it_alone(
    page: Page, http_url: str, server_url: str, doc: str
) -> None:
    """The control case, and the reason the test above says "before it".

    Nothing shifts when the insert lands after the caret, so even the naive
    save-and-restore passes here. Keeping this test next to the real one
    documents which of the two actually discriminates.
    """
    open_document(page, http_url, doc)
    set_value(page, "hello world")
    await_value(page, "hello world")

    place_caret(page, 5)
    remote_insert(server_url, doc, index=11, text="!")
    await_value(page, "hello world!")

    assert caret(page) == 5


def test_the_caret_survives_a_remote_insert_before_an_astral_character(
    page: Page, http_url: str, server_url: str, doc: str
) -> None:
    """Where the DOM and the CRDT disagree about what an index means.

    The document is "a🙂b". The emoji is ONE code point to the CRDT and TWO
    UTF-16 units to the DOM, so the caret between the emoji and "b" is code point
    index 2 and DOM offset 3. After one character is inserted at the start, that
    same position is DOM offset 4.

    An implementation that treated the two index spaces as interchangeable lands
    the caret in the middle of a surrogate pair.
    """
    open_document(page, http_url, doc)
    set_value(page, "a🙂b")
    await_value(page, "a🙂b")

    place_caret(page, 3)  # between the emoji and "b"
    assert caret(page) == 3

    remote_insert(server_url, doc, index=0, text="X")
    await_value(page, "Xa🙂b")

    assert caret(page) == 4, "the caret did not track across the surrogate pair"
    assert text_before_caret(page) == "Xa🙂"


def test_the_caret_survives_a_remote_delete_of_the_character_it_anchors_to(
    page: Page, http_url: str, server_url: str, doc: str
) -> None:
    """Someone deletes the character the caret was holding on to.

    The anchor becomes a tombstone rather than disappearing, so its position is
    still known and the caret lands where the character used to be. The
    tombstones the benchmark will report as this CRDT's memory cost are what
    makes this recoverable at all, which is worth saying out loud: the structure's
    price also buys something.
    """
    open_document(page, http_url, doc)
    set_value(page, "hello world")
    await_value(page, "hello world")

    place_caret(page, 5)  # anchored to the "o" of "hello"
    remote_delete(server_url, doc, index=4, count=1)  # delete that very "o"
    await_value(page, "hell world")

    # The caret sits where the deleted character was, between "hell" and " ".
    assert caret(page) == 4
    assert text_before_caret(page) == "hell"


def test_a_selection_survives_a_remote_insert_before_it(
    page: Page, http_url: str, server_url: str, doc: str
) -> None:
    """A selection has two ends, and both need anchoring, not just the start."""
    open_document(page, http_url, doc)
    set_value(page, "hello world")
    await_value(page, "hello world")

    page.eval_on_selector("#editor", "el => { el.focus(); el.setSelectionRange(6, 11); }")
    remote_insert(server_url, doc, index=0, text="XY")
    await_value(page, "XYhello world")

    bounds = page.eval_on_selector(
        "#editor", "el => [el.selectionStart, el.selectionEnd]"
    )
    assert bounds == [8, 13]
    selected = value(page).encode("utf-16-le")[bounds[0] * 2 : bounds[1] * 2].decode("utf-16-le")
    assert selected == "world"


# ----------------------------------------------------------------------
# Page wiring
# ----------------------------------------------------------------------


def test_the_status_line_reports_the_tombstone_cost(
    page: Page, http_url: str, server_url: str, doc: str
) -> None:
    """The CRDT's price is on display, not hidden.

    A deleted character stays in the sequence as a tombstone, because an
    operation still in flight may anchor to it. That is the structure's real
    cost, and surfacing it in the interface is the honest choice: a project that
    hides its own tradeoff is less impressive than one that measures it.
    """
    open_document(page, http_url, doc)
    set_value(page, "hello")
    await_value(page, "hello")

    remote_delete(server_url, doc, index=0, count=2)
    await_value(page, "llo")

    status = page.locator("#status")
    expect(status).to_have_attribute("data-state", "live")
    expect(status).to_contain_text("2 tombstones", timeout=10_000)
    expect(status).to_contain_text("3 chars")


def test_the_document_id_comes_from_the_query_string(page: Page, http_url: str, doc: str) -> None:
    open_document(page, http_url, doc)
    assert page.eval_on_selector("#doc-label", "el => el.textContent") == doc


def test_two_tabs_in_one_profile_are_refused_by_name(
    page: Page, http_url: str, doc: str
) -> None:
    """The replica id is stored per profile, so a second tab claims the same one.

    The server refuses it rather than letting two connections mint colliding
    identifiers and silently lose a keystroke. Surfacing the reason in the status
    line is what makes it a comprehensible refusal instead of a dead page, and it
    is exactly why task 6 needs two browser CONTEXTS rather than two tabs.
    """
    open_document(page, http_url, doc)
    stored = page.evaluate(
        "doc => window.localStorage.getItem(`collab-editor:replica:${doc}`)", doc
    )
    assert stored is not None and len(stored) > 0

    second = page.context.new_page()
    second.goto(f"{http_url}/?doc={doc}")
    expect(second.locator("#status")).to_have_attribute("data-state", "refused", timeout=10_000)
    assert "replica_taken" in second.eval_on_selector("#status", "el => el.textContent")
    second.close()


def test_the_replica_id_is_stable_across_a_reload(page: Page, http_url: str, doc: str) -> None:
    """A returning client must be recognisable, which is what `since` depends on."""
    open_document(page, http_url, doc)
    first = page.evaluate(
        "doc => window.localStorage.getItem(`collab-editor:replica:${doc}`)", doc
    )
    page.reload()
    expect(page.locator("#status")).to_have_attribute("data-state", "live", timeout=10_000)
    second = page.evaluate(
        "doc => window.localStorage.getItem(`collab-editor:replica:${doc}`)", doc
    )
    assert first == second
    assert json.loads(json.dumps(first)) == second  # plain string, no surprises
