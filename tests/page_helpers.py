"""Driving the editor page, shared by the single-page and two-browser suites.

Kept apart from `helpers.py` so the websocket suites do not import Playwright,
and apart from any one test module so the two-browser checkpoint reuses exactly
the helpers the single-page tests were written against rather than a near-copy
that drifts.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

from playwright.sync_api import Page, expect

from server.app import HUB


def open_document(page: Page, http_url: str, doc: str) -> None:
    """Load the editor and wait until it is actually synced, not merely painted."""
    page.goto(f"{http_url}/?doc={doc}")
    expect(page.locator("#status")).to_have_attribute("data-state", "live", timeout=15_000)


def set_value(page: Page, text: str) -> None:
    """Type by setting the value, which fires one input event the editor diffs."""
    page.fill("#editor", text)


def value(page: Page) -> str:
    return page.eval_on_selector("#editor", "el => el.value")


def status_text(page: Page) -> str:
    return page.eval_on_selector("#status", "el => el.textContent")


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
    page.eval_on_selector(
        "#editor", f"el => {{ el.focus(); el.setSelectionRange({offset}, {offset}); }}"
    )


def await_value(page: Page, expected: str) -> None:
    page.wait_for_function(
        "expected => document.getElementById('editor').value === expected",
        arg=expected,
        timeout=15_000,
    )


# ----------------------------------------------------------------------
# The server side of the same document
# ----------------------------------------------------------------------


def server_text(doc: str) -> str:
    """What the authoritative replica holds. The server runs in this process."""
    return HUB.room(doc).doc.replica.text()


def server_seq(doc: str) -> int:
    return HUB.room(doc).doc.seq


def await_server_seq(doc: str, expected: int, timeout: float = 20.0) -> None:
    """Wait until the server has logged exactly `expected` operations.

    A deterministic barrier, which matters more than it sounds. Polling the two
    pages until they merely agree can succeed in a window where neither has
    received the other's work yet, so the test would pass on a document that had
    not converged so much as not started. Counting operations at the server
    removes the guesswork: once the log holds every operation, any remaining
    disagreement between the pages is real.
    """
    deadline = time.monotonic() + timeout
    while server_seq(doc) < expected:
        if time.monotonic() > deadline:
            raise AssertionError(
                f"server logged {server_seq(doc)} operations, expected {expected}"
            )
        time.sleep(0.02)


def await_converged(pages: Sequence[Page], doc: str, timeout: float = 20.0) -> str:
    """Wait until every page renders exactly what the server holds, and return it."""
    deadline = time.monotonic() + timeout
    expected = server_text(doc)
    while True:
        expected = server_text(doc)
        rendered = [value(page) for page in pages]
        if all(text == expected for text in rendered):
            return expected
        if time.monotonic() > deadline:
            raise AssertionError(
                f"did not converge within {timeout}s\n  server: {expected!r}\n"
                + "\n".join(f"  page {i}: {t!r}" for i, t in enumerate(rendered))
            )
        time.sleep(0.05)


# ----------------------------------------------------------------------
# Genuinely simultaneous typing
# ----------------------------------------------------------------------

# Insert `text` at a CODE POINT index and fire the input event the editor
# listens for, at a shared wall-clock deadline.
#
# Playwright's sync API is sequential: two `page.keyboard.type` calls happen one
# after the other, and against a loopback server the first client's operations
# have already arrived at the second before it starts typing. That is turn
# taking, not concurrency, and it never exercises the case the CRDT exists for.
#
# Scheduling both edits inside their own pages against one deadline makes them
# genuinely concurrent: each client builds its operations against a replica that
# has not yet seen the other's, which is the only interesting case.
_SCHEDULE_EDIT = """
({deadline, index, text}) => {
  const el = document.getElementById('editor');
  const wait = Math.max(0, deadline - Date.now());
  setTimeout(() => {
    const chars = Array.from(el.value);
    el.value = chars.slice(0, index).join('') + text + chars.slice(index).join('');
    el.dispatchEvent(new Event('input', {bubbles: true}));
  }, wait);
}
"""


def type_simultaneously(
    edits: Sequence[tuple[Page, int, str]], lead_ms: int = 500
) -> None:
    """Have several pages edit at the same wall-clock moment.

    `edits` is (page, code point index, text). Every page is armed first and
    fires later, so the arming latency of the sync API falls outside the window
    that matters. The pages share this machine's clock, so one deadline computed
    here means the same instant in all of them.
    """
    deadline = time.time() * 1000 + lead_ms
    for page, index, text in edits:
        page.evaluate(_SCHEDULE_EDIT, {"deadline": deadline, "index": index, "text": text})
    # Sleep past the deadline so callers are not racing the timers they armed.
    time.sleep(lead_ms / 1000 + 0.05)
