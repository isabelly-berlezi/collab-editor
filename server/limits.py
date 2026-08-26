"""Per-connection rate limiting.

A token bucket rather than a fixed window. A fixed window lets a client send its
entire allowance in the last millisecond of one window and again in the first of
the next, so the instantaneous rate is twice what the number says. A bucket
smooths that out and still allows a burst, which matters here: a person pasting
a paragraph legitimately produces hundreds of operations at once, and a limiter
that treats a paste as an attack is a limiter that gets turned off.

Deliberately pure and clock-injected, so the tests drive time rather than sleep
through it. A rate limiter tested with `sleep` is slow and flaky, and the flake
looks like the limiter misbehaving.
"""

from __future__ import annotations

import os

__all__ = ["TokenBucket", "OPS_PER_SECOND", "OPS_BURST"]


def _from_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


# A fast typist produces well under 20 operations a second. A paste is a burst,
# not a rate, which is what the bucket depth is for.
#
# Configurable so the benchmark can measure the system's CAPACITY rather than
# this policy. The two are different numbers and conflating them would report
# the limiter's setting as though it were a property of the server. The default
# is the policy; raising it is a deliberate act, and the benchmark says so in
# its output.
OPS_PER_SECOND = _from_env("OPS_PER_SECOND", 100.0)
OPS_BURST = _from_env("OPS_BURST", 600.0)


class TokenBucket:
    """Allows `rate` per second on average, with `burst` available at once."""

    def __init__(self, rate: float = OPS_PER_SECOND, burst: float = OPS_BURST) -> None:
        if rate <= 0 or burst <= 0:
            raise ValueError("rate and burst must both be positive")
        self._rate = rate
        self._burst = burst
        self._tokens = burst
        self._last: float | None = None

    def allow(self, now: float, cost: float = 1.0) -> bool:
        """Spend one token if there is one. Never blocks.

        Refusing is cheap on purpose: a client that ignores the refusal and keeps
        sending costs an arithmetic operation per frame rather than a document
        write, so ignoring the limit gains an attacker nothing.
        """
        if self._last is None:
            # First call establishes the origin. Starting from zero would make
            # the very first operation on a connection look infinitely fast.
            self._last = now
        elapsed = max(0.0, now - self._last)
        self._last = now
        self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
        if self._tokens < cost:
            return False
        self._tokens -= cost
        return True

    @property
    def available(self) -> float:
        return self._tokens
