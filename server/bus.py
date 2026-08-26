"""The pub/sub that lets more than one node serve the same document.

Postgres LISTEN/NOTIFY rather than Redis or a broker, for one reason that
outweighs the others: the database is already here. Task 9 put every operation
in a durable, totally ordered log, and a second piece of infrastructure would
add an operational dependency, a failure mode and a deployment step to deliver
something the existing one already can.

The notification carries no payload
-----------------------------------
It says only "document X has changed". Each node then READS what it is missing
from the log it already trusts. That inversion is what makes this robust rather
than merely working:

  * A notification lost because no node was listening at that instant costs
    nothing. The next one, for any operation on that document, pulls the missed
    work along with the new.
  * A node that was restarting catches up the moment it reads the log, without
    anybody having to replay anything at it.
  * The 8000 byte NOTIFY payload limit never matters, so no operation is ever
    too large to propagate.
  * Two nodes cannot disagree about order, because neither is deciding it. The
    sequence came from the database before the operation was written down.

The cost is one extra read per notification, which is a query against a primary
key over rows that are almost always in cache. Sending the operation in the
payload would save that read and buy a system where a dropped packet silently
diverges two nodes forever. That is a bad trade.

Delivery is at-least-once and the reader is idempotent: `Document.catch_up`
reads only past its own cursor and de-duplicates by operation identity, so a
duplicate notification does no work rather than double work.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable

import psycopg

__all__ = ["Bus", "CHANNEL"]

CHANNEL = "collab_doc"


class Bus:
    """Listens for document changes announced by any node, including this one.

    A dedicated connection, because a connection running LISTEN is not available
    for anything else while it waits, and sharing it with the write path would
    serialise every append behind the listener.
    """

    def __init__(self, url: str) -> None:
        self._url = url
        self._task: asyncio.Task | None = None
        self._conn: psycopg.AsyncConnection | None = None
        self._ready = asyncio.Event()

    async def start(self, on_change: Callable[[str], Awaitable[None]]) -> None:
        """Begin listening, and wait until the subscription is actually live.

        Waiting matters. Returning as soon as the task is scheduled would let a
        caller publish before LISTEN had been issued, and that notification would
        be delivered to nobody. Tests would then be flaky in a way that looks
        like a race in the application rather than in its start-up.
        """
        self._task = asyncio.create_task(self._run(on_change))
        await self._ready.wait()

    async def _run(self, on_change: Callable[[str], Awaitable[None]]) -> None:
        try:
            self._conn = await psycopg.AsyncConnection.connect(
                self._url, autocommit=True
            )
            async with self._conn.cursor() as cur:
                await cur.execute(f"LISTEN {CHANNEL}")
            self._ready.set()
            async for notify in self._conn.notifies():
                doc_id = notify.payload
                if not doc_id:
                    continue
                try:
                    await on_change(doc_id)
                except Exception:
                    # One document's handler failing must not tear down delivery
                    # for every other document on this node.
                    continue
        except asyncio.CancelledError:
            raise
        finally:
            # Unblock anyone waiting on a subscription that will never arrive,
            # rather than leaving start() hanging on a connection failure.
            self._ready.set()
            if self._conn is not None and not self._conn.closed:
                with contextlib.suppress(Exception):
                    await self._conn.close()

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
