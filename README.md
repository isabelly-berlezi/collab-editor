# collab-editor

Two people type into the same document at the same time, and both end up with the
same text. No lock, no server deciding who wins, no keystroke silently lost.

That sentence is easy to say and hard to earn, and everything below is about
earning it.

**Live demo: <https://crdt-editor-ivor.onrender.com>**
Open it in **two browser profiles** and type in both. Not two tabs: tabs share
storage, resolve to the same replica identity, and the server correctly refuses
the second. A private window counts as a second profile.

---

## The problem

Give two people one text box and a network, and the naive design fails
immediately. If each client sends "insert `x` at index 7", then by the time that
message lands the other person has typed three characters and index 7 means a
different place. The text diverges, and it diverges *quietly*: both screens look
plausible and neither client has any way to notice.

The usual fixes trade one problem for another:

- **Locking** makes it correct and unusable. Nobody wants to wait for a turn.
- **Last-write-wins** makes it fast and lossy. Somebody's sentence disappears.
- **A central authority** that orders every keystroke works, and now the server
  is in the path of every character and is a single point of failure.

The interesting question is whether concurrent edits can merge *without*
coordination, so that clients converge because of the shape of the data rather
than because something arbitrated.

---

## Why a CRDT, and why not Operational Transformation

Both solve this problem. They are not equivalent.

**Operational Transformation** rewrites incoming operations against the ones you
have already applied: your "insert at 7" becomes "insert at 10" because three
characters landed ahead of it. It is the older approach and it works, but
correctness lives in the transform functions, which must be proved to commute for
every pair of operation types. That proof is famously easy to get wrong, and the
usual production answer is a central server that imposes one order so the hard
cases never arise. Which means OT tends toward exactly the single authority this
project is trying to avoid.

**A CRDT** makes position a property of the data instead. Every character gets an
identifier that never changes, and every insert says which character it follows.
Order is then a total order over identifiers, computed independently by every
replica. Two replicas that have seen the same operations produce the same
sequence, in any delivery order, without talking to each other.

The consequence that matters: **convergence becomes a property of the structure,
which can be tested as a property**, rather than a property of hand-proved
transform functions. That is why this project can prove its central claim with a
randomised test instead of an argument.

### What it costs, and this is the honest part

**Deletion cannot delete.** An operation still in flight may be anchored to a
character, so removing that character would orphan the operation. Deleted
characters are kept as *tombstones*, and memory grows with the number of
deletions rather than with the visible length of the document.

Measured, not asserted, at a 30% delete rate over 4000 edits:

| operations | visible chars | tombstones | share |
|---|---|---|---|
| 200 | 92 | 54 | 37% |
| 2200 | 904 | 648 | 42% |
| 4000 | 1582 | 1209 | 43% |

Read that carefully, because the two obvious readings disagree. The **share**
plateaus near 43%, which looks reassuring and is the less important number: it
plateaus because it is governed by the delete rate, not by time. The **absolute
count** does not plateau. It grows with edit history, without bound, for as long
as the document is edited. A document typed and retyped for a year carries every
deletion of that year.

Bounding it needs garbage collection that can prove no in-flight operation
references a tombstone. **That is not implemented here.**

---

## The convergence property, and how it is proved

The claim is: *apply the same operations in any order to any number of replicas,
and they all end up holding identical structure.*

That is tested as a property, not as an example. `tests/test_convergence.py`
generates random editing sessions, delivers every operation in a **different
order to each replica**, and asserts they all match. `SEED_SWEEP = 250`
deterministic seeds, plus Hypothesis-generated adversarial cases on top.

Two details that make it a real proof rather than a comforting one:

**It asserts structure, not text.** Two replicas can print the same string while
holding different internal state, and that difference only becomes visible after
some later edit. Comparing rendered text would let a genuine bug through.

**It is demonstrated able to fail.** A property test that cannot fail proves
nothing. Four meta-tests remove the identifier tie-break and assert the property
goes red, confirm the mutation is subtle enough to have shipped, reduce it to the
smallest divergence that rendered text cannot see, and confirm that same case
converges once the tie-break is restored.

Two implementations exist, one in Python for the server and one in TypeScript for
the browser, and neither imports a CRDT library. They are held together by a
conformance suite that runs identical operation sequences through both and
compares full structure. That suite has already caught a real defect: a
UTF-16-versus-code-point bug in the client's local-edit path that 22 passing
tests had missed.

---

## Architecture

```
browser ──ws──┐                      ┌── Postgres ── operations (append-only log)
              ├── node ── hub ── doc ─┤              snapshots
browser ──ws──┘                      └── LISTEN/NOTIFY ──> other nodes
```

**The client holds a real replica.** Local edits apply instantly and are sent
afterwards, so typing never waits for a round trip.

**The caret is anchored by identity, not by offset.** Saving `selectionStart` and
restoring it after a remote edit drifts the cursor by exactly the number of
characters inserted ahead of it, which is the same index-shifting disease the
CRDT exists to cure. The caret is converted to the identifier of the character it
follows and resolved back afterwards.

**The wire protocol is versioned** (`PROTOCOL_VERSION = 1`) and strict inbound,
tolerant outbound: unknown fields from a client are rejected, unknown fields from
a server are ignored, so a newer server can add a field without breaking older
clients.

**Presence is ephemeral and kept off the document.** Who is here and where their
caret is broadcasts and expires; it never enters the operation log and is never
replayed as history.

### Reconnection: the guarantee

A client that drops must lose nothing. Two directions, and they fail differently.

**Operations it missed** are replayed from the shared log, from the client's own
cursor.

**Operations it made** are held in an unconfirmed set until the server *echoes
them back*. The echo is the acknowledgement. An earlier version drained that
queue on send, so an operation written into a socket that died a moment later was
gone from the queue and absent from the server for good: the local replica had
it, the server never would, and nothing anywhere raised an error.

There is also a watchdog, because **a dropped network does not close a
WebSocket**. The browser keeps the socket OPEN and every send succeeds into
nothing. Measured directly: offline for six seconds, socket open, status "live",
server receiving none of it. So the client closes the socket itself after two
missed heartbeats, and reconnects with exponential backoff and jitter.

### Persistence and compaction

Every operation is written to an append-only log **before** it is acknowledged,
which is what lets a client treat the echo as an acknowledgement. Every 50
operations the server snapshots the document and deletes the operations that
snapshot absorbed.

Order matters and is the whole safety argument: snapshot first, *then* compact.
Compacting first leaves a window where a crash loses the document outright.

Compaction creates a subtlety worth knowing about, because getting it wrong is
silent. Once the operations a newcomer would need are deleted, replaying from
zero cannot reconstruct the document, and the failure is *total*: the surviving
operations anchor to characters the client has never seen, so it buffers all of
them and renders nothing while both sides believe the exchange succeeded. So the
join response can carry **state** instead of history. A client adopting a
snapshot keeps its own replica identity, or it would mint identifiers under the
server's name and collide with it.

### Multiple nodes

Positions are allocated by **Postgres**, not in memory, so two nodes cannot hand
out the same position for different operations. Change notification is
`LISTEN/NOTIFY`, and the notification **carries no payload**: it says only
"document X changed", and each node reads what it is missing from the log it
already trusts. A lost notification therefore costs latency rather than
correctness.

The code runs multi-node and is tested that way, with two real server processes
sharing only Postgres. **The public demo above is a single node**, because
multi-node hosting costs money and this is a portfolio project.

---

## What it costs to run

Full method and caveats in [BENCHMARK.md](BENCHMARK.md). Regenerate with
`./bench.sh`. Apple M5, 10 cores, loopback, no network:

| mode | p50 | p95 | p99 | throughput |
|---|---|---|---|---|
| in memory | 0.129 ms | 0.156 ms | 0.164 ms | 8062 ops/sec |
| with Postgres | 0.650 ms | 0.891 ms | 1.863 ms | 1952 ops/sec |

Durability costs about **5x the median latency and 4x the throughput**. That is
the price of an operation being durable before it is acknowledged. Batching
writes would recover most of the throughput; it is not implemented, so no number
is offered for it.

**These are not scalability figures.** One machine, loopback, one client pair,
with the rate limit deliberately raised to measure capacity rather than policy.
`BENCHMARK.md` opens with what the numbers do not cover, before the numbers.

---

## Running it

| Tool | Version |
|---|---|
| Python | 3.14 |
| [uv](https://docs.astral.sh/uv/) | 0.12+ |
| Node | 24+ |
| PostgreSQL | 16 (optional; see below) |

```bash
# 1. Python environment. uv.lock pins the full transitive graph with hashes,
#    so this resolves identically on any machine.
uv sync

# 2. Browser engine for the Playwright tests. uv.lock resolves the playwright
#    PACKAGE but not the browser binary, which is a separate download.
uv run playwright install chromium

# 3. Client. The suite builds this itself when needed, so this is only for
#    running the app by hand.
cd client && npm ci && npm run build && cd ..

# 4. Database. OPTIONAL: without DATABASE_URL the server runs in memory and a
#    restart loses the document, which is a supported mode and is how the public
#    demo runs. Persistence and multi-node need it.
createdb collab_editor
cp .env.example .env
$EDITOR .env                     # set DATABASE_URL
set -a && source .env && set +a

# 5. Run.
uv run uvicorn server.app:app --reload --port "${PORT:-8000}"
```

Open <http://localhost:8000>, then open it again **in a second browser profile**
and type in both.

```bash
uv run pytest -q       # 219 tests
./bench.sh             # regenerates BENCHMARK.md
```

`/health` reports the mode the node is **actually serving in**:

| Configuration | Response |
|---|---|
| No `DATABASE_URL` | `200 {"status":"ok","mode":"ephemeral","database":false}` |
| Database configured and answering | `200 {"status":"ok","mode":"durable","database":true}` |
| Database configured and **not** answering | `503 {"status":"degraded","mode":"durable","database":false}` |

A configured database is genuinely queried, never assumed, because a health
endpoint that reports "ok" without touching its dependencies tells you nothing.
But the converse mistake is just as easy, and this endpoint made it: an absent
`DATABASE_URL` is a *supported mode*, not a fault, so reporting 503
`misconfigured` for it told every reader and every uptime check that a perfectly
working node was broken. Running without a database is a choice; a database that
was promised and cannot be reached is the only genuine failure.

The 503 body carries fixed text rather than the driver's message. This endpoint
is public, and psycopg names the host, the port and the socket path it tried.
It reports *whether* the node is serving, not *where* its database lives.

---

## What is NOT done

Listed because a README that only says what works is an advertisement.

- **No tombstone garbage collection.** Memory grows with edit history. This is
  the CRDT's real cost and it is unbounded here.
- **Persistence writes are not batched.** One database round trip per operation,
  on the event loop. Measured above; it is the obvious next optimisation.
- **The public demo is a single node.** The code is multi-node and tested that
  way, but the deployment is not.
- **No user accounts.** Authorisation is a per-document capability token, not an
  identity. A document with no token is public.
- **Remote carets are not drawn.** Each peer's position is carried, resolved
  locally and shown as an index. Painting a coloured caret inside a plain
  `<textarea>` needs a mirrored-div overlay.
- **Rich text, undo, and offline-first storage** are all out of scope. This is a
  plain text document.

---

## Licence

MIT
