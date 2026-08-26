# Benchmark

> Regenerate with `./bench.sh`. Every figure below is measured; nothing here
> is estimated, rounded up, or carried over from a previous run.

## What these numbers are NOT

Read this first, because it decides what may be claimed from the table below.

- **Everything runs on ONE machine over loopback.** There is no network. A
  propagation latency without a network is a different quantity from one with
  a network, and it is smaller by roughly the round trip you are not paying.
- **One client pair, not many.** These are not concurrency-at-scale figures.
  Nothing here says what happens at a thousand connected editors, because
  that was not measured.
- **Throughput is measured with the rate limit RAISED**, so it reports what
  the server can do rather than what policy permits. The shipped default caps
  a single connection at 100 operations per second on purpose.
- **Memory is an estimate of the element records**, not a resident-set
  measurement. It is labelled that way rather than dressed up.

## Machine

| | |
|---|---|
| cpu | Apple M5 |
| cores | 10 |
| memory | 24 GiB |
| os | Darwin 25.5.0 (arm64) |
| python | 3.14.0 |
| postgres | PostgreSQL 16.13 (Homebrew) |
| generated | 2026-08-27 00:42:58 IST |

## Method

- **Latency**: 500 samples after 50 discarded
  warm-up, ONE operation in flight at a time, timed from the moment a client
  submits to the moment a second client receives that specific operation.
  Sending a batch and dividing would measure throughput and call it latency.
  Both ends share one process clock, because two clocks would introduce an
  offset larger than the quantity being measured.
  Percentiles are nearest-rank, so every figure is a measurement that happened.
- **Throughput**: 2000 operations submitted continuously through one
  connection, counted on the server's ECHO rather than on the send, because
  measuring how fast a socket accepts bytes measures the socket buffer.
- **Tombstones**: 4000 edits, seeded
  deterministically, at a 30% delete rate against 70% insert.

## Latency and throughput

| mode | p50 | p95 | p99 | max | throughput |
|---|---|---|---|---|---|
| in memory (no durability) | 0.129 ms | 0.156 ms | 0.164 ms | 0.30 ms | 8062 ops/sec |
| with Postgres (durable) | 0.650 ms | 0.891 ms | 1.863 ms | 2.47 ms | 1952 ops/sec |

### What durability costs

Writing every operation to Postgres before acknowledging it costs about
**5.1x the median latency** and **4.1x the throughput**.

That is the price of an operation being durable BEFORE it is acknowledged,
which is what lets a client treat the echo as an acknowledgement. It is a
real ceiling and the honest next step is batching: accumulating operations
for a few milliseconds and writing them in one statement would trade a
little latency for most of that throughput back. That is not implemented,
so no number is offered for it.

## Tombstone growth, the CRDT's memory cost

A deleted character cannot leave the sequence, because an operation still in
flight may anchor to it. So memory grows with the number of DELETIONS, not
with the visible length of the document. This is the cost of converging
without coordination, and it is measured here rather than described.

| operations | visible chars | tombstones | tombstone share | est. bytes/visible char |
|---|---|---|---|---|
| 200 | 92 | 54 | 37.0% | 241 |
| 600 | 252 | 174 | 40.8% | 257 |
| 1000 | 416 | 292 | 41.2% | 259 |
| 1400 | 566 | 417 | 42.4% | 264 |
| 1800 | 738 | 531 | 41.8% | 261 |
| 2200 | 904 | 648 | 41.8% | 261 |
| 2600 | 1048 | 776 | 42.5% | 265 |
| 3000 | 1208 | 896 | 42.6% | 265 |
| 3400 | 1350 | 1025 | 43.2% | 267 |
| 3800 | 1492 | 1154 | 43.6% | 270 |
| 4000 | 1582 | 1209 | 43.3% | 268 |

**Read the curve carefully**, because the two obvious readings disagree.

The tombstone SHARE plateaus, at roughly 43% here, and it
plateaus because it is governed by the delete rate rather than by time. That
looks reassuring and is the less important number.

The ABSOLUTE count does not plateau: 54 tombstones after
200 operations, 1209 after 4000.
It grows with edit history, without bound, for as long as the document is
edited. A document that is typed and retyped for a year carries every deletion
of that year. Bounding it needs garbage collection that can prove no in-flight
operation references a tombstone, which this project does NOT implement.

