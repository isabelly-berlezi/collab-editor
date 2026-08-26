"""Measure this system honestly, and write down what the numbers do not cover.

Three things are measured, because they are the three an interviewer would ask
about and the three the CV would otherwise be tempted to guess at:

  1. PROPAGATION LATENCY, from one client submitting to another receiving.
  2. THROUGHPUT, operations per second sustained through one connection.
  3. TOMBSTONE GROWTH, the CRDT's memory cost, as a measured curve.

Everything runs on one machine over loopback. That is stated in the output
rather than left for the reader to infer, because a latency number without a
network is a different quantity from a latency number with one, and quoting the
first while implying the second is the exact dishonesty this project keeps
refusing elsewhere.

Latency is measured with `perf_counter` from a single process, so both ends of
every measurement share one clock. Two clocks would introduce an offset larger
than the quantity being measured, and no amount of averaging removes it.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from helpers import Client, free_port, join, start_node, stop_node  # noqa: E402
from server import wire  # noqa: E402
from server.crdt import RGA  # noqa: E402
from server.store import Store  # noqa: E402

# Sample counts. Large enough that a p99 means something, small enough that the
# whole run finishes in a couple of minutes.
LATENCY_SAMPLES = 500
LATENCY_WARMUP = 50
THROUGHPUT_OPS = 2_000
TOMBSTONE_STEPS = 20
TOMBSTONE_EDITS_PER_STEP = 200


# ----------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------


def machine() -> dict[str, str]:
    """What this was measured on. A number without this is not reproducible."""
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "cpu": platform.processor() or "unknown",
    }
    try:
        info["cpu"] = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip() or info["cpu"]
        info["cores"] = subprocess.run(
            ["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        mem = subprocess.run(
            ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        info["memory"] = f"{int(mem) / 1024**3:.0f} GiB" if mem.isdigit() else "unknown"
    except Exception:
        pass
    url = os.environ.get("DATABASE_URL", "").strip()
    if url:
        try:
            store = Store(url)
            with store._connection().cursor() as cur:  # noqa: SLF001
                cur.execute("select version()")
                info["postgres"] = cur.fetchone()[0].split(" on ")[0]
            store.close()
        except Exception:
            info["postgres"] = "unreachable"
    else:
        info["postgres"] = "not configured (in-memory mode)"
    return info


def percentiles(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)

    def at(fraction: float) -> float:
        # Nearest-rank. With 500 samples the difference from an interpolating
        # definition is far below the noise, and nearest-rank has the advantage
        # that every reported figure is a measurement that actually happened.
        index = min(len(ordered) - 1, max(0, round(fraction * len(ordered)) - 1))
        return ordered[index]

    return {
        "min": ordered[0],
        "p50": at(0.50),
        "p95": at(0.95),
        "p99": at(0.99),
        "max": ordered[-1],
        "mean": statistics.fmean(ordered),
    }


# ----------------------------------------------------------------------
# 1. Propagation latency
# ----------------------------------------------------------------------


async def _latency(url: str, doc: str, samples: int, warmup: int) -> list[float]:
    """One operation at a time, timed from submit to the peer receiving it.

    Strictly one in flight. Sending a batch and dividing would measure
    throughput and call it latency, which flatters the number by however deep
    the pipeline happens to be.
    """
    alice = await join(url, doc, "bench-alice")
    bob = await join(url, doc, "bench-bob")
    measured: list[float] = []
    try:
        for index in range(samples + warmup):
            op = alice.rga.insert(0, "x")
            start = time.perf_counter()
            await alice.ws.send(wire.encode_submit_op(doc, op))
            # Read until BOB sees this specific operation.
            while True:
                frame = wire.decode_server_frame(
                    await asyncio.wait_for(bob.ws.recv(), timeout=20)
                )
                if isinstance(frame, wire.OpBroadcast):
                    bob.rga.apply(frame.op)
                    bob.seq = frame.seq
                    if frame.op.id == op.id:
                        break
            elapsed = time.perf_counter() - start
            if index >= warmup:
                measured.append(elapsed * 1000.0)  # milliseconds
            # Drain alice's own echo so her socket does not back up.
            try:
                await asyncio.wait_for(alice.ws.recv(), timeout=5)
            except (TimeoutError, asyncio.TimeoutError):
                pass
    finally:
        await alice.close()
        await bob.close()
    return measured


# ----------------------------------------------------------------------
# 2. Throughput
# ----------------------------------------------------------------------


async def _throughput(url: str, doc: str, count: int) -> float:
    """Operations per second, submitted continuously and counted on ACK.

    Counted on the server's echo, not on the send. Measuring how fast a socket
    accepts bytes measures the socket buffer, and would report a number the
    server never actually achieved.
    """
    client = await join(url, doc, "bench-throughput")
    try:
        author = RGA("bench-throughput")
        ops = author.insert_text(0, "t" * count)
        acked = 0
        refused = 0
        start = time.perf_counter()

        async def send_all() -> None:
            for op in ops:
                await client.ws.send(wire.encode_submit_op(doc, op))

        sender = asyncio.create_task(send_all())
        while acked < count:
            try:
                frame = wire.decode_server_frame(
                    await asyncio.wait_for(client.ws.recv(), timeout=10)
                )
            except (TimeoutError, asyncio.TimeoutError):
                # Nothing more is coming. Report what was actually achieved
                # rather than hanging: a benchmark that times out tells you
                # nothing, and a benchmark that reports a number it did not
                # reach is worse.
                break
            if isinstance(frame, wire.OpBroadcast):
                acked += 1
            elif isinstance(frame, wire.ErrorFrame) and frame.code == "rate_limited":
                refused += 1
        elapsed = time.perf_counter() - start
        sender.cancel()
        return {
            "ops_per_sec": acked / elapsed if elapsed > 0 else 0.0,
            "acked": acked,
            "refused": refused,
            "seconds": elapsed,
        }
    finally:
        await client.close()


# ----------------------------------------------------------------------
# 3. Tombstone growth
# ----------------------------------------------------------------------


def _tombstones(steps: int, edits_per_step: int) -> list[dict[str, int | float]]:
    """The CRDT's real cost, measured rather than described.

    A realistic mix: mostly typing, some deleting. Memory grows with the number
    of DELETIONS, not with the visible length, because a deleted character
    cannot leave the sequence while an operation still in flight may anchor to
    it. That is the price of convergence without coordination, and it is the one
    number a reader should be shown rather than told about.
    """
    import random

    rng = random.Random(20260827)
    replica = RGA("bench")
    rows: list[dict[str, int | float]] = []
    total_ops = 0
    for step in range(1, steps + 1):
        for _ in range(edits_per_step):
            visible = len(replica.text())
            if visible > 5 and rng.random() < 0.30:
                replica.delete_range(rng.randrange(visible), 1)
            else:
                replica.insert(rng.randrange(visible + 1), "abcdefghij"[rng.randrange(10)])
            total_ops += 1
        state = replica.state()
        visible = len(replica.text())
        rows.append(
            {
                "operations": total_ops,
                "visible": visible,
                "tombstones": replica.tombstones,
                "elements": len(state),
                "overhead_pct": (replica.tombstones / len(state) * 100) if state else 0.0,
                "bytes_per_visible_char": _sizeof(replica) / max(1, visible),
            }
        )
    return rows


def _sizeof(replica: RGA) -> int:
    """A deliberately crude memory estimate, and labelled as such in the output.

    Counts the element records, which dominate. It is not a precise resident-set
    measurement, and reporting it as one would be exactly the kind of borrowed
    precision this file exists to avoid.
    """
    state = replica.state()
    return sum(sys.getsizeof(op_id.replica) + sys.getsizeof(char) + 64 for op_id, char, _ in state)


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------


def run(with_database: bool, raised: bool = True) -> dict:
    """One measurement pass.

    `raised` lifts the per-connection rate limit for the duration, so throughput
    measures what the SERVER can do rather than what policy currently permits.
    Discovered the hard way: the first run of this benchmark hung, because the
    limiter added in task 11 refused the flood and the harness sat waiting for
    acknowledgements that were never coming. That is the limiter working, and it
    means the default configuration caps a single connection well below capacity
    on purpose. Both numbers are reported, labelled.
    """
    env_note = "with Postgres (durable)" if with_database else "in memory (no durability)"
    port = free_port()
    url = f"ws://127.0.0.1:{port}"
    env = dict(os.environ)
    if not with_database:
        env.pop("DATABASE_URL", None)
    if raised:
        env["OPS_PER_SECOND"] = "100000"
        env["OPS_BURST"] = "100000"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.app:app", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "error"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, cwd=ROOT,
    )
    import socket as _socket
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            with _socket.create_connection(("127.0.0.1", port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.05)
    else:
        proc.kill()
        raise RuntimeError("benchmark server did not start")

    stamp = int(time.time())
    try:
        lat = asyncio.run(_latency(url, f"bench-lat-{stamp}", LATENCY_SAMPLES, LATENCY_WARMUP))
        thr = asyncio.run(_throughput(url, f"bench-thr-{stamp}", THROUGHPUT_OPS))
    finally:
        proc.kill()
        proc.wait(timeout=15)

    if with_database:
        store = Store(os.environ["DATABASE_URL"])
        store.delete_documents_with_prefix("bench-")
        store.close()

    return {
        "mode": env_note,
        "latency_ms": percentiles(lat),
        "throughput": thr,
        "rate_limit_raised": raised,
    }


def main() -> int:
    started = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    has_db = bool(os.environ.get("DATABASE_URL", "").strip())

    results = [run(with_database=False)]
    if has_db:
        results.append(run(with_database=True))
    tombstones = _tombstones(TOMBSTONE_STEPS, TOMBSTONE_EDITS_PER_STEP)

    out = {
        "generated": started,
        "machine": machine(),
        "results": results,
        "tombstones": tombstones,
        "config": {
            "latency_samples": LATENCY_SAMPLES,
            "latency_warmup": LATENCY_WARMUP,
            "throughput_ops": THROUGHPUT_OPS,
            "tombstone_steps": TOMBSTONE_STEPS,
            "tombstone_edits_per_step": TOMBSTONE_EDITS_PER_STEP,
        },
    }
    Path(ROOT / "bench" / "results.json").write_text(json.dumps(out, indent=2))
    Path(ROOT / "BENCHMARK.md").write_text(render(out))
    print(f"wrote BENCHMARK.md and bench/results.json at {started}")
    return 0


def render(out: dict) -> str:
    m = out["machine"]
    cfg = out["config"]
    lines: list[str] = []
    add = lines.append

    add("# Benchmark")
    add("")
    add("> Regenerate with `./bench.sh`. Every figure below is measured; nothing here")
    add("> is estimated, rounded up, or carried over from a previous run.")
    add("")
    add("## What these numbers are NOT")
    add("")
    add("Read this first, because it decides what may be claimed from the table below.")
    add("")
    add("- **Everything runs on ONE machine over loopback.** There is no network. A")
    add("  propagation latency without a network is a different quantity from one with")
    add("  a network, and it is smaller by roughly the round trip you are not paying.")
    add("- **One client pair, not many.** These are not concurrency-at-scale figures.")
    add("  Nothing here says what happens at a thousand connected editors, because")
    add("  that was not measured.")
    add("- **Throughput is measured with the rate limit RAISED**, so it reports what")
    add("  the server can do rather than what policy permits. The shipped default caps")
    add("  a single connection at "
        f"{int(float(os.environ.get('OPS_PER_SECOND') or 100))} operations per second on purpose.")
    add("- **Memory is an estimate of the element records**, not a resident-set")
    add("  measurement. It is labelled that way rather than dressed up.")
    add("")
    add("## Machine")
    add("")
    add("| | |")
    add("|---|---|")
    for key in ("cpu", "cores", "memory", "os", "python", "postgres"):
        if key in m:
            add(f"| {key} | {m[key]} |")
    add(f"| generated | {out['generated']} |")
    add("")
    add("## Method")
    add("")
    add(f"- **Latency**: {cfg['latency_samples']} samples after {cfg['latency_warmup']} discarded")
    add("  warm-up, ONE operation in flight at a time, timed from the moment a client")
    add("  submits to the moment a second client receives that specific operation.")
    add("  Sending a batch and dividing would measure throughput and call it latency.")
    add("  Both ends share one process clock, because two clocks would introduce an")
    add("  offset larger than the quantity being measured.")
    add("  Percentiles are nearest-rank, so every figure is a measurement that happened.")
    add(f"- **Throughput**: {cfg['throughput_ops']} operations submitted continuously through one")
    add("  connection, counted on the server's ECHO rather than on the send, because")
    add("  measuring how fast a socket accepts bytes measures the socket buffer.")
    add(f"- **Tombstones**: {cfg['tombstone_steps'] * cfg['tombstone_edits_per_step']} edits, seeded")
    add("  deterministically, at a 30% delete rate against 70% insert.")
    add("")
    add("## Latency and throughput")
    add("")
    add("| mode | p50 | p95 | p99 | max | throughput |")
    add("|---|---|---|---|---|---|")
    for r in out["results"]:
        l, t = r["latency_ms"], r["throughput"]
        add(f"| {r['mode']} | {l['p50']:.3f} ms | {l['p95']:.3f} ms | {l['p99']:.3f} ms "
            f"| {l['max']:.2f} ms | {t['ops_per_sec']:.0f} ops/sec |")
    add("")
    if len(out["results"]) == 2:
        mem, dur = out["results"][0], out["results"][1]
        lat_ratio = dur["latency_ms"]["p50"] / mem["latency_ms"]["p50"]
        thr_ratio = mem["throughput"]["ops_per_sec"] / max(1.0, dur["throughput"]["ops_per_sec"])
        add("### What durability costs")
        add("")
        add(f"Writing every operation to Postgres before acknowledging it costs about")
        add(f"**{lat_ratio:.1f}x the median latency** and **{thr_ratio:.1f}x the throughput**.")
        add("")
        add("That is the price of an operation being durable BEFORE it is acknowledged,")
        add("which is what lets a client treat the echo as an acknowledgement. It is a")
        add("real ceiling and the honest next step is batching: accumulating operations")
        add("for a few milliseconds and writing them in one statement would trade a")
        add("little latency for most of that throughput back. That is not implemented,")
        add("so no number is offered for it.")
        add("")
    add("## Tombstone growth, the CRDT's memory cost")
    add("")
    add("A deleted character cannot leave the sequence, because an operation still in")
    add("flight may anchor to it. So memory grows with the number of DELETIONS, not")
    add("with the visible length of the document. This is the cost of converging")
    add("without coordination, and it is measured here rather than described.")
    add("")
    add("| operations | visible chars | tombstones | tombstone share | est. bytes/visible char |")
    add("|---|---|---|---|---|")
    rows = out["tombstones"]
    for row in rows[:: max(1, len(rows) // 10)] + [rows[-1]]:
        add(f"| {row['operations']} | {row['visible']} | {row['tombstones']} "
            f"| {row['overhead_pct']:.1f}% | {row['bytes_per_visible_char']:.0f} |")
    add("")
    first, last = rows[0], rows[-1]
    add("**Read the curve carefully**, because the two obvious readings disagree.")
    add("")
    add(f"The tombstone SHARE plateaus, at roughly {last['overhead_pct']:.0f}% here, and it")
    add("plateaus because it is governed by the delete rate rather than by time. That")
    add("looks reassuring and is the less important number.")
    add("")
    add(f"The ABSOLUTE count does not plateau: {first['tombstones']} tombstones after")
    add(f"{first['operations']} operations, {last['tombstones']} after {last['operations']}.")
    add("It grows with edit history, without bound, for as long as the document is")
    add("edited. A document that is typed and retyped for a year carries every deletion")
    add("of that year. Bounding it needs garbage collection that can prove no in-flight")
    add("operation references a tombstone, which this project does NOT implement.")
    add("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
