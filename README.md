# collab-editor

Real-time collaborative text editor built on a sequence CRDT implemented from
scratch (an RGA, or Replicated Growable Array). Multiple people edit one document
at the same time and every client converges to identical text.

> **Status: task 1 of 17, scaffold.** This README is a stub. The full write-up
> covering why CRDT over OT and what it costs, the convergence property and how it
> is proven, transport and reconnection design, persistence and compaction, and
> the benchmark including tombstone growth, is task 14.

## Requirements

| Tool | Version |
|---|---|
| Python | 3.14 |
| [uv](https://docs.astral.sh/uv/) | 0.12+ |
| Node | 24+ |
| PostgreSQL | 16 |

## Setup

```bash
# 1. Python environment.
#    uv.lock pins the full transitive graph with hashes, so this resolves to a
#    byte-identical environment on any machine.
uv sync

# 2. Client.
cd client && npm ci && npm run build && cd ..

# 3. Database.
createdb collab_editor

# 4. Configuration. No credential lives in the repo.
cp .env.example .env
$EDITOR .env          # set DATABASE_URL
set -a && source .env && set +a
```

## Run

```bash
uv run uvicorn server.app:app --reload --port "${PORT:-8000}"
```

Then open <http://localhost:8000>.

`/health` returns 200 only when Postgres actually answers a query. It returns 503
with the underlying error when the database is unreachable.

## Test

```bash
uv run pytest -q
```

## Licence

MIT
