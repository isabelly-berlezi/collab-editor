#!/usr/bin/env bash
# Regenerate BENCHMARK.md from a fresh measurement run.
#
# Fails loudly rather than reporting a stale file: a benchmark that silently
# leaves yesterday's numbers in place is worse than one that does not run.
set -euo pipefail
cd "$(dirname "$0")"

if [ -f .env ]; then
  set -a; . ./.env; set +a
fi

echo "running benchmark; this takes a couple of minutes..."
.venv/bin/python bench/benchmark.py
echo
echo "BENCHMARK.md:"
head -12 BENCHMARK.md
