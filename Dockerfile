# syntax=docker/dockerfile:1

# Single-node deployment image for the collab-editor checkpoint demo.
#
# Scope is deployment only. Nothing here adds a feature: no multi-node, no
# pub/sub, no persistence. Those are tasks 9 to 12 of 260818-collab-editor and
# they stay there.

# ---------------------------------------------------------------------------
# Stage 1 - build the TypeScript client.
#
# client/dist is gitignored and produced by tsc, so the image has to build it
# rather than copy it in. Pinned to the same major as the build machine.
# ---------------------------------------------------------------------------
FROM node:24-slim AS client-build

WORKDIR /build

# Manifest and lockfile first, so editing a .ts file reuses the install layer.
COPY client/package.json client/package-lock.json ./
RUN npm ci

COPY client/tsconfig.json ./
COPY client/src ./src
RUN npm run build

# ---------------------------------------------------------------------------
# Stage 2 - runtime.
# ---------------------------------------------------------------------------
FROM python:3.14-slim

# uv pinned to the version that wrote uv.lock, so the lockfile resolves to the
# identical graph rather than to whatever uv is newest at build time.
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /uvx /bin/

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

# Dependencies before source, so this layer survives every source-only change.
# --no-dev drops pytest, hypothesis and playwright, which have no business in a
# runtime image and pull a browser toolchain with them.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

# server/app.py resolves CLIENT_DIR as ../client relative to itself, so this
# layout is load-bearing: /app/server and /app/client must be siblings.
COPY server ./server
COPY client/index.html ./client/index.html
COPY --from=client-build /build/dist ./client/dist

# Documentation only. The actual port comes from $PORT at runtime, which the
# host assigns; 8080 is just the local default.
EXPOSE 8080

# No DATABASE_URL is set, deliberately. The editor runs entirely in memory and a
# document lives as long as the process does, which is honest for a demo. Free
# Postgres on this host expires in about a month, so provisioning one would buy
# durability that quietly disappears -- worse than never claiming it.
#
# /health knows about this mode and answers 200 "ephemeral" for it. It used to
# answer 503 "misconfigured", which reported a working node as broken.
#
# Shell form, because $PORT has to be expanded at container start: Render
# assigns the port and requires the process to bind it. `exec` keeps uvicorn as
# PID 1 so it receives SIGTERM directly and shuts down cleanly.
#
# uvicorn is invoked from the venv rather than through `uv run`, so container
# start does no dependency resolution at all.
CMD ["sh", "-c", "exec uvicorn server.app:app --host 0.0.0.0 --port \"${PORT:-8080}\" --proxy-headers --forwarded-allow-ips '*'"]
