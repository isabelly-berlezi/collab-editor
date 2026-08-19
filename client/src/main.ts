/**
 * collab-editor client entry point.
 *
 * Task 1 scaffold: proves the TypeScript toolchain compiles and the page loads.
 * The real editor — a textarea bound to the CRDT, applying local edits
 * optimistically and remote operations as they arrive without the caret
 * jumping — is task 5.
 */

const STATUS_ID = "status";

interface HealthResponse {
  status: string;
  database: boolean;
  version?: string;
  detail?: string;
}

async function checkHealth(): Promise<void> {
  const el = document.getElementById(STATUS_ID);
  if (el === null) {
    return;
  }

  try {
    const res = await fetch("/health");
    const body = (await res.json()) as HealthResponse;
    el.textContent =
      res.ok && body.database
        ? `server ok · database reachable · v${body.version ?? "?"}`
        : `server reachable · ${body.status}: ${body.detail ?? "database unreachable"}`;
    el.dataset["state"] = res.ok && body.database ? "ok" : "degraded";
  } catch (err) {
    el.textContent = `cannot reach server: ${String(err)}`;
    el.dataset["state"] = "down";
  }
}

void checkHealth();
