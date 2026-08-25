/**
 * collab-editor client entry point.
 *
 * Reads the document id from the query string, resolves a stable replica id, and
 * binds the textarea to a local CRDT replica over a websocket.
 */

import { Editor } from "./editor.js";
import type { ConnectionState } from "./editor.js";

const DEFAULT_DOC = "demo";

/**
 * A replica id that survives a reload.
 *
 * It has to be stable, because it is what the server uses to recognise a
 * returning client, and it is half of every identifier this replica has ever
 * minted. A fresh id on every reload would work but would inflate the identifier
 * space for no reason and make a reconnect indistinguishable from a new person.
 *
 * It is stored per document and per browser profile. Two tabs in one profile
 * therefore resolve to the SAME id, and the server refuses the second with
 * `replica_taken` rather than letting two connections mint colliding identifiers
 * and silently lose a keystroke. Two people on two machines, or two browser
 * contexts, each get their own storage and their own id.
 */
function resolveReplicaId(doc: string): string {
  const key = `collab-editor:replica:${doc}`;
  try {
    const existing = window.localStorage.getItem(key);
    if (existing !== null && existing.length > 0) {
      return existing;
    }
    const minted = mintId();
    window.localStorage.setItem(key, minted);
    return minted;
  } catch {
    // Private mode, or storage disabled. Still usable, just not recognisable
    // across a reload.
    return mintId();
  }
}

function mintId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  // randomUUID needs a secure context. Fall back to something short and
  // collision-resistant enough for a demo, well inside the 64 character bound.
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

function resolveDoc(): string {
  const fromQuery = new URLSearchParams(window.location.search).get("doc");
  return fromQuery !== null && fromQuery.length > 0 ? fromQuery : DEFAULT_DOC;
}

function main(): void {
  const textarea = document.getElementById("editor");
  const status = document.getElementById("status");
  if (!(textarea instanceof HTMLTextAreaElement)) {
    return;
  }

  const doc = resolveDoc();
  const replica = resolveReplicaId(doc);

  const docLabel = document.getElementById("doc-label");
  if (docLabel !== null) {
    docLabel.textContent = doc;
  }

  const editor = new Editor({
    textarea,
    doc,
    replica,
    onStatus: (state: ConnectionState, detail: string) => {
      if (status === null) {
        return;
      }
      status.dataset["state"] = state;
      status.textContent = state === "live" ? `live · ${detail}` : `${state} · ${detail}`;
    },
  });

  editor.connect();
  window.addEventListener("beforeunload", () => editor.close());
}

main();
