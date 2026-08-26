/**
 * The wire format, browser side. Mirrors `server/wire.py`.
 *
 * The asymmetry documented there applies in reverse here. This client is
 * *tolerant* of unknown fields on frames it receives, because the server may be
 * a version ahead and adding a field must not break every open tab. It is
 * *strict* about what it sends, because the server will refuse an unknown field
 * outright.
 *
 * Identifiers travel as `3@alice`, split on the first `@` so a replica id may
 * itself contain one.
 */

import type { Delete, Insert, Op, OpId } from "./crdt.js";
import { opIdKey } from "./crdt.js";

export const PROTOCOL_VERSION = 1;
export const MAX_REPLICA_ID_LENGTH = 64;

export class WireError extends Error {
  readonly code: string;

  constructor(code: string, detail: string) {
    super(`${code}: ${detail}`);
    this.name = "WireError";
    this.code = code;
  }
}

export interface Welcome {
  readonly type: "welcome";
  readonly doc: string;
  readonly replica: string;
  readonly seq: number;
  readonly ops: Array<{ seq: number; op: Op }>;
  /**
   * The whole document state, sent instead of history.
   *
   * Present only when replaying operations cannot reach current state, which is
   * the case once compaction has deleted the operations a newcomer would need.
   */
  readonly snapshot: Record<string, unknown> | null;
}

export interface OpBroadcast {
  readonly type: "op";
  readonly doc: string;
  readonly seq: number;
  readonly op: Op;
}

export interface ErrorFrame {
  readonly type: "error";
  readonly code: string;
  readonly detail: string;
}

export interface Peer {
  readonly replica: string;
  readonly caret: OpId | null;
}

export interface PresenceBroadcast {
  readonly type: "presence";
  readonly doc: string;
  readonly peers: readonly Peer[];
}

export type ServerFrame = Welcome | OpBroadcast | ErrorFrame | PresenceBroadcast;

// ----------------------------------------------------------------------
// Encoding (what this client sends)
// ----------------------------------------------------------------------

export function encodeOp(op: Op): Record<string, unknown> {
  if (op.kind === "insert") {
    return {
      k: "ins",
      id: opIdKey(op.id),
      v: op.value,
      origin: op.origin === null ? null : opIdKey(op.origin),
    };
  }
  return { k: "del", target: opIdKey(op.target) };
}

export function encodeHello(doc: string, replica: string, since = 0): string {
  return JSON.stringify({ v: PROTOCOL_VERSION, t: "hello", doc, replica, since });
}

/**
 * Announce where this client's caret is.
 *
 * Carries no replica id. The server attributes presence to the connection it
 * arrived on, so there is no field here to put somebody else's name in.
 */
export function encodePresence(doc: string, caret: OpId | null): string {
  return JSON.stringify({
    v: PROTOCOL_VERSION,
    t: "presence",
    doc,
    caret: caret === null ? null : `${caret.ts}@${caret.replica}`,
  });
}

export function encodeSubmitOp(doc: string, op: Op): string {
  return JSON.stringify({ v: PROTOCOL_VERSION, t: "op", doc, op: encodeOp(op) });
}

// ----------------------------------------------------------------------
// Decoding (what this client receives)
// ----------------------------------------------------------------------

export function decodeOpId(raw: unknown, field: string): OpId {
  if (typeof raw !== "string") {
    throw new WireError("bad_op", `${field} must be a string like '3@alice'`);
  }
  const at = raw.indexOf("@");
  if (at < 0) {
    throw new WireError("bad_op", `${field} must be 'ts@replica', got ${raw}`);
  }
  const tsText = raw.slice(0, at);
  const replica = raw.slice(at + 1);
  // Deliberately not parseInt: parseInt("3x") is 3, which would silently accept
  // a corrupted identifier and place a character in the wrong document position.
  if (!/^[0-9]+$/.test(tsText)) {
    throw new WireError("bad_op", `${field} timestamp must be a decimal integer, got ${raw}`);
  }
  const ts = Number(tsText);
  if (ts < 1 || !Number.isSafeInteger(ts)) {
    throw new WireError("bad_op", `${field} timestamp out of range: ${tsText}`);
  }
  if (replica.length === 0 || replica.length > MAX_REPLICA_ID_LENGTH) {
    throw new WireError("bad_replica", `${field} replica has an unusable length`);
  }
  return { ts, replica };
}

export function decodeOp(raw: unknown): Op {
  if (typeof raw !== "object" || raw === null) {
    throw new WireError("bad_op", "op must be an object");
  }
  const record = raw as Record<string, unknown>;
  if (record["k"] === "ins") {
    const value = record["v"];
    if (typeof value !== "string") {
      throw new WireError("bad_op", "insert value must be a string");
    }
    // One code point, matching the structure: Array.from, not .length, because
    // an emoji is two UTF-16 units and exactly one element in the CRDT.
    if (Array.from(value).length !== 1) {
      throw new WireError("bad_op", "insert value must be exactly one code point");
    }
    const rawOrigin = record["origin"];
    const insert: Insert = {
      kind: "insert",
      id: decodeOpId(record["id"], "op.id"),
      value,
      origin: rawOrigin === null || rawOrigin === undefined ? null : decodeOpId(rawOrigin, "op.origin"),
    };
    return insert;
  }
  if (record["k"] === "del") {
    const del: Delete = { kind: "delete", target: decodeOpId(record["target"], "op.target") };
    return del;
  }
  throw new WireError("bad_op", `unknown operation kind: ${String(record["k"])}`);
}

export function decodeServerFrame(text: string): ServerFrame {
  let payload: unknown;
  try {
    payload = JSON.parse(text);
  } catch (err) {
    throw new WireError("malformed_frame", `not valid JSON: ${String(err)}`);
  }
  if (typeof payload !== "object" || payload === null || Array.isArray(payload)) {
    throw new WireError("malformed_frame", "frame must be a JSON object");
  }
  const record = payload as Record<string, unknown>;

  const version = record["v"];
  if (typeof version !== "number" || !Number.isInteger(version)) {
    throw new WireError("malformed_frame", "frame must carry an integer 'v'");
  }
  if (version !== PROTOCOL_VERSION) {
    throw new WireError(
      "unsupported_version",
      `this client speaks protocol ${PROTOCOL_VERSION}, frame declared ${version}`,
    );
  }

  const kind = record["t"];
  if (kind === "welcome") {
    const rawOps = record["ops"];
    if (!Array.isArray(rawOps)) {
      throw new WireError("malformed_frame", "welcome.ops must be a list");
    }
    const ops = rawOps.map((entry) => {
      const item = entry as Record<string, unknown>;
      return { seq: requireSeq(item), op: decodeOp(item["op"]) };
    });
    const rawSnapshot = record["snapshot"];
    return {
      type: "welcome",
      snapshot:
        rawSnapshot === null || rawSnapshot === undefined
          ? null
          : (rawSnapshot as Record<string, unknown>),
      doc: requireDoc(record),
      replica: String(record["replica"] ?? ""),
      seq: requireSeq(record),
      ops,
    };
  }
  if (kind === "op") {
    return {
      type: "op",
      doc: requireDoc(record),
      seq: requireSeq(record),
      op: decodeOp(record["op"]),
    };
  }
  if (kind === "presence") {
    const rawPeers = record["peers"];
    if (!Array.isArray(rawPeers)) {
      throw new WireError("malformed_frame", "presence.peers must be a list");
    }
    const peers: Peer[] = rawPeers.map((entry) => {
      const item = entry as Record<string, unknown>;
      const replica = item["replica"];
      if (typeof replica !== "string") {
        throw new WireError("bad_replica", "presence.peers[].replica must be a string");
      }
      const rawCaret = item["caret"];
      return {
        replica,
        caret: rawCaret === null || rawCaret === undefined
          ? null
          : decodeOpId(rawCaret, "presence.caret"),
      };
    });
    return { type: "presence", doc: requireDoc(record), peers };
  }
  if (kind === "error") {
    return {
      type: "error",
      code: String(record["code"] ?? "unknown"),
      detail: String(record["detail"] ?? ""),
    };
  }
  throw new WireError("unknown_type", `unknown frame type: ${String(kind)}`);
}

function requireDoc(record: Record<string, unknown>): string {
  const doc = record["doc"];
  if (typeof doc !== "string" || doc.length === 0) {
    throw new WireError("malformed_frame", "frame must carry a non-empty 'doc'");
  }
  return doc;
}

function requireSeq(record: Record<string, unknown>): number {
  const seq = record["seq"];
  if (typeof seq !== "number" || !Number.isInteger(seq) || seq < 0) {
    throw new WireError("malformed_frame", "frame must carry a non-negative integer 'seq'");
  }
  return seq;
}
