/**
 * The sequence CRDT (RGA), ported to TypeScript for the browser.
 *
 * Why a second implementation exists
 * ----------------------------------
 * The editor applies local edits optimistically: a keystroke shows up
 * immediately, without waiting for a server round trip, because a 50ms pause on
 * every character is the difference between an editor and a form. That is only
 * possible if the browser holds a real replica of its own.
 *
 * So this is a deliberate second implementation of `server/crdt.py`, and the two
 * must agree exactly. If they disagree even on a tie-break, replicas diverge and
 * the failure is close to invisible: both sides render plausible text and only
 * drift apart later. `tests/test_crdt_conformance.py` runs identical operation
 * sequences through both and compares full structure, which is the only honest
 * way to hold two implementations of one convergent structure together.
 *
 * The design is documented in `server/crdt.py`; this file carries only the notes
 * specific to running it in a browser.
 *
 * Code points, not UTF-16 units
 * -----------------------------
 * The one place the port could not be literal. Python strings index by code
 * point, JavaScript strings index by UTF-16 code unit, and they disagree for
 * anything outside the Basic Multilingual Plane: `"🙂".length` is 2 in JS and 1
 * in Python. The CRDT stores exactly one code point per element, so every index
 * crossing this boundary is a code point index, and converting to and from the
 * UTF-16 offsets the DOM wants is the editor's job, not this file's.
 */

export interface OpId {
  readonly ts: number;
  readonly replica: string;
}

export interface Insert {
  readonly kind: "insert";
  readonly id: OpId;
  readonly value: string;
  readonly origin: OpId | null;
}

export interface Delete {
  readonly kind: "delete";
  readonly target: OpId;
}

export type Op = Insert | Delete;

interface Element {
  readonly id: OpId;
  readonly value: string;
  deleted: boolean;
}

/** The canonical string form of an identifier: `3@alice`. Also the wire form. */
export function opIdKey(id: OpId): string {
  return `${id.ts}@${id.replica}`;
}

export function opIdEquals(a: OpId, b: OpId): boolean {
  return a.ts === b.ts && a.replica === b.replica;
}

/**
 * Compare two strings by code point, the way Python does.
 *
 * JavaScript's `<` compares UTF-16 code units, and the two orders disagree
 * whenever an astral character meets one in U+E000..U+FFFF, because a surrogate
 * pair sorts below a high BMP character in UTF-16 and above it by code point.
 *
 * That difference would sit directly under the total order on identifiers, which
 * is the single thing convergence rests on. A replica id containing an emoji
 * would then be ordered one way by the browser and the other way by the server,
 * and the two would place a concurrent insert differently. Comparing explicitly
 * costs a few lines and removes the divergence entirely.
 */
export function compareByCodePoint(a: string, b: string): number {
  if (a === b) {
    return 0;
  }
  const left = Array.from(a);
  const right = Array.from(b);
  const shared = Math.min(left.length, right.length);
  for (let i = 0; i < shared; i += 1) {
    const x = left[i]!.codePointAt(0)!;
    const y = right[i]!.codePointAt(0)!;
    if (x !== y) {
      return x < y ? -1 : 1;
    }
  }
  if (left.length === right.length) {
    return 0;
  }
  return left.length < right.length ? -1 : 1;
}

/** Total order over identifiers: by timestamp, then by replica. */
export function compareOpIds(a: OpId, b: OpId): number {
  if (a.ts !== b.ts) {
    return a.ts < b.ts ? -1 : 1;
  }
  return compareByCodePoint(a.replica, b.replica);
}

export class RGA {
  private readonly replica: string;
  private clock = 0;
  private readonly elements: Element[] = [];
  private readonly byId = new Map<string, Element>();
  private readonly seen = new Set<string>();
  private readonly waiting = new Map<string, Insert[]>();
  private readonly pendingDeletes = new Set<string>();

  /**
   * Rebuild a replica from a server snapshot.
   *
   * `replicaId` is THIS client's identity and is not taken from the snapshot.
   * The identity in the snapshot belongs to whoever wrote it, and adopting it
   * would mean minting identifiers under someone else's name, so two replicas
   * would issue the same identifier for different characters. That is the exact
   * collision the identifier design exists to prevent.
   *
   * The Lamport clock IS adopted, deliberately: a clock has to advance past
   * every timestamp the replica has observed, and taking on the state means
   * observing all of it.
   *
   * The element order is trusted rather than recomputed. It was produced by the
   * same total order this class implements, so re-sorting would be identical
   * work for an identical answer.
   */
  static fromSnapshot(data: Record<string, unknown>, replicaId: string): RGA {
    if (data["v"] !== 1) {
      throw new Error(`unsupported snapshot version: ${String(data["v"])}`);
    }
    const rga = new RGA(replicaId);
    const clock = data["clock"];
    rga.clock = typeof clock === "number" && Number.isInteger(clock) && clock >= 0 ? clock : 0;
    const raw = data["elements"];
    if (!Array.isArray(raw)) {
      throw new Error("snapshot elements must be a list");
    }
    for (const entry of raw) {
      const item = entry as Record<string, unknown>;
      const [ts, replica] = String(item["id"]).split("@");
      const element: Element = {
        id: { ts: Number(ts), replica: replica ?? "" },
        value: String(item["c"]),
        deleted: Boolean(item["d"]),
      };
      rga.elements.push(element);
      rga.byId.set(opIdKey(element.id), element);
      rga.seen.add(opIdKey(element.id));
    }
    return rga;
  }

  constructor(replicaId: string) {
    if (replicaId.length === 0) {
      throw new Error("replicaId must be a non-empty string");
    }
    this.replica = replicaId;
  }

  get replicaId(): string {
    return this.replica;
  }

  // ------------------------------------------------------------------
  // Local edits
  // ------------------------------------------------------------------

  /** Insert one code point at a visible index and return the operation. */
  insert(index: number, value: string): Insert {
    if (Array.from(value).length !== 1) {
      throw new Error("insert() takes exactly one code point; use insertText()");
    }
    const visible = this.visible();
    if (index < 0 || index > visible.length) {
      throw new RangeError(`insert index ${index} out of range for length ${visible.length}`);
    }
    const origin = index > 0 ? visible[index - 1]!.id : null;
    const op: Insert = { kind: "insert", id: this.nextId(), value, origin };
    this.apply(op);
    return op;
  }

  /** Insert a run of code points left to right, one operation each. */
  insertText(index: number, text: string): Insert[] {
    return Array.from(text).map((char, offset) => this.insert(index + offset, char));
  }

  /** Tombstone the code point at a visible index and return the operation. */
  delete(index: number): Delete {
    const visible = this.visible();
    if (index < 0 || index >= visible.length) {
      throw new RangeError(`delete index ${index} out of range for length ${visible.length}`);
    }
    const op: Delete = { kind: "delete", target: visible[index]!.id };
    this.apply(op);
    return op;
  }

  /** Tombstone `count` code points starting at a visible index. */
  deleteRange(index: number, count: number): Delete[] {
    if (count < 0) {
      throw new Error("count must not be negative");
    }
    // Deleting repeatedly at one index works because each delete hides the
    // character there and shifts the next one into its place.
    const ops: Delete[] = [];
    for (let i = 0; i < count; i += 1) {
      ops.push(this.delete(index));
    }
    return ops;
  }

  // ------------------------------------------------------------------
  // Remote operations
  // ------------------------------------------------------------------

  /** Apply a local or remote operation. Idempotent and order-independent. */
  apply(op: Op): void {
    if (op.kind === "insert") {
      this.applyInsert(op);
    } else {
      this.applyDelete(op);
    }
  }

  private applyInsert(op: Insert): void {
    const key = opIdKey(op.id);
    if (this.seen.has(key)) {
      return; // re-delivery is normal on an unreliable link
    }
    this.observe(op.id);
    this.seen.add(key);
    if (op.origin !== null && !this.byId.has(opIdKey(op.origin))) {
      // Causally not ready: buffer rather than guess a position.
      const originKey = opIdKey(op.origin);
      const queue = this.waiting.get(originKey);
      if (queue === undefined) {
        this.waiting.set(originKey, [op]);
      } else {
        queue.push(op);
      }
      return;
    }
    this.place(op);
    this.flushWaiting(op.id);
  }

  private applyDelete(op: Delete): void {
    const key = opIdKey(op.target);
    const element = this.byId.get(key);
    if (element === undefined) {
      // The delete outran its insert. Dropping it would be a silent, permanent
      // divergence: the character would arrive moments later and never be
      // removed. Hold it instead.
      this.pendingDeletes.add(key);
      return;
    }
    element.deleted = true;
  }

  // ------------------------------------------------------------------
  // Placement
  // ------------------------------------------------------------------

  private place(op: Insert): void {
    let i = op.origin === null ? 0 : this.positionOf(op.origin) + 1;
    while (i < this.elements.length && compareOpIds(this.elements[i]!.id, op.id) > 0) {
      i += 1;
    }
    const key = opIdKey(op.id);
    const element: Element = { id: op.id, value: op.value, deleted: false };
    if (this.pendingDeletes.has(key)) {
      this.pendingDeletes.delete(key);
      element.deleted = true;
    }
    this.elements.splice(i, 0, element);
    this.byId.set(key, element);
  }

  private flushWaiting(arrived: OpId): void {
    // Iterative, not recursive: a long backwards-delivered chain must not
    // inherit the engine's stack depth.
    const ready = [arrived];
    while (ready.length > 0) {
      const origin = ready.pop()!;
      const originKey = opIdKey(origin);
      const queue = this.waiting.get(originKey);
      if (queue === undefined) {
        continue;
      }
      this.waiting.delete(originKey);
      // Sorted for determinism run to run, not for correctness: `place` decides
      // position on its own.
      queue.sort((a, b) => compareOpIds(a.id, b.id));
      for (const op of queue) {
        this.place(op);
        ready.push(op.id);
      }
    }
  }

  private positionOf(id: OpId): number {
    const key = opIdKey(id);
    for (let i = 0; i < this.elements.length; i += 1) {
      if (opIdKey(this.elements[i]!.id) === key) {
        return i;
      }
    }
    throw new Error(`origin ${key} is not present`);
  }

  // ------------------------------------------------------------------
  // Clock
  // ------------------------------------------------------------------

  private nextId(): OpId {
    this.clock += 1;
    return { ts: this.clock, replica: this.replica };
  }

  private observe(id: OpId): void {
    if (id.ts > this.clock) {
      this.clock = id.ts;
    }
  }

  // ------------------------------------------------------------------
  // Reading state
  // ------------------------------------------------------------------

  private visible(): Element[] {
    return this.elements.filter((e) => !e.deleted);
  }

  /** The document as a user sees it, tombstones omitted. */
  text(): string {
    let out = "";
    for (const element of this.elements) {
      if (!element.deleted) {
        out += element.value;
      }
    }
    return out;
  }

  /** Full structural state, tombstones included. Convergence is asserted here. */
  state(): Array<[string, string, boolean]> {
    return this.elements.map((e) => [opIdKey(e.id), e.value, e.deleted]);
  }

  /** Visible length in CODE POINTS, which is not the DOM's string length. */
  get length(): number {
    return this.visible().length;
  }

  get tombstones(): number {
    return this.elements.reduce((n, e) => n + (e.deleted ? 1 : 0), 0);
  }

  // ------------------------------------------------------------------
  // Caret anchoring
  // ------------------------------------------------------------------

  /**
   * The identifier the caret at `index` should hold on to.
   *
   * A caret position is an index, and indices shift under a concurrent edit
   * exactly the way edit positions do. That is the same failure this whole data
   * structure exists to prevent, so the caret takes the same cure: address it by
   * the identity of the character it sits after, never by a number.
   *
   * `null` means the head of the document, reusing the nullable origin that
   * inserts already have.
   */
  anchorAt(index: number): OpId | null {
    if (index <= 0) {
      return null;
    }
    const visible = this.visible();
    const clamped = Math.min(index, visible.length);
    return clamped === 0 ? null : visible[clamped - 1]!.id;
  }

  /**
   * Where an anchor now sits, as a visible index.
   *
   * Survives the anchor being deleted by someone else while the caret held it:
   * a tombstone is still in the element list, so its position is still known and
   * the caret lands where the character used to be. The tombstones the benchmark
   * reports as this CRDT's cost are what makes that recoverable.
   */
  indexOfAnchor(anchor: OpId | null): number {
    if (anchor === null) {
      return 0;
    }
    const key = opIdKey(anchor);
    let visible = 0;
    for (const element of this.elements) {
      if (opIdKey(element.id) === key) {
        return element.deleted ? visible : visible + 1;
      }
      if (!element.deleted) {
        visible += 1;
      }
    }
    return visible; // anchor never arrived; fall back to the end
  }
}
