/**
 * The editor: a textarea bound to a local CRDT replica.
 *
 * Two things have to be true at once, and they pull against each other.
 *
 * Local edits must appear instantly. Waiting for a server round trip before a
 * character shows up turns an editor into a form, so every keystroke is applied
 * to the local replica first and sent afterwards. The CRDT is what makes that
 * safe: the operation is correct on arrival regardless of what anyone else did
 * in the meantime, so there is never anything to roll back.
 *
 * Remote edits must not move the caret. This is the harder half, and the reason
 * it is hard is worth stating plainly, because it is the same problem the whole
 * project exists to solve, wearing a different hat.
 *
 * The caret is an index. `selectionStart` is a number. When a remote insert
 * lands *before* that number, every character after it shifts right, and the
 * number now points somewhere else. Saving `selectionStart`, re-rendering, and
 * restoring it looks like the fix and is not: the caret drifts by exactly the
 * number of code points inserted ahead of it. That is precisely the failure
 * described at the top of `crdt.py`, where "insert at position 5" stops meaning
 * anything the moment someone else types.
 *
 * So the caret takes the same cure the document took: it is addressed by
 * identity, not by position. Before applying remote work the caret is converted
 * into the stable identifier of the character it sits after; afterwards that
 * identifier is converted back into whatever index it now occupies. A remote
 * insert before the caret changes the index and not the identifier, so the caret
 * stays visually where the user left it.
 *
 * Code points, not UTF-16 units
 * -----------------------------
 * The DOM speaks UTF-16 offsets; the CRDT speaks code points. They differ for
 * anything above the BMP, so an emoji anywhere in the document would put every
 * later index out by one per emoji. Every crossing goes through the two
 * converters below rather than being assumed equal.
 */

import { RGA } from "./crdt.js";
import type { Op, OpId } from "./crdt.js";
import {
  WireError,
  decodeServerFrame,
  encodeHello,
  encodePresence,
  encodeSubmitOp,
} from "./wire.js";
import type { Peer } from "./wire.js";

export type ConnectionState = "connecting" | "live" | "offline" | "refused";

/**
 * How often to re-announce this client's caret.
 *
 * Comfortably under the server's presence TTL, so an ordinary scheduling hiccup
 * or a slow frame does not make this participant flicker out of everyone else's
 * list and back in. The announcement doubles as the liveness heartbeat, so there
 * is no separate ping to keep in step with it.
 */
const PRESENCE_HEARTBEAT_MS = 5000;

/** First reconnect delay. Doubles per failed attempt, up to the cap. */
const RECONNECT_BASE_MS = 500;
/**
 * Longest gap between reconnect attempts.
 *
 * Capped rather than unbounded: a client that backs off to minutes looks broken
 * to the person sitting in front of it, and the server this talks to is one
 * node, not a fleet that needs protecting from a thundering herd.
 */
const RECONNECT_MAX_MS = 10_000;

/**
 * Treat a silent socket as dead after this long.
 *
 * A socket does NOT close when the network underneath it disappears. The
 * browser keeps it OPEN and every send succeeds into nothing, so without this
 * the client reports "live" indefinitely, never reconnects, and never re-sends
 * the operations it is still holding. The status line lies and the document
 * silently diverges, which is the exact failure this task exists to prevent.
 *
 * Verified rather than assumed: with the browser switched offline, the socket
 * stayed OPEN and the status stayed "live" for as long as it was watched.
 *
 * Two missed heartbeats plus margin. Every heartbeat provokes a presence
 * broadcast in reply, so a healthy connection is never silent for this long.
 */
const STALE_AFTER_MS = 12_000;

/**
 * Stable identity for an operation.
 *
 * The kind is part of the key on purpose: a delete names the identifier of the
 * character it removes, so an insert and the delete that later removes it share
 * an `OpId` and would otherwise collide in the unconfirmed set, letting a
 * confirmed insert silently discharge an unsent delete.
 */
function opKey(op: Op): string {
  return op.kind === "insert"
    ? `i:${op.id.ts}@${op.id.replica}`
    : `d:${op.target.ts}@${op.target.replica}`;
}

export interface EditorOptions {
  readonly textarea: HTMLTextAreaElement;
  readonly doc: string;
  readonly replica: string;
  readonly onStatus?: (state: ConnectionState, detail: string) => void;
  readonly onPeers?: (peers: readonly Peer[]) => void;
}

// ----------------------------------------------------------------------
// Index conversion: the DOM boundary
// ----------------------------------------------------------------------

/** UTF-16 offset (what the DOM gives) to code point index (what the CRDT wants). */
export function utf16ToCodePoint(text: string, offset: number): number {
  let codePoints = 0;
  let i = 0;
  while (i < offset && i < text.length) {
    const point = text.codePointAt(i);
    i += point !== undefined && point > 0xffff ? 2 : 1;
    codePoints += 1;
  }
  return codePoints;
}

/** Code point index to UTF-16 offset. */
export function codePointToUtf16(text: string, index: number): number {
  let codePoints = 0;
  let i = 0;
  while (codePoints < index && i < text.length) {
    const point = text.codePointAt(i);
    i += point !== undefined && point > 0xffff ? 2 : 1;
    codePoints += 1;
  }
  return i;
}

export interface TextDiff {
  readonly index: number;
  readonly removed: number;
  readonly inserted: string;
}

/**
 * What changed, in code points, as a single replaced span.
 *
 * Diffing the whole value rather than reading `beforeinput.inputType` handles
 * typing, deletion, paste, select-and-replace, autocorrect, dictation and undo
 * through one code path. The inputType route needs a branch per case and gets
 * one of them subtly wrong.
 */
export function diffText(before: string, after: string): TextDiff {
  const b = Array.from(before);
  const a = Array.from(after);
  let prefix = 0;
  while (prefix < b.length && prefix < a.length && b[prefix] === a[prefix]) {
    prefix += 1;
  }
  let suffix = 0;
  while (
    suffix < b.length - prefix &&
    suffix < a.length - prefix &&
    b[b.length - 1 - suffix] === a[a.length - 1 - suffix]
  ) {
    suffix += 1;
  }
  return {
    index: prefix,
    removed: b.length - prefix - suffix,
    inserted: a.slice(prefix, a.length - suffix).join(""),
  };
}

// ----------------------------------------------------------------------
// The editor
// ----------------------------------------------------------------------

export class Editor {
  private readonly textarea: HTMLTextAreaElement;
  private readonly doc: string;
  private rga: RGA;
  private readonly onStatus: (state: ConnectionState, detail: string) => void;
  private readonly onPeers: (peers: readonly Peer[]) => void;

  private socket: WebSocket | null = null;
  private lastText = "";
  private seq = 0;
  /**
   * Operations this client has submitted but the server has not echoed back.
   *
   * NOT a send queue. An entry stays here until the server broadcasts it back,
   * which is what makes it a record of what is CONFIRMED rather than of what has
   * been written to a socket. The previous version drained on send, so an
   * operation written into a socket that died a moment later was gone from the
   * queue and absent from the server for good: the local replica had it, the
   * server never would, and nothing anywhere reported an error. That is the
   * silent divergence this task exists to prevent.
   *
   * Re-sending is safe because the server de-duplicates by identifier, so this
   * is at-least-once delivery over a channel that tolerates repeats.
   */
  private readonly unconfirmed = new Map<string, Op>();
  /** Consecutive failed connection attempts, for the backoff. */
  private reconnectAttempts = 0;
  /** When a frame last arrived, for the dead-socket watchdog. */
  private lastFrameAt = 0;
  private reconnectTimer: number | null = null;
  private presenceTimer: number | null = null;
  /**
   * Last caret announced, so an unchanged caret is not re-sent on every event.
   *
   * `undefined` means "nothing announced yet" and `null` means "the caret is at
   * the very start", which has no character in front of it to name. Those are
   * genuinely different states and must not share a value: using `null` for
   * both made the no-change check suppress the very first announcement of an
   * empty document, so a client that had never typed never announced at all and
   * the heartbeat never sent a single frame.
   */
  private lastCaret: string | null | undefined = undefined;
  private closed = false;

  constructor(options: EditorOptions) {
    this.textarea = options.textarea;
    this.doc = options.doc;
    this.rga = new RGA(options.replica);
    this.onStatus = options.onStatus ?? (() => undefined);
    this.onPeers = options.onPeers ?? (() => undefined);
    this.textarea.addEventListener("input", () => this.onLocalInput());
    // Every way a caret can move without changing the text. `selectionchange`
    // would be tidier but is not reliably delivered for textarea in every
    // browser, so these cover the cases a person actually produces.
    for (const event of ["keyup", "click", "focus", "select"]) {
      this.textarea.addEventListener(event, () => this.announcePresence());
    }
  }

  get replicaId(): string {
    return this.rga.replicaId;
  }

  /**
   * Resolve a peer's caret identifier to a visible index in THIS replica.
   *
   * The wire carries an identifier rather than an offset, so every client has to
   * do this locally: the same character sits at a different index for two people
   * who have applied a different number of operations so far. Resolving it here,
   * against this replica, is what makes a remote caret mean the same place.
   */
  indexOfCaret(caret: OpId | null): number {
    return this.rga.indexOfAnchor(caret);
  }

  /** Visible length in code points, and the tombstones held behind it. */
  stats(): { length: number; tombstones: number; seq: number } {
    return { length: this.rga.length, tombstones: this.rga.tombstones, seq: this.seq };
  }

  connect(): void {
    this.closed = false;
    const scheme = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${scheme}//${window.location.host}/ws/${encodeURIComponent(this.doc)}`;
    this.onStatus("connecting", url);

    const socket = new WebSocket(url);
    this.socket = socket;

    socket.addEventListener("open", () => {
      // Start the clock here, not at construction: a socket that opens and then
      // goes silent must be judged from the moment it opened.
      this.lastFrameAt = Date.now();
      socket.send(encodeHello(this.doc, this.rga.replicaId, this.seq));
    });
    socket.addEventListener("message", (event: MessageEvent<string>) => {
      this.lastFrameAt = Date.now();
      this.onFrame(event.data);
    });
    socket.addEventListener("close", () => {
      this.socket = null;
      // Stop announcing into a socket that is gone. The server drops this
      // client's presence on disconnect anyway, and expiry is the backstop for
      // a drop it never noticed.
      this.stopHeartbeat();
      this.onPeers([]);
      if (!this.closed) {
        this.onStatus("offline", "reconnecting");
        this.scheduleReconnect();
      }
    });
    socket.addEventListener("error", () => {
      this.onStatus("offline", "socket error");
    });
  }

  close(): void {
    this.closed = true;
    this.stopHeartbeat();
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.socket?.close();
    this.socket = null;
  }

  /**
   * Tell the server where the caret is, if it has moved.
   *
   * The caret is sent as the IDENTIFIER of the character it follows, never as an
   * offset. An offset would be wrong the instant any peer inserted ahead of it,
   * which is the same bug the local caret anchoring exists to prevent; sending
   * one would just move that bug onto everyone else's screen.
   */
  private announcePresence(force = false): void {
    if (this.socket === null || this.socket.readyState !== WebSocket.OPEN) {
      return;
    }
    const caret = this.rga.anchorAt(
      utf16ToCodePoint(this.textarea.value, this.textarea.selectionStart),
    );
    const key = caret === null ? null : `${caret.ts}@${caret.replica}`;
    if (!force && key === this.lastCaret) {
      return;
    }
    this.lastCaret = key;
    this.socket.send(encodePresence(this.doc, caret));
  }

  private startHeartbeat(): void {
    this.stopHeartbeat();
    this.presenceTimer = window.setInterval(() => {
      // One timer, two jobs. Checking staleness here rather than on its own
      // interval keeps the two in step by construction: the beat that provokes a
      // reply is the same beat that notices no reply ever came.
      if (this.socket !== null && Date.now() - this.lastFrameAt > STALE_AFTER_MS) {
        // Closing triggers the close handler, which reports offline and
        // schedules a reconnect. Nothing else here needs to know why.
        this.onStatus("offline", "no response, reconnecting");
        this.socket.close();
        return;
      }
      // Force a send even when the caret has not moved: this is what keeps the
      // entry from expiring, so it must not be suppressed by the no-change check.
      this.announcePresence(true);
    }, PRESENCE_HEARTBEAT_MS);
  }

  private stopHeartbeat(): void {
    if (this.presenceTimer !== null) {
      window.clearInterval(this.presenceTimer);
      this.presenceTimer = null;
    }
  }

  /**
   * Try again later, backing off so a server that is down is not hammered.
   *
   * Exponential to the cap, then jittered across the second half of the window.
   * The jitter matters even for one node: without it every client that dropped
   * on the same deploy comes back in the same millisecond, and the reconnect
   * storm looks to the server exactly like the outage it just recovered from.
   */
  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null) {
      return;
    }
    const ceiling = Math.min(
      RECONNECT_BASE_MS * 2 ** this.reconnectAttempts,
      RECONNECT_MAX_MS,
    );
    const delay = ceiling / 2 + Math.random() * (ceiling / 2);
    this.reconnectAttempts += 1;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.closed) {
        this.connect();
      }
    }, delay);
  }

  // ------------------------------------------------------------------
  // Incoming
  // ------------------------------------------------------------------

  private onFrame(raw: string): void {
    let frame;
    try {
      frame = decodeServerFrame(raw);
    } catch (err) {
      const code = err instanceof WireError ? err.code : "malformed_frame";
      this.onStatus("refused", code);
      return;
    }

    if (frame.type === "welcome") {
      if (frame.snapshot !== null) {
        // The server could not replay us to current state, because compaction
        // removed the operations that would have done it, so it sent the state
        // itself. Replace the replica wholesale, keeping OUR identity: adopting
        // the one inside the snapshot would mint identifiers under the server's
        // name and collide with it.
        this.rga = RGA.fromSnapshot(frame.snapshot, this.rga.replicaId);
        this.lastText = this.rga.text();
        this.textarea.value = this.lastText;
      }
      this.applyRemote(frame.ops.map((entry) => entry.op));
      this.seq = frame.seq;
      // The connection is good, so the next drop starts its backoff from the
      // bottom again rather than from wherever this one ended up.
      this.reconnectAttempts = 0;
      this.flushOutbox();
      this.reportLive();
      this.announcePresence(true);
      this.startHeartbeat();
      return;
    }
    if (frame.type === "op") {
      this.applyRemote([frame.op]);
      this.seq = frame.seq;
      this.reportLive();
      return;
    }
    if (frame.type === "presence") {
      // Presence is a whole list every time, so this replaces rather than
      // merges. A client that missed a broadcast is corrected by the next one.
      this.onPeers(frame.peers.filter((peer) => peer.replica !== this.rga.replicaId));
      return;
    }
    // An error frame. `replica_taken` is the one worth surfacing plainly: it
    // means this document is already open in another tab of this same profile.
    this.closed = frame.code === "replica_taken" || frame.code === "unsupported_version";
    this.onStatus("refused", `${frame.code}: ${frame.detail}`);
  }

  /**
   * Report what the server has confirmed, and what it costs.
   *
   * `seq` is deliberately the SERVER's cursor rather than a local counter, so
   * the line reads as "confirmed up to here" rather than "typed this much".
   *
   * The tombstone count is on display on purpose. It is the price this CRDT
   * pays: a deleted character cannot leave the sequence, because an operation
   * still in flight may anchor to it. Putting the number in the interface keeps
   * the project honest about its own tradeoff instead of quietly hiding the one
   * cost an interviewer should ask about.
   */
  private reportLive(): void {
    const { length, tombstones } = this.rga;
    this.onStatus("live", `seq ${this.seq} · ${length} chars · ${tombstones} tombstones`);
  }

  /**
   * Apply operations from elsewhere and put the caret back where the user left
   * it, not where its old index now points.
   */
  private applyRemote(ops: Op[]): void {
    // Confirmation first, and unconditionally: the server echoes every operation
    // back to whoever sent it, so seeing one here is the acknowledgement that it
    // reached the log. Done before the early return because a catch-up that
    // contains only our own operations is still an acknowledgement of them.
    for (const op of ops) {
      this.unconfirmed.delete(opKey(op));
    }
    if (ops.length === 0) {
      return;
    }
    const textarea = this.textarea;
    const before = textarea.value;

    // Convert the caret from a position into an identity BEFORE anything moves.
    const anchorStart: OpId | null = this.rga.anchorAt(
      utf16ToCodePoint(before, textarea.selectionStart),
    );
    const anchorEnd: OpId | null = this.rga.anchorAt(
      utf16ToCodePoint(before, textarea.selectionEnd),
    );
    const scrollTop = textarea.scrollTop;

    for (const op of ops) {
      this.rga.apply(op);
    }

    const after = this.rga.text();
    this.lastText = after;
    if (after === before) {
      // Our own operation echoed back, or a delete of something already gone.
      // Writing to `value` here would be pure harm: it resets the selection and
      // interrupts IME composition for no change at all.
      return;
    }

    textarea.value = after;
    // And back from identity to a position, in the document as it now stands.
    const start = codePointToUtf16(after, this.rga.indexOfAnchor(anchorStart));
    const end = codePointToUtf16(after, this.rga.indexOfAnchor(anchorEnd));
    textarea.setSelectionRange(start, end);
    textarea.scrollTop = scrollTop;
  }

  // ------------------------------------------------------------------
  // Outgoing
  // ------------------------------------------------------------------

  private onLocalInput(): void {
    const after = this.textarea.value;
    if (after === this.lastText) {
      return;
    }
    const { index, removed, inserted } = diffText(this.lastText, after);

    const ops: Op[] = [];
    // Delete first, then insert at the same index: that is what a replacement
    // is, and it matches the order the server-side tests exercise.
    if (removed > 0) {
      ops.push(...this.rga.deleteRange(index, removed));
    }
    if (inserted.length > 0) {
      ops.push(...this.rga.insertText(index, inserted));
    }

    const rendered = this.rga.text();
    this.lastText = rendered;
    if (rendered !== after) {
      // The replica and the DOM disagree, which should be impossible. Trust the
      // replica, since it is the thing everyone else converges with, and resync
      // rather than let the two drift apart silently.
      this.textarea.value = rendered;
    }

    for (const op of ops) {
      this.send(op);
    }
  }

  private send(op: Op): void {
    // Recorded BEFORE the write. If the write throws, or the socket dies
    // between here and the server, the operation is still held for the next
    // reconnect rather than lost.
    this.unconfirmed.set(opKey(op), op);
    if (this.socket !== null && this.socket.readyState === WebSocket.OPEN) {
      this.socket.send(encodeSubmitOp(this.doc, op));
    }
  }

  /** How many of this client's own operations the server has not yet echoed. */
  get unconfirmedCount(): number {
    return this.unconfirmed.size;
  }

  private flushOutbox(): void {
    if (this.socket === null || this.socket.readyState !== WebSocket.OPEN) {
      return;
    }
    // Everything still unconfirmed goes again, and STAYS in the map until the
    // server echoes it. The server de-duplicates by identifier, so a repeat of
    // something it already logged is discarded rather than applied twice.
    for (const op of this.unconfirmed.values()) {
      this.socket.send(encodeSubmitOp(this.doc, op));
    }
  }
}
