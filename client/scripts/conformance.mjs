/**
 * Apply a wire-encoded operation sequence to the TypeScript RGA and print the
 * resulting structure as JSON.
 *
 * Exists so a Python test can run identical input through both implementations
 * and compare. Reads {"ops": [...]} on stdin, writes {"state": [...], "text":
 * "...", "tombstones": n} on stdout.
 *
 * Deliberately goes through the real `decodeOp`, so the wire format is compared
 * across the two implementations at the same time as the CRDT is.
 */

import { RGA } from "../dist/crdt.js";
import { decodeOp } from "../dist/wire.js";

function readStdin() {
  return new Promise((resolve, reject) => {
    let buffer = "";
    process.stdin.setEncoding("utf8");
    process.stdin.on("data", (chunk) => {
      buffer += chunk;
    });
    process.stdin.on("end", () => resolve(buffer));
    process.stdin.on("error", reject);
  });
}

const input = JSON.parse(await readStdin());
const replica = new RGA(input.replica ?? "conformance");

// Two modes, because the browser uses two different code paths and comparing
// only one of them leaves the other unverified.
//
//   ops    - remote delivery: decode a wire operation and apply it. This is what
//            arrives from other people.
//   script - local editing: insert and delete by visible index, the path the
//            textarea drives on every keystroke. Its index arithmetic is in code
//            points, which is exactly where a port to JavaScript goes wrong.
for (const encoded of input.ops ?? []) {
  replica.apply(decodeOp(encoded));
}

for (const command of input.script ?? []) {
  if (command.do === "insertText") {
    replica.insertText(command.index, command.text);
  } else if (command.do === "deleteRange") {
    replica.deleteRange(command.index, command.count);
  } else {
    throw new Error(`unknown script command: ${command.do}`);
  }
}

process.stdout.write(
  JSON.stringify({
    state: replica.state(),
    text: replica.text(),
    tombstones: replica.tombstones,
    length: replica.length,
  }),
);
