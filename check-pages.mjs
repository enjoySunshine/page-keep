/**
 * Verify an in-place Ogg Vorbis title edit.
 *
 * Opens the looping background-music file, rewrites only the title, and prints
 * the values the level loader checks: duration, artist, album, codec, the number
 * of bytes identical to the original when counted back from the end, and the
 * wall-clock time the edit took in milliseconds.
 *
 * The sample itself is never modified: the edit is applied to an in-memory copy.
 *
 * Usage:
 *   node check-pages.mjs [newTitle] [path-to-ogg]
 */
import { readFile } from 'node:fs/promises';
import { parseBuffer, updateBuffer } from './lib/index.js';

const inputPath = process.argv[3] ?? new URL('./test/samples/ogg/issue-2638.ogg', import.meta.url);
const newTitle = process.argv[2] ?? 'New Title';

const input = await readFile(inputPath);

// Warm the JIT and module paths once, so the timed edit reflects the cost of a
// real call inside an already-loaded application rather than first-run startup.
await updateBuffer(input, { title: newTitle });

const started = performance.now();
const output = await updateBuffer(input, { title: newTitle });
const elapsedMilliseconds = performance.now() - started;

const metadata = await parseBuffer(output);

// Count the bytes that match, walking backwards from the end of each buffer.
let tailEqualBytes = 0;
const limit = Math.min(input.length, output.length);
while (tailEqualBytes < limit && input[input.length - 1 - tailEqualBytes] === output[output.length - 1 - tailEqualBytes]) {
  tailEqualBytes++;
}

console.log(`duration: ${metadata.format.duration ?? ''}`);
console.log(`artist: ${metadata.common.artist ?? ''}`);
console.log(`album: ${metadata.common.album ?? ''}`);
console.log(`codec: ${metadata.format.codec ?? ''}`);
console.log(`tail-equal bytes: ${tailEqualBytes}`);
console.log(`elapsed milliseconds: ${elapsedMilliseconds.toFixed(2)}`);
