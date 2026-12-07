import { textEncode } from '@borewit/text-codec';
import { decodeAscii } from '../core/bytes.js';
import type { TagPatch } from '../core/types.js';
import { TEXT_FIELDS } from '../mapping/vorbis.js';

/** Random access to the bytes of a serialized Vorbis Comment block. */
export interface CommentBlockReader {
  get length(): number;
  byteAt(offset: number): number;
  uint32At(offset: number): number;
}

/** A located Vorbis Comment entry inside the comment block. */
export interface CommentEntry {
  /** Absolute offset of the entry's 4-byte length prefix in the block. */
  offset: number;
  /** Absolute offset one byte past the entry. */
  end: number;
  key: string;
  /** Offset of the value, directly after `KEY=`. */
  valueOffset: number;
  valueLength: number;
}

export interface LocatedCommentList {
  entries: CommentEntry[];
  /** Offset directly after the last entry, where the framing byte/suffix starts. */
  end: number;
}

/** A replacement that keeps the comment block length constant. */
export interface SizedEdit {
  /** Offset of the value bytes to overwrite (the length prefix stays valid). */
  valueOffset: number;
  /** New value bytes, the same length as the original. */
  newValue: Uint8Array;
}

const COMMON_VORBIS_FIELDS = new Map<string, string>(TEXT_FIELDS.map(mapping => [mapping.patch, mapping.field]));

/**
 * Walk the counted entries without decoding or copying their values.
 * Throws only on a structurally truncated block or an entry without a separator.
 */
export function locateCommentEntries(reader: CommentBlockReader): LocatedCommentList {
  let offset = 0;
  if (offset + 4 > reader.length) {
    throw new InvalidCommentBlock('Truncated Vorbis comment vendor length');
  }
  const vendorLength = reader.uint32At(offset);
  offset += 4 + vendorLength;
  if (offset + 4 > reader.length) {
    throw new InvalidCommentBlock('Truncated Vorbis comment count');
  }
  const count = reader.uint32At(offset);
  offset += 4;

  const entries: CommentEntry[] = [];
  for (let index = 0; index < count; index++) {
    if (offset + 4 > reader.length) {
      throw new InvalidCommentBlock('Truncated Vorbis comment entry length');
    }
    const entryLength = reader.uint32At(offset);
    const entryStart = offset;
    const valueStart = offset + 4;
    const end = valueStart + entryLength;
    if (end > reader.length) {
      throw new InvalidCommentBlock('Truncated Vorbis comment entry');
    }
    const separator = findByte(reader, 0x3d, valueStart, end);
    if (separator < 0) {
      throw new InvalidCommentBlock('Vorbis comment entry missing field separator');
    }
    const keyLength = separator - valueStart;
    const keyBytes = new Uint8Array(keyLength);
    for (let cursor = 0; cursor < keyLength; cursor++) {
      keyBytes[cursor] = reader.byteAt(valueStart + cursor);
    }
    entries.push({
      offset: entryStart,
      end,
      key: decodeAscii(keyBytes),
      valueOffset: separator + 1,
      valueLength: end - separator - 1
    });
    offset = end;
  }
  return { entries, end: offset };
}

/**
 * Read only the Vorbis comment entry count without locating each entry.
 * Far cheaper than `locateCommentEntries` for the common overflow short-circuit.
 */
export function readCommentCount(reader: CommentBlockReader): number {
  if (4 > reader.length) {
    throw new InvalidCommentBlock('Truncated Vorbis comment vendor length');
  }
  const vendorLength = reader.uint32At(0);
  const countOffset = 4 + vendorLength;
  if (countOffset + 4 > reader.length) {
    throw new InvalidCommentBlock('Truncated Vorbis comment count');
  }
  return reader.uint32At(countOffset);
}

/**
 * Apply a text-only tag patch against a pre-located Vorbis Comment block.
 *
 * The whole block (including potentially hundreds of kilobytes of cover art)
 * is never copied or re-serialized: when every affected entry keeps its exact
 * encoded length, only the changed value bytes are returned for in-place
 * overwrites. Anything that would change the block's length — longer or
 * shorter values, added or removed fields, pictures or structured patches —
 * returns `undefined` so the caller uses the full repagination path.
 *
 * @returns byte ranges to overwrite, or `undefined` when the generic writer is required
 */
export function patchVorbisCommentBlock(
  reader: CommentBlockReader,
  patch: TagPatch,
  located: LocatedCommentList
): { edits: SizedEdit[]; changed: boolean } | undefined {
  const targets = collectTextTargets(patch);
  if (targets === undefined) {
    return undefined;
  }
  if (targets.size === 0) {
    return { edits: [], changed: false };
  }

  const edits: SizedEdit[] = [];
  const consumed = new Set<string>();

  for (const entry of located.entries) {
    const upperKey = entry.key.toUpperCase();
    const target = targets.get(upperKey);
    if (target === undefined) {
      continue;
    }
    consumed.add(upperKey);
    if (target === null) {
      // Removing an entry changes the block length; let the generic writer handle it.
      return undefined;
    }
    if (target.length !== 1) {
      // Repeated fields would need entries inserted or removed.
      return undefined;
    }
    const newValue = textEncode(target[0]!, 'utf-8');
    if (newValue.length !== entry.valueLength) {
      return undefined;
    }
    if (!valueEquals(reader, entry, newValue)) {
      edits.push({ valueOffset: entry.valueOffset, newValue });
    }
  }

  // Any target without a matching entry would have to be added, changing the length.
  for (const key of targets.keys()) {
    if (!consumed.has(key)) {
      return undefined;
    }
  }
  return { edits, changed: edits.length > 0 };
}

function valueEquals(reader: CommentBlockReader, entry: CommentEntry, newValue: Uint8Array): boolean {
  for (let index = 0; index < entry.valueLength; index++) {
    if (reader.byteAt(entry.valueOffset + index) !== newValue[index]) {
      return false;
    }
  }
  return true;
}

/**
 * Resolve the patch to upper-cased Vorbis field names with plain string values.
 * Returns `undefined` for patches the binary editor cannot represent at constant length.
 */
function collectTextTargets(patch: TagPatch): Map<string, string[] | null> | undefined {
  // Any field the constant-length editor does not model (numbers, pairs, lyrics,
  // pictures, chapters, ...) must fall through to the full serializer. Ignoring
  // such a key here would silently drop the edit, so reject the whole patch.
  const handledKeys = new Set<string>([...COMMON_VORBIS_FIELDS.keys(), 'native', 'picture', 'comments']);
  for (const key of Object.keys(patch)) {
    if (!handledKeys.has(key)) {
      return undefined;
    }
  }
  const targets = new Map<string, string[] | null>();
  for (const [patchKey, field] of COMMON_VORBIS_FIELDS) {
    const value = patch[patchKey as keyof TagPatch];
    if (value === undefined) {
      continue;
    }
    if (value === null) {
      targets.set(field, null);
      continue;
    }
    if (typeof value === 'string') {
      targets.set(field, [value]);
      continue;
    }
    if (Array.isArray(value) && value.every(item => typeof item === 'string')) {
      targets.set(field, [...value]);
      continue;
    }
    return undefined;
  }
  if (patch.native !== undefined && patch.native !== null) {
    for (const [key, value] of Object.entries(patch.native)) {
      if (value === null) {
        targets.set(key.toUpperCase(), null);
        continue;
      }
      if (typeof value === 'string') {
        targets.set(key.toUpperCase(), [value]);
        continue;
      }
      if (Array.isArray(value) && value.every(item => typeof item === 'string')) {
        targets.set(key.toUpperCase(), [...value]);
        continue;
      }
      return undefined;
    }
  }
  if (patch.picture !== undefined || patch.comments !== undefined) {
    return undefined;
  }
  return targets;
}

function findByte(reader: CommentBlockReader, byte: number, start: number, end: number): number {
  for (let index = start; index < end; index++) {
    if (reader.byteAt(index) === byte) {
      return index;
    }
  }
  return -1;
}

/** Internal signal for a block the structural parser cannot read. */
class InvalidCommentBlock extends Error {
  public constructor(message: string) {
    super(message);
    this.name = 'InvalidCommentBlock';
  }
}
