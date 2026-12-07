import { encodeBase64 } from '../../common/Base64.js';
import { crc } from '../../ogg/OggCrc.js';
import { concatBytes, decodeAscii } from '../core/bytes.js';
import type { WriteChunk } from '../core/chunks.js';
import { InvalidFileError, UnsupportedFeatureError } from '../core/errors.js';
import { validatePictures } from '../core/patch.js';
import type { ByteSource } from '../core/source.shared.js';
import type { TagPatch } from '../core/types.js';
import { serializePicture } from '../flac/picture.js';
import { applyVorbisPatch, TEXT_FIELDS } from '../mapping/vorbis.js';
import {
  type CommentBlockReader,
  type LocatedCommentList,
  locateCommentEntries,
  patchVorbisCommentBlock,
  readCommentCount
} from '../vorbis/binaryPatch.js';
import { parseVorbisCommentWithSuffix, serializeVorbisComment } from '../vorbis/comment.js';
import { MAX_COMMENTS } from '../vorbis/write.js';
import {
  groupHeaderPackets,
  type HeaderFragment,
  locatePacketPosition,
  MAX_SOURCE_RANGE,
  readHeaderPacket,
  readHeaderPacketFromBuffer,
  readHeaderPacketPrefix,
  type WalkedPage,
  type WalkedStream,
  walkOggBuffer,
  walkOggPages
} from './pages.js';

export interface InPlaceResult {
  chunks: WriteChunk[];
  /** True when the comment packet kept its exact length and every page kept its place. */
  inPlace: boolean;
}

/**
 * Edit Vorbis/Opus comments without repaginating the stream.
 *
 * When the serialized comments fit into the original comment packet, the
 * packet is padded back to its exact length. Segment tables, page sequence
 * numbers, granule positions and audio bytes therefore stay untouched: only
 * pages whose body actually changed are rebuilt with a fresh checksum. Edits
 * that need more bytes than the original packet return `inPlace: false` so the
 * caller can fall back to full repagination.
 */
export async function buildOggInPlaceUpdate(source: ByteSource, patch: TagPatch): Promise<InPlaceResult> {
  if (source.dataBuffer !== undefined) {
    return buildBufferUpdate(source, source.dataBuffer, patch);
  }
  const stream = await walkOggPages(source);
  return buildFileUpdate(source, stream, patch);
}

function buildBufferUpdate(source: ByteSource, data: Uint8Array, patch: TagPatch): InPlaceResult {
  const stream = walkOggBuffer(data);
  validateIdentification(data, stream);
  const packets = groupHeaderPackets(stream.pages);
  // packet 0: identification, packet 1: comments, packet 2 (Vorbis only): setup
  const commentFragments = packets[1];
  if (commentFragments === undefined) {
    throw new InvalidFileError('Missing Ogg comment packet');
  }
  const prefixLength = stream.opus ? 8 : 7;
  const packetLength = commentFragments.reduce((total, fragment) => total + fragment.length, 0);

  // The comment block is read through the packet's page fragments: a comment
  // packet can span many pages, so a single contiguous view would miss the
  // page headers between fragments.
  const packetReader = new FragmentBlockReader(data, stream.pages, commentFragments);
  // The block excludes the codec prefix (e.g. `0x03 vorbis`) but includes any suffix.
  const blockReader = packetReader.subReader(prefixLength, packetLength);

  // Validate the comment list boundaries and the Vorbis framing byte before
  // deciding how the patch is applied, so malformed headers never reach a writer.
  // Fast overflow guard: at the entry budget, a patch that adds a field without
  // removing one cannot fit. Reading the count alone avoids locating every entry.
  let located: LocatedCommentList | undefined;
  const needsRemoval = patchRemovesComment(patch);
  try {
    const count = readCommentCount(blockReader);
    if (count >= MAX_COMMENTS && !needsRemoval) {
      const quick = quickProjectCommentCount(patch);
      if (quick.addsComment && !quick.removesComment) {
        throw new InvalidFileError(`Vorbis comment count ${count + quick.added} exceeds entry limit ${MAX_COMMENTS}`);
      }
    }
    // A removal cannot be done at constant length, so the full serializer is
    // required anyway: skip the per-entry locate that would only be thrown away.
    if (!needsRemoval) {
      located = locateCommentEntries(blockReader);
    }
  } catch (error) {
    if (error instanceof InvalidFileError) {
      throw error;
    }
    // Structurally malformed comments: let the generic parser produce the error.
    return { chunks: [], inPlace: false };
  }
  if (located !== undefined) {
    validateFraming(blockReader, stream.opus, located.end);
    // Keep the exact guard for any count just under the budget that the quick check misses.
    const projection = projectCommentCount(
      located.entries.map(entry => entry.key),
      patch
    );
    if (projection.count > MAX_COMMENTS && projection.addsComment && !projection.removesComment) {
      throw new InvalidFileError(`Vorbis comment count ${projection.count} exceeds entry limit ${MAX_COMMENTS}`);
    }
  }

  // Fastest path: splice same-length text values straight into the source
  // buffer. The cover art and every other byte stay untouched and uncopied.
  const binary = located === undefined ? undefined : patchVorbisCommentBlock(blockReader, patch, located);
  if (binary !== undefined) {
    if (!binary.changed) {
      return { chunks: planUnchangedChunks(source, stream), inPlace: true };
    }
    // Rebuild only the touched pages; every other page stays a source range, so
    // the potentially multi-hundred-kilobyte file is never copied wholesale.
    const rebuiltPages = new Map<number, Uint8Array>();
    for (const edit of binary.edits) {
      // Block-relative offset back to an offset within the whole comment packet.
      const packetOffset = prefixLength + edit.valueOffset;
      const position = locatePacketPosition(commentFragments, packetOffset);
      const page = stream.pages[position.pageIndex]!;
      let pageBytes = rebuiltPages.get(position.pageIndex);
      if (pageBytes === undefined) {
        verifyPageChecksum(data, page);
        pageBytes = new Uint8Array(page.length);
        pageBytes.set(data.subarray(page.offset, page.offset + page.length));
        rebuiltPages.set(position.pageIndex, pageBytes);
      }
      pageBytes.set(edit.newValue, 27 + page.segmentCount + position.bodyOffset);
    }
    for (const pageBytes of rebuiltPages.values()) {
      refreshChecksum(pageBytes, pageBytes.length, 0);
    }
    return { chunks: planSourceChunks(source, stream, rebuiltPages), inPlace: true };
  }

  // Generic path: re-serialize the comments and pad the packet to its original length.
  const originalPacket = readHeaderPacketFromBuffer(data, stream.pages, commentFragments);
  const replacement = buildCommentPacket(stream.opus, originalPacket, patch);
  if (replacement === undefined) {
    return { chunks: [], inPlace: false };
  }

  // Copy the source once, then patch only the pages carrying changed bytes.
  const output = new Uint8Array(data.length);
  output.set(data);
  const changedPageIndexes = patchCommentPages(data, output, stream, commentFragments, replacement);
  if (changedPageIndexes.length === 0) {
    // Nothing changed at all: reference the source in bounded ranges.
    return { chunks: planUnchangedChunks(source, stream), inPlace: true };
  }
  return { chunks: planBufferChunks(source, output, stream, new Set(changedPageIndexes)), inPlace: true };
}

/**
 * Random-access reader over a header packet assembled from page fragments,
 * without copying the packet into a contiguous buffer.
 */
class FragmentBlockReader implements CommentBlockReader {
  /** Cumulative packet offset one byte past each fragment, strictly increasing. */
  private readonly ends: number[];
  private readonly totalLength: number;
  // Reads walk the packet from start to end, so cache the most recent fragment.
  private cursorIndex = 0;
  private cursorStart = 0;

  public constructor(
    private readonly data: Uint8Array,
    private readonly pages: readonly WalkedPage[],
    private readonly fragments: readonly HeaderFragment[]
  ) {
    this.ends = [];
    let packetOffset = 0;
    for (const fragment of fragments) {
      packetOffset += fragment.length;
      this.ends.push(packetOffset);
    }
    this.totalLength = packetOffset;
  }

  public get length(): number {
    return this.totalLength;
  }

  public byteAt(offset: number): number {
    return this.data[this.fileOffsetFor(offset)]!;
  }

  public uint32At(offset: number): number {
    return (
      (this.byteAt(offset) |
        (this.byteAt(offset + 1) << 8) |
        (this.byteAt(offset + 2) << 16) |
        (this.byteAt(offset + 3) << 24)) >>>
      0
    );
  }

  /** A view over the packet range [start, end), sharing the same fragment mapping. */
  public subReader(start: number, end: number): CommentBlockReader {
    const parent = this;
    return {
      get length() {
        return end - start;
      },
      byteAt(offset: number) {
        return parent.byteAt(start + offset);
      },
      uint32At(offset: number) {
        return parent.uint32At(start + offset);
      }
    };
  }

  /** Map a packet offset to a file offset; sequential access advances a cached cursor. */
  private fileOffsetFor(offset: number): number {
    let index = this.cursorIndex;
    if (offset < this.cursorStart || offset >= this.ends[index]!) {
      index = this.binarySearch(offset);
      this.cursorIndex = index;
      this.cursorStart = index === 0 ? 0 : this.ends[index - 1]!;
    }
    const fragment = this.fragments[index]!;
    const page = this.pages[fragment.pageIndex]!;
    return page.offset + 27 + page.segmentCount + fragment.bodyOffset + (offset - this.cursorStart);
  }

  private binarySearch(offset: number): number {
    let low = 0;
    let high = this.ends.length - 1;
    while (low < high) {
      const mid = (low + high) >> 1;
      if (offset < this.ends[mid]!) {
        high = mid;
      } else {
        low = mid + 1;
      }
    }
    return low;
  }
}

/** Validate the identification packet, mirroring the full repagination writer. */
function validateIdentification(data: Uint8Array, stream: WalkedStream): void {
  const packets = groupHeaderPackets(stream.pages);
  const idFragments = packets[0];
  if (idFragments === undefined) {
    throw new InvalidFileError('Missing Ogg identification packet');
  }
  const packet = readHeaderPacketFromBuffer(data, stream.pages, idFragments);
  validateIdentificationPacket(packet, stream.opus);
}

/** Validate a fully assembled identification packet for either codec. */
function validateIdentificationPacket(packet: Uint8Array, opus: boolean): void {
  if (opus) {
    if (decodeAscii(packet.subarray(0, 8)) !== 'OpusHead') {
      throw new InvalidFileError('Invalid Opus header');
    }
    if (
      packet.length < 19 ||
      packet[8]! > 15 ||
      packet[9] === 0 ||
      (packet[18] !== 0 && packet.length < 21 + packet[9]!)
    ) {
      throw new InvalidFileError('Invalid Opus identification header');
    }
    return;
  }
  if (packet[0] !== 1 || decodeAscii(packet.subarray(1, 7)) !== 'vorbis') {
    throw new UnsupportedFeatureError('Expected Ogg Vorbis or Opus headers');
  }
  if (packet.length < 30) {
    throw new InvalidFileError('Invalid Vorbis identification header');
  }
}

/** Check the Vorbis framing byte of an assembled comment packet; OpusTags has none. */
function validatePacketFraming(packet: Uint8Array, opus: boolean): void {
  if (opus) {
    return;
  }
  const parsed = parseVorbisCommentWithSuffix(packet.subarray(7));
  if (!parsed.suffix.length || !(parsed.suffix[0]! & 1)) {
    throw new InvalidFileError('Missing Vorbis comment framing bit');
  }
}

/** Whether a patch removes any existing comment field. */
function patchRemovesComment(patch: TagPatch): boolean {
  for (const mapping of TEXT_FIELDS) {
    if (patch[mapping.patch as keyof TagPatch] === null) {
      return true;
    }
  }
  if (patch.native && typeof patch.native === 'object') {
    return Object.values(patch.native).some(value => value === null);
  }
  return false;
}

/** Whether a patch sets any field that could introduce a new comment entry. */
function quickProjectCommentCount(patch: TagPatch): { added: number; addsComment: boolean; removesComment: boolean } {
  const fields = new Set<string>();
  let removes = false;
  for (const mapping of TEXT_FIELDS) {
    const value = patch[mapping.patch as keyof TagPatch];
    if (value === null) {
      removes = true;
    } else if (value !== undefined) {
      fields.add(mapping.field.toUpperCase());
    }
  }
  if (patch.native && typeof patch.native === 'object') {
    for (const [key, value] of Object.entries(patch.native)) {
      if (value === null) {
        removes = true;
      } else if (value !== undefined) {
        fields.add(key.toUpperCase());
      }
    }
  }
  return { added: fields.size, addsComment: fields.size > 0, removesComment: removes };
}

/**
 * Project the comment count after applying a text-only patch.
 * Only fields that do not already exist add an entry; removals and value edits do not.
 */
function projectCommentCount(
  existingKeys: readonly string[],
  patch: TagPatch
): { count: number; addsComment: boolean; removesComment: boolean } {
  const present = new Set(existingKeys.map(key => key.toUpperCase()));
  let added = 0;
  let removes = false;
  const remember = (field: string): void => {
    const upper = field.toUpperCase();
    if (!present.has(upper)) {
      present.add(upper);
      added++;
    }
  };
  for (const mapping of TEXT_FIELDS) {
    const value = patch[mapping.patch as keyof TagPatch];
    if (value === null) {
      removes = true;
    } else if (value !== undefined) {
      remember(mapping.field);
    }
  }
  if (patch.native && typeof patch.native === 'object') {
    for (const [key, value] of Object.entries(patch.native)) {
      if (value === null) {
        removes = true;
      } else if (value !== undefined) {
        remember(key);
      }
    }
  }
  return { count: existingKeys.length + added, addsComment: added > 0, removesComment: removes };
}

/** Check the format-specific framing immediately following the comment list. */
function validateFraming(reader: CommentBlockReader, opus: boolean, framingOffset: number): void {
  if (opus || (framingOffset < reader.length && (reader.byteAt(framingOffset)! & 1) === 1)) {
    return;
  }
  throw new InvalidFileError('Missing Vorbis comment framing bit');
}

/** Verify the stored checksum of one source page before it is modified. */
function verifyPageChecksum(data: Uint8Array, page: WalkedPage): void {
  const expected = new DataView(data.buffer, data.byteOffset + page.offset + 22, 4).getUint32(0, true);
  const copy = data.subarray(page.offset, page.offset + page.length);
  const checksummed = new Uint8Array(copy);
  checksummed.fill(0, 22, 26);
  if (crc(checksummed) !== expected) {
    throw new InvalidFileError('Invalid Ogg checksum');
  }
}

async function buildFileUpdate(source: ByteSource, stream: WalkedStream, patch: TagPatch): Promise<InPlaceResult> {
  const packets = groupHeaderPackets(stream.pages);
  const idFragments = packets[0];
  if (idFragments === undefined) {
    throw new InvalidFileError('Missing Ogg identification packet');
  }
  const identification = await readHeaderPacket(source, stream.pages, idFragments);
  validateIdentificationPacket(identification, stream.opus);
  const commentFragments = packets[1];
  if (commentFragments === undefined) {
    throw new InvalidFileError('Missing Ogg comment packet');
  }
  // Cheap overflow check from the packet prefix (vendor + count), avoiding a
  // full read of a potentially multi-megabyte comment packet on rejection.
  const prefixLengthFile = stream.opus ? 8 : 7;
  const prefix = await readHeaderPacketPrefix(source, stream.pages, commentFragments, prefixLengthFile + 32);
  if (prefix.length >= prefixLengthFile + 8) {
    const blockPrefix = prefix.subarray(prefixLengthFile);
    const vendorLength = new DataView(blockPrefix.buffer, blockPrefix.byteOffset, 4).getUint32(0, true);
    const countOffset = 4 + vendorLength;
    if (countOffset + 4 <= blockPrefix.length) {
      const count = new DataView(blockPrefix.buffer, blockPrefix.byteOffset + countOffset, 4).getUint32(0, true);
      if (count >= MAX_COMMENTS && !patchRemovesComment(patch)) {
        const quick = quickProjectCommentCount(patch);
        if (quick.addsComment && !quick.removesComment) {
          throw new InvalidFileError(`Vorbis comment count ${count + quick.added} exceeds entry limit ${MAX_COMMENTS}`);
        }
      }
    }
  }
  const originalPacket = await readHeaderPacket(source, stream.pages, commentFragments);
  validatePacketFraming(originalPacket, stream.opus);
  const existing = parseVorbisCommentWithSuffix(originalPacket.subarray(stream.opus ? 8 : 7));
  const projection = projectCommentCount(
    existing.comments.map(comment => comment.key),
    patch
  );
  if (projection.count > MAX_COMMENTS && projection.addsComment && !projection.removesComment) {
    throw new InvalidFileError(`Vorbis comment count ${projection.count} exceeds entry limit ${MAX_COMMENTS}`);
  }
  const replacement = buildCommentPacket(stream.opus, originalPacket, patch);
  if (replacement === undefined) {
    return { chunks: [], inPlace: false };
  }

  const rebuiltPages = await rebuildFilePages(source, stream, commentFragments, replacement);
  if (rebuiltPages.size === 0) {
    return { chunks: planUnchangedChunks(source, stream), inPlace: true };
  }
  return { chunks: planSourceChunks(source, stream, rebuiltPages), inPlace: true };
}

/** Serialize the patched comments and pad them back to the original packet length. */
function buildCommentPacket(opus: boolean, originalPacket: Uint8Array, patch: TagPatch): Uint8Array | undefined {
  const prefixLength = opus ? 8 : 7;
  const parsed = parseVorbisCommentWithSuffix(originalPacket.subarray(prefixLength));
  if (!opus && (!parsed.suffix.length || !(parsed.suffix[0]! & 1))) {
    throw new InvalidFileError('Missing Vorbis comment framing bit');
  }

  const pictures = validatePictures(patch.picture);
  const pictureComments =
    pictures?.map(picture => ({
      key: 'METADATA_BLOCK_PICTURE',
      value: encodeBase64(serializePicture(picture))
    })) ?? [];
  const fields = applyVorbisPatch(parsed, patch, { pictureComments });
  const comments = serializeVorbisComment(fields);

  if (prefixLength + comments.length + parsed.suffix.length === originalPacket.length) {
    return concatBytes(originalPacket.subarray(0, prefixLength), comments, parsed.suffix);
  }
  if (prefixLength + comments.length + parsed.suffix.length < originalPacket.length) {
    // Vorbis: keep the framing byte directly after the comment list and pad
    // the remainder with zeros; OpusTags permits any binary suffix.
    const paddingLength = originalPacket.length - prefixLength - comments.length - parsed.suffix.length;
    const framing = opus ? new Uint8Array(0) : parsed.suffix.subarray(0, 1);
    const rest = opus ? parsed.suffix : parsed.suffix.subarray(1);
    return concatBytes(
      originalPacket.subarray(0, prefixLength),
      comments,
      framing,
      new Uint8Array(paddingLength),
      rest
    );
  }
  return undefined;
}

/** Patch comment bytes into the output buffer and re-checksum every touched page. */
function patchCommentPages(
  input: Uint8Array,
  output: Uint8Array,
  stream: WalkedStream,
  fragments: readonly HeaderFragment[],
  packet: Uint8Array
): number[] {
  const changed = new Set<number>();
  let packetOffset = 0;
  for (const fragment of fragments) {
    const page = stream.pages[fragment.pageIndex]!;
    const pageBodyOffset = page.offset + 27 + page.segmentCount + fragment.bodyOffset;
    const replacement = packet.subarray(packetOffset, packetOffset + fragment.length);
    if (!bytesEqual(input.subarray(pageBodyOffset, pageBodyOffset + fragment.length), replacement)) {
      output.set(replacement, pageBodyOffset);
      changed.add(fragment.pageIndex);
    }
    packetOffset += fragment.length;
  }
  for (const pageIndex of changed) {
    const page = stream.pages[pageIndex]!;
    verifyPageChecksum(input, page);
    refreshChecksum(output, page.length, page.offset);
  }
  return [...changed];
}

/** Rebuild the modified pages of a file-backed source with fresh checksums. */
async function rebuildFilePages(
  source: ByteSource,
  stream: WalkedStream,
  fragments: readonly HeaderFragment[],
  packet: Uint8Array
): Promise<Map<number, Uint8Array>> {
  const rebuilt = new Map<number, Uint8Array>();
  let packetOffset = 0;
  for (const fragment of fragments) {
    const page = stream.pages[fragment.pageIndex]!;
    const replacement = packet.subarray(packetOffset, packetOffset + fragment.length);
    const current = await source.read(page.offset + 27 + page.segmentCount + fragment.bodyOffset, fragment.length);
    if (!bytesEqual(current, replacement)) {
      const pageBytes = rebuilt.get(fragment.pageIndex) ?? new Uint8Array(await source.read(page.offset, page.length));
      pageBytes.set(replacement, 27 + page.segmentCount + fragment.bodyOffset);
      rebuilt.set(fragment.pageIndex, pageBytes);
    }
    packetOffset += fragment.length;
  }
  for (const [pageIndex, pageBytes] of rebuilt) {
    const page = stream.pages[pageIndex]!;
    refreshChecksum(pageBytes, page.length, 0);
  }
  return rebuilt;
}

/** Zero the checksum field and write the CRC of one complete Ogg page. */
function refreshChecksum(pageBytes: Uint8Array, pageLength: number, offset = 0): void {
  pageBytes.fill(0, offset + 22, offset + 26);
  const view = new DataView(pageBytes.buffer, pageBytes.byteOffset + offset, 27);
  view.setUint32(22, crc(pageBytes.subarray(offset, offset + pageLength)), true);
}

function bytesEqual(left: Uint8Array, right: Uint8Array): boolean {
  if (left.length !== right.length) {
    return false;
  }
  for (let index = 0; index < left.length; index++) {
    if (left[index] !== right[index]) {
      return false;
    }
  }
  return true;
}

/** Plan the output of a buffer edit: rebuilt page bytes beside ranges of the copied buffer. */
function planBufferChunks(
  source: ByteSource,
  output: Uint8Array,
  stream: WalkedStream,
  changedPages: ReadonlySet<number>
): WriteChunk[] {
  const chunks: WriteChunk[] = [];
  const pushBufferRange = (offset: number, length: number): void => {
    if (length === 0) {
      return;
    }
    const last = chunks[chunks.length - 1];
    if (
      last !== undefined &&
      !(last instanceof Uint8Array) &&
      last.source === source &&
      last.offset + last.length === offset &&
      last.length + length <= MAX_SOURCE_RANGE
    ) {
      last.length += length;
    } else {
      chunks.push({ source, offset, length });
    }
  };

  for (let index = 0; index < stream.pages.length; index++) {
    const page = stream.pages[index]!;
    if (changedPages.has(index)) {
      chunks.push(output.subarray(page.offset, page.offset + page.length));
    } else {
      pushBufferRange(page.offset, page.length);
    }
  }
  return chunks;
}

/** Reference an unchanged stream as source ranges no larger than the read budget. */
function planUnchangedChunks(source: ByteSource, stream: WalkedStream): WriteChunk[] {
  const chunks: WriteChunk[] = [];
  for (const page of stream.pages) {
    const last = chunks[chunks.length - 1];
    if (
      last !== undefined &&
      !(last instanceof Uint8Array) &&
      last.source === source &&
      last.offset + last.length === page.offset &&
      last.length + page.length <= MAX_SOURCE_RANGE
    ) {
      last.length += page.length;
    } else {
      chunks.push({ source, offset: page.offset, length: page.length });
    }
  }
  return chunks;
}

/** Combine rebuilt pages and source ranges of untouched pages into one ordered plan. */
function planSourceChunks(
  source: ByteSource,
  stream: WalkedStream,
  rebuiltPages: ReadonlyMap<number, Uint8Array>
): WriteChunk[] {
  const chunks: WriteChunk[] = [];
  const pushSourceRange = (offset: number, length: number): void => {
    if (length === 0) {
      return;
    }
    const last = chunks[chunks.length - 1];
    if (
      last !== undefined &&
      !(last instanceof Uint8Array) &&
      last.source === source &&
      last.offset + last.length === offset &&
      last.length + length <= MAX_SOURCE_RANGE
    ) {
      last.length += length;
    } else {
      chunks.push({ source, offset, length });
    }
  };

  for (let index = 0; index < stream.pages.length; index++) {
    const page = stream.pages[index]!;
    const rebuilt = rebuiltPages.get(index);
    if (rebuilt !== undefined) {
      chunks.push(rebuilt);
    } else {
      pushSourceRange(page.offset, page.length);
    }
  }
  return chunks;
}
