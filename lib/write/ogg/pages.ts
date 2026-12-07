import { crc } from '../../ogg/OggCrc.js';
import { decodeAscii } from '../core/bytes.js';
import { InvalidFileError, UnsupportedFeatureError } from '../core/errors.js';
import type { ByteSource } from '../core/source.shared.js';

// Match the MP4 parser's 100,000-entry budget. This caps the pages of one stream.
export const MAX_PAGES = 100_000;
export const MAX_HEADER_PACKET = 64 * 1024 * 1024;
// Buffer output reads a source range in one piece: keep the ranges of adjacent unchanged pages bounded.
export const MAX_SOURCE_RANGE = 1024 * 1024;

/** A fragment of a header packet: one lace, positioned within a page body. */
export interface HeaderFragment {
  pageIndex: number;
  /** Start of the fragment inside the page body. */
  bodyOffset: number;
  length: number;
}

export interface WalkedPage {
  /** Byte offset of the page in the source. */
  offset: number;
  /** Total page length: 27 header bytes, segment table and body. */
  length: number;
  segmentCount: number;
  bodyLength: number;
  sequence: number;
  flags: number;
  granulePosition: bigint;
  serial: number;
  /** Laces belonging to header packets, in stream order. */
  headerFragments: HeaderFragment[];
}

export interface WalkedStream {
  pages: WalkedPage[];
  serial: number;
  opus: boolean;
  /** Number of header packets: 2 for Opus, 3 for Vorbis. */
  headerCount: number;
  /** Number of pages before the first audio page. */
  headerPageCount: number;
}

function checkPageCount(count: number): void {
  if (count >= MAX_PAGES) {
    throw new UnsupportedFeatureError('Ogg page count exceeds limit of 100000');
  }
}

interface PageHead {
  flags: number;
  isBos: boolean;
  isContinued: boolean;
  sequence: number;
  serial: number;
  granulePosition: bigint;
  segmentCount: number;
}

function readPageHead(data: Uint8Array, offset: number): PageHead {
  if (offset + 27 > data.length) {
    throw new InvalidFileError('Truncated Ogg header');
  }
  if (
    decodeAscii(data.subarray(offset, offset + 4)) !== 'OggS' ||
    data[offset + 4] !== 0 ||
    (data[offset + 5]! & ~7) !== 0
  ) {
    throw new InvalidFileError('Invalid Ogg header');
  }
  const view = new DataView(data.buffer, data.byteOffset + offset, 27);
  const flags = data[offset + 5]!;
  return {
    flags,
    isBos: Boolean(flags & 2),
    isContinued: Boolean(flags & 1),
    sequence: view.getUint32(18, true),
    serial: view.getUint32(14, true),
    granulePosition: view.getBigInt64(6, true),
    segmentCount: data[offset + 26]!
  };
}

/**
 * Walk every page of a single logical Ogg stream from an in-memory buffer.
 *
 * Only the structural framing (capture pattern, sequence numbers, segment
 * tables and continuation) is validated: checksumming every page of a large
 * stream costs more than the edit itself, so callers checksum just the pages
 * they modify. The segment table fixes each page boundary, so a corrupt page
 * cannot desynchronize the walk.
 */
export function walkOggBuffer(data: Uint8Array): WalkedStream {
  const pages: WalkedPage[] = [];
  let offset = 0;
  let serial: number | undefined;
  let expectedSequence = 0;
  let packetIndex = 0;
  let headerCount = 3;
  let opus = false;
  let continued = false;
  let audioPages = 0;
  let ended = false;
  // The identification packet determines Opus vs Vorbis and the header count.
  let identificationSeen = false;

  while (offset < data.length) {
    // Count physical pages even when their sequence numbers are invalid, so an
    // oversized stream is rejected before the sequence check below.
    checkPageCount(pages.length);
    if (ended) {
      throw new UnsupportedFeatureError('Chained or multiplexed Ogg streams are not supported');
    }
    const head = readPageHead(data, offset);
    if (serial !== undefined && head.serial !== serial) {
      throw new UnsupportedFeatureError('Multiplexed Ogg streams are not supported');
    }
    serial = head.serial;
    // The header count is unknown until the first packet is read; only enforce
    // the joining-continuation exception once the identification is known.
    const allowsJoiningContinuation = identificationSeen && packetIndex >= headerCount && audioPages === 0;
    if (
      head.sequence !== expectedSequence ||
      head.isBos !== (expectedSequence === 0) ||
      (head.isContinued !== continued && !(allowsJoiningContinuation && head.isContinued))
    ) {
      throw new InvalidFileError('Invalid Ogg page sequence or continuation');
    }
    expectedSequence++;

    const segmentTableOffset = offset + 27;
    let bodyLength = 0;
    for (let index = 0; index < head.segmentCount; index++) {
      bodyLength += data[segmentTableOffset + index]!;
    }
    const length = 27 + head.segmentCount + bodyLength;
    if (offset + length > data.length) {
      throw new InvalidFileError('Truncated Ogg page');
    }

    const walked: WalkedPage = {
      offset,
      length,
      segmentCount: head.segmentCount,
      bodyLength,
      sequence: head.sequence,
      flags: head.flags,
      granulePosition: head.granulePosition,
      serial: head.serial,
      headerFragments: []
    };

    if (packetIndex >= headerCount) {
      audioPages++;
      // Empty pages cannot complete a packet started on an earlier page.
      continued = head.segmentCount > 0 ? data[segmentTableOffset + head.segmentCount - 1] === 255 : head.isContinued;
    } else {
      let bodyOffset = 0;
      for (let index = 0; index < head.segmentCount; index++) {
        const laceLength = data[segmentTableOffset + index]!;
        walked.headerFragments.push({ pageIndex: pages.length, bodyOffset, length: laceLength });
        bodyOffset += laceLength;
        if (laceLength === 255) {
          continue;
        }
        if (packetIndex === 0) {
          const identification = decodeAscii(
            data.subarray(segmentTableOffset + head.segmentCount, segmentTableOffset + head.segmentCount + 8)
          );
          opus = identification === 'OpusHead';
          headerCount = opus ? 2 : 3;
          identificationSeen = true;
        }
        packetIndex++;
      }
      continued = head.segmentCount > 0 && data[segmentTableOffset + head.segmentCount - 1] === 255;
    }

    pages.push(walked);
    ended = Boolean(head.flags & 4);
    offset += length;
  }

  if (!ended || continued || packetIndex < headerCount) {
    throw new InvalidFileError('Incomplete Ogg stream');
  }
  if (serial === undefined) {
    throw new InvalidFileError('Invalid Ogg header');
  }

  let headerPageCount = 0;
  while (headerPageCount < pages.length && pages[headerPageCount]!.headerFragments.length > 0) {
    headerPageCount++;
  }
  return { pages, serial, opus, headerCount, headerPageCount };
}

/**
 * Sequential reader over a file-backed source that pulls large chunks.
 *
 * Reading one page per source request costs a syscall per page, which dominates
 * on streams with tens of thousands of small pages. This reader keeps a rolling
 * window so the common case serves pages straight out of the current chunk.
 */
class BufferedPageReader {
  private chunk: Uint8Array = new Uint8Array(0);
  /** File offset at which `chunk` starts. */
  private chunkStart = 0;
  /** How many bytes of `chunk` are populated. */
  private chunkLength = 0;

  public constructor(
    private readonly source: ByteSource,
    private readonly windowSize = 1024 * 1024
  ) {}

  /** Return the bytes at [offset, offset+length), reading more when needed. */
  public async read(offset: number, length: number): Promise<Uint8Array> {
    const end = offset + length;
    if (offset >= this.chunkStart && end <= this.chunkStart + this.chunkLength) {
      return this.chunk.subarray(offset - this.chunkStart, offset - this.chunkStart + length);
    }
    // A page larger than the window is read on its own and becomes the window.
    const readLength = Math.min(this.source.size - offset, Math.max(this.windowSize, length));
    this.chunk = await this.source.read(offset, readLength);
    this.chunkStart = offset;
    this.chunkLength = this.chunk.length;
    return this.chunk.subarray(0, length);
  }
}

/**
 * Read and validate every page of a file-backed Ogg stream, checksumming each page.
 *
 * File sources cannot be scanned synchronously, so this path streams the file
 * through a buffered reader and checksumms every page on the way.
 */
export async function walkOggPages(source: ByteSource): Promise<WalkedStream> {
  const pages: WalkedPage[] = [];
  const reader = new BufferedPageReader(source);
  let offset = 0;
  let serial: number | undefined;
  let expectedSequence = 0;
  let packetIndex = 0;
  let headerCount = 3;
  let opus = false;
  let continued = false;
  let audioPages = 0;
  let ended = false;
  // The identification packet determines Opus vs Vorbis and the header count.
  let identificationSeen = false;

  while (offset < source.size) {
    // Count physical pages even when their sequence numbers are invalid, so an
    // oversized stream is rejected before the sequence check below.
    checkPageCount(pages.length);
    if (ended) {
      throw new UnsupportedFeatureError('Chained or multiplexed Ogg streams are not supported');
    }
    const header = await reader.read(offset, 27);
    if (decodeAscii(header.subarray(0, 4)) !== 'OggS' || header[4] !== 0 || (header[5]! & ~7) !== 0) {
      throw new InvalidFileError('Invalid Ogg header');
    }
    const headerView = new DataView(header.buffer, header.byteOffset, header.byteLength);
    const pageSerial = headerView.getUint32(14, true);
    if (serial !== undefined && pageSerial !== serial) {
      throw new UnsupportedFeatureError('Multiplexed Ogg streams are not supported');
    }
    serial = pageSerial;
    const pageSequence = headerView.getUint32(18, true);
    const flags = header[5]!;
    const isBos = Boolean(flags & 2);
    const isContinued = Boolean(flags & 1);
    // The header count is unknown until the first packet is read; only enforce
    // the joining-continuation exception once the identification is known.
    const allowsJoiningContinuation = identificationSeen && packetIndex >= headerCount && audioPages === 0;
    if (
      pageSequence !== expectedSequence ||
      isBos !== (expectedSequence === 0) ||
      (isContinued !== continued && !(allowsJoiningContinuation && isContinued))
    ) {
      throw new InvalidFileError('Invalid Ogg page sequence or continuation');
    }
    expectedSequence++;

    const segmentCount = header[26]!;
    // Header and segment table are contiguous at the start of the page.
    const headAndLaces = await reader.read(offset, 27 + segmentCount);
    const laces = headAndLaces.subarray(27);
    let bodyLength = 0;
    for (let index = 0; index < laces.length; index++) {
      bodyLength += laces[index]!;
    }
    if (offset + 27 + segmentCount + bodyLength > source.size) {
      throw new InvalidFileError('Truncated Ogg page');
    }
    const pageLength = 27 + segmentCount + bodyLength;
    const expectedCrc = headerView.getUint32(22, true);
    // The checksum covers header (with its field zeroed), segment table and body.
    const headChecksummed = new Uint8Array(27 + segmentCount);
    headChecksummed.set(headAndLaces);
    headChecksummed.fill(0, 22, 26);
    if (bodyLength === 0) {
      if (crc(headChecksummed) !== expectedCrc) {
        throw new InvalidFileError('Invalid Ogg checksum');
      }
    } else {
      const body = await reader.read(offset + 27 + segmentCount, bodyLength);
      if (crc(body, crc(headChecksummed)) !== expectedCrc) {
        throw new InvalidFileError('Invalid Ogg checksum');
      }
    }

    const walked: WalkedPage = {
      offset,
      length: pageLength,
      segmentCount,
      bodyLength,
      sequence: pageSequence,
      flags,
      granulePosition: headerView.getBigInt64(6, true),
      serial,
      headerFragments: []
    };

    if (packetIndex >= headerCount) {
      audioPages++;
      continued = laces.length > 0 ? laces[laces.length - 1] === 255 : isContinued;
    } else {
      let bodyOffset = 0;
      for (let index = 0; index < laces.length; index++) {
        const length = laces[index]!;
        walked.headerFragments.push({ pageIndex: pages.length, bodyOffset, length });
        bodyOffset += length;
        if (length === 255) {
          continue;
        }
        if (packetIndex === 0) {
          // The identification starts the body, already buffered for the checksum.
          const identification = (await reader.read(offset + 27 + segmentCount, Math.min(length, 8))).subarray(0, 8);
          opus = decodeAscii(identification) === 'OpusHead';
          headerCount = opus ? 2 : 3;
          identificationSeen = true;
        }
        packetIndex++;
      }
      continued = laces.length > 0 && laces[laces.length - 1] === 255;
    }

    pages.push(walked);
    ended = Boolean(flags & 4);
    offset += pageLength;
  }

  if (!ended || continued || packetIndex < headerCount) {
    throw new InvalidFileError('Incomplete Ogg stream');
  }
  if (serial === undefined) {
    throw new InvalidFileError('Invalid Ogg header');
  }

  let headerPageCount = 0;
  while (headerPageCount < pages.length && pages[headerPageCount]!.headerFragments.length > 0) {
    headerPageCount++;
  }
  return { pages, serial, opus, headerCount, headerPageCount };
}

/** Assemble a header packet from the laces of its pages. */
export async function readHeaderPacket(
  source: ByteSource,
  pages: readonly WalkedPage[],
  packetFragments: readonly HeaderFragment[]
): Promise<Uint8Array> {
  const size = packetFragments.reduce((total, fragment) => total + fragment.length, 0);
  if (size > MAX_HEADER_PACKET) {
    throw new UnsupportedFeatureError('Ogg header packet exceeds 64 MiB');
  }
  const packet = new Uint8Array(size);
  let packetOffset = 0;
  for (const fragment of packetFragments) {
    const page = pages[fragment.pageIndex]!;
    const bytes = await source.read(page.offset + 27 + page.segmentCount + fragment.bodyOffset, fragment.length);
    packet.set(bytes, packetOffset);
    packetOffset += fragment.length;
  }
  return packet;
}

/**
 * Read only the leading bytes of a header packet from a file-backed source.
 * The comment vendor length and entry count live in the prefix, so an overflow
 * check can run without pulling a multi-megabyte packet into memory.
 */
export async function readHeaderPacketPrefix(
  source: ByteSource,
  pages: readonly WalkedPage[],
  packetFragments: readonly HeaderFragment[],
  maxLength: number
): Promise<Uint8Array> {
  const prefix = new Uint8Array(
    Math.min(
      maxLength,
      packetFragments.reduce((total, f) => total + f.length, 0)
    )
  );
  let packetOffset = 0;
  for (const fragment of packetFragments) {
    if (packetOffset >= prefix.length) {
      break;
    }
    const page = pages[fragment.pageIndex]!;
    const take = Math.min(fragment.length, prefix.length - packetOffset);
    const bytes = await source.read(page.offset + 27 + page.segmentCount + fragment.bodyOffset, take);
    prefix.set(bytes, packetOffset);
    packetOffset += take;
  }
  return prefix.subarray(0, packetOffset);
}

/** Assemble a header packet directly from an in-memory buffer. */
export function readHeaderPacketFromBuffer(
  data: Uint8Array,
  pages: readonly WalkedPage[],
  packetFragments: readonly HeaderFragment[]
): Uint8Array {
  const size = packetFragments.reduce((total, fragment) => total + fragment.length, 0);
  if (size > MAX_HEADER_PACKET) {
    throw new UnsupportedFeatureError('Ogg header packet exceeds 64 MiB');
  }
  const packet = new Uint8Array(size);
  let packetOffset = 0;
  for (const fragment of packetFragments) {
    const page = pages[fragment.pageIndex]!;
    const start = page.offset + 27 + page.segmentCount + fragment.bodyOffset;
    packet.set(data.subarray(start, start + fragment.length), packetOffset);
    packetOffset += fragment.length;
  }
  return packet;
}

/** Group header laces into packets, in stream order; packet 0 is the identification header. */
export function groupHeaderPackets(pages: readonly WalkedPage[]): HeaderFragment[][] {
  const packets: HeaderFragment[][] = [];
  let current: HeaderFragment[] = [];
  for (const page of pages) {
    for (const fragment of page.headerFragments) {
      current.push(fragment);
      if (fragment.length < 255) {
        packets.push(current);
        current = [];
      }
    }
  }
  return packets;
}

/** A byte position inside a header packet mapped onto its page and body. */
export interface PacketPosition {
  pageIndex: number;
  /** Offset of the byte within the page body. */
  bodyOffset: number;
}

/** Resolve an offset within an assembled header packet to a concrete page location. */
export function locatePacketPosition(fragments: readonly HeaderFragment[], packetOffset: number): PacketPosition {
  let covered = 0;
  for (const fragment of fragments) {
    if (packetOffset < covered + fragment.length) {
      return { pageIndex: fragment.pageIndex, bodyOffset: fragment.bodyOffset + (packetOffset - covered) };
    }
    covered += fragment.length;
  }
  const last = fragments[fragments.length - 1]!;
  return { pageIndex: last.pageIndex, bodyOffset: last.bodyOffset + last.length };
}
