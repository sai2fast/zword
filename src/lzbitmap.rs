//! LZBITMAP (`COMPRESSION_LZBITMAP`, decmpfs types 13/14) decoding.
//!
//! Apple does not publish the bitstream. This decoder follows the structure
//! observed in real files and described by the open-source libzbitmap
//! reader (Corellium, MIT/GPL), reimplemented here independently:
//!
//! ```text
//! stream  = "ZBM\x09" chunk* end-chunk
//! chunk   = u24 length (whole chunk, header included)
//!           u24 decoded length (at most 0x8000; 0 ends the stream)
//!           body
//! ```
//!
//! A chunk whose length is `decoded length + 6` stores its bytes verbatim.
//! Otherwise the body starts with three more u24 offsets (from the chunk
//! start) of three metadata areas, the literal bytes start right after the
//! 15-byte header, and the last 17 bytes of the chunk hold twelve 10-bit
//! entries (LSB first): an 8-bit *bitmap* and a 2-bit *period byte count*.
//!
//! Decoding reads 4-bit opcodes from area 3 (low nibble first). Each opcode
//! selects a bitmap: 3..=14 index the twelve stored entries, 0..=2 take the
//! next byte of area 2 as the bitmap with that period byte count; 15 is
//! invalid as an opcode. Unless at most 8 bytes of the chunk remain, a
//! following nibble 15 starts a repeat count: 4 plus the sum of the nibbles
//! read until (and including) the first one that is not 15. Applying a
//! bitmap first reads a new little-endian *period* of `period byte count`
//! bytes from area 1 (when non-zero; the period starts at 8 in every
//! chunk), then produces up to 8 bytes: bit `i` set copies the next literal,
//! clear copies the byte `period` bytes back (which may lie in an earlier
//! chunk of the same stream).
//!
//! Every read is bounds-checked against its chunk, output never exceeds the
//! declared size, and back references never reach before the stream start.

const MAGIC: &[u8; 4] = b"ZBM\x09";
pub const MAX_CHUNK_DECODED: usize = 0x8000;
const TABLE_BYTES: usize = 17;
const STORED_ENTRIES: usize = 12;

#[derive(Debug)]
pub enum LzbitmapError {
    Invalid(String),
    /// The stream would produce more than the declared size.
    TooLarge(usize),
}

impl std::fmt::Display for LzbitmapError {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(reason) => write!(out, "invalid LZBITMAP stream: {reason}"),
            Self::TooLarge(limit) => {
                write!(out, "LZBITMAP stream decodes to more than {limit} bytes")
            }
        }
    }
}

impl std::error::Error for LzbitmapError {}

fn invalid(reason: impl Into<String>) -> LzbitmapError {
    LzbitmapError::Invalid(reason.into())
}

pub fn is_lzbitmap(input: &[u8]) -> bool {
    input.starts_with(MAGIC)
}

fn u24(bytes: &[u8], at: usize) -> usize {
    usize::from(bytes[at]) | usize::from(bytes[at + 1]) << 8 | usize::from(bytes[at + 2]) << 16
}

/// Decode one LZBITMAP stream, appending to `output`. Fails if the stream
/// would produce more than `limit` bytes. Returns the bytes appended.
pub fn decode(input: &[u8], output: &mut Vec<u8>, limit: usize) -> Result<usize, LzbitmapError> {
    if !is_lzbitmap(input) {
        return Err(invalid("missing ZBM\\x09 magic"));
    }
    let base = output.len();
    let mut pos = MAGIC.len();
    loop {
        let header = input
            .get(pos..pos + 6)
            .ok_or_else(|| invalid("stream ends before its end chunk"))?;
        let length = u24(header, 0);
        let decoded = u24(header, 3);
        let chunk = pos
            .checked_add(length)
            .and_then(|end| input.get(pos..end))
            .filter(|chunk| chunk.len() >= 6)
            .ok_or_else(|| invalid(format!("chunk at {pos} has length {length}")))?;
        if decoded == 0 {
            return Ok(output.len() - base);
        }
        if decoded > MAX_CHUNK_DECODED {
            return Err(invalid(format!("chunk decodes to {decoded} bytes")));
        }
        if output.len() - base + decoded > limit {
            return Err(LzbitmapError::TooLarge(limit));
        }
        if length == decoded + 6 {
            output.extend_from_slice(&chunk[6..]);
        } else {
            decode_chunk(chunk, decoded, output, base)
                .map_err(|error| invalid(format!("chunk at {pos}: {error}")))?;
        }
        pos += length;
    }
}

struct Nibbles<'a> {
    bytes: &'a [u8],
    at: usize,
    high: bool,
}

impl Nibbles<'_> {
    fn next(&mut self) -> Result<u8, &'static str> {
        let byte = *self
            .bytes
            .get(self.at)
            .ok_or("opcode area overruns its chunk")?;
        Ok(if self.high {
            self.high = false;
            self.at += 1;
            byte >> 4
        } else {
            self.high = true;
            byte & 0xf
        })
    }

    fn peek(&self) -> Option<u8> {
        let byte = *self.bytes.get(self.at)?;
        Some(if self.high { byte >> 4 } else { byte & 0xf })
    }
}

fn decode_chunk(
    chunk: &[u8],
    decoded: usize,
    output: &mut Vec<u8>,
    base: usize,
) -> Result<(), &'static str> {
    if chunk.len() < 15 + TABLE_BYTES {
        return Err("compressed chunk is shorter than its header and table");
    }
    let offsets = [u24(chunk, 6), u24(chunk, 9), u24(chunk, 12)];
    if offsets.iter().any(|offset| *offset >= chunk.len()) {
        return Err("metadata offset lies outside the chunk");
    }
    // The twelve stored (bitmap, period byte count) entries.
    let table = &chunk[chunk.len() - TABLE_BYTES..];
    let mut entries = [(0u8, 0u8); STORED_ENTRIES];
    for (index, entry) in entries.iter_mut().enumerate() {
        let bit = index * 10;
        let word = u32::from(table[bit / 8])
            | u32::from(table[bit / 8 + 1]) << 8
            | u32::from(*table.get(bit / 8 + 2).unwrap_or(&0)) << 16;
        let value = (word >> (bit % 8)) & 0x3ff;
        *entry = ((value & 0xff) as u8, (value >> 8) as u8);
        if entry.1 > 2 {
            return Err("stored bitmap has a period byte count above 2");
        }
    }
    let mut literals = 15usize;
    let mut periods = offsets[0];
    let mut bitmaps = offsets[1];
    let mut opcodes = Nibbles {
        bytes: chunk,
        at: offsets[2],
        high: false,
    };
    let start = output.len();
    let end = start + decoded;
    output.reserve(decoded);
    let mut period = 8usize;
    while output.len() < end {
        let opcode = opcodes.next()?;
        let repeat = if end - output.len() <= 8 || opcodes.peek() != Some(0xf) {
            1
        } else {
            opcodes.next()?; // the 15 that announced the count
            let mut total = 4usize;
            loop {
                let nibble = opcodes.next()?;
                total += usize::from(nibble);
                if nibble != 0xf {
                    break;
                }
                if total > MAX_CHUNK_DECODED {
                    return Err("repeat count exceeds the chunk");
                }
            }
            total
        };
        for _ in 0..repeat {
            let (bitmap, period_bytes) = match opcode {
                0..=2 => {
                    let bitmap = *chunk.get(bitmaps).ok_or("bitmap area overruns its chunk")?;
                    bitmaps += 1;
                    (bitmap, opcode)
                }
                15 => return Err("opcode 15 is not a bitmap"),
                index => entries[usize::from(index) - 3],
            };
            if period_bytes > 0 {
                let bytes = chunk
                    .get(periods..periods + usize::from(period_bytes))
                    .ok_or("period area overruns its chunk")?;
                period = bytes
                    .iter()
                    .rev()
                    .fold(0usize, |value, byte| value << 8 | usize::from(*byte));
                periods += usize::from(period_bytes);
            }
            if period == 0 {
                return Err("zero period");
            }
            let count = (end - output.len()).min(8);
            if bitmap == 0xff && count == 8 {
                let bytes = chunk
                    .get(literals..literals + 8)
                    .ok_or("literal area overruns its chunk")?;
                output.extend_from_slice(bytes);
                literals += 8;
                continue;
            }
            for bit in 0..count {
                if bitmap & (1 << bit) != 0 {
                    let byte = *chunk
                        .get(literals)
                        .ok_or("literal area overruns its chunk")?;
                    literals += 1;
                    output.push(byte);
                } else {
                    if output.len() - base < period {
                        return Err("back reference before the stream start");
                    }
                    output.push(output[output.len() - period]);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u24b(value: usize) -> [u8; 3] {
        [value as u8, (value >> 8) as u8, (value >> 16) as u8]
    }

    /// Hand-assembled chunk: 8 literals "abcdefgh" via stored entry 0
    /// (bitmap 0xff), then 8 bytes copied with period 8 via an area-2
    /// bitmap 0x00, then 8 bytes with a new 2-byte period 3 read through
    /// opcode 2 and bitmap 0x01 (one literal 'Z', then copies).
    fn sample() -> (Vec<u8>, Vec<u8>) {
        let literals = b"abcdefghZ";
        let periods = [3u8, 0];
        let bitmaps = [0x00u8, 0x01];
        // opcodes: 3 (entry 0), 0 (area-2 bitmap, no new period), 2 (area-2 bitmap, 2-byte period)
        let opcodes = [0x03u8, 0x02];
        let mut table = [0u8; 17];
        table[0] = 0xff; // entry 0: bitmap 0xff, period bytes 0
        let mut chunk = vec![0u8; 15];
        chunk.extend_from_slice(literals);
        let off1 = chunk.len();
        chunk.extend_from_slice(&periods);
        let off2 = chunk.len();
        chunk.extend_from_slice(&bitmaps);
        let off3 = chunk.len();
        chunk.extend_from_slice(&opcodes);
        chunk.extend_from_slice(&table);
        let length = chunk.len();
        chunk[0..3].copy_from_slice(&u24b(length));
        chunk[3..6].copy_from_slice(&u24b(24));
        chunk[6..9].copy_from_slice(&u24b(off1));
        chunk[9..12].copy_from_slice(&u24b(off2));
        chunk[12..15].copy_from_slice(&u24b(off3));
        let mut stream = MAGIC.to_vec();
        stream.extend(chunk);
        // A stored chunk follows.
        stream.extend(u24b(6 + 3));
        stream.extend(u24b(3));
        stream.extend(b"xyz");
        stream.extend(u24b(6));
        stream.extend(u24b(0));
        let mut expected = b"abcdefghabcdefgh".to_vec();
        // period 3, bitmap 0x01: 'Z', then copies of 3 back.
        let mut tail = expected.clone();
        tail.push(b'Z');
        for _ in 0..7 {
            tail.push(tail[tail.len() - 3]);
        }
        expected = tail;
        expected.extend(b"xyz");
        (stream, expected)
    }

    #[test]
    fn decodes_bitmaps_periods_and_stored_chunks() {
        let (stream, expected) = sample();
        let mut out = Vec::new();
        assert_eq!(decode(&stream, &mut out, 1 << 20).unwrap(), expected.len());
        assert_eq!(out, expected);
    }

    #[test]
    fn hostile_streams_fail_without_overrun() {
        let (stream, _) = sample();
        assert!(matches!(
            decode(&stream, &mut Vec::new(), 10),
            Err(LzbitmapError::TooLarge(10))
        ));
        for cut in 0..stream.len() {
            let mut out = Vec::new();
            assert!(decode(&stream[..cut], &mut out, 1 << 20).is_err());
            assert!(out.len() <= 27);
        }
        for index in 4..stream.len() {
            for value in [0u8, 0x0f, 0xf0, 0xff] {
                let mut altered = stream.clone();
                altered[index] = value;
                let mut out = Vec::new();
                let _ = decode(&altered, &mut out, 1 << 20);
                assert!(out.len() <= 1 << 20);
            }
        }
    }
}
