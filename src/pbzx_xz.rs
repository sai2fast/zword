//! Bounded single-stream `.xz` decoder (LZMA2 filter only) for pbzx chunks.
//!
//! Implements the container from the public `.xz` file format specification
//! (stream header and footer, block headers, index) and the LZMA2 / LZMA
//! decoding algorithm described by the LZMA SDK specification
//! (`lzma-specification.txt`). Branch/call/jump filters are reported as
//! unsupported. Integrity checks CRC32, CRC64 and SHA-256 are verified.

use std::fmt;

use sha2::{Digest, Sha256};

const MAGIC: &[u8; 6] = b"\xfd7zXZ\0";
const FOOTER_MAGIC: &[u8; 2] = b"YZ";
const LZMA2_FILTER: u64 = 0x21;
const MAX_DICTIONARY: u64 = 1 << 30;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XzError {
    Invalid(&'static str),
    Unsupported(String),
    Limit(usize),
    CheckMismatch(&'static str),
}

impl fmt::Display for XzError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => write!(out, "invalid xz stream: {reason}"),
            Self::Unsupported(reason) => write!(out, "unsupported xz stream: {reason}"),
            Self::Limit(limit) => write!(out, "xz output exceeds the {limit}-byte limit"),
            Self::CheckMismatch(kind) => write!(out, "xz {kind} integrity check mismatch"),
        }
    }
}

impl std::error::Error for XzError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XzDecoded {
    pub consumed: usize,
    pub check: &'static str,
    pub blocks: usize,
}

fn invalid(reason: &'static str) -> XzError {
    XzError::Invalid(reason)
}

pub fn is_xz(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = flate2::Crc::new();
    crc.update(bytes);
    crc.sum()
}

fn crc64(bytes: &[u8]) -> u64 {
    const POLY: u64 = 0xc96c_5795_d787_0f42;
    static TABLE: std::sync::OnceLock<[u64; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = [0u64; 256];
        for (index, slot) in table.iter_mut().enumerate() {
            let mut value = index as u64;
            for _ in 0..8 {
                value = if value & 1 != 0 {
                    (value >> 1) ^ POLY
                } else {
                    value >> 1
                };
            }
            *slot = value;
        }
        table
    });
    let mut crc = !0u64;
    for byte in bytes {
        crc = table[((crc ^ u64::from(*byte)) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

fn varint(input: &[u8], pos: &mut usize) -> Result<u64, XzError> {
    let mut value = 0u64;
    for shift in 0..9 {
        let byte = *input
            .get(*pos)
            .ok_or(invalid("truncated variable-length integer"))?;
        *pos += 1;
        value |= u64::from(byte & 0x7f) << (shift * 7);
        if byte & 0x80 == 0 {
            if byte == 0 && shift > 0 {
                return Err(invalid("non-minimal variable-length integer"));
            }
            return Ok(value);
        }
    }
    Err(invalid("variable-length integer is too long"))
}

fn check_size(check: u8) -> usize {
    match check {
        0 => 0,
        1..=3 => 4,
        4..=6 => 8,
        7..=9 => 16,
        10..=12 => 32,
        _ => 64,
    }
}

/// Decode one `.xz` stream (with optional trailing stream padding) into `output`.
pub fn decode(input: &[u8], output: &mut Vec<u8>, limit: usize) -> Result<XzDecoded, XzError> {
    if input.len() < 24 || !is_xz(input) {
        return Err(invalid("missing xz stream header"));
    }
    let flags = &input[6..8];
    if flags[0] != 0 || flags[1] & 0xf0 != 0 {
        return Err(XzError::Unsupported("reserved stream flags are set".into()));
    }
    if crc32(flags) != u32::from_le_bytes(input[8..12].try_into().unwrap()) {
        return Err(XzError::CheckMismatch("stream header CRC32"));
    }
    let check = flags[1] & 0x0f;
    let check_name = match check {
        0 => "none",
        1 => "crc32",
        4 => "crc64",
        10 => "sha256",
        _ => return Err(XzError::Unsupported(format!("check type {check}"))),
    };
    let mut pos = 12;
    let mut records = Vec::new();
    loop {
        let size_byte = *input.get(pos).ok_or(invalid("truncated block header"))?;
        if size_byte == 0 {
            break;
        }
        let header_len = (usize::from(size_byte) + 1) * 4;
        let header = input
            .get(pos..pos + header_len)
            .ok_or(invalid("truncated block header"))?;
        let stored_crc = u32::from_le_bytes(header[header_len - 4..].try_into().unwrap());
        if crc32(&header[..header_len - 4]) != stored_crc {
            return Err(XzError::CheckMismatch("block header CRC32"));
        }
        let block_flags = header[1];
        if block_flags & 0x3c != 0 {
            return Err(XzError::Unsupported("reserved block flags are set".into()));
        }
        let filters = usize::from(block_flags & 3) + 1;
        let mut cursor = 2;
        let body = &header[..header_len - 4];
        let compressed_size = if block_flags & 0x40 != 0 {
            Some(varint(body, &mut cursor)?)
        } else {
            None
        };
        let uncompressed_size = if block_flags & 0x80 != 0 {
            Some(varint(body, &mut cursor)?)
        } else {
            None
        };
        let mut dictionary = None;
        for index in 0..filters {
            let id = varint(body, &mut cursor)?;
            let props = varint(body, &mut cursor)? as usize;
            let bytes = body
                .get(cursor..cursor + props)
                .ok_or(invalid("truncated filter properties"))?;
            cursor += props;
            if id != LZMA2_FILTER || index + 1 != filters {
                return Err(XzError::Unsupported(format!(
                    "filter {id:#x} (only a single LZMA2 filter is supported)"
                )));
            }
            if props != 1 || bytes[0] > 40 {
                return Err(invalid("invalid LZMA2 dictionary property"));
            }
            let bits = u32::from(bytes[0]);
            let size = if bits == 40 {
                u64::from(u32::MAX)
            } else {
                (2 | u64::from(bits & 1)) << (bits / 2 + 11)
            };
            dictionary = Some(size);
        }
        if body[cursor..].iter().any(|byte| *byte != 0) {
            return Err(invalid("nonzero block header padding"));
        }
        let dictionary = dictionary.ok_or(invalid("block lacks a filter"))?;
        if dictionary > MAX_DICTIONARY {
            return Err(XzError::Unsupported("dictionary exceeds 1 GiB".into()));
        }
        pos += header_len;
        let start = output.len();
        let consumed = lzma2(&input[pos..], output, limit)?;
        if compressed_size.is_some_and(|size| size != consumed as u64)
            || uncompressed_size.is_some_and(|size| size != (output.len() - start) as u64)
        {
            return Err(invalid("block sizes disagree with its header"));
        }
        let unpadded = header_len + consumed + check_size(check);
        pos += consumed;
        while pos % 4 != 0 {
            if input.get(pos) != Some(&0) {
                return Err(invalid("nonzero block padding"));
            }
            pos += 1;
        }
        let size = check_size(check);
        let stored = input
            .get(pos..pos + size)
            .ok_or(invalid("truncated check"))?;
        let data = &output[start..];
        let ok = match check {
            0 => true,
            1 => crc32(data).to_le_bytes() == stored,
            4 => crc64(data).to_le_bytes() == stored,
            _ => Sha256::digest(data).as_slice() == stored,
        };
        if !ok {
            return Err(XzError::CheckMismatch(check_name));
        }
        pos += size;
        records.push((unpadded as u64, (output.len() - start) as u64));
    }
    // Index: indicator, record count, records, padding, CRC32.
    let index_start = pos;
    pos += 1;
    let count = varint(input, &mut pos)?;
    if count != records.len() as u64 {
        return Err(invalid("index record count disagrees with the blocks"));
    }
    for (unpadded, uncompressed) in &records {
        if varint(input, &mut pos)? != *unpadded || varint(input, &mut pos)? != *uncompressed {
            return Err(invalid("index record disagrees with its block"));
        }
    }
    while (pos - index_start) % 4 != 0 {
        if input.get(pos) != Some(&0) {
            return Err(invalid("nonzero index padding"));
        }
        pos += 1;
    }
    let crc = input.get(pos..pos + 4).ok_or(invalid("truncated index"))?;
    if crc32(&input[index_start..pos]).to_le_bytes() != crc {
        return Err(XzError::CheckMismatch("index CRC32"));
    }
    pos += 4;
    let footer = input
        .get(pos..pos + 12)
        .ok_or(invalid("truncated stream footer"))?;
    if &footer[10..12] != FOOTER_MAGIC
        || footer[8..10] != input[6..8]
        || crc32(&footer[4..10]).to_le_bytes() != footer[..4]
        || (u64::from(u32::from_le_bytes(footer[4..8].try_into().unwrap())) + 1) * 4
            != (pos - index_start) as u64
    {
        return Err(invalid("stream footer disagrees with the header or index"));
    }
    pos += 12;
    while pos < input.len() && input[pos..].len() >= 4 && input[pos..pos + 4] == [0; 4] {
        pos += 4;
    }
    Ok(XzDecoded {
        consumed: pos,
        check: check_name,
        blocks: records.len(),
    })
}

/// Decode an LZMA2 chunk sequence, returning the bytes consumed through the end marker.
fn lzma2(input: &[u8], output: &mut Vec<u8>, limit: usize) -> Result<usize, XzError> {
    let mut pos = 0;
    let mut decoder: Option<LzmaDecoder> = None;
    let mut dict_start = output.len();
    let mut need_dict_reset = true;
    let mut need_props = true;
    loop {
        let control = *input.get(pos).ok_or(invalid("truncated LZMA2 chunk"))?;
        pos += 1;
        if control == 0 {
            return Ok(pos);
        }
        if control == 1 || control == 2 {
            if control == 1 {
                dict_start = output.len();
                need_dict_reset = false;
            } else if need_dict_reset {
                return Err(invalid("LZMA2 stream lacks an initial dictionary reset"));
            }
            let size = input
                .get(pos..pos + 2)
                .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])) + 1)
                .ok_or(invalid("truncated LZMA2 chunk"))?;
            pos += 2;
            let data = input
                .get(pos..pos + size)
                .ok_or(invalid("truncated LZMA2 uncompressed chunk"))?;
            if output.len() + size > limit {
                return Err(XzError::Limit(limit));
            }
            output.extend_from_slice(data);
            pos += size;
            continue;
        }
        if control < 0x80 {
            return Err(invalid("invalid LZMA2 control byte"));
        }
        let header = input
            .get(pos..pos + 4)
            .ok_or(invalid("truncated LZMA2 chunk header"))?;
        let unpacked = ((usize::from(control & 0x1f) << 16)
            | usize::from(u16::from_be_bytes([header[0], header[1]])))
            + 1;
        let packed = usize::from(u16::from_be_bytes([header[2], header[3]])) + 1;
        pos += 4;
        let reset = (control >> 5) & 3;
        if reset == 3 {
            dict_start = output.len();
            need_dict_reset = false;
        } else if need_dict_reset {
            return Err(invalid("LZMA2 stream lacks an initial dictionary reset"));
        }
        if reset >= 2 {
            let props = *input
                .get(pos)
                .ok_or(invalid("truncated LZMA2 properties"))?;
            pos += 1;
            if props >= 9 * 5 * 5 {
                return Err(invalid("invalid LZMA properties"));
            }
            let lc = u32::from(props % 9);
            let lp = u32::from((props / 9) % 5);
            let pb = u32::from(props / 45);
            if lc + lp > 4 {
                return Err(invalid("LZMA2 requires lc + lp <= 4"));
            }
            decoder = Some(LzmaDecoder::new(lc, lp, pb));
            need_props = false;
        } else if need_props {
            return Err(invalid("LZMA2 chunk lacks properties"));
        } else if reset == 1 {
            let state = decoder
                .as_mut()
                .ok_or(invalid("LZMA2 state reset without properties"))?;
            state.reset();
        }
        let decoder = decoder
            .as_mut()
            .ok_or(invalid("LZMA2 chunk lacks properties"))?;
        let packed_bytes = input
            .get(pos..pos + packed)
            .ok_or(invalid("truncated LZMA2 compressed chunk"))?;
        if output.len() + unpacked > limit {
            return Err(XzError::Limit(limit));
        }
        decoder.decode_chunk(packed_bytes, output, dict_start, unpacked)?;
        pos += packed;
    }
}

/// Decode LZMA data without any header, whose parameters and unpacked length
/// another format has written down. Bytes behind the data are not looked at.
pub(crate) fn raw_lzma(
    lc: u32,
    lp: u32,
    pb: u32,
    packed: &[u8],
    unpacked: usize,
) -> Result<Vec<u8>, XzError> {
    if lc > 8 || lp > 4 || pb > 4 {
        return Err(invalid("invalid LZMA properties"));
    }
    let mut output = Vec::new();
    LzmaDecoder::new(lc, lp, pb).decode_chunk(packed, &mut output, 0, unpacked)?;
    Ok(output)
}

const NUM_STATES: usize = 12;
const POS_STATES_MAX: usize = 16;
const PROB_INIT: u16 = 1024;

struct RangeDecoder<'a> {
    input: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> RangeDecoder<'a> {
    fn new(input: &'a [u8]) -> Result<Self, XzError> {
        if input.len() < 5 || input[0] != 0 {
            return Err(invalid("invalid LZMA range coder initialization"));
        }
        Ok(Self {
            input,
            pos: 5,
            range: u32::MAX,
            code: u32::from_be_bytes(input[1..5].try_into().unwrap()),
        })
    }

    #[inline]
    fn normalize(&mut self) -> Result<(), XzError> {
        if self.range < (1 << 24) {
            let byte = *self
                .input
                .get(self.pos)
                .ok_or(invalid("LZMA chunk ended inside the range coder"))?;
            self.pos += 1;
            self.range <<= 8;
            self.code = (self.code << 8) | u32::from(byte);
        }
        Ok(())
    }

    #[inline]
    fn bit(&mut self, prob: &mut u16) -> Result<u32, XzError> {
        let bound = (self.range >> 11) * u32::from(*prob);
        let bit = if self.code < bound {
            self.range = bound;
            *prob += (2048 - *prob) >> 5;
            0
        } else {
            self.range -= bound;
            self.code -= bound;
            *prob -= *prob >> 5;
            1
        };
        self.normalize()?;
        Ok(bit)
    }

    fn direct(&mut self, count: u32) -> Result<u32, XzError> {
        let mut result = 0u32;
        for _ in 0..count {
            self.range >>= 1;
            let bit = u32::from(self.code >= self.range);
            if bit == 1 {
                self.code -= self.range;
            }
            result = (result << 1) | bit;
            self.normalize()?;
        }
        Ok(result)
    }

    fn tree(&mut self, probs: &mut [u16], bits: u32) -> Result<u32, XzError> {
        let mut m = 1usize;
        for _ in 0..bits {
            m = (m << 1) | self.bit(&mut probs[m])? as usize;
        }
        Ok(m as u32 - (1 << bits))
    }

    fn reverse(&mut self, probs: &mut [u16], bits: u32) -> Result<u32, XzError> {
        let mut m = 1usize;
        let mut symbol = 0u32;
        for index in 0..bits {
            let bit = self.bit(&mut probs[m])?;
            m = (m << 1) | bit as usize;
            symbol |= bit << index;
        }
        Ok(symbol)
    }
}

#[derive(Clone)]
struct LengthDecoder {
    choice: u16,
    choice2: u16,
    low: [[u16; 8]; POS_STATES_MAX],
    mid: [[u16; 8]; POS_STATES_MAX],
    high: [u16; 256],
}

impl LengthDecoder {
    fn new() -> Self {
        Self {
            choice: PROB_INIT,
            choice2: PROB_INIT,
            low: [[PROB_INIT; 8]; POS_STATES_MAX],
            mid: [[PROB_INIT; 8]; POS_STATES_MAX],
            high: [PROB_INIT; 256],
        }
    }

    fn decode(&mut self, rc: &mut RangeDecoder<'_>, pos_state: usize) -> Result<u32, XzError> {
        if rc.bit(&mut self.choice)? == 0 {
            return rc.tree(&mut self.low[pos_state], 3);
        }
        if rc.bit(&mut self.choice2)? == 0 {
            return Ok(8 + rc.tree(&mut self.mid[pos_state], 3)?);
        }
        Ok(16 + rc.tree(&mut self.high, 8)?)
    }
}

struct LzmaDecoder {
    lc: u32,
    lp: u32,
    pb: u32,
    literal: Vec<u16>,
    is_match: [u16; NUM_STATES * POS_STATES_MAX],
    is_rep: [u16; NUM_STATES],
    is_rep_g0: [u16; NUM_STATES],
    is_rep_g1: [u16; NUM_STATES],
    is_rep_g2: [u16; NUM_STATES],
    is_rep0_long: [u16; NUM_STATES * POS_STATES_MAX],
    pos_slot: [[u16; 64]; 4],
    pos_special: [u16; 115],
    align: [u16; 16],
    length: LengthDecoder,
    rep_length: LengthDecoder,
    state: usize,
    reps: [u32; 4],
}

impl LzmaDecoder {
    fn new(lc: u32, lp: u32, pb: u32) -> Self {
        let mut decoder = Self {
            lc,
            lp,
            pb,
            literal: vec![PROB_INIT; 0x300 << (lc + lp)],
            is_match: [PROB_INIT; NUM_STATES * POS_STATES_MAX],
            is_rep: [PROB_INIT; NUM_STATES],
            is_rep_g0: [PROB_INIT; NUM_STATES],
            is_rep_g1: [PROB_INIT; NUM_STATES],
            is_rep_g2: [PROB_INIT; NUM_STATES],
            is_rep0_long: [PROB_INIT; NUM_STATES * POS_STATES_MAX],
            pos_slot: [[PROB_INIT; 64]; 4],
            pos_special: [PROB_INIT; 115],
            align: [PROB_INIT; 16],
            length: LengthDecoder::new(),
            rep_length: LengthDecoder::new(),
            state: 0,
            reps: [0; 4],
        };
        decoder.reset();
        decoder
    }

    fn reset(&mut self) {
        self.literal.fill(PROB_INIT);
        self.is_match.fill(PROB_INIT);
        self.is_rep.fill(PROB_INIT);
        self.is_rep_g0.fill(PROB_INIT);
        self.is_rep_g1.fill(PROB_INIT);
        self.is_rep_g2.fill(PROB_INIT);
        self.is_rep0_long.fill(PROB_INIT);
        for slot in &mut self.pos_slot {
            slot.fill(PROB_INIT);
        }
        self.pos_special.fill(PROB_INIT);
        self.align.fill(PROB_INIT);
        self.length = LengthDecoder::new();
        self.rep_length = LengthDecoder::new();
        self.state = 0;
        self.reps = [0; 4];
    }

    fn decode_chunk(
        &mut self,
        packed: &[u8],
        output: &mut Vec<u8>,
        dict_start: usize,
        unpacked: usize,
    ) -> Result<(), XzError> {
        let mut rc = RangeDecoder::new(packed)?;
        let end = output.len() + unpacked;
        let pb_mask = (1usize << self.pb) - 1;
        let lp_mask = (1usize << self.lp) - 1;
        while output.len() < end {
            let total = output.len() - dict_start;
            let pos_state = total & pb_mask;
            let state = self.state;
            if rc.bit(&mut self.is_match[state * POS_STATES_MAX + pos_state])? == 0 {
                let previous = if total > 0 {
                    output[output.len() - 1]
                } else {
                    0
                };
                let lit_state =
                    ((total & lp_mask) << self.lc) + (usize::from(previous) >> (8 - self.lc));
                let probs = &mut self.literal[0x300 * lit_state..0x300 * (lit_state + 1)];
                let mut symbol = 1usize;
                if state >= 7 {
                    let distance = self.reps[0] as usize + 1;
                    if distance > total {
                        return Err(invalid("LZMA match distance exceeds the dictionary"));
                    }
                    let mut match_byte = usize::from(output[output.len() - distance]);
                    while symbol < 0x100 {
                        let match_bit = (match_byte >> 7) & 1;
                        match_byte <<= 1;
                        let bit = rc.bit(&mut probs[0x100 + (match_bit << 8) + symbol])? as usize;
                        symbol = (symbol << 1) | bit;
                        if match_bit != bit {
                            break;
                        }
                    }
                }
                while symbol < 0x100 {
                    symbol = (symbol << 1) | rc.bit(&mut probs[symbol])? as usize;
                }
                output.push((symbol - 0x100) as u8);
                self.state = if state < 4 {
                    0
                } else if state < 10 {
                    state - 3
                } else {
                    state - 6
                };
                continue;
            }
            let length;
            if rc.bit(&mut self.is_rep[state])? == 0 {
                self.reps = [0, self.reps[0], self.reps[1], self.reps[2]];
                let len = self.length.decode(&mut rc, pos_state)?;
                self.state = if state < 7 { 7 } else { 10 };
                self.reps[0] = self.distance(&mut rc, len)?;
                if self.reps[0] == u32::MAX {
                    return Err(invalid("LZMA end marker inside an LZMA2 chunk"));
                }
                length = len as usize + 2;
            } else {
                if rc.bit(&mut self.is_rep_g0[state])? == 0 {
                    if rc.bit(&mut self.is_rep0_long[state * POS_STATES_MAX + pos_state])? == 0 {
                        let distance = self.reps[0] as usize + 1;
                        if distance > total {
                            return Err(invalid("LZMA short repeat exceeds the dictionary"));
                        }
                        self.state = if state < 7 { 9 } else { 11 };
                        let byte = output[output.len() - distance];
                        output.push(byte);
                        continue;
                    }
                } else {
                    let distance;
                    if rc.bit(&mut self.is_rep_g1[state])? == 0 {
                        distance = self.reps[1];
                    } else {
                        if rc.bit(&mut self.is_rep_g2[state])? == 0 {
                            distance = self.reps[2];
                        } else {
                            distance = self.reps[3];
                            self.reps[3] = self.reps[2];
                        }
                        self.reps[2] = self.reps[1];
                    }
                    self.reps[1] = self.reps[0];
                    self.reps[0] = distance;
                }
                let len = self.rep_length.decode(&mut rc, pos_state)?;
                self.state = if state < 7 { 8 } else { 11 };
                length = len as usize + 2;
            }
            let distance = self.reps[0] as usize + 1;
            if distance > total {
                return Err(invalid("LZMA match distance exceeds the dictionary"));
            }
            if output.len() + length > end {
                return Err(invalid("LZMA match runs past the chunk size"));
            }
            let from = output.len() - distance;
            if distance >= length {
                output.extend_from_within(from..from + length);
            } else {
                for index in 0..length {
                    let byte = output[from + index];
                    output.push(byte);
                }
            }
        }
        Ok(())
    }

    fn distance(&mut self, rc: &mut RangeDecoder<'_>, len: u32) -> Result<u32, XzError> {
        let len_state = len.min(3) as usize;
        let slot = rc.tree(&mut self.pos_slot[len_state], 6)?;
        if slot < 4 {
            return Ok(slot);
        }
        let direct_bits = (slot >> 1) - 1;
        let mut distance = (2 | (slot & 1)) << direct_bits;
        if slot < 14 {
            let base = (distance - slot) as usize;
            distance += rc.reverse(&mut self.pos_special[base..], direct_bits)?;
        } else {
            distance += rc.direct(direct_bits - 4)? << 4;
            distance += rc.reverse(&mut self.align, 4)?;
        }
        Ok(distance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc64_matches_the_published_check_value() {
        // CRC-64/XZ check value for "123456789" from the CRC catalogue.
        assert_eq!(crc64(b"123456789"), 0x995d_c9bb_df19_39fa);
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn varints_follow_the_xz_encoding() {
        let mut pos = 0;
        assert_eq!(varint(&[0x80, 0x01], &mut pos).unwrap(), 128);
        assert_eq!(pos, 2);
        let mut pos = 0;
        assert!(varint(&[0x80, 0x00], &mut pos).is_err());
    }

    #[test]
    fn rejects_hostile_headers() {
        let mut out = Vec::new();
        assert!(decode(b"not xz at all, sorry......", &mut out, 1024).is_err());
        let mut header = MAGIC.to_vec();
        header.extend([0, 1]);
        header.extend(crc32(&[0, 1]).to_le_bytes());
        header.extend([0xff; 16]);
        assert!(decode(&header, &mut out, 1024).is_err());
    }
}
