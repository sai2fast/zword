//! Compact storage encoding of pseudocode lines (line encoding 1).
//!
//! A saved decompilation of the native pipeline stores its lines in chunks
//! of at most 128 lines. Line encoding 1 replaces the JSON array of a chunk
//! with seven separate streams, so that bytes of one kind sit together and a
//! batch container can file each stream under its own column, where the
//! same stream of other functions compresses with it:
//!
//! ```text
//! header     layout version, line count, then the byte length of each stream
//! structure  per line: text length, flags, and, when the line has tokens,
//!            the token count and per token the start and length (each
//!            relative to what a small lexer of the line's text expects
//!            after the previous token), a head byte holding kind, basis,
//!            and whether a flag word follows, the flag word, and the
//!            entity kind with one bit for a value the token's text spells
//! text       the UTF-8 text of every line, back to back
//! origins    per token: origin ID relative to the last origin of a token
//!            naming the same variable, else of a token of the same kind
//! values     per token: entity value unless its text spells it (an address
//!            relative to the previous entity address) and assumption ID,
//!            when present
//! source     per line with a source span: address relative to the end of
//!            the previous span, size, and, for hex span bytes, their count
//!            relative to the size
//! bytes      per span: the raw bytes of its hex `bytes` text
//! extra      per line: non-hex span bytes, stack accesses and (layout 3)
//!            call sites
//! ```
//!
//! Integers are LEB128 varints; signed deltas are zigzag encoded and wrap
//! modulo 2^64. Tokens are stored as the numbers of their own documented
//! array form (`decompile::tokens`). The compact writer and JSON serializer
//! share the numeric field mapping. Decoding reproduces the lines exactly. The chunk's
//! SHA-256, recorded in the manifest, covers these bytes.

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use crate::decompile::{
    CallSiteEvidence, SourceLine, SourceSpan, StackAccess, StackAccessKind, StackRegister, Token,
};

pub(crate) const LINE_ENCODING: u32 = 1;
/// Line encoding 2 stores `text`, `source`, `stack_accesses` and `call_sites`
/// in layout 5, omitting per-line tokens (derived on demand from the pinned
/// graph and recorded callee log when `include_tokens == true`).
pub(crate) const LINE_ENCODING_DERIVED_TOKENS: u32 = 2;
/// Layout 1 kept the byte count in the bytes stream. Layout 2 keeps it
/// in the source stream and remains the encoding of chunks without stack
/// accesses or call sites. Layout 3 added JSON call sites to the extra stream.
/// Layout 4 encodes stack accesses and call sites in compact binary (sharing
/// raw call-site instruction bytes in the bytes stream).
/// Layout 5 omits token streams (`ORIGINS` and `VALUES` empty) and packs
/// contiguous/same-length source spans with flag bits.
const VERSION: u8 = 2;
const CALL_SITE_VERSION: u8 = 3;
const BINARY_EXTRA_VERSION: u8 = 4;
const DERIVED_TOKENS_VERSION: u8 = 5;
const FIRST_VERSION: u8 = 1;
const CALL_INDIRECT: u8 = 1 << 0;
const CALL_TAIL: u8 = 1 << 1;
const CALL_TEXT_BYTES: u8 = 1 << 2;
const CALL_SAME_AS_SOURCE: u8 = 1 << 3;
const CALL_ALLOWED_HEAD: u8 = CALL_INDIRECT | CALL_TAIL | CALL_TEXT_BYTES | CALL_SAME_AS_SOURCE;
const STREAMS: usize = 7;
const STRUCTURE: usize = 0;
const TEXT: usize = 1;
const ORIGINS: usize = 2;
const VALUES: usize = 3;
const SOURCE: usize = 4;
const BYTES: usize = 5;
const EXTRA: usize = 6;

const HAS_SOURCE: u8 = 1;
/// The span's `bytes` text is not lowercase hexadecimal; it is in `extra`.
const TEXT_BYTES: u8 = 2;
const HAS_STACK: u8 = 4;
const HAS_TOKENS: u8 = 8;
const HAS_CALL_SITES: u8 = 16;
/// Layout 5 only: `source.bytes.len() / 2 != source.size` (byte count delta
/// follows in `SOURCE`; omitted when clear).
const SOURCE_LEN_DIFFERS: u8 = 32;
/// Layout 5 only: `source.address == previous_end` (address delta omitted
/// from `SOURCE`).
const SOURCE_CONTIGUOUS: u8 = 64;

/// The token flag word bits of `decompile::tokens`.
const TOKEN_ENTITY: u64 = 2;
const TOKEN_ASSUMPTION: u64 = 4;
/// Entity kinds of a variable and of an address.
const ENTITY_VARIABLE: u64 = 1;
const ENTITY_ADDRESS: u64 = 2;

/// The first byte of a token's structure: kind in bits 0-3, basis in bits
/// 4-5, bit 6 when a flag word follows. Bit 7 alone (with bit 6) means the
/// kind and basis do not fit and follow as varints.
const HEAD_FLAGGED: u8 = 0x40;
const HEAD_WIDE: u8 = 0x80;

/// The column of a batch container that each part of an encoded chunk is
/// filed under: the header, then the streams in order. The header and the
/// structure stream share a column, so they form one part.
pub(crate) const COLUMNS: [u8; STREAMS + 1] = [
    crate::batch_pack::COLUMN_STRUCTURE,
    crate::batch_pack::COLUMN_STRUCTURE,
    crate::batch_pack::COLUMN_TEXT,
    crate::batch_pack::COLUMN_ORIGINS,
    crate::batch_pack::COLUMN_VALUES,
    crate::batch_pack::COLUMN_SOURCE,
    crate::batch_pack::COLUMN_BYTES,
    crate::batch_pack::COLUMN_EXTRA,
];

fn push_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn zigzag(value: u64) -> u64 {
    let value = value as i64;
    ((value << 1) ^ (value >> 63)) as u64
}

fn unzigzag(value: u64) -> u64 {
    (value >> 1) ^ (value & 1).wrapping_neg()
}

/// The most bytes one prediction examines, which bounds decoding work by
/// the chunk's size whatever its contents.
const MAX_LEXEME_SCAN: u64 = 64;

/// Where the next token is expected to start: the first byte at or after
/// `from` that is not a space or one of `(),;{}[]`, which the emitter
/// rarely tokenizes, looking at most [`MAX_LEXEME_SCAN`] bytes ahead. Only
/// a prediction: the encoding stores the difference.
fn next_lexeme(text: &[u8], from: u64) -> u64 {
    let mut position = from;
    while position - from < MAX_LEXEME_SCAN
        && let Some(&byte) = usize::try_from(position).ok().and_then(|at| text.get(at))
    {
        if byte != b' ' && !b"(),;{}[]".contains(&byte) {
            break;
        }
        position += 1;
    }
    position
}

/// The expected length of a token starting at `start`: an identifier or
/// number runs over `[A-Za-z0-9_]`, an operator over `+-*/%&|^!=<>~?:`, and
/// any other byte stands alone. Past the text it is 0.
fn lexeme_len(text: &[u8], start: u64) -> u64 {
    let Some(rest) = usize::try_from(start).ok().and_then(|at| text.get(at..)) else {
        return 0;
    };
    let Some(&first) = rest.first() else {
        return 0;
    };
    let word = |byte: &u8| byte.is_ascii_alphanumeric() || *byte == b'_';
    let operator = |byte: &u8| b"+-*/%&|^!=<>~?:".contains(byte);
    let run = if word(&first) {
        rest.iter()
            .take(MAX_LEXEME_SCAN as usize)
            .take_while(|byte| word(byte))
            .count()
    } else if operator(&first) {
        rest.iter()
            .take(MAX_LEXEME_SCAN as usize)
            .take_while(|byte| operator(byte))
            .count()
    } else {
        1
    };
    run as u64
}

/// The entity value a token's text spells, if it spells one: `v` and the
/// decimal ID for a variable, a lowercase name, `_`, and the hexadecimal
/// address for an address (`sub_180071060`). Encoder and decoder compute it
/// from the same text, so it only decides whether the value is stored.
fn spelled_value(text: &[u8], start: u64, len: u64, kind: u64) -> Option<u64> {
    let start = usize::try_from(start).ok()?;
    let end = start.checked_add(usize::try_from(len).ok()?)?;
    let token = text.get(start..end)?;
    let (digits, radix) = match kind {
        ENTITY_VARIABLE => (token.strip_prefix(b"v")?, 10),
        ENTITY_ADDRESS => {
            let split = token.iter().position(|&byte| byte == b'_')?;
            let (name, digits) = (&token[..split], &token[split + 1..]);
            if name.is_empty() || !name.iter().all(u8::is_ascii_lowercase) {
                return None;
            }
            (digits, 16)
        }
        _ => return None,
    };
    if digits.is_empty() || digits.len() > 20 {
        return None;
    }
    let mut value = 0_u64;
    for &byte in digits {
        let digit = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' if radix == 16 => byte - b'a' + 10,
            _ => return None,
        };
        value = value.checked_mul(radix)?.checked_add(u64::from(digit))?;
    }
    Some(value)
}

fn is_hex(text: &str) -> bool {
    text.len().is_multiple_of(2)
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn push_hex_bytes(out: &mut Vec<u8>, hex: &str) {
    for pair in hex.as_bytes().chunks_exact(2) {
        let nibble = |byte: u8| match byte {
            b'0'..=b'9' => byte - b'0',
            _ => byte - b'a' + 10,
        };
        out.push(nibble(pair[0]) << 4 | nibble(pair[1]));
    }
}

fn bytes_to_hex(raw: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = Vec::with_capacity(raw.len() * 2);
    for &byte in raw {
        out.push(HEX[(byte >> 4) as usize]);
        out.push(HEX[(byte & 0x0f) as usize]);
    }
    // INVARIANT: `HEX` contains ASCII digits and lowercase hex letters only.
    String::from_utf8(out).expect("hex table is ASCII")
}

fn encode_stack_accesses_v4(out: &mut Vec<u8>, accesses: &[StackAccess]) {
    push_varint(out, accesses.len() as u64);
    for access in accesses {
        let kind_bit = match access.kind {
            StackAccessKind::Read => 0_u8,
            StackAccessKind::Write => 1_u8,
        };
        let reg_code = match access.entry_register {
            StackRegister::Rsp => 0_u8,
            StackRegister::Sp => 1_u8,
            StackRegister::Esp => 2_u8,
            StackRegister::ArmR13 => 3_u8,
            StackRegister::MipsR29 => 4_u8,
        };
        let width_code = match access.width_bits {
            8 => 0_u8,
            16 => 1_u8,
            32 => 2_u8,
            64 => 3_u8,
            128 => 4_u8,
            256 => 5_u8,
            512 => 6_u8,
            _ => 7_u8,
        };
        out.push(kind_bit | (reg_code << 1) | (width_code << 4));
        if width_code == 7 {
            push_varint(out, u64::from(access.width_bits));
        }
        push_varint(out, zigzag(access.displacement as u64));
        push_varint(out, u64::from(access.base_definition));
    }
}

fn decode_stack_accesses_v4(extra: &mut Reader<'_>) -> Result<Vec<StackAccess>> {
    let count = extra.varint_minimal()?;
    // Each encoded StackAccess takes at least 3 bytes (head, displacement, def).
    ensure!(
        count > 0 && count <= extra.0.len() as u64 / 3,
        "stack access count exceeds its stream"
    );
    let count = count as usize;
    let mut accesses = Vec::new();
    accesses
        .try_reserve_exact(count)
        .context("allocating decoded stack accesses")?;
    for _ in 0..count {
        let head = extra.byte()?;
        ensure!(head & 0x80 == 0, "invalid stack access header byte");
        let kind = if head & 1 == 0 {
            StackAccessKind::Read
        } else {
            StackAccessKind::Write
        };
        let entry_register = match (head >> 1) & 0x07 {
            0 => StackRegister::Rsp,
            1 => StackRegister::Sp,
            2 => StackRegister::Esp,
            3 => StackRegister::ArmR13,
            4 => StackRegister::MipsR29,
            _ => bail!("invalid stack access register code"),
        };
        let width_bits = match (head >> 4) & 0x07 {
            0 => 8,
            1 => 16,
            2 => 32,
            3 => 64,
            4 => 128,
            5 => 256,
            6 => 512,
            7 => u16::try_from(extra.varint_minimal()?).context("stack access width")?,
            _ => unreachable!(),
        };
        let displacement = unzigzag(extra.varint_minimal()?) as i64;
        let base_definition =
            u32::try_from(extra.varint_minimal()?).context("stack access base definition")?;
        accesses.push(StackAccess {
            kind,
            width_bits,
            entry_register,
            displacement,
            base_definition,
        });
    }
    Ok(accesses)
}

fn encode_call_sites_v4(
    extra: &mut Vec<u8>,
    bytes_stream: &mut Vec<u8>,
    line_source: Option<&SourceSpan>,
    sites: &[CallSiteEvidence],
    previous_call_end: &mut u64,
) {
    push_varint(extra, sites.len() as u64);
    let mut reused_source = false;
    for site in sites {
        let mut head = 0_u8;
        if site.indirect {
            head |= CALL_INDIRECT;
        }
        if site.tail {
            head |= CALL_TAIL;
        }
        if !reused_source && line_source == Some(&site.source) {
            reused_source = true;
            head |= CALL_SAME_AS_SOURCE;
            extra.push(head);
            continue;
        }
        let hex = is_hex(&site.source.bytes);
        if !hex {
            head |= CALL_TEXT_BYTES;
        }
        extra.push(head);
        push_varint(
            extra,
            zigzag(site.source.address.wrapping_sub(*previous_call_end)),
        );
        push_varint(extra, u64::from(site.source.size));
        *previous_call_end = site
            .source
            .address
            .wrapping_add(u64::from(site.source.size));
        if hex {
            push_varint(
                extra,
                zigzag(
                    ((site.source.bytes.len() / 2) as u64)
                        .wrapping_sub(u64::from(site.source.size)),
                ),
            );
            push_hex_bytes(bytes_stream, &site.source.bytes);
        } else {
            push_varint(extra, site.source.bytes.len() as u64);
            extra.extend_from_slice(site.source.bytes.as_bytes());
        }
    }
}

fn decode_call_sites_v4(
    extra: &mut Reader<'_>,
    bytes_stream: &mut Reader<'_>,
    line_source: Option<&SourceSpan>,
    previous_call_end: &mut u64,
) -> Result<Vec<CallSiteEvidence>> {
    let count = extra.varint_minimal()?;
    // At most one call site per line may reuse `line_source` (1 byte in
    // `extra`); every other entry encodes head + address + size + len/delta
    // (>= 4 bytes), bounding memory amplification strictly linearly in input.
    let max_count = 1_u64 + (extra.0.len().saturating_sub(1) / 4) as u64;
    ensure!(
        count > 0 && count <= max_count,
        "call site count exceeds its stream"
    );
    let count = count as usize;
    let mut sites = Vec::new();
    sites
        .try_reserve_exact(count)
        .context("allocating decoded call sites")?;
    let mut reused_source = false;
    for _ in 0..count {
        let head = extra.byte()?;
        ensure!(head & !CALL_ALLOWED_HEAD == 0, "invalid call site flags");
        let indirect = head & CALL_INDIRECT != 0;
        let tail = head & CALL_TAIL != 0;
        let source = if head & CALL_SAME_AS_SOURCE != 0 {
            ensure!(!reused_source, "duplicate call site source reuse");
            ensure!(
                head & CALL_TEXT_BYTES == 0,
                "invalid call site source reuse flags"
            );
            reused_source = true;
            line_source
                .cloned()
                .context("call site references missing line source")?
        } else {
            let address = previous_call_end.wrapping_add(unzigzag(extra.varint_minimal()?));
            let size = u32::try_from(extra.varint_minimal()?).context("call site size")?;
            *previous_call_end = address.wrapping_add(u64::from(size));
            let bytes = if head & CALL_TEXT_BYTES == 0 {
                let raw_count = u64::from(size).wrapping_add(unzigzag(extra.varint_minimal()?));
                ensure!(
                    raw_count <= bytes_stream.0.len() as u64,
                    "call site bytes exceed their stream"
                );
                bytes_to_hex(bytes_stream.take(raw_count as usize)?)
            } else {
                let len = extra.length_minimal()?;
                std::str::from_utf8(extra.take(len)?)
                    .context("call site bytes are not UTF-8")?
                    .to_owned()
            };
            SourceSpan {
                address,
                size,
                bytes,
            }
        };
        sites.push(CallSiteEvidence {
            source,
            indirect,
            tail,
        });
    }
    Ok(sites)
}

/// The origin a token is expected to have: the last origin of a token
/// naming the same variable, else the last origin of a token of the same
/// kind. The emitter numbers the origins of each kind in order of use, and
/// a variable keeps the origin of its definition, so the difference is
/// usually small.
#[derive(Default)]
struct Origins {
    by_kind: [u64; 17],
    by_variable: crate::fast_hash::FastHashMap<u64, u64>,
}

impl Origins {
    fn clear(&mut self) {
        self.by_kind = [0; 17];
        self.by_variable.clear();
    }

    fn reference(&self, kind: u64, variable: Option<u64>) -> u64 {
        variable
            .and_then(|variable| self.by_variable.get(&variable).copied())
            .unwrap_or(self.by_kind[kind.min(16) as usize])
    }

    fn record(&mut self, kind: u64, variable: Option<u64>, origin: u64) {
        self.by_kind[kind.min(16) as usize] = origin;
        if let Some(variable) = variable {
            self.by_variable.insert(variable, origin);
        }
    }
}

#[derive(Default)]
struct EncodeScratch {
    origins: Origins,
}

thread_local! {
    static LINE_ENCODE_SCRATCH: std::cell::RefCell<EncodeScratch> =
        std::cell::RefCell::new(EncodeScratch::default());
}

/// Encode lines as the parts of one chunk, in [`COLUMNS`] order.
pub(crate) fn encode(lines: &[SourceLine]) -> Result<[Vec<u8>; STREAMS + 1]> {
    let mut streams: [Vec<u8>; STREAMS] = Default::default();
    let (mut text_bytes, mut token_count, mut span_count) = (0usize, 0usize, 0usize);
    let mut binary_extra = false;
    for line in lines {
        text_bytes += line.text.len();
        token_count += line.tokens.len();
        span_count += usize::from(line.source.is_some());
        if !line.stack_accesses.is_empty() || !line.call_sites.is_empty() {
            binary_extra = true;
        }
    }
    streams[TEXT].reserve(text_bytes);
    streams[STRUCTURE].reserve(lines.len() * 2 + token_count * 4);
    streams[ORIGINS].reserve(token_count * 2);
    streams[SOURCE].reserve(span_count * 4);
    streams[BYTES].reserve(span_count * 5);
    let mut scratch = LINE_ENCODE_SCRATCH.with(|slot| std::mem::take(&mut *slot.borrow_mut()));
    scratch.origins.clear();
    let result = (|| -> Result<u8> {
        let (mut previous_entity, mut previous_end, mut previous_call_end) = (0_u64, 0_u64, 0_u64);
        let version = if binary_extra {
            BINARY_EXTRA_VERSION
        } else {
            VERSION
        };
        for line in lines {
            streams[TEXT].extend_from_slice(line.text.as_bytes());
            push_varint(&mut streams[STRUCTURE], line.text.len() as u64);
            let mut flags = 0;
            if line.source.is_some() {
                flags |= HAS_SOURCE;
            }
            if line
                .source
                .as_ref()
                .is_some_and(|source| !is_hex(&source.bytes))
            {
                flags |= TEXT_BYTES;
            }
            if !line.stack_accesses.is_empty() {
                flags |= HAS_STACK;
            }
            if !line.tokens.is_empty() {
                flags |= HAS_TOKENS;
            }
            if !line.call_sites.is_empty() {
                flags |= HAS_CALL_SITES;
            }
            streams[STRUCTURE].push(flags);
            if let Some(source) = &line.source {
                push_varint(
                    &mut streams[SOURCE],
                    zigzag(source.address.wrapping_sub(previous_end)),
                );
                push_varint(&mut streams[SOURCE], u64::from(source.size));
                previous_end = source.address.wrapping_add(u64::from(source.size));
                if flags & TEXT_BYTES == 0 {
                    let hex = source.bytes.as_bytes();
                    // The count is almost always the span size. It is kept with
                    // the span, so the bytes stream holds instruction bytes only
                    // and repeats the graph's bytes in the same container column.
                    push_varint(
                        &mut streams[SOURCE],
                        zigzag(((hex.len() / 2) as u64).wrapping_sub(u64::from(source.size))),
                    );
                    push_hex_bytes(&mut streams[BYTES], &source.bytes);
                } else {
                    push_varint(&mut streams[EXTRA], source.bytes.len() as u64);
                    streams[EXTRA].extend_from_slice(source.bytes.as_bytes());
                }
            }
            if flags & HAS_STACK != 0 {
                encode_stack_accesses_v4(&mut streams[EXTRA], &line.stack_accesses);
            }
            if flags & HAS_CALL_SITES != 0 {
                let (head, tail) = streams.split_at_mut(EXTRA);
                encode_call_sites_v4(
                    &mut tail[0],
                    &mut head[BYTES],
                    line.source.as_ref(),
                    &line.call_sites,
                    &mut previous_call_end,
                );
            }
            if flags & HAS_TOKENS != 0 {
                push_varint(&mut streams[STRUCTURE], line.tokens.len() as u64);
                let mut previous_token_end = 0_u64;
                for token in &line.tokens {
                    let start = u64::from(token.start);
                    let length = u64::from(token.len);
                    let origin = u64::from(token.origin);
                    let fields = token.wire_fields();
                    let structure = &mut streams[STRUCTURE];
                    let predicted = next_lexeme(line.text.as_bytes(), previous_token_end);
                    push_varint(structure, zigzag(start.wrapping_sub(predicted)));
                    push_varint(
                        structure,
                        zigzag(length.wrapping_sub(lexeme_len(line.text.as_bytes(), start))),
                    );
                    previous_token_end = start.wrapping_add(length);
                    // kind, basis, and whether a flag word follows, in one byte.
                    let flagged = if fields.flags != 0 { HEAD_FLAGGED } else { 0 };
                    if fields.kind < 16 && fields.basis < 4 {
                        structure.push(fields.kind as u8 | (fields.basis as u8) << 4 | flagged);
                    } else {
                        structure.push(HEAD_WIDE | flagged);
                        push_varint(structure, fields.kind);
                        push_varint(structure, fields.basis);
                    }
                    if fields.flags != 0 {
                        push_varint(structure, fields.flags);
                    }
                    let variable = fields
                        .entity
                        .and_then(|(kind, value)| (kind == ENTITY_VARIABLE).then_some(value));
                    let reference = scratch.origins.reference(fields.kind, variable);
                    push_varint(
                        &mut streams[ORIGINS],
                        zigzag(origin.wrapping_sub(reference)),
                    );
                    scratch.origins.record(fields.kind, variable, origin);
                    if let Some((kind, value)) = fields.entity {
                        // A value the token's own text spells is not stored.
                        let spelled =
                            spelled_value(line.text.as_bytes(), start, length, kind) == Some(value);
                        push_varint(&mut streams[STRUCTURE], kind << 1 | u64::from(spelled));
                        if spelled {
                            if kind == ENTITY_ADDRESS {
                                previous_entity = value;
                            }
                        } else if kind == ENTITY_ADDRESS {
                            push_varint(
                                &mut streams[VALUES],
                                zigzag(value.wrapping_sub(previous_entity)),
                            );
                            previous_entity = value;
                        } else {
                            push_varint(&mut streams[VALUES], value);
                        }
                    }
                    if let Some(assumption) = token.assumption {
                        push_varint(&mut streams[VALUES], u64::from(assumption));
                    }
                }
            }
        }
        Ok(version)
    })();
    if scratch.origins.by_variable.capacity() > 4096 {
        scratch.origins.by_variable = crate::fast_hash::FastHashMap::default();
    }
    LINE_ENCODE_SCRATCH.with(|slot| *slot.borrow_mut() = scratch);
    let version = result?;
    let mut header = Vec::with_capacity(24);
    header.push(version);
    push_varint(&mut header, lines.len() as u64);
    for stream in &streams {
        push_varint(&mut header, stream.len() as u64);
    }
    let [structure, text, origins, values, source, bytes, extra] = streams;
    Ok([
        header, structure, text, origins, values, source, bytes, extra,
    ])
}

/// Encode lines in layout 5 (`LINE_ENCODING_DERIVED_TOKENS`), omitting all
/// token streams (`ORIGINS` and `VALUES` remain empty so batch containers
/// write zero parts for them) and using `SOURCE_CONTIGUOUS` /
/// `SOURCE_LEN_DIFFERS` flag bits to compact source spans.
pub(crate) fn encode_without_tokens(lines: &[SourceLine]) -> Result<[Vec<u8>; STREAMS + 1]> {
    let mut streams: [Vec<u8>; STREAMS] = Default::default();
    let (mut text_bytes, mut span_count) = (0usize, 0usize);
    for line in lines {
        text_bytes += line.text.len();
        span_count += usize::from(line.source.is_some());
    }
    streams[TEXT].reserve(text_bytes);
    streams[STRUCTURE].reserve(lines.len() * 2);
    streams[SOURCE].reserve(span_count * 2);
    streams[BYTES].reserve(span_count * 5);

    let (mut previous_end, mut previous_call_end) = (0_u64, 0_u64);
    for line in lines {
        streams[TEXT].extend_from_slice(line.text.as_bytes());
        push_varint(&mut streams[STRUCTURE], line.text.len() as u64);
        let mut flags = 0_u8;
        if let Some(source) = &line.source {
            flags |= HAS_SOURCE;
            if source.address == previous_end {
                flags |= SOURCE_CONTIGUOUS;
            }
            if !is_hex(&source.bytes) {
                flags |= TEXT_BYTES;
            } else if source.bytes.len() / 2 != source.size as usize {
                flags |= SOURCE_LEN_DIFFERS;
            }
        }
        if !line.stack_accesses.is_empty() {
            flags |= HAS_STACK;
        }
        if !line.call_sites.is_empty() {
            flags |= HAS_CALL_SITES;
        }
        streams[STRUCTURE].push(flags);
        if let Some(source) = &line.source {
            if flags & SOURCE_CONTIGUOUS == 0 {
                push_varint(
                    &mut streams[SOURCE],
                    zigzag(source.address.wrapping_sub(previous_end)),
                );
            }
            push_varint(&mut streams[SOURCE], u64::from(source.size));
            previous_end = source.address.wrapping_add(u64::from(source.size));
            if flags & TEXT_BYTES == 0 {
                if flags & SOURCE_LEN_DIFFERS != 0 {
                    let hex = source.bytes.as_bytes();
                    push_varint(
                        &mut streams[SOURCE],
                        zigzag(((hex.len() / 2) as u64).wrapping_sub(u64::from(source.size))),
                    );
                }
                push_hex_bytes(&mut streams[BYTES], &source.bytes);
            } else {
                push_varint(&mut streams[EXTRA], source.bytes.len() as u64);
                streams[EXTRA].extend_from_slice(source.bytes.as_bytes());
            }
        }
        if flags & HAS_STACK != 0 {
            encode_stack_accesses_v4(&mut streams[EXTRA], &line.stack_accesses);
        }
        if flags & HAS_CALL_SITES != 0 {
            let (head, tail) = streams.split_at_mut(EXTRA);
            encode_call_sites_v4(
                &mut tail[0],
                &mut head[BYTES],
                line.source.as_ref(),
                &line.call_sites,
                &mut previous_call_end,
            );
        }
    }

    let mut header = Vec::with_capacity(20);
    header.push(DERIVED_TOKENS_VERSION);
    push_varint(&mut header, lines.len() as u64);
    for stream in [
        &streams[STRUCTURE],
        &streams[TEXT],
        &streams[SOURCE],
        &streams[BYTES],
        &streams[EXTRA],
    ] {
        push_varint(&mut header, stream.len() as u64);
    }
    let [structure, text, origins, values, source, bytes, extra] = streams;
    Ok([
        header, structure, text, origins, values, source, bytes, extra,
    ])
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        ensure!(self.0.len() >= count, "line chunk is truncated");
        let (head, tail) = self.0.split_at(count);
        self.0 = tail;
        Ok(head)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value = 0_u64;
        for shift in (0..64).step_by(7) {
            let byte = self.byte()?;
            ensure!(shift < 63 || byte <= 1, "line chunk varint overflows");
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        bail!("line chunk varint is too long")
    }

    fn length(&mut self) -> Result<usize> {
        let value = self.varint()?;
        ensure!(
            value <= self.0.len() as u64,
            "line chunk length exceeds its data"
        );
        Ok(value as usize)
    }

    fn varint_minimal(&mut self) -> Result<u64> {
        let mut value = 0_u64;
        for shift in (0..64).step_by(7) {
            let byte = self.byte()?;
            ensure!(shift < 63 || byte <= 1, "line chunk varint overflows");
            ensure!(
                byte != 0 || shift == 0,
                "line chunk varint is not minimally encoded"
            );
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        bail!("line chunk varint is too long")
    }

    fn length_minimal(&mut self) -> Result<usize> {
        let value = self.varint_minimal()?;
        ensure!(
            value <= self.0.len() as u64,
            "line chunk length exceeds its data"
        );
        Ok(value as usize)
    }
}

/// Decode a chunk under the encoding version declared in its manifest.
pub(crate) fn decode_with_encoding(
    bytes: &[u8],
    encoding: u32,
    max_lines: usize,
) -> Result<Vec<SourceLine>> {
    match encoding {
        LINE_ENCODING => decode_checked(bytes, false, max_lines),
        LINE_ENCODING_DERIVED_TOKENS => decode_checked(bytes, true, max_lines),
        _ => bail!("unsupported pseudocode line encoding"),
    }
}

/// Decode a chunk that [`encode`] or [`encode_without_tokens`] wrote, whose
/// bytes the caller has verified.
#[cfg(test)]
pub(crate) fn decode(bytes: &[u8], max_lines: usize) -> Result<Vec<SourceLine>> {
    let derived_tokens = bytes.first() == Some(&DERIVED_TOKENS_VERSION);
    decode_checked(bytes, derived_tokens, max_lines)
}

fn decode_checked(
    bytes: &[u8],
    expect_derived_tokens: bool,
    max_lines: usize,
) -> Result<Vec<SourceLine>> {
    let mut header = Reader(bytes);
    let version = header.byte()?;
    if expect_derived_tokens {
        ensure!(
            version == DERIVED_TOKENS_VERSION,
            "unsupported pseudocode line encoding"
        );
    } else {
        ensure!(
            matches!(
                version,
                FIRST_VERSION | VERSION | CALL_SITE_VERSION | BINARY_EXTRA_VERSION
            ),
            "unsupported pseudocode line encoding"
        );
    }
    let is_v5 = version == DERIVED_TOKENS_VERSION;
    let counts = if version == FIRST_VERSION {
        BYTES
    } else {
        SOURCE
    };
    let allowed_flags = if is_v5 {
        HAS_SOURCE
            | TEXT_BYTES
            | HAS_STACK
            | HAS_CALL_SITES
            | SOURCE_LEN_DIFFERS
            | SOURCE_CONTIGUOUS
    } else {
        HAS_SOURCE
            | TEXT_BYTES
            | HAS_STACK
            | HAS_TOKENS
            | if matches!(version, CALL_SITE_VERSION | BINARY_EXTRA_VERSION) {
                HAS_CALL_SITES
            } else {
                0
            }
    };
    let line_count = if is_v5 {
        header.varint_minimal()?
    } else {
        header.varint()?
    };
    ensure!(
        line_count <= max_lines as u64,
        "line chunk holds too many lines"
    );
    let mut lengths = [0_usize; STREAMS];
    if is_v5 {
        for slot in [STRUCTURE, TEXT, SOURCE, BYTES, EXTRA] {
            lengths[slot] = header.length_minimal()?;
        }
    } else {
        for length in &mut lengths {
            *length = header.length()?;
        }
    }
    ensure!(
        lengths
            .iter()
            .try_fold(0_usize, |acc, &n| acc.checked_add(n))
            == Some(header.0.len()),
        "line chunk streams do not match their lengths"
    );
    let mut rest = header.0;
    let mut streams: [Reader<'_>; STREAMS] = std::array::from_fn(|_| Reader(&[]));
    for (stream, &length) in streams.iter_mut().zip(&lengths) {
        let (head, tail) = rest.split_at(length);
        *stream = Reader(head);
        rest = tail;
    }
    let mut lines = Vec::new();
    lines
        .try_reserve_exact(line_count as usize)
        .context("allocating decoded pseudocode lines")?;
    let mut origins = Origins::default();
    let (mut previous_entity, mut previous_end, mut previous_call_end) = (0_u64, 0_u64, 0_u64);
    let mut numbers = Vec::new();
    let mut has_call_sites = false;
    let mut has_binary_extra = false;
    for _ in 0..line_count {
        let text_len = if is_v5 {
            streams[STRUCTURE].varint_minimal()?
        } else {
            streams[STRUCTURE].varint()?
        };
        ensure!(
            text_len <= streams[TEXT].0.len() as u64,
            "line text exceeds its stream"
        );
        let text = std::str::from_utf8(streams[TEXT].take(text_len as usize)?)
            .context("line text is not UTF-8")?
            .to_owned();
        let flags = streams[STRUCTURE].byte()?;
        ensure!(
            flags & !allowed_flags == 0
                && (flags & TEXT_BYTES == 0 || flags & HAS_SOURCE != 0)
                && (flags & SOURCE_CONTIGUOUS == 0 || flags & HAS_SOURCE != 0)
                && (flags & SOURCE_LEN_DIFFERS == 0
                    || (flags & HAS_SOURCE != 0 && flags & TEXT_BYTES == 0)),
            "invalid line flags"
        );
        let source = if flags & HAS_SOURCE != 0 {
            let address = if flags & SOURCE_CONTIGUOUS != 0 {
                previous_end
            } else {
                let delta = if is_v5 {
                    streams[SOURCE].varint_minimal()?
                } else {
                    streams[SOURCE].varint()?
                };
                previous_end.wrapping_add(unzigzag(delta))
            };
            let size_raw = if is_v5 {
                streams[SOURCE].varint_minimal()?
            } else {
                streams[SOURCE].varint()?
            };
            let size = u32::try_from(size_raw).context("span size")?;
            previous_end = address.wrapping_add(u64::from(size));
            let bytes = if flags & TEXT_BYTES == 0 {
                let count = if is_v5 && flags & SOURCE_LEN_DIFFERS == 0 {
                    u64::from(size)
                } else {
                    let count_delta = if is_v5 {
                        streams[counts].varint_minimal()?
                    } else {
                        streams[counts].varint()?
                    };
                    u64::from(size).wrapping_add(unzigzag(count_delta))
                };
                ensure!(
                    count <= streams[BYTES].0.len() as u64,
                    "span bytes exceed their stream"
                );
                let raw = streams[BYTES].take(count as usize)?;
                bytes_to_hex(raw)
            } else {
                let length = if is_v5 {
                    streams[EXTRA].length_minimal()?
                } else {
                    streams[EXTRA].length()?
                };
                std::str::from_utf8(streams[EXTRA].take(length)?)
                    .context("span bytes are not UTF-8")?
                    .to_owned()
            };
            Some(SourceSpan {
                address,
                size,
                bytes,
            })
        } else {
            None
        };
        let stack_accesses: Vec<StackAccess> = if flags & HAS_STACK != 0 {
            has_binary_extra = true;
            if matches!(version, BINARY_EXTRA_VERSION | DERIVED_TOKENS_VERSION) {
                decode_stack_accesses_v4(&mut streams[EXTRA])?
            } else {
                let length = streams[EXTRA].length()?;
                serde_json::from_slice(streams[EXTRA].take(length)?)
                    .context("decoding stack accesses")?
            }
        } else {
            Vec::new()
        };
        let call_sites = if flags & HAS_CALL_SITES != 0 {
            has_call_sites = true;
            has_binary_extra = true;
            if matches!(version, BINARY_EXTRA_VERSION | DERIVED_TOKENS_VERSION) {
                let (head, tail) = streams.split_at_mut(EXTRA);
                decode_call_sites_v4(
                    &mut tail[0],
                    &mut head[BYTES],
                    source.as_ref(),
                    &mut previous_call_end,
                )?
            } else {
                let length = streams[EXTRA].length()?;
                let sites: Vec<CallSiteEvidence> =
                    serde_json::from_slice(streams[EXTRA].take(length)?)
                        .context("decoding call sites")?;
                ensure!(
                    !sites.is_empty(),
                    "empty call site list with call site flag"
                );
                sites
            }
        } else {
            Vec::new()
        };
        let mut tokens = Vec::new();
        if flags & HAS_TOKENS != 0 {
            let count = streams[STRUCTURE].varint()?;
            // Each token takes at least three structure bytes.
            ensure!(
                count > 0 && count <= streams[STRUCTURE].0.len() as u64 / 3,
                "token count exceeds its stream"
            );
            tokens
                .try_reserve_exact(count as usize)
                .context("allocating decoded line tokens")?;
            let mut previous_token_end = 0_u64;
            for _ in 0..count {
                let structure = &mut streams[STRUCTURE];
                let predicted = next_lexeme(text.as_bytes(), previous_token_end);
                let start = predicted.wrapping_add(unzigzag(structure.varint()?));
                let len =
                    lexeme_len(text.as_bytes(), start).wrapping_add(unzigzag(structure.varint()?));
                previous_token_end = start.wrapping_add(len);
                let head = structure.byte()?;
                let (kind, basis) = match head & !HEAD_FLAGGED {
                    HEAD_WIDE => (structure.varint()?, structure.varint()?),
                    packed if packed < HEAD_FLAGGED => {
                        (u64::from(packed & 0x0f), u64::from(packed >> 4))
                    }
                    _ => bail!("invalid token head"),
                };
                let token_flags = if head & HEAD_FLAGGED != 0 {
                    let token_flags = structure.varint()?;
                    ensure!(token_flags != 0, "a flagged token has an empty flag word");
                    token_flags
                } else {
                    0
                };
                // The entity comes first: a variable's origin is expected
                // from the variable.
                let entity = if token_flags & TOKEN_ENTITY != 0 {
                    let coded = streams[STRUCTURE].varint()?;
                    let entity_kind = coded >> 1;
                    let value = if coded & 1 != 0 {
                        let value = spelled_value(text.as_bytes(), start, len, entity_kind)
                            .context("token entity is not spelled by its text")?;
                        if entity_kind == ENTITY_ADDRESS {
                            previous_entity = value;
                        }
                        value
                    } else if entity_kind == ENTITY_ADDRESS {
                        let value =
                            previous_entity.wrapping_add(unzigzag(streams[VALUES].varint()?));
                        previous_entity = value;
                        value
                    } else {
                        streams[VALUES].varint()?
                    };
                    Some((entity_kind, value))
                } else {
                    None
                };
                let variable = entity
                    .filter(|&(entity_kind, _)| entity_kind == ENTITY_VARIABLE)
                    .map(|(_, value)| value);
                let origin = origins
                    .reference(kind, variable)
                    .wrapping_add(unzigzag(streams[ORIGINS].varint()?));
                origins.record(kind, variable, origin);
                numbers.clear();
                numbers.extend_from_slice(&[start, len, kind, origin, basis]);
                if token_flags != 0 {
                    numbers.push(token_flags);
                    if let Some((entity_kind, value)) = entity {
                        numbers.extend_from_slice(&[entity_kind, value]);
                    }
                    if token_flags & TOKEN_ASSUMPTION != 0 {
                        numbers.push(streams[VALUES].varint()?);
                    }
                }
                let deserializer =
                    serde::de::value::SeqDeserializer::<_, serde::de::value::Error>::new(
                        numbers.iter().copied(),
                    );
                tokens.push(Token::deserialize(deserializer).context("decoding a token")?);
            }
        }
        lines.push(SourceLine {
            text,
            source,
            call_sites,
            stack_accesses,
            tokens,
        });
    }
    ensure!(
        streams.iter().all(|stream| stream.0.is_empty()),
        "line chunk has unused bytes"
    );
    ensure!(
        version != CALL_SITE_VERSION || has_call_sites,
        "call site layout has no call sites"
    );
    ensure!(
        version != BINARY_EXTRA_VERSION || has_binary_extra,
        "binary extra layout has no stack accesses or call sites"
    );
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines() -> Vec<SourceLine> {
        // Lines in the documented JSON form of `SourceLine`, written by hand:
        // tokens are `[start, len, kind, origin, basis, flags, ...]`.
        serde_json::from_str(
            r#"[
            {"text":"// assumes: microsoft_x64","source":null,"tokens":[[0,24,14,0,2,4,0]]},
            {"text":"uint64_t sub_140002958() {","source":null,"tokens":[[0,8,9,0,2],[9,13,4,0,1,2,2,5368719704]]},
            {"text":"    return f(); /* tail */","source":{"address":5368719704,"size":6,"bytes":"ff2522790200"},"tokens":[[4,6,0,1,2],[11,1,5,1,0,2,2,5368881792],[16,1,14,1,2,6,1,7,3]]},
            {"text":"    x = y;","source":{"address":5368719700,"size":2,"bytes":"NOTHEX"}},
            {"text":"    é ünïcode ✓","source":{"address":18446744073709551615,"size":1,"bytes":""}},
            {"text":"}","source":null}
        ]"#,
        )
        .unwrap()
    }

    fn joined(parts: &[Vec<u8>]) -> Vec<u8> {
        parts.concat()
    }

    #[test]
    fn lines_round_trip_exactly() {
        let lines = lines();
        let encoded = joined(&encode(&lines).unwrap());
        let decoded = decode(&encoded, 128).unwrap();
        assert_eq!(
            serde_json::to_string(&decoded).unwrap(),
            serde_json::to_string(&lines).unwrap()
        );
        // The empty chunk is the header alone: version, zero lines, and
        // seven zero lengths.
        let empty = joined(&encode(&[]).unwrap());
        assert_eq!(empty, [2, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(decode(&empty, 128).unwrap().is_empty());
    }

    /// A chunk of layout 1 keeps its span byte counts in the bytes stream
    /// and still decodes. One line "x" whose span is two bytes "abcd" at
    /// 0x10: structure (text length 1, flags HAS_SOURCE), text "x", source
    /// (zigzag 0x10 = 0x20, size 2), bytes (count delta 0, 0xab, 0xcd).
    #[test]
    fn chunks_of_the_first_layout_still_decode() {
        let expected: Vec<SourceLine> = serde_json::from_str(
            r#"[{"text":"x","source":{"address":16,"size":2,"bytes":"abcd"}}]"#,
        )
        .unwrap();
        let first = [
            1, 1, 2, 1, 0, 0, 2, 3, 0, 1, 1, b'x', 0x20, 2, 0, 0xab, 0xcd,
        ];
        assert_eq!(
            serde_json::to_string(&decode(&first, 128).unwrap()).unwrap(),
            serde_json::to_string(&expected).unwrap()
        );
        let second = [
            2, 1, 2, 1, 0, 0, 3, 2, 0, 1, 1, b'x', 0x20, 2, 0, 0xab, 0xcd,
        ];
        assert_eq!(joined(&encode(&expected).unwrap()), second);
        assert_eq!(
            serde_json::to_string(&decode(&second, 128).unwrap()).unwrap(),
            serde_json::to_string(&expected).unwrap()
        );
        let mut unknown = second;
        unknown[0] = 3;
        assert!(decode(&unknown, 128).is_err());
    }

    #[test]
    fn instruction_bytes_are_stored_raw_and_deltas_are_small() {
        // Line 3's span: address 0x140002958 relative to 0 is zigzag
        // 2 * 0x140002958, size 6, and six bytes for a six-byte span: count
        // delta 0. The bytes stream holds the six raw bytes of its hex text
        // and nothing else.
        let parts = encode(&lines()[2..3]).unwrap();
        let mut expected = Vec::new();
        push_varint(&mut expected, 2 * 0x1_4000_2958);
        expected.extend_from_slice(&[6, 0]);
        assert_eq!(parts[5], expected);
        assert_eq!(parts[6], [0xff, 0x25, 0x22, 0x79, 0x02, 0x00]);
        // Origins 1, 1, 1 of a keyword, an import, and a punctuation token
        // (kinds 0, 5, 14), each the first of its kind and naming no
        // variable seen before, are deltas 1, 1, 1 from 0: zigzag 2, 2, 2.
        assert_eq!(parts[3], [2, 2, 2]);
        // A variable's next token is expected to keep its origin, and the
        // next token of a kind to follow that kind's last origin: origins
        // 5 (v1), 9 (keyword), 5 (v1 again), 10 (keyword) are deltas 5, 9,
        // 0, 1 from 0, 0, 5, 9.
        let lines: Vec<SourceLine> = serde_json::from_str(
            r#"[{"text":"v1 if v1 if","source":null,"tokens":[[0,2,1,5,1,2,1,1],[3,2,0,9,1],[6,2,1,5,1,2,1,1],[9,2,0,10,1]]}]"#,
        )
        .unwrap();
        let parts = encode(&lines).unwrap();
        assert_eq!(parts[3], [10, 18, 0, 2]);
        let decoded = decode(&parts.concat(), 128).unwrap();
        assert_eq!(
            serde_json::to_string(&decoded).unwrap(),
            serde_json::to_string(&lines).unwrap()
        );
    }

    #[test]
    fn values_the_token_text_spells_are_not_stored() {
        // `sub_140002958` spells its entity, address 0x140002958 =
        // 5368719704, and `v12` spells variable 12. A variable token whose
        // text is `v12` but whose ID is 13 keeps its ID, as does an address
        // whose name has uppercase letters.
        let lines: Vec<SourceLine> = serde_json::from_str(
            r#"[
            {"text":"uint64_t sub_140002958() {","source":null,"tokens":[[9,13,4,0,1,2,2,5368719704]]},
            {"text":"    v12 = v12;","source":null,"tokens":[[4,3,1,0,1,2,1,12],[10,3,1,0,1,2,1,13]]},
            {"text":"    SUB_10();","source":null,"tokens":[[4,6,4,0,1,2,2,16]]}
        ]"#,
        )
        .unwrap();
        let parts = encode(&lines).unwrap();
        // Values: only the unspelled variable 13 and the address 16, as a
        // zigzag delta from the last address 5368719704.
        let mut expected = vec![13];
        push_varint(&mut expected, zigzag(16_u64.wrapping_sub(5_368_719_704)));
        assert_eq!(parts[4], expected);
        let decoded = decode(&parts.concat(), 128).unwrap();
        assert_eq!(
            serde_json::to_string(&decoded).unwrap(),
            serde_json::to_string(&lines).unwrap()
        );
        assert_eq!(spelled_value(b"v007", 0, 4, ENTITY_VARIABLE), Some(7));
        assert_eq!(spelled_value(b"loc_ff", 0, 6, ENTITY_ADDRESS), Some(0xff));
        assert_eq!(spelled_value(b"_ff", 0, 3, ENTITY_ADDRESS), None);
        assert_eq!(spelled_value(b"v", 0, 1, ENTITY_VARIABLE), None);
        assert_eq!(spelled_value(b"v1", 1, 5, ENTITY_VARIABLE), None);
        assert_eq!(
            spelled_value(b"v99999999999999999999", 0, 21, ENTITY_VARIABLE),
            None
        );
    }

    #[test]
    fn damaged_chunks_are_rejected_not_misread() {
        let encoded = joined(&encode(&lines()).unwrap());
        assert!(decode(&encoded, 5).is_err());
        for length in 0..encoded.len() {
            assert!(decode(&encoded[..length], 128).is_err(), "length {length}");
        }
        let mut longer = encoded.clone();
        longer.push(0);
        assert!(decode(&longer, 128).is_err());
        let mut version = encoded.clone();
        version[0] = 3;
        assert!(decode(&version, 128).is_err());
        // Any single changed byte either fails or decodes to other lines;
        // the manifest digest is what rejects the latter.
        for position in 0..encoded.len() {
            let mut damaged = encoded.clone();
            damaged[position] ^= 0x41;
            let _ = decode(&damaged, 128);
        }
    }

    #[test]
    fn v4_binary_stack_accesses_and_call_sites_round_trip_and_shrink_extra() {
        let lines = vec![
            SourceLine {
                text: "    v1 = *(uint64_t *)(rsp - 16);".to_owned(),
                source: Some(SourceSpan {
                    address: 0x1_4000_1000,
                    size: 5,
                    bytes: "488b4424f0".to_owned(),
                }),
                call_sites: Vec::new(),
                stack_accesses: vec![
                    StackAccess {
                        kind: StackAccessKind::Read,
                        width_bits: 64,
                        entry_register: StackRegister::Rsp,
                        displacement: -16,
                        base_definition: 3,
                    },
                    StackAccess {
                        kind: StackAccessKind::Write,
                        width_bits: 24, // non-standard width triggers varint path
                        entry_register: StackRegister::ArmR13,
                        displacement: 128,
                        base_definition: 7,
                    },
                ],
                tokens: Vec::new(),
            },
            SourceLine {
                text: "    foo(); bar();".to_owned(),
                source: Some(SourceSpan {
                    address: 0x1_4000_1005,
                    size: 5,
                    bytes: "e810000000".to_owned(),
                }),
                call_sites: vec![
                    // Matches line.source -> encoded in 1 byte!
                    CallSiteEvidence {
                        source: SourceSpan {
                            address: 0x1_4000_1005,
                            size: 5,
                            bytes: "e810000000".to_owned(),
                        },
                        indirect: false,
                        tail: false,
                    },
                    // Distinct hex call site -> shares COLUMN_BYTES!
                    CallSiteEvidence {
                        source: SourceSpan {
                            address: 0x1_4000_100a,
                            size: 6,
                            bytes: "ff1522000000".to_owned(),
                        },
                        indirect: true,
                        tail: true,
                    },
                    // Non-hex call site -> stored in EXTRA UTF-8 fallback.
                    CallSiteEvidence {
                        source: SourceSpan {
                            address: 0x1_4000_1010,
                            size: 2,
                            bytes: "NOTHEX".to_owned(),
                        },
                        indirect: false,
                        tail: true,
                    },
                ],
                stack_accesses: Vec::new(),
                tokens: Vec::new(),
            },
        ];
        let parts = encode(&lines).unwrap();
        assert_eq!(parts[0][0], BINARY_EXTRA_VERSION);
        let extra_len = parts[EXTRA + 1].len();
        let json_len = serde_json::to_vec(&lines[0].stack_accesses).unwrap().len()
            + serde_json::to_vec(&lines[1].call_sites).unwrap().len();
        assert!(
            extra_len * 5 < json_len,
            "expected v4 binary extra ({extra_len} B) to be >5x smaller than JSON ({json_len} B)"
        );
        let encoded = joined(&parts);
        let decoded = decode(&encoded, 128).unwrap();
        assert_eq!(
            serde_json::to_string(&decoded).unwrap(),
            serde_json::to_string(&lines).unwrap()
        );

        // Legacy v3 chunk with JSON stack_accesses and JSON call_sites still decodes.
        let mut legacy_extra = Vec::new();
        let stack_json = serde_json::to_vec(&lines[0].stack_accesses).unwrap();
        push_varint(&mut legacy_extra, stack_json.len() as u64);
        legacy_extra.extend_from_slice(&stack_json);
        let call_json = serde_json::to_vec(&lines[1].call_sites[..1]).unwrap();
        push_varint(&mut legacy_extra, call_json.len() as u64);
        legacy_extra.extend_from_slice(&call_json);
        let mut legacy_structure = Vec::new();
        push_varint(&mut legacy_structure, 1);
        legacy_structure.push(HAS_STACK);
        push_varint(&mut legacy_structure, 1);
        legacy_structure.push(HAS_CALL_SITES);
        let mut legacy_header = vec![CALL_SITE_VERSION];
        push_varint(&mut legacy_header, 2);
        for len in [legacy_structure.len(), 2, 0, 0, 0, 0, legacy_extra.len()] {
            push_varint(&mut legacy_header, len as u64);
        }
        let mut legacy_chunk = legacy_header;
        legacy_chunk.extend_from_slice(&legacy_structure);
        legacy_chunk.extend_from_slice(b"ab");
        legacy_chunk.extend_from_slice(&legacy_extra);
        let legacy_decoded = decode(&legacy_chunk, 128).unwrap();
        assert_eq!(legacy_decoded[0].stack_accesses, lines[0].stack_accesses);
        assert_eq!(legacy_decoded[1].call_sites, lines[1].call_sites[..1]);

        // Hostile v4 chunk with version 4 but no stack/call_sites is rejected.
        let mut fake_v4 = joined(&encode(&super::tests::lines()).unwrap());
        fake_v4[0] = BINARY_EXTRA_VERSION;
        assert!(decode(&fake_v4, 128).is_err());

        // Hostile v4 chunk with inflated stack_accesses count is rejected before allocation.
        let mut oom_extra = Vec::new();
        push_varint(&mut oom_extra, 1_000_000);
        let mut oom_structure = Vec::new();
        push_varint(&mut oom_structure, 1);
        oom_structure.push(HAS_STACK);
        let mut oom_header = vec![BINARY_EXTRA_VERSION];
        push_varint(&mut oom_header, 1);
        for len in [oom_structure.len(), 1, 0, 0, 0, 0, oom_extra.len()] {
            push_varint(&mut oom_header, len as u64);
        }
        let mut oom_chunk = oom_header;
        oom_chunk.extend_from_slice(&oom_structure);
        oom_chunk.push(b'x');
        oom_chunk.extend_from_slice(&oom_extra);
        assert!(decode(&oom_chunk, 128).is_err());

        // Hostile v4 chunk repeating CALL_SAME_AS_SOURCE must be rejected
        // and duplicate matching call sites round-trip safely via delta encoding.
        let dup_source = SourceSpan {
            address: 0x1000,
            size: 5,
            bytes: "e800000000".to_owned(),
        };
        let dup_lines = vec![SourceLine {
            text: "f();".to_owned(),
            source: Some(dup_source.clone()),
            tokens: Vec::new(),
            stack_accesses: Vec::new(),
            call_sites: vec![
                CallSiteEvidence {
                    source: dup_source.clone(),
                    indirect: false,
                    tail: false,
                },
                CallSiteEvidence {
                    source: dup_source.clone(),
                    indirect: true,
                    tail: false,
                },
            ],
        }];
        let dup_encoded = joined(&encode(&dup_lines).unwrap());
        let dup_decoded = decode(&dup_encoded, 128).unwrap();
        assert_eq!(dup_decoded[0].call_sites, dup_lines[0].call_sites);

        // Craft a raw v4 chunk with 2 CALL_SAME_AS_SOURCE bytes on one line.
        let mut amp_extra = Vec::new();
        push_varint(&mut amp_extra, 2);
        amp_extra.push(CALL_SAME_AS_SOURCE);
        amp_extra.push(CALL_SAME_AS_SOURCE);
        amp_extra.extend_from_slice(&[0, 0, 0, 0]);
        let mut amp_source = Vec::new();
        push_varint(&mut amp_source, zigzag(0x1000));
        push_varint(&mut amp_source, 5);
        push_varint(&mut amp_source, zigzag(0));
        let amp_bytes = vec![0xe8, 0, 0, 0, 0];
        let mut amp_structure = Vec::new();
        push_varint(&mut amp_structure, 1);
        amp_structure.push(HAS_SOURCE | HAS_CALL_SITES);
        let mut amp_header = vec![BINARY_EXTRA_VERSION];
        push_varint(&mut amp_header, 1);
        for len in [
            amp_structure.len(),
            1,
            amp_source.len(),
            0,
            0,
            amp_bytes.len(),
            amp_extra.len(),
        ] {
            push_varint(&mut amp_header, len as u64);
        }
        let mut amp_chunk = amp_header;
        amp_chunk.extend_from_slice(&amp_structure);
        amp_chunk.push(b'x');
        amp_chunk.extend_from_slice(&amp_source);
        amp_chunk.extend_from_slice(&amp_bytes);
        amp_chunk.extend_from_slice(&amp_extra);
        assert!(
            decode(&amp_chunk, 128).is_err(),
            "duplicate CALL_SAME_AS_SOURCE must be rejected"
        );
    }

    #[test]
    fn layout_v5_omits_tokens_compacts_contiguous_spans_and_rejects_hostile() {
        let mut lines = lines();
        lines.push(SourceLine {
            text: "    next_insn();".to_owned(),
            source: Some(SourceSpan {
                address: 5368719702,
                size: 2,
                bytes: "90c3".to_owned(),
            }),
            call_sites: vec![CallSiteEvidence {
                source: SourceSpan {
                    address: 5368719702,
                    size: 2,
                    bytes: "90c3".to_owned(),
                },
                indirect: false,
                tail: true,
            }],
            stack_accesses: vec![StackAccess {
                kind: StackAccessKind::Write,
                entry_register: StackRegister::Rsp,
                displacement: -16,
                width_bits: 64,
                base_definition: 0,
            }],
            tokens: Vec::new(),
        });
        let parts_v4 = encode(&lines).unwrap();
        let parts_v5 = encode_without_tokens(&lines).unwrap();
        // Layout 5 leaves ORIGINS and VALUES completely empty.
        assert!(parts_v5[3].is_empty());
        assert!(parts_v5[4].is_empty());
        let raw_v4 = joined(&parts_v4);
        let raw_v5 = joined(&parts_v5);
        assert!(raw_v5.len() < raw_v4.len());

        // Encoding 2 accepts v5, encoding 1 rejects v5; encoding 2 rejects v4.
        assert!(decode_with_encoding(&raw_v5, LINE_ENCODING, 128).is_err());
        assert!(decode_with_encoding(&raw_v4, LINE_ENCODING_DERIVED_TOKENS, 128).is_err());

        let decoded = decode_with_encoding(&raw_v5, LINE_ENCODING_DERIVED_TOKENS, 128).unwrap();
        assert_eq!(decoded.len(), lines.len());
        for (actual, expected) in decoded.iter().zip(&lines) {
            assert_eq!(actual.text, expected.text);
            assert_eq!(actual.source, expected.source);
            assert_eq!(actual.call_sites, expected.call_sites);
            assert_eq!(actual.stack_accesses, expected.stack_accesses);
            assert!(actual.tokens.is_empty());
        }

        // Hostile v5: HAS_TOKENS flag rejected, SOURCE_CONTIGUOUS without HAS_SOURCE rejected,
        // non-minimal varint rejected, trailing byte rejected.
        let mut bad_flags = vec![
            DERIVED_TOKENS_VERSION,
            1,
            2,
            1,
            0,
            0,
            0,
            1,
            HAS_TOKENS,
            b'x',
        ];
        assert!(decode_with_encoding(&bad_flags, LINE_ENCODING_DERIVED_TOKENS, 128).is_err());
        bad_flags[8] = SOURCE_CONTIGUOUS;
        assert!(decode_with_encoding(&bad_flags, LINE_ENCODING_DERIVED_TOKENS, 128).is_err());
        bad_flags[8] = SOURCE_LEN_DIFFERS | HAS_SOURCE | TEXT_BYTES;
        assert!(decode_with_encoding(&bad_flags, LINE_ENCODING_DERIVED_TOKENS, 128).is_err());
        let non_minimal = vec![DERIVED_TOKENS_VERSION, 0x80, 0x00, 0, 0, 0, 0, 0];
        assert!(decode_with_encoding(&non_minimal, LINE_ENCODING_DERIVED_TOKENS, 128).is_err());
        let mut trailing = raw_v5;
        trailing.push(0);
        assert!(decode_with_encoding(&trailing, LINE_ENCODING_DERIVED_TOKENS, 128).is_err());
    }
}
