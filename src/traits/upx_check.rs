//! Whether the program inside a UPX file is still there in full: the packed
//! data is unpacked in memory and compared with the two Adler-32 sums and the
//! lengths the packer wrote down.

use anyhow::{Context, Result, bail, ensure};
use serde_json::json;

use super::{Criterion, Evidence, Finding, Kind, Subject, be32, le32};
use crate::pbzx_xz::raw_lzma;

pub const CRITERION: Criterion = Criterion {
    id: "upx-check",
    title: "whether a UPX program can be recovered in full (headers, method, filter, checksums, version)",
    kinds: &[Kind::Pe, Kind::Elf, Kind::MachO],
    run,
};

const WHOLE: &str = "UPX: packed program intact";
const DAMAGED: &str = "UPX: packed program damaged or changed";

/// Length of the pack header in all formats read here.
const HEADER: usize = 32;
/// Where the pack header of a PE file is looked for.
const REACH: u64 = 0x1_0000;
/// Most bytes before the end of an ELF or Mach-O file the pack header is at.
const TAIL: u64 = 0x1_0000;
const MAX_FILE: u64 = 512 << 20;
const MAX_UNPACKED: usize = 1 << 30;
const MAX_BLOCKS: usize = 1 << 16;

struct Header {
    at: u64,
    version: u8,
    format: u8,
    method: u8,
    level: u8,
    unpacked_sum: u32,
    packed_sum: u32,
    unpacked: usize,
    packed: usize,
    file_size: u32,
    filter: u8,
    sound: bool,
}

impl Header {
    fn read(raw: &[u8], at: u64, big: bool) -> Self {
        let word = |place: usize| {
            if big {
                be32(&raw[place..])
            } else {
                le32(&raw[place..])
            }
        };
        let sum = raw[4..31].iter().map(|b| u32::from(*b)).sum::<u32>() % 251;
        Self {
            at,
            version: raw[4],
            format: raw[5],
            method: raw[6],
            level: raw[7],
            unpacked_sum: word(8),
            packed_sum: word(12),
            unpacked: word(16) as usize,
            packed: word(20) as usize,
            file_size: word(24),
            filter: raw[28],
            sound: sum == u32::from(raw[31]),
        }
    }
}

/// What was compared, and what did not hold.
#[derive(Default)]
struct Outcome {
    problems: Vec<String>,
    evidence: Vec<Evidence>,
    blocks: usize,
    filters: Vec<u8>,
    unpacked: usize,
    original: Option<String>,
}

fn run(subject: &Subject) -> Result<Vec<Finding>> {
    match subject.kind() {
        Kind::Pe => windows(subject),
        _ => unix(subject),
    }
}

fn finding(subject: &Subject, header: &Header, mut outcome: Outcome) -> Result<Finding> {
    if !header.sound {
        outcome
            .problems
            .insert(0, "the checksum of the pack header is wrong".to_owned());
    }
    let version = release(subject, header.at)?;
    let mut evidence = vec![Evidence::at("UPX! pack header", header.at)];
    if let Some((text, at)) = &version {
        evidence.push(Evidence::at(format!("version text {text}"), *at));
    }
    evidence.append(&mut outcome.evidence);
    let whole = outcome.problems.is_empty();
    let name = if whole { WHOLE } else { DAMAGED };
    let filters: Vec<String> = outcome
        .filters
        .iter()
        .map(|filter| format!("{filter:#04x}"))
        .collect();
    Ok(Finding::observed(name, evidence).with(json!({
        "recoverable": whole,
        "problems": outcome.problems,
        "upx_version": version.map(|(text, _)| text),
        "header_version": header.version,
        "format": header.format,
        "method": method_name(header.method),
        "level": header.level,
        "filters": filters,
        "blocks": outcome.blocks,
        "unpacked_bytes": outcome.unpacked,
        "original_file_size": header.file_size,
        "original_program": outcome.original,
    })))
}

/// `5.31` and a zero in front of the header, as newer releases write it, or
/// the sentence they leave in the loader.
fn release(subject: &Subject, header: u64) -> Result<Option<(String, u64)>> {
    let is_version = |text: &[u8]| {
        text.len() == 4
            && text[1] == b'.'
            && [0, 2, 3].iter().all(|&place| text[place].is_ascii_digit())
    };
    if let Some(at) = header.checked_sub(5) {
        let raw = subject.need(at, 5, "UPX version")?;
        if raw[4] == 0 && is_version(&raw[..4]) {
            return Ok(Some((String::from_utf8_lossy(&raw[..4]).into_owned(), at)));
        }
    }
    let words = b"$Id: UPX ";
    if let Some(at) = subject.find(&[words])?[0] {
        let at = at + words.len() as u64;
        if let Some(raw) = subject.bytes(at, 4)?
            && is_version(&raw)
        {
            return Ok(Some((String::from_utf8_lossy(&raw).into_owned(), at)));
        }
    }
    Ok(None)
}

fn method_name(method: u8) -> String {
    match method {
        2..=4 => "NRV2B".to_owned(),
        5..=7 => "NRV2D".to_owned(),
        8..=10 => "NRV2E".to_owned(),
        14 => "LZMA".to_owned(),
        15 => "deflate".to_owned(),
        16 => "zstd".to_owned(),
        other => format!("method {other}"),
    }
}

/// Is the method one that this file can unpack?
fn readable(method: u8) -> bool {
    matches!(method, 2 | 3 | 5 | 6 | 8 | 9 | 14)
}

fn windows(subject: &Subject) -> Result<Vec<Finding>> {
    let report = subject.pe()?.context("not a PE file")?;
    let layout = match &report.layout {
        Some(layout) if report.status != "failed" => layout,
        _ => bail!("PE headers: {}", report.diagnostics.join("; ")),
    };
    let named: Vec<&crate::pe_header::SectionHeader> = layout
        .sections
        .iter()
        .filter(|section| matches!(section.name.as_str(), "UPX0" | "UPX1"))
        .collect();
    let mut from = 0;
    let mut unsound = None;
    let header = loop {
        let Some(at) = subject.find_in(from, REACH, &[b"UPX!"])?[0] else {
            break unsound;
        };
        from = at + 1;
        let Some(raw) = subject.bytes(at, HEADER)? else {
            break unsound;
        };
        let header = Header::read(&raw, at, false);
        // The program formats of PE files: x86, ARM, x86-64, ARM64.
        if !matches!(header.format, 9 | 21 | 36 | 37..=44) {
            continue;
        }
        if header.sound {
            break Some(header);
        }
        if named.len() > 1 && unsound.is_none() {
            unsound = Some(header);
        }
    };
    let Some(header) = header else {
        if named.len() < 2 {
            return Ok(Vec::new());
        }
        // The names are there and the header is not: nothing says any more
        // how the data is packed.
        let evidence = named
            .iter()
            .map(|section| {
                Evidence::at(
                    format!("section {} without a pack header", section.name),
                    u64::from(section.raw_offset),
                )
            })
            .collect();
        return Ok(vec![Finding::inferred(DAMAGED, evidence).with(json!({
            "recoverable": false,
            "problems": ["no pack header"],
        }))]);
    };
    let mut outcome = Outcome {
        blocks: 1,
        ..Outcome::default()
    };
    if header.filter != 0 {
        outcome.filters.push(header.filter);
    }
    let start = header.at + HEADER as u64;
    outcome
        .evidence
        .push(Evidence::at("start of the packed data", start));
    if header.unpacked > MAX_UNPACKED {
        outcome.problems.push(format!(
            "the header asks for {} unpacked bytes",
            header.unpacked
        ));
        return Ok(vec![finding(subject, &header, outcome)?]);
    }
    let Some(packed) = subject.bytes(start, header.packed)? else {
        outcome.problems.push(format!(
            "{} packed bytes do not fit into the file",
            header.packed
        ));
        return Ok(vec![finding(subject, &header, outcome)?]);
    };
    if adler(1, &packed) != header.packed_sum {
        outcome
            .problems
            .push("the checksum of the packed data is wrong".to_owned());
    }
    ensure!(
        readable(header.method),
        "UPX data packed with {} is not read",
        method_name(header.method)
    );
    match unpack(header.method, &packed, header.unpacked) {
        Err(error) => outcome.problems.push(format!("unpacking failed: {error}")),
        Ok(plain) => {
            outcome.unpacked = plain.len();
            if adler(1, &plain) != header.unpacked_sum {
                outcome
                    .problems
                    .push("the checksum of the unpacked data is wrong".to_owned());
            }
            match original_pe(&plain) {
                Some(text) => outcome.original = Some(text),
                None => outcome
                    .problems
                    .push("the unpacked data holds no original PE header".to_owned()),
            }
        }
    }
    Ok(vec![finding(subject, &header, outcome)?])
}

/// The last four unpacked bytes point at the PE header the packer kept.
fn original_pe(plain: &[u8]) -> Option<String> {
    let at = le32(plain.get(plain.len().checked_sub(4)?..)?) as usize;
    let head = plain.get(at..at.checked_add(24)?)?;
    let sections = u16::from_le_bytes([head[6], head[7]]);
    let machine = u16::from_le_bytes([head[4], head[5]]);
    (head[..4] == *b"PE\0\0" && (1..=96).contains(&sections))
        .then(|| format!("PE header for machine {machine:#06x} with {sections} sections"))
}

/// One packed piece of an ELF or Mach-O file.
struct Block {
    at: u64,
    unpacked: usize,
    packed: usize,
    method: u8,
    filter: u8,
    parameter: u8,
}

fn unix(subject: &Subject) -> Result<Vec<Finding>> {
    let head = subject.need(0, 8, "header")?;
    let elf = subject.kind() == Kind::Elf;
    if head[..4] == [0xca, 0xfe, 0xba, 0xbe] {
        // The packer writes thin files. What was put together from them
        // afterwards has a header somewhere inside.
        let mut from = 0;
        while let Some(at) = subject.find_in(from, subject.size(), &[b"UPX!"])?[0] {
            from = at + 1;
            let Some(raw) = subject.bytes(at, HEADER)? else {
                break;
            };
            let header = Header::read(&raw, at, false);
            ensure!(
                !(header.sound && macho_format(header.format)),
                "pack header at {at:#x} in a universal file, whose slices are not looked at"
            );
        }
        return Ok(Vec::new());
    }
    let big = elf && head[5] == 2;
    let mut from = subject.size().saturating_sub(TAIL);
    let mut header = None;
    while let Some(at) = subject.find_in(from, subject.size(), &[b"UPX!"])?[0] {
        from = at + 1;
        let Some(raw) = subject.bytes(at, HEADER)? else {
            break;
        };
        let next = Header::read(&raw, at, big);
        let format = if elf {
            matches!(next.format, 10 | 12 | 19 | 20 | 22..=24 | 30..=36 | 39..=42 | 132..=140)
        } else {
            macho_format(next.format)
        };
        if format && next.sound {
            header = Some(next);
        }
    }
    let Some(header) = header else {
        return without_header(subject, elf);
    };
    ensure!(subject.size() <= MAX_FILE, "a file over {MAX_FILE} bytes");
    let word = |raw: &[u8]| if big { be32(raw) } else { le32(raw) };
    // Behind the header: where the list of packed pieces begins.
    let place = subject.need(header.at + HEADER as u64, 4, "UPX overlay offset")?;
    let list = u64::from(word(&place));
    let mut outcome = Outcome::default();
    let loader = match list.checked_sub(12) {
        Some(at) if list < subject.size() => subject.need(at, 12, "UPX loader header")?,
        _ => {
            outcome
                .problems
                .push(format!("the packed pieces are said to be at {list:#x}"));
            return Ok(vec![finding(subject, &header, outcome)?]);
        }
    };
    outcome
        .evidence
        .push(Evidence::at("UPX loader header", list - 12));
    if loader[4..8] != *b"UPX!" {
        outcome
            .problems
            .push("the loader header lost its mark UPX!".to_owned());
    }
    let size = [loader[8], loader[9]];
    let size = u64::from(if big {
        u16::from_be_bytes(size)
    } else {
        u16::from_le_bytes(size)
    });
    let program = subject.need(list, 12, "UPX program header")?;
    let wanted = word(&program[4..]) as usize;
    if wanted != header.file_size as usize {
        outcome.problems.push(format!(
            "two headers disagree about the original size: {wanted} and {}",
            header.file_size
        ));
    }
    let blocks = match pieces(subject, list + 12, size, wanted, big)? {
        Ok(blocks) => blocks,
        Err(problem) => {
            outcome.problems.push(problem);
            return Ok(vec![finding(subject, &header, outcome)?]);
        }
    };
    outcome.blocks = blocks.len();
    if let Some(first) = blocks.first() {
        let what = format!("first of {} packed pieces", blocks.len());
        outcome.evidence.push(Evidence::at(what, first.at));
    }
    let (mut packed_sum, mut plain_sum) = (1, 1);
    for (index, block) in blocks.iter().enumerate() {
        let packed = subject.need(block.at, block.packed, "UPX piece")?;
        packed_sum = adler(packed_sum, &packed);
        let mut plain = if block.packed == block.unpacked {
            packed
        } else {
            ensure!(
                readable(block.method),
                "UPX data packed with {} is not read",
                method_name(block.method)
            );
            match unpack(block.method, &packed, block.unpacked) {
                Ok(plain) => plain,
                Err(error) => {
                    outcome
                        .problems
                        .push(format!("unpacking piece {} failed: {error}", index + 1));
                    break;
                }
            }
        };
        if block.filter != 0 && !outcome.filters.contains(&block.filter) {
            outcome.filters.push(block.filter);
        }
        // The sum is of the program as it was, not as it was packed.
        unfilter(block.filter, block.parameter, &mut plain)?;
        plain_sum = adler(plain_sum, &plain);
        outcome.unpacked += plain.len();
        if index == 0 {
            outcome.original = original_unix(&plain, elf);
            if outcome.original.is_none() {
                outcome
                    .problems
                    .push("the first piece is no original program header".to_owned());
            }
        }
    }
    if outcome.unpacked == wanted {
        if packed_sum != header.packed_sum {
            outcome
                .problems
                .push("the checksum of the packed data is wrong".to_owned());
        }
        if plain_sum != header.unpacked_sum {
            outcome
                .problems
                .push("the checksum of the unpacked data is wrong".to_owned());
        }
    }
    Ok(vec![finding(subject, &header, outcome)?])
}

fn macho_format(format: u8) -> bool {
    matches!(format, 28 | 29 | 32..=37 | 131..=138)
}

/// UPX leaves its mark behind the program headers of an ELF file too. When
/// only that one is left, the header with the sums was removed.
fn without_header(subject: &Subject, elf: bool) -> Result<Vec<Finding>> {
    if !elf {
        return Ok(Vec::new());
    }
    let head = subject.need(0, 52, "ELF header")?;
    let big = head[5] == 2;
    let half = |at: usize| {
        let raw = [head[at], head[at + 1]];
        u64::from(if big {
            u16::from_be_bytes(raw)
        } else {
            u16::from_le_bytes(raw)
        })
    };
    let end = if head[4] == 2 {
        let head = subject.need(0, 64, "ELF header")?;
        let half = |at: usize| {
            let raw = [head[at], head[at + 1]];
            u64::from(if big {
                u16::from_be_bytes(raw)
            } else {
                u16::from_le_bytes(raw)
            })
        };
        64 + half(54) * half(56)
    } else {
        52 + half(42) * half(44)
    };
    if subject.bytes(end + 4, 4)?.as_deref() != Some(b"UPX!") {
        return Ok(Vec::new());
    }
    let evidence = Evidence::at("UPX! behind the program headers, no pack header", end + 4);
    Ok(vec![Finding::inferred(DAMAGED, vec![evidence]).with(
        json!({ "recoverable": false, "problems": ["no pack header with a right checksum"] }),
    )])
}

/// The packed pieces. They stand one behind the other; in an ELF file the
/// loader can lie between them, on a multiple of four. The list ends with an
/// empty piece that has the mark, and the lengths add up to the file.
fn pieces(
    subject: &Subject,
    start: u64,
    loader: u64,
    wanted: usize,
    big: bool,
) -> Result<std::result::Result<Vec<Block>, String>> {
    let (mut blocks, end) = chain(subject, start, big)?;
    if total(&blocks) == wanted && ends(subject, end)? {
        return Ok(Ok(blocks));
    }
    while !blocks.is_empty() {
        let past = blocks
            .last()
            .map_or(start, |last| last.at + last.packed as u64);
        let next = past.next_multiple_of(4) + loader;
        let (rest, end) = chain(subject, next, big)?;
        if !rest.is_empty() && total(&blocks) + total(&rest) == wanted && ends(subject, end)? {
            blocks.extend(rest);
            return Ok(Ok(blocks));
        }
        // What looked like one more piece may already be the loader.
        blocks.pop();
    }
    Ok(Err(format!(
        "the packed pieces do not add up to {wanted} bytes"
    )))
}

fn total(blocks: &[Block]) -> usize {
    blocks
        .iter()
        .fold(0, |sum, block| sum.saturating_add(block.unpacked))
}

fn ends(subject: &Subject, at: u64) -> Result<bool> {
    Ok(subject.bytes(at, 8)?.as_deref() == Some(b"\0\0\0\0UPX!"))
}

fn chain(subject: &Subject, start: u64, big: bool) -> Result<(Vec<Block>, u64)> {
    let mut blocks = Vec::new();
    let mut at = start;
    while let Some(raw) = subject.bytes(at, 12)? {
        let word = |place: usize| {
            if big {
                be32(&raw[place..])
            } else {
                le32(&raw[place..])
            }
        };
        let (unpacked, packed) = (word(0) as usize, word(4) as usize);
        let past = at + 12 + packed as u64;
        if packed == 0 || packed > unpacked || unpacked > MAX_UNPACKED || past > subject.size() {
            break;
        }
        ensure!(
            blocks.len() < MAX_BLOCKS,
            "more than {MAX_BLOCKS} packed pieces"
        );
        blocks.push(Block {
            at: at + 12,
            unpacked,
            packed,
            method: raw[8],
            filter: raw[9],
            parameter: raw[10],
        });
        at = past;
    }
    Ok((blocks, at))
}

fn original_unix(plain: &[u8], elf: bool) -> Option<String> {
    let head = plain.get(..20)?;
    if elf {
        let class = match head[4] {
            1 => 32,
            2 => 64,
            _ => return None,
        };
        return head
            .starts_with(b"\x7fELF")
            .then(|| format!("ELF{class} program header"));
    }
    let bits = match le32(head) {
        0xfeed_facf => 64,
        0xfeed_face => 32,
        _ => return None,
    };
    Some(format!("{bits}-bit Mach-O header"))
}

/// Before packing, the distance in a call or jump is made the place it goes to
/// within the piece, as equal targets pack better. This turns it back.
fn unfilter(filter: u8, mark: u8, code: &mut [u8]) -> Result<()> {
    match filter {
        0 => {}
        // x86: calls, jumps, and with the last filter the conditional jumps
        // too. A place that was changed is big-endian and begins with `mark`.
        0x24..=0x26 | 0x49 => {
            let mut at = 0;
            while at + 5 <= code.len() {
                let field = match code[at] {
                    0xe8 if filter != 0x25 => at + 1,
                    0xe9 if filter != 0x24 => at + 1,
                    0x0f if filter == 0x49 && code[at + 1] & 0xf0 == 0x80 => at + 2,
                    _ => 0,
                };
                if field == 0 || field + 4 > code.len() || code[field] != mark {
                    at += 1;
                    continue;
                }
                let place = be32(&code[field..]) & 0x00ff_ffff;
                let distance = place.wrapping_sub(field as u32);
                code[field..field + 4].copy_from_slice(&distance.to_le_bytes());
                at = field + 4;
            }
        }
        // ARM: BL. ARM64: B and BL. Both count in instructions.
        0x50 | 0x52 => {
            let field: u32 = if filter == 0x50 {
                0x00ff_ffff
            } else {
                0x03ff_ffff
            };
            for (index, word) in code.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let value = u32::from_le_bytes(*word);
                let branch = if filter == 0x50 {
                    value >> 24 == 0xeb
                } else {
                    value & 0x7c00_0000 == 0x1400_0000
                };
                if branch {
                    let distance = value.wrapping_sub(index as u32) & field;
                    *word = (value & !field | distance).to_le_bytes();
                }
            }
        }
        other => bail!("UPX data changed by filter {other:#04x} is not read"),
    }
    Ok(())
}

/// Adler-32 (RFC 1950), going on from `sum`; 1 begins a new one.
fn adler(sum: u32, bytes: &[u8]) -> u32 {
    let (mut low, mut high) = (sum & 0xffff, sum >> 16);
    // So many bytes cannot overflow 32 bits before the remainder is taken.
    for part in bytes.chunks(5552) {
        for byte in part {
            low += u32::from(*byte);
            high += low;
        }
        low %= 65_521;
        high %= 65_521;
    }
    high << 16 | low
}

fn unpack(method: u8, packed: &[u8], length: usize) -> Result<Vec<u8>> {
    if method == 14 {
        // Two bytes in front: the three parameters of LZMA.
        let [first, second, data @ ..] = packed else {
            bail!("no LZMA parameters");
        };
        let (position, literal, context) = (first & 7, second >> 4, second & 15);
        ensure!(
            position <= 4 && literal <= 4 && context <= 8 && first >> 3 == literal + context,
            "LZMA parameters {first:#04x} {second:#04x}"
        );
        return Ok(raw_lzma(
            u32::from(context),
            u32::from(literal),
            u32::from(position),
            data,
            length,
        )?);
    }
    let words = matches!(method, 2 | 5 | 8);
    let mut bits = Bits {
        data: packed,
        at: 0,
        word: 0,
        left: 0,
        words,
    };
    let plain = match method {
        2 | 3 => nrv(&mut bits, length, Coding::B),
        5 | 6 => nrv(&mut bits, length, Coding::D),
        _ => nrv(&mut bits, length, Coding::E),
    }?;
    ensure!(
        plain.len() == length,
        "{} bytes came out instead of {length}",
        plain.len()
    );
    ensure!(
        bits.at == packed.len(),
        "{} packed bytes are left over",
        packed.len() - bits.at
    );
    Ok(plain)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Coding {
    B,
    D,
    E,
}

/// Control bits, highest first, from bytes or little-endian words that stand
/// between the literal bytes.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    word: u32,
    left: u32,
    words: bool,
}

impl Bits<'_> {
    fn byte(&mut self) -> Result<u8> {
        let byte = *self.data.get(self.at).context("the packed data ends")?;
        self.at += 1;
        Ok(byte)
    }

    fn bit(&mut self) -> Result<u32> {
        if self.left == 0 {
            if self.words {
                let raw = self
                    .data
                    .get(self.at..self.at + 4)
                    .context("the packed data ends")?;
                self.word = le32(raw);
                self.at += 4;
                self.left = 32;
            } else {
                self.word = u32::from(self.byte()?) << 24;
                self.left = 8;
            }
        }
        let bit = self.word >> 31;
        self.word <<= 1;
        self.left -= 1;
        Ok(bit)
    }

    /// `value` with one more bit behind it.
    fn push(&mut self, value: u32) -> Result<u32> {
        ensure!(value < 1 << 30, "a number in the packed data is too large");
        Ok(value << 1 | self.bit()?)
    }
}

/// The three NRV2 codings: runs of literals and copies, whose distances and
/// lengths are written in bits. They differ in how these two are mixed.
fn nrv(bits: &mut Bits, length: usize, coding: Coding) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Vec::new();
    let mut last = 1u32;
    loop {
        while bits.bit()? == 1 {
            ensure!(out.len() < length, "more bytes come out than announced");
            out.push(bits.byte()?);
        }
        let mut high = 1;
        loop {
            high = bits.push(high)?;
            if bits.bit()? == 1 {
                break;
            }
            if coding != Coding::B {
                high = bits.push(high - 1)?;
            }
        }
        // The last distance again, or a new one; the later codings keep the
        // first bit of the length in the lowest bit of a new one, inverted.
        let mut size;
        if high == 2 {
            size = if coding == Coding::B { 0 } else { bits.bit()? };
        } else {
            ensure!(high < 0x0100_0003, "a distance is too large");
            let value = (high - 3) << 8 | u32::from(bits.byte()?);
            if value == u32::MAX {
                return Ok(out);
            }
            if coding == Coding::B {
                size = 0;
                last = value + 1;
            } else {
                size = !value & 1;
                last = (value >> 1) + 1;
            }
        }
        let base = match coding {
            Coding::B | Coding::D => {
                if coding == Coding::B {
                    size = bits.bit()?;
                }
                size = bits.push(size)?;
                if size == 0 { 2 } else { 0 }
            }
            Coding::E if size == 1 => {
                size = 1 + bits.bit()?;
                0
            }
            Coding::E if bits.bit()? == 1 => {
                size = 3 + bits.bit()?;
                0
            }
            Coding::E => 3,
        };
        if base != 0 {
            size = 1;
            loop {
                size = bits.push(size)?;
                if bits.bit()? == 1 {
                    break;
                }
            }
            size += base;
        }
        let far = if coding == Coding::B { 0xd00 } else { 0x500 };
        let count = size as usize + 1 + usize::from(last > far);
        let from = out
            .len()
            .checked_sub(last as usize)
            .context("a copy from before the start")?;
        ensure!(
            count <= length - out.len(),
            "more bytes come out than announced"
        );
        for place in from..from + count {
            out.push(out[place]);
        }
    }
}
