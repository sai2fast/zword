//! Plain DOS MZ programs: real-mode 16-bit x86 with no NE, LE, LX or PE part.
//!
//! An MZ header names no segments. It only lists the places that hold a
//! segment number the loader adjusts. Those numbers are the program's
//! segments, and how each is used tells code from data: a segment that known
//! code reaches with a far call or jump is code, and every other one is data.
//! A call to a jump slot, which the program fills in at run time in its data
//! segment, does not count.
//! Data is not executable, so a table there is never decoded as instructions.
//!
//! The program is addressed as if DOS had loaded it at paragraph
//! [`LOAD_PARAGRAPH`]: `segment:offset` is the address
//! `(segment << 16) | offset`. Each segment then has its own 64 KiB window,
//! as in an NE module ([`crate::ne`]), and 16-bit branches stay inside it.
//!
//! ```mermaid
//! flowchart LR
//!     H[MZ header] --> R[relocated segment words]
//!     R --> B[segment bases]
//!     E[entry CS] --> C[code segments]
//!     B --> C
//!     C -->|far calls and jumps| C
//! ```

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

use anyhow::{Context, Result, ensure};
use iced_x86::{Decoder, DecoderOptions, Mnemonic, Register};

use crate::ne::NeRelocation;

/// The image format name of a plain DOS MZ program.
pub const FORMAT: &str = "mz";

/// The paragraph the program image is placed at. Ghidra uses the same one,
/// and no address of the program is 0.
pub const LOAD_PARAGRAPH: u16 = 0x1000;

/// The paragraph of the program segment prefix, which DOS puts right before
/// the program and into `ds` when it starts.
pub(crate) const PSP_PARAGRAPH: u16 = LOAD_PARAGRAPH - 0x10;

/// The bytes of the fixed MZ header.
const HEADER_BYTES: usize = 0x1c;

/// The most bytes of program image: what lies between the load paragraph and
/// the end of the real-mode address space.
const MAX_IMAGE_BYTES: u64 = 0xf_0000;

/// The size of one segment's window.
const WINDOW_BYTES: u32 = 0x1_0000;

/// Initial CS values from this one up count down from the load paragraph, as
/// in programs converted from `.COM` files (CS = -10h, IP = 100h).
const FIRST_NEGATIVE_SEGMENT: u16 = 0xf000;

/// How far a segment may run past the next base. A linker packs segments
/// without padding, and a base is the paragraph its first byte lies in, so
/// the bytes before that one still belong to the segment before.
const SHARED_BYTES: u32 = 15;

/// Windows accepts no new-style header at this file offset or later. A larger
/// value at 0x3c is other data, such as the text a packer leaves there.
const NEW_HEADER_LIMIT: u32 = 0x1000_0000;

/// Instructions read from the entry point for the first load of `ds` and `ss`.
const STARTUP_INSTRUCTIONS: usize = 64;

/// The most bytes of one x86 instruction.
const MAX_INSTRUCTION_BYTES: usize = 15;

/// The opcode of `call far ptr16:16`.
const FAR_CALL: u8 = 0x9a;

/// The opcode of `jmp far ptr16:16`.
const FAR_JUMP: u8 = 0xea;

/// The checked fields of an MZ header.
#[derive(Debug, Clone, Copy)]
struct Header {
    /// File offset of the program image, in bytes.
    image_start: u64,
    /// Bytes of the program image stored in the file.
    image_size: u32,
    /// Bytes of memory the program needs after its image.
    extra_memory: u32,
    /// Initial CS, relative to the load paragraph.
    entry_segment: u16,
    /// Initial IP.
    entry_offset: u16,
    /// File offset of the relocation table.
    relocation_table: u64,
    /// Entries in the relocation table, each an `offset:segment` pair.
    relocation_count: u16,
}

/// One segment of the program: the bytes from its base to the next base, and
/// the rest of the paragraph that base starts in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// The segment number, with [`LOAD_PARAGRAPH`] added.
    pub paragraph: u16,
    /// The offset of the segment's first mapped byte. It is 0 except for an
    /// entry segment that starts before the program image.
    pub offset: u16,
    /// Where the segment's first mapped byte is in the program image.
    image_offset: u32,
    /// Bytes of the segment stored in the file.
    pub file_size: u32,
    /// Bytes of the segment in memory, never less than [`Self::file_size`].
    pub memory_size: u32,
    /// Whether the program's entry or a far transfer of known code leads here,
    /// other than to a jump slot in the program's data segment.
    pub is_code: bool,
}

impl Segment {
    /// The address of the first mapped byte.
    #[must_use]
    pub fn address(&self) -> u64 {
        linear(self.paragraph, self.offset)
    }

    /// Whether the file stores a byte for `offset` of this segment.
    fn stores(&self, offset: u16) -> bool {
        offset
            .checked_sub(self.offset)
            .is_some_and(|distance| u32::from(distance) < self.file_size)
    }
}

/// A parsed DOS program.
#[derive(Debug, Clone)]
pub struct Program {
    /// The segments, in the order of their bytes. Their addresses are
    /// disjoint; neighbours share up to 15 bytes of the file.
    pub segments: Vec<Segment>,
    /// The address of the entry point. A code segment always holds it.
    pub entry: u64,
    /// The targets of the relocated far calls and jumps in code segments, by
    /// the address of the inline far pointer.
    pub far_transfers: BTreeMap<u64, NeRelocation>,
    /// The other relocated segment numbers in code segments, by address, with
    /// [`LOAD_PARAGRAPH`] added.
    pub segment_words: BTreeMap<u64, u16>,
    /// Entries in the relocation table.
    pub relocation_count: u16,
    /// File offset of the program image, in bytes.
    pub image_start: u64,
    /// Bytes of the image that lie more than 64 KiB after the last segment
    /// base before them. No segment maps them.
    pub unmapped_bytes: u32,
    /// Bytes of the file after the program image (overlays or appended data).
    pub trailing_bytes: u64,
}

impl Program {
    /// The file offset of a segment's first mapped byte.
    #[must_use]
    pub fn file_offset(&self, segment: &Segment) -> u64 {
        self.image_start + u64::from(segment.image_offset)
    }
}

/// The address of `segment:offset`.
pub(crate) fn linear(segment: u16, offset: u16) -> u64 {
    (u64::from(segment) << 16) | u64::from(offset)
}

/// The little-endian word at `at`, when `bytes` holds it.
fn word(bytes: &[u8], at: usize) -> Option<u16> {
    let bytes = bytes.get(at..at.checked_add(2)?)?;

    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Whether the file is a plain DOS program this module opens. Only the header
/// is read.
///
/// A header that names a new-style header (`e_lfanew`) by the usual
/// convention, a relocation table at 0x40 or later, is not a plain program:
/// it is a PE, possibly a damaged one, and stays with the PE reader.
///
/// # Errors
///
/// When the file cannot be read.
pub fn probe(source: &mut (impl Read + Seek)) -> Result<bool> {
    let length = source.seek(SeekFrom::End(0))?;
    source.seek(SeekFrom::Start(0))?;
    let mut bytes = Vec::with_capacity(0x40);
    source.by_ref().take(0x40).read_to_end(&mut bytes)?;

    Ok(!names_new_header(source, &bytes, length)? && parse_header(&bytes, length).is_ok())
}

/// Whether `bytes`, the start of the file, lead to a new-style header.
fn names_new_header(source: &mut (impl Read + Seek), bytes: &[u8], length: u64) -> Result<bool> {
    let Some(raw) = bytes.get(0x3c..0x40) else {
        return Ok(false);
    };
    let new_header = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if new_header >= NEW_HEADER_LIMIT {
        return Ok(false);
    }
    if new_header != 0 && word(bytes, 0x18).is_some_and(|table| table >= 0x40) {
        return Ok(true);
    }
    if u64::from(new_header) + 4 > length {
        return Ok(false);
    }

    let mut signature = [0; 4];
    source.seek(SeekFrom::Start(u64::from(new_header)))?;
    source.read_exact(&mut signature)?;
    Ok(&signature == b"PE\0\0" || matches!(&signature[..2], b"NE" | b"LE" | b"LX"))
}

/// Check the MZ header in `bytes` against a file of `length` bytes.
fn parse_header(bytes: &[u8], length: u64) -> Result<Header> {
    ensure!(
        bytes.len() >= HEADER_BYTES && bytes.starts_with(b"MZ"),
        "not an MZ header"
    );
    let field = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);

    let last_page = field(0x02);
    let pages = field(0x04);
    ensure!(pages > 0 && last_page < 512, "invalid MZ page counts");
    let end = match last_page {
        0 => u64::from(pages) * 512,
        used => (u64::from(pages) - 1) * 512 + u64::from(used),
    };
    ensure!(end <= length, "the MZ program image extends past the file");

    let image_start = u64::from(field(0x08)) * 16;
    ensure!(
        image_start >= HEADER_BYTES as u64 && image_start < end,
        "the MZ header size is invalid"
    );
    let image_size = end - image_start;
    ensure!(
        image_size <= MAX_IMAGE_BYTES,
        "the MZ program image does not fit in real-mode memory"
    );

    let relocation_table = u64::from(field(0x18));
    let relocation_count = field(0x06);
    ensure!(
        relocation_count == 0
            || (relocation_table >= HEADER_BYTES as u64
                && relocation_table + u64::from(relocation_count) * 4 <= image_start),
        "the MZ relocation table does not fit in the header"
    );

    let header = Header {
        image_start,
        image_size: u32::try_from(image_size)?,
        extra_memory: u32::from(field(0x0a)) * 16,
        entry_segment: field(0x16),
        entry_offset: field(0x14),
        relocation_table,
        relocation_count,
    };
    let (start, first_offset) = segment_start(header.entry_segment);
    ensure!(
        header
            .entry_offset
            .checked_sub(first_offset)
            .is_some_and(|distance| start + u32::from(distance) < header.image_size),
        "the MZ entry point is outside the program image"
    );

    Ok(header)
}

/// Where a segment number, relative to the load paragraph, starts: the image
/// offset of its first byte inside the image, and that byte's offset in the
/// segment.
fn segment_start(segment: u16) -> (u32, u16) {
    if segment >= FIRST_NEGATIVE_SEGMENT {
        // At most 0x1000 paragraphs below the image; 0xf000 itself is a whole
        // window below it and is clamped to the last offset.
        let below = (0x1_0000 - u32::from(segment)) * 16;
        (0, u16::try_from(below).unwrap_or(u16::MAX))
    } else {
        (u32::from(segment) * 16, 0)
    }
}

/// Where the program image of a file lies.
pub(crate) struct ImageLayout {
    /// The file offset of the image.
    pub(crate) start: usize,
    /// The bytes of the image, at most 960 KiB.
    pub(crate) size: usize,
    /// The image offset of the entry point, inside the image.
    pub(crate) entry: usize,
}

/// Read where the program image lies.
///
/// # Errors
///
/// When the file cannot be read or its header is not one [`probe`] accepts.
pub(crate) fn image_layout(source: &mut (impl Read + Seek)) -> Result<ImageLayout> {
    let header = read_header(source)?;
    let (start, first_offset) = segment_start(header.entry_segment);

    Ok(ImageLayout {
        start: usize::try_from(header.image_start)?,
        size: header.image_size as usize,
        entry: start as usize + usize::from(header.entry_offset - first_offset),
    })
}

/// Read and check the MZ header.
fn read_header(source: &mut (impl Read + Seek)) -> Result<Header> {
    let length = source.seek(SeekFrom::End(0))?;
    source.seek(SeekFrom::Start(0))?;
    let mut bytes = Vec::with_capacity(HEADER_BYTES);
    source
        .by_ref()
        .take(HEADER_BYTES as u64)
        .read_to_end(&mut bytes)?;

    parse_header(&bytes, length)
}

/// Read the program: its segments, its entry and its far transfers.
///
/// # Errors
///
/// When the file cannot be read or its header is not one [`probe`] accepts.
pub fn parse(source: &mut (impl Read + Seek)) -> Result<Program> {
    let header = read_header(source)?;
    let length = source.seek(SeekFrom::End(0))?;

    let image = read_at(source, header.image_start, header.image_size as usize)
        .context("reading the MZ program image")?;
    let table = read_at(
        source,
        header.relocation_table,
        usize::from(header.relocation_count) * 4,
    )
    .context("reading the MZ relocation table")?;
    let places = relocated_places(&table, &image);

    let mut segments = lay_out_segments(&header, &image, &places);
    let far_transfers = classify_code(&mut segments, &header, &image, &places);
    let segment_words = segment_words(&segments, &image, &places, &far_transfers);
    let unmapped_bytes = unmapped_bytes(&segments, header.image_size);

    Ok(Program {
        segments,
        entry: linear(
            LOAD_PARAGRAPH.wrapping_add(header.entry_segment),
            header.entry_offset,
        ),
        far_transfers,
        segment_words,
        relocation_count: header.relocation_count,
        image_start: header.image_start,
        unmapped_bytes,
        trailing_bytes: length - header.image_start - u64::from(header.image_size),
    })
}

/// The relocated segment numbers in code that are no part of a far transfer.
fn segment_words(
    segments: &[Segment],
    image: &[u8],
    places: &[usize],
    far_transfers: &BTreeMap<u64, NeRelocation>,
) -> BTreeMap<u64, u16> {
    let mut words = BTreeMap::new();
    for &place in places {
        let (Ok(start), Some(number)) = (u32::try_from(place), word(image, place)) else {
            continue;
        };
        for (_, address) in
            holders(segments, start, 2).filter(|&(source, _)| segments[source].is_code)
        {
            // The segment is the upper word of a far pointer.
            let pointer = address.checked_sub(2);
            if !pointer.is_some_and(|pointer| far_transfers.contains_key(&pointer)) {
                words.insert(address, LOAD_PARAGRAPH.wrapping_add(number));
            }
        }
    }

    words
}

/// The segments that hold all of the `size` bytes at `start` of the image, by
/// index, and the address of the first byte in each. Two do where neighbours
/// share a paragraph.
fn holders(segments: &[Segment], start: u32, size: u32) -> impl Iterator<Item = (usize, u64)> {
    let next = segments.partition_point(|segment| segment.image_offset <= start);

    (next.saturating_sub(2)..next).filter_map(move |index| {
        let segment = &segments[index];
        let distance = start - segment.image_offset;
        (distance + size <= segment.file_size)
            .then(|| (index, segment.address() + u64::from(distance)))
    })
}

/// The bytes of an image of `image_size` bytes that no segment maps.
fn unmapped_bytes(segments: &[Segment], image_size: u32) -> u32 {
    let mut covered = 0;
    let mut unmapped = 0;
    for segment in segments.iter().filter(|segment| segment.file_size != 0) {
        unmapped += segment.image_offset.saturating_sub(covered);
        covered = covered.max(segment.image_offset + segment.file_size);
    }

    unmapped + (image_size - covered)
}

/// Read exactly `size` bytes at `offset`.
fn read_at(source: &mut (impl Read + Seek), offset: u64, size: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0; size];
    source.seek(SeekFrom::Start(offset))?;
    source.read_exact(&mut bytes)?;

    Ok(bytes)
}

/// The image offsets of the segment words the loader adjusts, sorted. An
/// entry that names a place outside the image is dropped.
fn relocated_places(table: &[u8], image: &[u8]) -> Vec<usize> {
    let mut places: Vec<usize> = table
        .as_chunks::<4>()
        .0
        .iter()
        .map(|entry| {
            let offset = u16::from_le_bytes([entry[0], entry[1]]);
            let segment = u16::from_le_bytes([entry[2], entry[3]]);
            usize::from(segment) * 16 + usize::from(offset)
        })
        .filter(|&place| place + 2 <= image.len())
        .collect();
    places.sort_unstable();
    places.dedup();

    places
}

/// Cut the image at every segment base: the entry CS and each relocated
/// segment word. All segments start out as data.
fn lay_out_segments(header: &Header, image: &[u8], places: &[usize]) -> Vec<Segment> {
    let memory_end = header.image_size + header.extra_memory;
    // The entry comes first, so its numbering wins where two bases share
    // their first byte.
    let mut bases = BTreeMap::new();
    let words = places.iter().filter_map(|&place| word(image, place));
    for segment in std::iter::once(header.entry_segment).chain(words) {
        let (start, offset) = segment_start(segment);
        if start < memory_end {
            bases
                .entry(start)
                .or_insert((LOAD_PARAGRAPH.wrapping_add(segment), offset));
        }
    }

    let ends = bases.keys().copied().skip(1).chain([memory_end]);
    bases
        .iter()
        .zip(ends)
        .map(|((&start, &(paragraph, offset)), end)| {
            let end = (end + SHARED_BYTES).min(memory_end);
            let memory_size = (end - start).min(WINDOW_BYTES - u32::from(offset));
            Segment {
                paragraph,
                offset,
                image_offset: start,
                file_size: memory_size.min(header.image_size.saturating_sub(start)),
                memory_size,
                is_code: false,
            }
        })
        .collect()
}

/// A relocated far call or jump.
struct FarTransfer {
    /// The index of the last segment that starts at or before the
    /// instruction. What it is decides whether the bytes are code: where
    /// neighbours share a paragraph, a table that starts the second one must
    /// not count as code of the first.
    owner: usize,
    /// The index of the segment whose window [`Self::pointer`] lies in.
    source: usize,
    /// The address of its inline far pointer.
    pointer: u64,
    /// The index of the segment it leads to.
    target: usize,
    /// The address it leads to.
    address: u64,
}

/// Mark the code segments: the entry's, then each one that a far transfer in
/// a code segment leads to. Returns the far transfers of the code segments,
/// and the jumps of the slots they call through.
///
/// A far-call byte pattern in a data segment proves nothing, so it marks
/// nothing. Neither does a transfer to a jump slot in the segment the startup
/// code loads into `ds` or `ss`. Other code can lie there too, so that segment
/// is not data in every program. A slot whose jump is relocated leads on to
/// the target of that jump.
fn classify_code(
    segments: &mut [Segment],
    header: &Header,
    image: &[u8],
    places: &[usize],
) -> BTreeMap<u64, NeRelocation> {
    let transfers: Vec<FarTransfer> = places
        .iter()
        .flat_map(|&place| far_transfers(segments, image, place))
        .collect();
    let mut outgoing = vec![Vec::new(); segments.len()];
    let data = startup_data_segments(segments, header, image, places);
    let ends = transfer_ends(&transfers, |transfer| {
        let target = &segments[transfer.target];
        data.contains(&target.paragraph) && is_jump_slot(image, target, transfer.address)
    });
    for (transfer, end) in transfers.iter().zip(&ends) {
        outgoing[transfer.owner].extend(end.map(|end| end.target));
    }

    let entry = LOAD_PARAGRAPH.wrapping_add(header.entry_segment);
    let mut pending: Vec<usize> = segment_index(segments, entry, header.entry_offset)
        .into_iter()
        .collect();
    while let Some(index) = pending.pop() {
        if !std::mem::replace(&mut segments[index].is_code, true) {
            pending.extend(&outgoing[index]);
        }
    }

    transfers
        .iter()
        .zip(ends)
        .filter(|(transfer, _)| {
            segments[transfer.owner].is_code && segments[transfer.source].is_code
        })
        .flat_map(|(transfer, end)| [Some(transfer), end])
        .flatten()
        .map(|transfer| {
            let target = NeRelocation::Internal {
                address: transfer.address,
            };
            (transfer.pointer, target)
        })
        .collect()
}

/// The transfer that leads to code, for each one of `transfers`: itself, or the
/// relocated jump of the slot it calls. `None` for a slot the program has yet
/// to fill in, and for one that jumps to another slot.
fn transfer_ends(
    transfers: &[FarTransfer],
    is_slot_call: impl Fn(&FarTransfer) -> bool,
) -> Vec<Option<&FarTransfer>> {
    let by_pointer: BTreeMap<u64, &FarTransfer> = transfers
        .iter()
        .map(|transfer| (transfer.pointer, transfer))
        .collect();

    transfers
        .iter()
        .map(|transfer| {
            if !is_slot_call(transfer) {
                return Some(transfer);
            }

            let jump = by_pointer.get(&(transfer.address + 1)).copied()?;
            (!is_slot_call(jump)).then_some(jump)
        })
        .collect()
}

/// Whether the bytes at `address` of `segment` are a far jump the program can
/// fill in, or room for one. Overlay managers call through such slots.
fn is_jump_slot(image: &[u8], segment: &Segment, address: u64) -> bool {
    let distance = usize::try_from(address - segment.address());
    let target = distance
        .ok()
        .and_then(|distance| image.get(segment.image_offset as usize + distance..));

    matches!(target, Some([FAR_JUMP, ..] | [0, 0, ..]))
}

/// The segments the startup code loads first into `ds` and into `ss`. The
/// entry's own segment is not one: a small program uses it for everything.
fn startup_data_segments(
    segments: &[Segment],
    header: &Header,
    image: &[u8],
    places: &[usize],
) -> Vec<u16> {
    let entry = LOAD_PARAGRAPH.wrapping_add(header.entry_segment);
    let Some(index) = segment_index(segments, entry, header.entry_offset) else {
        return Vec::new();
    };
    let segment = &segments[index];
    let start = segment.image_offset as usize + usize::from(header.entry_offset - segment.offset);

    [Register::DS, Register::SS]
        .into_iter()
        .filter_map(|register| startup_segment(image, places, start, register))
        .filter(|&paragraph| paragraph != entry)
        .collect()
}

/// The relocated segment number that the first load of `register` takes, in
/// the instructions from `start` of the image, read in address order.
fn startup_segment(
    image: &[u8],
    places: &[usize],
    start: usize,
    register: Register,
) -> Option<u16> {
    let end = image
        .len()
        .min(start + STARTUP_INSTRUCTIONS * MAX_INSTRUCTION_BYTES);
    let mut decoder = Decoder::with_ip(
        16,
        image.get(start..end)?,
        start as u64,
        DecoderOptions::NONE,
    );
    let mut loaded = BTreeMap::new();
    for instruction in decoder.iter().take(STARTUP_INSTRUCTIONS) {
        if instruction.mnemonic() != Mnemonic::Mov {
            continue;
        }
        if instruction.op0_register() == register {
            return loaded.get(&instruction.op1_register()).copied();
        }

        // `mov reg, imm16`: the opcode, then the segment word.
        let place = usize::try_from(instruction.ip()).ok()? + 1;
        loaded.remove(&instruction.op0_register());
        if instruction.op0_register().is_gpr16()
            && instruction.len() == 3
            && places.binary_search(&place).is_ok()
        {
            loaded.insert(
                instruction.op0_register(),
                LOAD_PARAGRAPH.wrapping_add(word(image, place)?),
            );
        }
    }

    None
}

/// The far call or jump whose segment word is at `place`, once for each
/// segment that holds the whole instruction: two do where neighbours share a
/// paragraph. Its target must be a stored byte of a segment.
fn far_transfers(segments: &[Segment], image: &[u8], place: usize) -> Vec<FarTransfer> {
    let Some((start, target, address)) = decode_far_transfer(segments, image, place) else {
        return Vec::new();
    };

    let Some(owner) = segments
        .iter()
        .rposition(|segment| segment.image_offset <= start)
    else {
        // Code before the first segment base belongs to no segment.
        return Vec::new();
    };
    holders(segments, start, 5)
        .map(|(source, instruction)| FarTransfer {
            owner,
            source,
            pointer: instruction + 1,
            target,
            address,
        })
        .collect()
}

/// Read the far call or jump whose segment word is at `place`: its image
/// offset, the index of the segment it leads to, and the address there.
fn decode_far_transfer(
    segments: &[Segment],
    image: &[u8],
    place: usize,
) -> Option<(u32, usize, u64)> {
    let opcode = place.checked_sub(3)?;
    if !matches!(image.get(opcode), Some(&(FAR_CALL | FAR_JUMP))) {
        return None;
    }

    let offset = word(image, place - 2)?;
    let paragraph = LOAD_PARAGRAPH.wrapping_add(word(image, place)?);
    let target = segment_index(segments, paragraph, offset)?;
    Some((
        u32::try_from(opcode).ok()?,
        target,
        linear(paragraph, offset),
    ))
}

/// Whether `int vector` returns to the instruction after it. `before` holds
/// the code right before the interrupt.
///
/// Most DOS and BIOS services do. These do not:
///
/// - `int 20h` and `int 27h`, and the `int 21h` functions 4Ch and 31h, end the
///   program. The function number is read from the instructions that load `ah`
///   right before the call; one loaded earlier is not seen.
/// - `int 34h` to `int 3Fh` are followed by operands of the floating-point
///   emulator or the overlay manager, not by an instruction.
#[must_use]
pub(crate) fn interrupt_returns(vector: u8, before: &[u8]) -> bool {
    match vector {
        0x20 | 0x27 | 0x34..=0x3f => false,
        0x21 => !matches!(
            before,
            // mov ax, 4Cxxh
            [.., 0xb8, _, 0x4c | 0x31]
                // mov ah, 4Ch
                | [.., 0xb4, 0x4c | 0x31]
                // mov ah, 4Ch; mov al, imm8
                | [.., 0xb4, 0x4c | 0x31, 0xb0, _]
                // mov ah, 4Ch; mov al, [bp + disp8]
                | [.., 0xb4, 0x4c | 0x31, 0x8a, 0x46, _]
        ),
        _ => true,
    }
}

/// The index of the segment that stores the byte `paragraph:offset`.
fn segment_index(segments: &[Segment], paragraph: u16, offset: u16) -> Option<usize> {
    segments
        .iter()
        .position(|segment| segment.paragraph == paragraph && segment.stores(offset))
}

#[cfg(test)]
#[path = "mz_tests.rs"]
pub(crate) mod tests;
