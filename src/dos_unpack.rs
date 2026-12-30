//! Unpacks DOS programs compressed with EXEPACK or PKLITE.
//!
//! A packed program holds only its unpacker as code. The formats are decoded
//! here directly; no byte of the program is run. The result is an ordinary MZ
//! file with the original code, relocations and registers, which
//! [`crate::mz`] opens.
//!
//! ```mermaid
//! flowchart LR
//!     F[packed MZ] --> I{identify}
//!     I -->|EXEPACK| E[exepack::decode]
//!     I -->|PKLITE| P[pklite::decode]
//!     E --> O[Original]
//!     P --> O
//!     O --> W[MZ file]
//! ```
//!
//! Each format carries redundant fields, such as the packed size of a table
//! or the program's original header. They are checked against what was
//! decoded, so damaged or unknown data is refused rather than unpacked to a
//! wrong program.

use std::io::{Read, Seek, SeekFrom};

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

use crate::mz;

mod exepack;
mod pklite;

/// Where the relocation table of an unpacked program starts: right after the
/// fixed header.
const TABLE_START: usize = 0x1c;

/// A program that packs DOS programs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Packer {
    /// Microsoft EXEPACK, also applied by `LINK /EXEPACK`.
    Exepack,
    /// PKWARE PKLITE.
    Pklite,
}

impl Packer {
    /// The name its vendor uses.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Exepack => "EXEPACK",
            Self::Pklite => "PKLITE",
        }
    }
}

/// An unpacked program.
#[derive(Debug)]
pub struct Unpacked {
    /// What had packed it.
    pub packer: Packer,
    /// The original program as an MZ file.
    pub program: Vec<u8>,
    /// Entries in its relocation table.
    pub relocation_count: u16,
    /// Bytes after the packed program image (overlays or appended data). They
    /// are not part of [`Self::program`].
    pub trailing_bytes: u64,
}

/// A packed program, read from its file.
struct Packed {
    /// The file up to the program image.
    head: Vec<u8>,
    /// The program image.
    image: Vec<u8>,
    /// The image offset of the entry point.
    entry: usize,
    /// Bytes of the file after the image.
    trailing_bytes: u64,
}

/// The program a packer started from.
struct Original {
    /// The program image.
    image: Vec<u8>,
    /// The `(offset, segment)` pairs of the words the loader adjusts.
    relocations: Vec<(u16, u16)>,
    /// The initial registers.
    registers: Registers,
    /// Paragraphs of memory needed after the image, where the packer kept
    /// them.
    minimum_memory: Option<u16>,
}

/// The registers an MZ header sets. Segments are relative to the load
/// paragraph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Registers {
    /// The stack segment.
    ss: u16,
    /// The stack pointer.
    sp: u16,
    /// The segment of the entry point.
    cs: u16,
    /// The offset of the entry point.
    ip: u16,
}

/// The packer of the DOS program in `source`, or `None` for one this module
/// does not know. Only the program image is read.
///
/// # Errors
///
/// When the file cannot be read or is no plain DOS program.
pub fn identify(source: &mut (impl Read + Seek)) -> Result<Option<Packer>> {
    Ok(packer_of(&read_packed(source)?))
}

/// Unpack the DOS program in `source`.
///
/// # Errors
///
/// When the file cannot be read, is no plain DOS program, is not packed with
/// a known packer, uses a variant that is not supported, or is damaged.
pub fn unpack(source: &mut (impl Read + Seek)) -> Result<Unpacked> {
    let packed = read_packed(source)?;
    let packer = packer_of(&packed)
        .context("the DOS program is not packed with a supported packer (EXEPACK, PKLITE)")?;
    let original = match packer {
        Packer::Exepack => exepack::decode(&packed),
        Packer::Pklite => pklite::decode(&packed),
    }
    .with_context(|| format!("unpacking the {} program", packer.name()))?;

    Ok(Unpacked {
        packer,
        program: write_program(&packed, &original)?,
        relocation_count: u16::try_from(original.relocations.len())?,
        trailing_bytes: packed.trailing_bytes,
    })
}

/// The packer whose marks `packed` carries.
fn packer_of(packed: &Packed) -> Option<Packer> {
    if exepack::is_packed(packed) {
        Some(Packer::Exepack)
    } else if pklite::is_packed(packed) {
        Some(Packer::Pklite)
    } else {
        None
    }
}

/// Read the header and the program image, at most 960 KiB.
fn read_packed(source: &mut (impl Read + Seek)) -> Result<Packed> {
    let header = mz::probe(source)?.context("not a plain DOS MZ program")?;
    ensure!(
        header.declared <= mz::MAX_IMAGE,
        "the program image does not fit in the memory of DOS"
    );
    let length = source.seek(SeekFrom::End(0))?;
    let start = header.image_offset as usize;
    let end = start + header.declared as usize;
    ensure!(
        end as u64 <= length,
        "the file ends inside its program image"
    );
    let mut head = vec![0; end];
    source.seek(SeekFrom::Start(0))?;
    source.read_exact(&mut head)?;
    let image = head.split_off(start);
    let entry = header
        .entry()
        .filter(|&entry| entry < image.len())
        .context("the entry lies outside the program image")?;

    Ok(Packed {
        head,
        image,
        entry,
        trailing_bytes: length - end as u64,
    })
}

/// Build the MZ file of `original`, which came from `packed`.
fn write_program(packed: &Packed, original: &Original) -> Result<Vec<u8>> {
    let table_end = TABLE_START + original.relocations.len() * 4;
    let header_size = table_end.next_multiple_of(16);
    let size = header_size + original.image.len();
    let registers = original.registers;
    let header = [
        size % 512,
        size.div_ceil(512),
        original.relocations.len(),
        header_size / 16,
        usize::from(
            original
                .minimum_memory
                .unwrap_or_else(|| packed.memory_after(original.image.len())),
        ),
        usize::from(packed.header_word(0x0c)),
        usize::from(registers.ss),
        usize::from(registers.sp),
        0,
        usize::from(registers.ip),
        usize::from(registers.cs),
        TABLE_START,
        0,
    ];

    let mut program = b"MZ".to_vec();
    program.reserve(size);
    for field in header {
        program.extend(u16::try_from(field)?.to_le_bytes());
    }
    for &(offset, segment) in &original.relocations {
        let place = usize::from(segment) * 16 + usize::from(offset);
        ensure!(
            place + 2 <= original.image.len(),
            "a relocation lies outside the unpacked program"
        );
        program.extend(offset.to_le_bytes());
        program.extend(segment.to_le_bytes());
    }
    program.resize(header_size, 0);
    program.extend(&original.image);

    ensure!(
        mz::probe(&mut std::io::Cursor::new(&program[..]))?.is_some(),
        "the unpacked program is not a valid DOS program"
    );
    Ok(program)
}

impl Packed {
    /// The word at `at` of the MZ header, which [`mz::probe`] accepted.
    fn header_word(&self, at: usize) -> u16 {
        word(&self.head, at).unwrap_or_default()
    }

    /// Paragraphs needed after an image of `size` bytes to give it as much
    /// memory as the packed program asks for.
    fn memory_after(&self, size: usize) -> u16 {
        let total = self.image.len().div_ceil(16) + usize::from(self.header_word(0x0a));

        u16::try_from(total.saturating_sub(size.div_ceil(16))).unwrap_or(u16::MAX)
    }
}

/// The little-endian word at `at`.
fn word(bytes: &[u8], at: usize) -> Result<u16> {
    match bytes.get(at..).and_then(<[u8]>::first_chunk) {
        Some(&raw) => Ok(u16::from_le_bytes(raw)),
        None => bail!("the packed data ends early"),
    }
}

/// The offset of the first `pattern` in `bytes`.
fn find(bytes: &[u8], pattern: &[u8]) -> Option<usize> {
    bytes
        .windows(pattern.len())
        .position(|window| window == pattern)
}

#[cfg(test)]
#[path = "dos_unpack_tests.rs"]
mod tests;
