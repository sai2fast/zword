//! Wraps DOS `.COM` programs in an MZ header.
//!
//! A `.COM` file is a bare copy of memory: no header, no signature. DOS puts
//! it at offset 100h of a segment, after the 256 bytes of its program segment
//! prefix (PSP), sets every segment register to that segment and jumps to
//! 100h. Nothing in the file says so, so the caller states that it is one.
//!
//! An MZ header can express that start exactly, with CS and SS 10h paragraphs
//! before the image. The result is a program [`crate::mz`] opens, and all
//! analysis works on it as on any other.

use anyhow::{Result, ensure};

use crate::dos_unpack::{Original, Registers, write_program};

/// The offset DOS loads a `.COM` program at, and starts it at.
const START: u16 = 0x100;

/// The segment of a `.COM` program, relative to its first byte.
const SEGMENT: u16 = 0xfff0;

/// The last word of the segment, where DOS puts the stack.
const STACK: u16 = 0xfffe;

/// The most bytes of a `.COM` program: its segment without the PSP and the
/// first word of the stack.
const MAX_BYTES: usize = STACK as usize - START as usize;

/// The paragraphs of the segment after the PSP.
const PARAGRAPHS: usize = 0xff0;

/// The MZ program that starts like the `.COM` program `image`.
///
/// # Errors
///
/// When `image` is empty, does not fit in one segment, or starts with the
/// signature by which DOS tells an MZ program whatever its name is.
pub fn wrap(image: Vec<u8>) -> Result<Vec<u8>> {
    ensure!(!image.is_empty(), "the file is empty");
    ensure!(
        !image.starts_with(b"MZ") && !image.starts_with(b"ZM"),
        "the file has an MZ header, so DOS does not load it as a .COM program: open it directly"
    );
    ensure!(
        image.len() <= MAX_BYTES,
        "the file is too long: a .COM program has at most {MAX_BYTES} bytes"
    );

    let memory = u16::try_from(PARAGRAPHS.saturating_sub(image.len().div_ceil(16)))?;
    let program = Original {
        image,
        relocations: Vec::new(),
        registers: Registers {
            ss: SEGMENT,
            sp: STACK,
            cs: SEGMENT,
            ip: START,
        },
        minimum_memory: Some(memory),
    };

    write_program(&program, memory, u16::MAX)
}

/// The most bytes read from a file to tell that it is too long.
pub(crate) const READ_LIMIT: u64 = MAX_BYTES as u64 + 1;

#[cfg(test)]
#[path = "dos_com_tests.rs"]
mod tests;
