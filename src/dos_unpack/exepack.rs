//! The EXEPACK format.
//!
//! The entry segment starts with a header that ends in `RB`; the entry point
//! follows it. The packed program lies before that segment and is decoded
//! backward, from its last byte to its first. After the unpacker's error
//! message comes the relocation table: for each of 16 segments, 64 KiB apart,
//! a count and that many offsets.

use anyhow::{Context, Result, bail, ensure};

use super::{Original, Packed, Registers, find, word};

/// The end of the unpacker's code: its error message. The relocation table
/// follows.
const MESSAGE: &[u8] = b"Packed file is corrupt";

/// The most `FF` bytes that pad the packed data to a paragraph.
const MAX_PADDING: usize = 15;

/// Whether the header before the entry point is one of EXEPACK.
pub(super) fn is_packed(packed: &Packed) -> bool {
    header(packed).is_some()
}

/// The start of the entry segment and the header there. Its size, 16 or 18
/// bytes, is the initial IP.
fn header(packed: &Packed) -> Option<(usize, &[u8])> {
    let size = usize::from(packed.header_word(0x14));
    let start = packed.entry.checked_sub(size)?;
    let header = packed.image.get(start..packed.entry)?;

    (matches!(size, 16 | 18) && header.ends_with(b"RB")).then_some((start, header))
}

/// Decode the program.
///
/// # Errors
///
/// When the data is damaged.
pub(super) fn decode(packed: &Packed) -> Result<Original> {
    let (start, header) = header(packed).context("no EXEPACK header")?;
    // The 18-byte header adds how many paragraphs, less one, lie between the
    // packed data and the unpacker.
    let gap = match header.len() {
        18 => usize::from(word(header, 14)?)
            .checked_sub(1)
            .context("invalid EXEPACK gap")?,
        _ => 0,
    };
    let source_size = start.checked_sub(gap * 16).context("invalid EXEPACK gap")?;
    let size = usize::from(word(header, 12)?)
        .checked_sub(gap)
        .context("invalid EXEPACK size")?
        * 16;
    let unpacker_size = usize::from(word(header, 6)?);
    let unpacker = packed
        .image
        .get(start..start + unpacker_size)
        .context("the EXEPACK unpacker extends past the program")?;

    Ok(Original {
        image: decode_image(&packed.image[..source_size], size)?,
        relocations: decode_relocations(unpacker)?,
        registers: Registers {
            ip: word(header, 0)?,
            cs: word(header, 2)?,
            sp: word(header, 8)?,
            ss: word(header, 10)?,
        },
        minimum_memory: None,
    })
}

/// Decode `source` backward into an image of `size` bytes.
///
/// A command is its operation, then a count, high byte first. The operation's
/// low bit marks the last command. What lies before the last command's data
/// was not packed and stays where it is.
fn decode_image(source: &[u8], size: usize) -> Result<Vec<u8>> {
    let padding = source
        .iter()
        .rev()
        .take(MAX_PADDING)
        .take_while(|&&byte| byte == 0xff)
        .count();
    let mut rest = &source[..source.len() - padding];
    let mut image = vec![0; size];
    let mut end = size;

    loop {
        let [before @ .., low, high, operation] = rest else {
            bail!("the EXEPACK data ends early");
        };
        let count = usize::from(u16::from_le_bytes([*low, *high]));
        let start = end
            .checked_sub(count)
            .context("the EXEPACK data is longer than the program")?;
        rest = match operation & !1 {
            0xb0 => {
                let (&fill, before) = before.split_last().context("the EXEPACK data ends early")?;
                image[start..end].fill(fill);
                before
            }
            0xb2 => {
                let at = before
                    .len()
                    .checked_sub(count)
                    .context("the EXEPACK data ends early")?;
                image[start..end].copy_from_slice(&before[at..]);
                &before[..at]
            }
            _ => bail!("unknown EXEPACK command {operation:#04x}"),
        };
        end = start;
        if operation & 1 != 0 {
            break;
        }
    }

    ensure!(
        rest.len() == end,
        "the EXEPACK data does not fill the program"
    );
    image[..end].copy_from_slice(rest);
    Ok(image)
}

/// Read the relocation table at the end of `unpacker`.
fn decode_relocations(unpacker: &[u8]) -> Result<Vec<(u16, u16)>> {
    let mut at = find(unpacker, MESSAGE).context("no EXEPACK relocation table")? + MESSAGE.len();
    let mut relocations = Vec::new();
    for section in 0..16_u16 {
        let count = word(unpacker, at)?;
        at += 2;
        for _ in 0..count {
            relocations.push((word(unpacker, at)?, section << 12));
            at += 2;
        }
    }

    Ok(relocations)
}
