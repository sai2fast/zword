//! The PKLITE format, versions 1.00 to 1.15 without extra compression.
//!
//! The packed data follows the unpacker. It mixes whole bytes with 16-bit
//! words of flag bits, taken from the low bit up. A 0 bit copies the next
//! byte. A 1 bit starts a match: a length code, a code for the high bits of
//! the distance, and the distance's low byte. The relocation table and the
//! initial registers follow.
//!
//! PKLITE keeps the original program's header after its own relocation table.
//! It must agree with the decoded data. Extra compression leaves it out, and
//! is not supported.

use anyhow::{Context, Result, bail, ensure};

use super::{Original, Packed, Registers, find, word};

/// The unpacker's loop that copies literal bytes. Versions 1.20 and later and
/// extra compression, which also scrambles these bytes, use another.
pub(super) const LITERAL_LOOP: [u8; 11] = [
    0xad, 0x95, 0xb2, 0x10, 0x72, 0x08, 0xa4, 0xd1, 0xed, 0x4a, 0x74,
];

/// The start of the distance table inside the unpacker. The byte before it
/// ends the length table and tells its size.
pub(super) const DISTANCE_TABLE: [u8; 8] = [1, 2, 0, 0, 3, 4, 5, 6];

/// The start of the unpacker: `std; mov bx, ds; push bx`, then the opcode of
/// `add bx, imm`, with a byte or a word that locates the packed data.
pub(super) const UNPACKER: [u8; 4] = [0xfd, 0x8c, 0xdb, 0x53];

/// The most bytes that hold the unpacker.
const MAX_UNPACKER_BYTES: usize = 0x400;

/// The most bytes from the registers to the end of the image: they take 8,
/// and an optional checksum pads them.
const MAX_FOOTER_BYTES: usize = 23;

/// A prefix code: `(bits, value)` for each symbol, first bit highest.
type Code = [(u8, u16)];

/// The length codes of small programs. The last two are [`Lengths::long`] and
/// [`Lengths::two`].
const SMALL_LENGTHS: [(u8, u16); 9] = [
    (2, 0b00),
    (3, 0b100),
    (3, 0b101),
    (4, 0b1100),
    (4, 0b1101),
    (4, 0b1110),
    (4, 0b1111),
    (3, 0b011),
    (3, 0b010),
];

/// The length codes of large programs, in the same order.
const LARGE_LENGTHS: [(u8, u16); 24] = [
    (2, 0b11),
    (3, 0b000),
    (4, 0b0010),
    (4, 0b0011),
    (4, 0b0100),
    (5, 0b0_1010),
    (5, 0b0_1011),
    (5, 0b0_1100),
    (6, 0b01_1010),
    (6, 0b01_1011),
    (7, 0b011_1010),
    (7, 0b011_1011),
    (7, 0b011_1100),
    (8, 0b0111_1010),
    (8, 0b0111_1011),
    (8, 0b0111_1100),
    (9, 0b0_1111_1010),
    (9, 0b0_1111_1011),
    (9, 0b0_1111_1100),
    (9, 0b0_1111_1101),
    (9, 0b0_1111_1110),
    (9, 0b0_1111_1111),
    (6, 0b01_1100),
    (2, 0b10),
];

/// The codes of a distance's bits above the low 8.
const DISTANCES: [(u8, u16); 32] = distance_codes();

/// Fill [`DISTANCES`]: within one code size, the values count up.
const fn distance_codes() -> [(u8, u16); 32] {
    let mut codes = [(1, 1); 32];
    let mut symbol = 1;
    while symbol < 32 {
        codes[symbol] = match symbol {
            1..=2 => (4, symbol as u16 - 1),
            3..=6 => (5, 0b0_0100 + symbol as u16 - 3),
            7..=13 => (6, 0b01_0000 + symbol as u16 - 7),
            _ => (7, 0b010_1110 + symbol as u16 - 14),
        };
        symbol += 1;
    }

    codes
}

/// How match lengths are coded.
#[derive(Clone, Copy)]
struct Lengths {
    /// The codes: lengths from 3 up, then [`Self::long`] and [`Self::two`].
    codes: &'static Code,
    /// Whether this is the code of large programs, which mark the boundaries
    /// between 64 KiB steps in the data.
    is_large: bool,
}

impl Lengths {
    /// The symbol of a length held in the next byte.
    const fn long(self) -> usize {
        self.codes.len() - 2
    }

    /// The symbol of length 2, whose distance is below 256.
    const fn two(self) -> usize {
        self.codes.len() - 1
    }
}

/// Whether the entry code is an unpacker of PKLITE, known by the copyright
/// text in the header or by its code.
pub(super) fn is_packed(packed: &Packed) -> bool {
    let is_named = packed
        .head
        .get(0x1e..0x24)
        .is_some_and(|text| text.eq_ignore_ascii_case(b"PKLITE"));

    is_named
        || (find(stub(packed), &UNPACKER).is_some() && find(stub(packed), &LITERAL_LOOP).is_some())
}

/// The code at the entry point that may be the unpacker.
fn stub(packed: &Packed) -> &[u8] {
    let code = &packed.image[packed.entry..];

    &code[..code.len().min(MAX_UNPACKER_BYTES)]
}

/// Decode the program.
///
/// # Errors
///
/// When the data is damaged or its variant is not supported.
pub(super) fn decode(packed: &Packed) -> Result<Original> {
    let stub = stub(packed);
    ensure!(
        find(stub, &LITERAL_LOOP).is_some(),
        "extra compression and versions from 1.20 are not supported"
    );
    let saved = SavedHeader::read(packed)?;

    let mut data = Data::new(&packed.image, data_start(stub)?)?;
    let image = decode_image(&mut data, lengths(stub)?, saved.image_size)?;
    let relocations = decode_relocations(&mut data)?;
    let registers = Registers {
        ss: data.word()?,
        sp: data.word()?,
        cs: data.word()?,
        ip: data.word()?,
    };

    ensure!(
        packed.image.len() - data.at + 8 <= MAX_FOOTER_BYTES
            && image.len() == saved.image_size
            && relocations.len() == usize::from(saved.relocation_count)
            && registers == saved.registers,
        "the decoded program does not match its saved header"
    );
    Ok(Original {
        image,
        relocations,
        registers,
        minimum_memory: Some(saved.minimum_memory),
    })
}

/// The image offset of the packed data. The unpacker holds it in paragraphs
/// from the program segment prefix, 256 bytes before the image.
fn data_start(stub: &[u8]) -> Result<usize> {
    let at = find(stub, &UNPACKER).context("unknown PKLITE unpacker")? + UNPACKER.len();
    let paragraphs = match stub.get(at..at + 4) {
        Some(&[0x83, 0xc3, low, _]) => u16::from(low),
        Some(&[0x81, 0xc3, low, high]) => u16::from_le_bytes([low, high]),
        _ => bail!("unknown PKLITE unpacker"),
    };

    (usize::from(paragraphs) * 16)
        .checked_sub(0x100)
        .context("invalid start of the PKLITE data")
}

/// The length codes the unpacker uses.
fn lengths(stub: &[u8]) -> Result<Lengths> {
    let table = find(stub, &DISTANCE_TABLE).context("no PKLITE code tables")?;
    match table.checked_sub(1).map(|last| stub[last]) {
        Some(0x09) => Ok(Lengths {
            codes: &SMALL_LENGTHS,
            is_large: false,
        }),
        Some(0x18) => Ok(Lengths {
            codes: &LARGE_LENGTHS,
            is_large: true,
        }),
        _ => bail!("unknown PKLITE code tables"),
    }
}

/// What PKLITE keeps of the original header.
struct SavedHeader {
    /// Bytes of the original image.
    image_size: usize,
    /// Entries in the original relocation table.
    relocation_count: u16,
    /// Paragraphs of memory the program needs after its image.
    minimum_memory: u16,
    /// The initial registers.
    registers: Registers,
}

impl SavedHeader {
    /// Read the header after PKLITE's own relocation table. It lacks the `MZ`
    /// signature.
    fn read(packed: &Packed) -> Result<Self> {
        let start =
            usize::from(packed.header_word(0x18)) + usize::from(packed.header_word(0x06)) * 4;
        let header = packed.head.get(start..).unwrap_or_default();
        // Field offsets are those of an MZ header.
        let field = |at: usize| word(header, at - 2).context("no saved header of the program");

        let last_page = usize::from(field(0x02)?);
        let file_size = (usize::from(field(0x04)?) * 512).checked_sub(if last_page == 0 {
            0
        } else {
            512 - last_page.min(512)
        });
        let image_size = file_size
            .and_then(|size| size.checked_sub(usize::from(field(0x08).ok()?) * 16))
            .context("the saved header of the program is invalid")?;

        Ok(Self {
            image_size,
            relocation_count: field(0x06)?,
            minimum_memory: field(0x0a)?,
            registers: Registers {
                ss: field(0x0e)?,
                sp: field(0x10)?,
                ip: field(0x14)?,
                cs: field(0x16)?,
            },
        })
    }
}

/// The packed data: bytes and flag bits from one position.
struct Data<'a> {
    /// The packed program's image.
    bytes: &'a [u8],
    /// The offset of the next byte.
    at: usize,
    /// The flag bits not taken yet, next one lowest.
    flags: u16,
    /// How many of [`Self::flags`] are left; never 0 between calls.
    flag_count: u8,
}

impl<'a> Data<'a> {
    /// Start reading at `at`.
    fn new(bytes: &'a [u8], at: usize) -> Result<Self> {
        let mut data = Self {
            bytes,
            at,
            flags: 0,
            flag_count: 16,
        };
        data.flags = data.word()?;

        Ok(data)
    }

    /// The next byte.
    fn byte(&mut self) -> Result<u8> {
        let byte = *self
            .bytes
            .get(self.at)
            .context("the packed data ends early")?;
        self.at += 1;

        Ok(byte)
    }

    /// The next word.
    fn word(&mut self) -> Result<u16> {
        let word = word(self.bytes, self.at)?;
        self.at += 2;

        Ok(word)
    }

    /// The next flag bit. Taking the last one loads the next 16 at once, so
    /// they come before any byte read later.
    fn flag(&mut self) -> Result<bool> {
        let flag = self.flags & 1 != 0;
        self.flags >>= 1;
        self.flag_count -= 1;
        if self.flag_count == 0 {
            self.flags = self.word()?;
            self.flag_count = 16;
        }

        Ok(flag)
    }

    /// The symbol of the next code.
    fn symbol(&mut self, codes: &Code) -> Result<usize> {
        let mut value = 0;
        for bits in 1..=9 {
            value = value << 1 | u16::from(self.flag()?);
            if let Some(symbol) = codes.iter().position(|&code| code == (bits, value)) {
                return Ok(symbol);
            }
        }

        bail!("invalid PKLITE code")
    }
}

/// Decode the program image, of at most `size` bytes.
fn decode_image(data: &mut Data<'_>, lengths: Lengths, size: usize) -> Result<Vec<u8>> {
    let mut image = Vec::new();
    while let Some(step) = next_step(data, lengths)? {
        match step {
            Step::Literal(byte) => image.push(byte),
            Step::Boundary => {}
            Step::Match { length, distance } => copy_match(&mut image, length, distance)?,
        }

        ensure!(
            image.len() <= size,
            "the PKLITE data is longer than the program"
        );
    }

    Ok(image)
}

/// One step of the packed data.
enum Step {
    /// This byte comes next.
    Literal(u8),
    /// The unpacker moves its segments here. Nothing is written.
    Boundary,
    /// Bytes from earlier in the image come next.
    Match {
        /// How many.
        length: usize,
        /// How far back the first one lies.
        distance: usize,
    },
}

/// Read the next step, or `None` at the end of the data.
fn next_step(data: &mut Data<'_>, lengths: Lengths) -> Result<Option<Step>> {
    if !data.flag()? {
        return Ok(Some(Step::Literal(data.byte()?)));
    }

    let symbol = data.symbol(lengths.codes)?;
    let length = if symbol == lengths.two() {
        2
    } else if symbol == lengths.long() {
        match data.byte()? {
            0xff => return Ok(None),
            0xfe if lengths.is_large => return Ok(Some(Step::Boundary)),
            0xfd.. => bail!("unsupported PKLITE command"),
            more => symbol + 3 + usize::from(more),
        }
    } else {
        symbol + 3
    };
    let high = if length == 2 {
        0
    } else {
        data.symbol(&DISTANCES)?
    };

    Ok(Some(Step::Match {
        length,
        distance: high << 8 | usize::from(data.byte()?),
    }))
}

/// Append `length` bytes from `distance` bytes back. The two may overlap.
fn copy_match(image: &mut Vec<u8>, length: usize, distance: usize) -> Result<()> {
    let start = image
        .len()
        .checked_sub(distance)
        .filter(|_| distance != 0)
        .context("a PKLITE match starts before the program")?;
    for at in start..start + length {
        image.push(image[at]);
    }

    Ok(())
}

/// Read the relocation table: groups of a count, a segment and that many
/// offsets, up to a count of 0.
fn decode_relocations(data: &mut Data<'_>) -> Result<Vec<(u16, u16)>> {
    let mut relocations = Vec::new();
    loop {
        let count = data.byte()?;
        if count == 0 {
            return Ok(relocations);
        }

        let segment = data.word()?;
        for _ in 0..count {
            relocations.push((data.word()?, segment));
        }
    }
}
