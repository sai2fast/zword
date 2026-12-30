//! Synthetic packed programs. They hold no code of a packer beyond the byte
//! patterns the decoders look for.

use std::io::Cursor;

use super::*;

/// The original image of the PKLITE tests: `abc`, then the same three bytes
/// four more times, then `ab` again and one more byte.
const TEXT: &[u8] = b"abcabcabcabcabcabX";

/// An MZ file around `image`. `saved` follows the relocation table, which has
/// one entry for the image's first word.
fn packed_program(
    image: &[u8],
    saved: &[u8],
    (cs, ip): (u16, u16),
    minimum_memory: u16,
) -> Vec<u8> {
    let mut file = b"MZ".to_vec();
    let size = 0x80 + image.len();
    let header = [
        (size % 512) as u16,
        size.div_ceil(512) as u16,
        1,
        8,
        minimum_memory,
        0xffff,
        0,
        0x80,
        0,
        ip,
        cs,
        0x1c,
        0,
    ];
    file.extend(words(&header));
    file.resize(0x20, 0);
    file.extend(saved);
    file.resize(0x80, 0);
    file.extend(image);

    file
}

/// The bytes of little-endian words.
fn words(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Unpack a file held in memory.
fn unpacked(file: &[u8]) -> Result<Unpacked> {
    unpack(&mut Cursor::new(file))
}

/// The image of an unpacked program and its MZ header fields.
fn parts(unpacked: &Unpacked) -> (&[u8], Vec<u16>) {
    let fields: Vec<u16> = (2..TABLE_START)
        .step_by(2)
        .map(|at| word(&unpacked.program, at).unwrap())
        .collect();

    (&unpacked.program[usize::from(fields[3]) * 16..], fields)
}

/// An EXEPACK program: 16 bytes kept in place, 4 copied and 12 filled. Its
/// one relocation is at offset 2.
fn exepack_program() -> Vec<u8> {
    let mut image: Vec<u8> = (0..16).collect();
    image.extend(b"tail");
    // Copy 4 bytes last in the data's order, so the decoder ends with it.
    image.extend([4, 0, 0xb3]);
    image.extend([0xee, 12, 0, 0xb0]);
    image.resize(32, 0xff);

    let mut unpacker = vec![0x90; 4];
    unpacker.extend(b"Packed file is corrupt");
    unpacker.extend(words(&[1, 2]));
    unpacker.extend(words(&[0; 15]));
    let size = 16 + unpacker.len() as u16;
    // IP, CS, spare, unpacker size, SP, SS, paragraphs of the program.
    image.extend(words(&[5, 0, 0, size, 0x100, 1, 2]));
    image.extend(b"RB");
    image.extend(unpacker);

    packed_program(&image, &[], (2, 16), 3)
}

/// Writes PKLITE data: flag bits in words, and bytes between them.
struct PkliteWriter {
    /// The data so far.
    bytes: Vec<u8>,
    /// Where the current word of flags is.
    flags_at: usize,
    /// How many of its bits are used.
    used: u8,
}

impl PkliteWriter {
    /// Start with an empty word of flags.
    fn new() -> Self {
        Self {
            bytes: vec![0, 0],
            flags_at: 0,
            used: 0,
        }
    }

    /// Append the bits of `code`, a string of `0` and `1`.
    fn bits(&mut self, code: &str) {
        for bit in code.bytes() {
            if bit == b'1' {
                self.bytes[self.flags_at + usize::from(self.used / 8)] |= 1 << (self.used % 8);
            }
            self.used += 1;
            if self.used == 16 {
                self.flags_at = self.bytes.len();
                self.bytes.extend([0, 0]);
                self.used = 0;
            }
        }
    }

    /// Append literal bytes.
    fn literals(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.bits("0");
            self.bytes.push(byte);
        }
    }
}

/// A PKLITE program that unpacks to [`TEXT`]. `length_12` and `end` are the
/// codes for a match of 12 bytes and for a long length; `last` ends the
/// length table.
fn pklite_program(length_12: &str, more: Option<u8>, two: &str, end: &str, last: u8) -> Vec<u8> {
    let mut data = PkliteWriter::new();
    data.literals(b"abc");
    data.bits("1");
    data.bits(length_12);
    data.bytes.extend(more);
    data.bits("1");
    data.bytes.push(3);
    data.bits("1");
    data.bits(two);
    data.bytes.push(3);
    data.literals(b"X");
    data.bits("1");
    data.bits(end);
    data.bytes.push(0xff);
    let mut packed = data.bytes;
    // One relocation, 0:0004, and the end of the table.
    packed.extend([1, 0, 0, 4, 0, 0]);
    // SS, SP, CS, IP.
    packed.extend(words(&[1, 0x80, 0, 2]));

    let mut image = pklite::UNPACKER.to_vec();
    // The data starts at paragraph 0x14 from the prefix: image offset 0x40.
    image.extend([0x83, 0xc3, 0x14]);
    image.extend(pklite::LITERAL_LOOP);
    image.push(last);
    image.extend(pklite::DISTANCE_TABLE);
    image.resize(0x40, 0);
    image.extend(packed);

    let size = 0x20 + TEXT.len() as u16;
    let saved = words(&[size, 1, 1, 2, 9, 0xffff, 1, 0x80, 0, 2, 0, 0x1c]);
    packed_program(&image, &saved, (0xfff0, 0x100), 3)
}

/// A program packed with PKLITE's codes for small programs.
fn small_pklite() -> Vec<u8> {
    // 12 is 10, the base of long lengths, and 2.
    pklite_program("011", Some(2), "010", "011", 0x09)
}

/// A program packed with PKLITE's codes for large programs.
fn large_pklite() -> Vec<u8> {
    pklite_program("011011", None, "10", "011100", 0x18)
}

#[test]
fn exepack_is_undone() {
    let result = unpacked(&exepack_program()).unwrap();
    let (image, fields) = parts(&result);

    let mut expected: Vec<u8> = (0..16).collect();
    expected.extend(b"tail");
    expected.extend([0xee; 12]);
    assert_eq!(result.packer, Packer::Exepack);
    assert_eq!(image, expected);
    assert_eq!(result.relocation_count, 1);
    assert_eq!(result.program[TABLE_START..][..4], [2, 0, 0, 0]);
    // SS, SP, checksum, IP, CS.
    assert_eq!(fields[6..11], [1, 0x100, 0, 5, 0]);
}

#[test]
fn pklite_is_undone_for_small_and_large_programs() {
    for file in [small_pklite(), large_pklite()] {
        let result = unpacked(&file).unwrap();
        let (image, fields) = parts(&result);

        assert_eq!(result.packer, Packer::Pklite);
        assert_eq!(image, TEXT);
        assert_eq!(result.program[TABLE_START..][..4], [4, 0, 0, 0]);
        // The memory it needs, then SS, SP, checksum, IP, CS.
        assert_eq!(fields[4], 9);
        assert_eq!(fields[6..11], [1, 0x80, 0, 2, 0]);
    }
}

#[test]
fn appended_data_is_counted_and_not_copied() {
    let mut file = large_pklite();
    let size = unpacked(&file).unwrap().program.len();
    file.extend([7; 100]);
    let result = unpacked(&file).unwrap();

    assert_eq!(result.trailing_bytes, 100);
    assert_eq!(result.program.len(), size);
}

#[test]
fn a_program_that_differs_from_its_saved_header_is_refused() {
    // The saved relocation count and the saved stack pointer.
    for at in [0x24, 0x2e] {
        let mut file = large_pklite();
        file[at] += 1;
        let error = format!("{:#}", unpacked(&file).unwrap_err());

        assert!(error.contains("does not match"), "{error}");
    }
}

#[test]
fn programs_that_are_not_packed_are_refused() {
    let file = packed_program(&[0x90; 64], &[], (0, 0), 0);

    assert_eq!(identify(&mut Cursor::new(&file[..])).unwrap(), None);
    assert!(unpacked(&file).is_err());
    assert!(unpacked(b"MZ").is_err());
}

#[test]
fn an_unsupported_pklite_variant_is_named_and_refused() {
    let mut file = large_pklite();
    file[0x1e..0x24].copy_from_slice(b"PKLITE");
    // The literal loop of extra compression differs.
    let at = find(&file, &pklite::LITERAL_LOOP).unwrap();
    file[at + 5] = 0x0b;
    let error = format!("{:#}", unpacked(&file).unwrap_err());

    assert_eq!(
        identify(&mut Cursor::new(&file[..])).unwrap(),
        Some(Packer::Pklite)
    );
    assert!(error.contains("not supported"), "{error}");
}

#[test]
fn damaged_programs_never_panic() {
    let mut state = 0x5eed_0131_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state & 0xffff).unwrap()
    };

    for base in [exepack_program(), small_pklite(), large_pklite()] {
        let mut identified = 0;
        for _ in 0..5000 {
            let mut file = base.clone();
            for _ in 0..=next() % 3 {
                let at = next() % file.len();
                file[at] = next().to_le_bytes()[0];
            }
            file.truncate(file.len() - next() % 4);
            identified += usize::from(matches!(identify(&mut Cursor::new(&file[..])), Ok(Some(_))));
            drop(unpacked(&file));
        }

        assert!(identified > 500, "{identified}");
    }
}
