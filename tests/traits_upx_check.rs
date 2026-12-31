//! `zword traits`: whether a UPX program can be recovered in full. The files
//! are laid out as UPX does it, with an encoder of NRV2B written for the test.

mod traits_support;

use serde_json::Value;
use traits_support::{Pe, elf, folder, names, traits, write};

const ID: &str = "upx-check";
const WHOLE: &str = "UPX: packed program intact";
const DAMAGED: &str = "UPX: packed program damaged or changed";

fn adler(bytes: &[u8]) -> u32 {
    let (mut low, mut high) = (1u32, 0u32);
    for byte in bytes {
        low = (low + u32::from(*byte)) % 65_521;
        high = (high + low) % 65_521;
    }
    high << 16 | low
}

/// NRV2B with control bits in little-endian words that stand where the
/// reader needs the next one.
#[derive(Default)]
struct Packer {
    out: Vec<u8>,
    word: usize,
    used: u32,
}

impl Packer {
    fn bit(&mut self, bit: u32) {
        if self.used.is_multiple_of(32) {
            self.word = self.out.len();
            self.out.extend([0; 4]);
        }
        let place = 31 - self.used % 32;
        let raw: [u8; 4] = self.out[self.word..self.word + 4].try_into().expect("word");
        let word = u32::from_le_bytes(raw) | bit << place;
        self.out[self.word..self.word + 4].copy_from_slice(&word.to_le_bytes());
        self.used += 1;
    }

    /// A number of two or more: its bits behind the first, each followed by
    /// whether it was the last.
    fn number(&mut self, value: u32) {
        let bits = 31 - value.leading_zeros();
        for place in (0..bits).rev() {
            self.bit(value >> place & 1);
            self.bit(u32::from(place == 0));
        }
    }

    fn literal(&mut self, byte: u8) {
        self.bit(1);
        self.out.push(byte);
    }

    fn distance(&mut self, value: u32) {
        self.bit(0);
        self.number((value >> 8) + 3);
        self.out.push(value as u8);
    }

    /// Two or three bytes from near by, or more of them.
    fn copy(&mut self, distance: u32, count: u32) {
        self.distance(distance - 1);
        if count < 5 {
            self.bit((count - 1) >> 1);
            self.bit((count - 1) & 1);
        } else {
            self.bit(0);
            self.bit(0);
            self.number(count - 3);
        }
    }

    fn end(mut self) -> Vec<u8> {
        self.distance(u32::MAX);
        self.out
    }
}

struct Sums {
    unpacked: u32,
    packed: u32,
    unpacked_len: u32,
    packed_len: u32,
    file: u32,
}

fn header(format: u8, method: u8, sums: &Sums) -> Vec<u8> {
    let mut raw = b"UPX!".to_vec();
    raw.extend([13, format, method, 7]);
    for value in [
        sums.unpacked,
        sums.packed,
        sums.unpacked_len,
        sums.packed_len,
        sums.file,
    ] {
        raw.extend(value.to_le_bytes());
    }
    raw.extend([0, 0, 0]);
    let sum = raw[4..].iter().map(|b| u32::from(*b)).sum::<u32>() % 251;
    raw.push(sum as u8);
    raw
}

/// What a PE file unpacks to here: some text and the old header at its end.
fn program() -> Vec<u8> {
    let mut plain = b"abcabcabcabcabcabc".to_vec();
    plain.extend(b"PE\0\0\x64\x86\x03\0");
    plain.extend([0; 16]);
    plain.extend(18u32.to_le_bytes());
    plain
}

fn packed_program() -> Vec<u8> {
    let mut packer = Packer::default();
    for byte in b"abc" {
        packer.literal(*byte);
    }
    packer.copy(3, 15);
    for byte in &program()[18..] {
        packer.literal(*byte);
    }
    packer.end()
}

/// The PE file and the place of its pack header.
fn windows(sums: &dyn Fn(&mut Sums), sections: [&str; 2]) -> (Vec<u8>, usize) {
    let (plain, packed) = (program(), packed_program());
    let mut all = Sums {
        unpacked: adler(&plain),
        packed: adler(&packed),
        unpacked_len: plain.len() as u32,
        packed_len: packed.len() as u32,
        file: 0x9000,
    };
    sums(&mut all);
    let mut data = b"5.31\0".to_vec();
    data.extend(header(36, 2, &all));
    data.extend(&packed);
    let image = Pe::default()
        .code_section(sections[0], &[0; 16])
        .code_section(sections[1], &data)
        .build();
    let at = image
        .windows(4)
        .position(|four| four == b"UPX!")
        .expect("header");
    (image, at)
}

fn only(report: &Value) -> &Value {
    assert_eq!(report["checked"][0], ID, "{report}");
    let findings = report["findings"].as_array().expect("findings");
    assert_eq!(findings.len(), 1, "{report}");
    &findings[0]
}

#[test]
fn a_windows_program_is_unpacked_and_compared() {
    let folder = folder("upx-check-pe");
    let (image, at) = windows(&|_| {}, ["UPX0", "UPX1"]);
    let path = write(&folder, "packed.exe", &image);
    let report = traits(&path, ID);
    let finding = only(&report);
    assert_eq!(finding["name"], WHOLE, "{finding}");
    assert_eq!(finding["certainty"], "observed");
    let facts = &finding["facts"];
    assert_eq!(facts["recoverable"], true);
    assert_eq!(facts["method"], "NRV2B");
    assert_eq!(facts["upx_version"], "5.31");
    assert_eq!(facts["unpacked_bytes"], program().len());
    assert_eq!(
        facts["original_program"],
        "PE header for machine 0x8664 with 3 sections"
    );
    let place = |index: usize| finding["evidence"][index]["file_offset"].as_u64();
    assert_eq!(place(0), Some(at as u64));
    assert_eq!(&image[at..at + 4], b"UPX!");
    assert_eq!(place(1), Some(at as u64 - 5));
    assert_eq!(&image[at - 5..at], b"5.31\0");
    assert_eq!(place(2), Some(at as u64 + 32));
    // Other names of the sections do not make the content less whole.
    let (image, _) = windows(&|_| {}, [".text", ".data"]);
    assert_eq!(names(&write(&folder, "b.exe", &image), ID), [WHOLE]);
}

#[test]
fn a_changed_header_or_byte_is_never_intact() {
    let folder = folder("upx-check-changed");
    let (image, at) = windows(&|_| {}, ["UPX0", "UPX1"]);
    let length = packed_program().len();
    // Every byte of the header but the two that only inform, with and
    // without a new checksum, and every byte of the data.
    for place in at..at + 32 + length {
        for mend in [false, true] {
            let mut changed = image.clone();
            changed[place] ^= 0x10;
            if mend {
                let sum = changed[at + 4..at + 31]
                    .iter()
                    .map(|b| u32::from(*b))
                    .sum::<u32>();
                changed[at + 31] = (sum % 251) as u8;
            }
            // Version, level, file size and filter do not take part in the
            // comparison, so a mended header with others is consistent.
            let informs = [4, 7, 24, 25, 26, 27, 28, 29, 30, 31];
            if mend && place >= at && informs.contains(&(place - at)) {
                continue;
            }
            let path = write(&folder, "changed.exe", &changed);
            let report = traits(&path, ID);
            let sure = report["findings"]
                .as_array()
                .expect("findings")
                .iter()
                .any(|finding| finding["name"] == WHOLE);
            assert!(!sure, "byte {place:#x}, mended {mend}: {report}");
            let said = report["not_checked"][0]["criterion"] == ID
                || report["findings"][0]["name"] == DAMAGED;
            assert!(said, "byte {place:#x}, mended {mend}: {report}");
        }
    }
}

#[test]
fn forged_lengths_and_a_missing_header_are_named() {
    let folder = folder("upx-check-lengths");
    let problem = |change: &dyn Fn(&mut Sums)| {
        let (image, _) = windows(change, ["UPX0", "UPX1"]);
        let report = traits(&write(&folder, "a.exe", &image), ID);
        let finding = only(&report);
        assert_eq!(finding["name"], DAMAGED, "{finding}");
        assert_eq!(finding["facts"]["recoverable"], false);
        finding["facts"]["problems"][0]
            .as_str()
            .expect("problem")
            .to_owned()
    };
    assert!(problem(&|sums| sums.packed_len = u32::MAX).contains("do not fit"));
    assert!(problem(&|sums| sums.unpacked_len = u32::MAX).contains("asks for"));
    assert!(problem(&|sums| sums.unpacked_len += 1).contains("came out instead"));
    assert!(problem(&|sums| sums.unpacked_len -= 1).contains("more bytes come out"));
    assert!(problem(&|sums| sums.unpacked ^= 1).contains("unpacked data is wrong"));
    assert!(problem(&|sums| sums.packed ^= 1).contains("packed data is wrong"));
    let (mut image, at) = windows(&|_| {}, ["UPX0", "UPX1"]);
    image[at..at + 4].copy_from_slice(b"ABC!");
    let report = traits(&write(&folder, "b.exe", &image), ID);
    let finding = only(&report);
    assert_eq!(finding["name"], DAMAGED);
    assert_eq!(finding["certainty"], "inferred");
    // A program that only speaks of UPX is none.
    let about = Pe::default()
        .section(".rdata", b"5.31\0UPX! is a magic, and so on and so on")
        .build();
    assert!(names(&write(&folder, "about.exe", &about), ID).is_empty());
}

/// An ELF file in pieces: the old headers, code whose calls were changed by
/// the filter for x86, and the loader between the second and the third.
fn unix(change: &dyn Fn(&mut Vec<u8>)) -> (Vec<u8>, usize) {
    let head = elf(&[])[..64].to_vec();
    // call +0x10 at 4, whose field at 5 goes to 0x15 within the piece.
    let code = b"\x90\x90\x90\x90\xe8\x10\0\0\0\xc3".to_vec();
    let packed_code = b"\x90\x90\x90\x90\xe8\x02\0\0\x15\xc3".to_vec();
    let rest = b"the symbols".to_vec();
    // UPX puts its own header right behind the program headers.
    let mut out = elf(&[])[..64 + 2 * 56].to_vec();
    let size = (head.len() + code.len() + rest.len()) as u32;
    let start = out.len();
    out.extend([0; 4]);
    out.extend(b"UPX!");
    out.extend([8, 0, 13, 22]); // eight bytes of loader
    for value in [0, size, size] {
        out.extend(value.to_le_bytes());
    }
    let piece = |out: &mut Vec<u8>, bytes: &[u8], filter: u8| {
        out.extend((bytes.len() as u32).to_le_bytes());
        out.extend((bytes.len() as u32).to_le_bytes());
        out.extend([0, filter, 2 * u8::from(filter != 0), 0]);
        out.extend(bytes);
    };
    piece(&mut out, &head, 0);
    piece(&mut out, &packed_code, 0x49);
    out.resize(out.len().next_multiple_of(4), 0);
    out.extend([0xcc; 8]);
    piece(&mut out, &rest, 0);
    out.extend(b"\0\0\0\0UPX!\0\0\0\0");
    let packed = [&head[..], &packed_code, &rest].concat();
    let plain = [&head[..], &code, &rest].concat();
    let at = out.len();
    out.extend(header(
        22,
        8,
        &Sums {
            unpacked: adler(&plain),
            packed: adler(&packed),
            unpacked_len: size,
            packed_len: size,
            file: size,
        },
    ));
    out.extend((start as u32 + 12).to_le_bytes());
    change(&mut out);
    (out, at)
}

#[test]
fn a_linux_program_is_put_together_from_its_pieces() {
    let folder = folder("upx-check-elf");
    let (image, at) = unix(&|_| {});
    let report = traits(&write(&folder, "tool", &image), ID);
    let finding = only(&report);
    assert_eq!(finding["name"], WHOLE, "{finding}");
    assert_eq!(finding["facts"]["blocks"], 3);
    assert_eq!(finding["facts"]["filters"][0], "0x49");
    assert_eq!(finding["facts"]["original_program"], "ELF64 program header");
    assert_eq!(finding["evidence"][0]["file_offset"], at);
    let first = finding["evidence"][2]["file_offset"]
        .as_u64()
        .expect("offset") as usize;
    assert_eq!(&image[first..first + 4], b"\x7fELF");
    // The call is no longer the one that was packed.
    let (image, _) = unix(&|out| {
        let call = out
            .windows(5)
            .position(|five| five == b"\xe8\x02\0\0\x15")
            .expect("call");
        out[call + 4] ^= 1;
    });
    let report = traits(&write(&folder, "call", &image), ID);
    assert_eq!(only(&report)["name"], DAMAGED);
    // The end is cut off: the header with the sums is gone.
    let (image, at) = unix(&|_| {});
    let report = traits(&write(&folder, "cut", &image[..at]), ID);
    assert_eq!(only(&report)["name"], DAMAGED);
    // A piece longer than the file.
    let (mut image, _) = unix(&|_| {});
    let first = first - 12;
    image[first..first + 8].copy_from_slice(&[0xff; 8]);
    let report = traits(&write(&folder, "long", &image), ID);
    assert_eq!(only(&report)["name"], DAMAGED);
    // An unpacked program, and one whose text has the mark at its end.
    assert!(names(&write(&folder, "plain", &elf(&["libc.so.6"])), ID).is_empty());
    let mut plain = elf(&["libc.so.6"]);
    plain.extend(b"UPX! can pack this program, or can it? We shall see.");
    assert!(names(&write(&folder, "text", &plain), ID).is_empty());
}
