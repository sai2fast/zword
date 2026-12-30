//! Tests of the data addresses read from DOS programs, and of string search
//! over them.

use iced_x86::{Decoder, DecoderOptions, InstructionInfoFactory};

use super::{Reader, Segments};
use crate::mz::tests::Dos;
use crate::onecall::{self, Session, StringSearch};
use crate::quick_refs::RefKind;
use crate::strings::{fixtures, import_fixture};

/// The paragraph of the data segment of [`with_code`], as the file holds it.
const DATA: u8 = 0x10;

/// The address of offset 0 of the data segment.
const DATA_ADDRESS: u64 = 0x1010_0000;

/// Offset in the image of the function under test.
const FUNCTION: usize = 0x20;

/// The string at offset 0x10 of the data segment.
const TEXT: &[u8] = b"level.dat\0";

/// A program whose startup loads `ds` with its data segment and calls a
/// function made of `code`. `words` are the offsets in `code` of the segment
/// numbers the loader adjusts.
fn with_code(code: &[u8], words: &[u16]) -> Dos {
    let mut image = vec![0; 0x140];
    // mov dx, DATA; mov ds, dx; call FUNCTION; ret
    image[..9].copy_from_slice(&[0xba, DATA, 0x00, 0x8e, 0xda, 0xe8, 0x18, 0x00, 0xc3]);
    image[FUNCTION..FUNCTION + code.len()].copy_from_slice(code);
    image[0x110..0x110 + TEXT.len()].copy_from_slice(TEXT);

    let first = u16::try_from(FUNCTION).unwrap();
    let mut places = vec![1];
    places.extend(words.iter().map(|word| first + word));
    Dos::new(&image, &places)
}

/// What the function made of `code` does with data addresses.
fn references(code: &[u8], words: &[u16]) -> Vec<(RefKind, u64)> {
    let image = with_code(code, words).open();
    let segments = Segments::new(image.mz().unwrap());
    let mut reader = Reader::new(&segments);
    let mut info = InstructionInfoFactory::new();
    let mut decoder = Decoder::with_ip(16, code, 0x1000_0020, DecoderOptions::NONE);
    let mut found = Vec::new();
    while decoder.can_decode() {
        let instruction = decoder.decode();
        found.extend(reader.read(&decoder, &instruction, &mut info));
    }

    found
}

#[test]
fn a_fixed_operand_lies_in_the_data_segment() {
    // mov ax, [0x20]; mov [0x22], ax; inc word [0x24]; call far [0x28]
    let code = [
        0xa1, 0x20, 0x00, 0xa3, 0x22, 0x00, 0xff, 0x06, 0x24, 0x00, 0xff, 0x1e, 0x28, 0x00,
    ];

    assert_eq!(
        references(&code, &[]),
        [
            (RefKind::DataRead, DATA_ADDRESS + 0x20),
            (RefKind::DataWrite, DATA_ADDRESS + 0x22),
            (RefKind::DataReadWrite, DATA_ADDRESS + 0x24),
            (RefKind::IndirectCallSlot, DATA_ADDRESS + 0x28),
        ]
    );
}

#[test]
fn far_pointers_are_joined_from_their_halves() {
    let expected = [(RefKind::DataAddress, DATA_ADDRESS + 0x10)];
    let forms: [(&[u8], &[u16]); 6] = [
        // push ds; push 0x10
        (&[0x1e, 0x6a, 0x10], &[]),
        // mov ax, 0x10; push ds; push ax
        (&[0xb8, 0x10, 0x00, 0x1e, 0x50], &[]),
        // push ds; mov ax, 0x10; push ax
        (&[0x1e, 0xb8, 0x10, 0x00, 0x50], &[]),
        // push DATA; push 0x10
        (&[0x68, DATA, 0x00, 0x6a, 0x10], &[1]),
        // mov dx, DATA; mov ax, 0x10
        (&[0xba, DATA, 0x00, 0xb8, 0x10, 0x00], &[1]),
        // mov [bp-2], ds; mov word [bp-4], 0x10
        (&[0x8c, 0x5e, 0xfe, 0xc7, 0x46, 0xfc, 0x10, 0x00], &[]),
    ];

    for (code, words) in forms {
        assert_eq!(references(code, words), expected, "{code:x?}");
    }
}

#[test]
fn a_dos_service_names_its_data_in_dx() {
    let forms: [(&[u8], bool); 5] = [
        // mov dx, 0x10; mov ah, 9; int 21h
        (&[0xba, 0x10, 0x00, 0xb4, 0x09, 0xcd, 0x21], true),
        // mov ax, 3D02h; mov dx, 0x10; int 21h
        (&[0xb8, 0x02, 0x3d, 0xba, 0x10, 0x00, 0xcd, 0x21], true),
        // mov dx, 0x10; mov ah, 2; int 21h: a character in dl
        (&[0xba, 0x10, 0x00, 0xb4, 0x02, 0xcd, 0x21], false),
        // mov dx, 0x10; mov ah, 9; xor ah, ah; int 21h
        (
            &[0xba, 0x10, 0x00, 0xb4, 0x09, 0x30, 0xe4, 0xcd, 0x21],
            false,
        ),
        // mov dx, 0x10; mov ah, 9; int 10h
        (&[0xba, 0x10, 0x00, 0xb4, 0x09, 0xcd, 0x10], false),
    ];

    for (code, is_pointer) in forms {
        let expected = is_pointer.then_some((RefKind::DataAddress, DATA_ADDRESS + 0x10));
        let expected: Vec<_> = expected.into_iter().collect();
        assert_eq!(references(code, &[]), expected, "{code:x?}");
    }
}

#[test]
fn an_offset_without_a_known_segment_is_no_address() {
    let forms: [&[u8]; 6] = [
        // push 0x10: a near pointer or a number
        &[0x6a, 0x10],
        // push ds; call +0; push 0x10
        &[0x1e, 0xe8, 0x00, 0x00, 0x6a, 0x10],
        // mov ds, ax; mov ax, [0x10]
        &[0x8e, 0xd8, 0xa1, 0x10, 0x00],
        // lds si, [bp+4]; mov ax, [0x10]
        &[0xc5, 0x76, 0x04, 0xa1, 0x10, 0x00],
        // mov ax, es:[0x10]
        &[0x26, 0xa1, 0x10, 0x00],
        // mov [bp-2], ds; mov word [bp-8], 0x10
        &[0x8c, 0x5e, 0xfe, 0xc7, 0x46, 0xf8, 0x10, 0x00],
    ];

    for code in forms {
        assert_eq!(references(code, &[]), [], "{code:x?}");
    }
}

#[test]
fn a_restored_ds_is_the_data_segment_again() {
    // push ds; mov ds, ax; pop ds; mov ax, [0x10]
    let code = [0x1e, 0x8e, 0xd8, 0x1f, 0xa1, 0x10, 0x00];

    assert_eq!(
        references(&code, &[]),
        [(RefKind::DataRead, DATA_ADDRESS + 0x10)]
    );
}

#[test]
fn a_string_leads_to_the_function_that_uses_it() {
    let scratch = fixtures::Scratch::new("dos-strings");
    let root = &scratch.0;
    // push ds; push 0x10; add sp, 4; ret
    let file = with_code(&[0x1e, 0x6a, 0x10, 0x83, 0xc4, 0x04, 0xc3], &[]);
    let binary_id = import_fixture(root, &file.file());
    let opener = || {
        let snapshot = crate::store::open_snapshot(root, &binary_id)?;
        let image = crate::lookup::open_image(&snapshot, |path| {
            crate::native_view::ImageSource::resolve_in_store(root, path)
        })?;
        Ok((snapshot, image))
    };
    let search = StringSearch {
        text: "level.dat".to_owned(),
        ..StringSearch::default()
    };

    let session = Session::new(root, &binary_id, &opener);
    let answer = onecall::find_string(&session, &search, 0, 8, 8).unwrap();

    assert_eq!(answer["total"], 1, "{answer}");
    let row = &answer["strings"][0];
    assert_eq!(row["address"], "0x10100010", "{answer}");
    assert_eq!(row["functions"][0]["address"], "0x10000020", "{answer}");
}

#[test]
fn a_string_a_com_program_prints_leads_to_its_function() {
    let scratch = fixtures::Scratch::new("dos-com-strings");
    let root = &scratch.0;
    // call 0106; int 20h; nop; mov dx, 010E; mov ah, 9; int 21h; ret
    let mut file = vec![0xe8, 0x03, 0x00, 0xcd, 0x20, 0x90];
    file.extend([0xba, 0x0e, 0x01, 0xb4, 0x09, 0xcd, 0x21, 0xc3]);
    file.extend(b"Hello, DOS\r\n$");
    let parent = import_fixture(root, &file);
    let path = crate::store::open_snapshot(root, &parent).unwrap();
    let view = crate::dos_view::firmware(&path, Some((root, &parent))).unwrap();
    let binary_id = view["binary_id"].as_str().unwrap().to_owned();
    let opener = || {
        let snapshot = crate::store::open_snapshot(root, &binary_id)?;
        let image = crate::lookup::open_image(&snapshot, |path| {
            crate::native_view::ImageSource::resolve_in_store(root, path)
        })?;
        Ok((snapshot, image))
    };
    let search = StringSearch {
        text: "Hello".to_owned(),
        ..StringSearch::default()
    };

    let session = Session::new(root, &binary_id, &opener);
    let answer = onecall::find_string(&session, &search, 0, 8, 8).unwrap();

    let row = &answer["strings"][0];
    assert_eq!(row["address"], "0xff0010e", "{answer}");
    assert_eq!(row["functions"][0]["address"], "0xff00106", "{answer}");
}
