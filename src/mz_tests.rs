//! Tests of the DOS program loader, and of what discovery, references and
//! pseudocode make of its segments.

use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use super::*;
use crate::analysis::Limits;
use crate::image::Image;

/// Bytes of the header [`program`] writes, before its relocation table.
const HEADER: usize = 0x20;

/// A DOS program: `image` after a header whose relocation table names the
/// `segment:offset` places in `relocations`. `entry` is CS:IP.
pub(crate) fn program(image: &[u8], relocations: &[(u16, u16)], entry: (u16, u16)) -> Vec<u8> {
    let header = (HEADER + relocations.len() * 4).next_multiple_of(16);
    let mut file = vec![0; header];
    file.extend_from_slice(image);
    let size = file.len();

    let mut put = |at: usize, value: usize| {
        file[at..at + 2].copy_from_slice(&u16::try_from(value).unwrap().to_le_bytes());
    };
    put(0x00, 0x5a4d);
    put(0x02, size % 512);
    put(0x04, size.div_ceil(512));
    put(0x06, relocations.len());
    put(0x08, header / 16);
    put(0x14, usize::from(entry.1));
    put(0x16, usize::from(entry.0));
    put(0x18, HEADER);
    for (index, &(segment, offset)) in relocations.iter().enumerate() {
        put(HEADER + index * 4, usize::from(offset));
        put(HEADER + index * 4 + 2, usize::from(segment));
    }

    file
}

/// Open `file` as an image.
pub(crate) fn open(file: &[u8]) -> Result<Image> {
    Image::open_snapshot_bytes(Path::new("program.exe"), Arc::from(file.to_vec()))
}

/// Three segments. Code at 0 calls code at paragraph 2 and loads the number
/// of the data segment at paragraph 4. The data holds a table that looks
/// like a relocated far call to its own offset 0x10.
pub(crate) fn three_segments() -> Vec<u8> {
    let mut image = vec![0; 0x60];
    // mov ax, 4; mov ds, ax; call far 2:0004; ret
    image[..11].copy_from_slice(&[
        0xb8, 0x04, 0x00, 0x8e, 0xd8, 0x9a, 0x04, 0x00, 0x02, 0x00, 0xc3,
    ]);
    // inc ax; retf
    image[0x24..0x26].copy_from_slice(&[0x40, 0xcb]);
    // call far 4:0010
    image[0x40..0x45].copy_from_slice(&[0x9a, 0x10, 0x00, 0x04, 0x00]);
    image[0x50..].fill(0x90);

    program(&image, &[(0, 1), (0, 8), (4, 3)], (0, 0))
}

/// Parse `file` as [`Image::open`] would.
fn parsed(file: &[u8]) -> Program {
    let mut cursor = Cursor::new(file);
    assert!(probe(&mut cursor).unwrap());

    parse(&mut cursor).unwrap()
}

#[test]
fn far_calls_of_known_code_tell_code_from_data() {
    let program = parsed(&three_segments());
    let segments: Vec<_> = program
        .segments
        .iter()
        .map(|segment| (segment.paragraph, segment.file_size, segment.is_code))
        .collect();

    assert_eq!(
        segments,
        [
            // Each runs to the end of the paragraph the next one starts in.
            (0x1000, 0x2f, true),
            (0x1002, 0x2f, true),
            (0x1004, 0x20, false)
        ]
    );
    assert_eq!(program.entry, 0x1000_0000);
    // The table's look-alike is no transfer: nothing decodes it.
    assert_eq!(
        program.far_transfers.keys().copied().collect::<Vec<_>>(),
        [0x1000_0006]
    );
    assert_eq!(program.unmapped_bytes, 0);
    assert_eq!(program.trailing_bytes, 0);
}

/// Three segments. Code at 0 loads the number of the segment at paragraph 4
/// with `load` and then calls far to its start, which holds `target`.
fn calls_into_its_data(load: [u8; 5], target: &[u8]) -> Vec<u8> {
    let mut image = vec![0; 0x60];
    image[..5].copy_from_slice(&load);
    // call far 4:0000; call far 2:0000; ret
    image[5..16].copy_from_slice(&[
        0x9a, 0x00, 0x00, 0x04, 0x00, 0x9a, 0x00, 0x00, 0x02, 0x00, 0xc3,
    ]);
    // retf
    image[0x20] = 0xcb;
    image[0x40..0x40 + target.len()].copy_from_slice(target);

    program(&image, &[(0, 1), (0, 8), (0, 13)], (0, 0))
}

#[test]
fn far_calls_to_jump_slots_do_not_make_the_data_segment_code() {
    /// mov di, 4; mov ds, di
    const LOAD_DS: [u8; 5] = [0xbf, 0x04, 0x00, 0x8e, 0xdf];
    /// mov di, 4; mov ss, di
    const LOAD_SS: [u8; 5] = [0xbf, 0x04, 0x00, 0x8e, 0xd7];
    /// mov di, 4; mov es, di
    const LOAD_ES: [u8; 5] = [0xbf, 0x04, 0x00, 0x8e, 0xc7];
    /// jmp far 0:0, not relocated
    const JUMP: &[u8] = &[0xea, 0, 0, 0, 0];

    for (load, slot) in [(LOAD_DS, JUMP), (LOAD_SS, JUMP), (LOAD_SS, &[0; 5])] {
        let image = open(&calls_into_its_data(load, slot)).unwrap();
        let found =
            crate::discovery::discover(&image, crate::discovery::DiscoveryLimits::default());
        let starts: Vec<_> = found.candidates.iter().map(|found| found.address).collect();

        assert!(!image.is_executable_address(0x1004_0000));
        assert_eq!(starts, [0x1000_0000, 0x1002_0000]);
        // The call still names its target.
        assert_eq!(image.dos_far_target(0x1000_0005), Some(0x1004_0000));
    }

    // A function in the data segment (push bp; retf), or a jump elsewhere.
    for (load, target) in [(LOAD_SS, [0x55, 0xcb].as_slice()), (LOAD_ES, JUMP)] {
        let image = open(&calls_into_its_data(load, target)).unwrap();
        assert!(image.is_executable_address(0x1004_0000));
    }
}

#[test]
fn a_filled_jump_slot_leads_to_its_function() {
    let mut image = vec![0; 0x60];
    // mov di, 4; mov ss, di; call far 4:0000; ret
    image[..11].copy_from_slice(&[
        0xbf, 0x04, 0x00, 0x8e, 0xd7, 0x9a, 0x00, 0x00, 0x04, 0x00, 0xc3,
    ]);
    // retf
    image[0x22] = 0xcb;
    // jmp far 2:0002, called; jmp far 5:0000, not called
    image[0x40..0x4a]
        .copy_from_slice(&[0xea, 0x02, 0x00, 0x02, 0x00, 0xea, 0x00, 0x00, 0x05, 0x00]);
    let file = program(&image, &[(0, 1), (0, 8), (4, 3), (4, 8)], (0, 0));

    let image = open(&file).unwrap();
    let found = crate::discovery::discover(&image, crate::discovery::DiscoveryLimits::default());
    let starts: Vec<_> = found.candidates.iter().map(|found| found.address).collect();

    // Only the slot leads to the second function.
    assert_eq!(starts, [0x1000_0000, 0x1002_0002]);
    assert!(!image.is_executable_address(0x1004_0000));
    assert!(!image.is_executable_address(0x1005_0000));
}

#[test]
fn a_table_in_a_data_segment_is_never_a_function() {
    let image = open(&three_segments()).unwrap();
    let found = crate::discovery::discover(&image, crate::discovery::DiscoveryLimits::default());
    let starts: Vec<_> = found.candidates.iter().map(|found| found.address).collect();

    // The second one is reached by the far call alone.
    assert_eq!(starts, [0x1000_0000, 0x1002_0004]);
    assert!(!image.is_executable_address(0x1004_0000));
    let limits = Limits {
        max_instructions: 100,
        max_blocks: 10,
    };
    let data = crate::analysis::analyze_function(&image, 0x1004_0000, limits);
    assert!(data.is_err() || data.unwrap().blocks.is_empty());
}

#[test]
fn a_far_call_becomes_a_direct_call() {
    let image = open(&three_segments()).unwrap();
    let limits = Limits {
        max_instructions: 100,
        max_blocks: 10,
    };
    let graph = crate::analysis::analyze_function(&image, 0x1000_0000, limits).unwrap();
    let ir = crate::ir::lift_function(&graph);
    let calls = ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .flat_map(|instruction| &instruction.effects)
        .any(|effect| {
            matches!(
                effect,
                crate::ir::Effect::Call {
                    target: crate::ir::ControlTarget::Direct {
                        address: 0x1002_0004
                    }
                }
            )
        });

    assert!(calls);
}

#[test]
fn an_entry_segment_may_start_before_the_image() {
    // CS = -10h, IP = 100h, as in a converted `.COM` program.
    let program = parsed(&program(&[0xc3; 0x20], &[], (0xfff0, 0x100)));

    assert_eq!(program.entry, 0x0ff0_0100);
    assert_eq!(program.segments[0].address(), 0x0ff0_0100);
    assert!(program.segments[0].is_code);
}

#[test]
fn bytes_no_segment_reaches_are_counted() {
    let program = parsed(&program(&vec![0x90; 0x1_2000], &[], (0, 0)));

    assert_eq!(program.segments.len(), 1);
    assert_eq!(program.segments[0].file_size, 0x1_0000);
    assert_eq!(program.unmapped_bytes, 0x2000);
}

#[test]
fn malformed_headers_are_not_dos_programs() {
    let base = three_segments();
    let refused = |change: &dyn Fn(&mut Vec<u8>)| {
        let mut file = base.clone();
        change(&mut file);
        assert!(!probe(&mut Cursor::new(&file[..])).unwrap());
    };

    refused(&|file| file.truncate(0x30));
    refused(&|file| file.truncate(file.len() - 1));
    refused(&|file| file[0x04..0x06].fill(0));
    refused(&|file| file[0x08..0x0a].fill(0));
    refused(&|file| file[0x06..0x08].fill(0xff));
    refused(&|file| file[0x16..0x18].copy_from_slice(&[0x00, 0x10]));
    // A new-style header, and one a damaged PE names.
    refused(&|file| {
        file[0x3c..0x40].copy_from_slice(&0x40_u32.to_le_bytes());
        file[0x40..0x44].copy_from_slice(b"PE\0\0");
    });
    refused(&|file| {
        file[0x18] = 0x40;
        file[0x3c..0x40].copy_from_slice(&0x4000_u32.to_le_bytes());
    });
}

#[test]
fn text_where_a_new_header_offset_would_be_is_no_new_header() {
    // A packed program: its relocation table is late, and 0x3c holds text.
    let mut file = three_segments();
    file[0x18] = 0x40;
    file[0x06] = 0;
    file[0x3c..0x40].copy_from_slice(b"c. A");

    assert!(probe(&mut Cursor::new(&file[..])).unwrap());
}

#[test]
fn dos_calls_return_unless_they_end_the_program() {
    // mov ah, 30h; int 21h; call 0x10; mov ax, 4C00h; int 21h; then a call
    // to 0x14 that nothing reaches.
    let mut image = vec![0xc3; 0x20];
    image[..15].copy_from_slice(&[
        0xb4, 0x30, 0xcd, 0x21, 0xe8, 0x09, 0x00, 0xb8, 0x00, 0x4c, 0xcd, 0x21, 0xe8, 0x05, 0x00,
    ]);
    let image = open(&program(&image, &[], (0, 0))).unwrap();
    let found = crate::discovery::discover(&image, crate::discovery::DiscoveryLimits::default());
    let starts: Vec<_> = found.candidates.iter().map(|found| found.address).collect();

    assert_eq!(starts, [0x1000_0000, 0x1000_0010]);
    assert!(interrupt_returns(0x10, &[]));
    assert!(!interrupt_returns(0x20, &[]));
    assert!(!interrupt_returns(0x3f, &[]));
    assert!(!interrupt_returns(0x21, &[0xb4, 0x4c, 0x8a, 0x46, 0x04]));
}

#[test]
fn mutated_programs_never_panic() {
    let base = three_segments();
    let mut state = 0x5eed_0083_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state & 0xffff).unwrap()
    };
    let limits = Limits {
        max_instructions: 200,
        max_blocks: 40,
    };
    let mut opened = 0;

    for _ in 0..3000 {
        let mut file = base.clone();
        for _ in 0..=next() % 4 {
            let at = next() % file.len();
            file[at] = next().to_le_bytes()[0];
        }
        let Ok(image) = open(&file) else {
            continue;
        };

        opened += usize::from(image.info.format == FORMAT);
        image.dos_segments();
        for segment in &image.info.segments {
            if let Ok(graph) = crate::analysis::analyze_function(&image, segment.address, limits) {
                crate::ir::lift_function(&graph);
            }
        }
    }

    assert!(opened > 500, "{opened}");
}
