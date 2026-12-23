//! Tests of wrapped `.COM` programs, from the header to string search.

use super::*;
use crate::mz::tests::open;
use crate::onecall::{self, Session, StringSearch};
use crate::strings::{fixtures, import_fixture};

/// The address of offset 0 of the program's segment.
const SEGMENT_ADDRESS: u64 = 0x0ff0_0000;

/// A `.COM` program that prints a string through a function, and ends.
fn hello() -> Vec<u8> {
    // call 0106; int 20h; nop
    let mut image = vec![0xe8, 0x03, 0x00, 0xcd, 0x20, 0x90];
    // mov dx, 010E; mov ah, 9; int 21h; ret
    image.extend([0xba, 0x0e, 0x01, 0xb4, 0x09, 0xcd, 0x21, 0xc3]);
    image.extend(b"Hello, DOS\r\n$");

    image
}

#[test]
fn a_program_starts_at_offset_100h_of_its_segment() {
    let image = open(&wrap(hello()).unwrap()).unwrap();
    let found = crate::discovery::discover(&image, crate::discovery::DiscoveryLimits::default());
    let starts: Vec<_> = found.candidates.iter().map(|found| found.address).collect();

    assert_eq!(image.info.entry, Some(SEGMENT_ADDRESS + 0x100));
    assert_eq!(starts, [SEGMENT_ADDRESS + 0x100, SEGMENT_ADDRESS + 0x106]);
    assert_eq!(
        image.read_code(SEGMENT_ADDRESS + 0x100, 27).unwrap(),
        hello()
    );
}

#[test]
fn a_string_printed_by_dos_leads_to_its_function() {
    let scratch = fixtures::Scratch::new("dos-com");
    let root = &scratch.0;
    let binary_id = import_fixture(root, &wrap(hello()).unwrap());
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

#[test]
fn files_dos_would_not_load_as_com_are_refused() {
    assert!(wrap(Vec::new()).is_err());
    assert!(wrap(b"MZ\x90\x00".to_vec()).is_err());
    assert!(wrap(vec![0x90; MAX_BYTES + 1]).is_err());

    let longest = open(&wrap(vec![0x90; MAX_BYTES]).unwrap()).unwrap();
    assert!(longest.is_executable_address(SEGMENT_ADDRESS + u64::from(STACK) - 1));
}
