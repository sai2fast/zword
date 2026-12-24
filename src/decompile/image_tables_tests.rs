//! The whole-image tables kept in a store: a second process builds none of
//! them, answers as one that built them does, and ignores a damaged file.

use super::{TableStore, ascending, kept};
use crate::image::Image;
use crate::strings::fixtures::Scratch;
use std::cell::Cell;
use std::path::{Path, PathBuf};

fn stored(tag: &str) -> (Scratch, String, Image) {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/itanium_names/names-gcc-O2.so");
    let scratch = Scratch::new(tag);
    let id = crate::store::snapshot_input(&path, &scratch.0, 1 << 30)
        .unwrap()
        .binary_id;
    let snapshot = crate::store::open_snapshot(&scratch.0, &id).unwrap();
    let image = Image::open(&snapshot).unwrap();
    (scratch, id, image)
}

/// Reads the numbers of a table, counting how often it is built.
fn numbers(store: &TableStore, fingerprint: u64, builds: &Cell<usize>) -> Vec<u64> {
    kept(
        Some(store),
        "numbers",
        fingerprint,
        |rows: &Vec<u64>, writer| writer.list(rows, |writer, &row| writer.u64(row)),
        |reader| {
            let rows = reader.list(8, super::Reader::u64)?;
            ascending(&rows, |row| *row).then_some(rows)
        },
        || {
            builds.set(builds.get() + 1);
            vec![1, 5, 9]
        },
    )
}

fn file_of(store: &TableStore, kind: &str) -> PathBuf {
    store.path(kind, false).expect("the table directory").1
}

#[test]
fn a_table_is_built_once_and_again_when_its_file_is_not_usable() {
    let (scratch, id, _) = stored("image-tables-once");
    let store = TableStore::new(&scratch.0, &id);
    let builds = Cell::new(0);
    for _ in 0..3 {
        assert_eq!(numbers(&store, 7, &builds), [1, 5, 9]);
    }
    assert_eq!(builds.get(), 1);
    // Another fingerprint: built from other inputs.
    assert_eq!(numbers(&store, 8, &builds), [1, 5, 9]);
    assert_eq!(builds.get(), 2);
    // A flipped byte fails the digest.
    let file = file_of(&store, "numbers");
    let mut bytes = std::fs::read(&file).unwrap();
    bytes[20] ^= 1;
    std::fs::write(&file, bytes).unwrap();
    assert_eq!(numbers(&store, 8, &builds), [1, 5, 9]);
    assert_eq!(builds.get(), 3);
    assert_eq!(numbers(&store, 8, &builds), [1, 5, 9]);
    assert_eq!(builds.get(), 3);
}

#[test]
fn a_count_past_the_body_is_refused_without_allocating() {
    let (scratch, id, _) = stored("image-tables-count");
    let store = TableStore::new(&scratch.0, &id);
    store.save("count", 0, |writer| writer.u64(u64::MAX));
    let read = store.load("count", 0, |reader| reader.list(8, super::Reader::u64));
    assert!(read.is_none());
}

#[test]
fn another_binary_names_another_file() {
    let (scratch, id, _) = stored("image-tables-binary");
    let store = TableStore::new(&scratch.0, &id);
    store.save("x", 0, |_| {});
    let other = "0".repeat(64);
    assert!(store.load("x", 0, |_| Some(())).is_some());
    assert!(
        TableStore::new(&scratch.0, &other)
            .load("x", 0, |_| Some(()))
            .is_none()
    );
}

#[test]
fn a_caller_index_read_back_is_the_one_built() {
    use crate::decompile::return_uses::CallerIndex;
    let (scratch, id, image) = stored("image-tables-callers");
    let store = TableStore::new(&scratch.0, &id);
    let built = CallerIndex::build(&image).expect("an index");
    let first = CallerIndex::build_kept(&image, Some(&store)).expect("an index");
    assert!(file_of(&store, "callers").is_file());
    let second = CallerIndex::build_kept(&image, Some(&store)).expect("an index");
    let shown = format!("{built:?}");
    assert_eq!(shown, format!("{first:?}"));
    assert_eq!(shown, format!("{second:?}"));
}

#[test]
fn a_new_table_replaces_only_its_kind_of_another_build() {
    let (scratch, id, _) = stored("image-tables-replaced");
    let store = TableStore::new(&scratch.0, &id);
    store.save("evidence-forwarded", 0, |_| {});
    let other_kind = file_of(&store, "evidence-forwarded");
    let old = other_kind.with_file_name(format!("evidence-{}.bin", "0".repeat(64)));
    std::fs::write(&old, b"another build").unwrap();
    store.save("evidence", 0, |_| {});
    assert!(!old.exists());
    assert!(other_kind.is_file() && file_of(&store, "evidence").is_file());
}
