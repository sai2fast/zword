use super::*;

fn scratch(name: &str) -> PathBuf {
    #[cfg(windows)]
    let base = PathBuf::from(std::env::var_os("LOCALAPPDATA").expect("LOCALAPPDATA"));
    #[cfg(not(windows))]
    let base = std::env::temp_dir();
    let dir = base.join(format!(
        "zword-dyld-inplace-unit-{name}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn the_store_root_is_found_only_for_a_stored_object_path() {
    let id = "ab".to_owned() + &"0".repeat(62);
    let root = Path::new("/tmp/store");
    let stored = root.join("objects").join("ab").join(&id).join("input.bin");
    assert_eq!(store_root_of(&stored), Some(root));
    let wrong_shard = root.join("objects").join("cd").join(&id).join("input.bin");
    assert_eq!(store_root_of(&wrong_shard), None);
    let not_objects = root.join("other").join("ab").join(&id).join("input.bin");
    assert_eq!(store_root_of(&not_objects), None);
    assert_eq!(store_root_of(Path::new("/tmp/input.bin")), None);
}

/// A member with no in-place record is left to the caller's own error; a
/// recorded member whose file changed is a failure naming its digest.
#[test]
fn members_resolve_only_from_verified_in_place_records() {
    let dir = scratch("records");
    let root = dir.join("store");
    let descriptor_id = "cd".to_owned() + &"1".repeat(62);
    let descriptor = root
        .join("objects")
        .join("cd")
        .join(&descriptor_id)
        .join("input.bin");
    let source = dir.join("source.bin");
    fs::write(&source, b"cache bytes").unwrap();
    File::options()
        .write(true)
        .open(&source)
        .unwrap()
        .set_modified(SystemTime::now() - std::time::Duration::from_secs(60))
        .unwrap();
    let (digest, _) = snapshot_verify::hash_file(&File::open(&source).unwrap()).unwrap();
    assert_eq!(resolve_member(&descriptor, &digest).unwrap(), None);

    let file = File::open(&source).unwrap();
    let (recorded, hashed, _) =
        digest_source(&root, 0, FileRole::Main, &source, &file, u64::MAX).unwrap();
    assert_eq!(recorded.sha256, digest);
    assert_eq!(recorded.verification, Verification::FullHash);
    assert_eq!(hashed, 11);
    assert_eq!(
        resolve_member(&descriptor, &digest).unwrap().as_deref(),
        Some(source.as_path())
    );
    // Another digest with no record is still the caller's error.
    assert_eq!(resolve_member(&descriptor, &"e".repeat(64)).unwrap(), None);
    // On Unix the record vouches for a repeat; Windows hashes again.
    let (again, hashed, _) =
        digest_source(&root, 0, FileRole::Main, &source, &file, u64::MAX).unwrap();
    assert_eq!(again.sha256, digest);
    if cfg!(unix) {
        assert_eq!(again.verification, Verification::IdentityRecord);
        assert_eq!(hashed, 0);
    } else {
        assert_eq!(again.verification, Verification::FullHash);
    }

    // Same size, different bytes, timestamp restored.
    let modified = fs::metadata(&source).unwrap().modified().unwrap();
    fs::write(&source, b"cache bytez").unwrap();
    File::options()
        .write(true)
        .open(&source)
        .unwrap()
        .set_modified(modified)
        .unwrap();
    let error = resolve_member(&descriptor, &digest)
        .unwrap_err()
        .to_string();
    assert!(error.contains("changed since it was selected"), "{error}");
    assert!(error.contains(&digest), "{error}");
    assert!(!error.contains(&source.display().to_string()), "{error}");
    // A different size is caught before any hash.
    fs::write(&source, b"longer cache bytes").unwrap();
    let error = resolve_member(&descriptor, &digest)
        .unwrap_err()
        .to_string();
    assert!(error.contains("changed size"), "{error}");
    assert!(!error.contains(&source.display().to_string()), "{error}");
    fs::remove_file(&source).unwrap();
    let error = resolve_member(&descriptor, &digest)
        .unwrap_err()
        .to_string();
    assert!(error.contains("is missing"), "{error}");
    assert!(!error.contains(&source.display().to_string()), "{error}");
    let _ = fs::remove_dir_all(&dir);
}

/// An export that carries only store files refuses an in-place view and names
/// each cache source digest the store does not hold; a fully stored view, a sparse
/// view's absence, and any non-dyld snapshot pass.
#[test]
fn exports_refuse_an_in_place_view_naming_its_unstored_cache_files() {
    let dir = scratch("export");
    let root = dir.join("store");
    let source = dir.join("main.cache");
    fs::write(&source, b"main cache bytes").unwrap();
    let file = File::open(&source).unwrap();
    let (main, _, _) = digest_source(&root, 0, FileRole::Main, &source, &file, u64::MAX).unwrap();
    let subcache = "f".repeat(64);
    let mut descriptor = Vec::new();
    descriptor.extend_from_slice(b"ZWDYV002");
    descriptor.extend_from_slice(main.sha256.as_bytes());
    descriptor.extend_from_slice(&3_u64.to_le_bytes());
    descriptor.extend_from_slice(&0_u64.to_le_bytes());
    descriptor.extend_from_slice(subcache.as_bytes());
    let snapshot = dir.join("view.bin");
    fs::write(&snapshot, &descriptor).unwrap();

    let error = ensure_members_stored(&root, &snapshot, "seal a capsule")
        .unwrap_err()
        .to_string();
    assert!(error.contains("cannot seal a capsule"), "{error}");
    assert!(error.contains("2 of its cache files"), "{error}");
    assert!(error.contains("main (SHA-256"), "{error}");
    assert!(error.contains(&main.sha256), "{error}");
    assert!(!error.contains(&source.display().to_string()), "{error}");
    assert!(
        error.contains(&format!(
            "subcache (SHA-256 {subcache}, no in-place source record"
        )),
        "{error}"
    );
    assert!(error.contains("copy true"), "{error}");

    // With only the main cache stored, the error names the subcache alone.
    let object = store::object_directory(&root, &main.sha256, true).unwrap();
    fs::write(object.join("input.bin"), b"main cache bytes").unwrap();
    let error = ensure_members_stored(&root, &snapshot, "seal a capsule")
        .unwrap_err()
        .to_string();
    assert!(error.contains("1 of its cache files"), "{error}");
    assert!(!error.contains(&main.sha256), "{error}");
    assert!(error.contains(&subcache), "{error}");

    let object = store::object_directory(&root, &subcache, true).unwrap();
    fs::write(object.join("input.bin"), b"subcache").unwrap();
    ensure_members_stored(&root, &snapshot, "seal a capsule").unwrap();

    fs::write(&snapshot, b"\x7fELF not a view").unwrap();
    ensure_members_stored(&root, &snapshot, "seal a capsule").unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_size_limit_refuses_a_source_before_hashing() {
    let dir = scratch("limit");
    let source = dir.join("source.bin");
    fs::write(&source, vec![0_u8; 64]).unwrap();
    let file = File::open(&source).unwrap();
    let error = digest_source(&dir.join("store"), 0, FileRole::Main, &source, &file, 63)
        .unwrap_err()
        .to_string();
    assert!(error.contains("above configured limit"), "{error}");
    assert!(!error.contains(&source.display().to_string()), "{error}");
    let missing = dir.join("missing-source.bin");
    let error = digest_source(&dir.join("store"), 0, FileRole::Main, &missing, &file, 64)
        .unwrap_err()
        .to_string();
    assert!(error.contains("missing or unreadable"), "{error}");
    assert!(!error.contains(&missing.display().to_string()), "{error}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn live_evidence_key_distinguishes_companion_sets_without_changing_descriptor() {
    let base = scratch("evidence-key");
    let root = base.join("store");
    let id = "a".repeat(64);
    let other = "b".repeat(64);
    assert!(live_evidence(&root, &id).is_none());
    let record = family_record(&root, &id, true).unwrap();
    store::object_directory(&root, &id, true).unwrap();
    let before = serde_json::to_vec(&(&id, vec![&other])).unwrap();
    write_atomic(&record, &before).unwrap();
    let (key, missing) = live_evidence(&root, &id).unwrap();
    assert_eq!(missing, vec![other.clone()]);
    assert!(live_evidence(&root, &other).is_none());
    write_atomic(
        &record,
        &serde_json::to_vec(&(&id, vec!["c".repeat(64)])).unwrap(),
    )
    .unwrap();
    assert_ne!(live_evidence(&root, &id).unwrap().0, key);
    write_atomic(&record, &before).unwrap();
    assert_eq!(live_evidence(&root, &id).unwrap().0, key);
    let _ = fs::remove_dir_all(&base);
}
