use std::process::Command;

#[test]
fn command_help_runs_through_executable_entry_point() {
    let help = Command::new(env!("CARGO_BIN_EXE_zword"))
        .arg("--help")
        .output()
        .expect("running zword --help");
    assert!(
        help.status.success(),
        "{}",
        String::from_utf8_lossy(&help.stderr)
    );
    let stdout = String::from_utf8_lossy(&help.stdout);
    for command in [
        "apfs-file-extents",
        "cil-instructions",
        "cil-decompile",
        "cil-read-decompilation",
        "cil-sweep-prepare",
        "cil-sweep-page",
        "dex-decompile",
        "dex-read-decompilation",
        "dex-sweep-prepare",
        "dex-sweep-page",
        "i64-inspect",
        "jvm-decompile",
        "jvm-read-decompilation",
        "jvm-sweep-prepare",
        "jvm-sweep-classes",
        "sweep-export",
        "strings-build",
        "strings-xrefs",
        "functions",
        "symbols",
        "catalog",
        "decompile-at",
    ] {
        assert!(stdout.contains(command));
    }
}

#[test]
fn i64_inspect_pages_the_database_without_modifying_it() {
    let mut tree = vec![0; 256];
    tree[4..6].copy_from_slice(&128u16.to_le_bytes());
    tree[6..10].copy_from_slice(&1u32.to_le_bytes());
    tree[10..14].copy_from_slice(&1u32.to_le_bytes());
    tree[14..18].copy_from_slice(&1u32.to_le_bytes());
    tree[19..29].copy_from_slice(b"B-tree v2\0");
    tree[132..134].copy_from_slice(&1u16.to_le_bytes());
    tree[138..140].copy_from_slice(&100u16.to_le_bytes());
    tree[228..230].copy_from_slice(&1u16.to_le_bytes());
    tree[230] = b'k';
    tree[231..233].copy_from_slice(&1u16.to_le_bytes());
    tree[233] = b'v';
    let mut flags = vec![0; 0x4000];
    flags[..4].copy_from_slice(b"VA*\0");
    flags[4..8].copy_from_slice(&3u32.to_le_bytes());
    flags[8..12].copy_from_slice(&1u32.to_le_bytes());
    flags[12..16].copy_from_slice(&2048u32.to_le_bytes());
    flags[16..20].copy_from_slice(&2u32.to_le_bytes());
    flags[20..28].copy_from_slice(&0x1000u64.to_le_bytes());
    flags[28..36].copy_from_slice(&0x1001u64.to_le_bytes());
    flags[0x2000..0x2004].copy_from_slice(&0x190u32.to_le_bytes());
    let mut data = vec![0; 96];
    data[..4].copy_from_slice(b"IDA2");
    data[6..14].copy_from_slice(&96u64.to_le_bytes());
    data[14..22].copy_from_slice(&(105u64 + tree.len() as u64).to_le_bytes());
    data[26..30].copy_from_slice(b"\xdd\xcc\xbb\xaa");
    data[30..32].copy_from_slice(&6u16.to_le_bytes());
    for section in [&tree, &flags] {
        data.push(0);
        data.extend_from_slice(&(section.len() as u64).to_le_bytes());
        data.extend_from_slice(section);
    }
    let path = std::env::temp_dir().join(format!("zword-cli-i64-{}", std::process::id()));
    std::fs::write(&path, &data).unwrap();
    for (args, section, offset, limit) in [
        (vec![], "ranges", 0, 100),
        (
            vec!["--section", "records", "--offset", "1", "--limit", "1"],
            "records",
            1,
            1,
        ),
        (
            vec!["--section", "flags", "--limit", "256"],
            "flags",
            0,
            256,
        ),
        (vec!["--section", "names"], "names", 0, 100),
        (vec!["--section", "types"], "types", 0, 100),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_zword"))
            .arg("i64-inspect")
            .arg(&path)
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        let answer: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(
            answer,
            zword::i64::query(&path, section, offset, limit).unwrap()
        );
        if section == "types" {
            assert_eq!(answer["availability"], "no_til_section");
        }
    }
    for args in [
        vec!["--section", "unknown"],
        vec!["--limit", "0"],
        vec!["--limit", "257"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_zword"))
            .arg("i64-inspect")
            .arg(&path)
            .args(args)
            .output()
            .unwrap();
        assert!(!output.status.success());
    }
    let store = path.with_extension("store");
    let imported = Command::new(env!("CARGO_BIN_EXE_zword"))
        .arg("import")
        .arg(&path)
        .arg("--store")
        .arg(&store)
        .output()
        .unwrap();
    assert!(imported.status.success());
    let imported: serde_json::Value = serde_json::from_slice(&imported.stdout).unwrap();
    let id = imported["binary_id"].as_str().unwrap();
    for _ in 0..2 {
        let output = Command::new(env!("CARGO_BIN_EXE_zword"))
            .arg("i64-inspect")
            .arg(id)
            .arg("--store")
            .arg(&store)
            .args(["--section", "records"])
            .output()
            .unwrap();
        assert!(output.status.success());
        let page: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(page, zword::i64::query(&path, "records", 0, 100).unwrap());
    }
    std::fs::remove_dir_all(store).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), data);
    std::fs::remove_file(path).unwrap();
}

/// `wasm-sweep-run --all` finishes a WebAssembly sweep in one process, and
/// a later process reads the pseudocode it pinned.
#[test]
fn wasm_sweep_run_all_finishes_the_sweep_in_one_process() {
    let directory = std::env::temp_dir().join(format!("zword-cli-wasm-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    // One import, then 40 local () -> () bodies of one `nop`.
    let mut module = vec![0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 0x60, 0, 0];
    module.extend([2, 7, 1, 1, b'm', 1, b'f', 0, 0, 3, 41, 40]);
    module.extend([0; 40]);
    module.extend([10, 161, 1, 40]);
    for _ in 0..40 {
        module.extend([3, 0, 0x01, 0x0b]);
    }
    let source = directory.join("module.wasm");
    std::fs::write(&source, &module).unwrap();
    let store = directory.join("store");
    let zword = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_zword"))
            .args(args)
            .arg("--store")
            .arg(&store)
            .output()
            .unwrap()
    };
    let answer = |args: &[&str]| -> serde_json::Value {
        let output = zword(args);
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    };
    let imported = answer(&["import", source.to_str().unwrap()]);
    let id = imported["binary_id"].as_str().unwrap();
    let prepared = answer(&["wasm-sweep-prepare", id]);
    let sweep = prepared["sweep_id"].as_str().unwrap();
    assert_eq!(prepared["pending"], 40);
    let refused = zword(&["wasm-sweep-run", id, sweep, "--all", "--max-functions", "4"]);
    assert!(!refused.status.success());

    let done = answer(&["wasm-sweep-run", id, sweep, "--all"]);
    assert_eq!(
        (
            &done["processed_this_call"],
            &done["complete"],
            &done["pending"]
        ),
        (&40.into(), &40.into(), &0.into())
    );
    let page = answer(&[
        "wasm-sweep-page",
        id,
        sweep,
        "--offset",
        "1",
        "--limit",
        "40",
    ]);
    let entries = page["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 40);
    for entry in [&entries[0], &entries[39]] {
        let index = entry["function_index"].to_string();
        let artifact = entry["result"]["artifact_id"].as_str().unwrap();
        let read = answer(&["wasm-read-decompilation", id, &index, artifact]);
        assert_eq!(read["lines"].as_array().unwrap().len(), 2);
    }
    let again = answer(&["wasm-sweep-run", id, sweep, "--all"]);
    assert_eq!(again["processed_this_call"], 0);
    std::fs::remove_dir_all(directory).unwrap();
}
