use super::*;

#[test]
fn printed_names_are_c_identifiers() {
    assert_eq!(c_identifier("CreateFileW"), "CreateFileW");
    // Go spells packages, receivers and closures with punctuation.
    assert_eq!(
        c_identifier("runtime.morestack_noctxt"),
        "runtime_morestack_noctxt"
    );
    assert_eq!(c_identifier("fmt.(*pp).doPrintf"), "fmt_pp_doPrintf");
    assert_eq!(c_identifier("CFoo::~CFoo"), "CFoo::~CFoo");
    assert_eq!(c_identifier("ns::Outer::f"), "ns::Outer::f");
    // A comment terminator, a newline or a quote cannot pass.
    assert_eq!(c_identifier("a*/b\n\"c"), "a_b_c");
    assert_eq!(c_identifier("9lives"), "_9lives");
    assert_eq!(c_identifier(""), "_");
    assert_eq!(c_identifier("::"), "_");
    // Leading and trailing underscores the name itself has are kept.
    assert_eq!(c_identifier("__libc_start_main"), "__libc_start_main");
    assert_eq!(c_identifier("x_"), "x_");
    assert!(c_identifier(&"y".repeat(4000)).len() <= MAX_NAME_BYTES);
}

#[test]
fn go_names_map_each_character_to_one_identifier_character() {
    // Spelled by hand, one `_` per character outside [A-Za-z0-9_].
    assert_eq!(
        go_identifier("go/token.(*FileSet).file"),
        "go_token___FileSet__file"
    );
    assert_eq!(go_identifier("time.Time.Date"), "time_Time_Date");
    // A pointer and a value receiver of the same method stay apart.
    assert_ne!(go_identifier("p.(*T).m"), go_identifier("p.T.m"));
    assert_eq!(go_identifier("p.(*T).m"), "p___T__m");
    assert_eq!(go_identifier("p.T.m"), "p_T_m");
    // Trailing punctuation of a generic instantiation is kept as `_`.
    assert_eq!(
        go_identifier("internal/bytealg.LastIndexRabinKarp[go.shape.string]"),
        "internal_bytealg_LastIndexRabinKarp_go_shape_string_"
    );
    // A closure, an ABI suffix, a non-ASCII letter (one character, two
    // bytes in UTF-8) and a comment terminator.
    assert_eq!(go_identifier("main.main.func1"), "main_main_func1");
    assert_eq!(
        go_identifier("runtime.systemstack.abi0"),
        "runtime_systemstack_abi0"
    );
    assert_eq!(go_identifier("p.\u{e9}t\u{e9}"), "p__t_");
    assert_eq!(go_identifier("a*/b"), "a__b");
    assert_eq!(go_identifier(""), "_");
    assert_eq!(go_identifier("9"), "_9");
    assert!(go_identifier(&"y".repeat(4000)).chars().count() <= MAX_GO_NAME_CHARS + 1);
}

#[test]
fn a_go_name_takes_the_abi0_suffix_its_symbol_carries() {
    let go = |address: u64, name: &str| (address, NameSource::GoRuntime, name.to_owned(), None);
    let symbol = |address: u64, name: &str| (address, NameSource::Symbol, name.to_owned(), None);
    let mut candidates = vec![
        go(0x10, "runtime.fcntl"),
        symbol(0x10, "_runtime.fcntl.abi0"),
        go(0x20, "runtime.fcntl"),
        symbol(0x20, "_runtime.fcntl"),
        go(0x30, "main.f"),
        symbol(0x30, "_other.abi0"),
    ];
    candidates.sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
    go_abi_suffixes(&mut candidates, "macho");
    let go_names: Vec<(u64, &str)> = candidates
        .iter()
        .filter(|candidate| candidate.1 == NameSource::GoRuntime)
        .map(|candidate| (candidate.0, candidate.2.as_str()))
        .collect();
    // The assembly function and its register-convention wrapper differ;
    // a symbol that does not spell the Go name changes nothing.
    assert_eq!(
        go_names,
        [
            (0x10, "runtime.fcntl.abi0"),
            (0x20, "runtime.fcntl"),
            (0x30, "main.f")
        ]
    );
    // ELF symbols carry no leading underscore.
    let mut elf = vec![
        go(0x40, "runtime.morestack"),
        symbol(0x40, "runtime.morestack.abi0"),
    ];
    go_abi_suffixes(&mut elf, "elf");
    assert_eq!(elf[0].2, "runtime.morestack.abi0");
}

#[test]
fn display_names_follow_the_format_conventions() {
    // Mach-O prefixes C names with one underscore.
    assert_eq!(display_name("_objc_msgSend", "macho"), "objc_msgSend");
    assert_eq!(display_name("_objc_msgSend", "elf"), "_objc_msgSend");
    // An ELF symbol version names the version, not the function.
    assert_eq!(display_name("memcpy@GLIBC_2.14", "elf"), "memcpy");
    // Decorated C++ names are shown qualified.
    assert_eq!(
        display_name("?Release@CFoo@@UEAAKXZ", "pe"),
        "CFoo::Release"
    );
    assert_eq!(display_name("_ZN3foo3barEv", "elf"), "foo::bar");
    assert_eq!(display_name("__ZN3foo3barEv", "macho"), "foo::bar");
    // A decoration this module does not read stays recognisable.
    assert_eq!(display_name("??$Make@H@@YAXXZ", "pe"), "_Make_H_YAXXZ");
}

#[test]
fn x86_plt_entries_are_found_at_every_entry_point() {
    // endbr64; bnd jmp [rip+0x10] at 0x1000 (Intel SDM encodings): the
    // jump is at 0x1005 and ends at 0x100b, so the slot is 0x101b.
    let bytes = [
        0xf3, 0x0f, 0x1e, 0xfa, 0xf2, 0xff, 0x25, 0x10, 0x00, 0x00, 0x00, 0xcc,
    ];
    let mut found = x86_stub_entries(0x1000, &bytes);
    found.sort_unstable();
    assert_eq!(
        found,
        [(0x1000, 0x101b), (0x1004, 0x101b), (0x1005, 0x101b)]
    );
    // A negative displacement: jmp [rip-0x20] at 0x2000 reads 0x1fe6.
    assert_eq!(
        x86_stub_entries(0x2000, &[0xff, 0x25, 0xe0, 0xff, 0xff, 0xff]),
        [(0x2000, 0x1fe6)]
    );
}

#[test]
fn aarch64_plt_entries_resolve_their_slot() {
    // bti c; adrp x16, #1 page; ldr x17, [x16, #0x18]; add x16, x16, #0x18;
    // br x17 (encodings from the Arm ARM: ADRP 1 immlo 10000 immhi Rd,
    // LDR (unsigned offset) 0xf9400000 | imm12 << 10 | Rn << 5 | Rt).
    let words: [u32; 5] = [
        0xd503_245f,
        0xb000_0010,
        0xf940_0e11,
        0x9100_6210,
        0xd61f_0220,
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut found = aarch64_stub_entries(0x2000, &bytes);
    found.sort_unstable();
    // The page of 0x2004 is 0x2000; one page on is 0x3000; plus 0x18.
    assert_eq!(found, [(0x2000, 0x3018), (0x2004, 0x3018)]);
    // Without the branch it is not a stub.
    assert!(aarch64_stub_entries(0x2000, &bytes[..16]).is_empty());
}

#[test]
fn prototypes_give_counts_only_for_integer_register_parameters() {
    let find = |family, name| protos::lookup_exact(family, name).expect(name);
    // CreateFileW takes seven parameters (fileapi.h): four in registers and
    // three on the stack under the Microsoft x64 convention.
    let create = convert(find(Family::Windows, "CreateFileW"), "pe", "x86_64").unwrap();
    assert_eq!(create.parameters, 7);
    assert!(!create.variadic);
    // memcpy(void *, const void *, size_t) under System V.
    let copy = convert(find(Family::Posix, "memcpy"), "elf", "x86_64").unwrap();
    assert_eq!(copy.parameters, 3);
    // printf has one fixed parameter and is variadic.
    let print = convert(find(Family::Posix, "printf"), "elf", "x86_64").unwrap();
    assert_eq!((print.parameters, print.variadic), (1, true));
    // sqrt passes a double in a vector register: no integer count.
    assert_eq!(convert(find(Family::Posix, "sqrt"), "elf", "x86_64"), None);
}

#[test]
fn observed_libobjc_arc_imports_have_fixed_signatures_only_at_their_binding() {
    let mut names = CalleeNames {
        format: "macho".to_owned(),
        architecture: "aarch64".to_owned(),
        ..CalleeNames::default()
    };
    let entry = |raw: &str, library: Option<&str>, source| Entry {
        name: display_name(raw, "macho").into_boxed_str(),
        raw: raw.into(),
        library: library.map(Into::into),
        source,
        go_proof: None,
        go_area_words: None,
        go_input_groups: None,
    };
    names.functions.insert(
        0x1000,
        entry(
            "_objc_claimAutoreleasedReturnValue",
            Some("/usr/lib/libobjc.A.dylib"),
            NameSource::ImportStub,
        ),
    );
    names.slots.insert(
        0x2000,
        entry(
            "_objc_storeStrong",
            Some("/usr/lib/libobjc.A.dylib"),
            NameSource::ImportSlot,
        ),
    );
    // A library-bearing Mach-O slot already had access to the embedded
    // POSIX prototype database before ARC contracts were added.
    names.slots.insert(
        0x7000,
        entry(
            "_malloc",
            Some("/usr/lib/libSystem.B.dylib"),
            NameSource::ImportSlot,
        ),
    );
    let malloc = names.prototype(&Callee::Slot(0x7000)).unwrap();
    assert_eq!(malloc.parameters, 1);
    assert_ne!(malloc.row, u32::MAX - 1);
    let claim = names.prototype(&Callee::Address(0x1000)).unwrap();
    assert_eq!(
        (claim.parameters, claim.variadic, claim.row),
        (1, false, u32::MAX - 1)
    );
    assert_eq!(
        names.prototype(&Callee::Slot(0x2000)).unwrap().parameters,
        2
    );
    // A call can go through the import pointer directly, without a
    // separately indexed Mach-O stub or slot. Its exact binding carries
    // the same ARC declaration.
    let direct_import = Callee::Import {
        library: "/usr/lib/libobjc.A.dylib",
        name: Some("_objc_retainAutoreleaseReturnValue"),
        ordinal: None,
    };
    assert_eq!(
        names.prototype(&direct_import),
        Some(Prototype {
            parameters: 1,
            variadic: false,
            row: u32::MAX - 1,
        })
    );
    for (library, name) in [
        ("/tmp/libobjc.A.dylib", "_objc_retainAutoreleaseReturnValue"),
        ("/usr/lib/libobjc.A.dylib", "_objc_msgSend"),
    ] {
        assert_eq!(
            names.prototype(&Callee::Import {
                library,
                name: Some(name),
                ordinal: None,
            }),
            None
        );
    }

    // A local lookalike or a binding to another image cannot inherit the
    // compiler/runtime contract from its spelling alone.
    names.functions.insert(
        0x3000,
        entry(
            "_objc_release",
            Some("/usr/lib/libobjc.A.dylib"),
            NameSource::Symbol,
        ),
    );
    names.functions.insert(
        0x4000,
        entry(
            "_objc_release",
            Some("/tmp/libobjc.A.dylib"),
            NameSource::ImportStub,
        ),
    );
    names.functions.insert(
        0x5000,
        entry(
            "_objc_msgSend",
            Some("/usr/lib/libobjc.A.dylib"),
            NameSource::ImportStub,
        ),
    );
    names.functions.insert(
        0x6000,
        entry(
            "_objc_release",
            Some("/usr/lib/libobjc.A.dylib"),
            NameSource::ImportStub,
        ),
    );
    for address in [0x3000, 0x4000, 0x5000] {
        assert_eq!(names.prototype(&Callee::Address(address)), None);
        assert!(!names.returns_void(&Callee::Address(address)));
    }
    assert!(names.returns_void(&Callee::Address(0x6000)));
    assert!(!names.returns_void(&Callee::Address(0x1000)));
}

#[test]
fn arc_contract_digest_changes_only_for_opted_in_profiles() {
    use super::super::profile;
    for historical in [36, 54, 57] {
        assert_eq!(source_digest_for_profile(historical), source_digest());
        let upgraded = profile::with_objc_arc_contracts(profile::profile(historical).unwrap());
        assert_ne!(source_digest_for_profile(upgraded.id), source_digest());
    }
    // The existing stack-check salt remains stable for archived profiles.
    let archived = source_digest_for_profile(60);
    let upgraded = profile::with_objc_arc_contracts(profile::profile(60).unwrap());
    assert_ne!(source_digest_for_profile(upgraded.id), archived);
}

#[test]
fn darwin_runtime_declarations_require_exact_libsystem_imports() {
    let mut names = CalleeNames {
        format: "macho".to_owned(),
        architecture: "aarch64".to_owned(),
        ..CalleeNames::default()
    };
    let imported = |raw: &str, source| Entry {
        name: display_name(raw, "macho").into_boxed_str(),
        raw: raw.into(),
        library: Some("/usr/lib/libSystem.B.dylib".into()),
        source,
        go_proof: None,
        go_area_words: None,
        go_input_groups: None,
    };
    names
        .functions
        .insert(0x1000, imported("___error", NameSource::ImportStub));
    names.slots.insert(
        0x2000,
        imported("_os_log_type_enabled", NameSource::ImportSlot),
    );
    assert_eq!(
        names.prototype(&Callee::Address(0x1000)),
        Some(Prototype {
            parameters: 0,
            variadic: false,
            row: u32::MAX - 2
        })
    );
    assert_eq!(
        names.prototype(&Callee::Slot(0x2000)),
        Some(Prototype {
            parameters: 2,
            variadic: false,
            row: u32::MAX - 2
        })
    );
    assert_eq!(
        names.prototype(&Callee::Import {
            library: "/usr/lib/libSystem.B.dylib",
            name: Some("___error"),
            ordinal: Some(15),
        }),
        names.prototype(&Callee::Address(0x1000))
    );
    for (library, raw) in [
        ("/tmp/libSystem.B.dylib", "___error"),
        ("/usr/lib/libSystem.B.dylib", "__error"),
        ("/tmp/libSystem.B.dylib", "_os_log_type_enabled"),
        ("/usr/lib/libSystem.B.dylib", "_os_log_type_enabled_private"),
    ] {
        assert_eq!(darwin_runtime_prototype(Some(library), raw), None);
    }
    names
        .functions
        .insert(0x3000, imported("___error", NameSource::Symbol));
    assert_eq!(names.prototype(&Callee::Address(0x3000)), None);
}

#[test]
fn indirect_symbol_library_join_rejects_conflicting_or_missing_ordinals() {
    let mut imports = HashMap::new();
    record_import_library(
        &mut imports,
        "_objc_retain",
        Some("/usr/lib/libobjc.A.dylib"),
    );
    record_import_library(
        &mut imports,
        "_objc_retain",
        Some("/usr/lib/libobjc.A.dylib"),
    );
    assert_eq!(
        imports.get("_objc_retain").and_then(Option::as_deref),
        Some("/usr/lib/libobjc.A.dylib")
    );
    record_import_library(&mut imports, "_objc_retain", Some("/tmp/libobjc.A.dylib"));
    assert_eq!(imports.get("_objc_retain"), Some(&None));
    record_import_library(&mut imports, "_objc_release", None);
    record_import_library(
        &mut imports,
        "_objc_release",
        Some("/usr/lib/libobjc.A.dylib"),
    );
    assert_eq!(imports.get("_objc_release"), Some(&None));
}

#[test]
fn a_binary_that_cannot_be_opened_is_not_remembered() {
    let root = std::env::temp_dir().join(format!(
        "zword-callees-missing-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let names = for_binary(&root, "no-such-binary", None);
    assert!(names.partial);
    assert!(names.is_empty());
    assert!(!names.warnings.is_empty());
    // A later call (after the binary is stored, say) reads the tables again
    // rather than reusing the failure.
    let key = format!("{}\0no-such-binary", root.display());
    let cache = cache().lock().unwrap();
    assert!(cache.iter().all(|(id, _)| *id != key));
}

#[test]
fn a_contradicting_stdcall_byte_count_rejects_the_row() {
    let names = CalleeNames {
        format: "pe".to_owned(),
        architecture: "x86_64".to_owned(),
        ..CalleeNames::default()
    };
    // CreateFileW's seven parameters take 28 bytes under i386 __stdcall
    // (fileapi.h: LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD,
    // HANDLE, four bytes each).
    assert_eq!(
        names
            .prototype_for(Some("KERNEL32.dll"), "CreateFileW@28")
            .map(|prototype| prototype.parameters),
        Some(7)
    );
    assert_eq!(
        names.prototype_for(Some("KERNEL32.dll"), "CreateFileW@12"),
        None
    );
}

#[test]
fn rip_relative_lea_targets_follow_the_intel_encoding() {
    // lea rax, [rip+0x100] at 0x1000: 48 8D 05 00 01 00 00 (SDM: REX.W,
    // 8D /r, ModRM mod=00 reg=000 r/m=101 is RIP+disp32). The next
    // instruction is at 0x1007, so the target is 0x1107.
    assert_eq!(
        rip_lea_targets(0x1000, &[0x48, 0x8d, 0x05, 0x00, 0x01, 0x00, 0x00]).collect::<Vec<_>>(),
        [0x1107]
    );
    // lea r9, [rip-0x10] at 0x2000: 4C 8D 0D F0 FF FF FF (REX.WR, reg=001):
    // 0x2007 - 0x10 = 0x1ff7.
    assert_eq!(
        rip_lea_targets(0x2000, &[0x4c, 0x8d, 0x0d, 0xf0, 0xff, 0xff, 0xff]).collect::<Vec<_>>(),
        [0x1ff7]
    );
    // lea rax, [rcx+8] (48 8D 41 08, mod=01) is not RIP-relative.
    assert_eq!(
        rip_lea_targets(0, &[0x48, 0x8d, 0x41, 0x08, 0, 0, 0]).next(),
        None
    );
    // Too short for a displacement.
    assert_eq!(
        rip_lea_targets(0, &[0x48, 0x8d, 0x05, 0, 0, 0]).next(),
        None
    );
}

/// Read-only data laid out by hand: pointers are little-endian u64.
fn data_at(address: u64, words: &[u64]) -> ReadOnlyData {
    ReadOnlyData {
        blocks: vec![(
            address,
            words.iter().flat_map(|word| word.to_le_bytes()).collect(),
        )],
    }
}

#[test]
fn vtable_slots_name_the_functions_they_point_to() {
    let code = [(0x1000, 0x2000)];
    // 0x5000: two code pointers, then a data word: one table of two slots.
    // 0x5018 and 0x5020 each hold one code pointer before the next address
    // code computes: fewer than two slots, no table. 0x5028: two code
    // pointers, then zero: a table.
    let data = data_at(
        0x5000,
        &[0x1100, 0x1200, 0x7777, 0x1300, 0x1400, 0x1500, 0x1600, 0],
    );
    let references = std::collections::BTreeSet::from([0x5000, 0x5018, 0x5020, 0x5028]);
    let found = find_vtables(&data, &code, &references, None);
    assert_eq!(
        found,
        [
            (0x1100, "vtable_5000::vfunc_0".to_owned()),
            (0x1200, "vtable_5000::vfunc_1".to_owned()),
            (0x1500, "vtable_5028::vfunc_0".to_owned()),
            (0x1600, "vtable_5028::vfunc_1".to_owned()),
        ]
    );
    // A function in two tables keeps the lower table's name.
    let shared = data_at(0x6000, &[0x1100, 0x1200, 0, 0x1200, 0x1300, 0]);
    let found = find_vtables(
        &shared,
        &code,
        &std::collections::BTreeSet::from([0x6000, 0x6018]),
        None,
    );
    assert_eq!(found[1], (0x1200, "vtable_6000::vfunc_1".to_owned()));
    assert_eq!(found[2], (0x1300, "vtable_6018::vfunc_1".to_owned()));
    // An unaligned or out-of-data reference is no table.
    assert!(
        find_vtables(
            &data,
            &code,
            &std::collections::BTreeSet::from([0x5004, 0x9000]),
            None
        )
        .is_empty()
    );
}

#[test]
fn an_rtti_locator_names_the_class() {
    // MSVC x64 RTTI (as laid out by the compiler, see the Microsoft C++ ABI
    // notes in clang's MicrosoftCXXABI.cpp): the word before the vtable
    // points to the complete object locator {signature 1, offset,
    // cd offset, type descriptor RVA, hierarchy RVA, self RVA}; the type
    // descriptor holds two pointers and then the decorated name.
    let base = 0x1_8000_0000_u64;
    let locator = base + 0x3000;
    let descriptor = base + 0x3100;
    let table = base + 0x3208;
    let mut bytes = vec![0_u8; 0x300];
    let put32 = |bytes: &mut Vec<u8>, at: u64, value: u32| {
        let at = (at - (base + 0x3000)) as usize;
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    };
    put32(&mut bytes, locator, 1);
    put32(&mut bytes, locator + 12, 0x3100);
    put32(&mut bytes, locator + 20, 0x3000);
    let name = b".?AVCFolderView@Shell@@\0";
    let at = (descriptor + 16 - (base + 0x3000)) as usize;
    bytes[at..at + name.len()].copy_from_slice(name);
    let at = (table - 8 - (base + 0x3000)) as usize;
    bytes[at..at + 8].copy_from_slice(&locator.to_le_bytes());
    for (slot, function) in [base + 0x1010, base + 0x1020].into_iter().enumerate() {
        let at = (table + 8 * slot as u64 - (base + 0x3000)) as usize;
        bytes[at..at + 8].copy_from_slice(&function.to_le_bytes());
    }
    let data = ReadOnlyData {
        blocks: vec![(base + 0x3000, bytes.clone())],
    };
    assert_eq!(
        rtti_class(&data, base, table).as_deref(),
        Some("Shell::CFolderView")
    );
    let code = [(base + 0x1000, base + 0x2000)];
    let found = find_vtables(
        &data,
        &code,
        &std::collections::BTreeSet::from([table]),
        Some(base),
    );
    assert_eq!(found[0].1, "Shell::CFolderView::vfunc_0");
    assert_eq!(found[1].1, "Shell::CFolderView::vfunc_1");
    // A locator whose self RVA is not its own is not trusted.
    let mut wrong = bytes;
    let at = 20;
    wrong[at..at + 4].copy_from_slice(&0x3004_u32.to_le_bytes());
    let data = ReadOnlyData {
        blocks: vec![(base + 0x3000, wrong)],
    };
    assert_eq!(rtti_class(&data, base, table), None);
    assert_eq!(
        find_vtables(
            &data,
            &code,
            &std::collections::BTreeSet::from([table]),
            Some(base)
        )[0]
        .1,
        format!("vtable_{table:x}::vfunc_0")
    );
}

/// A class that derives from two bases has two vtables, the second with a
/// locator whose offset is that base's offset in the object (8 here); both
/// locators name the same type descriptor and both tables number their
/// slots from 0. `CMulti::vfunc_0` would then name two different functions,
/// so those slots keep their table's address instead.
#[test]
fn two_tables_of_one_class_never_print_one_name_for_two_functions() {
    let base = 0x1_8000_0000_u64;
    let start = base + 0x3000;
    let mut bytes = vec![0_u8; 0x400];
    let put = |bytes: &mut Vec<u8>, at: u64, value: &[u8]| {
        let at = (at - start) as usize;
        bytes[at..at + value.len()].copy_from_slice(value);
    };
    let descriptor = base + 0x3100;
    put(&mut bytes, descriptor + 16, b".?AVCMulti@@\0");
    // Locators at 0x3000 (offset 0) and 0x3040 (offset 8).
    for (locator, offset) in [(base + 0x3000, 0_u32), (base + 0x3040, 8)] {
        put(&mut bytes, locator, &1_u32.to_le_bytes());
        put(&mut bytes, locator + 4, &offset.to_le_bytes());
        put(&mut bytes, locator + 12, &0x3100_u32.to_le_bytes());
        put(
            &mut bytes,
            locator + 20,
            &((locator - base) as u32).to_le_bytes(),
        );
    }
    // Primary table at 0x3208: f1, f2 (3 slots, the third f3); secondary at
    // 0x3308: f4, f5.
    let primary = base + 0x3208;
    let secondary = base + 0x3308;
    put(&mut bytes, primary - 8, &(base + 0x3000).to_le_bytes());
    put(&mut bytes, secondary - 8, &(base + 0x3040).to_le_bytes());
    let (f1, f2, f3, f4, f5) = (
        base + 0x1010,
        base + 0x1020,
        base + 0x1030,
        base + 0x1040,
        base + 0x1050,
    );
    for (slot, function) in [f1, f2, f3].into_iter().enumerate() {
        put(
            &mut bytes,
            primary + 8 * slot as u64,
            &function.to_le_bytes(),
        );
    }
    for (slot, function) in [f4, f5].into_iter().enumerate() {
        put(
            &mut bytes,
            secondary + 8 * slot as u64,
            &function.to_le_bytes(),
        );
    }
    let data = ReadOnlyData {
        blocks: vec![(start, bytes)],
    };
    assert_eq!(rtti_class(&data, base, primary).as_deref(), Some("CMulti"));
    assert_eq!(
        rtti_class(&data, base, secondary).as_deref(),
        Some("CMulti")
    );
    let code = [(base + 0x1000, base + 0x2000)];
    let found: HashMap<u64, String> = find_vtables(
        &data,
        &code,
        &std::collections::BTreeSet::from([primary, secondary]),
        Some(base),
    )
    .into_iter()
    .collect();
    // Slots 0 and 1 exist in both tables: named by table address.
    assert_eq!(found[&f1], format!("vtable_{primary:x}::vfunc_0"));
    assert_eq!(found[&f2], format!("vtable_{primary:x}::vfunc_1"));
    assert_eq!(found[&f4], format!("vtable_{secondary:x}::vfunc_0"));
    assert_eq!(found[&f5], format!("vtable_{secondary:x}::vfunc_1"));
    // Slot 2 exists in one table only: the class name is unambiguous.
    assert_eq!(found[&f3], "CMulti::vfunc_2");
    let mut printed: Vec<&String> = found.values().collect();
    printed.sort();
    printed.dedup();
    assert_eq!(printed.len(), found.len());
}

/// Executable ranges given out of order and overlapping, and a table whose
/// slots would run past the end of the address space: lookups still answer
/// and nothing overflows.
#[test]
fn vtable_search_takes_unsorted_ranges_and_the_top_of_the_address_space() {
    let code = [(0x1800, 0x2000), (0x1000, 0x1900), (0x5000, 0x5000)];
    let data = data_at(0x5000, &[0x1100, 0x1f00, 0]);
    let found = find_vtables(
        &data,
        &code,
        &std::collections::BTreeSet::from([0x5000]),
        None,
    );
    assert_eq!(
        found,
        [
            (0x1100, "vtable_5000::vfunc_0".to_owned()),
            (0x1f00, "vtable_5000::vfunc_1".to_owned()),
        ]
    );
    let top = u64::MAX - 15;
    let data = data_at(top, &[0x1100, 0x1200]);
    let found = find_vtables(&data, &code, &std::collections::BTreeSet::from([top]), None);
    assert_eq!(found.len(), 2);
    assert_eq!(
        rip_lea_targets(u64::MAX - 3, &[0x48, 0x8d, 0x05, 0, 0, 0, 0]).collect::<Vec<_>>(),
        [3]
    );
}

#[test]
fn vtable_names_label_calls_only() {
    let mut names = CalleeNames::default();
    names.functions.insert(
        0x1100,
        Entry {
            name: "vtable_5000::vfunc_0".into(),
            raw: "vtable_5000::vfunc_0".into(),
            library: None,
            source: NameSource::VtableSlot,
            go_proof: None,
            go_area_words: None,
            go_input_groups: None,
        },
    );
    // Not a table name: no start for tail calls, no symbol name.
    assert_eq!(names.name(0x1100), None);
    assert_eq!(names.start(0x1100), None);
    assert_eq!(
        names.inferred_name(0x1100).as_deref(),
        Some("vtable_5000::vfunc_0")
    );
}

#[test]
fn a_string_section_names_strings_that_start_at_an_address() {
    // `.rodata` at 0x1000: "\0Refusing\0ab\0x\0" then the UTF-16 string
    // L"Shell" and a lone byte 0xff. Offsets by hand: "Refusing" at 1,
    // "ab" at 10, "x" at 13, L"Shell" at 16 (even), 0xff at 28.
    let mut bytes = b"\0Refusing\0ab\0x\0\0".to_vec();
    for unit in "Shell".encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    bytes.extend_from_slice(&[0, 0, 0xff, 0]);
    let sections = StringSections {
        blocks: vec![(0x1000, bytes)],
        wide: true,
        ..StringSections::default()
    };
    assert_eq!(
        sections.string_at(0x1001),
        Some(("Refusing".to_owned(), false))
    );
    assert_eq!(sections.string_at(0x100a), Some(("ab".to_owned(), false)));
    // Inside a string: the byte before is not a NUL.
    assert_eq!(sections.string_at(0x1002), None);
    // One character is not taken for a string.
    assert_eq!(sections.string_at(0x100d), None);
    assert_eq!(sections.string_at(0x1010), Some(("Shell".to_owned(), true)));
    // A non-printable byte and an address outside every section.
    assert_eq!(sections.string_at(0x101c), None);
    assert_eq!(sections.string_at(0x2000), None);
    // A string longer than the literal bound is not printed as one.
    let long = [&[0u8][..], &[b'a'; MAX_LITERAL_CHARS + 1][..], &[0]].concat();
    let sections = StringSections {
        blocks: vec![(0x4000, long)],
        wide: true,
        ..StringSections::default()
    };
    assert_eq!(sections.string_at(0x4001), None);
}

#[test]
fn byte_string_sections_hold_no_wide_strings() {
    // ELF `.rodata` at 0x1000: "\0\0r\0w\0\0\0ab\0", the one-letter strings "r"
    // and "w" at 2 and 4, two more zero bytes, then "ab" at 8. Read as
    // UTF-16 from 0x1002 (even address, second byte zero, two zero bytes
    // before it) the bytes spell L"rw"; ELF's `wchar_t` is 32 bits and
    // `.rodata` holds byte strings, so there nothing is printed for the
    // one-letter string at 0x1002.
    let bytes = b"\0\0r\0w\0\0\0ab\0".to_vec();
    let elf = StringSections {
        blocks: vec![(0x1000, bytes.clone())],
        wide: false,
        ..StringSections::default()
    };
    assert_eq!(elf.string_at(0x1002), None);
    assert_eq!(elf.string_at(0x1008), Some(("ab".to_owned(), false)));
    // Under PE rules the same bytes are the wide string (the reading
    // `string_at` takes there).
    let pe = StringSections {
        blocks: vec![(0x1000, bytes)],
        wide: true,
        ..StringSections::default()
    };
    assert_eq!(pe.string_at(0x1002), Some(("rw".to_owned(), true)));
}

#[test]
fn a_captured_string_section_answers_as_the_held_bytes_do() {
    use crate::image::input::{ImageInput, PagedSnapshot};
    use sha2::{Digest, Sha256};

    // Two sections, 0x40 bytes into a file and across a page boundary of
    // it: byte strings, wide strings, one-letter strings, a string at the
    // very start and one cut off by the end of its section, and literals
    // at, one below and one above the longest printed, byte and wide.
    let mut first = b"start\0\0Refusing\0ab\0x\0\0".to_vec();
    for unit in "Shell".encode_utf16() {
        first.extend_from_slice(&unit.to_le_bytes());
    }
    first.extend_from_slice(&[0, 0, 0xff, 0, 0, 0, b'r', 0, b'w', 0, 0, 0]);
    for chars in [
        MAX_LITERAL_CHARS - 1,
        MAX_LITERAL_CHARS,
        MAX_LITERAL_CHARS + 1,
    ] {
        first.extend(std::iter::repeat_n(b'a', chars));
        first.push(0);
        if first.len() % 2 == 1 {
            first.push(0);
        }
        first.extend(std::iter::repeat_n([b'w', 0], chars).flatten());
        first.extend_from_slice(&[0, 0]);
    }
    first.resize(4096 + 0x300, 0);
    first.extend_from_slice(b"\0tail string\0cut off at the end");
    let second = b"\0second section\0\0".to_vec();
    let mut file = vec![0xee_u8; 0x40];
    file.extend_from_slice(&first);
    let second_offset = file.len() as u64 + 0x10;
    file.resize(second_offset as usize, 0xee);
    file.extend_from_slice(&second);

    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "zword-string-sections-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::write(&path, &file).unwrap();
    let pages = PagedSnapshot::capture(
        std::fs::File::open(&path).unwrap(),
        file.len() as u64,
        &format!("{:x}", Sha256::digest(&file)),
        1,
    )
    .unwrap();
    let _ = std::fs::remove_file(&path);
    let capture = ImageInput::from_paged(pages).capture_reader();
    assert!(capture.is_some());

    for wide in [false, true] {
        let held = StringSections {
            blocks: vec![(0x1000, first.clone()), (0x9000, second.clone())],
            wide,
            ..StringSections::default()
        };
        let captured = StringSections {
            wide,
            captured: vec![
                (0x1000, 0x40, first.len()),
                (0x9000, second_offset, second.len()),
            ],
            capture: capture.clone(),
            ..StringSections::default()
        };
        let mut strings = 0;
        let addresses = (0xff0..0x1000 + first.len() as u64 + 0x10)
            .chain(0x8ff0..0x9000 + second.len() as u64 + 0x10);
        for address in addresses {
            let expected = held.string_at(address);
            strings += usize::from(expected.is_some());
            assert_eq!(captured.string_at(address), expected, "{address:#x} {wide}");
        }
        // Strings were among them, and wide ones under PE rules.
        assert!(strings >= 5, "{strings}");
        assert_eq!(
            captured.string_at(0x1016),
            wide.then(|| ("Shell".to_owned(), true))
        );
        assert_eq!(
            captured.string_at(0x1000),
            Some(("start".to_owned(), false))
        );
        assert_eq!(
            captured.string_at(0x9001),
            Some(("second section".to_owned(), false))
        );
    }
}

#[test]
fn a_captured_string_section_that_cannot_be_read_marks_its_capture() {
    use crate::image::input::{ImageInput, PagedSnapshot};
    use sha2::{Digest, Sha256};

    let file = b"\0first\0\0second\0".to_vec();
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "zword-string-sections-changed-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::write(&path, &file).unwrap();
    let capture = |path: &std::path::Path| {
        let pages = PagedSnapshot::capture(
            std::fs::File::open(path).unwrap(),
            file.len() as u64,
            &format!("{:x}", Sha256::digest(&file)),
            1,
        )
        .unwrap();
        StringSections {
            captured: vec![(0x1000, 0, file.len())],
            capture: ImageInput::from_paged(pages).capture_reader(),
            ..StringSections::default()
        }
    };
    let failure = |sections: &StringSections| {
        let capture = sections.capture.as_ref().unwrap();
        capture.failure().map(str::to_owned)
    };
    let intact = capture(&path);
    assert_eq!(intact.string_at(0x1001), Some(("first".to_owned(), false)));
    assert_eq!(failure(&intact), None);
    // An address outside every section is no read at all.
    assert_eq!(intact.string_at(0x2000), None);
    assert_eq!(failure(&intact), None);

    // The file changes after its verification and before the page is read:
    // the lookup has no answer, and its capture is marked as failed, which
    // is what keeps a sweep from recording text rendered without the string.
    let changed = capture(&path);
    let mut other = file.clone();
    other[8] = b'S';
    std::fs::write(&path, &other).unwrap();
    assert_eq!(changed.string_at(0x1001), None);
    let cause = failure(&changed).expect("the capture is marked");
    assert!(
        cause.contains("changed after its SHA-256 verification"),
        "{cause}"
    );
    // The other capture holds the page and keeps its verified bytes; one
    // capture's failure is not another's.
    assert_eq!(intact.string_at(0x1008), Some(("second".to_owned(), false)));
    assert_eq!(failure(&intact), None);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn an_elf_thread_local_symbol_names_no_address() {
    // STT_TLS values are offsets into the TLS template (ELF gABI), so a
    // constant argument equal to one is no pointer to the variable.
    assert!(!data_symbol(false, "tls", false));
    assert!(data_symbol(false, "object", false));
    assert!(!data_symbol(false, "function", true));
    // Mach-O: a section-defined symbol outside code is data.
    assert!(data_symbol(true, "section_defined", false));
    assert!(!data_symbol(true, "section_defined", true));
}

#[test]
fn an_internal_linkage_itanium_name_is_demangled() {
    // `_ZL12sUpdaterName`: `L` marks a file-local entity, 12 is the length
    // of `sUpdaterName`. Mach-O adds one leading underscore.
    assert_eq!(display_name("__ZL12sUpdaterName", "macho"), "sUpdaterName");
}

#[test]
fn a_dyld_cross_image_target_prints_under_its_symbol() {
    // `dyld_code::resolve_target` names a selector stub
    // `libobjc.A.dylib!_objc_msgSend$count`; the call is the stub's.
    assert_eq!(
        display_name("libobjc.A.dylib!_objc_msgSend$count", "macho"),
        "objc_msgSend_count"
    );
    // Other cross-image targets keep their image.
    assert_eq!(
        display_name("libsystem_kernel.dylib!_read", "macho"),
        "libsystem_kernel_dylib__read"
    );
    // Only Mach-O views use the form.
    assert_eq!(display_name("a!b", "elf"), "a_b");
}

/// Lists what `crate::libid` identifies in stored binaries, for the
/// precision checks in `benchmarks/results/names-batch7`: run with
/// `ZWORD_LIBID_STORE=<store> ZWORD_LIBID_BINARIES=<id>[,<id>...]` and
/// `--ignored --nocapture`. Each line is `<binary> <address> <name> <rule>`.
#[test]
#[ignore = "reads stored binaries named by environment variables"]
fn list_identified_routines() {
    let (Ok(store), Ok(binaries)) = (
        std::env::var("ZWORD_LIBID_STORE"),
        std::env::var("ZWORD_LIBID_BINARIES"),
    ) else {
        return;
    };
    for id in binaries.split(',').filter(|id| !id.is_empty()) {
        let names = for_binary(Path::new(&store), id, None);
        for (address, name, rule) in names.identified() {
            println!("libid {id} 0x{address:x} {name} {rule}");
        }
        println!("libid {id} total {}", names.identified().len());
    }
}

/// Constant data answers a little-endian value at the width asked, inside
/// a kept section only, and never a value that is an address of the image.
#[test]
fn constant_data_answers_only_what_no_rule_reads_as_an_address() {
    let data = ConstantData {
        blocks: vec![(
            0x2a_8840,
            vec![
                0x00, 0x01, 0x00, 0x04, 0x44, 0x33, 0x22, 0x11, // 0x1122334404000100
                0x50, 0x88, 0x2a, 0x00, 0x00, 0x00, 0x00, 0x00, // 0x2a8850: in the image
                0x07, 0x00, 0x00, 0x00, // 7
            ],
        )],
        image: vec![(0, 0x42_0000)],
    };
    assert_eq!(data.value(0x2a_8840, 64), Some(0x1122_3344_0400_0100));
    assert_eq!(data.value(0x2a_8840, 32), Some(0x0400_0100));
    assert_eq!(data.value(0x2a_8840, 16), Some(0x0100));
    assert_eq!(data.value(0x2a_8841, 8), Some(1));
    // Below the lowest address a literal rule reads: a number.
    assert_eq!(data.value(0x2a_8850, 32), Some(7));
    // An address of the image is not answered, at any width: a narrow
    // value widened to 64 bits is a constant the names layer may read too.
    assert_eq!(data.value(0x2a_8848, 64), None);
    assert_eq!(data.value(0x2a_8848, 32), None);
    assert_eq!(data.value(0x2a_8848, 16), None);
    // Outside the section, across its end, and at another width.
    assert_eq!(data.value(0x2a_883f, 8), None);
    assert_eq!(data.value(0x2a_8852, 32), None);
    assert_eq!(data.value(0x2a_8854, 8), None);
    assert_eq!(data.value(0x2a_8840, 128), None);
    assert_eq!(ConstantData::default().value(0x2a_8840, 32), None);
}
