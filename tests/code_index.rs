//! The decode-only reference index against hand-assembled fixtures.
//!
//! Every expected reference below is derived from the instruction encodings
//! written in this file (Intel SDM and Arm A64 encodings), never from the
//! index's own output.

mod common;

use std::fs;

#[cfg(windows)]
use anyhow::Context;
use anyhow::Result;
use common::{Scratch, corpus};
use zword::{
    analysis::BoundaryConfidence,
    references::code_index::{
        self, CodeIndexStatus, CodeReference, CodeReferenceKind as Kind, MAX_CODE_INDEX_PAGE,
    },
    store,
};

const TEXT: u64 = corpus::ELF_BASE + corpus::ELF_TEXT_OFFSET as u64;

struct Indexed {
    _scratch: Scratch,
    root: std::path::PathBuf,
    binary: String,
    index: code_index::CodeIndex,
}

#[cfg(windows)]
impl Drop for Indexed {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn index(machine: u16, code: &[u8], symbols: &[(&str, u64, u64)]) -> Result<Indexed> {
    index_with(machine, code, symbols, Vec::new())
}

/// The fixture builder also stores three code addresses in the read-only
/// data that follows 0x80 bytes of code, each at an 8-byte aligned slot:
/// DT_INIT's value (the text start) at file offset 0x288, DT_FINI's value
/// (text + 12) at 0x298, and one init-array entry (text + 12) at 0x2e0.
const INIT_SLOT: u64 = corpus::ELF_BASE + 0x288;
const FINI_SLOT: u64 = corpus::ELF_BASE + 0x298;
const INIT_ARRAY_SLOT: u64 = corpus::ELF_BASE + 0x2e0;

fn index_with(
    machine: u16,
    code: &[u8],
    symbols: &[(&str, u64, u64)],
    extra: Vec<corpus::ElfSection>,
) -> Result<Indexed> {
    let scratch = Scratch::new("code-index");
    #[cfg(not(windows))]
    let root = scratch.0.join("store");
    #[cfg(windows)]
    let root = {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        std::path::PathBuf::from(std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA")?).join(
            format!("zword-code-index-test-{}-{stamp}", std::process::id()),
        )
    };
    let symbols: Vec<_> = symbols
        .iter()
        .map(|&(name, offset, size)| (name.to_owned(), offset, size))
        .collect();
    let source = scratch.file(
        "fixture.elf",
        &corpus::elf64(machine, code, &symbols, extra, false).bytes,
    );
    let snapshot = store::snapshot_input(&source, &root, 1 << 20)?;
    let index = code_index::build_or_open(&root, &snapshot.binary_id)?;
    Ok(Indexed {
        _scratch: scratch,
        root,
        binary: snapshot.binary_id,
        index,
    })
}

impl Indexed {
    fn to(&self, target: u64) -> Vec<(Kind, u64)> {
        let page = code_index::references_to(
            &self.root,
            &self.binary,
            &self.index.index_id,
            target,
            None,
            0,
            MAX_CODE_INDEX_PAGE,
        )
        .unwrap();
        assert_eq!(page.total as usize, page.references.len());
        assert!(page.references.iter().all(|row| row.target == target));
        page.references
            .iter()
            .map(|row| (row.kind, row.source))
            .collect()
    }

    fn from(&self, address: u64) -> Vec<CodeReference> {
        code_index::references_from(
            &self.root,
            &self.binary,
            &self.index.index_id,
            address,
            None,
            0,
            MAX_CODE_INDEX_PAGE,
        )
        .unwrap()
        .references
    }
}

/// Three functions at text offsets 0x00, 0x20 and 0x40, and data bytes from
/// 0x60. The comments give each instruction's offset and its reference.
fn x86_64_code() -> Vec<u8> {
    let mut code = vec![0xcc_u8; 0x80];
    let mut put = |offset: usize, bytes: &[u8]| {
        code[offset..offset + bytes.len()].copy_from_slice(bytes);
    };
    // f0, 0x00..0x1f
    put(0x00, &[0xe8, 0x1b, 0, 0, 0]); // call 0x20 (next 0x05 + 0x1b)
    put(0x05, &[0xe8, 0x16, 0, 0, 0]); // call 0x20 (next 0x0a + 0x16)
    put(0x0a, &[0x66, 0x90]); // nop
    put(0x0c, &[0x48, 0x8d, 0x05, 0x4d, 0, 0, 0]); // lea rax,[rip+0x4d] -> 0x60
    put(0x13, &[0x48, 0x8b, 0x0d, 0x4e, 0, 0, 0]); // mov rcx,[rip+0x4e] -> 0x68
    put(0x1a, &[0xe9, 0x21, 0, 0, 0]); // jmp 0x40 (next 0x1f + 0x21)
    // f1, 0x20..0x33
    put(0x20, &[0x85, 0xff]); // test edi,edi
    put(0x22, &[0x74, 0x02]); // je 0x26, inside f1
    put(0x24, &[0x31, 0xc0]); // xor eax,eax
    put(0x26, &[0xff, 0x15, 0x44, 0, 0, 0]); // call [rip+0x44] -> slot 0x70
    put(0x2c, &[0x89, 0x05, 0x46, 0, 0, 0]); // mov [rip+0x46],eax -> 0x78
    put(0x32, &[0xc3]); // ret
    // f2, 0x40..0x50
    put(0x40, &[0x83, 0x05, 0x35, 0, 0, 0, 0x01]); // add dword [rip+0x35],1 -> 0x7c
    put(0x47, &[0x75, 0xd7]); // jne 0x20 (next 0x49 - 0x29)
    put(0x49, &[0xe8, 0xd2, 0xff, 0xff, 0xff]); // call 0x20 (next 0x4e - 0x2e)
    put(0x4e, &[0xff, 0xe0]); // jmp rax
    code[0x60..].fill(0);
    code
}

#[test]
fn x86_64_references_match_the_hand_assembled_fixture() -> Result<()> {
    let fixture = index(
        62,
        &x86_64_code(),
        &[("f0", 0, 0x1f), ("f1", 0x20, 0x13), ("f2", 0x40, 0x10)],
    )?;
    let coverage = &fixture.index.metadata.coverage;
    assert!(fixture.index.built);
    assert_eq!(fixture.index.metadata.architecture, "x86_64");
    // 3 calls, the jmp and the jne that leave their function, 1 slot call,
    // 4 RIP-relative data operands, and the fixture's 3 stored code
    // addresses, which all name instruction starts here (0x00 and 0x0c).
    assert_eq!(coverage.call_references, 3);
    assert_eq!(coverage.jump_references, 2);
    assert_eq!(coverage.slot_references, 1);
    assert_eq!(coverage.data_references, 4);
    assert_eq!(coverage.pointer_references, 3);
    assert_eq!(coverage.references, 13);
    assert_eq!(coverage.intra_function_branches, 1, "je 0x26 stays in f1");
    assert_eq!(coverage.indirect_sites, 1, "jmp rax");
    assert_eq!(coverage.function_count, 3);
    assert_eq!(coverage.unmapped_targets, 0);
    assert!(!coverage.budget_limited);
    // `jmp rax` leaves a target unknown, so the index cannot be complete.
    assert_eq!(fixture.index.metadata.status, CodeIndexStatus::Partial);

    assert_eq!(
        fixture.to(TEXT + 0x20),
        [
            (Kind::Call, TEXT),
            (Kind::Call, TEXT + 0x05),
            (Kind::ConditionalBranch, TEXT + 0x47),
            (Kind::Call, TEXT + 0x49),
        ]
    );
    assert_eq!(fixture.to(TEXT + 0x40), [(Kind::Jump, TEXT + 0x1a)]);
    assert_eq!(fixture.to(TEXT + 0x60), [(Kind::DataAddress, TEXT + 0x0c)]);
    assert_eq!(fixture.to(TEXT + 0x68), [(Kind::DataRead, TEXT + 0x13)]);
    assert_eq!(fixture.to(TEXT + 0x70), [(Kind::SlotCall, TEXT + 0x26)]);
    assert_eq!(fixture.to(TEXT + 0x78), [(Kind::DataWrite, TEXT + 0x2c)]);
    assert_eq!(
        fixture.to(TEXT + 0x7c),
        [(Kind::DataReadWrite, TEXT + 0x40)]
    );
    // Only data names the entry of f0 and the LEA at 0x0c.
    assert_eq!(fixture.to(TEXT), [(Kind::Pointer, INIT_SLOT)]);
    assert_eq!(
        fixture.to(TEXT + 0x0c),
        [(Kind::Pointer, FINI_SLOT), (Kind::Pointer, INIT_ARRAY_SLOT)]
    );
    // Nothing references the je target or an unused data byte.
    for unreferenced in [TEXT + 0x26, TEXT + 0x61] {
        assert!(fixture.to(unreferenced).is_empty(), "{unreferenced:#x}");
    }

    let callers = code_index::callers_of(
        &fixture.root,
        &fixture.binary,
        &fixture.index.index_id,
        TEXT + 0x20,
        0,
        16,
    )?;
    let sources: Vec<_> = callers.references.iter().map(|row| row.source).collect();
    assert_eq!(sources, [TEXT, TEXT + 0x05, TEXT + 0x49]);
    // Each caller is attributed to the function whose symbol covers it.
    let owners: Vec<_> = callers
        .references
        .iter()
        .map(|row| row.function.map(|function| function.entry))
        .collect();
    assert_eq!(owners, [Some(TEXT), Some(TEXT), Some(TEXT + 0x40)]);

    let outgoing: Vec<_> = fixture
        .from(TEXT + 0x10)
        .iter()
        .map(|row| (row.kind, row.source, row.target))
        .collect();
    assert_eq!(
        outgoing,
        [
            (Kind::Call, TEXT, TEXT + 0x20),
            (Kind::Call, TEXT + 0x05, TEXT + 0x20),
            (Kind::DataAddress, TEXT + 0x0c, TEXT + 0x60),
            (Kind::DataRead, TEXT + 0x13, TEXT + 0x68),
            (Kind::Jump, TEXT + 0x1a, TEXT + 0x40),
        ]
    );
    let callees = code_index::callees_of(
        &fixture.root,
        &fixture.binary,
        &fixture.index.index_id,
        TEXT + 0x20,
        0,
        16,
    )?;
    let callees: Vec<_> = callees
        .references
        .iter()
        .map(|row| (row.kind, row.target))
        .collect();
    assert_eq!(callees, [(Kind::SlotCall, TEXT + 0x70)]);
    Ok(())
}

#[test]
fn function_ranges_come_from_symbol_sizes_and_lookups_are_exact() -> Result<()> {
    let fixture = index(
        62,
        &x86_64_code(),
        &[("f0", 0, 0x1f), ("f1", 0x20, 0x13), ("f2", 0x40, 0x10)],
    )?;
    let (root, binary, id) = (&fixture.root, &fixture.binary, &fixture.index.index_id);
    let page = code_index::functions(root, binary, id, 0, 16)?;
    let rows: Vec<_> = page
        .functions
        .iter()
        .map(|row| (row.entry, row.end, row.confidence))
        .collect();
    let verified = BoundaryConfidence::Verified;
    assert_eq!(
        rows,
        [
            (TEXT, Some(TEXT + 0x1f), verified),
            (TEXT + 0x20, Some(TEXT + 0x33), verified),
            (TEXT + 0x40, Some(TEXT + 0x50), verified),
        ]
    );
    assert_eq!((page.total, page.next_offset), (3, None));
    let second = code_index::functions(root, binary, id, 1, 1)?;
    assert_eq!(second.functions[0].entry, TEXT + 0x20);
    assert_eq!(second.next_offset, Some(2));

    let containing = |address| {
        code_index::function_containing(root, binary, id, address)
            .unwrap()
            .map(|function| function.entry)
    };
    for (address, owner) in [
        (TEXT, Some(TEXT)),
        (TEXT + 0x1e, Some(TEXT)),
        // The INT3 at 0x1f and the padding after each symbol's size belong
        // to no function.
        (TEXT + 0x1f, None),
        (TEXT + 0x20, Some(TEXT + 0x20)),
        (TEXT + 0x32, Some(TEXT + 0x20)),
        (TEXT + 0x33, None),
        (TEXT + 0x4f, Some(TEXT + 0x40)),
        (TEXT + 0x50, None),
        (TEXT - 1, None),
        (u64::MAX, None),
    ] {
        assert_eq!(containing(address), owner, "{address:#x}");
    }
    assert!(code_index::references_from(root, binary, id, TEXT + 0x33, None, 0, 1).is_err());
    Ok(())
}

fn aarch64_code() -> Vec<u8> {
    let mut words = vec![0_u32; 0x20];
    let mut put = |offset: usize, word: u32| words[offset / 4] = word;
    // g0, 0x00..0x18
    put(0x00, 0x9400_0008); // bl 0x20
    put(0x04, 0x1000_02e0); // adr x0, 0x60 (pc 0x04 + 0x5c)
    put(0x08, 0x9000_0001); // adrp x1, this page (0x400000)
    put(0x0c, 0x9109_a021); // add x1, x1, #0x268 -> 0x400268
    put(0x10, 0x5800_0302); // ldr x2, 0x70 (pc 0x10 + 0x60)
    put(0x14, 0x1400_000b); // b 0x40
    put(0x18, 0xd503_201f); // nop, not reachable
    put(0x1c, 0xd503_201f);
    // g1, 0x20..0x34
    put(0x20, 0xb400_0040); // cbz x0, 0x28, inside g1
    put(0x24, 0xd503_201f); // nop
    put(0x28, 0x9000_0003); // adrp x3, this page
    put(0x2c, 0xf941_3c64); // ldr x4, [x3, #0x278] -> 0x400278
    put(0x30, 0xd65f_03c0); // ret
    // g2, 0x40..0x54
    put(0x40, 0x9000_0005); // adrp x5, this page
    put(0x44, 0xb902_7ca6); // str w6, [x5, #0x27c] -> 0x40027c
    put(0x48, 0x54ff_fec1); // b.ne 0x20
    put(0x4c, 0x97ff_fff5); // bl 0x20
    put(0x50, 0xd61f_00e0); // br x7
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

#[test]
fn aarch64_references_match_the_hand_assembled_fixture() -> Result<()> {
    // The fixture's page arithmetic assumes the text starts at 0x400200.
    assert_eq!(TEXT, 0x40_0200);
    let fixture = index(
        183,
        &aarch64_code(),
        &[("g0", 0, 0x18), ("g1", 0x20, 0x14), ("g2", 0x40, 0x14)],
    )?;
    let coverage = &fixture.index.metadata.coverage;
    assert_eq!(fixture.index.metadata.architecture, "aarch64");
    // 2 BL, the B and the B.NE that leave their function, 5 data uses (ADR,
    // ADRP+ADD, a literal load, ADRP+LDR and ADRP+STR), and the fixture's 3
    // stored code addresses (0x00 and 0x0c are instruction starts).
    assert_eq!(coverage.call_references, 2);
    assert_eq!(coverage.jump_references, 2);
    assert_eq!(coverage.slot_references, 0);
    assert_eq!(coverage.data_references, 5);
    assert_eq!(coverage.pointer_references, 3);
    assert_eq!(coverage.references, 12);
    assert_eq!(fixture.to(TEXT), [(Kind::Pointer, INIT_SLOT)]);
    assert_eq!(coverage.intra_function_branches, 1, "cbz 0x28 stays in g1");
    assert_eq!(coverage.indirect_sites, 1, "br x7");
    assert_eq!(coverage.function_count, 3);

    assert_eq!(
        fixture.to(TEXT + 0x20),
        [
            (Kind::Call, TEXT),
            (Kind::ConditionalBranch, TEXT + 0x48),
            (Kind::Call, TEXT + 0x4c),
        ]
    );
    assert_eq!(fixture.to(TEXT + 0x40), [(Kind::Jump, TEXT + 0x14)]);
    assert_eq!(fixture.to(TEXT + 0x60), [(Kind::DataAddress, TEXT + 0x04)]);
    assert_eq!(fixture.to(TEXT + 0x68), [(Kind::DataAddress, TEXT + 0x0c)]);
    assert_eq!(fixture.to(TEXT + 0x70), [(Kind::DataRead, TEXT + 0x10)]);
    assert_eq!(fixture.to(TEXT + 0x78), [(Kind::DataRead, TEXT + 0x2c)]);
    assert_eq!(fixture.to(TEXT + 0x7c), [(Kind::DataWrite, TEXT + 0x44)]);
    // An ADRP alone names a page, not an object.
    assert!(fixture.to(0x40_0000).is_empty());

    let outgoing: Vec<_> = fixture
        .from(TEXT + 0x40)
        .iter()
        .map(|row| (row.kind, row.source, row.target))
        .collect();
    assert_eq!(
        outgoing,
        [
            (Kind::DataWrite, TEXT + 0x44, TEXT + 0x7c),
            (Kind::ConditionalBranch, TEXT + 0x48, TEXT + 0x20),
            (Kind::Call, TEXT + 0x4c, TEXT + 0x20),
        ]
    );
    Ok(())
}

#[test]
fn a_stored_index_is_reopened_and_damage_is_never_returned() -> Result<()> {
    let fixture = index(
        62,
        &x86_64_code(),
        &[("f0", 0, 0x1f), ("f1", 0x20, 0x13), ("f2", 0x40, 0x10)],
    )?;
    let (root, binary, id) = (&fixture.root, &fixture.binary, &fixture.index.index_id);
    let reopened = code_index::build_or_open(root, binary)?;
    assert!(!reopened.built);
    assert_eq!(&reopened.index_id, id);
    assert_eq!(reopened.metadata, fixture.index.metadata);

    let read = || -> Result<String> {
        let to = code_index::references_to(root, binary, id, TEXT + 0x20, None, 0, 16)?;
        let from = code_index::references_from(root, binary, id, TEXT, None, 0, 16)?;
        let data = code_index::references_to(root, binary, id, TEXT + 0x7c, None, 0, 16)?;
        let functions = code_index::functions(root, binary, id, 0, 16)?;
        let described = code_index::describe(root, binary, id)?;
        Ok(serde_json::to_string(&(
            to, from, data, functions, described,
        ))?)
    };
    let intact = read()?;
    let name = format!("code-index-{id}.bin");
    let path = common::files_under(root)
        .into_iter()
        .find(|path| path.file_name().is_some_and(|file| file == name.as_str()))
        .expect("the index file is stored under its ID");
    let original = fs::read(&path)?;
    common::make_writable(&path)?;
    // Every byte of the file is in a chunk or the manifest that these
    // readers verify, so each single-bit change must be an error.
    for offset in 0..original.len() {
        let mut damaged = original.clone();
        damaged[offset] ^= 1 << (offset % 8);
        fs::write(&path, &damaged)?;
        assert!(
            read().is_err(),
            "bit {} of byte {offset} was returned unverified",
            offset % 8
        );
    }
    fs::write(&path, &original[..original.len() - 1])?;
    assert!(read().is_err());
    // A damaged index is rebuilt to the same content-addressed identity.
    let rebuilt = code_index::build_or_open(root, binary)?;
    assert!(rebuilt.built);
    assert_eq!(&rebuilt.index_id, id);
    assert_eq!(read()?, intact);
    Ok(())
}

/// A PE whose exception directory covers one function, 0x1000..0x100b. Two
/// pointers are stored in `.rdata`: one to a leaf function with no unwind
/// row, and one into the interior of the covered function.
#[test]
fn pe_data_pointers_seed_leaf_functions_outside_unwind_ranges() -> Result<()> {
    use zword::discovery::{self, CandidateEvidence, DiscoveryLimits};

    const BASE: u64 = 0x1_4000_0000;
    let mut code = vec![0xcc_u8; 0x200];
    // 0x1000: xor eax,eax; eight NOPs; ret. Eleven bytes, as the row says.
    code[..11].copy_from_slice(&[
        0x31, 0xc0, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xc3,
    ]);
    code[0x0c] = 0xc3; // 0x100c: the second export, a lone ret
    code[0x40..0x46].copy_from_slice(&[0xb8, 0x2a, 0, 0, 0, 0xc3]); // 0x1040: mov eax,42; ret
    let mut layout = corpus::pe(true, 0x8664, &code);
    let slots = layout.rdata + 0x3f0;
    assert!(
        layout.bytes[slots..slots + 16]
            .iter()
            .all(|&byte| byte == 0)
    );
    corpus::le64(&mut layout.bytes, slots, BASE + 0x1040);
    corpus::le64(&mut layout.bytes, slots + 8, BASE + 0x1004);
    let scratch = Scratch::new("pe-pointers");
    let path = scratch.file("pointers.dll", &layout.bytes);
    let found = discovery::discover(
        &zword::image::Image::open(&path)?,
        DiscoveryLimits::default(),
    );

    let leaf = found
        .candidates
        .iter()
        .find(|candidate| candidate.address == BASE + 0x1040)
        .expect("the pointed-to leaf function is a candidate");
    // `.rdata` is at RVA 0x2000, so the slot is at 0x23f0.
    assert_eq!(
        leaf.evidence,
        [CandidateEvidence::DataPointer {
            slot: BASE + 0x23f0
        }]
    );
    // mov eax,42 (5 bytes) and ret: the body ends at 0x1046.
    assert_eq!(leaf.extent.map(|extent| extent.end), Some(BASE + 0x1046));
    assert!(
        found
            .candidates
            .iter()
            .all(|candidate| candidate.address != BASE + 0x1004),
        "a pointer into an unwind range is not a function entry"
    );
    let covered = found
        .candidates
        .iter()
        .find(|candidate| candidate.address == BASE + 0x1000)
        .expect("the exception directory row is a candidate");
    let extent = covered.extent.expect("the row declares a range");
    assert_eq!(extent.end, BASE + 0x100b);
    assert_eq!(extent.source, discovery::ExtentSource::UnwindRange);
    assert_eq!(extent.confidence, BoundaryConfidence::Verified);

    // Without the pointer nothing references the leaf: only the INT3
    // padding before its 16-byte boundary (0x100d..0x1040) suggests it, as
    // a speculative candidate.
    corpus::le64(&mut layout.bytes, slots, 0);
    let path = scratch.file("no-pointers.dll", &layout.bytes);
    let found = discovery::discover(
        &zword::image::Image::open(&path)?,
        DiscoveryLimits::default(),
    );
    for candidate in &found.candidates {
        if candidate.address == BASE + 0x1040 {
            assert_eq!(candidate.evidence, [CandidateEvidence::PaddingAlignedStart]);
            assert_eq!(
                candidate.confidence,
                discovery::CandidateConfidence::Speculative
            );
        }
    }
    Ok(())
}

/// Code addresses stored in a data section are references from their slot.
/// A value that is not the start of a decoded instruction is not one.
#[test]
fn code_pointers_in_data_are_indexed_from_their_slots() -> Result<()> {
    let mut data = Vec::new();
    data.extend((TEXT + 0x20).to_le_bytes()); // the entry of f1
    data.extend((TEXT + 0x21).to_le_bytes()); // inside `test edi,edi`
    data.extend((TEXT + 0x24).to_le_bytes()); // `xor eax,eax`, inside f1
    data.extend((TEXT + 0x62).to_le_bytes()); // data bytes, never decoded
    let section = || corpus::ElfSection {
        name: ".data.rel.ro",
        kind: 1,  // SHT_PROGBITS
        flags: 2, // SHF_ALLOC
        data: data.clone(),
    };
    let symbols = [("f0", 0, 0x1f), ("f1", 0x20, 0x13), ("f2", 0x40, 0x10)];
    let owned: Vec<_> = symbols
        .iter()
        .map(|&(name, offset, size)| (name.to_owned(), offset, size))
        .collect();
    let layout = corpus::elf64(62, &x86_64_code(), &owned, vec![section()], false);
    let slot = corpus::ELF_BASE + layout.extra[0].0 as u64;
    assert_eq!(slot % 8, 0, "the builder aligns extra sections to 16 bytes");
    let fixture = index_with(62, &x86_64_code(), &symbols, vec![section()])?;
    assert_eq!(fixture.index.metadata.coverage.pointer_references, 5);
    // After the three calls and the jne, in source order, comes the slot.
    assert_eq!(
        fixture.to(TEXT + 0x20),
        [
            (Kind::Call, TEXT),
            (Kind::Call, TEXT + 0x05),
            (Kind::ConditionalBranch, TEXT + 0x47),
            (Kind::Call, TEXT + 0x49),
            (Kind::Pointer, slot),
        ]
    );
    assert_eq!(fixture.to(TEXT + 0x24), [(Kind::Pointer, slot + 16)]);
    assert!(fixture.to(TEXT + 0x21).is_empty());
    assert!(fixture.to(TEXT + 0x62).is_empty());
    // A stored pointer is not a call.
    let callers = code_index::callers_of(
        &fixture.root,
        &fixture.binary,
        &fixture.index.index_id,
        TEXT + 0x20,
        0,
        16,
    )?;
    assert_eq!(callers.total, 3);
    Ok(())
}

/// Code that only an unresolved jump reaches is still decoded. `f` is
/// `jmp rax`; the block behind it calls `g`. Padding, zero fill and bytes
/// that do not decode stay unexplored.
#[test]
fn unreached_gaps_that_decode_as_code_are_decoded_speculatively() -> Result<()> {
    let mut code = vec![0xcc_u8; 0x40];
    code[0x00..0x02].copy_from_slice(&[0xff, 0xe0]); // f: jmp rax
    code[0x02..0x07].copy_from_slice(&[0xe8, 0x19, 0, 0, 0]); // call 0x20 (next 0x07 + 0x19)
    code[0x07] = 0xc3; // ret
    // 0x08..0x0c is INT3 padding and 0x0c..0x10 zero fill.
    code[0x0c..0x10].fill(0);
    // 0x06 is not an instruction in 64-bit mode: these bytes are not code.
    code[0x10..0x20].fill(0x06);
    code[0x20] = 0xc3; // g: ret
    let fixture = index(62, &code, &[("f", 0, 2)])?;
    let coverage = &fixture.index.metadata.coverage;
    assert_eq!(coverage.call_references, 1);
    assert_eq!(fixture.to(TEXT + 0x20), [(Kind::Call, TEXT + 0x02)]);
    // f and, through the recovered call, g.
    assert_eq!(coverage.function_count, 2);
    // Decoded: jmp rax, call, ret, and g's ret: 2 + 5 + 1 + 1 bytes.
    assert_eq!(coverage.decoded_bytes, 9);
    assert_eq!(coverage.decoded_instructions, 4);
    // Left alone: 0x08..0x20 and 0x21..0x40. The ELF and program headers
    // that the fixture's executable LOAD maps before the text lie outside
    // every SHF_EXECINSTR section, and the section table covers the entry
    // point: discovery reads only the sections, so the headers are neither
    // taken for code nor counted as code left unexplored.
    assert_eq!(coverage.unexplored_bytes, 0x18 + 0x1f);
    assert!(
        coverage
            .warnings
            .iter()
            .any(|warning| warning.contains("decoded speculatively")),
        "{:?}",
        coverage.warnings
    );
    // The recovered block is attributed to no function: f's symbol covers
    // only its two bytes.
    let callers = code_index::callers_of(
        &fixture.root,
        &fixture.binary,
        &fixture.index.index_id,
        TEXT + 0x20,
        0,
        4,
    )?;
    assert_eq!(callers.references[0].function, None);
    Ok(())
}

#[cfg(windows)]
#[test]
fn public_local_code_index_pointer_or_leaf_is_never_reused() -> Result<()> {
    let fixture = index(62, &[0xc3], &[("f", 0, 1)])?;
    let object = fixture
        .root
        .join("objects")
        .join(&fixture.binary[..2])
        .join(&fixture.binary);
    let pointer = object.join("code-index-v2.id");
    let leaf = object.join(format!("code-index-{}.bin", fixture.index.index_id));
    let grant = |path: &std::path::Path| -> Result<()> {
        let output = std::process::Command::new("icacls")
            .arg(path)
            .arg("/grant")
            .arg("*S-1-1-0:(M)")
            .output()?;
        anyhow::ensure!(
            output.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    };

    grant(&pointer)?;
    let rebuilt = code_index::build_or_open(&fixture.root, &fixture.binary)?;
    assert!(rebuilt.built, "a public pointer was reused");
    assert_eq!(rebuilt.index_id, fixture.index.index_id);

    grant(&leaf)?;
    let refused = code_index::describe(&fixture.root, &fixture.binary, &fixture.index.index_id)
        .expect_err("a public code-index leaf was admitted as Local");
    assert!(
        format!("{refused:#}").contains("local cached file could not be privately admitted"),
        "{refused:#}"
    );
    let rebuilt = code_index::build_or_open(&fixture.root, &fixture.binary)?;
    assert!(rebuilt.built, "a public index leaf was reused");
    code_index::describe(&fixture.root, &fixture.binary, &fixture.index.index_id)?;
    Ok(())
}
