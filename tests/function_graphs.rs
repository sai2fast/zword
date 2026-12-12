//! Function graphs under sweep profile v46: calls that do not return, dispatch
//! tables whose guard is not the entry block, several tables in one function,
//! and boundary confidence taken from the image's own tables.
//!
//! The fixtures are hand-assembled x86-64. Every expected address and count
//! is derived from the encodings written here.

mod common;

use anyhow::Result;
use common::{Scratch, corpus};
use zword::{
    analysis::{self, AnalysisStatus, BoundaryConfidence, Limits, NORETURN_WARNING_PREFIX},
    image::Image,
};

const TEXT: u64 = corpus::ELF_BASE + corpus::ELF_TEXT_OFFSET as u64;
const LIMITS: Limits = Limits {
    max_instructions: 256,
    max_blocks: 64,
};

fn image(
    scratch: &Scratch,
    code: &[u8],
    symbols: &[(&str, u64, u64)],
    extra: Vec<corpus::ElfSection>,
) -> Result<(Image, corpus::ElfLayout)> {
    let symbols: Vec<_> = symbols
        .iter()
        .map(|&(name, offset, size)| (name.to_owned(), offset, size))
        .collect();
    let layout = corpus::elf64(62, code, &symbols, extra, false);
    let path = scratch.file("fixture.elf", &layout.bytes);
    Ok((Image::open(&path)?, layout))
}

fn addresses(graph: &analysis::FunctionGraph) -> Vec<u64> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .map(|record| record.address - TEXT)
        .collect()
}

/// `main` calls `abort` (a well-known name), `fail` (a lone UD2) and
/// `wrapper` (which only calls `fail`). Only INT3 padding follows the call
/// to `wrapper` at 0x12, and the RET after the call in `wrapper` is
/// reachable only by returning from `fail`. A second caller of `wrapper`,
/// at 0x58, has a RET after its call.
fn noreturn_code() -> Vec<u8> {
    let mut code = vec![0xcc_u8; 0x60];
    let mut put = |offset: usize, bytes: &[u8]| {
        code[offset..offset + bytes.len()].copy_from_slice(bytes);
    };
    // main, 0x00..0x18
    put(0x00, &[0x85, 0xff]); // test edi,edi
    put(0x02, &[0x74, 0x05]); // je 0x09
    put(0x04, &[0xe8, 0x17, 0, 0, 0]); // call 0x20 (abort)
    put(0x09, &[0x85, 0xf6]); // test esi,esi
    put(0x0b, &[0x74, 0x05]); // je 0x12
    put(0x0d, &[0xe8, 0x1e, 0, 0, 0]); // call 0x30 (fail)
    put(0x12, &[0xe8, 0x29, 0, 0, 0]); // call 0x40 (wrapper)
    // 0x17: int3 padding
    put(0x20, &[0x0f, 0x0b]); // abort: ud2
    put(0x30, &[0x0f, 0x0b]); // fail: ud2
    // wrapper, 0x40..0x48
    put(0x40, &[0x31, 0xc0]); // xor eax,eax
    put(0x42, &[0xe8, 0xe9, 0xff, 0xff, 0xff]); // call 0x30 (next 0x47 - 0x17)
    put(0x47, &[0xc3]); // ret
    // 0x50..0x56: a caller of `fail` that no symbol names
    put(0x50, &[0xe8, 0xdb, 0xff, 0xff, 0xff]); // call 0x30 (next 0x55 - 0x25)
    put(0x55, &[0xc3]); // ret
    // 0x58..0x5e: a caller of `wrapper` with code after the call
    put(0x58, &[0xe8, 0xe3, 0xff, 0xff, 0xff]); // call 0x40 (next 0x5d - 0x1d)
    put(0x5d, &[0xc3]); // ret
    code
}

#[test]
fn calls_with_noreturn_evidence_do_not_fall_through() -> Result<()> {
    let scratch = Scratch::new("noreturn");
    let (image, _) = image(
        &scratch,
        &noreturn_code(),
        &[
            ("main", 0, 0x18),
            ("abort", 0x20, 2),
            ("fail", 0x30, 2),
            ("wrapper", 0x40, 8),
        ],
        Vec::new(),
    )?;
    let graph = analysis::analyze_function(&image, TEXT, LIMITS)?;
    // The three calls end their paths: the padding at 0x17 is not reached.
    assert_eq!(
        addresses(&graph),
        [0x00, 0x02, 0x04, 0x09, 0x0b, 0x0d, 0x12]
    );
    assert_eq!(
        graph.noreturn_calls(),
        [TEXT + 0x04, TEXT + 0x0d, TEXT + 0x12]
    );
    for call in [0x04, 0x0d, 0x12] {
        let block = graph
            .blocks
            .iter()
            .find(|block| block.instructions.last().unwrap().address == TEXT + call)
            .expect("each noreturn call ends its block");
        assert!(block.successors.is_empty());
    }
    let evidence: Vec<_> = graph
        .warnings
        .iter()
        .filter_map(|warning| warning.strip_prefix(NORETURN_WARNING_PREFIX))
        .collect();
    assert_eq!(evidence.len(), 3, "{evidence:?}");
    // A well-known symbol name, a callee that is one UD2, and a callee whose
    // two instructions are XOR and a call to that UD2.
    assert!(
        evidence
            .iter()
            .any(|text| text.contains("abort does not return"))
    );
    assert!(
        evidence
            .iter()
            .any(|text| text.contains(&format!("0x{:x}", TEXT + 0x30))
                && text.contains("none of the 1 instructions"))
    );
    assert!(
        evidence
            .iter()
            .any(|text| text.contains(&format!("0x{:x}", TEXT + 0x40))
                && text.contains("none of the 2 instructions"))
    );
    // Evidence of a call that does not return is not a defect of the graph.
    assert_eq!(graph.status, AnalysisStatus::Complete);
    assert_eq!(graph.call_targets, [TEXT + 0x20, TEXT + 0x30, TEXT + 0x40]);

    // `wrapper` itself: XOR and the call, without the RET behind it.
    let wrapper = analysis::analyze_function(&image, TEXT + 0x40, LIMITS)?;
    assert_eq!(addresses(&wrapper), [0x40, 0x42]);

    // The unnamed caller at 0x50 reaches the same proof about `fail`, so
    // its RET at 0x55 is not part of its graph either.
    let unnamed = analysis::analyze_function(&image, TEXT + 0x50, LIMITS)?;
    assert_eq!(addresses(&unnamed), [0x50]);

    // `fail` makes no call, so nothing it runs can resume its caller, and
    // that proof stands alone. `wrapper` has no return path only because of
    // a call it makes, and a callee like that can still resume its caller
    // (Go's `morestack` and `mcall` do). The proof about `wrapper` ended
    // `main` at 0x12 because a trap follows that call. The caller at 0x58
    // has a RET after its call, so its fallthrough stays.
    let wrapper_evidence = evidence
        .iter()
        .find(|text| text.contains(&format!("to 0x{:x}", TEXT + 0x40)))
        .unwrap();
    assert!(
        wrapper_evidence.contains(&format!("a trap follows the call at 0x{:x}", TEXT + 0x17)),
        "{wrapper_evidence}"
    );
    let fail_evidence = evidence
        .iter()
        .find(|text| text.contains(&format!("to 0x{:x}", TEXT + 0x30)))
        .unwrap();
    assert!(
        !fail_evidence.contains("follows the call"),
        "{fail_evidence}"
    );
    let continued = analysis::analyze_function(&image, TEXT + 0x58, LIMITS)?;
    assert_eq!(addresses(&continued), [0x58, 0x5d]);
    assert!(continued.noreturn_calls().is_empty());
    Ok(())
}

#[test]
fn a_breakpoint_or_a_returning_callee_is_not_noreturn_evidence() -> Result<()> {
    // caller: call 0x10; ret.   0x10: int3; ret (a debug break returns).
    // second: call 0x20; ret.   0x20: xor eax,eax; ret.
    let mut code = vec![0xcc_u8; 0x40];
    code[0x00..0x06].copy_from_slice(&[0xe8, 0x0b, 0, 0, 0, 0xc3]);
    code[0x10..0x12].copy_from_slice(&[0xcc, 0xc3]);
    code[0x20..0x23].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    code[0x30..0x36].copy_from_slice(&[0xe8, 0xeb, 0xff, 0xff, 0xff, 0xc3]);
    let scratch = Scratch::new("returns");
    let (image, _) = image(&scratch, &code, &[("caller", 0, 6)], Vec::new())?;
    for (entry, expected) in [(0x00, [0x00, 0x05]), (0x30, [0x30, 0x35])] {
        let graph = analysis::analyze_function(&image, TEXT + entry, LIMITS)?;
        assert_eq!(addresses(&graph), expected);
        assert!(graph.noreturn_calls().is_empty());
        assert!(
            !graph
                .warnings
                .iter()
                .any(|warning| warning.starts_with(NORETURN_WARNING_PREFIX))
        );
    }
    Ok(())
}

#[test]
fn boundary_confidence_follows_the_declared_ranges() -> Result<()> {
    let scratch = Scratch::new("boundary");
    let (image, _) = image(
        &scratch,
        &noreturn_code(),
        &[
            ("main", 0, 0x18),
            ("abort", 0x20, 2),
            ("fail", 0x30, 0),    // a symbol without a size
            ("wrapper", 0x40, 4), // a size that stops before the call ends
        ],
        Vec::new(),
    )?;
    let confidence = |entry: u64| -> Result<BoundaryConfidence> {
        Ok(analysis::analyze_function(&image, TEXT + entry, LIMITS)?.boundary_confidence)
    };
    // Every block of `main` lies in its symbol's 0x18 bytes.
    assert_eq!(confidence(0x00)?, BoundaryConfidence::Verified);
    assert_eq!(confidence(0x20)?, BoundaryConfidence::Verified);
    // `fail` has no declared size; the next symbol at 0x40 bounds its UD2.
    assert_eq!(confidence(0x30)?, BoundaryConfidence::Inferred);
    // The call at 0x42 ends at 0x47, past the declared end 0x44.
    assert_eq!(confidence(0x40)?, BoundaryConfidence::Inferred);
    // No table declares a function at 0x50.
    assert_eq!(confidence(0x50)?, BoundaryConfidence::Unknown);

    let graph = analysis::analyze_function(&image, TEXT, LIMITS)?;
    // main's blocks are contiguous from 0x00 to the end of the call at 0x12.
    assert_eq!(graph.extents(), [TEXT..TEXT + 0x17]);
    Ok(())
}

/// One function with two dispatch tables. The entry block is `test; je`, so
/// neither guard is the entry block, and the second guard is reached only
/// through a case of the first table.
fn tables_code(table_one: u64, table_two: u64) -> Vec<u8> {
    let mut code = vec![0xcc_u8; 0x70];
    let mut put = |offset: usize, bytes: &[u8]| {
        code[offset..offset + bytes.len()].copy_from_slice(bytes);
    };
    let lea = |next: u64, table: u64| {
        let mut bytes = vec![0x48, 0x8d, 0x15];
        bytes.extend(((table as i64 - (TEXT + next) as i64) as i32).to_le_bytes());
        bytes
    };
    put(0x00, &[0x85, 0xf6]); // test esi,esi
    put(0x02, &[0x74, 0x3c]); // je 0x40
    put(0x04, &[0x83, 0xff, 0x02]); // cmp edi,2
    put(0x07, &[0x77, 0x37]); // ja 0x40
    put(0x09, &lea(0x10, table_one)); // lea rdx,[rip+table_one]
    put(0x10, &[0x89, 0xf8]); // mov eax,edi
    put(0x12, &[0x48, 0x63, 0x04, 0x82]); // movsxd rax,dword [rdx+rax*4]
    put(0x16, &[0x48, 0x01, 0xd0]); // add rax,rdx
    put(0x19, &[0xff, 0xe0]); // jmp rax
    put(0x20, &[0xb8, 1, 0, 0, 0]); // case 0: mov eax,1
    put(0x25, &[0xeb, 0x19]); // jmp 0x40
    put(0x28, &[0xb8, 2, 0, 0, 0]); // case 1: mov eax,2
    put(0x2d, &[0xeb, 0x11]); // jmp 0x40
    put(0x30, &[0x89, 0xf7]); // case 2: mov edi,esi
    put(0x32, &[0xeb, 0x10]); // jmp 0x44
    put(0x40, &[0xc3]); // ret
    put(0x44, &[0x83, 0xff, 0x01]); // cmp edi,1
    put(0x47, &[0x77, 0xf7]); // ja 0x40
    put(0x49, &lea(0x50, table_two)); // lea rdx,[rip+table_two]
    put(0x50, &[0x89, 0xf8]); // mov eax,edi
    put(0x52, &[0x48, 0x63, 0x04, 0x82]); // movsxd rax,dword [rdx+rax*4]
    put(0x56, &[0x48, 0x01, 0xd0]); // add rax,rdx
    put(0x59, &[0xff, 0xe0]); // jmp rax
    put(0x60, &[0xb8, 3, 0, 0, 0]); // case 0: mov eax,3
    put(0x65, &[0xeb, 0xd9]); // jmp 0x40
    put(0x68, &[0xb8, 4, 0, 0, 0]); // case 1: mov eax,4
    put(0x6d, &[0xeb, 0xd1]); // jmp 0x40
    code
}

fn table_section(table_one: u64, table_two: u64) -> corpus::ElfSection {
    // Each row is the case address minus the table address, as GCC and
    // Clang emit for position-independent switches.
    let mut data = Vec::new();
    for case in [0x20, 0x28, 0x30] {
        data.extend(((TEXT + case) as i64 - table_one as i64).to_le_bytes()[..4].to_vec());
    }
    data.extend([0; 4]);
    for case in [0x60, 0x68] {
        data.extend(((TEXT + case) as i64 - table_two as i64).to_le_bytes()[..4].to_vec());
    }
    corpus::ElfSection {
        name: ".rodata",
        kind: 1,  // SHT_PROGBITS
        flags: 2, // SHF_ALLOC
        data,
    }
}

#[test]
fn guards_outside_the_entry_block_and_two_tables_are_recovered() -> Result<()> {
    let scratch = Scratch::new("tables");
    // The section's file offset depends only on the code length.
    let probe = corpus::elf64(
        62,
        &tables_code(0, 0),
        &[],
        vec![table_section(0, 0)],
        false,
    );
    let table_one = corpus::ELF_BASE + probe.extra[0].0 as u64;
    let table_two = table_one + 0x10;
    let (image, layout) = image(
        &scratch,
        &tables_code(table_one, table_two),
        &[("switches", 0, 0x70)],
        vec![table_section(table_one, table_two)],
    )?;
    assert_eq!(layout.extra[0].0, probe.extra[0].0);

    let graph = analysis::analyze_function(&image, TEXT, LIMITS)?;
    assert_eq!(
        graph.status,
        AnalysisStatus::Complete,
        "{:?}",
        graph.warnings
    );
    assert_eq!(
        addresses(&graph),
        [
            0x00, 0x02, 0x04, 0x07, 0x09, 0x10, 0x12, 0x16, 0x19, 0x20, 0x25, 0x28, 0x2d, 0x30,
            0x32, 0x40, 0x44, 0x47, 0x49, 0x50, 0x52, 0x56, 0x59, 0x60, 0x65, 0x68, 0x6d,
        ]
    );
    let tables: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|record| Some((record, record.jump_table.as_ref()?)))
        .collect();
    assert_eq!(tables.len(), 2);
    let (first, first_evidence) = tables[0];
    assert_eq!(first.address, TEXT + 0x19);
    assert_eq!(
        first.successors[..],
        [TEXT + 0x20, TEXT + 0x28, TEXT + 0x30]
    );
    assert_eq!(first_evidence.guard_address, TEXT + 0x07);
    assert_eq!(first_evidence.default_address, Some(TEXT + 0x40));
    assert_eq!(first_evidence.table_address, table_one);
    assert_eq!(first_evidence.table_file_offset, probe.extra[0].0 as u64);
    assert_eq!(first_evidence.selector, "edi");
    assert_eq!(
        first_evidence.entries.len(),
        3,
        "cmp edi,2 admits 0, 1 and 2"
    );
    let (second, second_evidence) = tables[1];
    assert_eq!(second.address, TEXT + 0x59);
    assert_eq!(second.successors[..], [TEXT + 0x60, TEXT + 0x68]);
    assert_eq!(second_evidence.guard_address, TEXT + 0x47);
    assert_eq!(second_evidence.table_address, table_two);
    assert_eq!(second_evidence.entries.len(), 2, "cmp edi,1 admits 0 and 1");
    assert_eq!(graph.boundary_confidence, BoundaryConfidence::Verified);
    Ok(())
}

#[test]
fn a_dispatch_reachable_past_its_guard_is_not_recovered() -> Result<()> {
    // The same function, but the entry's JE lands on the LEA at 0x09, after
    // the bounds check: the selector is unchecked on that path.
    let scratch = Scratch::new("skipped-guard");
    let probe = corpus::elf64(
        62,
        &tables_code(0, 0),
        &[],
        vec![table_section(0, 0)],
        false,
    );
    let table_one = corpus::ELF_BASE + probe.extra[0].0 as u64;
    let mut code = tables_code(table_one, table_one + 0x10);
    code[0x03] = 0x05; // je 0x09
    let (image, _) = image(
        &scratch,
        &code,
        &[],
        vec![table_section(table_one, table_one + 0x10)],
    )?;
    let graph = analysis::analyze_function(&image, TEXT, LIMITS)?;
    assert_eq!(graph.status, AnalysisStatus::Partial);
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .all(|record| record.jump_table.is_none())
    );
    // Nothing behind the unresolved jump was followed.
    assert_eq!(
        addresses(&graph),
        [0x00, 0x02, 0x04, 0x07, 0x09, 0x10, 0x12, 0x16, 0x19, 0x40]
    );
    Ok(())
}

/// The sweep-derived reference index reads the same graphs. A case or a
/// default of a table whose guard is not the entry block may sit anywhere
/// before that guard: the second table's default, 0x40, lies between the
/// function entry and the second dispatch, which the index once took as
/// proof that the evidence was inconsistent and dropped the table's rows.
#[test]
fn table_targets_behind_a_later_guard_are_indexed_as_references() -> Result<()> {
    use zword::{
        discovery::DiscoveryLimits,
        references::{self, ReferenceKind},
        store, sweep,
    };

    let scratch = Scratch::new("table-references");
    let probe = corpus::elf64(
        62,
        &tables_code(0, 0),
        &[],
        vec![table_section(0, 0)],
        false,
    );
    let table_one = corpus::ELF_BASE + probe.extra[0].0 as u64;
    let table_two = table_one + 0x10;
    let layout = corpus::elf64(
        62,
        &tables_code(table_one, table_two),
        &[("switches".to_owned(), 0, 0x70)],
        vec![table_section(table_one, table_two)],
        false,
    );
    let root = scratch.0.join("store");
    let source = scratch.file("tables.elf", &layout.bytes);
    let binary = store::snapshot_input(&source, &root, 1 << 20)?.binary_id;
    let prepared = sweep::prepare_sweep(&root, &binary, DiscoveryLimits::default())?;
    for _ in 0..64 {
        if sweep::run_sweep_slice(&root, &binary, &prepared.sweep_id, 8)?.pending == 0 {
            break;
        }
    }
    assert_eq!(
        sweep::sweep_progress(&root, &binary, &prepared.sweep_id)?.pending,
        0
    );
    let index = references::build(&root, &binary, &prepared.sweep_id)?;
    let table_sources = |target: u64| -> Result<Vec<u64>> {
        Ok(
            references::page(&root, &binary, &index.index_id, TEXT + target, 0, 16)?
                .references
                .iter()
                .filter(|row| row.kind == ReferenceKind::JumpTable)
                .map(|row| row.source - TEXT)
                .collect(),
        )
    };
    // The first table's jump is at 0x19 and the second's at 0x59.
    for case in [0x20, 0x28, 0x30] {
        assert_eq!(table_sources(case)?, [0x19], "case {case:#x}");
    }
    for case in [0x60, 0x68] {
        assert_eq!(table_sources(case)?, [0x59], "case {case:#x}");
    }
    Ok(())
}

/// The dispatch sequences GCC emits in CET-enabled distribution binaries,
/// which the entry-block matcher of earlier profiles never saw. Offsets in
/// the comments are from the start of `.text`; `table` is the address of
/// three rows for the cases at 0x20, 0x28 and 0x38. The default is 0x30.
///
/// `Direct` indexes the table with the compared register itself:
///
/// ```text
/// 0x00  41 89 fc              mov  r12d, edi      ; clears r12[63:32]
/// 0x03  41 83 fc 02           cmp  r12d, 2
/// 0x07  77 27                 ja   0x30
/// 0x09  48 8d 15 <rel32>      lea  rdx, [rip+table]
/// 0x10  4a 63 04 a2           movsxd rax, dword [rdx+r12*4]
/// 0x14  48 01 d0              add  rax, rdx
/// 0x17  3e ff e0              notrack jmp rax
/// ```
///
/// `Byte` compares a byte register and zero-extends it:
///
/// ```text
/// 0x00  89 f8                 mov  eax, edi
/// 0x02  3c 02                 cmp  al, 2
/// 0x04  77 2a                 ja   0x30
/// 0x06  48 8d 15 <rel32>      lea  rdx, [rip+table]
/// 0x0d  0f b6 c0              movzx eax, al
/// 0x10  48 63 04 82           movsxd rax, dword [rdx+rax*4]
/// 0x14  48 01 d0              add  rax, rdx
/// 0x17  3e ff e0              notrack jmp rax
/// ```
#[derive(Clone, Copy, PartialEq, Debug)]
enum Dispatch {
    Direct,
    /// `Direct`, but the register is written as 64 bits (`mov r12, rdi`,
    /// 49 89 fc): bits 63:32 of the index are whatever the caller passed.
    DirectWide,
    /// `Direct`, but nothing in the guard's block writes the register.
    DirectUndefined,
    Byte,
    /// `Byte`, but the index is the zero-extension of another register
    /// (`movzx eax, cl`, 0f b6 c1).
    ByteOtherRegister,
}

fn gcc_dispatch_code(form: Dispatch, table: u64) -> Vec<u8> {
    let mut code = vec![0xcc_u8; 0x40];
    let mut put = |offset: usize, bytes: &[u8]| {
        code[offset..offset + bytes.len()].copy_from_slice(bytes);
    };
    let lea = |next: u64| {
        let mut bytes = vec![0x48, 0x8d, 0x15];
        bytes.extend(((table as i64 - (TEXT + next) as i64) as i32).to_le_bytes());
        bytes
    };
    match form {
        Dispatch::Direct | Dispatch::DirectWide | Dispatch::DirectUndefined => {
            put(
                0x00,
                match form {
                    Dispatch::Direct => &[0x41, 0x89, 0xfc],
                    Dispatch::DirectWide => &[0x49, 0x89, 0xfc],
                    _ => &[0x90, 0x90, 0x90],
                },
            );
            put(0x03, &[0x41, 0x83, 0xfc, 0x02]);
            put(0x07, &[0x77, 0x27]);
            put(0x09, &lea(0x10));
            put(0x10, &[0x4a, 0x63, 0x04, 0xa2]);
        }
        Dispatch::Byte | Dispatch::ByteOtherRegister => {
            put(0x00, &[0x89, 0xf8]);
            put(0x02, &[0x3c, 0x02]);
            put(0x04, &[0x77, 0x2a]);
            put(0x06, &lea(0x0d));
            put(
                0x0d,
                &[0x0f, 0xb6, if form == Dispatch::Byte { 0xc0 } else { 0xc1 }],
            );
            put(0x10, &[0x48, 0x63, 0x04, 0x82]);
        }
    }
    put(0x14, &[0x48, 0x01, 0xd0]);
    put(0x17, &[0x3e, 0xff, 0xe0]);
    put(0x20, &[0xb8, 1, 0, 0, 0, 0xeb, 0x09]); // case 0: mov eax,1; jmp 0x30
    put(0x28, &[0xb8, 2, 0, 0, 0, 0xeb, 0x01]); // case 1: mov eax,2; jmp 0x30
    put(0x30, &[0xc3]); // default: ret
    put(0x38, &[0xb8, 3, 0, 0, 0, 0xc3]); // case 2: mov eax,3; ret
    code
}

fn gcc_dispatch_table(table: u64) -> corpus::ElfSection {
    let mut data = Vec::new();
    for case in [0x20, 0x28, 0x38] {
        data.extend(((TEXT + case) as i64 - table as i64).to_le_bytes()[..4].to_vec());
    }
    corpus::ElfSection {
        name: ".rodata",
        kind: 1,  // SHT_PROGBITS
        flags: 2, // SHF_ALLOC
        data,
    }
}

#[test]
fn gcc_dispatch_forms_are_recovered_only_when_the_index_is_bounded() -> Result<()> {
    let scratch = Scratch::new("gcc-dispatch");
    let probe = corpus::elf64(
        62,
        &gcc_dispatch_code(Dispatch::Direct, 0),
        &[],
        vec![gcc_dispatch_table(0)],
        false,
    );
    let table = corpus::ELF_BASE + probe.extra[0].0 as u64;
    // `extent` is the size the symbol table declares for the function;
    // `None` leaves the function without a symbol.
    let analyze = |form: Dispatch, extent: Option<u64>| -> Result<analysis::FunctionGraph> {
        let symbol = extent.map(|size| ("switch", 0, size));
        let (image, layout) = image(
            &scratch,
            &gcc_dispatch_code(form, table),
            symbol.as_slice(),
            vec![gcc_dispatch_table(table)],
        )?;
        assert_eq!(layout.extra[0].0, probe.extra[0].0);
        analysis::analyze_function(&image, TEXT, LIMITS)
    };
    let cases = [0x20, 0x25, 0x28, 0x2d, 0x30, 0x38, 0x3d];

    for (form, head, guard, selector) in [
        (
            Dispatch::Direct,
            vec![0x00, 0x03, 0x07, 0x09, 0x10, 0x14, 0x17],
            0x07,
            "r12d",
        ),
        (
            Dispatch::Byte,
            vec![0x00, 0x02, 0x04, 0x06, 0x0d, 0x10, 0x14, 0x17],
            0x04,
            "al",
        ),
    ] {
        let graph = analyze(form, Some(0x40))?;
        assert_eq!(
            graph.status,
            AnalysisStatus::Complete,
            "{:?}",
            graph.warnings
        );
        let mut expected = head;
        expected.extend(cases);
        assert_eq!(addresses(&graph), expected);
        let jump = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == TEXT + 0x17)
            .unwrap();
        assert_eq!(jump.bytes, "3effe0");
        assert_eq!(jump.successors[..], [TEXT + 0x20, TEXT + 0x28, TEXT + 0x38]);
        let evidence = jump.jump_table.as_ref().expect("the table is recovered");
        assert_eq!(evidence.guard_address, TEXT + guard);
        assert_eq!(evidence.default_address, Some(TEXT + 0x30));
        assert_eq!(evidence.table_address, table);
        assert_eq!(evidence.selector, selector);
        // `cmp ..., 2` followed by JA admits 0, 1 and 2.
        assert_eq!(evidence.entries.len(), 3);
    }

    // Without a bound on the whole index no guard bounds the table. Where
    // the symbol table declares the function's extent, the rows are read
    // while their destinations stay inside it, an assumption the evidence
    // states; for a function no symbol names the jump stays unresolved, and
    // nothing behind it is followed.
    for (form, head) in [
        (
            Dispatch::DirectWide,
            vec![0x00, 0x03, 0x07, 0x09, 0x10, 0x14, 0x17, 0x30],
        ),
        (
            Dispatch::DirectUndefined,
            vec![0x00, 0x01, 0x02, 0x03, 0x07, 0x09, 0x10, 0x14, 0x17, 0x30],
        ),
        (
            Dispatch::ByteOtherRegister,
            vec![0x00, 0x02, 0x04, 0x06, 0x0d, 0x10, 0x14, 0x17, 0x30],
        ),
    ] {
        let graph = analyze(form, Some(0x40))?;
        assert_eq!(graph.status, AnalysisStatus::Complete, "{form:?}");
        let mut expected = head.clone();
        expected.extend(cases);
        expected.sort_unstable();
        expected.dedup();
        assert_eq!(addresses(&graph), expected, "{form:?}");
        let jump = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == TEXT + 0x17)
            .unwrap();
        assert_eq!(
            jump.successors.as_slice(),
            [TEXT + 0x20, TEXT + 0x28, TEXT + 0x38]
        );
        let evidence = jump.jump_table.as_ref().expect("the table is read");
        assert_eq!(evidence.default_address, None, "{form:?}");
        assert_eq!(evidence.entries.len(), 3);
        assert!(
            evidence.assumptions.iter().any(|assumption| {
                assumption.starts_with("no guard bounds the selector")
                    && assumption.contains("extent the ELF function table declares")
                    && assumption.contains("heuristic")
            }),
            "{form:?}: {:?}",
            evidence.assumptions
        );

        let graph = analyze(form, None)?;
        assert_eq!(graph.status, AnalysisStatus::Partial, "{form:?}");
        assert!(
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .all(|record| record.jump_table.is_none())
        );
        assert_eq!(addresses(&graph), head);
    }
    Ok(())
}

/// A FairPlay-encrypted Mach-O: the load command declares file bytes
/// 0x400..0x800, which hold `__text`, as ciphertext. Functions the image's
/// tables place there cannot be decoded. Their sweep rows say so as
/// `unsupported` with the reason; before profile v46 they were `failed`.
#[test]
fn sweep_rows_in_an_encrypted_range_are_unsupported_with_the_reason() -> Result<()> {
    use zword::{discovery::DiscoveryLimits, store, sweep};

    let scratch = Scratch::new("encrypted-rows");
    let root = scratch.0.join("store");
    let encrypted = corpus::macho(corpus::CPU_ARM64, 0, &corpus::AARCH64_CODE, Some(1));
    let source = scratch.file("encrypted.macho", &encrypted.bytes);
    let snapshot = store::snapshot_input(&source, &root, 1 << 20)?;
    let binary = snapshot.binary_id;
    let prepared = sweep::prepare_sweep(&root, &binary, DiscoveryLimits::default())?;
    assert!(
        prepared.candidate_count > 0,
        "the fixture's tables place no function in the encrypted text: {:?}",
        prepared.discovery_warnings
    );
    for _ in 0..16 {
        if sweep::run_sweep_slice(&root, &binary, &prepared.sweep_id, 8)?.pending == 0 {
            break;
        }
    }
    let progress = sweep::sweep_progress(&root, &binary, &prepared.sweep_id)?;
    assert_eq!(progress.pending, 0);
    assert_eq!(progress.failed, 0);
    assert_eq!(progress.unsupported, prepared.candidate_count);
    let image = Image::open(&store::open_snapshot(&root, &binary)?)?;
    let page = sweep::read_sweep_page(&root, &binary, &prepared.sweep_id, 0, 16)?;
    for entry in &page.entries {
        assert!(image.is_encrypted_address(entry.candidate.address));
        let row = serde_json::to_value(entry.result.as_ref().expect("the row is published"))?;
        assert_eq!(row["status"], "unsupported");
        assert!(row["graph_artifact_id"].is_null());
        let reason = row["error"].as_str().expect("the row carries its reason");
        assert!(reason.starts_with("unsupported:"), "{reason}");
        assert!(reason.contains("encrypted Mach-O range"), "{reason}");
        assert!(reason.contains("cryptid 1"), "{reason}");
    }
    Ok(())
}

/// A chain of calls that ends in a UD2. Each caller is one CALL, directly
/// followed by a function that returns, and a symbol declares every one:
///
/// ```text
/// 0x00 f:  call a      0x05 r1: ret
/// 0x08 a:  call b      0x0d r2: ret
/// 0x10 b:  call c      0x15 r3: ret
/// 0x18 c:  ud2
/// 0x20 g:  call b      0x25 r4: ret
/// ```
///
/// The proof that a callee has no return path is settled over the image's
/// direct-call graph (ELF x86-64 and AArch64, issue #24; two calls deep
/// before, when `f` ran on into `r1`), and its answers are remembered for
/// the image. A remembered answer must be the one a fresh image gives, or a
/// function's graph (and with it the identity of every artifact derived
/// from it) would depend on which other functions were analyzed first.
#[test]
fn noreturn_evidence_does_not_depend_on_analysis_order() -> Result<()> {
    let mut code = vec![0xcc_u8; 0x30];
    for (offset, target) in [
        (0x00_i32, 0x08_i32),
        (0x08, 0x10),
        (0x10, 0x18),
        (0x20, 0x10),
    ] {
        let at = offset as usize;
        code[at] = 0xe8;
        code[at + 1..at + 5].copy_from_slice(&(target - (offset + 5)).to_le_bytes());
        code[at + 5] = 0xc3;
    }
    code[0x18..0x1a].copy_from_slice(&[0x0f, 0x0b]);
    let symbols = [
        ("f", 0x00, 5),
        ("r1", 0x05, 1),
        ("a", 0x08, 5),
        ("r2", 0x0d, 1),
        ("b", 0x10, 5),
        ("r3", 0x15, 1),
        ("c", 0x18, 2),
        ("g", 0x20, 5),
        ("r4", 0x25, 1),
    ];
    let scratch = Scratch::new("noreturn-order");
    let entries = [0x00_u64, 0x08, 0x10, 0x18, 0x20];
    let analyze_in = |order: &[u64]| -> Result<Vec<(u64, Vec<u64>, Vec<String>)>> {
        // A fresh image per order: nothing is remembered from another one.
        let (image, _) = image(&scratch, &code, &symbols, Vec::new())?;
        let mut graphs = Vec::new();
        for &entry in order {
            let graph = analysis::analyze_function(&image, TEXT + entry, LIMITS)?;
            graphs.push((entry, addresses(&graph), graph.warnings.clone()));
        }
        graphs.sort();
        Ok(graphs)
    };
    let forward = analyze_in(&entries)?;
    let graph = |entry: u64| &forward.iter().find(|graph| graph.0 == entry).unwrap().1;
    // `c` is a UD2, so `b` never returns, and a declared function starts
    // right after the call in `g`: that call ends its path.
    assert_eq!(graph(0x20), &[0x20], "{forward:?}");
    assert_eq!(graph(0x10), &[0x10]);
    assert_eq!(graph(0x08), &[0x08]);
    // From `f` the proof looks three calls deep, to the UD2: `a` never
    // returns either, and `f` does not run on into `r1`, whichever function
    // was analyzed first.
    assert_eq!(graph(0x00), &[0x00]);
    let warnings = &forward.iter().find(|graph| graph.0 == 0x00).unwrap().2;
    assert!(
        warnings
            .iter()
            .any(|warning| warning.starts_with("noreturn: call at ")
                && warning.contains("none of the 1 instructions reachable from it returns")
                && warning.ends_with(", after the call")),
        "{warnings:?}"
    );
    for order in [
        [0x20, 0x18, 0x10, 0x08, 0x00],
        [0x08, 0x20, 0x00, 0x10, 0x18],
        [0x00, 0x20, 0x08, 0x18, 0x10],
        [0x10, 0x00, 0x20, 0x18, 0x08],
    ] {
        assert_eq!(analyze_in(&order)?, forward, "order {order:x?}");
    }
    Ok(())
}

/// Name evidence must not end a path at a helper that returns.
///
/// ```text
/// 0x00 runtime.panicdivide: call runtime.panicCheck2; call runtime.gopanic; ret
/// 0x10 runtime.panicCheck2: xor eax,eax; ret
/// 0x20 runtime.gopanic:     ret        (noreturn by its name alone)
/// 0x28 err:                 xor eax,eax; ret
/// 0x30 report:              call err; ret
/// ```
///
/// Go's `runtime.panicCheck1` and `runtime.panicCheck2` return to the panic
/// helper that called them, which then calls `runtime.gopanic`: in Go 1.25
/// `runtime.panicdivide` is 19 AArch64 instructions, and ending it at the
/// call to `panicCheck2` drops the call that panics. A program's own `err`
/// is as likely to log and return as to be BSD's `err(3)`.
#[test]
fn name_evidence_excludes_helpers_that_return() -> Result<()> {
    let mut code = vec![0xcc_u8; 0x40];
    code[0x00..0x0b].copy_from_slice(&[0xe8, 0x0b, 0, 0, 0, 0xe8, 0x16, 0, 0, 0, 0xc3]);
    code[0x10..0x13].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    code[0x20] = 0xc3;
    code[0x28..0x2b].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    // call 0x28: the next instruction is 0x35, and 0x28 - 0x35 = -0x0d.
    code[0x30..0x36].copy_from_slice(&[0xe8, 0xf3, 0xff, 0xff, 0xff, 0xc3]);
    let scratch = Scratch::new("noreturn-names");
    let (image, _) = image(
        &scratch,
        &code,
        &[
            ("runtime.panicdivide", 0x00, 0x0b),
            ("runtime.panicCheck2", 0x10, 3),
            ("runtime.gopanic", 0x20, 1),
            ("err", 0x28, 3),
            ("report", 0x30, 6),
        ],
        Vec::new(),
    )?;
    let panicdivide = analysis::analyze_function(&image, TEXT, LIMITS)?;
    // Both calls are in the graph; only the one to gopanic ends the path.
    assert_eq!(addresses(&panicdivide), [0x00, 0x05]);
    assert_eq!(panicdivide.noreturn_calls(), [TEXT + 0x05]);
    assert_eq!(panicdivide.call_targets, [TEXT + 0x10, TEXT + 0x20]);

    let report = analysis::analyze_function(&image, TEXT + 0x30, LIMITS)?;
    assert_eq!(addresses(&report), [0x30, 0x35]);
    assert!(report.noreturn_calls().is_empty());
    Ok(())
}

/// Dispatch forms recovered by the general x86-64 inference of profile v46
/// and later. Every fixture shares its cases with the GCC fixtures above:
/// case 0 at 0x20, case 1 at 0x28, the default (RET) at 0x30 and case 2
/// at 0x38, behind a guard `cmp ..., 2; ja 0x30`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum General {
    /// The table base is loaded in the guard's block, outside the dispatch
    /// block, and the index is sign-extended with CDQE:
    ///
    /// ```text
    /// 0x00  4c 8d 25 d32     lea  r12, [rip+table]
    /// 0x07  89 f8            mov  eax, edi
    /// 0x09  83 f8 02         cmp  eax, 2
    /// 0x0c  77 22            ja   0x30
    /// 0x0e  48 98            cdqe
    /// 0x10  49 63 04 84      movsxd rax, dword [r12+rax*4]
    /// 0x14  4c 01 e0         add  rax, r12
    /// 0x17  ff e0            jmp  rax
    /// ```
    BaseOutside,
    /// The guard compares memory and the dispatch reloads it first:
    ///
    /// ```text
    /// 0x00  83 3f 02         cmp  dword [rdi], 2
    /// 0x03  77 2b            ja   0x30
    /// 0x05  8b 07            mov  eax, [rdi]
    /// 0x07  48 8d 15 d32     lea  rdx, [rip+table]
    /// 0x0e  48 63 04 82      movsxd rax, dword [rdx+rax*4]
    /// 0x12  48 01 d0         add  rax, rdx
    /// 0x15  ff e0            jmp  rax
    /// ```
    MemorySelector,
    /// As `MemorySelector`, but `mov rdi, rsi` (48 89 f7) runs before the
    /// reload, so the reloaded value is not the one compared.
    MemoryChanged,
    /// Absolute 8-byte rows of a non-PIE image:
    ///
    /// ```text
    /// 0x00  89 f8            mov  eax, edi
    /// 0x02  83 f8 02         cmp  eax, 2
    /// 0x05  77 29            ja   0x30
    /// 0x07  ff 24 c5 a32     jmp  qword [rax*8+table]
    /// ```
    Absolute,
}

fn general_code(form: General, table: u64) -> Vec<u8> {
    let mut code = vec![0xcc_u8; 0x40];
    let mut put = |offset: usize, bytes: &[u8]| {
        code[offset..offset + bytes.len()].copy_from_slice(bytes);
    };
    let relative = |prefix: &[u8], next: u64| {
        let mut bytes = prefix.to_vec();
        bytes.extend(((table as i64 - (TEXT + next) as i64) as i32).to_le_bytes());
        bytes
    };
    match form {
        General::BaseOutside => {
            put(0x00, &relative(&[0x4c, 0x8d, 0x25], 0x07));
            put(
                0x07,
                &[0x89, 0xf8, 0x83, 0xf8, 0x02, 0x77, 0x22, 0x48, 0x98],
            );
            put(
                0x10,
                &[0x49, 0x63, 0x04, 0x84, 0x4c, 0x01, 0xe0, 0xff, 0xe0],
            );
        }
        General::MemorySelector => {
            put(0x00, &[0x83, 0x3f, 0x02, 0x77, 0x2b, 0x8b, 0x07]);
            put(0x07, &relative(&[0x48, 0x8d, 0x15], 0x0e));
            put(
                0x0e,
                &[0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xd0, 0xff, 0xe0],
            );
        }
        General::MemoryChanged => {
            put(
                0x00,
                &[0x83, 0x3f, 0x02, 0x77, 0x2b, 0x48, 0x89, 0xf7, 0x8b, 0x07],
            );
            put(0x0a, &relative(&[0x48, 0x8d, 0x15], 0x11));
            put(
                0x11,
                &[0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xd0, 0xff, 0xe0],
            );
        }
        General::Absolute => {
            put(
                0x00,
                &[0x89, 0xf8, 0x83, 0xf8, 0x02, 0x77, 0x29, 0xff, 0x24, 0xc5],
            );
            put(0x0a, &(table as u32).to_le_bytes());
        }
    }
    put(0x20, &[0xb8, 1, 0, 0, 0, 0xeb, 0x09]);
    put(0x28, &[0xb8, 2, 0, 0, 0, 0xeb, 0x01]);
    put(0x30, &[0xc3]);
    put(0x38, &[0xb8, 3, 0, 0, 0, 0xc3]);
    code
}

/// The rows at `table`, inside a section that starts at `start`: eight
/// bytes of room let the rows sit at their natural alignment.
fn general_table(form: General, table: u64, start: u64) -> corpus::ElfSection {
    let mut data = vec![0_u8; (table - start) as usize];
    for case in [0x20, 0x28, 0x38] {
        if form == General::Absolute {
            data.extend((TEXT + case).to_le_bytes());
        } else {
            data.extend(((TEXT + case) as i64 - table as i64).to_le_bytes()[..4].to_vec());
        }
    }
    corpus::ElfSection {
        name: ".rodata",
        kind: 1,  // SHT_PROGBITS
        flags: 2, // SHF_ALLOC
        data: {
            data.resize(8 + 24, 0);
            data
        },
    }
}

#[test]
fn general_dispatch_forms_are_recovered_with_their_evidence() -> Result<()> {
    let scratch = Scratch::new("general-dispatch");
    for (form, dispatch, jump, encoding, selector) in [
        (
            General::BaseOutside,
            vec![0x0e, 0x10, 0x14, 0x17],
            0x17,
            "x86_64_rip_relative_i32",
            "eax",
        ),
        (
            General::MemorySelector,
            vec![0x05, 0x07, 0x0e, 0x12, 0x15],
            0x15,
            "x86_64_rip_relative_i32",
            "memory",
        ),
        (
            General::Absolute,
            vec![0x07],
            0x07,
            "x86_64_absolute_u64",
            "eax",
        ),
    ] {
        let probe = corpus::elf64(
            62,
            &general_code(form, 0),
            &[],
            vec![general_table(form, 0, 0)],
            false,
        );
        let start = corpus::ELF_BASE + probe.extra[0].0 as u64;
        let table = start.next_multiple_of(8);
        let (image, layout) = image(
            &scratch,
            &general_code(form, table),
            &[("switch", 0, 0x40)],
            vec![general_table(form, table, start)],
        )?;
        assert_eq!(layout.extra[0].0, probe.extra[0].0);
        let graph = analysis::analyze_function(&image, TEXT, LIMITS)?;
        assert_eq!(
            graph.status,
            AnalysisStatus::Complete,
            "{form:?}: {:?}",
            graph.warnings
        );
        let recorded = addresses(&graph);
        for offset in dispatch
            .iter()
            .chain(&[0x20, 0x25, 0x28, 0x2d, 0x30, 0x38, 0x3d])
        {
            assert!(recorded.contains(offset), "{form:?} lacks {offset:#x}");
        }
        let record = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == TEXT + jump)
            .unwrap();
        assert_eq!(
            record.successors[..],
            [TEXT + 0x20, TEXT + 0x28, TEXT + 0x38]
        );
        let evidence = record.jump_table.as_ref().expect("the table is recovered");
        assert_eq!(evidence.encoding, encoding, "{form:?}");
        assert_eq!(evidence.selector, selector);
        assert_eq!(evidence.table_address, table);
        assert_eq!(evidence.default_address, Some(TEXT + 0x30));
        assert_eq!(evidence.entries.len(), 3);
        assert_eq!(
            evidence.assumptions.len(),
            usize::from(form == General::MemorySelector)
        );
    }

    // When the compared memory may change before the reload, no guard
    // bounds the table. Where the symbol table declares the function's
    // extent, the rows are read while their destinations stay inside it, an
    // assumption the evidence states; for a function no symbol names the jump
    // stays unresolved and nothing behind it is followed.
    let form = General::MemoryChanged;
    let probe = corpus::elf64(
        62,
        &general_code(form, 0),
        &[],
        vec![general_table(form, 0, 0)],
        false,
    );
    let start = corpus::ELF_BASE + probe.extra[0].0 as u64;
    let table = start.next_multiple_of(8);
    for extent in [Some(0x40), None] {
        let symbol = extent.map(|size| ("switch", 0, size));
        let (image, _) = image(
            &scratch,
            &general_code(form, table),
            symbol.as_slice(),
            vec![general_table(form, table, start)],
        )?;
        let graph = analysis::analyze_function(&image, TEXT, LIMITS)?;
        let evidence = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find_map(|record| record.jump_table.as_ref());
        if extent.is_none() {
            assert_eq!(graph.status, AnalysisStatus::Partial);
            assert!(evidence.is_none());
            assert!(!addresses(&graph).contains(&0x20));
            continue;
        }
        assert_eq!(graph.status, AnalysisStatus::Complete);
        let evidence = evidence.expect("the table is read");
        assert_eq!(evidence.default_address, None);
        assert_eq!(evidence.entries.len(), 3);
        assert!(
            evidence.assumptions.iter().any(|assumption| {
                assumption.starts_with("no guard bounds the selector")
                    && assumption.contains("extent the ELF function table declares")
                    && assumption.contains("heuristic")
            }),
            "{:?}",
            evidence.assumptions
        );
        assert!(addresses(&graph).contains(&0x20));
    }
    Ok(())
}

/// Build `form`'s fixture with `patch` applied to its code, the table at
/// its natural alignment after the section start, and analyze it.
fn general_patched(
    scratch: &Scratch,
    form: General,
    patch: &[(usize, &[u8])],
) -> Result<(analysis::FunctionGraph, u64)> {
    let code = |table| {
        let mut code = general_code(form, table);
        for (offset, bytes) in patch {
            code[*offset..*offset + bytes.len()].copy_from_slice(bytes);
        }
        code
    };
    let probe = corpus::elf64(62, &code(0), &[], vec![general_table(form, 0, 0)], false);
    let start = corpus::ELF_BASE + probe.extra[0].0 as u64;
    let table = start.next_multiple_of(8);
    let (image, layout) = image(
        scratch,
        &code(table),
        &[("switch", 0, 0x40)],
        vec![general_table(form, table, start)],
    )?;
    assert_eq!(layout.extra[0].0, probe.extra[0].0);
    Ok((analysis::analyze_function(&image, TEXT, LIMITS)?, table))
}

fn jump_table_at(
    graph: &analysis::FunctionGraph,
    offset: u64,
) -> Option<&zword::jump_table::JumpTableEvidence> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .find(|record| record.address == TEXT + offset)
        .and_then(|record| record.jump_table.as_deref())
}

/// The table base of `BaseOutside` comes from the LEA at 0x00. Here case 0
/// clears it (`xor r12d, r12d`, 45 31 E4) and jumps back to the guard's
/// block (`jmp 0x07`, EB E2 at 0x23), so the second pass through the
/// dispatch reads rows at address 0, not the table. That path exists only
/// once the table's own destinations are followed: a recovery that read
/// the base from the graph without them must not keep the table.
#[test]
fn a_table_whose_base_a_case_overwrites_is_not_kept() -> Result<()> {
    let scratch = Scratch::new("general-dispatch-clobber");
    // Unpatched, the table is recovered (as in the test above).
    let (graph, table) = general_patched(&scratch, General::BaseOutside, &[])?;
    assert_eq!(
        jump_table_at(&graph, 0x17).map(|evidence| evidence.table_address),
        Some(table)
    );
    let (graph, _) = general_patched(
        &scratch,
        General::BaseOutside,
        &[(0x20, &[0x45, 0x31, 0xe4, 0xeb, 0xe2])],
    )?;
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .all(|record| record.jump_table.is_none()),
        "{:?}",
        jump_table_at(&graph, 0x17)
    );
    assert_eq!(graph.status, AnalysisStatus::Partial);
    assert!(!addresses(&graph).contains(&0x20));
    Ok(())
}

/// `cmp al, 2` (3C 02) bounds AL. `movzx ecx, al` (0F B6 C8) copies it and
/// `jmp [rcx*8+table]` (FF 24 CD disp32) dispatches through three
/// absolute rows. `movzx ecx, ah` (0F B6 CC: ModRM r/m 100 without REX is
/// AH, Intel SDM volume 2, table 2-2) copies bits 15:8 instead, which the
/// guard does not bound, so no table may be read for it.
#[test]
fn a_high_byte_register_is_not_the_guarded_selector() -> Result<()> {
    let scratch = Scratch::new("general-dispatch-high-byte");
    let code = |movzx: [u8; 3]| -> Vec<u8> {
        // mov eax, edi; cmp al, 2; ja 0x30; movzx ecx, ?; jmp [rcx*8+..]
        let mut bytes = vec![0x89, 0xf8, 0x3c, 0x02, 0x77, 0x2a];
        bytes.extend(movzx);
        bytes.extend([0xff, 0x24, 0xcd]);
        bytes
    };
    let run = |movzx: [u8; 3]| -> Result<analysis::FunctionGraph> {
        let mut prefix = code(movzx);
        // The absolute table address, as in the `Absolute` fixture.
        let probe = corpus::elf64(
            62,
            &general_code(General::Absolute, 0),
            &[],
            vec![general_table(General::Absolute, 0, 0)],
            false,
        );
        let start = corpus::ELF_BASE + probe.extra[0].0 as u64;
        let table = start.next_multiple_of(8);
        prefix.extend((table as u32).to_le_bytes());
        assert_eq!(prefix.len(), 0x10);
        let (graph, recorded) = general_patched(&scratch, General::Absolute, &[(0, &prefix)])?;
        assert_eq!(recorded, table);
        Ok(graph)
    };
    let low = run([0x0f, 0xb6, 0xc8])?;
    let evidence = jump_table_at(&low, 0x09).expect("AL is the bounded selector");
    assert_eq!(evidence.encoding, "x86_64_absolute_u64");
    assert_eq!(evidence.entries.len(), 3);
    let high = run([0x0f, 0xb6, 0xcc])?;
    assert!(jump_table_at(&high, 0x09).is_none());
    assert_eq!(high.status, AnalysisStatus::Partial);
    Ok(())
}
