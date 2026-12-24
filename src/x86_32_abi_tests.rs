use super::*;
use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence};

/// The flow name the graph analysis gives an instruction.
fn flow(instruction: &Instruction) -> &'static str {
    match instruction.flow_control() {
        FlowControl::Next => "next",
        FlowControl::Call => "call",
        FlowControl::IndirectCall => "indirect_call",
        FlowControl::Return => "return",
        FlowControl::UnconditionalBranch => "branch",
        FlowControl::IndirectBranch => "indirect_branch",
        FlowControl::ConditionalBranch => "conditional_branch",
        _ => "interrupt",
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// One block of 32-bit code at `start`, decoded instruction by instruction.
pub(crate) fn block(start: u64, code: &[u8], successors: &[u64]) -> Block {
    let mut decoder = Decoder::with_ip(32, code, start, DecoderOptions::NONE);
    let mut instructions = Vec::new();
    while decoder.can_decode() {
        let position = decoder.position();
        let instruction = decoder.decode();
        assert!(
            !instruction.is_invalid(),
            "invalid code at 0x{:x}",
            instruction.ip()
        );
        let bytes = &code[position..position + instruction.len()];
        let mut targets = Vec::new();
        if matches!(
            instruction.flow_control(),
            FlowControl::Call | FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch
        ) && instruction.op0_kind() == OpKind::NearBranch32
        {
            targets.push(instruction.near_branch_target());
        }
        instructions.push(InstructionRecord {
            address: instruction.ip(),
            size: instruction.len() as u32,
            bytes: crate::analysis::RecordBytes::from_hex(&hex(bytes)).unwrap(),
            text: instruction.to_string(),
            flow: flow(&instruction).into(),
            successors: targets.into(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        });
    }
    Block {
        start,
        instructions,
        successors: successors.into(),
    }
}

/// A complete PE i386 graph of `blocks`, entered at the first.
pub(crate) fn graph(blocks: Vec<Block>) -> FunctionGraph {
    let instruction_count = blocks.iter().map(|block| block.instructions.len()).sum();
    FunctionGraph {
        schema_version: 1,
        stage: "reachable_disassembly".to_owned(),
        format: "pe".to_owned(),
        architecture: "i386".to_owned(),
        arm_mode: None,
        entry: blocks[0].start,
        limits: Limits {
            max_instructions: 512,
            max_blocks: 64,
        },
        status: AnalysisStatus::Complete,
        boundary_confidence: BoundaryConfidence::Verified,
        instruction_count,
        blocks,
        exception_cleanup: None,
        call_targets: Vec::new(),
        warnings: Vec::new(),
    }
}

fn summary_of(graph: &FunctionGraph, nested: &[(u64, CalleeStack)]) -> CalleeStack {
    summarize_graph(graph, &|_| false, &|_| None, &mut |address| {
        nested
            .iter()
            .find(|(known, _)| *known == address)
            .map(|(_, summary)| summary.clone())
            .unwrap_or_else(|| CalleeStack {
                pops: Err("depth".to_owned()),
                ..CalleeStack::default()
            })
    })
}

fn pops(bytes: u16) -> CalleeStack {
    CalleeStack {
        pops: Ok(bytes),
        ..CalleeStack::default()
    }
}

#[test]
fn a_frame_pointer_callee_pops_what_its_return_says() {
    // push ebp; mov ebp, esp; mov eax, [ebp+8]; add eax, [ebp+0Ch];
    // pop ebp; ret 8
    let callee = graph(vec![block(
        0x401000,
        &[
            0x55, 0x8b, 0xec, 0x8b, 0x45, 0x08, 0x03, 0x45, 0x0c, 0x5d, 0xc2, 0x08, 0x00,
        ],
        &[],
    )]);
    let summary = summary_of(&callee, &[]);
    assert_eq!(summary.pops, Ok(8));
    assert_eq!(summary.stack_read, 8);
    assert!(!summary.ecx && !summary.edx && summary.other.is_none() && !summary.escapes);
    // The words round-trip through the graph warning.
    assert_eq!(CalleeStack::parse(&summary.words()), Some(summary));
}

#[test]
fn ecx_and_edx_read_at_entry_are_register_arguments() {
    // mov eax, [ecx+4]; ret 4
    let thiscall = graph(vec![block(
        0x401000,
        &[0x8b, 0x41, 0x04, 0xc2, 0x04, 0x00],
        &[],
    )]);
    let summary = summary_of(&thiscall, &[]);
    assert_eq!(summary.pops, Ok(4));
    assert!(summary.ecx && !summary.edx);
    // lea eax, [ecx+edx]; ret
    let fastcall = graph(vec![block(0x401000, &[0x8d, 0x04, 0x11, 0xc3], &[])]);
    let summary = summary_of(&fastcall, &[]);
    assert_eq!(summary.pops, Ok(0));
    assert!(summary.ecx && summary.edx);
    // push ecx (room for a local); mov eax, [esp+8]; mov [esp], eax;
    // pop eax; ret: ECX's value is never used.
    let local = graph(vec![block(
        0x401000,
        &[0x51, 0x8b, 0x44, 0x24, 0x08, 0x89, 0x04, 0x24, 0x58, 0xc3],
        &[],
    )]);
    let summary = summary_of(&local, &[]);
    assert_eq!(summary.pops, Ok(0));
    assert!(!summary.ecx);
    assert_eq!(summary.stack_read, 4);
    // xor ecx, ecx; mov eax, esi; ret: ESI is read at entry.
    let custom = graph(vec![block(0x401000, &[0x33, 0xc9, 0x8b, 0xc6, 0xc3], &[])]);
    let summary = summary_of(&custom, &[]);
    assert!(!summary.ecx);
    assert_eq!(summary.other, Some("esi"));
}

#[test]
fn an_unbalanced_or_unknown_stack_leaves_the_pops_unknown() {
    // sub esp, 4; ret
    let unbalanced = graph(vec![block(0x401000, &[0x83, 0xec, 0x04, 0xc3], &[])]);
    assert_eq!(
        summary_of(&unbalanced, &[]).pops,
        Err("unbalanced".to_owned())
    );
    // push 2; push 1; call 0x402000; ret: the nested callee decides.
    let code = [0x6a, 0x02, 0x6a, 0x01, 0xe8, 0xf7, 0x0f, 0x00, 0x00, 0xc3];
    let caller = graph(vec![block(0x401000, &code, &[])]);
    assert_eq!(
        caller.blocks[0].instructions[2].text, "call 00402000h",
        "the fixture calls 0x402000"
    );
    assert_eq!(summary_of(&caller, &[(0x402000, pops(8))]).pops, Ok(0));
    assert_eq!(
        summary_of(&caller, &[(0x402000, pops(0))]).pops,
        Err("unbalanced".to_owned())
    );
    assert_eq!(
        summary_of(&caller, &[]).pops,
        Err("depth-unknown".to_owned())
    );
    // A frame pointer restores the stack whatever the nested call did:
    // push ebp; mov ebp, esp; push 1; call 0x402000; mov esp, ebp;
    // pop ebp; ret 4
    let code = [
        0x55, 0x8b, 0xec, 0x6a, 0x01, 0xe8, 0xf6, 0x0f, 0x00, 0x00, 0x8b, 0xe5, 0x5d, 0xc2, 0x04,
        0x00,
    ];
    let framed = graph(vec![block(0x401000, &code, &[])]);
    assert_eq!(summary_of(&framed, &[]).pops, Ok(4));
    // Returns that disagree.
    // test ecx, ecx; jz L; ret 4; L: ret 8
    let mixed = graph(vec![
        block(0x401000, &[0x85, 0xc9, 0x74, 0x03], &[0x401004, 0x401007]),
        block(0x401004, &[0xc2, 0x04, 0x00], &[]),
        block(0x401007, &[0xc2, 0x08, 0x00], &[]),
    ]);
    assert_eq!(
        summary_of(&mixed, &[]).pops,
        Err("mixed-returns".to_owned())
    );
}

fn retry(graph: &FunctionGraph, nested: &[(u64, CalleeStack)]) -> Option<u16> {
    retry_summary(AnalysisProfile::I386CallerCleanup, graph, nested).inferred_pops
}

fn retry_summary(
    profile: AnalysisProfile,
    graph: &FunctionGraph,
    nested: &[(u64, CalleeStack)],
) -> CalleeStack {
    summarize_with_returns(
        profile,
        graph,
        &|_| false,
        &|_| None,
        &mut |target| {
            nested
                .iter()
                .find(|(address, _)| *address == target)
                .map(|(_, summary)| summary.clone())
                .unwrap_or_else(|| CalleeStack {
                    pops: Err("depth".to_owned()),
                    ..CalleeStack::default()
                })
        },
        &|_| false,
    )
}

#[test]
fn conditional_cleanup_stays_separate_from_proven_depth_and_propagates() {
    // mov eax,[esp+4]; call eax; ret 4
    let mut inner = graph(vec![block(
        0x402000,
        &[0x8b, 0x44, 0x24, 4, 0xff, 0xd0, 0xc2, 4, 0],
        &[],
    )]);
    inner.status = AnalysisStatus::Partial;
    inner
        .warnings
        .push("unresolved indirect call at 0x402004".into());
    let mut callee = summary_of(&inner, &[]);
    assert_eq!(callee.words(), ["unknown=depth-unknown", "args=4"]);
    callee.inferred_pops = retry(&inner, &[]);
    assert_eq!(callee.inferred_pops, Some(4));
    assert_eq!(CalleeStack::parse(&callee.words()), Some(callee.clone()));
    assert!(CalleeStack::parse(&["ret=4".into(), "unproven=4".into()]).is_none());

    // push 42; call 0x402000; ret 8. Only a conditional pop balances it.
    let outer = graph(vec![block(
        0x401000,
        &[0x6a, 42, 0xe8, 0xf9, 0x0f, 0, 0, 0xc2, 8, 0],
        &[],
    )]);
    let known = [(0x402000, callee)];
    let summary = summary_of(&outer, &known);
    assert_eq!(summary.pops, Err("depth-unknown".into()));
    assert_eq!(retry(&outer, &known), Some(8));
    assert_eq!(retry(&outer, &[]), None); // no evidence for the pushed word
    // A real frame restore already proves the position of the return slot.
    let frame = graph(vec![block(
        0x401000,
        &[0x55, 0x8b, 0xec, 0xff, 0xd2, 0xc9, 0xc2, 4, 0],
        &[],
    )]);
    let proven = summary_of(&frame, &[]);
    assert_eq!((proven.pops, proven.inferred_pops), (Ok(4), None));

    inner.warnings.push("block limit reached".into());
    assert_eq!(retry(&inner, &[]), None);
}

#[test]
fn an_unresolved_call_cannot_explain_away_a_bad_frame_or_a_tail_jump() {
    let bodies: &[&[u8]] = &[
        &[0x50, 0xff, 0xd2, 0xc2, 4, 0],             // push before call edx
        &[0xff, 0xd2, 0x50, 0xc2, 4, 0],             // push after it
        &[0xff, 0xd2, 0xff, 0x34, 0x24, 0xc2, 4, 0], // push [esp]
        &[0xff, 0xd2, 0x89, 0x04, 0x24, 0xc2, 4, 0], // overwrite [esp]
        // push ebp; mov ebp,esp; call edx; mov [ebp+4],eax; pop ebp; ret 4
        &[
            0x55, 0x8b, 0xec, 0xff, 0xd2, 0x89, 0x45, 4, 0x5d, 0xc2, 4, 0,
        ],
        &[0x60, 0xff, 0xd2, 0x61, 0xc3], // pushad; call edx; popad; ret
        // POPAD restores EBP, concealing a write to the return slot.
        &[
            0x55, 0x8b, 0xec, 0x60, 0xff, 0xd2, 0x61, 0x89, 0x45, 4, 0x5d, 0xc3,
        ],
        &[0xc8, 0, 0, 1, 0xff, 0xd2, 0xc9, 0xc3], // enter 0,1; call edx; leave
        &[0xff, 0xd2, 0x58, 0x50, 0xc3],          // pop the return address, push it back
        &[0xff, 0xd2, 0x83, 0xc4, 4, 0xc3],       // add esp,4
        &[0x8b, 0xe0, 0xff, 0xd2, 0xc3],          // mov esp,eax before
        &[0xff, 0xd2, 0x8b, 0xe0, 0xc3],          // mov esp,eax after
        &[0xff, 0xd2, 0x2b, 0xe0, 0xc3],          // sub esp,eax (alloca)
        &[0xff, 0xd2, 0x5c, 0xc3],                // pop esp
        &[0x55, 0x8b, 0xec, 0x66, 0xc9, 0xff, 0xd2, 0xc3], // leavew
        &[0x66, 0xc8, 0, 0, 0, 0x5d, 0xff, 0xd2, 0xc3], // enterw; pop ebp
        &[0xff, 0xd2, 0xc2, 2, 0],                // fractional word
        &[0xff, 0xd2, 0xc2, 4, 1],                // over the argument cap
        &[0xff, 0xd2, 0xcb],                      // far return
        &[0xff, 0xd2, 0xff, 0xe0],                // jmp eax
        &[0xff, 0xd2, 0xe9, 0xf9, 0x0f, 0, 0],    // jmp 0x402000
    ];
    for code in bodies {
        let body = graph(vec![block(0x401000, code, &[])]);
        assert_eq!(retry(&body, &[(0x402000, pops(4))]), None, "{code:02x?}");
    }
    // Even a tail import with a known cleanup supplies no return here.
    let tail = graph(vec![block(
        0x401000,
        &[0xff, 0xd2, 0xff, 0x25, 0, 0x20, 0x40, 0],
        &[],
    )]);
    assert_eq!(
        infer_return_pops(
            AnalysisProfile::I386CallerCleanup,
            &tail,
            &|_| true,
            &|_| Some(4),
            &mut |_| unreachable!()
        ),
        None
    );
}

#[test]
fn the_retry_needs_compatible_returns_and_balanced_paths_at_joins() {
    // call edx; jz L; ret; L: ret 4
    let mixed = graph(vec![
        block(0x401000, &[0xff, 0xd2, 0x74, 1], &[0x401004, 0x401005]),
        block(0x401004, &[0xc3], &[]),
        block(0x401005, &[0xc2, 4, 0], &[]),
    ]);
    assert_eq!(retry(&mixed, &[]), None);
    // The unknown ESP must not mask conflicting non-zero immediates.
    let mixed = graph(vec![
        block(0x401000, &[0xff, 0xd2, 0x74, 3], &[0x401004, 0x401007]),
        block(0x401004, &[0xc2, 4, 0], &[]),
        block(0x401007, &[0xc2, 8, 0], &[]),
    ]);
    assert_eq!(retry(&mixed, &[]), None);
    // One path calls edx. The other reaches the same ret 4 with either
    // the original ESP or a pushed word still in the way.
    for (op, expected) in [(0x90, Some(4)), (0x50, None)] {
        let joined = graph(vec![
            block(0x401000, &[0x74, 4], &[0x401002, 0x401006]),
            block(0x401002, &[0xff, 0xd2, 0xeb, 1], &[0x401007]),
            block(0x401006, &[op], &[0x401007]),
            block(0x401007, &[0xc2, 4, 0], &[]),
        ]);
        assert_eq!(retry(&joined, &[]), expected);
    }
}

#[test]
fn a_frame_restore_on_one_path_cannot_balance_the_other_path() {
    // The first arm restores ESP via EBP. The other has no frame, and
    // either returns normally after the unresolved call or leaves a push.
    for (last, expected) in [(0x90, Some(4)), (0x50, None)] {
        let callee = graph(vec![
            block(0x401000, &[0x74, 8], &[0x401002, 0x40100a]),
            block(
                0x401002,
                &[0x55, 0x8b, 0xec, 0xff, 0xd2, 0xc9, 0xeb, 3],
                &[0x40100d],
            ),
            block(0x40100a, &[0xff, 0xd2, last], &[0x40100d]),
            block(0x40100d, &[0xc2, 4, 0], &[]),
        ]);
        let summary = retry_summary(AnalysisProfile::I386CallerCleanup, &callee, &[]);
        assert_eq!(summary.pops, Err("depth-unknown".into()));
        assert_eq!(summary.inferred_pops, expected);
    }
}

#[test]
fn a_cycle_through_the_summary_cache_stops_at_the_unexamined_call() {
    use crate::sweep::pe32_fixture::Pe32;
    let mut bytes = Pe32::new().finish(false);
    // A: test ecx,ecx; jz done; call B; done: ret
    // B: call A; ret. At depth zero the inner A cannot inspect B.
    bytes[0x400..0x40a].copy_from_slice(&[0x85, 0xc9, 0x74, 5, 0xe8, 7, 0, 0, 0, 0xc3]);
    bytes[0x410..0x416].copy_from_slice(&[0xe8, 0xeb, 0xff, 0xff, 0xff, 0xc3]);
    let image =
        Image::open_snapshot_bytes(std::path::Path::new("cycle.dll"), bytes.into()).unwrap();
    let read = |profile| summarize(&image, 0x401000, NESTED_DEPTH, profile);
    let old = read(AnalysisProfile::I386Returns);
    assert_eq!(old.inferred_pops, Some(0));
    let current = read(AnalysisProfile::I386CallerCleanup);
    assert_eq!(current.pops, Err("depth-unknown".into()));
    assert_eq!(current.inferred_pops, None);
    assert_eq!(read(AnalysisProfile::I386CallerCleanup), current);
    assert_eq!(read(AnalysisProfile::I386Returns), old);
}

#[test]
fn known_bad_or_nonreturning_inner_calls_do_not_supply_a_return_path() {
    // call 0x402000; ret 4. A syntactic fallthrough alone is insufficient.
    let body = graph(vec![block(
        0x401000,
        &[0xe8, 0xfb, 0x0f, 0, 0, 0xc2, 4, 0],
        &[],
    )]);
    assert_eq!(
        retry_summary(AnalysisProfile::I386Returns, &body, &[]).inferred_pops,
        Some(4)
    );
    assert_eq!(retry(&body, &[]), None); // nested depth limit
    for reason in [
        "no-return",
        "unbalanced",
        "mixed-returns",
        "depth-unknown",
        "tail",
    ] {
        let bad = CalleeStack {
            pops: Err(reason.into()),
            ..CalleeStack::default()
        };
        assert_eq!(retry(&body, &[(0x402000, bad)]), None, "{reason}");
    }
    let probe = CalleeStack {
        probe: true,
        ..pops(0)
    };
    assert_eq!(retry(&body, &[(0x402000, probe)]), None);
    let import = graph(vec![block(
        0x401000,
        &[0xff, 0x15, 0, 0x20, 0x40, 0, 0xc3],
        &[],
    )]);
    assert_eq!(
        infer_return_pops(
            AnalysisProfile::I386CallerCleanup,
            &import,
            &|_| true,
            &|_| None,
            &mut |_| unreachable!()
        ),
        None
    );
}

#[test]
fn the_stack_probe_is_recognised_byte_for_byte() {
    assert!(is_stack_probe(&PROBE));
    let mut bnd = PROBE[..22].to_vec();
    bnd.extend_from_slice(&[0xf2, 0x72, 0x0b]);
    bnd.extend_from_slice(&PROBE[24..33]);
    bnd.extend_from_slice(&[0xf2, 0xc3]);
    bnd.extend_from_slice(&PROBE[34..]);
    assert!(is_stack_probe(&bnd));
    let mut changed = PROBE;
    changed[3] = 0x08; // lea ecx, [esp+8]
    assert!(!is_stack_probe(&changed));
}

fn import(library: &str, name: &str) -> PeImportTarget {
    use crate::pe_metadata::{PeImportTable, PeString};
    let string = |text: &str| PeString {
        text: text.to_owned(),
        file_offset: 0,
    };
    PeImportTarget {
        slot_address: 0x402000,
        iat_file_offset: 0,
        descriptor_file_offset: 0,
        lookup_file_offset: 0,
        library: string(library),
        name: Some(string(name)),
        ordinal: None,
        table: PeImportTable::Ordinary,
    }
}

#[test]
fn a_nonreturning_import_thunk_cannot_balance_the_retry() {
    // jmp dword ptr [0x402000]
    let thunk = graph(vec![block(0x403000, &[0xff, 0x25, 0, 0x20, 0x40, 0], &[])]);
    // call edx; push 0; call 0x403000; ret 4
    let body = graph(vec![block(
        0x401000,
        &[0xff, 0xd2, 0x6a, 0, 0xe8, 0xf7, 0x1f, 0, 0, 0xc2, 4, 0],
        &[],
    )]);
    for name in ["ExitProcess", "_ExitProcess@4", "FreeLibraryAndExitThread"] {
        let target = import("KERNEL32.dll", name);
        let bytes = import_evidence(&target).unwrap().pops;
        let summary = summarize_with_returns(
            AnalysisProfile::I386CallerCleanup,
            &thunk,
            &|_| true,
            &|_| Some(bytes),
            &mut |_| unreachable!(),
            &|_| noreturn_import(&target),
        );
        assert!(summary.noreturn_import, "{name}");
        assert_eq!(summary.pops, Ok(bytes)); // original evidence is unchanged
        assert_eq!(retry(&body, &[(0x403000, summary)]), None, "{name}");
    }
    assert!(!noreturn_import(&import("KERNEL32.dll", "CloseHandle")));
    assert_eq!(retry(&body, &[(0x403000, pops(4))]), Some(4));
}

#[test]
fn a_direct_import_call_that_never_returns_vetoes_an_otherwise_balanced_retry() {
    // call edx; push 0; call [0x402000]; ret 4
    let body = graph(vec![block(
        0x401000,
        &[
            0xff, 0xd2, 0x6a, 0, 0xff, 0x15, 0, 0x20, 0x40, 0, 0xc2, 4, 0,
        ],
        &[],
    )]);
    for (name, expected) in [("ExitProcess", None), ("CloseHandle", Some(4))] {
        let target = import("KERNEL32.dll", name);
        let summary = summarize_with_returns(
            AnalysisProfile::I386CallerCleanup,
            &body,
            &|slot| slot == 0x402000,
            &|_| Some(import_evidence(&target).unwrap().pops),
            &mut |_| unreachable!(),
            &|slot| slot == 0x402000 && noreturn_import(&target),
        );
        assert_eq!(summary.pops, Err("depth-unknown".into()));
        assert_eq!(summary.inferred_pops, expected, "{name}");
    }
}

#[test]
fn imports_take_their_convention_from_decoration_or_prototype() {
    let evidence = |library: &str, name: &str| import_evidence(&import(library, name));
    let decorated = evidence("thing.dll", "_Frobnicate@12").unwrap();
    assert_eq!(
        (
            decorated.kind,
            decorated.pops,
            decorated.words,
            decorated.basis
        ),
        (I386Kind::Stdcall, 12, Some(3), I386Basis::Decoration)
    );
    let fast = evidence("thing.dll", "@Twiddle@8").unwrap();
    assert_eq!((fast.kind, fast.pops), (I386Kind::Fastcall, 0));
    assert!(evidence("thing.dll", "@Twiddle@16").is_err());
    let create = evidence("KERNEL32.dll", "CreateFileW").unwrap();
    assert_eq!(
        (create.kind, create.pops, create.words, create.basis),
        (I386Kind::Stdcall, 28, Some(7), I386Basis::ImportPrototype)
    );
    let memset = evidence("msvcrt.dll", "memset").unwrap();
    assert_eq!(
        (memset.kind, memset.pops, memset.words),
        (I386Kind::Cdecl, 0, Some(3))
    );
    let printf = evidence("USER32.dll", "wsprintfW").unwrap();
    assert_eq!(
        (printf.kind, printf.pops, printf.words),
        (I386Kind::Cdecl, 0, None)
    );
    assert!(evidence("thing.dll", "NoSuchFunctionAnywhere").is_err());
}

fn effects_of(blocks: &[IrBlock], address: u64) -> Vec<Effect> {
    blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .find(|instruction| instruction.address == address)
        .map(|instruction| instruction.effects.clone())
        .unwrap()
}

fn warn(graph: &mut FunctionGraph, target: u64, summary: &CalleeStack) {
    let mut summaries = BTreeMap::new();
    summaries.insert(target, summary.words());
    graph.warnings.extend(crate::callee_effects::warnings(
        CALLEE_STACK_WARNING_PREFIX,
        &summaries,
    ));
}

#[test]
fn a_conditional_pop_recovers_the_argument_but_keeps_the_call_site_partial() {
    use crate::decompile::DecompilationStatus;
    use crate::decompile::confidence::Confidence;
    use crate::decompile::pipeline::{Context, run};

    let check =
        |code: &[u8], bytes: u16, address: u64, count: Option<u8>| {
            let mut caller = graph(vec![block(0x401000, code, &[])]);
            warn(
                &mut caller,
                0x402000,
                &CalleeStack {
                    pops: Err("depth-unknown".into()),
                    inferred_pops: Some(bytes),
                    stack_read: 8, // no reliable argument count for a plain ret
                    ..CalleeStack::default()
                },
            );
            let output = run(&caller, &Context::current());
            let text = output.decompilation.text();
            assert!(text.contains("callee ret, depth unproven"), "{text}");
            assert_eq!(
                output.decompilation.status,
                DecompilationStatus::Partial,
                "{text}"
            );
            assert!(
                output.decompilation.unknowns.iter().any(
                    |gap| gap.address == Some(address) && gap.reason.contains("depth unproven")
                ),
                "{:?}",
                output.decompilation.unknowns
            );
            let effects = effects_of(&output.ir.blocks, address);
            let Effect::AbiCall {
                convention: CallConvention::I386(call),
                ..
            } = effects[0]
            else {
                panic!("unexpected effects: {effects:?}");
            };
            assert_eq!(
                (call.basis, call.callee_pops, call.stack_words),
                (I386Basis::CalleeReturns, bytes, count)
            );
            if bytes != 0 {
                assert_eq!(effects[1], stack_pop(bytes));
            }
            if count == Some(1) {
                assert!(text.contains("sub_402000(1)"), "{text}");
                let emitted = output.emitted.unwrap();
                assert_eq!(
                    emitted.calls.calls[0].args[0].confidence,
                    Confidence::Medium
                );
            }
        };
    // push 1; call f; ret
    check(
        &[0x6a, 1, 0xe8, 0xf9, 0x0f, 0, 0, 0xc3],
        4,
        0x401002,
        Some(1),
    );
    // Stored v187 evidence still uses the conditional basis even with
    // cleanup. New callers without cleanup retain the same unknown count.
    check(
        &[0x6a, 1, 0xe8, 0xf9, 0x0f, 0, 0, 0x83, 0xc4, 4, 0xc3],
        0,
        0x401002,
        Some(1),
    );
    check(&[0xe8, 0xfb, 0x0f, 0, 0, 0xc3], 0, 0x401000, None);
}

#[test]
fn plain_cdecl_caller_cleanup_keeps_its_own_basis_and_complete_text() {
    use crate::decompile::DecompilationStatus;
    use crate::decompile::pipeline::{Context, run};

    // mov eax,[esp+4]; call eax; ret. No register arguments at entry.
    let body = graph(vec![block(
        0x402000,
        &[0x8b, 0x44, 0x24, 4, 0xff, 0xd0, 0xc3],
        &[],
    )]);
    let summary = retry_summary(AnalysisProfile::I386CallerCleanup, &body, &[]);
    assert_eq!(summary.inferred_pops, Some(0));
    assert_eq!(CalleeStack::parse(&summary.words()), Some(summary.clone()));
    let decompile = |code: &[u8], callee: &CalleeStack| {
        let mut caller = graph(vec![block(0x401000, code, &[])]);
        warn(&mut caller, 0x402000, callee);
        run(&caller, &Context::current())
    };
    // push 1; call f; add esp,4; ret
    let code = [0x6a, 1, 0xe8, 0xf9, 0x0f, 0, 0, 0x83, 0xc4, 4, 0xc3];
    let before = decompile(&code, &summary_of(&body, &[]));
    let now = decompile(&code, &summary);
    let text = now.decompilation.text();
    assert_eq!(text, before.decompilation.text());
    assert!(text.contains("i386_cdecl 1 (caller cleanup 1)"), "{text}");
    assert!(text.contains("sub_402000(1)"), "{text}");
    assert_eq!(
        now.decompilation.status,
        DecompilationStatus::Complete,
        "{text}"
    );
    assert!(now.decompilation.unknowns.is_empty());
    assert!(matches!(
        effects_of(&now.ir.blocks, 0x401002).as_slice(),
        [Effect::AbiCall {
            convention: CallConvention::I386(I386Call {
                keeps: 0,
                narrow: 0,
                x87: None,
                x87_base: 0,
                floats: 0,
                basis: I386Basis::CallerCleanup,
                kind: I386Kind::Cdecl,
                callee_pops: 0,
                stack_words: Some(1),
            }),
            ..
        }]
    ));

    // Cleanup alone does not establish a convention that needs ECX or EDX.
    for reg in [0xd1, 0xd2] {
        let register_body = graph(vec![block(0x402000, &[0xff, reg, 0xc3], &[])]);
        let register = retry_summary(AnalysisProfile::I386CallerCleanup, &register_body, &[]);
        let run = decompile(&code, &register);
        assert!(
            run.decompilation
                .text()
                .contains("callee ret, depth unproven")
        );
        assert_eq!(run.decompilation.status, DecompilationStatus::Partial);
    }
    let bare = decompile(&[0xe8, 0xfb, 0x0f, 0, 0, 0xc3], &summary);
    assert!(
        bare.decompilation
            .text()
            .contains("callee ret, depth unproven")
    );
    assert_eq!(bare.decompilation.status, DecompilationStatus::Partial);
}

#[test]
fn a_caller_can_contradict_a_conditional_pop() {
    for code in [
        // No argument was pushed.
        &[0xe8, 0xfb, 0x0f, 0, 0, 0xc3][..],
        // A frame reset would hide the double cleanup.
        &[
            0x55, 0x8b, 0xec, 0x50, 0xe8, 0xf7, 0x0f, 0, 0, 0x83, 0xc4, 4, 0xc9, 0xc3,
        ],
    ] {
        let mut caller = graph(vec![block(0x401000, code, &[])]);
        let address = caller.blocks[0]
            .instructions
            .iter()
            .find(|insn| insn.flow == "call")
            .unwrap()
            .address;
        warn(
            &mut caller,
            0x402000,
            &CalleeStack {
                pops: Err("depth-unknown".into()),
                inferred_pops: Some(4),
                ..CalleeStack::default()
            },
        );
        let ir =
            crate::ir::lift_function_for_schema(&caller, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
        assert!(matches!(
            effects_of(&ir.blocks, address).as_slice(),
            [Effect::Call { .. }, Effect::Opaque { .. }]
        ));
    }
}

#[test]
fn calls_are_modeled_from_callee_evidence_and_checked_against_the_returns() {
    // push 2; push 1; call 0x402000; ret
    let code = [0x6a, 0x02, 0x6a, 0x01, 0xe8, 0xf7, 0x0f, 0x00, 0x00, 0xc3];
    let mut caller = graph(vec![block(0x401000, &code, &[])]);
    warn(&mut caller, 0x402000, &pops(8));
    let ir = crate::ir::lift_function_for_schema(&caller, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let effects = effects_of(&ir.blocks, 0x401004);
    let [
        Effect::AbiCall {
            convention: CallConvention::I386(call),
            ..
        },
        pop,
    ] = effects.as_slice()
    else {
        panic!("unexpected effects: {effects:?}");
    };
    assert_eq!(
        *call,
        I386Call {
            keeps: 0,
            narrow: 0,
            x87: None,
            x87_base: 0,
            floats: 0,
            kind: I386Kind::Stdcall,
            callee_pops: 8,
            stack_words: Some(2),
            basis: I386Basis::CalleeCode,
        }
    );
    assert_eq!(*pop, stack_pop(8));
    assert!(crate::callee_effects::kept_call(&effects).is_some());

    // The same caller with a callee that removes nothing returns with
    // the stack four bytes short: no call of it is modeled.
    let mut wrong = graph(vec![block(0x401000, &code, &[])]);
    warn(&mut wrong, 0x402000, &pops(0));
    let ir = crate::ir::lift_function_for_schema(&wrong, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let effects = effects_of(&ir.blocks, 0x401004);
    assert!(
        matches!(effects.as_slice(), [Effect::Call { .. }, Effect::Opaque { reason }]
            if reason.contains("does not find the stack pointer")),
        "{effects:?}"
    );

    // No evidence about the callee: the call keeps its opaque effect.
    let bare = graph(vec![block(0x401000, &code, &[])]);
    let ir = crate::ir::lift_function_for_schema(&bare, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    assert!(matches!(
        effects_of(&ir.blocks, 0x401004).as_slice(),
        [Effect::Call { .. }, Effect::Opaque { reason }] if reason.contains("no evidence")
    ));
    // Earlier schemas are unchanged.
    let ir = crate::ir::lift_function_for_schema(
        &caller,
        crate::ir::X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
    );
    assert!(matches!(
        effects_of(&ir.blocks, 0x401004).as_slice(),
        [Effect::Call { .. }, Effect::Opaque { reason }]
            if reason == "32-bit call stack and ABI effects are not modeled"
    ));
}

#[test]
fn an_indirect_call_the_caller_cleans_up_after_is_cdecl() {
    // push 1; call eax; add esp, 4; ret
    let code = [0x6a, 0x01, 0xff, 0xd0, 0x83, 0xc4, 0x04, 0xc3];
    let caller = graph(vec![block(0x401000, &code, &[])]);
    let ir = crate::ir::lift_function_for_schema(&caller, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let effects = effects_of(&ir.blocks, 0x401002);
    assert!(
        matches!(
            effects.as_slice(),
            [Effect::AbiCall {
                target: ControlTarget::Indirect { .. },
                convention: CallConvention::I386(I386Call {
                    keeps: 0,
                    narrow: 0,
                    x87: None,
                    x87_base: 0,
                    floats: 0,
                    kind: I386Kind::Cdecl,
                    callee_pops: 0,
                    stack_words: Some(1),
                    basis: I386Basis::CallerCleanup,
                }),
                ..
            }]
        ),
        "{effects:?}"
    );
    // Without the cleanup nothing says who removes the argument.
    let code = [0x6a, 0x01, 0xff, 0xd0, 0xc3];
    let caller = graph(vec![block(0x401000, &code, &[])]);
    let ir = crate::ir::lift_function_for_schema(&caller, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    assert!(matches!(
        effects_of(&ir.blocks, 0x401002).as_slice(),
        [Effect::Call { .. }, Effect::Opaque { reason }] if reason.contains("indirect call")
    ));
}

#[test]
fn the_header_names_each_convention_with_its_basis() {
    let call = |kind, basis| {
        Some(CallConvention::I386(I386Call {
            keeps: 0,
            narrow: 0,
            x87: None,
            x87_base: 0,
            floats: 0,
            kind,
            callee_pops: 0,
            stack_words: None,
            basis,
        }))
    };
    let text = header_conventions(
        [
            call(I386Kind::Stdcall, I386Basis::CalleeCode),
            call(I386Kind::Cdecl, I386Basis::CallerCleanup),
            call(I386Kind::Stdcall, I386Basis::ImportPrototype),
            call(I386Kind::Stdcall, I386Basis::CalleeCode),
        ]
        .into_iter(),
    );
    assert_eq!(
        text.as_deref(),
        Some("i386_stdcall 3 (callee ret 2, import prototype 1), i386_cdecl 1 (caller cleanup 1)")
    );
    assert_eq!(
        header_conventions([Some(CallConvention::MicrosoftX64)].into_iter()),
        None
    );
}

#[test]
fn a_modeled_caller_decompiles_with_its_arguments_and_a_known_stack() {
    use crate::decompile::pipeline::{Context, run};
    // push ebp; mov ebp, esp; push 2; push 1; call 0x402000 (stdcall);
    // push eax; call 0x402100 (cdecl); add esp, 4; pop ebp; ret
    let code = [
        0x55, 0x8b, 0xec, // push ebp; mov ebp, esp
        0x6a, 0x02, 0x6a, 0x01, // push 2; push 1
        0xe8, 0xf4, 0x0f, 0x00, 0x00, // call 0x402000
        0x50, // push eax
        0xe8, 0xee, 0x10, 0x00, 0x00, // call 0x402100
        0x83, 0xc4, 0x04, // add esp, 4
        0x5d, // pop ebp
        0xc3, // ret
    ];
    let mut caller = graph(vec![block(0x401000, &code, &[])]);
    assert_eq!(caller.blocks[0].instructions[4].text, "call 00402000h");
    assert_eq!(caller.blocks[0].instructions[6].text, "call 00402100h");
    warn(&mut caller, 0x402000, &pops(8));
    warn(
        &mut caller,
        0x402100,
        &CalleeStack {
            pops: Ok(0),
            stack_read: 4,
            ..CalleeStack::default()
        },
    );
    let output = run(&caller, &Context::current());
    // A caller with a direct call selects row 84, which models its calls
    // as row 79 does and also names PE32 import thunks (none here).
    assert_eq!(
        crate::decompile::profile::base_profile_id(output.profile.id),
        crate::decompile::profile::PE_I386_IMPORT_THUNKS_PROFILE
    );
    let text: Vec<&str> = output
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .collect();
    let text = text.join("\n");
    assert!(text.contains("v1 = sub_402000(1, 2);"), "{text}");
    assert!(text.contains("return sub_402100(v1);"), "{text}");
    assert!(!text.contains("unknown_esp"), "{text}");
    assert!(
        text.contains("i386_stdcall 1 (callee ret 1), i386_cdecl 1 (callee ret 1)"),
        "{text}"
    );
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete,
        "{text}\n{:?}",
        output.decompilation.unknowns
    );
}

/// The convention `own_convention` reads from one hand-built body.
fn own(code: &[u8]) -> I386Call {
    let graph = graph(vec![block(0x401000, code, &[])]);
    let ir = crate::ir::lift_function_for_schema(&graph, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    match own_convention(&ir) {
        CallConvention::I386(call) => call,
        other => panic!("unexpected convention: {other:?}"),
    }
}

/// The parameter names of a decompiled function's header line, in order.
fn parameter_names(header: &str) -> Vec<String> {
    let inside = header
        .split_once('(')
        .expect("a header has an argument list")
        .1
        .split_once(')')
        .expect("a header closes its argument list")
        .0;
    if inside.is_empty() {
        return Vec::new();
    }
    inside
        .split(", ")
        .map(|param| {
            param
                .rsplit(' ')
                .next()
                .expect("a parameter has a name")
                .to_owned()
        })
        .collect()
}

#[test]
fn entry_register_reads_pick_the_functions_own_convention() {
    // mov eax, [ecx+4]; add eax, edx; add eax, [esp+4]; ret 4:
    // both register arguments and one stack argument.
    let fastcall = own(&[
        0x8b, 0x41, 0x04, 0x03, 0xc2, 0x03, 0x44, 0x24, 0x04, 0xc2, 0x04, 0x00,
    ]);
    assert_eq!(
        (fastcall.kind, fastcall.callee_pops, fastcall.basis),
        (I386Kind::Fastcall, 4, I386Basis::OwnEntry)
    );
    // mov eax, [ecx+4]; add eax, [esp+4]; ret 4: ECX alone is `this`.
    let thiscall = own(&[0x8b, 0x41, 0x04, 0x03, 0x44, 0x24, 0x04, 0xc2, 0x04, 0x00]);
    assert_eq!(
        (thiscall.kind, thiscall.callee_pops, thiscall.basis),
        (I386Kind::Thiscall, 4, I386Basis::OwnEntry)
    );
    // mov eax, [esp+4]; add eax, [esp+8]; ret: no register argument.
    let cdecl = own(&[0x8b, 0x44, 0x24, 0x04, 0x03, 0x44, 0x24, 0x08, 0xc3]);
    assert_eq!(
        (cdecl.kind, cdecl.callee_pops, cdecl.basis),
        (I386Kind::Cdecl, 0, I386Basis::OwnReturns)
    );
    // The same body with `ret 8` is __stdcall.
    let stdcall = own(&[
        0x8b, 0x44, 0x24, 0x04, 0x03, 0x44, 0x24, 0x08, 0xc2, 0x08, 0x00,
    ]);
    assert_eq!(
        (stdcall.kind, stdcall.callee_pops, stdcall.basis),
        (I386Kind::Stdcall, 8, I386Basis::OwnReturns)
    );
    // mov eax, edx; ret: the second register argument without the first.
    let edx_only = own(&[0x8b, 0xc2, 0xc3]);
    assert_eq!(
        (edx_only.kind, edx_only.basis),
        (I386Kind::Fastcall, I386Basis::OwnEntry)
    );
}

#[test]
fn a_register_read_in_a_later_block_is_still_an_argument() {
    // cmp dword ptr [esp+4], 0; jz L1; mov eax, ecx; ret; L1: mov eax, edx; ret
    let body = graph(vec![
        block(
            0x401000,
            &[0x83, 0x7c, 0x24, 0x04, 0x00, 0x74, 0x03],
            &[0x401007, 0x40100a],
        ),
        block(0x401007, &[0x8b, 0xc1, 0xc3], &[]),
        block(0x40100a, &[0x8b, 0xc2, 0xc3], &[]),
    ]);
    let ir = crate::ir::lift_function_for_schema(&body, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let CallConvention::I386(call) = own_convention(&ir) else {
        panic!("a PE i386 function is summarised under the i386 convention");
    };
    assert_eq!(
        (call.kind, call.callee_pops, call.basis),
        (I386Kind::Fastcall, 0, I386Basis::OwnEntry)
    );
}

#[test]
fn a_byte_written_on_every_path_is_no_entry_value_where_paths_join() {
    // cmp dword ptr [esp+4], 0; je L; call 0x402000; jmp M;
    // L: mov cl, 1; M: movzx eax, cl; ret. The call clobbers ECX on one
    // path and the other writes CL: no path reads the entry byte.
    let body = graph(vec![
        block(
            0x401000,
            &[0x83, 0x7c, 0x24, 0x04, 0x00, 0x74, 0x07],
            &[0x401007, 0x40100e],
        ),
        block(
            0x401007,
            &[0xe8, 0xf4, 0x0f, 0x00, 0x00, 0xeb, 0x02],
            &[0x401010],
        ),
        block(0x40100e, &[0xb1, 0x01], &[0x401010]),
        block(0x401010, &[0x0f, 0xb6, 0xc1, 0xc3], &[]),
    ]);
    assert_eq!(body.blocks[1].instructions[0].text, "call 00402000h");
    let ir = crate::ir::lift_function_for_schema(&body, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let CallConvention::I386(call) = own_convention(&ir) else {
        panic!("a PE i386 function is summarised under the i386 convention");
    };
    assert_eq!(
        (call.kind, call.basis),
        (I386Kind::Cdecl, I386Basis::OwnReturns)
    );
}

#[test]
fn a_frame_pointer_the_body_does_not_set_does_not_veto_the_arguments() {
    // mov eax, [ecx+4]; call 0x402000; mov eax, [ebp-4]; ret: ECX is read
    // before the call, and EBP is the frame a prologue helper set.
    let code = [
        0x8b, 0x41, 0x04, // mov eax, [ecx+4]
        0xe8, 0xf8, 0x0f, 0x00, 0x00, // call 0x402000
        0x8b, 0x45, 0xfc, // mov eax, [ebp-4]
        0xc3, // ret
    ];
    let body = graph(vec![block(0x401000, &code, &[])]);
    assert_eq!(body.blocks[0].instructions[1].text, "call 00402000h");
    let ir = crate::ir::lift_function_for_schema(&body, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let CallConvention::I386(call) = own_convention(&ir) else {
        panic!("a PE i386 function is summarised under the i386 convention");
    };
    assert_eq!(
        (call.kind, call.basis),
        (I386Kind::Thiscall, I386Basis::OwnEntry)
    );
}

#[test]
fn an_entry_register_written_first_or_saved_for_a_local_is_no_argument() {
    // mov ecx, 5; mov eax, ecx; ret: the body writes ECX before reading it.
    assert_eq!(
        own(&[0xb9, 0x05, 0x00, 0x00, 0x00, 0x8b, 0xc1, 0xc3]).kind,
        I386Kind::Cdecl
    );
    // push ecx (room for a local); mov eax, [esp+8]; mov [esp], eax;
    // pop eax; ret: ECX's value is never used.
    assert_eq!(
        own(&[0x51, 0x8b, 0x44, 0x24, 0x08, 0x89, 0x04, 0x24, 0x58, 0xc3]).kind,
        I386Kind::Cdecl
    );
    // call 0x402000; mov eax, ecx; ret: the call clobbers the volatile ECX.
    let code = [0xe8, 0xfb, 0x0f, 0x00, 0x00, 0x8b, 0xc1, 0xc3];
    let caller = graph(vec![block(0x401000, &code, &[])]);
    assert_eq!(caller.blocks[0].instructions[0].text, "call 00402000h");
    let ir = crate::ir::lift_function_for_schema(&caller, crate::ir::I386_ABI_IR_SCHEMA_VERSION);
    let CallConvention::I386(call) = own_convention(&ir) else {
        panic!("a PE i386 function is summarised under the i386 convention");
    };
    assert_eq!(
        (call.kind, call.basis),
        (I386Kind::Cdecl, I386Basis::OwnReturns)
    );
}

#[test]
fn a_partial_write_leaves_a_wider_entry_read_an_argument() {
    // mov cl, 1; mov eax, ecx; ret: the high bytes are still the entry value.
    assert_eq!(
        own(&[0xb1, 0x01, 0x8b, 0xc1, 0xc3]).kind,
        I386Kind::Thiscall
    );
    // mov cl, 1; mov al, cl; ret: the read is the byte the body wrote.
    assert_eq!(own(&[0xb1, 0x01, 0x8a, 0xc1, 0xc3]).kind, I386Kind::Cdecl);
    // mov cx, 1; mov dl, ch; ret: the CH read is the half CX wrote.
    assert_eq!(
        own(&[0x66, 0xb9, 0x01, 0x00, 0x88, 0xea, 0xc3]).kind,
        I386Kind::Cdecl
    );
    // mov ch, 1; mov cl, 2; mov ax, cx; ret: both bytes of CX were written.
    assert_eq!(
        own(&[0xb5, 0x01, 0xb1, 0x02, 0x66, 0x89, 0xc8, 0xc3]).kind,
        I386Kind::Cdecl
    );
}

#[test]
fn an_unconventional_entry_register_keeps_the_returns_convention() {
    // mov eax, esi; ret 8: no 32-bit convention passes ESI, so the returns
    // decide rather than a guess.
    let other = own(&[0x8b, 0xc6, 0xc2, 0x08, 0x00]);
    assert_eq!(
        (other.kind, other.callee_pops, other.basis),
        (I386Kind::Stdcall, 8, I386Basis::OwnReturns)
    );
    // add eax, 1; ret: EAX too is read at entry, outside the conventions.
    let eax = own(&[0x83, 0xc0, 0x01, 0xc3]);
    assert_eq!(
        (eax.kind, eax.basis),
        (I386Kind::Cdecl, I386Basis::OwnReturns)
    );
    // mov eax, [ebp-4]; mov edx, esi; mov eax, ecx; ret: ESI is read after
    // EBP, so one recorded register is not enough to see the veto.
    let order = own(&[0x8b, 0x45, 0xfc, 0x8b, 0xd6, 0x8b, 0xc1, 0xc3]);
    assert_eq!(
        (order.kind, order.basis),
        (I386Kind::Cdecl, I386Basis::OwnReturns)
    );
}

#[test]
fn a_fastcall_function_decompiles_with_its_register_arguments() {
    use crate::decompile::pipeline::{Context, run};
    // mov eax, [ecx+4]; add eax, edx; add eax, [esp+4]; ret 4
    let code = [
        0x8b, 0x41, 0x04, 0x03, 0xc2, 0x03, 0x44, 0x24, 0x04, 0xc2, 0x04, 0x00,
    ];
    let output = run(
        &graph(vec![block(0x401000, &code, &[])]),
        &Context::current(),
    );
    assert_eq!(
        crate::decompile::profile::base_profile_id(output.profile.id),
        crate::decompile::profile::I386_ABI_PROFILE
    );
    let text = output
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let header = output
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .find(|text| text.contains("sub_401000("))
        .unwrap_or_else(|| panic!("no function header in the text:\n{text}"));
    assert_eq!(parameter_names(header), ["ecx", "edx", "stack_4"]);
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete,
        "{text}\n{:?}",
        output.decompilation.unknowns
    );
}

#[test]
fn thiscall_and_cdecl_functions_decompile_with_their_arguments() {
    use crate::decompile::pipeline::{Context, run};
    let decompile = |code: &[u8]| {
        let output = run(
            &graph(vec![block(0x401000, code, &[])]),
            &Context::current(),
        );
        let text = output
            .decompilation
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(
            output.decompilation.status,
            crate::decompile::DecompilationStatus::Complete,
            "{text}\n{:?}",
            output.decompilation.unknowns
        );
        let header = output
            .decompilation
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .find(|text| text.contains("sub_401000("))
            .unwrap_or_else(|| panic!("no function header in the text:\n{text}"))
            .to_owned();
        (header, text)
    };
    // mov eax, [ecx+4]; add eax, [esp+4]; ret 4: `this` and one stack word.
    let (header, text) = decompile(&[0x8b, 0x41, 0x04, 0x03, 0x44, 0x24, 0x04, 0xc2, 0x04, 0x00]);
    assert_eq!(parameter_names(&header), ["ecx", "stack_4"], "{text}");
    // mov eax, [esp+4]; add eax, [esp+8]; ret: two stack words, no register.
    let (header, text) = decompile(&[0x8b, 0x44, 0x24, 0x04, 0x03, 0x44, 0x24, 0x08, 0xc3]);
    assert_eq!(parameter_names(&header), ["stack_4", "stack_8"], "{text}");
    // mov eax, edx; ret: the second register argument, the first unused.
    let (header, text) = decompile(&[0x8b, 0xc2, 0xc3]);
    assert_eq!(parameter_names(&header), ["ecx", "edx"], "{text}");
}

/// One block at 0x401000 whose import slots from 0x402060 up are `imports`
/// of KERNEL32.dll.
pub(crate) fn importing_graph(code: &[u8], imports: &[&str]) -> FunctionGraph {
    let mut graph = graph(vec![block(0x401000, code, &[])]);
    let mut slots = crate::pe_metadata::PeImportIndex::new();
    for (index, name) in imports.iter().enumerate() {
        let slot = 0x402060 + 4 * index as u64;
        slots.insert(slot, import_target(slot, name));
    }
    attribute_import_slots(&mut graph, &slots);
    graph
}

/// An import slot of a PE32 index, named `name` in KERNEL32.dll.
fn import_target(slot: u64, name: &str) -> PeImportTarget {
    use crate::pe_metadata::{PeImportTable, PeString};
    PeImportTarget {
        slot_address: slot,
        iat_file_offset: 0x660,
        descriptor_file_offset: 0x600,
        lookup_file_offset: 0x640,
        library: PeString {
            text: "KERNEL32.dll".to_owned(),
            file_offset: 0x6b0,
        },
        name: Some(PeString {
            text: name.to_owned(),
            file_offset: 0x682,
        }),
        ordinal: None,
        table: PeImportTable::Ordinary,
    }
}

#[test]
fn a_stored_i386_import_annotation_is_witnessed_by_its_bytes() {
    // mov esi, [0x402060]; call esi; call [0x402064]; jmp [0x402064]
    let code = [
        0x8b, 0x35, 0x60, 0x20, 0x40, 0x00, 0xff, 0xd6, 0xff, 0x15, 0x64, 0x20, 0x40, 0x00, 0xff,
        0x25, 0x64, 0x20, 0x40, 0x00,
    ];
    let mut graph = graph(vec![block(0x401000, &code, &[])]);
    let mut imports = crate::pe_metadata::PeImportIndex::new();
    imports.insert(0x402060, import_target(0x402060, "CreateFileA"));
    imports.insert(0x402064, import_target(0x402064, "CloseHandle"));
    attribute_import_slots(&mut graph, &imports);
    let slots: Vec<Option<u64>> = graph.blocks[0]
        .instructions
        .iter()
        .map(|record| witnessed_import_slot(&graph.blocks, record))
        .collect();
    // The load itself is no transfer; the register call names the slot it
    // was loaded from, and the memory forms name their operand.
    assert_eq!(
        slots,
        [None, Some(0x402060), Some(0x402064), Some(0x402064)]
    );
    // An annotation the bytes do not show is refused: another slot, or a
    // load address that is not the load.
    let mut other = graph.clone();
    let record = &mut other.blocks[0].instructions[2];
    let annotation = record.pe_import.as_mut().unwrap();
    annotation.use_site.slot_address = 0x402060;
    annotation.target.slot_address = 0x402060;
    let record = other.blocks[0].instructions[2].clone();
    assert_eq!(witnessed_import_slot(&other.blocks, &record), None);
    let mut moved = graph.clone();
    let record = &mut moved.blocks[0].instructions[1];
    record.pe_import.as_mut().unwrap().use_site.load_address = 0x401008;
    let record = moved.blocks[0].instructions[1].clone();
    assert_eq!(witnessed_import_slot(&moved.blocks, &record), None);
}

/// A Delphi `try`/`finally` at 0x401000 (file offset 0x400), with the
/// finally body before the `ret` at `R` and the continuation `L` after it:
///
/// | address  | bytes                                                  |
/// |----------|--------------------------------------------------------|
/// | 0x401000 | `push eax` x3; `xor eax,eax; pop edx; pop ecx; pop ecx`|
/// | 0x40100b | `mov fs:[eax],edx`; `push L`                            |
/// | 0x401010 | the finally body: empty (`R` is `B`), or `nop`          |
/// | R        | `ret`, `jmp @HandleFinally`, `jmp B` (short or near)   |
/// | L        | `mov eax,1; ret 8`                                     |
fn try_finally_bytes(empty_body: bool) -> (Vec<u8>, u64) {
    use crate::sweep::pe32_fixture::Pe32;
    let continuation: u64 = if empty_body { 0x401018 } else { 0x40101c };
    let mut code = vec![
        0x50, 0x50, 0x50, 0x33, 0xc0, 0x5a, 0x59, 0x59, 0x64, 0x89, 0x10,
    ];
    code.push(0x68);
    code.extend((continuation as u32).to_le_bytes());
    if empty_body {
        // R = B = 0x401010; the second jump is short and lands on L.
        code.extend([0xc3, 0xe9, 0x2a, 0, 0, 0, 0xeb, 0xf8]);
    } else {
        // B = 0x401010 holds a nop; R = 0x401011; the second jump is near.
        code.extend([
            0x90, 0xc3, 0xe9, 0x29, 0, 0, 0, 0xe9, 0xf4, 0xff, 0xff, 0xff,
        ]);
    }
    code.extend([0xb8, 1, 0, 0, 0, 0xc2, 8, 0]);
    let mut bytes = Pe32::new().finish(false);
    bytes[0x400..0x400 + code.len()].copy_from_slice(&code);
    (bytes, continuation)
}

/// The same image with the linker version and the section names that mark
/// a Borland Delphi PE32 (`CODE`, `DATA`, `BSS`).
fn delphi_marked(mut bytes: Vec<u8>) -> Vec<u8> {
    bytes[0x9a] = 2;
    bytes[0x9b] = 25;
    for (index, name) in [&b"CODE\0\0\0\0"[..], b"BSS\0\0\0\0\0", b"DATA\0\0\0\0"]
        .into_iter()
        .enumerate()
    {
        let at = 0x178 + 40 * index;
        bytes[at..at + 8].copy_from_slice(name);
    }
    bytes
}

fn open_try_finally(bytes: Vec<u8>) -> Image {
    Image::open_snapshot_bytes(std::path::Path::new("try.exe"), bytes.into()).unwrap()
}

#[test]
fn a_delphi_try_finally_ret_continues_at_its_landing_pad() {
    for empty_body in [false, true] {
        let (bytes, continuation) = try_finally_bytes(empty_body);
        let ret = if empty_body { 0x401010 } else { 0x401011 };
        let image = open_try_finally(delphi_marked(bytes.clone()));
        let graph = crate::analysis::analyze_function(&image, 0x401000, SUMMARY_LIMITS).unwrap();
        let record = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == ret)
            .expect("the try/finally ret is decoded");
        assert_eq!(record.flow, "branch");
        assert_eq!(record.successors.as_slice(), [continuation]);
        // The code after L is in the graph and its `ret 8` is a return.
        let landing = graph
            .blocks
            .iter()
            .find(|block| block.start == continuation)
            .expect("the continuation is a block");
        assert_eq!(landing.instructions.last().unwrap().flow, "return");
        // The callee's `ret 8` is what the stack walk finds.
        let summary = summarize(
            &image,
            0x401000,
            NESTED_DEPTH,
            AnalysisProfile::I386CallerCleanup,
        );
        assert_eq!(summary.pops, Ok(8), "empty_body={empty_body}");
        // The same bytes without the Delphi marks: an ordinary return.
        let plain = open_try_finally(bytes);
        let graph = crate::analysis::analyze_function(&plain, 0x401000, SUMMARY_LIMITS).unwrap();
        let record = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == ret)
            .expect("the ret is decoded");
        assert_eq!(record.flow, "return");
        assert!(graph.blocks.iter().all(|block| block.start != continuation));
    }
}

/// The pushed address may lie past the second jump, when a jump there would
/// only go to it; one before that jump is not this shape.
#[test]
fn a_delphi_try_finally_continues_where_its_push_says() {
    for (pushed, follows) in [(0x40101du32, true), (0x401004, false)] {
        let (mut bytes, _) = try_finally_bytes(true);
        bytes[0x40c..0x410].copy_from_slice(&pushed.to_le_bytes());
        let image = open_try_finally(delphi_marked(bytes));
        let graph = crate::analysis::analyze_function(&image, 0x401000, SUMMARY_LIMITS).unwrap();
        let record = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == 0x401010)
            .expect("the ret is decoded");
        assert_eq!(record.flow, if follows { "branch" } else { "return" });
        if follows {
            assert_eq!(record.successors.as_slice(), [u64::from(pushed)]);
        }
    }
}

/// The words of a Delphi summary with its register inputs and counted cleanup parse back to it.
#[test]
fn delphi_summary_words_round_trip_with_registers_and_counted_cleanup() {
    let summary = CalleeStack {
        pops: Ok(4),
        ecx: true,
        edx: true,
        delphi: true,
        eax: true,
        counted: true,
        ..CalleeStack::default()
    };
    let words = summary.words();
    let expected = ["delphi", "eax", "edx", "ecx", "counted"].map(str::to_owned);
    assert!(expected.iter().all(|word| words.contains(word)));
    assert_eq!(CalleeStack::parse(&words), Some(summary));
}

/// The two-push clearing loop after `mov ecx, N` gives N turns of 8 bytes.
#[test]
fn clearing_loops_finds_the_two_push_form_with_its_count() {
    // mov ecx, 20h; push 0; push 0; dec ecx; jnz loop; ret
    let clearing = graph(vec![
        block(0x401000, &[0xb9, 0x20, 0x00, 0x00, 0x00], &[0x401005]),
        block(
            0x401005,
            &[0x6a, 0x00, 0x6a, 0x00, 0x49, 0x75, 0xf9],
            &[0x401005, 0x40100c],
        ),
        block(0x40100c, &[0xc3], &[]),
    ]);
    let loops = clearing_loops(&clearing);
    assert_eq!(loops.len(), 1);
    let found = &loops[&0x401005];
    assert_eq!((found.bytes, found.count), (8, 0x20));
}

/// The one-push clearing loop after `mov ecx, N` gives N turns of 4 bytes.
#[test]
fn clearing_loops_finds_the_one_push_form_with_its_count() {
    // mov ecx, 10h; push 0; dec ecx; jnz loop; ret
    let clearing = graph(vec![
        block(0x401000, &[0xb9, 0x10, 0x00, 0x00, 0x00], &[0x401005]),
        block(
            0x401005,
            &[0x6a, 0x00, 0x49, 0x75, 0xfb],
            &[0x401005, 0x40100a],
        ),
        block(0x40100a, &[0xc3], &[]),
    ]);
    let loops = clearing_loops(&clearing);
    assert_eq!(loops.len(), 1);
    let found = &loops[&0x401005];
    assert_eq!((found.bytes, found.count), (4, 0x10));
}

/// A routine that saves EDX, indexes its arguments with it and ends with a counted `lea esp` and jump pops EDX words.
#[test]
fn a_routine_that_pops_edx_words_is_counted_and_a_lea_with_another_scale_is_not() {
    // push edx; mov eax, [esp+edx*4+8]; pop eax; lea esp, [esp+edx*4]; jmp eax
    let counted = graph(vec![block(
        0x401000,
        &[
            0x52, 0x8b, 0x44, 0x94, 0x08, 0x58, 0x8d, 0x24, 0x94, 0xff, 0xe0,
        ],
        &[],
    )]);
    assert!(pops_counted_words(&counted));
    // The same with `lea esp, [esp+edx*2]`.
    let scaled = graph(vec![block(
        0x401000,
        &[
            0x52, 0x8b, 0x44, 0x94, 0x08, 0x58, 0x8d, 0x24, 0x54, 0xff, 0xe0,
        ],
        &[],
    )]);
    assert!(!pops_counted_words(&scaled));
}

/// A call followed by `pop ecx; pop ecx; pop ebp; ret` releases its frame, and a call followed by a move does not.
#[test]
fn releases_frame_follows_pops_past_ecx_and_edx_to_a_pop_or_ret() {
    // call $+5; pop ecx; pop ecx; pop ebp; ret
    let released = graph(vec![block(
        0x401000,
        &[0xe8, 0x00, 0x00, 0x00, 0x00, 0x59, 0x59, 0x5d, 0xc3],
        &[],
    )]);
    assert!(releases_frame(&released, &released.blocks[0], 0));
    // call $+5; pop ecx; mov eax, ebx
    let kept = graph(vec![block(
        0x401000,
        &[0xe8, 0x00, 0x00, 0x00, 0x00, 0x59, 0x8b, 0xc3],
        &[],
    )]);
    assert!(!releases_frame(&kept, &kept.blocks[0], 0));
}

/// Pending pushes count back to the previous call, leave out saved registers in the prologue and stop at a store to fs:[0].
#[test]
fn pending_pushes_count_back_to_the_call_and_stop_at_saves_and_fs_stores() {
    // call; push 1; push 2; call
    let calls = block(
        0x401000,
        &[
            0xe8, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x01, 0x6a, 0x02, 0xe8, 0x00, 0x00, 0x00, 0x00,
        ],
        &[],
    );
    assert_eq!(pending_pushes(&calls, 3, false), 8);
    // push ebp; mov ebp, esp; push ebx; push esi; push 1; call
    let prologue = block(
        0x401000,
        &[
            0x55, 0x8b, 0xec, 0x53, 0x56, 0x6a, 0x01, 0xe8, 0x00, 0x00, 0x00, 0x00,
        ],
        &[],
    );
    assert_eq!(pending_pushes(&prologue, 5, true), 4);
    assert_eq!(pending_pushes(&prologue, 5, false), 16);
    // push 9; mov fs:[0], esp; push 1; push 2; call
    let guarded = block(
        0x401000,
        &[
            0x6a, 0x09, 0x64, 0x89, 0x25, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x01, 0x6a, 0x02, 0xe8,
            0x00, 0x00, 0x00, 0x00,
        ],
        &[],
    );
    assert_eq!(pending_pushes(&guarded, 4, false), 8);
}

/// What is set up for the indirect call that ends `code`.
fn prepared(code: &[u8]) -> u8 {
    let block = block(0x1000, code, &[]);
    prepared_registers(&block, block.instructions.len() - 1).0
}

#[test]
fn a_method_call_takes_the_registers_set_up_for_it() {
    // mov edx, [ebp-8]; mov eax, [ebp-4]; mov ecx, [eax]; call [ecx+0x18]
    let method = [
        0x8b, 0x55, 0xf8, 0x8b, 0x45, 0xfc, 0x8b, 0x08, 0xff, 0x51, 0x18,
    ];
    assert_eq!(prepared(&method), 2);
    // xor ecx, ecx; mov edx, [ebp-8]; mov eax, [ebp-4]; mov ebx, [eax]; call [ebx+4]
    let three = [
        0x33, 0xc9, 0x8b, 0x55, 0xf8, 0x8b, 0x45, 0xfc, 0x8b, 0x18, 0xff, 0x53, 0x04,
    ];
    assert_eq!(prepared(&three), 3);
    // mov edx, [eax]; call [edx+4]: the object was loaded before the block.
    assert_eq!(prepared(&[0x8b, 0x10, 0xff, 0x52, 0x04]), 1);
}

#[test]
fn a_register_used_for_something_else_is_not_set_up() {
    // mov eax, [ebp-4]; mov [0x4ec000], eax; call [0x4f1c2c]
    let stored = [
        0x8b, 0x45, 0xfc, 0xa3, 0x00, 0xc0, 0x4e, 0x00, 0xff, 0x15, 0x2c, 0x1c, 0x4f, 0x00,
    ];
    assert_eq!(prepared(&stored), 0);
    // mov eax, [ebp-4]; push eax; call [0x4f1c2c]
    assert_eq!(
        prepared(&[0x8b, 0x45, 0xfc, 0x50, 0xff, 0x15, 0x2c, 0x1c, 0x4f, 0x00]),
        0
    );
    // mov eax, 1; call 0x2000; call [0x4f1c2c]: the first call took it.
    assert_eq!(
        prepared(&[
            0xb8, 1, 0, 0, 0, 0xe8, 0xf6, 0x0f, 0, 0, 0xff, 0x15, 0x2c, 0x1c, 0x4f, 0x00
        ]),
        0
    );
    // mov ecx, 1; mov eax, 1; call [0x4f1c2c]: without EDX, ECX is a leftover.
    assert_eq!(
        prepared(&[
            0xb9, 1, 0, 0, 0, 0xb8, 1, 0, 0, 0, 0xff, 0x15, 0x2c, 0x1c, 0x4f, 0x00
        ]),
        1
    );
}

#[test]
fn a_byte_argument_is_only_its_low_bits() {
    let summary = |code: &[u8], nested: &CalleeStack| {
        let graph = graph(vec![block(0x1000, code, &[])]);
        summarize_with_kept(&graph, true, &|_| false, &|_| None, &mut |_| nested.clone())
    };
    // mov [0x4ec000], dl; movzx eax, ax; ret
    let callee = summary(
        &[0x88, 0x15, 0x00, 0xc0, 0x4e, 0x00, 0x0f, 0xb7, 0xc0, 0xc3],
        &CalleeStack::default(),
    );
    assert!(callee.eax && callee.edx && !callee.ecx);
    assert_eq!(callee.narrow(), 0b0001_0100);
    let callee = CalleeStack {
        delphi: true,
        ..callee
    };
    let read = CalleeStack::parse(&callee.words()).expect("the words parse");
    assert_eq!(read.narrow(), callee.narrow());
    // mov dl, 1; mov ax, 2; call 0x2000; ret: neither register is an
    // argument of the caller.
    let caller = summary(
        &[0xb2, 1, 0x66, 0xb8, 2, 0, 0xe8, 0xf5, 0x0f, 0, 0, 0xc3],
        &read,
    );
    assert!(!caller.eax && !caller.edx);
    // mov dl, 1; call 0x2000; ret, to a callee that reads all of EDX.
    let whole = CalleeStack {
        delphi: true,
        edx: true,
        ..CalleeStack::default()
    };
    assert!(summary(&[0xb2, 1, 0xe8, 0xf9, 0x0f, 0, 0, 0xc3], &whole).edx);
}

#[test]
fn a_prologue_push_of_ecx_makes_room_for_a_local() {
    // push ebp; mov ebp, esp; push ecx; push ebx; call [0x4f1c2c]
    let room = [
        0x55, 0x8b, 0xec, 0x51, 0x53, 0xff, 0x15, 0x2c, 0x1c, 0x4f, 0x00,
    ];
    let code = block(0x1000, &room, &[]);
    assert_eq!(pending_pushes(&code, 4, true), 0);
    // push ebp; mov ebp, esp; xor ecx, ecx; push ecx; call [0x4f1c2c]
    let argument = [
        0x55, 0x8b, 0xec, 0x33, 0xc9, 0x51, 0xff, 0x15, 0x2c, 0x1c, 0x4f, 0x00,
    ];
    let code = block(0x1000, &argument, &[]);
    assert_eq!(pending_pushes(&code, 4, true), 4);
}

#[test]
fn a_word_pushed_for_a_later_call_is_not_the_earlier_ones() {
    // push 0; call [0x4f1c2c]; push eax; call 0x2000 (which removes 8); ret
    let code = [
        0x6a, 0x00, 0xff, 0x15, 0x2c, 0x1c, 0x4f, 0x00, 0x50, 0xe8, 0xf2, 0x0f, 0x00, 0x00, 0xc3,
    ];
    let graph = graph(vec![block(0x1000, &code, &[])]);
    let known = I386Call {
        kind: I386Kind::Register1,
        callee_pops: 8,
        stack_words: Some(2),
        basis: I386Basis::CalleeCode,
        keeps: 0,
        narrow: 0,
        x87: None,
        x87_base: 0,
        floats: 0,
    };
    let decisions = HashMap::from([
        (0x1002, Err("an indirect call".to_owned())),
        (0x1009, Ok(Decision::Call(known))),
    ]);
    let mut cleaned = HashMap::from([(0x1002, 4)]);
    leave_later_arguments(&graph, &decisions, &mut cleaned);
    assert_eq!(cleaned[&0x1002], 0);
    // One word is enough for the second call: the first took its own.
    let decisions = HashMap::from([
        (0x1002, Err("an indirect call".to_owned())),
        (
            0x1009,
            Ok(Decision::Call(I386Call {
                callee_pops: 4,
                ..known
            })),
        ),
    ]);
    let mut cleaned = HashMap::from([(0x1002, 4)]);
    leave_later_arguments(&graph, &decisions, &mut cleaned);
    assert_eq!(cleaned[&0x1002], 4);
}

#[test]
fn a_word_pushed_before_a_helper_call_belongs_to_the_next_one() {
    // push 0; call 0x2000 (which removes nothing); push eax; call [eax+0xc]
    let code = [
        0x6a, 0x00, 0xe8, 0xf9, 0x0f, 0x00, 0x00, 0x50, 0xff, 0x50, 0x0c,
    ];
    let known = I386Call {
        kind: I386Kind::Register1,
        callee_pops: 0,
        stack_words: Some(0),
        basis: I386Basis::CalleeCode,
        keeps: 0,
        narrow: 0,
        x87: None,
        x87_base: 0,
        floats: 0,
    };
    let decisions = HashMap::from([
        (0x1002, Ok(Decision::Call(known))),
        (0x1008, Err("an indirect call".to_owned())),
    ]);
    let code = graph(vec![block(0x1000, &code, &[])]);
    let mut cleaned = HashMap::from([(0x1008, 4)]);
    carry_earlier_arguments(&code, &decisions, &mut cleaned);
    assert_eq!(cleaned[&0x1008], 8);
}

/// The summary of a Delphi routine: a frame set-up, the hand-made `body`,
/// then `pop ebp` and `ret 8`. Its arguments are at [ebp+8] and [ebp+12].
fn float_summary(body: &[u8]) -> CalleeStack {
    use crate::sweep::pe32_fixture::Pe32;
    let mut code = vec![0x55, 0x8b, 0xec]; // push ebp; mov ebp, esp
    code.extend(body);
    code.extend([0x5d, 0xc2, 0x08, 0x00]); // pop ebp; ret 8
    let mut bytes = Pe32::new().finish(false);
    bytes[0x400..0x400 + code.len()].copy_from_slice(&code);
    let image = open_try_finally(delphi_marked(bytes));
    summarize(
        &image,
        0x401000,
        NESTED_DEPTH,
        AnalysisProfile::I386CallerCleanup,
    )
}

/// A stack dword read only by `fld dword [ebp+8]` is a float argument.
#[test]
fn a_dword_read_only_as_an_x87_float_is_a_float_argument() {
    let summary = float_summary(&[0xd9, 0x45, 0x08, 0xdd, 0xd8]); // fld; fstp st(0)
    assert_eq!(summary.pops, Ok(8));
    assert_eq!(summary.floats, 0b1);
}

/// The same dword also read by a `mov` is no float argument.
#[test]
fn a_dword_also_read_by_a_mov_is_not_a_float_argument() {
    let summary = float_summary(&[0xd9, 0x45, 0x08, 0x8b, 0x45, 0x08]); // fld; mov eax, [ebp+8]
    assert_eq!(summary.pops, Ok(8));
    assert_eq!(summary.floats, 0);
}

/// A dword the body also writes is no float argument.
#[test]
fn a_dword_that_is_also_written_is_not_a_float_argument() {
    let summary = float_summary(&[0xd9, 0x45, 0x08, 0x89, 0x45, 0x08]); // fld; mov [ebp+8], eax
    assert_eq!(summary.floats, 0);
}

/// A dword whose address is taken by `lea` is no float argument.
#[test]
fn a_dword_whose_address_is_taken_is_not_a_float_argument() {
    let summary = float_summary(&[0xd9, 0x45, 0x08, 0x8d, 0x45, 0x08]); // fld; lea eax, [ebp+8]
    assert!(summary.escapes);
    assert_eq!(summary.floats, 0);
}

/// Of two arguments only the one read as a float keeps its bit.
#[test]
fn of_two_arguments_only_the_float_one_has_its_bit() {
    // fld dword [ebp+12]; mov eax, [ebp+8]
    let summary = float_summary(&[0xd9, 0x45, 0x0c, 0x8b, 0x45, 0x08]);
    assert_eq!(summary.pops, Ok(8));
    assert_eq!(summary.floats, 0b10);
}

/// A nested routine reads its parent's arguments through a pushed frame
/// pointer, so the dword read as a float is no float argument.
#[test]
fn a_pushed_frame_pointer_makes_the_floats_unknown() {
    // fld dword [ebp+8]; push ebp; pop eax; fstp st(0)
    let summary = float_summary(&[0xd9, 0x45, 0x08, 0x55, 0x58, 0xdd, 0xd8]);
    assert_eq!(summary.floats, 0);
    // Control: the same float read with a push of EAX keeps its bit.
    // fld dword [ebp+8]; push eax; pop eax; fstp st(0)
    let control = float_summary(&[0xd9, 0x45, 0x08, 0x50, 0x58, 0xdd, 0xd8]);
    assert_eq!(control.floats, 0b1);
}

/// A copy of the frame pointer to another register also makes the floats
/// unknown, while the same read with another copy keeps its bit.
#[test]
fn a_copied_frame_pointer_makes_the_floats_unknown() {
    // fld dword [ebp+8]; mov eax, ebp; fstp st(0)
    let summary = float_summary(&[0xd9, 0x45, 0x08, 0x8b, 0xc5, 0xdd, 0xd8]);
    assert_eq!(summary.floats, 0);
    // Control: fld dword [ebp+8]; xor eax, eax; fstp st(0)
    let control = float_summary(&[0xd9, 0x45, 0x08, 0x31, 0xc0, 0xdd, 0xd8]);
    assert_eq!(control.floats, 0b1);
}

/// A block no path reaches, such as an exception handler, may read an
/// argument as an integer, so no argument is a float.
#[test]
fn an_unreached_block_makes_the_floats_unknown() {
    // Entry: fld dword [ebp+8]; fstp st(0); pop ebp; ret 8.
    let entry = [
        0x55, 0x8b, 0xec, 0xd9, 0x45, 0x08, 0xdd, 0xd8, 0x5d, 0xc2, 0x08, 0x00,
    ];
    let floats = |blocks: Vec<Block>| {
        let graph = graph(blocks);
        summarize_with_kept(&graph, true, &|_| false, &|_| None, &mut |_| {
            CalleeStack::default()
        })
        .floats
    };
    // Control: the entry alone keeps the float bit.
    assert_eq!(floats(vec![block(0x1000, &entry, &[])]), 0b1);
    // mov eax, [ebp+8] in a block that no path enters.
    let unreached = block(0x1020, &[0x8b, 0x45, 0x08, 0xc3], &[]);
    assert_eq!(floats(vec![block(0x1000, &entry, &[]), unreached]), 0);
}

/// The float mask is a summary word and parses back, and is omitted at 0.
#[test]
fn the_float_mask_is_a_summary_word_that_round_trips() {
    let summary = CalleeStack {
        pops: Ok(8),
        delphi: true,
        floats: 0b101,
        ..CalleeStack::default()
    };
    let words = summary.words();
    assert!(words.contains(&"float=5".to_owned()));
    assert_eq!(CalleeStack::parse(&words), Some(summary));
    let none = CalleeStack {
        pops: Ok(8),
        delphi: true,
        ..CalleeStack::default()
    };
    assert!(!none.words().iter().any(|word| word.starts_with("float=")));
}

#[test]
fn dword_bits_has_no_bit_past_the_sixty_fourth_dword() {
    // Argument dword 63 is at entry + 256 and has bit 63. Dword 64 at
    // entry + 260 has no bit, and an access far past it has none either.
    assert_eq!(dword_bits(256, 4), 1 << 63);
    assert_eq!(dword_bits(260, 4), 0);
    assert_eq!(dword_bits(4000, 4), 0);
    // A span that runs from dword 62 into dword 64 keeps bits 62 and 63.
    assert_eq!(dword_bits(252, 12), 0b11 << 62);
}

#[test]
fn eax_and_float_arguments_only_count_on_delphi_helpers() {
    // A callee that takes an argument in EAX, or a float, is a summary
    // only when the image is Delphi.
    let parse = |words: &[&str]| {
        let words: Vec<String> = words.iter().map(|word| (*word).to_owned()).collect();
        CalleeStack::parse(&words)
    };
    assert!(parse(&["ret=4", "eax"]).is_none());
    assert!(parse(&["ret=4", "float=1"]).is_none());
    let helper = parse(&["ret=4", "delphi", "eax"]).expect("a Delphi helper parses");
    assert!(helper.eax);
    let float = parse(&["ret=4", "delphi", "float=1"]).expect("a Delphi float parses");
    assert_eq!(float.floats, 1);
}

#[test]
fn methods_of_one_declaration_are_read_together() {
    let method = |pops: Option<u16>, inferred: Option<u16>| CalleeStack {
        pops: pops.ok_or_else(|| "depth-unknown".to_owned()),
        inferred_pops: inferred,
        delphi: true,
        eax: true,
        ..CalleeStack::default()
    };
    let known = method(Some(4), None);
    // What one of them reads is an argument of all, and a register one of
    // them spoils may be gone.
    let second = CalleeStack {
        edx: true,
        kept: 1 << 3,
        ..method(None, Some(4))
    };
    let together = methods_together(&[known.clone(), second.clone()]).unwrap();
    assert_eq!(together.pops, Ok(4));
    assert!(together.eax && together.edx && !together.ecx);
    assert_eq!(together.kept, 1 << 3);
    // The return of one alone is enough, also where its depth is not proven.
    assert_eq!(methods_together(&[second]).unwrap().pops, Ok(4));
    // One that reads EBX at its entry is not understood, and has no say.
    let odd = CalleeStack {
        other: Some("ebx"),
        ecx: true,
        ..method(Some(8), None)
    };
    let together = methods_together(&[known.clone(), odd.clone()]).unwrap();
    assert!(together.pops == Ok(4) && !together.ecx);
    assert_eq!(methods_together(&[odd]), None);
    assert_eq!(methods_together(&[known, method(Some(8), None)]), None);
}

#[test]
fn raise_body_from_the_start_is_a_raise() {
    assert!(raises_from_start(RAISE_BODY));
    // The bytes as real Delphi programs have them.
    let check = "09c0750ab8d8000000e8";
    assert!(raises_from_start(&format!("{check}11223344{RAISE_BODY}")));
    assert!(raises_from_start(&format!("{check}00000000{RAISE_BODY}")));
    assert!(!raises_from_start(&format!("c3{RAISE_BODY}")));
}
