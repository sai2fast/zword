//! Parameters, call arguments and `switch` statements of Thumb functions, on
//! `tests/fixtures/arm32_gcc/gcc_m4.c`.

use super::pipeline::{self, Output};
use super::profile::{self, SemanticProfile};
use super::return_uses::CallOrder;
use super::{arm32_reads, callees};
use crate::analysis::{AnalysisProfile, Limits, analyze_function_with_profile};
use crate::image::Image;
use crate::strings::fixtures::{self, Scratch};

const M4: &[u8] = include_bytes!("../../tests/fixtures/arm32_gcc/m4-hard-O2.elf");
/// In `reset_handler`, which the functions below replace.
const CODE: u64 = 0x0800_0190;
const CODE_OFFSET: usize = 0x1190;

/// ```text
/// 190: subs r3, r0, #2; cmp r3, #3; bhi 1aa; tbb [pc, r3]; 2, 4, 6, 2
/// 19e: movs r0, #10; bx lr; movs r0, #20; bx lr; movs r0, #30; bx lr
/// 1aa: movs r0, #0; bx lr; nop
/// 1b0: cmp r0, #2; bhi 1d4; adr r3, 1bc; ldr.w pc, [r3, r0, lsl #2]; nop
/// 1bc: 1c9, 1cd, 1d1
/// 1c8: movs r0, #10; bx lr; movs r0, #20; bx lr; movs r0, #30; bx lr
/// 1d4: movs r0, #0; bx lr
/// ```
const TABLES: [u16; 36] = [
    0x1e83, 0x2b03, 0xd809, 0xe8df, 0xf003, 0x0402, 0x0206, 0x200a, 0x4770, 0x2014, 0x4770, 0x201e,
    0x4770, 0x2000, 0x4770, 0xbf00, 0x2802, 0xd80f, 0xa301, 0xf853, 0xf020, 0xbf00, 0x01c9, 0x0800,
    0x01cd, 0x0800, 0x01d1, 0x0800, 0x200a, 0x4770, 0x2014, 0x4770, 0x201e, 0x4770, 0x2000, 0x4770,
];

/// ```text
/// 190: push {r2, r3, r4, lr}; mov r4, r0; ldr r0, [sp, #4]; add r0, r4
/// 198: pop {r2, r3, r4, pc}
/// 19a: push {r2, r3, r4, lr}; mov r4, r0; movs r0, #1; add r0, r4
/// 1a2: pop {r2, r3, r4, pc}
/// 1a4: push {r2, r3, r4, lr}; mov r0, sp; bl 190; pop {r2, r3, r4, pc}
/// ```
const PUSHES: [u16; 15] = [
    0xb51c, 0x4604, 0x9801, 0x4420, 0xbd1c, 0xb51c, 0x4604, 0x2001, 0x4420, 0xbd1c, 0xb51c, 0x4668,
    0xf7ff, 0xfff2, 0xbd1c,
];

/// ```text
/// 190: sub sp, #8; str r3, [sp, #4]; str r2, [sp]; mov r2, sp
/// 198: str r2, [r1]; ldr r0, [r0]; add sp, #8; bx lr
/// 1a0: push {lr}; ldr r1, [r1]; bl 190; pop {pc}
/// 1aa: push {r2, r3, r4, lr}; mov r0, sp; bl 1b4; pop {r2, r3, r4, pc}
/// 1b4: ldr r0, [r0]; bx lr
/// ```
const SAVES: [u16; 20] = [
    0xb082, 0x9301, 0x9200, 0x466a, 0x600a, 0x6800, 0xb002, 0x4770, 0xb500, 0x6809, 0xf7ff, 0xfff4,
    0xbd00, 0xb51c, 0x4668, 0xf000, 0xf801, 0xbd1c, 0x6800, 0x4770,
];

fn patched(code: &[u16]) -> Vec<u8> {
    let mut bytes = M4.to_vec();
    for (at, half) in code.iter().enumerate() {
        let at = CODE_OFFSET + 2 * at;
        bytes[at..at + 2].copy_from_slice(&half.to_le_bytes());
    }
    bytes
}

fn text(code: &[u16], entry: u64, dispatcher: &'static SemanticProfile) -> String {
    let bytes = patched(code);
    let root = Scratch::new("arm32-argument-reads");
    let path = fixtures::write(&root.0, &bytes);
    let snapshot = crate::store::snapshot_input(&path, &root.0, 1 << 20).unwrap();
    let image = Image::open(&snapshot.path).unwrap();
    let source = callees::for_binary(&root.0, &snapshot.binary_id, Some(&image));
    let analysis = match dispatcher.has_arm32_argument_reads() {
        true => AnalysisProfile::Current,
        false => AnalysisProfile::PreThumbTables,
    };
    let limits = Limits {
        max_instructions: 512,
        max_blocks: 64,
    };
    let graph = analyze_function_with_profile(&image, entry, limits, analysis, None).unwrap();
    let context = pipeline::Context::for_profile(dispatcher);
    let output: Output = pipeline::run_with(&graph, &context, source.as_ref());
    assert_eq!(
        output.profile.has_arm32_argument_reads(),
        dispatcher.has_arm32_argument_reads()
    );
    output.decompilation.text()
}

fn new(code: &[u16], entry: u64) -> String {
    text(code, entry, profile::current())
}

fn old(code: &[u16], entry: u64) -> String {
    text(code, entry, profile::before_arm32_argument_reads())
}

/// GCC pushes R3 with LR to keep SP aligned.
#[test]
fn a_register_pushed_for_alignment_is_no_parameter() {
    for (entry, name, parameters) in [
        (0x0800_009c, "dmix", "uint64_t arm_d0, uint64_t arm_d1"),
        (0x0800_00f0, "dless", "uint64_t arm_d0, uint64_t arm_d1"),
        (0x0800_012c, "widen", "uint64_t arm_d0"),
        (0x0800_0144, "narrow", "uint64_t arm_d0"),
    ] {
        let text = new(&[], entry);
        assert!(
            text.contains(&format!(" sub_{entry:x}({parameters}) {{")),
            "{name}: {text}"
        );
        assert!(text.contains("saves of arm_r3, "), "{name}: {text}");
        let old = old(&[], entry);
        assert!(old.contains("uint32_t arm_r3"), "{name}: {old}");
    }
}

#[test]
fn a_pushed_register_something_reads_stays_a_parameter() {
    // The word of R3 is loaded again.
    let read = new(&PUSHES, CODE);
    assert!(read.contains("uint32_t arm_r3"), "{read}");
    // Nothing loads it here.
    let filler = new(&PUSHES, CODE + 0xa);
    assert!(
        filler.contains(" sub_800019a(uint32_t arm_r0) {"),
        "{filler}"
    );
    // Its address goes to a call.
    let escaped = new(&PUSHES, CODE + 0x14);
    assert!(escaped.contains("uint32_t arm_r2"), "{escaped}");
    assert!(escaped.contains("uint32_t arm_r3"), "{escaped}");
}

/// The `...` registers of a variadic function, and pushes that make room for
/// a local, are no evidence that a caller sets them.
#[test]
fn saved_registers_are_only_possible_arguments() {
    let image = Image::open_snapshot_bytes("m4.elf".as_ref(), patched(&SAVES).into()).unwrap();
    let positions = |entry| {
        arm32_reads::positions(arm32_reads::resolve(entry, |at| {
            arm32_reads::analyze(&image, at)
        }))
    };
    assert_eq!(positions(CODE), (2, 4));
    assert_eq!(positions(CODE + 0x1a), (0, 4));
    let caller = new(&SAVES, CODE + 0x10);
    assert!(caller.contains("arm_r1"), "{caller}");
    assert!(!caller.contains("arm_r2"), "{caller}");
}

/// lld fills the gap after a call that does not return.
#[test]
fn a_call_before_linker_filler_does_not_return() {
    // push {lr}; bl 198; filler; bx lr.
    let bytes = patched(&[0xb500, 0xf000, 0xf801, 0xd4d4, 0x4770]);
    let image = Image::open_snapshot_bytes("m4.elf".as_ref(), bytes.into()).unwrap();
    let limits = Limits {
        max_instructions: 512,
        max_blocks: 64,
    };
    let last = |profile| {
        let graph = analyze_function_with_profile(&image, CODE, limits, profile, None).unwrap();
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .map(|record| record.address)
            .max()
    };
    assert_eq!(last(AnalysisProfile::Current), Some(CODE + 2));
    assert!(last(AnalysisProfile::PreThumbTables) > Some(CODE + 2));
}

#[test]
fn thumb_jump_tables_become_switches() {
    for (entry, selector, cases) in [
        (
            CODE,
            "arm_r0 - 2",
            ["case 0: case 3:", "case 1:", "case 2:"],
        ),
        (CODE + 0x20, "arm_r0", ["case 0:", "case 1:", "case 2:"]),
    ] {
        let text = new(&TABLES, entry);
        assert!(text.contains(&format!("switch ({selector}) {{")), "{text}");
        for case in cases {
            assert!(text.contains(case), "{case} {text}");
        }
        for value in ["return 0xa;", "return 0x14;", "return 0x1e;", "return 0;"] {
            assert_eq!(text.matches(value).count(), 1, "{value} {text}");
        }
        assert!(!text.contains("__jump_indirect"), "{text}");
        let old = old(&TABLES, entry);
        assert!(!old.contains("switch"), "{old}");
    }
}

#[test]
fn a_table_that_leaves_the_code_is_no_switch() {
    // A row past the end of the image.
    let mut code = TABLES;
    code[25] = 0x0900;
    let text = new(&code, CODE + 0x20);
    assert!(!text.contains("switch"), "{text}");
    // `bge` is no unsigned bound.
    let mut code = TABLES;
    code[2] = 0xda09;
    let text = new(&code, CODE);
    assert!(!text.contains("switch"), "{text}");
}

/// A sweep takes callees first, and gives their graphs to later callers.
#[test]
fn a_sweep_shares_the_callee_with_its_caller() {
    let image = Image::open_snapshot_bytes("m4.elf".as_ref(), patched(&PUSHES).into()).unwrap();
    let entries = [CODE + 0x14, CODE];
    let order = CallOrder::for_arm32_image(&image, &entries).unwrap();
    assert!(order.rank(1) < order.rank(0));
    assert!(order.awaits_caller(1) && !order.awaits_caller(0));
    order.start(0);
    assert!(!order.awaits_caller(1));

    let limits = Limits {
        max_instructions: 4096,
        max_blocks: 512,
    };
    for entry in [CODE, CODE + 0xa, CODE + 0x14, 0x0800_009c, 0x0800_0144] {
        let graph =
            analyze_function_with_profile(&image, entry, limits, AnalysisProfile::Current, None)
                .unwrap();
        let read = arm32_reads::analyze(&image, entry);
        assert!(read.is_some());
        assert_eq!(arm32_reads::read_graph(&image, &graph), read, "{entry:x}");
    }
}
