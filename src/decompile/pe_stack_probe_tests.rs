//! The Microsoft x64 stack probe and the stack-cookie routines under the
//! use-types layer (`PassSet::USE_TYPES`): each case is a PE x86-64 function
//! given by its instruction bytes, printed under the dispatcher before the
//! layer and under `current()`. What the callee at an address is comes from
//! the case's callee source, as `callees::Builder::msvc_x64_helpers` would
//! answer for an image; the recognition of the routines themselves is tested
//! where it lives (`crate::libid`, `image::pe_eh::handler_kind`).

use super::calls::{CalleeSource, MsvcX64Helper};
use super::pipeline::{GraphSideInfo, Output, native};
use super::profile::{self, SemanticProfile};
use super::ssa_build::BuildOptions;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph, TAIL_JUMP_WARNING_PREFIX};
use crate::ir::lift_function_for_schema;

const ENTRY: u64 = 0x1000;
/// The address of the callee a placeholder `[0xe8, k]` (a call) or
/// `[0xe9, k]` (a jump out of the function) names.
const CALLEES: u64 = 0x9000;

/// Callees by address: `CALLEES + 0x10 * k` is the case's k-th routine.
struct Helpers(&'static [Option<MsvcX64Helper>]);

impl CalleeSource for Helpers {
    fn msvc_x64_helper(&self, address: u64) -> Option<MsvcX64Helper> {
        let index = address.checked_sub(CALLEES)? / 0x10;
        address
            .is_multiple_of(0x10)
            .then(|| self.0.get(index as usize).copied().flatten())
            .flatten()
    }
}

fn block(instructions: &[&[u8]]) -> FunctionGraph {
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.architecture = "x86_64".to_owned();
    graph.format = "pe".to_owned();
    graph.exception_cleanup = None;
    graph.status = AnalysisStatus::Complete;
    graph.entry = ENTRY;
    graph.warnings.clear();
    graph.call_targets.clear();
    let template = graph.blocks[0].instructions[0].clone();
    let mut records = Vec::new();
    let mut address = ENTRY;
    for bytes in instructions {
        let transfer = match bytes {
            [opcode @ (0xe8 | 0xe9), index] => {
                let target = CALLEES + 0x10 * u64::from(*index);
                let rel = (target as i64 - (address as i64 + 5)) as i32;
                let mut code = vec![*opcode];
                code.extend_from_slice(&rel.to_le_bytes());
                if *opcode == 0xe8 {
                    graph.call_targets.push(target);
                } else {
                    graph.warnings.push(format!(
                        "{TAIL_JUMP_WARNING_PREFIX}jump at 0x{address:x} to 0x{target:x}, inferred: from a PE leaf function to a 16-byte aligned start after int3 padding"
                    ));
                }
                Some((code, *opcode == 0xe8))
            }
            _ => None,
        };
        let code = transfer
            .as_ref()
            .map_or(*bytes, |(code, _)| code.as_slice());
        let mut record = template.clone();
        record.address = address;
        record.size = code.len() as u32;
        record.bytes = crate::analysis::RecordBytes::new(code);
        record.flow = match transfer {
            Some((_, true)) => "call",
            Some((_, false)) => "branch",
            None if code == [0xc3] => "return",
            None => "next",
        }
        .into();
        record.text = String::new();
        record.successors.clear();
        address += code.len() as u64;
        records.push(record);
    }
    graph.instruction_count = records.len();
    graph.blocks = vec![Block {
        start: ENTRY,
        instructions: records,
        successors: smallvec::SmallVec::new(),
    }];
    graph.limits.max_instructions = 4096;
    graph.limits.max_blocks = 256;
    graph
}

fn run_with(
    graph: &FunctionGraph,
    dispatcher: &'static SemanticProfile,
    source: &Helpers,
) -> Output {
    let selected = profile::for_graph(dispatcher, graph);
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let ir = lift_function_for_schema(graph, selected.ir_schema);
    let side = GraphSideInfo::for_semantics(graph, selected, source);
    native(ir, side, selected, &options, source)
}

/// The text before the layer and with it.
fn texts(helpers: &'static [Option<MsvcX64Helper>], instructions: &[&[u8]]) -> (String, String) {
    let graph = block(instructions);
    let source = Helpers(helpers);
    let before = run_with(&graph, profile::before_use_types(), &source);
    let after = run_with(&graph, profile::current(), &source);
    assert!(after.profile.has_use_types());
    assert!(!before.profile.has_use_types());
    (before.decompilation.text(), after.decompilation.text())
}

/// The lines of the body: everything but the `// assumes:` line.
fn body(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|line| !line.trim_start().starts_with("// assumes:"))
        .collect()
}

const PROBE: &[Option<MsvcX64Helper>] = &[Some(MsvcX64Helper::StackProbe), None];
const NOT_A_PROBE: &[Option<MsvcX64Helper>] = &[None, None];

/// ```text
/// push rbx
/// <allocate 0x1040 bytes>
/// mov  rbx, rcx                 ; the first argument, read after the probe
/// mov  dword [rsp+0x30], 7
/// lea  rcx, [rsp+0x30]
/// call callee 1
/// mov  eax, [rsp+0x30]
/// add  eax, ebx
/// add  rsp, 0x1040
/// pop  rbx
/// ret
/// ```
fn framed(allocate: &[&'static [u8]]) -> Vec<&'static [u8]> {
    let mut code: Vec<&[u8]> = vec![&[0x40, 0x53]];
    code.extend_from_slice(allocate);
    code.extend_from_slice(&[
        &[0x48, 0x8b, 0xd9],
        &[0xc7, 0x44, 0x24, 0x30, 0x07, 0x00, 0x00, 0x00],
        &[0x48, 0x8d, 0x4c, 0x24, 0x30],
        &[0xe8, 1],
        &[0x8b, 0x44, 0x24, 0x30],
        &[0x03, 0xc3],
        &[0x48, 0x81, 0xc4, 0x40, 0x10, 0x00, 0x00],
        &[0x5b],
        &[0xc3],
    ]);
    code
}

/// `mov eax, 0x1040; call callee 0; sub rsp, rax`.
const PROBED: &[&[u8]] = &[
    &[0xb8, 0x40, 0x10, 0x00, 0x00],
    &[0xe8, 0],
    &[0x48, 0x2b, 0xe0],
];
/// `sub rsp, 0x1040`.
const PLAIN: &[&[u8]] = &[&[0x48, 0x81, 0xec, 0x40, 0x10, 0x00, 0x00]];

/// A frame allocated through the recognised probe with a constant size is
/// the frame `sub rsp, N` allocates: the same body, line for line, and the
/// probe is disclosed on the `// assumes:` line instead of printed.
#[test]
fn a_probed_frame_of_constant_size_is_a_fixed_frame() {
    let (before, probed) = texts(PROBE, &framed(PROBED));
    let (_, plain) = texts(PROBE, &framed(PLAIN));
    assert_eq!(
        body(&probed),
        body(&plain),
        "probed:\n{probed}\nplain:\n{plain}"
    );
    assert!(!probed.contains("sub_9000("), "{probed}");
    assert!(!probed.contains("__chkstk("), "{probed}");
    assert!(!probed.contains("(rsp"), "{probed}");
    let assumes = probed
        .lines()
        .find(|line| line.starts_with("// assumes:"))
        .unwrap_or_else(|| panic!("no assumes line in:\n{probed}"));
    assert!(
        assumes.contains("the stack probe of the 0x1040-byte frame not shown"),
        "{assumes}"
    );
    // The probe is not a call of the convention: one call has inferred
    // arguments, as in the plain frame.
    assert!(
        assumes.starts_with("// assumes: microsoft_x64 at 1 call with inferred arguments;"),
        "{assumes}"
    );
    assert!(
        assumes.contains("callee identified from its code: __chkstk = sub_9000"),
        "{assumes}"
    );
    // Before the layer the call is an unknown callee and the frame is
    // memory behind its result.
    assert!(before.contains("sub_9000("), "{before}");
}

/// The same bytes with a callee that is not recognised as the probe keep
/// the call and the frame behind its result: nothing is assumed of it.
#[test]
fn a_callee_that_is_not_the_probe_is_an_ordinary_call() {
    let (before, after) = texts(NOT_A_PROBE, &framed(PROBED));
    assert!(after.contains("sub_9000("), "{after}");
    assert!(!after.contains("stack probe"), "{after}");
    assert!(!after.contains("__chkstk"), "{after}");
    assert!(before.contains("sub_9000("), "{before}");
}

/// ```text
/// push rbp
/// mov  rbp, rsp
/// lea  rax, [rdx+0xf]
/// and  rax, -0x10
/// call callee 0                 ; the probe, of a size that is not constant
/// sub  rsp, rax
/// mov  dword [rsp], 7
/// mov  rcx, rsp
/// call callee 1
/// mov  rsp, rbp
/// pop  rbp
/// ret
/// ```
/// `_alloca(n)`: the allocation stays one of a size that is not constant.
/// The probe is named and printed with its size, and what is stored
/// through the new stack pointer stays memory.
#[test]
fn an_allocation_of_run_time_size_stays_dynamic() {
    let (_, after) = texts(
        PROBE,
        &[
            &[0x55],
            &[0x48, 0x8b, 0xec],
            &[0x48, 0x8d, 0x42, 0x0f],
            &[0x48, 0x83, 0xe0, 0xf0],
            &[0xe8, 0],
            &[0x48, 0x2b, 0xe0],
            &[0xc7, 0x04, 0x24, 0x07, 0x00, 0x00, 0x00],
            &[0x48, 0x8b, 0xcc],
            &[0xe8, 1],
            &[0x48, 0x8b, 0xe5],
            &[0x5d],
            &[0xc3],
        ],
    );
    assert!(after.contains("__chkstk(rax="), "{after}");
    assert!(!after.contains("stack probe"), "{after}");
    assert!(!after.contains("local_"), "{after}");
    // The size the probe was handed is what the stack pointer is lowered
    // by: the store goes through that address.
    assert!(
        after.contains("(rdx + 0xf) & 0xfffffffffffffff0"),
        "{after}"
    );
    assert!(after.contains("= 7;"), "{after}");
}

/// ```text
/// mov rcx, r9
/// xor rcx, rdx
/// jmp callee 0                  ; the cookie comparison
/// ```
/// The tail of `__GSHandlerCheckCommon`: the comparison is reached by a
/// jump with a value that is no frame address, so only its code names it.
#[test]
fn the_cookie_comparison_reached_by_a_tail_jump_is_named() {
    const CHECK: &[Option<MsvcX64Helper>] = &[Some(MsvcX64Helper::CookieCheck)];
    let code: &[&[u8]] = &[&[0x49, 0x8b, 0xc9], &[0x48, 0x33, 0xca], &[0xe9, 0]];
    let (before, after) = texts(CHECK, code);
    assert!(before.contains("sub_9000("), "{before}");
    assert!(
        after.contains("__security_check_cookie(r9 ^ rdx"),
        "{after}"
    );
    assert!(!after.contains("sub_9000("), "{after}");
    assert!(
        after.contains("callee identified from its code: __security_check_cookie = sub_9000"),
        "{after}"
    );
    // Without the recognition the callee keeps its address.
    let (_, unnamed) = texts(&[None], code);
    assert!(unnamed.contains("sub_9000("), "{unnamed}");
}

/// ```text
/// sub  rsp, 0x28
/// mov  r8, [r9+0x38]
/// mov  rcx, rdx
/// mov  rdx, r9
/// call callee 0                 ; __GSHandlerCheckCommon
/// mov  eax, 1
/// add  rsp, 0x28
/// ret
/// ```
/// `__GSHandlerCheck`: the helper it hands its cookie record to is named.
#[test]
fn the_gs_handler_helper_is_named() {
    const COMMON: &[Option<MsvcX64Helper>] = &[Some(MsvcX64Helper::GsHandlerCheckCommon)];
    let (before, after) = texts(
        COMMON,
        &[
            &[0x48, 0x83, 0xec, 0x28],
            &[0x4d, 0x8b, 0x41, 0x38],
            &[0x48, 0x8b, 0xca],
            &[0x49, 0x8b, 0xd1],
            &[0xe8, 0],
            &[0xb8, 0x01, 0x00, 0x00, 0x00],
            &[0x48, 0x83, 0xc4, 0x28],
            &[0xc3],
        ],
    );
    assert!(before.contains("sub_9000("), "{before}");
    assert!(
        after.contains("__GSHandlerCheckCommon(rdx, r9, "),
        "{after}"
    );
    assert!(
        after.contains("callee identified from its code: __GSHandlerCheckCommon = sub_9000"),
        "{after}"
    );
}

/// Every routine has a name, a rule and a stored code that reads back.
#[test]
fn helpers_round_trip_through_their_codes() {
    for code in 0..=u8::MAX {
        match MsvcX64Helper::of_code(code) {
            Some(helper) => {
                assert_eq!(helper.code(), code);
                assert!(helper.evidence().starts_with("libid:msvc_x64_"));
                assert!(helper.name().starts_with("__"));
            }
            None => assert!(!(1..=7).contains(&code)),
        }
    }
    assert_eq!(
        MsvcX64Helper::handler_named("__GSHandlerCheck_SEH"),
        Some(MsvcX64Helper::GsHandlerCheckSeh)
    );
    assert_eq!(MsvcX64Helper::handler_named("__chkstk"), None);
}
