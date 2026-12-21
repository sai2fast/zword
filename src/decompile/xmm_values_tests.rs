//! Floating-point arguments and return values of Microsoft x64 functions
//! in the pseudocode (semantic row 74).
//!
//! Each case is a function given by its instruction bytes. The expected
//! text is worked out from the listing beside the case and the Microsoft
//! x64 convention: the Nth argument is in the Nth integer register (RCX,
//! RDX, R8, R9) or in XMM N, and a floating-point result is in XMM0.
//! `before` is the same twin of row 72, which sweep profile v113 selected:
//! it reports such a value and renders none.
//!
//! The tests of `native` run the instructions on the processor the test
//! runs on and evaluate the value the text shows for the argument or the
//! return from the same inputs. The two must be equal bit for bit.

use super::calls::{ArgPlace, FloatLane, NoCallees};
use super::hir::{Function, IssueKind, Terminator};
use super::pipeline::{GraphSideInfo, Output, SsaDocument, native};
use super::profile::{self, SemanticProfile};
use super::ssa_build::BuildOptions;
use super::{DecompilationStatus, emit};
use crate::analysis::{AnalysisStatus, Block, FunctionGraph};
use crate::ir::lift_function_for_schema;

const ENTRY: u64 = 0x1_4000_1000;

const RET: &[u8] = &[0xc3];
/// A direct call. Only the callee's name depends on where it stands.
const CALL: &[u8] = &[0xe8, 0x00, 0x10, 0x00, 0x00];

/// A PE32+ x86-64 graph: blocks of instruction bytes laid out one after
/// another from `ENTRY`, each with the indexes of its successor blocks.
fn graph(blocks: &[(&[&[u8]], &[usize])]) -> FunctionGraph {
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.architecture = "x86_64".to_owned();
    graph.format = "pe".to_owned();
    graph.exception_cleanup = None;
    graph.call_targets.clear();
    graph.status = AnalysisStatus::Complete;
    graph.entry = ENTRY;
    let template = graph.blocks[0].instructions[0].clone();
    let mut starts = Vec::new();
    let mut address = ENTRY;
    for (instructions, _) in blocks {
        starts.push(address);
        address += instructions
            .iter()
            .map(|bytes| bytes.len() as u64)
            .sum::<u64>();
    }
    graph.blocks.clear();
    let mut count = 0;
    for (index, (instructions, successors)) in blocks.iter().enumerate() {
        let mut address = starts[index];
        let mut records = Vec::new();
        for bytes in instructions.iter() {
            let mut record = template.clone();
            record.address = address;
            record.size = bytes.len() as u32;
            record.bytes = crate::analysis::RecordBytes::new(&bytes);
            record.flow = "next".into();
            record.text = String::new();
            record.successors.clear();
            address += bytes.len() as u64;
            records.push(record);
            count += 1;
        }
        graph.blocks.push(Block {
            start: starts[index],
            instructions: records,
            successors: successors.iter().map(|&next| starts[next]).collect(),
        });
    }
    graph.instruction_count = count;
    graph.limits.max_instructions = 4096;
    graph.limits.max_blocks = 256;
    graph
}

/// One block that ends in a return or, after a call, in a return.
fn block(instructions: &[&[u8]]) -> FunctionGraph {
    graph(&[(instructions, &[])])
}

struct Run {
    output: Output,
}

impl Run {
    fn text(&self) -> String {
        self.output.decompilation.text()
    }

    fn status(&self) -> DecompilationStatus {
        self.output.decompilation.status
    }

    fn function(&self) -> &Function {
        match &self.output.ssa {
            SsaDocument::Pruned(ssa) => &ssa.function,
            SsaDocument::Legacy(_) => panic!("the native pipeline fell back"),
        }
    }

    /// The floating-point issues, as (kind, address).
    fn float_issues(&self) -> Vec<(IssueKind, u64)> {
        self.function()
            .issues
            .iter()
            .filter(|issue| {
                matches!(
                    issue.kind,
                    IssueKind::FloatReturnNotRendered | IssueKind::FloatCallArgumentNotRendered
                )
            })
            .map(|issue| (issue.kind, issue.address.unwrap()))
            .collect()
    }

    /// The statements of the text: without the header comments, the
    /// signature and the closing brace.
    fn body(&self) -> Vec<String> {
        self.text()
            .lines()
            .filter(|line| line.starts_with("    "))
            .map(|line| line.trim().to_owned())
            .collect()
    }

    /// The signature line, without its opening brace.
    fn signature(&self) -> String {
        self.text()
            .lines()
            .find(|line| line.ends_with(" {") && !line.starts_with(' '))
            .unwrap_or_default()
            .trim_end_matches(" {")
            .to_owned()
    }
}

fn run_with(graph: &FunctionGraph, profile: &'static SemanticProfile) -> Run {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let ir = lift_function_for_schema(graph, profile.ir_schema);
    let side = GraphSideInfo::for_semantics(graph, profile, &NoCallees);
    Run {
        output: native(ir, side, profile, &options, &NoCallees),
    }
}

/// The dispatcher these tests read the text of: `current()` before the
/// inferred-types layer, whose own tests cover how it prints the same
/// values (`emit_text_inferred_tests`).
fn dispatcher() -> &'static SemanticProfile {
    profile::before_inferred_types()
}

/// Under the profile the dispatcher selects for the graph: a twin of row 74.
fn run(graph: &FunctionGraph) -> Run {
    let selected = profile::for_graph(dispatcher(), graph);
    assert!(selected.renders_xmm_values(), "{}", selected.id);
    run_with(graph, selected)
}

#[test]
fn win64_scale_call_results_meet_before_division() {
    // One arm calls a method, the other calls through an import slot. The
    // selected XMM0 is both saved and used as a scalar divisor after the join.
    let render = |clobber: bool| {
        let overwrite: &[u8] = if clobber {
            &[0x0f, 0x57, 0xc0]
        } else {
            &[0x90]
        };
        let skip = [0xeb, 6 + overwrite.len() as u8];
        let graph = graph(&[
            (&[&[0x48, 0x85, 0xc9], &[0x74, 8]], &[1, 2]),
            (&[&[0xff, 0x92, 0x08, 0x01, 0, 0], &skip], &[3]),
            (&[&[0xff, 0x15, 0, 0x20, 0, 0], overwrite], &[3]),
            (
                &[
                    &[0x0f, 0x28, 0xf8],          // movaps xmm7,xmm0
                    &[0xf2, 0x0f, 0x5e, 0xf0],    // divsd xmm6,xmm0
                    &[0xf2, 0x0f, 0x11, 0x37],    // movsd [rdi],xmm6
                    &[0xf2, 0x0f, 0x11, 0x7f, 8], // movsd [rdi+8],xmm7
                    RET,
                ],
                &[],
            ),
        ]);
        run_with(&graph, profile::for_graph(profile::current(), &graph)).text()
    };
    let overwritten = render(true);
    assert_eq!(
        overwritten.matches("__result_xmm0()").count(),
        1,
        "{overwritten}"
    );
    let joined = render(false);
    assert!(joined.contains("bits64_divide"), "{joined}");
    assert_eq!(joined.matches("__result_xmm0()").count(), 2, "{joined}");
    assert!(!joined.contains("unknown_xmm0"), "{joined}");
}

/// Under the same twin of row 72.
fn run_before(graph: &FunctionGraph) -> Run {
    let selected = profile::for_graph(dispatcher(), graph);
    let before = profile::profile(
        selected.id - profile::X86_FLOAT_VALUES_PROFILE + profile::X86_PACKED_CONVERT_PROFILE,
    )
    .expect("the twin of row 72");
    assert!(before.reports_unrendered_xmm_results() && !before.renders_xmm_values());
    assert_eq!(before.passes, selected.passes);
    assert_eq!(before.ir_schema, selected.ir_schema);
    run_with(graph, before)
}

use IssueKind::{FloatCallArgumentNotRendered as Argument, FloatReturnNotRendered as Return};

/// A function row 72 reports and row 74 renders: partial with `issue`
/// before, complete without a floating-point issue after, with this
/// signature and these statements.
#[track_caller]
fn rendered(graph: &FunctionGraph, issue: (IssueKind, u64), signature: &str, body: &[&str]) -> Run {
    let before = run_before(graph);
    assert_eq!(
        before.status(),
        DecompilationStatus::Partial,
        "{}",
        before.text()
    );
    assert_eq!(before.float_issues(), [issue], "{}", before.text());
    let after = run(graph);
    assert_eq!(after.float_issues(), [], "{}", after.text());
    assert_eq!(
        after.status(),
        DecompilationStatus::Complete,
        "{}",
        after.text()
    );
    assert_eq!(after.signature(), signature, "{}", after.text());
    assert_eq!(after.body(), body, "{}", after.text());
    after
}

/// A function whose value row 74 cannot place: partial with `issue` under
/// both rows, and the same text.
#[track_caller]
fn kept(graph: &FunctionGraph, issue: (IssueKind, u64)) -> Run {
    let before = run_before(graph);
    let after = run(graph);
    assert_eq!(before.float_issues(), [issue], "{}", before.text());
    assert_eq!(after.float_issues(), [issue], "{}", after.text());
    assert_eq!(
        after.status(),
        DecompilationStatus::Partial,
        "{}",
        after.text()
    );
    assert_eq!(after.text(), before.text());
    after
}

#[test]
fn a_floating_point_return_is_shown_with_the_lane_its_writer_gives() {
    // cvtsi2sd xmm0, ecx; ret: a double made from the first argument.
    rendered(
        &block(&[&[0xf2, 0x0f, 0x2a, 0xc1], RET]),
        (Return, ENTRY),
        "/*double*/ uint64_t sub_140001000(uint64_t rcx)",
        &[
            "return /*double*/ (uint64_t)__x86_float_bits64_integer_bits32_from_signed(mxcsr=mxcsr, xmm0=xmm0, src=(uint32_t)rcx).xmm0;",
        ],
    );
    // movss xmm0, [rcx]; ret: the load is the lane.
    rendered(
        &block(&[&[0xf3, 0x0f, 0x10, 0x01], RET]),
        (Return, ENTRY),
        "/*float*/ uint32_t sub_140001000(uint64_t rcx)",
        &["return /*float*/ *(uint32_t*)rcx;"],
    );
    // movss xmm0, [rcx]; addss xmm0, xmm1; ret: the second parameter
    // arrives in XMM1, which the text reads whole.
    rendered(
        &block(&[&[0xf3, 0x0f, 0x10, 0x01], &[0xf3, 0x0f, 0x58, 0xc1], RET]),
        (Return, ENTRY + 4),
        "/*float*/ uint32_t sub_140001000(uint64_t rcx, uint128_t xmm1)",
        &[
            "return /*float*/ (uint32_t)__x86_float_bits32_add(mxcsr=mxcsr, xmm0=(uint128_t)*(uint32_t*)rcx, src=(uint32_t)xmm1).xmm0;",
        ],
    );
    // mov rax, [rcx]; movss xmm0, [rax+8]; ret: the load reads RAX, so
    // what RAX holds at the return is a leftover and XMM0 is the result.
    // Row 72 showed the leftover as the result.
    let graph = block(&[&[0x48, 0x8b, 0x01], &[0xf3, 0x0f, 0x10, 0x40, 0x08], RET]);
    assert_eq!(run_before(&graph).body(), ["return *(uint64_t*)rcx;"]);
    rendered(
        &graph,
        (Return, ENTRY + 3),
        "/*float*/ uint32_t sub_140001000(uint64_t rcx)",
        &["return /*float*/ *(uint32_t*)(*(uint64_t*)rcx + 8);"],
    );
    // movss xmm0, [rcx]; xorps xmm0, [rdx]; ret: a negation by a sign
    // mask keeps the lane of the value it is applied to.
    rendered(
        &block(&[&[0xf3, 0x0f, 0x10, 0x01], &[0x0f, 0x57, 0x02], RET]),
        (Return, ENTRY + 4),
        "/*float*/ uint32_t sub_140001000(uint64_t rcx, uint64_t rdx)",
        &["return /*float*/ (uint32_t)((uint128_t)*(uint32_t*)rcx ^ *(uint128_t*)rdx);"],
    );
}

#[test]
fn a_double_in_the_third_position_stands_between_the_integer_arguments() {
    // mov ecx, 1; mov edx, 2; movsd xmm2, [r8]; mov r9d, 4; call; ret:
    // integers in positions 0, 1 and 3, a double in position 2. R8 is the
    // address the double is loaded from and is not set for the call.
    let graph = block(&[
        &[0xb9, 1, 0, 0, 0],
        &[0xba, 2, 0, 0, 0],
        &[0xf2, 0x41, 0x0f, 0x10, 0x10],
        &[0x41, 0xb9, 4, 0, 0, 0],
        CALL,
        RET,
    ]);
    assert_eq!(
        run_before(&graph).body(),
        ["return sub_14000201a(1, 2, r8, 4) /* arguments inferred */;"]
    );
    let after = rendered(
        &graph,
        (Argument, ENTRY + 10),
        "uint64_t sub_140001000(uint64_t rcx, uint64_t rdx, uint64_t r8)",
        &["return sub_14000201a(1, 2, /*double*/ *(uint64_t*)r8, 4) /* arguments inferred */;"],
    );
    let function = after.function();
    let [call] = after
        .output
        .emitted
        .as_ref()
        .unwrap()
        .calls
        .calls
        .as_slice()
    else {
        panic!("expected one call")
    };
    let places: Vec<(String, Option<FloatLane>)> = call
        .args
        .iter()
        .map(|arg| match arg.place {
            ArgPlace::Register(var) => (function.var_name(var), arg.float),
            ArgPlace::Stack { offset } => (format!("stack_{offset:x}"), arg.float),
        })
        .collect();
    assert_eq!(
        places,
        [
            ("rcx".to_owned(), None),
            ("rdx".to_owned(), None),
            ("xmm2".to_owned(), Some(FloatLane::Double)),
            ("r9".to_owned(), None),
        ]
    );
}

#[test]
fn a_float_widened_to_a_double_is_the_argument_of_the_call() {
    // cvtss2sd xmm0, xmm0; call; ret: the function's own float parameter,
    // widened, is the callee's double argument.
    rendered(
        &block(&[&[0xf3, 0x0f, 0x5a, 0xc0], CALL, RET]),
        (Argument, ENTRY),
        "uint64_t sub_140001000(uint128_t xmm0)",
        &[
            "uint128_t v1 = __x86_float_bits64_widen(mxcsr=mxcsr, xmm0=xmm0, src=(uint32_t)xmm0).xmm0;",
            "return sub_140002009(/*double*/ (uint64_t)v1) /* arguments inferred */;",
        ],
    );
    // cvtss2sd xmm1, xmm0; call; ret: the double is the second argument.
    // The first position holds what the function received there; RCX is
    // shown for it, as for any position before the last one set.
    rendered(
        &block(&[&[0xf3, 0x0f, 0x5a, 0xc8], CALL, RET]),
        (Argument, ENTRY),
        "uint64_t sub_140001000(uint64_t rcx, uint128_t xmm1)",
        &[
            "uint128_t v1 = __x86_float_bits64_widen(mxcsr=mxcsr, xmm1=xmm1, src=(uint32_t)xmm0).xmm1;",
            "return sub_140002009(rcx, /*double*/ (uint64_t)v1) /* arguments inferred */;",
        ],
    );
}

#[test]
fn a_register_handed_on_whole_is_shown_under_its_name() {
    // movaps xmm1, xmm0; call; ret: the function's first XMM parameter as
    // the second argument. Nothing says which lane it holds.
    rendered(
        &block(&[&[0x0f, 0x28, 0xc8], CALL, RET]),
        (Argument, ENTRY),
        "uint64_t sub_140001000(uint64_t rcx)",
        &["return sub_140002008(rcx, /*xmm1*/ xmm0) /* arguments inferred */;"],
    );
    // xorps xmm1, xmm1; call; ret: zero, as a float or as a double.
    rendered(
        &block(&[&[0x0f, 0x57, 0xc9], CALL, RET]),
        (Argument, ENTRY),
        "uint64_t sub_140001000(uint64_t rcx)",
        &["return sub_140002008(rcx, /*xmm1*/ 0) /* arguments inferred */;"],
    );
    // call; movaps xmm6, xmm0; call; movaps xmm0, xmm6; ret: the first
    // callee's XMM0 result, kept across the second call and returned.
    rendered(
        &block(&[CALL, &[0x0f, 0x28, 0xf0], CALL, &[0x0f, 0x28, 0xc6], RET]),
        (Return, ENTRY + 13),
        "/*xmm0*/ uint128_t sub_140001000()",
        &[
            "sub_140002005(?);",
            "uint128_t v1 = __result_xmm0();",
            "sub_14000200d(?);",
            "return /*xmm0*/ v1;",
        ],
    );
}

#[test]
fn a_variadic_call_that_loads_both_registers_shows_the_value_once() {
    // movsd xmm1, [rdx]; movq rdx, xmm1; call; ret: the copy a variadic
    // callee needs. RDX carries the same bits and is the argument shown;
    // nothing is hidden, under either row, and the text is the same.
    let graph = block(&[
        &[0xf2, 0x0f, 0x10, 0x0a],
        &[0x66, 0x48, 0x0f, 0x7e, 0xca],
        CALL,
        RET,
    ]);
    let (before, after) = (run_before(&graph), run(&graph));
    assert_eq!(after.status(), DecompilationStatus::Complete);
    assert_eq!(after.float_issues(), []);
    assert_eq!(after.text(), before.text());
    assert_eq!(
        after.body(),
        ["return sub_14000200e(rcx, *(uint64_t*)rdx) /* arguments inferred */;"]
    );
    // movsd xmm1, [r8]; mov rdx, [r9]; call; ret: both registers of the
    // second position are loaded for the call alone, from different
    // places. Which of the two the callee takes is not known: the text
    // keeps the integer register and the function its reason.
    let after = kept(
        &block(&[
            &[0xf2, 0x41, 0x0f, 0x10, 0x08],
            &[0x49, 0x8b, 0x11],
            CALL,
            RET,
        ]),
        (Argument, ENTRY),
    );
    assert_eq!(
        after.body(),
        ["return sub_14000200d(rcx, *(uint64_t*)r9) /* arguments inferred */;"]
    );
}

#[test]
fn a_value_that_cannot_be_placed_stays_partial_with_its_reason() {
    // cvtsi2sd xmm0, ecx; mov eax, 1; ret: a value in XMM0 and one in RAX,
    // each made for the return alone. The convention returns one of them.
    let after = kept(
        &block(&[&[0xf2, 0x0f, 0x2a, 0xc1], &[0xb8, 1, 0, 0, 0], RET]),
        (Return, ENTRY),
    );
    assert_eq!(after.body(), ["return 1;"]);
    // test ecx, ecx; jz ret; cvtsi2sd xmm0, ecx; ret: on the path that
    // jumps, XMM0 still holds what the function was entered with.
    kept(
        &graph(&[
            (&[&[0x85, 0xc9], &[0x74, 0x04]], &[1, 2]),
            (&[&[0xf2, 0x0f, 0x2a, 0xc1]], &[2]),
            (&[RET], &[]),
        ]),
        (Return, ENTRY + 4),
    );
    // cvtdq2pd xmm0, xmm0; ret: a packed conversion leaves two doubles.
    kept(&block(&[&[0xf3, 0x0f, 0xe6, 0xc0], RET]), (Return, ENTRY));
    // movups xmm0, [rcx]; ret: sixteen bytes, of no known lane.
    kept(&block(&[&[0x0f, 0x10, 0x01], RET]), (Return, ENTRY));
    // call; movss xmm1, xmm6; call; ret: neither register of the first
    // position is known after the first call, so the second position
    // cannot be placed.
    kept(
        &block(&[CALL, &[0xf3, 0x0f, 0x10, 0xce], CALL, RET]),
        (Argument, ENTRY + 5),
    );
}

#[test]
fn a_function_without_such_a_value_keeps_its_profile_and_text() {
    // lea eax, [rcx+rdx]; ret: no XMM register. Neither row is selected.
    let graph = block(&[&[0x8d, 0x04, 0x11], RET]);
    let selected = profile::for_graph(profile::current(), &graph);
    assert!(!selected.renders_xmm_values() && !selected.reports_unrendered_xmm_results());
    // cvtsi2sd xmm0, ecx; movq rax, xmm0; ret: the value leaves through
    // RAX. Row 74 is selected, observes nothing more and prints the text
    // of row 72.
    let graph = block(&[
        &[0xf2, 0x0f, 0x2a, 0xc1],
        &[0x66, 0x48, 0x0f, 0x7e, 0xc0],
        RET,
    ]);
    let (before, after) = (run_before(&graph), run(&graph));
    assert_eq!(after.status(), DecompilationStatus::Complete);
    assert_eq!(after.text(), before.text());
    assert!(
        after
            .function()
            .blocks
            .iter()
            .all(|block| match &block.term {
                Terminator::Return { values, .. } =>
                    emit::float_returned(after.function(), values).is_none(),
                _ => true,
            })
    );
}

#[test]
fn a_register_an_instruction_read_is_an_argument_or_a_temporary() {
    // movss xmm1, [rcx]; movss xmm0, [rdx]; addss xmm0, xmm1; call; ret:
    // XMM1 was read into the sum, which is the argument. Nothing shows a
    // second position, so XMM1 is a temporary of the sum and is shown
    // there. Row 72 reported both registers.
    let graph = block(&[
        &[0xf3, 0x0f, 0x10, 0x09],
        &[0xf3, 0x0f, 0x10, 0x02],
        &[0xf3, 0x0f, 0x58, 0xc1],
        CALL,
        RET,
    ]);
    assert_eq!(
        run_before(&graph).float_issues(),
        [(Argument, ENTRY), (Argument, ENTRY + 8)]
    );
    let after = run(&graph);
    assert_eq!(
        after.status(),
        DecompilationStatus::Complete,
        "{}",
        after.text()
    );
    assert_eq!(after.float_issues(), []);
    assert_eq!(
        after.body(),
        [
            "uint128_t v1 = __x86_float_bits32_add(mxcsr=mxcsr, xmm0=(uint128_t)*(uint32_t*)rdx, src=(uint32_t)*(uint32_t*)rcx).xmm0;",
            "return sub_140002011(/*float*/ (uint32_t)v1) /* arguments inferred */;",
        ]
    );
    // movss xmm3, [rcx]; movaps xmm0, xmm3; call; ret: the same with a
    // copy. XMM3 does not make the call one of four arguments.
    let after = run(&block(&[
        &[0xf3, 0x0f, 0x10, 0x19],
        &[0x0f, 0x28, 0xc3],
        CALL,
        RET,
    ]));
    assert_eq!(
        after.status(),
        DecompilationStatus::Complete,
        "{}",
        after.text()
    );
    assert_eq!(
        after.body(),
        ["return sub_14000200c(/*float*/ *(uint32_t*)rcx) /* arguments inferred */;"]
    );
    // movss xmm0, [rcx]; movaps xmm1, xmm0; mulss xmm1, [rdx]; call; ret:
    // XMM1 is the second argument, so the call has a first one. XMM0 was
    // read into the product and may be its temporary, or the first
    // argument; so may RCX, which still holds what the function received.
    // The text shows RCX and the function keeps XMM0's issue.
    let after = run(&block(&[
        &[0xf3, 0x0f, 0x10, 0x01],
        &[0x0f, 0x28, 0xc8],
        &[0xf3, 0x0f, 0x59, 0x0a],
        CALL,
        RET,
    ]));
    assert_eq!(
        after.status(),
        DecompilationStatus::Partial,
        "{}",
        after.text()
    );
    assert_eq!(after.float_issues(), [(Argument, ENTRY)]);
    assert_eq!(
        after.body(),
        [
            "uint128_t v1 = __x86_float_bits32_multiply(mxcsr=mxcsr, xmm1=(uint128_t)*(uint32_t*)rcx, src=*(uint32_t*)(rdx)).xmm1;",
            "return sub_140002010(rcx, /*float*/ (uint32_t)v1) /* arguments inferred */;",
        ]
    );
    // call; movss xmm0, [rbx]; movaps xmm1, xmm0; mulss xmm1, [rdi]; call;
    // ret: the same after a call, which leaves RCX unknown. XMM0 is shown
    // as an argument the callee may not take.
    let after = run(&block(&[
        CALL,
        &[0xf3, 0x0f, 0x10, 0x03],
        &[0x0f, 0x28, 0xc8],
        &[0xf3, 0x0f, 0x59, 0x0f],
        CALL,
        RET,
    ]));
    assert_eq!(
        after.status(),
        DecompilationStatus::Complete,
        "{}",
        after.text()
    );
    assert_eq!(after.float_issues(), []);
    assert_eq!(
        after.body(),
        [
            "sub_140002005(?);",
            "uint128_t v1 = __x86_float_bits32_multiply(mxcsr=mxcsr, xmm1=(uint128_t)*(uint32_t*)rbx, src=*(uint32_t*)(rdi)).xmm1;",
            "return sub_140002015(/*?*/ /*float*/ *(uint32_t*)rbx, /*float*/ (uint32_t)v1) /* arguments inferred */;",
        ]
    );
}

#[test]
fn a_method_hands_this_on_beside_a_float_computed_in_xmm0() {
    // test r8d, r8d; je B2; movd xmm1, edx; movd xmm0, r8d; cvtdq2ps xmm1,
    // xmm1; cvtdq2ps xmm0, xmm0; divss xmm1, xmm0; jmp B3; B2: movss xmm1,
    // [rcx+8]; B3: mov rax, [rcx]; jmp [rax+8] (from a private x64 DLL,
    // shortened): XMM0 is the divisor on one path and the entry value on
    // the other. A virtual call takes `this` in RCX and the quotient in
    // XMM1; a static one may take a float in XMM0 instead.
    let graph = graph(&[
        (&[&[0x45, 0x85, 0xc0], &[0x74, 0x15]], &[1, 2]),
        (
            &[
                &[0x66, 0x0f, 0x6e, 0xca],
                &[0x66, 0x41, 0x0f, 0x6e, 0xc0],
                &[0x0f, 0x5b, 0xc9],
                &[0x0f, 0x5b, 0xc0],
                &[0xf3, 0x0f, 0x5e, 0xc8],
                &[0xeb, 0x05],
            ],
            &[3],
        ),
        (&[&[0xf3, 0x0f, 0x10, 0x49, 0x08]], &[3]),
        (&[&[0x48, 0x8b, 0x01], &[0xff, 0x60, 0x08]], &[]),
    ]);
    let after = run(&graph);
    // Which of RCX and XMM0 the callee takes first is not known here: the
    // text shows RCX, and XMM0 keeps its issue (`cvtdq2ps xmm0, xmm0`).
    assert_eq!(
        after.float_issues(),
        [(Argument, ENTRY + 17)],
        "{}",
        after.text()
    );
    assert_eq!(
        after.status(),
        DecompilationStatus::Partial,
        "{}",
        after.text()
    );
    let body = after.body();
    let call = body.last().unwrap();
    assert!(call.contains("(rcx, /*float*/ "), "{}", after.text());
}

#[test]
fn a_value_that_is_an_argument_on_one_path_and_returned_on_the_other() {
    // movss xmm0, [rcx]; test edx, edx; jz ret; call; ret: the float is
    // the callee's argument where the call runs and the result where it
    // does not; after the call XMM0 holds what the callee left there. The
    // definition takes the lane the float path gives: the callee's result
    // is handed on whole and says nothing against it.
    let graph = graph(&[
        (
            &[&[0xf3, 0x0f, 0x10, 0x01], &[0x85, 0xd2], &[0x74, 0x05]],
            &[1, 2],
        ),
        (&[CALL], &[2]),
        (&[RET], &[]),
    ]);
    assert_eq!(
        run_before(&graph).float_issues(),
        [(Return, ENTRY), (Argument, ENTRY)]
    );
    let after = run(&graph);
    assert_eq!(
        after.status(),
        DecompilationStatus::Complete,
        "{}",
        after.text()
    );
    assert_eq!(after.float_issues(), []);
    assert_eq!(
        after.signature(),
        "/*float*/ uint32_t sub_140001000(uint64_t rcx, uint64_t rdx)"
    );
    assert_eq!(
        after.body(),
        [
            "uint128_t v1 = (uint128_t)*(uint32_t*)rcx;",
            "if ((uint32_t)rdx == 0) return /*float*/ (uint32_t)v1;",
            "sub_14000200d(/*float*/ *(uint32_t*)rcx) /* arguments inferred */;",
            "v1 = __result_xmm0();",
            "return /*float*/ (uint32_t)v1;",
        ]
    );
}

/// The translation check of `eval` (the IR run against the emitted tree
/// from the same seeded state) on functions whose floating-point values
/// are moved and loaded, which that evaluator models: what the tree shows
/// for an XMM argument or for the return is what the IR leaves there.
#[test]
fn the_translation_check_accepts_the_values_the_tree_shows() {
    use super::eval::{self, Event};
    use crate::ssa::Variable;
    let xmm = |index: usize| format!("xmm{index}");
    // (instructions, the XMM argument registers the call shows, whether
    // the return shows XMM0)
    type Case = (&'static [&'static [u8]], &'static [usize], bool);
    let cases: [Case; 5] = [
        // movss xmm0, [rcx]; ret
        (&[&[0xf3, 0x0f, 0x10, 0x01], RET], &[], true),
        // movaps xmm0, xmm3; ret
        (&[&[0x0f, 0x28, 0xc3], RET], &[], true),
        // mov ecx, 1; mov edx, 2; movsd xmm2, [r8]; mov r9d, 4; call; ret
        (
            &[
                &[0xb9, 1, 0, 0, 0],
                &[0xba, 2, 0, 0, 0],
                &[0xf2, 0x41, 0x0f, 0x10, 0x10],
                &[0x41, 0xb9, 4, 0, 0, 0],
                CALL,
                RET,
            ],
            &[2],
            false,
        ),
        // movaps xmm1, xmm0; movss xmm0, [rdx]; call; ret
        (
            &[&[0x0f, 0x28, 0xc8], &[0xf3, 0x0f, 0x10, 0x02], CALL, RET],
            &[0, 1],
            false,
        ),
        // movsd xmm3, [rcx+8]; movaps xmm0, xmm3; call; movaps xmm0, xmm6; ret
        (
            &[
                &[0xf2, 0x0f, 0x10, 0x59, 0x08],
                &[0x0f, 0x28, 0xc3],
                CALL,
                &[0x0f, 0x28, 0xc6],
                RET,
            ],
            &[0],
            true,
        ),
    ];
    for (instructions, arguments, returns) in cases {
        let run = run(&block(instructions));
        assert_eq!(run.float_issues(), [], "{}", run.text());
        let function = run.function();
        let emitted = run.output.emitted.as_ref().unwrap();
        for seed in 1..6 {
            let expected = eval::run_ir(&run.output.ir, seed, 64).unwrap();
            let actual = eval::run_tree(function, &emitted.tree, &emitted.calls, seed, 10_000)
                .unwrap_or_else(|error| {
                    panic!(
                        "{error:?}
{}",
                        run.text()
                    )
                });
            eval::check_refines_tree(&expected, &actual).unwrap_or_else(|error| {
                panic!(
                    "{error}
{}",
                    run.text()
                )
            });
            // The tree's call event carries the XMM registers it shows,
            // with the values the IR run has there.
            let shown: Vec<&str> = actual
                .events
                .iter()
                .filter_map(|event| match event {
                    Event::Call { args, .. } => Some(args),
                    _ => None,
                })
                .flatten()
                .map(|(name, _)| name.as_str())
                .filter(|name| name.starts_with("xmm"))
                .collect();
            let wanted: Vec<String> = arguments.iter().map(|&index| xmm(index)).collect();
            assert_eq!(shown, wanted, "{}", run.text());
            let observed = actual.observed.iter().any(
                |(variable, _)| matches!(variable, Variable::Register { root } if root == "xmm0"),
            );
            assert_eq!(observed, returns, "{}", run.text());
        }
    }
}

/// The value the text shows against the processor.
#[cfg(target_arch = "x86_64")]
mod native {
    use std::arch::asm;
    use std::collections::BTreeMap;

    use super::super::eval::{binary, mask};
    use super::super::hir::{IntrinsicDef, Op, ValueId};
    use super::*;
    use crate::ir::{Effect, Location, Value, X86FloatOp};

    /// Where the evaluated function finds the memory block: its RCX.
    const MEMORY: u64 = 0x7000_0000;

    /// The state the instructions start from: XMM0 to XMM3, 64 bytes RCX
    /// points to, and RDX.
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Input {
        memory: [u8; 64],
        xmm: [u128; 4],
        rdx: u64,
    }

    /// The instructions as a routine on the host, and as bytes.
    struct Code {
        run: fn(&Input) -> [u128; 4],
        instructions: &'static [&'static [u8]],
    }

    macro_rules! code {
        ($([$($byte:literal),+]),+) => {{
            fn run(input: &Input) -> [u128; 4] {
                let mut output = [0_u128; 4];
                // SAFETY: SSE2 is part of the x86-64 baseline. The block
                // loads XMM0 to XMM3 from `input`, runs the listed
                // instructions, which read `input.memory` through RCX and
                // RDX and write XMM0 to XMM5 only, and stores XMM0 to XMM3
                // to `output`. `input.memory` is 16-byte aligned.
                unsafe {
                    asm!(
                        "movdqu xmm0, xmmword ptr [{seeds}]",
                        "movdqu xmm1, xmmword ptr [{seeds} + 16]",
                        "movdqu xmm2, xmmword ptr [{seeds} + 32]",
                        "movdqu xmm3, xmmword ptr [{seeds} + 48]",
                        $(concat!(".byte ", stringify!($($byte),+)),)+
                        "movdqu xmmword ptr [{output}], xmm0",
                        "movdqu xmmword ptr [{output} + 16], xmm1",
                        "movdqu xmmword ptr [{output} + 32], xmm2",
                        "movdqu xmmword ptr [{output} + 48], xmm3",
                        seeds = in(reg) input.xmm.as_ptr(),
                        output = in(reg) output.as_mut_ptr(),
                        in("rcx") input.memory.as_ptr(),
                        in("rdx") input.rdx,
                        out("xmm0") _,
                        out("xmm1") _,
                        out("xmm2") _,
                        out("xmm3") _,
                        out("xmm4") _,
                        out("xmm5") _,
                        options(nostack),
                    );
                }
                output
            }
            Code {
                run,
                instructions: &[$(&[$($byte),+]),+],
            }
        }};
    }

    /// Evaluates values of a function from an entry state.
    struct Machine<'a> {
        function: &'a Function,
        input: &'a Input,
    }

    impl Machine<'_> {
        fn bits(&self, id: ValueId) -> u16 {
            self.function.value(id).bits
        }

        fn entry(&self, root: &str) -> u128 {
            match root {
                "rcx" => u128::from(MEMORY),
                "rdx" => u128::from(self.input.rdx),
                // The default MXCSR: round to nearest, exceptions masked.
                "mxcsr" => 0x1f80,
                "mxcsr_status" => 0,
                root => match super::super::xmm_results::argument_register(
                    super::super::xmm_results::FloatConvention::MicrosoftX64,
                    root,
                ) {
                    Some(index) => self.input.xmm[usize::from(index)],
                    None => panic!("the case reads {root} at entry"),
                },
            }
        }

        fn load(&self, address: u128, bits: u16) -> u128 {
            let offset = usize::try_from(address - u128::from(MEMORY)).unwrap();
            let bytes = usize::from(bits / 8);
            let mut value = [0_u8; 16];
            value[..bytes].copy_from_slice(&self.input.memory[offset..offset + bytes]);
            u128::from_le_bytes(value)
        }

        fn value(&self, id: ValueId) -> u128 {
            let bits = self.bits(id);
            match &self.function.value(id).op {
                Op::Const(constant) => constant.get() & mask(bits),
                Op::LiveIn(var) => self.entry(&self.function.var_name(*var)),
                Op::Ext { signed: false, v } => self.value(*v),
                Op::Extract { lo, v } => (self.value(*v) >> lo) & mask(bits),
                Op::Insert { lo, into, v } => {
                    let field = mask(self.bits(*v)) << lo;
                    (self.value(*into) & !field) | (self.value(*v) << lo)
                }
                Op::Bin(op, a, b) => binary(*op, self.value(*a), self.value(*b), bits),
                Op::Load { addr, .. } => self.load(self.value(*addr), bits),
                Op::Result { of, index } => self.float(*of, *index),
                other => panic!("the case needs no {other:?}"),
            }
        }

        /// Result `index` of an SSE scalar operation: the register with its
        /// low lane replaced, as the Intel SDM defines the instruction.
        fn float(&self, of: ValueId, index: u8) -> u128 {
            let function = self.function;
            let Op::Intrinsic { name, args } = &function.value(of).op else {
                panic!("a result of no intrinsic")
            };
            let IntrinsicDef::Effect {
                effect,
                reads,
                writes,
                ..
            } = &function.intrinsics[*name as usize]
            else {
                panic!("a result of a value intrinsic")
            };
            let Effect::X86Float {
                op,
                bits,
                integer_bits,
                register,
                source,
            } = effect.as_ref()
            else {
                panic!("the case needs no {effect:?}")
            };
            let read: BTreeMap<String, u128> = reads
                .iter()
                .zip(args.iter())
                .filter(|&(_, &arg)| function.value(arg).class == super::super::hir::Class::Int)
                .map(|(&var, &arg)| (function.var_name(var), self.value(arg)))
                .collect();
            // The exception flags an operation adds are not compared.
            let written = function.var_name(writes[usize::from(index)]);
            if written == "mxcsr_status" {
                return 0;
            }
            assert_eq!(written, register.root.as_str());
            let source_bits = op.source_bits(*bits, *integer_bits).unwrap();
            let source = match source {
                Value::Read { location } => match location.as_ref() {
                    Location::Register { slice } => {
                        (read[slice.root.as_str()] >> slice.low_bit) & mask(source_bits)
                    }
                    Location::Memory { address, bits } => {
                        let parts = address.clone().into_parts();
                        assert!(parts.index.is_none() && parts.segment.is_none());
                        let base = parts.base.expect("a base register");
                        let address = (read[base.root.as_str()] as u64)
                            .wrapping_add(parts.displacement as u64);
                        self.load(u128::from(address), *bits)
                    }
                },
                other => panic!("the case needs no {other:?}"),
            };
            let left = read[register.root.as_str()];
            let single = |value: u128| f32::from_bits(value as u32);
            let double = |value: u128| f64::from_bits(value as u64);
            // MINSS and MAXSS return the source when either operand is a
            // NaN or both are zeroes.
            let low = match (*bits, *op) {
                (32, X86FloatOp::Add) => u128::from((single(left) + single(source)).to_bits()),
                (32, X86FloatOp::Subtract) => u128::from((single(left) - single(source)).to_bits()),
                (32, X86FloatOp::Multiply) => u128::from((single(left) * single(source)).to_bits()),
                (32, X86FloatOp::Divide) => u128::from((single(left) / single(source)).to_bits()),
                (32, X86FloatOp::SquareRoot) => u128::from(single(source).sqrt().to_bits()),
                (32, X86FloatOp::Minimum) => {
                    let (a, b) = (single(left), single(source));
                    u128::from(if a < b { a } else { b }.to_bits())
                }
                (32, X86FloatOp::Maximum) => {
                    let (a, b) = (single(left), single(source));
                    u128::from(if a > b { a } else { b }.to_bits())
                }
                (64, X86FloatOp::Add) => u128::from((double(left) + double(source)).to_bits()),
                (64, X86FloatOp::Subtract) => u128::from((double(left) - double(source)).to_bits()),
                (64, X86FloatOp::Multiply) => u128::from((double(left) * double(source)).to_bits()),
                (64, X86FloatOp::Divide) => u128::from((double(left) / double(source)).to_bits()),
                (64, X86FloatOp::SquareRoot) => u128::from(double(source).sqrt().to_bits()),
                (32, X86FloatOp::FromSigned) => u128::from(
                    match integer_bits {
                        Some(32) => source as u32 as i32 as f32,
                        _ => source as u64 as i64 as f32,
                    }
                    .to_bits(),
                ),
                (64, X86FloatOp::FromSigned) => u128::from(
                    match integer_bits {
                        Some(32) => f64::from(source as u32 as i32),
                        _ => source as u64 as i64 as f64,
                    }
                    .to_bits(),
                ),
                (64, X86FloatOp::Widen) => u128::from(f64::from(single(source)).to_bits()),
                (32, X86FloatOp::Narrow) => u128::from((double(source) as f32).to_bits()),
                other => panic!("the case needs no {other:?}"),
            };
            (left & !mask(*bits)) | low
        }

        /// The lane of a shown value: the value itself when it is the
        /// lane, its low bits when it is the register.
        fn lane(&self, shown: ValueId, lane: FloatLane) -> u128 {
            self.value(shown) & mask(lane.bits())
        }
    }

    fn inputs() -> Vec<Input> {
        let singles = [
            1.5_f32,
            -0.0,
            3.0e-41,
            f32::MAX,
            -7.25,
            0.1,
            f32::INFINITY,
            16_777_217.0,
        ];
        let doubles = [
            2.5_f64,
            -1.0e-310,
            0.1,
            f64::MAX,
            -3.0,
            1.0e300,
            9.0,
            f64::NEG_INFINITY,
        ];
        let integers = [
            0_u64,
            1,
            0xffff_ffff,
            0x8000_0000,
            0x7fff_ffff,
            16_777_217,
            u64::MAX,
            3,
        ];
        (0..8)
            .map(|round| {
                let single = |index: usize| singles[(round + index) % 8];
                let double = |index: usize| doubles[(round + index) % 8];
                let mut memory = [0_u8; 64];
                // Singles at 0 and 4, doubles at 8 and 16, at 32 a sign
                // mask for the low lane with other bits above it.
                memory[0..4].copy_from_slice(&single(0).to_le_bytes());
                memory[4..8].copy_from_slice(&single(1).to_le_bytes());
                memory[8..16].copy_from_slice(&double(0).to_le_bytes());
                memory[16..24].copy_from_slice(&double(1).to_le_bytes());
                memory[32..48]
                    .copy_from_slice(&0x0123_4567_89ab_cdef_8000_0000_8000_0000_u128.to_le_bytes());
                // A single over a double's upper half in each register, and
                // bits above both.
                let register = |index: usize| {
                    (0xfeed_0000_0000_0000_u128 + index as u128) << 64
                        | u128::from(double(index + 2).to_bits() & !0xffff_ffff)
                        | u128::from(single(index + 2).to_bits())
                };
                Input {
                    memory,
                    xmm: [register(0), register(1), register(2), register(3)],
                    rdx: integers[round],
                }
            })
            .collect()
    }

    /// The return value the text shows for the instructions followed by a
    /// return, against XMM0 on the host.
    #[track_caller]
    fn returns(code: &Code, lane: FloatLane) {
        let mut instructions = code.instructions.to_vec();
        instructions.push(RET);
        let run = run(&block(&instructions));
        assert_eq!(
            run.status(),
            DecompilationStatus::Complete,
            "{}",
            run.text()
        );
        let function = run.function();
        let shown: Vec<(ValueId, FloatLane)> = function
            .blocks
            .iter()
            .filter_map(|block| match &block.term {
                Terminator::Return { values, .. } => Some((
                    emit::float_returned(function, values)?,
                    emit::float_returned_lane(function, values)?,
                )),
                _ => None,
            })
            .collect();
        let [(shown, shown_lane)] = shown.as_slice() else {
            panic!("expected one floating-point return: {}", run.text())
        };
        assert_eq!(*shown_lane, lane, "{}", run.text());
        for input in inputs() {
            let machine = Machine {
                function,
                input: &input,
            };
            let host = (code.run)(&input)[0] & mask(lane.bits());
            assert_eq!(
                machine.lane(*shown, lane),
                host,
                "rdx {:#x}, xmm {:x?}\n{}",
                input.rdx,
                input.xmm,
                run.text()
            );
        }
    }

    /// The floating-point arguments the text shows for the instructions
    /// followed by a call, against the XMM registers on the host.
    #[track_caller]
    fn passes(code: &Code, expected: &[(usize, FloatLane)]) {
        let mut instructions = code.instructions.to_vec();
        instructions.extend([CALL, RET]);
        let run = run(&block(&instructions));
        assert_eq!(
            run.status(),
            DecompilationStatus::Complete,
            "{}",
            run.text()
        );
        let function = run.function();
        let [call] = run.output.emitted.as_ref().unwrap().calls.calls.as_slice() else {
            panic!("expected one call")
        };
        let shown: Vec<(usize, FloatLane, ValueId)> = call
            .args
            .iter()
            .enumerate()
            .filter_map(|(position, arg)| {
                let ArgPlace::Register(var) = arg.place else {
                    return None;
                };
                let register = super::super::xmm_results::argument_register(
                    super::super::xmm_results::FloatConvention::MicrosoftX64,
                    &function.var_name(var),
                )?;
                // The argument of a position is in that position's register.
                assert_eq!(usize::from(register), position, "{}", run.text());
                Some((position, arg.float?, arg.value))
            })
            .collect();
        assert_eq!(
            shown
                .iter()
                .map(|&(position, lane, _)| (position, lane))
                .collect::<Vec<_>>(),
            expected,
            "{}",
            run.text()
        );
        for input in inputs() {
            let machine = Machine {
                function,
                input: &input,
            };
            let host = (code.run)(&input);
            for &(position, lane, value) in &shown {
                assert_eq!(
                    machine.lane(value, lane),
                    host[position] & mask(lane.bits()),
                    "xmm{position}: rdx {:#x}, xmm {:x?}\n{}",
                    input.rdx,
                    input.xmm,
                    run.text()
                );
            }
        }
    }

    #[test]
    fn a_shown_return_value_is_what_the_processor_leaves_in_xmm0() {
        // cvtsi2sd xmm0, edx
        returns(&code!([0xf2, 0x0f, 0x2a, 0xc2]), FloatLane::Double);
        // cvtsi2ss xmm0, rdx
        returns(&code!([0xf3, 0x48, 0x0f, 0x2a, 0xc2]), FloatLane::Float);
        // movss xmm0, [rcx]; addss xmm0, xmm1; mulss xmm0, [rcx+4]
        returns(
            &code!(
                [0xf3, 0x0f, 0x10, 0x01],
                [0xf3, 0x0f, 0x58, 0xc1],
                [0xf3, 0x0f, 0x59, 0x41, 0x04]
            ),
            FloatLane::Float,
        );
        // movsd xmm0, [rcx+8]; subsd xmm0, xmm2; divsd xmm0, [rcx+16];
        // sqrtsd xmm0, xmm0
        returns(
            &code!(
                [0xf2, 0x0f, 0x10, 0x41, 0x08],
                [0xf2, 0x0f, 0x5c, 0xc2],
                [0xf2, 0x0f, 0x5e, 0x41, 0x10],
                [0xf2, 0x0f, 0x51, 0xc0]
            ),
            FloatLane::Double,
        );
        // movss xmm0, [rcx]; xorps xmm0, [rcx+32]: negated by a sign mask.
        returns(
            &code!([0xf3, 0x0f, 0x10, 0x01], [0x0f, 0x57, 0x41, 0x20]),
            FloatLane::Float,
        );
        // movaps xmm0, xmm3: the fourth parameter's register, whole.
        returns(&code!([0x0f, 0x28, 0xc3]), FloatLane::Register);
        // cvtsd2ss xmm0, xmm1; movss xmm2, xmm0; movaps xmm0, xmm2: the
        // narrowed double, moved through XMM2 as a scalar and back.
        returns(
            &code!(
                [0xf2, 0x0f, 0x5a, 0xc1],
                [0xf3, 0x0f, 0x10, 0xd0],
                [0x0f, 0x28, 0xc2]
            ),
            FloatLane::Float,
        );
    }

    #[test]
    fn a_shown_argument_is_what_the_processor_leaves_in_its_register() {
        // cvtss2sd xmm1, xmm0; movsd xmm2, [rcx+8]; cvtsi2ss xmm3, edx:
        // a widened float, a loaded double and a converted integer in
        // positions 1 to 3.
        passes(
            &code!(
                [0xf3, 0x0f, 0x5a, 0xc8],
                [0xf2, 0x0f, 0x10, 0x51, 0x08],
                [0xf3, 0x0f, 0x2a, 0xda]
            ),
            &[
                (1, FloatLane::Double),
                (2, FloatLane::Double),
                (3, FloatLane::Float),
            ],
        );
        // cvtsd2ss xmm0, [rcx+8]; maxss xmm0, xmm1; minss xmm0, [rcx]
        passes(
            &code!(
                [0xf2, 0x0f, 0x5a, 0x41, 0x08],
                [0xf3, 0x0f, 0x5f, 0xc1],
                [0xf3, 0x0f, 0x5d, 0x01]
            ),
            &[(0, FloatLane::Float)],
        );
        // movsd xmm0, [rcx+16]; mulsd xmm0, [rcx+8]; movsd xmm1, [rcx+8];
        // addsd xmm1, xmm1: a product and a sum in positions 0 and 1.
        passes(
            &code!(
                [0xf2, 0x0f, 0x10, 0x41, 0x10],
                [0xf2, 0x0f, 0x59, 0x41, 0x08],
                [0xf2, 0x0f, 0x10, 0x49, 0x08],
                [0xf2, 0x0f, 0x58, 0xc9]
            ),
            &[(0, FloatLane::Double), (1, FloatLane::Double)],
        );
    }
}

#[test]
fn a_float_parameter_and_a_stack_parameter_keep_their_positions() {
    // addsd xmm0, xmm0; movsd [rsp+0x30], xmm0; mov eax, [rsp+0x28]; ret:
    // XMM0 is the first floating-point parameter (its sum is stored, so the
    // read is live) and [rsp+0x28] the first stack parameter under Microsoft
    // x64. The integer registers of the positions already listed (position
    // 0, whose floating-point register is listed) are not added again, so
    // the stack parameters follow R8's position.
    let run = run(&block(&[
        &[0xf2, 0x0f, 0x58, 0xc0],
        &[0xf2, 0x0f, 0x11, 0x44, 0x24, 0x30],
        &[0x8b, 0x44, 0x24, 0x28],
        RET,
    ]));
    let params: Vec<String> = run
        .output
        .emitted
        .as_ref()
        .expect("the emitter ran")
        .summary
        .params
        .iter()
        .map(|param| param.name.clone())
        .collect();
    assert_eq!(params, ["xmm0", "rdx", "r8", "r9", "stack_28"]);
}
