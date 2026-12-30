//! Tests of leaving jumped-to function starts out of a function. The
//! expected shapes are written by hand from the control flow of each
//! fixture; behaviour is checked by running the emitted tree against the
//! IR the HIR was built from.

use std::collections::HashMap;

use super::*;
use crate::decompile::calls::CalleeSource;
use crate::decompile::emit::tests::{check_citations, check_traces, side, text};
use crate::decompile::hir::{IssueKind, Target, Terminator};
use crate::decompile::pipeline;
use crate::decompile::profile;
use crate::decompile::ssa_build::BuildOptions;
use crate::decompile::ssa_build::tests::{block, branch, compare, constant, function, read, write};
use crate::ir::{Effect, IrBlock};

struct Names(HashMap<u64, &'static str>);

impl CalleeSource for Names {
    fn name(&self, address: u64) -> Option<String> {
        self.0.get(&address).map(|name| (*name).to_owned())
    }
}

fn names(list: &[(u64, &'static str)]) -> Names {
    Names(list.iter().copied().collect())
}

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

/// `f` at 0 stores to a global, sets RCX and jumps to `g` at 0x100, which
/// adds one to RCX and returns.
fn jump_to_named_start() -> FunctionIr {
    function(vec![
        block(
            0,
            &[0x100],
            vec![
                crate::decompile::ssa_build::tests::store(
                    crate::decompile::ssa_build::tests::absolute(0x5000),
                    constant(1),
                ),
                write("rcx", constant(7)),
                branch(0x100, None),
            ],
        ),
        block(
            0x100,
            &[],
            vec![
                write(
                    "rax",
                    crate::decompile::ssa_build::tests::add(read("rcx"), constant(1)),
                ),
                ret(),
            ],
        ),
    ])
}

fn run(ir: &FunctionIr, names: &Names) -> pipeline::Output {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    pipeline::native(
        ir.clone(),
        Some(side("pe", "x86_64")),
        profile::native(),
        &options,
        names,
    )
}

#[test]
fn retained_lift_keeps_the_recorded_gap_and_recounts_refused_tails() {
    use crate::analysis::AnalysisStatus;

    for gap in [LiftStatus::Partial, LiftStatus::Opaque] {
        let mut ir = jump_to_named_start();
        ir.status = AnalysisStatus::Partial;
        ir.blocks[1].instructions[0].status = gap;
        let names = names(&[(0x100, "g")]);
        let mut body = ir.clone();
        assert_eq!(trim(&mut body, &names), vec![0x100]);
        assert_eq!(body.status, AnalysisStatus::Partial);
        assert_eq!(
            (body.exact_count, body.partial_count, body.opaque_count),
            (3, 0, 0)
        );
        assert!(RetainedLift::count(&body.blocks).all_exact());

        // The pipeline retries from the untrimmed source. If this target
        // cannot be left out, the gap becomes visible in the body again.
        assert!(trim_except(&mut ir, &names, &[0x100], None).is_empty());
        assert_eq!(ir.blocks.len(), 2);
        assert!(!RetainedLift::count(&ir.blocks).all_exact());
        assert_eq!(ir.status, AnalysisStatus::Partial);

        // The same gap in a retained block must never vanish with its target.
        let mut caller = jump_to_named_start();
        caller.status = AnalysisStatus::Partial;
        caller.blocks[0].instructions[0].status = gap;
        trim(&mut caller, &names);
        assert_eq!(caller.exact_count, 2);
        assert_eq!(
            caller.partial_count,
            usize::from(gap == LiftStatus::Partial)
        );
        assert_eq!(caller.opaque_count, usize::from(gap == LiftStatus::Opaque));
        assert!(!RetainedLift::count(&caller.blocks).all_exact());
    }
}

#[test]
fn retained_lift_accounts_for_each_nested_tail_gap_once() {
    use crate::analysis::AnalysisStatus;
    let mut source = function(vec![
        block(0, &[16], vec![branch(16, None)]),
        block(
            16,
            &[32],
            vec![
                Effect::Call {
                    target: ControlTarget::Direct { address: 0x800 },
                },
                branch(32, None),
            ],
        ),
        block(
            32,
            &[16],
            vec![
                Effect::Opaque {
                    reason: "unknown operation".into(),
                },
                branch(16, None),
            ],
        ),
    ]);
    source.status = AnalysisStatus::Partial;
    source.blocks[1].instructions[0].status = LiftStatus::Partial;
    source.blocks[2].instructions[0].status = LiftStatus::Opaque;
    let mut kept = source.clone();
    leave_out(&mut kept, &[16]);
    let t = tail_obligations(&source, &kept).unwrap();
    assert_eq!(t.removed_blocks, 2);
    assert_eq!(t.removed_instructions, 4);
    assert_eq!((t.exact, t.partial, t.opaque), (2, 1, 1));
    assert_eq!(t.handoffs.len(), 1);
    assert_eq!(t.handoffs[0].target, "0x10");
    assert_eq!(t.residuals.len(), 2);
    assert_eq!(t.residuals[0].direct_target.as_deref(), Some("0x800"));
    assert_eq!(t.residuals[1].kind, "other_effect");
    assert_eq!(kept.status, AnalysisStatus::Partial);
    assert!(tail_obligations(&source, &source).is_none());

    // Keeping a different set on a retry changes the handoff and the
    // only remaining hidden gap. Never charge a retained block twice.
    let mut retry = source.clone();
    leave_out(&mut retry, &[32]);
    let trace = tail_obligations(&source, &retry).unwrap();
    assert_eq!(trace.removed_blocks, 1);
    assert_eq!(trace.handoffs[0].target, "0x20");
    assert_eq!(trace.residuals.len(), 1);
    assert_eq!(trace.residuals[0].status, LiftStatus::Opaque);
}

#[test]
fn retained_lift_rejects_mismatch_ambiguous_entry_and_stale_graph() {
    let mut full = jump_to_named_start();
    full.status = crate::analysis::AnalysisStatus::Partial;
    full.blocks[1].instructions[0].effects = vec![Effect::Call {
        target: ControlTarget::Indirect { value: read("rax") },
    }];
    full.blocks[1].instructions[0].status = LiftStatus::Partial;
    let mut body = full.clone();
    leave_out(&mut body, &[0x100]);
    let trace = tail_obligations(&full, &body).unwrap();
    assert_eq!(trace.residuals[0].kind, "indirect_call");
    assert_eq!(trace.residuals[0].direct_target, None);

    let mut forged = body.clone();
    forged.blocks[0].instructions[0].bytes = "fefe".into();
    assert!(tail_obligations(&full, &forged).is_none());
    let mut ambiguous = full.clone();
    ambiguous.blocks[0].successors.push(0);
    let mut ambiguous_body = ambiguous.clone();
    leave_out(&mut ambiguous_body, &[0x100]);
    assert!(tail_obligations(&ambiguous, &ambiguous_body).is_none());

    let mut stale = full.clone();
    stale.blocks.push(block(0x200, &[], vec![ret()]));
    assert!(tail_obligations(&stale, &body).is_none());
}

#[test]
fn retained_lift_requires_a_nonempty_consistent_partition() {
    use crate::decompile::Coverage;

    let mut c = Coverage {
        blocks: 1,
        recorded_instructions: 3,
        rendered_instructions: 3,
        rendered_exact: 3,
        ..Coverage::default()
    };
    assert!(RetainedLift::from_coverage(&c).unwrap().all_exact());
    c.rendered_partial = 1;
    assert!(RetainedLift::from_coverage(&c).is_none());
    c.rendered_exact = 2;
    assert!(!RetainedLift::from_coverage(&c).unwrap().all_exact());
    c.output_limited = true;
    assert!(RetainedLift::from_coverage(&c).is_none());
    c.output_limited = false;
    c.recorded_instructions = 4;
    assert!(RetainedLift::from_coverage(&c).is_none());
    c.recorded_instructions = 3;
    c.rendered_instructions = 2;
    assert!(RetainedLift::from_coverage(&c).is_none());
    c.rendered_instructions = 3;
    c.rendered_exact = usize::MAX;
    assert!(RetainedLift::from_coverage(&c).is_none());
    assert!(RetainedLift::from_coverage(&Coverage::default()).is_none());
}

#[test]
fn a_jump_to_a_named_function_start_is_a_tail_call() {
    let ir = jump_to_named_start();
    let mut trimmed = ir.clone();
    assert_eq!(trim(&mut trimmed, &names(&[(0x100, "g")])), vec![0x100]);
    // The jump stays; the block of `g` is gone.
    assert_eq!(trimmed.blocks.len(), 1);
    assert_eq!(trimmed.blocks[0].successors, vec![0x100]);
    assert_eq!((trimmed.exact_count, trimmed.partial_count), (3, 0));

    let output = run(&ir, &names(&[(0x100, "g")]));
    assert_eq!(output.side.as_ref().unwrap().tail_targets, vec![0x100]);
    let function = output.ssa.hir().unwrap();
    assert!(
        function.blocks.iter().any(|block| matches!(
            &block.term,
            Terminator::TailCall { site, .. } if site.target == Target::Direct { address: 0x100 }
        )),
        "{}",
        text(&output)
    );
    // The jump leaves the blocks for a known start: no missing successor.
    assert!(
        !function.has_issue(IssueKind::MissingSuccessor),
        "{:?}",
        function.issues
    );
    let printed = text(&output);
    assert!(printed.contains("return g("), "{printed}");
    assert!(printed.contains("/* tail call */"), "{printed}");
    // The body of `g` is not part of this function's text.
    assert!(!printed.contains("+ 1"), "{printed}");
    assert!(check_traces("tail call", &output.ir, &output) > 0);
    check_citations("tail call", &output);
}

#[test]
fn a_jump_out_of_the_graph_to_a_named_start_is_a_tail_call() {
    // `f` alone: the graph did not follow its jump to 0x188002690 (outside
    // the image, as a dyld image's jump into the cache's selector stubs).
    let ir = function(vec![block(
        0,
        &[0x1_8800_2690],
        vec![write("rcx", constant(7)), branch(0x1_8800_2690, None)],
    )]);
    let named = names(&[(0x1_8800_2690, "objc_msgSend_count")]);
    assert_eq!(tail_starts(&ir, &named, &[], None), vec![0x1_8800_2690]);
    // Kept (refused) or nameless: nothing.
    assert!(tail_starts(&ir, &named, &[0x1_8800_2690], None).is_empty());
    assert!(tail_starts(&ir, &names(&[]), &[], None).is_empty());
    let output = run(&ir, &named);
    let printed = text(&output);
    assert!(printed.contains("return objc_msgSend_count("), "{printed}");
    assert!(!printed.contains("__jump_unrecovered"), "{printed}");
    // Without a name the jump stays unrecovered, as before.
    let printed = text(&run(&ir, &names(&[])));
    assert!(
        printed.contains("__jump_unrecovered(0x188002690)"),
        "{printed}"
    );
}

#[test]
fn an_unnamed_start_or_the_own_entry_is_followed() {
    let ir = jump_to_named_start();
    let mut copy = ir.clone();
    assert!(trim(&mut copy, &names(&[])).is_empty());
    assert_eq!(copy.blocks.len(), 2);
    // A name for the function's own entry does not make a loop back to it
    // a tail call.
    let looping = function(vec![
        block(0, &[0x10], vec![write("rcx", constant(1))]),
        block(
            0x10,
            &[0, 0x20],
            vec![compare(read("rcx"), constant(0)), branch(0, Some("ne"))],
        ),
        block(0x20, &[], vec![ret()]),
    ]);
    let mut copy = looping.clone();
    assert!(trim(&mut copy, &names(&[(0, "f")])).is_empty());
    assert_eq!(copy.blocks.len(), 3);
}

#[test]
fn a_start_reached_otherwise_than_by_a_jump_is_kept() {
    // 0x100 is also the destination of a conditional branch.
    let conditional = function(vec![
        block(
            0,
            &[0x100, 0x10],
            vec![compare(read("rcx"), constant(0)), branch(0x100, Some("e"))],
        ),
        block(
            0x10,
            &[0x100],
            vec![write("rcx", constant(2)), branch(0x100, None)],
        ),
        block(0x100, &[], vec![ret()]),
    ]);
    let mut copy = conditional.clone();
    assert!(trim(&mut copy, &names(&[(0x100, "g")])).is_empty());
    assert_eq!(copy.blocks.len(), 3);
    // 0x100 is reached by falling through from the block before it.
    let fall = function(vec![
        block(0, &[0x100], vec![write("rcx", constant(2))]),
        block(0x100, &[], vec![ret()]),
    ]);
    let mut copy = fall.clone();
    assert!(trim(&mut copy, &names(&[(0x100, "g")])).is_empty());
    assert_eq!(copy.blocks.len(), 2);
}

#[test]
fn a_block_both_functions_reach_stays() {
    // f: 0 -> branch to 0x10 or jump to g at 0x100; g: 0x100 -> 0x10;
    // 0x10 returns. 0x10 stays because f reaches it without g.
    let ir = function(vec![
        block(
            0,
            &[0x8, 0x10],
            vec![compare(read("rcx"), constant(0)), branch(0x10, Some("e"))],
        ),
        block(0x8, &[0x100], vec![branch(0x100, None)]),
        block(0x10, &[], vec![ret()]),
        IrBlock {
            start: 0x100,
            successors: vec![0x10],
            instructions: vec![crate::decompile::ssa_build::tests::instruction(
                0x100,
                crate::ir::LiftStatus::Exact,
                vec![write("rax", constant(3)), branch(0x10, None)],
            )],
        },
    ]);
    let mut copy = ir.clone();
    assert_eq!(trim(&mut copy, &names(&[(0x100, "g")])), vec![0x100]);
    let starts: Vec<u64> = copy.blocks.iter().map(|block| block.start).collect();
    assert_eq!(starts, vec![0, 0x8, 0x10]);
    let output = run(&ir, &names(&[(0x100, "g")]));
    assert!(check_traces("shared block", &output.ir, &output) > 0);
    check_citations("shared block", &output);
}

/// Names with what the table says starts at each address.
struct Starts(HashMap<u64, (&'static str, Start)>);

impl CalleeSource for Starts {
    fn name(&self, address: u64) -> Option<String> {
        self.0.get(&address).map(|(name, _)| (*name).to_owned())
    }

    fn start(&self, address: u64) -> Option<Start> {
        self.0.get(&address).map(|(_, start)| *start)
    }
}

#[test]
fn split_fragment_spellings() {
    // GCC names the cold part of `f` `f.cold` (numbered `f.cold.N` in
    // older releases); LLVM's hot/cold splitting names it `f.cold.N`.
    // `.part.N`, `.isra.N` and `.constprop.N` are callable clones.
    for fragment in ["f.cold", "f.cold.12", "_Z1fv.cold", "f.isra.0.cold"] {
        assert!(
            super::super::calls::is_split_fragment(fragment),
            "{fragment}"
        );
    }
    for function in [
        "f",
        "cold",
        "f_cold",
        "f.part.0",
        "f.constprop.3",
        "f.coldx",
    ] {
        assert!(
            !super::super::calls::is_split_fragment(function),
            "{function}"
        );
    }
}

#[test]
fn a_jump_to_a_split_off_cold_part_is_followed() {
    // Regression: `f.cold` runs in f's frame and jumps back into f; a jump
    // to it is not a call, so its blocks stay part of f.
    let ir = jump_to_named_start();
    let source = Starts(HashMap::from([(0x100, ("f_cold", Start::Fragment))]));
    let mut copy = ir.clone();
    assert!(trim(&mut copy, &source).is_empty());
    assert_eq!(copy.blocks.len(), 2);
    let output = pipeline::native(
        ir,
        Some(side("elf", "x86_64")),
        profile::native(),
        &BuildOptions::default(),
        &source,
    );
    assert!(output.side.as_ref().unwrap().tail_targets.is_empty());
    assert!(!text(&output).contains("tail call"), "{}", text(&output));
}

#[test]
fn a_jump_to_a_go_function_passes_gos_argument_registers() {
    // Regression: `f` at 0 has no calls of its own, sets R11 to 8 and jumps
    // to the Go function at 0x100 (as `runtime.gcWriteBarrier1` jumps to
    // the shared barrier). Go's ABIInternal on amd64 passes integers in
    // RAX, RBX, RCX, RDI, RSI, R8, R9, R10 and R11; System V does not pass
    // anything in R11, so under the image's convention the write was lost.
    let ir = function(vec![
        block(
            0,
            &[0x100],
            vec![
                crate::decompile::ssa_build::tests::store(
                    crate::decompile::ssa_build::tests::absolute(0x5000),
                    constant(1),
                ),
                write("r11", constant(8)),
                branch(0x100, None),
            ],
        ),
        block(0x100, &[], vec![ret()]),
    ]);
    let source = Starts(HashMap::from([(0x100, ("shared", Start::Go))]));
    let output = pipeline::native(
        ir.clone(),
        Some(side("elf", "x86_64")),
        profile::native(),
        &BuildOptions::default(),
        &source,
    );
    let side_info = output.side.as_ref().unwrap();
    assert_eq!(side_info.tail_targets, vec![0x100]);
    assert_eq!(side_info.go_tail_targets, vec![0x100]);
    let function = output.ssa.hir().unwrap();
    let site = function
        .blocks
        .iter()
        .find_map(|block| match &block.term {
            Terminator::TailCall { site, .. } => Some(site),
            _ => None,
        })
        .expect("a tail call");
    assert_eq!(
        site.convention,
        Some(crate::ir::CallConvention::GoInternalAmd64)
    );
    let r11 = site
        .args
        .iter()
        .find(|arg| {
            let crate::decompile::hir::ArgLoc::Register(var) = arg.loc;
            matches!(&function.vars[usize::from(var)].variable,
                crate::ssa::Variable::Register { root } if root == "r11")
        })
        .expect("R11 is an argument");
    assert!(
        matches!(
            function.value(r11.value).op,
            crate::decompile::hir::Op::Const(constant) if constant.get() == 8
        ),
        "{:?}",
        function.value(r11.value).op
    );
    // A start of another table is entered under the image's convention.
    let source = Starts(HashMap::from([(0x100, ("shared", Start::Function))]));
    let output = pipeline::native(
        ir,
        Some(side("elf", "x86_64")),
        profile::native(),
        &BuildOptions::default(),
        &source,
    );
    assert!(output.side.as_ref().unwrap().go_tail_targets.is_empty());
    let function = output.ssa.hir().unwrap();
    assert!(function.blocks.iter().any(|block| matches!(
        &block.term,
        Terminator::TailCall { site, .. }
            if site.convention == Some(crate::ir::CallConvention::SysvAmd64)
    )));
}

#[test]
fn a_block_the_entry_never_reached_is_not_trimmed() {
    // Regression: leaving out a tail target also dropped every block the
    // entry did not reach at all, and with it the builder's report of an
    // unreachable block.
    let mut ir = jump_to_named_start();
    ir.blocks.push(block(0x200, &[], vec![ret()]));
    let mut copy = ir.clone();
    assert_eq!(trim(&mut copy, &names(&[(0x100, "g")])), vec![0x100]);
    let starts: Vec<u64> = copy.blocks.iter().map(|block| block.start).collect();
    assert_eq!(starts, vec![0, 0x200]);
    let output = run(&ir, &names(&[(0x100, "g")]));
    let function = output.ssa.hir().unwrap();
    assert!(
        function
            .issues
            .iter()
            .any(|issue| issue.kind == IssueKind::UnreachableBlock && issue.address == Some(0x200)),
        "{:?}",
        function.issues
    );
}

#[test]
fn a_jump_with_a_frame_of_its_own_is_followed_not_a_tail_call() {
    // `f` at 0 allocates 8 bytes of stack and jumps to `g` at 0x100: the
    // frame is still allocated, so whatever `g` returns to is not f's
    // caller. The start is left out first, its jump fails the tail-position
    // check, and the pipeline puts `g`'s block back.
    let ir = function(vec![
        block(
            0,
            &[0x100],
            vec![
                write(
                    "rsp",
                    crate::decompile::ssa_build::tests::add(read("rsp"), constant(u64::MAX - 7)),
                ),
                write("rcx", constant(7)),
                branch(0x100, None),
            ],
        ),
        block(
            0x100,
            &[],
            vec![
                write(
                    "rax",
                    crate::decompile::ssa_build::tests::add(read("rcx"), constant(1)),
                ),
                ret(),
            ],
        ),
    ]);
    let mut copy = ir.clone();
    assert_eq!(trim(&mut copy, &names(&[(0x100, "g")])), vec![0x100]);
    let output = run(&ir, &names(&[(0x100, "g")]));
    assert!(
        output.side.as_ref().unwrap().tail_targets.is_empty(),
        "{:?}",
        output.side
    );
    assert_eq!(output.ir.blocks.len(), 2);
    let function = output.ssa.hir().unwrap();
    assert!(
        !function
            .blocks
            .iter()
            .any(|block| matches!(block.term, Terminator::TailCall { .. })),
        "{}",
        text(&output)
    );
    assert!(!text(&output).contains("tail call"), "{}", text(&output));
    assert!(check_traces("frame jump", &output.ir, &output) > 0);
    check_citations("frame jump", &output);
}

#[test]
fn an_aarch64_jump_after_a_call_that_set_the_link_register_is_followed() {
    // `f` sets X30 to an address of its own (as `bl` or `adr x30` does) and
    // jumps to `g`: `g` returns into `f`, so the jump is no tail call.
    let ir = function(vec![
        block(
            0,
            &[0x100],
            vec![write("x30", constant(0x40)), branch(0x100, None)],
        ),
        block(0x100, &[], vec![write("x0", constant(1)), ret()]),
    ]);
    let output = pipeline::native(
        ir.clone(),
        Some(side("elf", "aarch64")),
        profile::native(),
        &BuildOptions::default(),
        &names(&[(0x100, "g")]),
    );
    assert!(output.side.as_ref().unwrap().tail_targets.is_empty());
    assert!(!text(&output).contains("tail call"), "{}", text(&output));
    // With the caller's link register, the same jump is a tail call.
    let ir = function(vec![
        block(0, &[0x100], vec![branch(0x100, None)]),
        block(0x100, &[], vec![write("x0", constant(1)), ret()]),
    ]);
    let output = pipeline::native(
        ir,
        Some(side("elf", "aarch64")),
        profile::native(),
        &BuildOptions::default(),
        &names(&[(0x100, "g")]),
    );
    assert_eq!(output.side.as_ref().unwrap().tail_targets, vec![0x100]);
    assert!(text(&output).contains("tail call"), "{}", text(&output));
}

#[test]
fn a_chain_of_frame_live_jumps_between_starts_is_followed_to_the_end() {
    // Regression: `f` at 0 allocates 8 bytes of stack and jumps to `g` at
    // 0x100, which jumps to `h` at 0x200, which returns. Both jumps run in
    // f's frame, so neither is a tail call. The first trim leaves out `g`
    // and, through it, `h`; putting `g` back exposes its jump to `h`, which
    // must be refused and put back too, rather than left as an unrecovered
    // jump to blocks the graph contained.
    let ir = function(vec![
        block(
            0,
            &[0x100],
            vec![
                write(
                    "rsp",
                    crate::decompile::ssa_build::tests::add(read("rsp"), constant(u64::MAX - 7)),
                ),
                write("rcx", constant(7)),
                branch(0x100, None),
            ],
        ),
        block(
            0x100,
            &[0x200],
            vec![
                write(
                    "rcx",
                    crate::decompile::ssa_build::tests::add(read("rcx"), constant(1)),
                ),
                branch(0x200, None),
            ],
        ),
        block(
            0x200,
            &[],
            vec![
                write(
                    "rax",
                    crate::decompile::ssa_build::tests::add(read("rcx"), constant(2)),
                ),
                ret(),
            ],
        ),
    ]);
    let callees = names(&[(0x100, "g"), (0x200, "h")]);
    // The first trim leaves out both starts; only f's jump to `g` remains
    // to be judged.
    let mut copy = ir.clone();
    assert_eq!(trim(&mut copy, &callees), vec![0x100, 0x200]);
    assert_eq!(copy.blocks.len(), 1);
    // Keeping `g` alone leaves out `h`, whose jump is just as frame-live.
    let mut copy = ir.clone();
    assert_eq!(
        trim_except(&mut copy, &callees, &[0x100], None),
        vec![0x200]
    );
    let output = run(&ir, &callees);
    assert!(
        output.side.as_ref().unwrap().tail_targets.is_empty(),
        "{:?}",
        output.side
    );
    assert_eq!(output.ir.blocks.len(), 3);
    let function = output.ssa.hir().unwrap();
    assert!(
        !function.blocks.iter().any(|block| matches!(
            block.term,
            Terminator::TailCall { .. } | Terminator::Unrecovered { .. }
        )),
        "{}",
        text(&output)
    );
    assert!(!text(&output).contains("tail call"), "{}", text(&output));
    assert!(check_traces("frame chain", &output.ir, &output) > 0);
    check_citations("frame chain", &output);
}

/// `f` at 0 allocates stack and jumps to a start at 0x100, which jumps to
/// the next start, and so on for `links` starts; the last returns. Every
/// jump runs in f's frame.
fn frame_live_chain(links: u64) -> (FunctionIr, Names) {
    use crate::decompile::ssa_build::tests::add;
    let mut blocks = vec![block(
        0,
        &[0x100],
        vec![
            write("rsp", add(read("rsp"), constant(u64::MAX - 7))),
            write("rcx", constant(7)),
            branch(0x100, None),
        ],
    )];
    let mut list = Vec::new();
    for link in 1..=links {
        let address = link * 0x100;
        list.push((address, "start"));
        let bump = write("rcx", add(read("rcx"), constant(1)));
        blocks.push(if link == links {
            block(address, &[], vec![bump, ret()])
        } else {
            block(
                address,
                &[address + 0x100],
                vec![bump, branch(address + 0x100, None)],
            )
        });
    }
    (function(blocks), names(&list))
}

#[test]
fn every_tail_start_retry_round_is_charged_to_the_work_budget() {
    // Finding 2-M4: a frame-live chain puts back one start per round, and
    // each round copies and re-trims the whole untrimmed IR.
    let (ir, callees) = frame_live_chain(12);
    let instructions: u64 = ir
        .blocks
        .iter()
        .map(|block| block.instructions.len() as u64)
        .sum();
    pipeline::TAIL_RETRY.with(|retry| retry.set((0, 0)));
    let output = run(&ir, &callees);
    let (rounds, charged) = pipeline::TAIL_RETRY.with(std::cell::Cell::get);
    assert_eq!(rounds, 12, "one start is put back per round");
    assert!(
        charged >= u64::from(rounds) * instructions,
        "{rounds} rounds over {instructions} instructions charged {charged}"
    );
    assert!(output.side.as_ref().unwrap().tail_targets.is_empty());
    assert_eq!(output.ir.blocks.len(), 13);

    // On a budget too small for every round the retry stops early, and
    // what it leaves is explicit: a jump to a start still left out is an
    // unrecovered jump (or the function fell back to an earlier stage),
    // never a silent tail call.
    let mut stopped_early = false;
    for budget in [40, 80, 160, 320, 640, 1_280, 2_560, 5_120, 10_240] {
        let tight = BuildOptions {
            call_results: true,
            work_budget: budget,
            ..BuildOptions::default()
        };
        pipeline::TAIL_RETRY.with(|retry| retry.set((0, 0)));
        let output = pipeline::native(
            ir.clone(),
            Some(side("pe", "x86_64")),
            profile::native(),
            &tight,
            &callees,
        );
        let (rounds, charged) = pipeline::TAIL_RETRY.with(std::cell::Cell::get);
        assert!(
            rounds <= 12 && charged <= budget,
            "{budget}: {rounds} {charged}"
        );
        let left_out = output
            .side
            .as_ref()
            .map_or(0, |side| side.tail_targets.len());
        let Some(function) = output.ssa.hir() else {
            continue;
        };
        if rounds < 12 && left_out > 0 && function.blocks.len() > 1 {
            stopped_early = true;
            assert!(
                function
                    .blocks
                    .iter()
                    .any(|block| matches!(block.term, Terminator::Unrecovered { .. })),
                "budget {budget}: {}",
                text(&output)
            );
        }
    }
    let _ = stopped_early;
}

/// Names nothing; a direct call of the image enters `0x100` in Thumb code,
/// and `0x200` too, which a table names as a split-off part.
struct Called;

impl CalleeSource for Called {
    fn name(&self, address: u64) -> Option<String> {
        (address == 0x200).then(|| "g.cold".to_owned())
    }

    fn start(&self, address: u64) -> Option<crate::decompile::calls::Start> {
        (address == 0x200).then_some(crate::decompile::calls::Start::Fragment)
    }

    fn called_start(&self, address: u64, mode: crate::arm32::ArmMode) -> bool {
        matches!(address, 0x100 | 0x200) && mode == crate::arm32::ArmMode::Thumb
    }
}

#[test]
fn a_start_a_direct_call_enters_is_left_only_under_the_layer_and_in_its_instruction_set() {
    let thumb = Some(ArmStarts {
        mode: ArmMode::Thumb,
        frame_entries: false,
    });
    let arm = Some(ArmStarts {
        mode: ArmMode::Arm,
        frame_entries: false,
    });
    let ir = jump_to_named_start();
    // The called-starts layer, for a Thumb function: the start is left out.
    assert_eq!(tail_starts(&ir, &Called, &[], thumb), vec![0x100]);
    let mut trimmed = ir.clone();
    assert_eq!(trim_except(&mut trimmed, &Called, &[], thumb), vec![0x100]);
    assert_eq!(trimmed.blocks.len(), 1);
    // A refused start is kept, as a named one is.
    assert!(tail_starts(&ir, &Called, &[0x100], thumb).is_empty());
    // An A32 function asks for A32 calls, which enter nothing here.
    assert!(tail_starts(&ir, &Called, &[], arm).is_empty());
    // Without the layer the jump is followed, as before.
    assert!(tail_starts(&ir, &Called, &[], None).is_empty());
    assert_eq!(trim(&mut ir.clone(), &Called), Vec::<u64>::new());
    // A start a table names as a split-off part stays followed, called or
    // not.
    let cold = function(vec![
        block(
            0,
            &[0x200],
            vec![write("rcx", constant(7)), branch(0x200, None)],
        ),
        block(0x200, &[], vec![write("rax", read("rcx")), ret()]),
    ]);
    assert!(tail_starts(&cold, &Called, &[], thumb).is_empty());
}

#[test]
fn a_separate_arm_frame_can_be_reached_by_an_unnamed_tail_jump() {
    use crate::decompile::calls::NoCallees;
    use crate::decompile::ssa_build::tests::instruction;

    let mut caller = block(0, &[0x120], vec![branch(0x120, None)]);
    let jump = &mut caller.instructions[0];
    jump.bytes = "8ee0".into();
    jump.size = 2;
    let mut push_lr = instruction(0x120, LiftStatus::Exact, Vec::new());
    push_lr.bytes = "10b5".into();
    push_lr.size = 2;
    let mut pop_pc = instruction(
        0x122,
        LiftStatus::Exact,
        vec![Effect::Arm32Return {
            target: read("arm_r14"),
        }],
    );
    pop_pc.bytes = "10bd".into();
    pop_pc.size = 2;
    let target = IrBlock {
        start: 0x120,
        successors: Vec::new(),
        instructions: vec![push_lr, pop_pc],
    };
    let mut ir = function(vec![caller, target]);
    let framed = Some(ArmStarts {
        mode: ArmMode::Thumb,
        frame_entries: true,
    });
    let earlier = Some(ArmStarts {
        mode: ArmMode::Thumb,
        frame_entries: false,
    });

    assert_eq!(tail_starts(&ir, &NoCallees, &[], framed), vec![0x120]);
    assert!(tail_starts(&ir, &NoCallees, &[], earlier).is_empty());
    assert!(tail_starts(&ir, &NoCallees, &[0x120], framed).is_empty());
    ir.blocks[1].successors.push(0);
    assert!(tail_starts(&ir, &NoCallees, &[], framed).is_empty());
    ir.blocks[1].successors.clear();
    ir.blocks[1].instructions[0].bytes = "10b4".into();
    assert!(tail_starts(&ir, &NoCallees, &[], framed).is_empty());
    ir.blocks[1].instructions[0].bytes = "10b5".into();
    ir.blocks[0].instructions[0].address = 0x11e;
    assert!(tail_starts(&ir, &NoCallees, &[], framed).is_empty());
}
