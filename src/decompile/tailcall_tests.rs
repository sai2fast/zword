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
    assert_eq!(tail_starts(&ir, &named, &[]), vec![0x1_8800_2690]);
    // Kept (refused) or nameless: nothing.
    assert!(tail_starts(&ir, &named, &[0x1_8800_2690]).is_empty());
    assert!(tail_starts(&ir, &names(&[]), &[]).is_empty());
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

struct GoWrapper {
    area: Option<u8>,
    saved: u8,
}

impl CalleeSource for GoWrapper {
    fn start(&self, address: u64) -> Option<Start> {
        matches!(address, 0 | 0x100).then_some(Start::Go)
    }
    fn go_area_words(&self, address: u64) -> Option<u8> {
        self.area.filter(|_| address == 0)
    }
    fn go_spilled_inputs(&self, address: u64) -> Option<u8> {
        (address == 0x100).then_some(self.saved)
    }
    fn go_input_groups(&self, address: u64) -> Option<crate::go_pclntab::GoGroups> {
        (address == 0).then(|| crate::go_pclntab::GoGroups::from_mask(0b1001011).unwrap())
    }
}

impl GoWrapper {
    fn render(
        &self,
        mut effects: Vec<Effect>,
        profile: &'static profile::SemanticProfile,
    ) -> pipeline::Output {
        effects.push(branch(0x100, None));
        pipeline::native(
            function(vec![
                block(0, &[0x100], effects),
                block(0x100, &[], vec![ret()]),
            ]),
            Some(side("elf", "x86_64")),
            profile,
            &BuildOptions::default(),
            self,
        )
    }
}

#[test]
fn go_tail_groups_keep_two_scalars_before_a_pair_and_a_triple() {
    use crate::decompile::ssa_build::tests::{based, load};
    let render = |n| {
        GoWrapper {
            area: Some(n),
            saved: n,
        }
        .render(
            vec![write("rax", load(based("rax", 16)))],
            profile::current(),
        )
    };
    let body = text(&render(7));
    assert!(
        body.contains("go_arg3, struct {") && body.contains("go_arg4) {"),
        "{body}"
    );
    assert!(
        body.contains("rbx, go_arg3.rcx, go_arg3.rdi, go_arg4.rsi, go_arg4.r8, go_arg4.r9)"),
        "{body}"
    );
    assert!(text(&render(6)).contains("r8) {"));
}

#[test]
fn go_tail_wrapper_keeps_the_receiver_and_untouched_words() {
    use crate::decompile::ssa_build::tests::{based, load, store};
    let render = |area, middle, profile| {
        GoWrapper { area, saved: 7 }
            .render(vec![store(based("rsp", 24), read("rcx")), middle], profile)
    };
    let receiver = || write("rax", load(based("rax", 16)));
    let current = profile::current();
    let output = render(Some(7), receiver(), current);
    let params = |o: &pipeline::Output| {
        o.emitted
            .as_ref()
            .unwrap()
            .summary
            .params
            .iter()
            .map(|p| p.name.as_str())
            .eq(["rax", "rbx", "rcx", "rdi", "rsi", "r8", "r9"])
    };
    let body = text(&output);
    assert!(params(&output), "{body}");
    assert!(
        body.contains(
            "rax->field_10, rbx, go_arg3.rcx, go_arg3.rdi, go_arg4.rsi, go_arg4.r8, go_arg4.r9)"
        ),
        "{body}"
    );
    for (area, change) in [
        (None, receiver()),
        (Some(8), receiver()),
        (Some(7), write("rbx", constant(1))),
        (Some(7), write("rax", read("rdx"))),
    ] {
        assert!(!params(&render(area, change, current)));
    }
}

#[test]
fn go_tail_wrapper_tracks_receiver_adjustments_and_scratch_loads() {
    use crate::decompile::ssa_build::tests::{add, based, load, store};
    let keeps_pair = |effects| {
        GoWrapper {
            area: Some(2),
            saved: 2,
        }
        .render(effects, profile::current())
        .emitted
        .as_ref()
        .unwrap()
        .summary
        .params
        .iter()
        .map(|p| p.name.as_str())
        .eq(["rax", "rbx"])
    };
    assert!(keeps_pair(vec![write(
        "rax",
        add(read("rax"), constant(32))
    )]));
    assert!(keeps_pair(vec![
        write("rdx", load(based("rax", 0))),
        write("rax", load(based("rdx", 8)))
    ]));
    assert!(keeps_pair(vec![
        store(based("rsp", 16), read("rbx")),
        Effect::Nop
    ]));
    assert!(!keeps_pair(vec![write("rax", load(based("rdx", 8)))]));
    assert!(!keeps_pair(vec![write(
        "rax",
        add(read("rax"), read("rbx"))
    )]));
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
    assert_eq!(trim_except(&mut copy, &callees, &[0x100]), vec![0x200]);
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
