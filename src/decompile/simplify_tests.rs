//! Simplification of whole functions.
//!
//! The reference is always the function before the pass, run by the
//! evaluator from the same initial state: every store, call and exit, and
//! every value an exit observes, must reappear afterwards. Structural
//! expectations (which value a branch tests, which instructions a value
//! cites) are written out by hand from the instructions of each fixture.

use std::collections::BTreeMap;

use super::*;
use crate::decompile::dom::tests::Rng;
use crate::decompile::eval::{self, FlagsValue, HirError, V};
use crate::decompile::hir::{self, Elimination, Fate, RetLoc, Target};
use crate::decompile::listing;
use crate::decompile::profile;
use crate::decompile::rules::tests::{Sketch, returned, rules_only};
use crate::decompile::ssa_build::tests::{
    Generator, add, based, block, branch, call, compare, constant, function, instruction,
    legacy_fixtures, load, location, options, read, read_bits, shaped_fixtures, store,
    straight_line, write,
};
use crate::decompile::ssa_build::{self, BuildOptions};
use crate::ir::{
    Aarch64Condition, Arm32Condition, CallConvention, Effect, FunctionIr, IrBlock, LiftStatus,
    SelectCondition, Value as IrValue,
};

fn built(ir: &FunctionIr, observe_all_exits: bool) -> Function {
    ssa_build::build(ir, &options(observe_all_exits))
        .unwrap_or_else(|error| panic!("{error:?}"))
        .function
}

fn simplified(before: &Function) -> (Function, Stats) {
    let mut after = before.clone();
    let stats = run(&mut after, &Options::default());
    (after, stats)
}

fn text(ir: &FunctionIr, function: &Function) -> String {
    listing::render(ir, function, profile::native()).text()
}

/// Instructions some value other than a phi cites.
fn cited(function: &Function) -> Vec<bool> {
    let mut cited = vec![false; function.insns.len()];
    for value in &function.values {
        if matches!(value.op, Op::Phi { .. }) {
            continue;
        }
        for &instruction in function.origins.members(value.origin) {
            cited[instruction as usize] = true;
        }
    }
    cited
}

/// The invariants every simplified function keeps, whatever the pass did.
fn check_structure(name: &str, before: &Function, after: &Function) {
    after
        .validate()
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    // Use counts and taint are those a fresh count gives.
    let mut recounted = after.clone();
    recounted.recount();
    assert_eq!(recounted.values, after.values, "{name}: stale counts");
    // Nothing dead is left: every value is read, is a root, or is listed.
    for (id, value) in after.values.iter().enumerate() {
        assert!(
            value.uses > 0 || after.is_root(id as ValueId),
            "{name}: v{id} {:?} is not read",
            value.op
        );
        assert!(
            (value.origin as usize) < after.origins.len(),
            "{name}: v{id} names an origin outside the table"
        );
    }
    // No instruction is lost silently: one that a value cited before and
    // none cites now is recorded as eliminated, and only such a one is.
    let (was, is) = (cited(before), cited(after));
    let mut control = vec![false; before.insns.len()];
    for block in &before.blocks {
        if block.insn_count > 0
            && matches!(
                block.term,
                Terminator::Branch { .. }
                    | Terminator::Return { .. }
                    | Terminator::IndirectJump { .. }
            )
        {
            control[(block.first_insn + block.insn_count - 1) as usize] = true;
        }
    }
    assert_eq!(before.insns.len(), after.insns.len());
    for (index, insn) in after.insns.iter().enumerate() {
        match insn.fate {
            Fate::Eliminated {
                reason: Elimination::Dead | Elimination::Forwarded,
            } => assert!(
                was[index] && !is[index] && !control[index],
                "{name}: instruction {index} is marked eliminated but is still cited"
            ),
            // A value merged into an equal one before its block was found
            // unreachable may still be cited through the survivor.
            Fate::Eliminated {
                reason: Elimination::NeverExecuted,
            } => {}
            fate => {
                assert_eq!(fate, before.insns[index].fate, "{name}: fate changed");
                assert!(
                    !was[index] || is[index] || control[index] || fate != Fate::Lowered,
                    "{name}: instruction {index} at {:#x} was lost silently",
                    insn.address
                );
            }
        }
    }
}

#[derive(Default)]
struct Tally {
    compared: usize,
    skipped: BTreeMap<String, usize>,
    placed_before: usize,
    placed_after: usize,
}

/// Trace before the pass against trace after it, from several initial
/// states, with exits that observe the default state and with exits that
/// observe every variable.
fn check_traces(name: &str, ir: &FunctionIr, seeds: std::ops::Range<u64>, tally: &mut Tally) {
    for observe_all in [false, true] {
        let before = built(ir, observe_all);
        let (after, stats) = simplified(&before);
        assert_eq!(stats.limit, None, "{name}");
        check_structure(name, &before, &after);
        if !observe_all {
            tally.placed_before += stats.placed_before;
            tally.placed_after += stats.placed_after;
        }
        for seed in seeds.clone() {
            let expected = match eval::run_hir(&before, seed, 48) {
                Ok(trace) => trace,
                Err(HirError::Unmodeled(eval::Unmodeled(what))) => {
                    *tally.skipped.entry(what).or_default() += 1;
                    continue;
                }
                Err(HirError::Invalid(what)) => panic!("{name}: invalid before: {what}"),
            };
            let actual = eval::run_hir(&after, seed, 48).unwrap_or_else(|error| {
                panic!(
                    "{name}, seed {seed}: after: {error:?}\n{}\n{}",
                    text(ir, &before),
                    text(ir, &after)
                )
            });
            eval::check_refines_hir(&expected, &actual).unwrap_or_else(|error| {
                panic!(
                    "{name}, seed {seed}, observe_all {observe_all}: {error}\n{}\n{}",
                    text(ir, &before),
                    text(ir, &after)
                )
            });
            tally.compared += 1;
        }
    }
}

#[test]
fn every_fixture_keeps_its_trace() {
    let mut tally = Tally::default();
    for (name, ir) in legacy_fixtures().iter().chain(&shaped_fixtures()) {
        check_traces(name, ir, 1..7, &mut tally);
    }
    eprintln!(
        "compared {}, skipped {:?}, placed values {} -> {}",
        tally.compared, tally.skipped, tally.placed_before, tally.placed_after
    );
    assert!(tally.compared >= 200, "{}", tally.compared);
    let skipped: usize = tally.skipped.values().sum();
    assert!(skipped <= 80, "{:?}", tally.skipped);
    assert!(tally.placed_after < tally.placed_before);
}

#[test]
fn random_programs_keep_their_trace() {
    let mut generator = Generator {
        rng: Rng(0x0051_3b1e),
    };
    let mut tally = Tally::default();
    for round in 0..500 {
        let ir = generator.function();
        check_traces(&format!("random program {round}"), &ir, 1..4, &mut tally);
    }
    eprintln!(
        "compared {}, skipped {:?}, placed values {} -> {}",
        tally.compared, tally.skipped, tally.placed_before, tally.placed_after
    );
    // 500 programs, 3 seeds, 2 exit modes: nearly all must be compared.
    assert!(tally.compared >= 2700, "{}", tally.compared);
    assert!(tally.placed_after < tally.placed_before);
}

#[test]
fn a_second_pass_finds_nothing_more() {
    for (name, ir) in legacy_fixtures().iter().chain(&shaped_fixtures()) {
        let (once, _) = simplified(&built(ir, false));
        let (twice, stats) = simplified(&once);
        assert_eq!(
            (
                stats.rewrites,
                stats.forwards,
                stats.merged,
                stats.constants
            ),
            (0, 0, 0, 0),
            "{name}: {:?}",
            stats
                .fired
                .iter()
                .enumerate()
                .filter(|(_, count)| **count > 0)
                .map(|(id, _)| rules::rule_name(id as RuleId))
                .collect::<Vec<_>>()
        );
        assert_eq!(twice.values, once.values, "{name}");
        assert_eq!(twice.blocks, once.blocks, "{name}");
    }
}

// IR fixtures written out instruction by instruction.

fn binary(op: BinaryOp, left: IrValue, right: IrValue, bits: u16) -> IrValue {
    IrValue::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits,
    }
}

fn set_flags(rule: FlagRule, op: BinaryOp, left: IrValue, right: IrValue, bits: u16) -> Effect {
    Effect::Flags {
        op,
        rule,
        left,
        right,
        bits,
    }
}

fn write_slice(root: &str, low: u8, bits: u8, value: IrValue, zero_upper: bool) -> Effect {
    Effect::Write {
        destination: location(root, low, bits),
        value,
        zero_extend_upper: zero_upper,
    }
}

fn small(value: u64, bits: u16) -> IrValue {
    IrValue::Constant { value, bits }
}

fn exact(address: u64, effects: Vec<Effect>) -> crate::ir::InstructionIr {
    instruction(address, LiftStatus::Exact, effects)
}

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

/// The value a return observes for a register.
fn observed(function: &Function, block: usize, root: &str) -> ValueId {
    let Terminator::Return { values, .. } = &function.blocks[block].term else {
        panic!("block {block} does not return");
    };
    values
        .iter()
        .find(|(loc, _)| function.var_name(loc.var()) == root)
        .unwrap_or_else(|| panic!("{root} is not observed"))
        .1
}

fn branch_condition(function: &Function, block: usize) -> ValueId {
    match &function.blocks[block].term {
        Terminator::Branch { cond, .. } => *cond,
        other => panic!("block {block} ends in {other:?}"),
    }
}

fn is_live_in(function: &Function, id: ValueId, root: &str) -> bool {
    matches!(function.value(id).op, Op::LiveIn(var) if function.var_name(var) == root)
}

fn constant_of(function: &Function, id: ValueId) -> Option<u128> {
    match function.value(id).op {
        Op::Const(constant) => Some(constant.get()),
        _ => None,
    }
}

/// A two-way function: `head` instructions, at consecutive addresses from
/// zero, end in a conditional branch to 0x40 and fall through to the next
/// address; both arms return.
fn two_way(head: Vec<crate::ir::InstructionIr>) -> FunctionIr {
    let next = head.len() as u64;
    assert_eq!(head.last().unwrap().address + 1, next);
    function(vec![
        IrBlock {
            start: 0,
            successors: vec![0x40, next],
            instructions: head,
        },
        block(next, &[], vec![ret()]),
        block(0x40, &[], vec![ret()]),
    ])
}

fn origin_addresses(function: &Function, id: ValueId) -> Vec<u64> {
    function
        .origins
        .members(function.value(id).origin)
        .iter()
        .map(|&instruction| function.insns[instruction as usize].address)
        .collect()
}

#[test]
fn a_compare_and_branch_become_one_relation_that_cites_both_instructions() {
    // 0x0: cmp rax, 0x18    0x1: jne 0x40
    let ir = two_way(vec![
        exact(0, vec![compare(read("rax"), constant(0x18))]),
        exact(1, vec![branch(0x40, Some("ne"))]),
    ]);
    let before = built(&ir, false);
    // As built: the branch tests a condition code on a flag tuple.
    assert!(matches!(
        before.value(branch_condition(&before, 0)).op,
        Op::Cond { .. }
    ));
    let (after, stats) = simplified(&before);
    check_structure("cmp jne", &before, &after);
    let cond = branch_condition(&after, 0);
    let value = after.value(cond);
    let Op::Cmp { pred, a, b } = value.op else {
        panic!("expected a comparison, found {:?}", value.op);
    };
    assert_eq!(pred, Pred::Ne);
    assert!(is_live_in(&after, a, "rax"));
    assert_eq!(constant_of(&after, b), Some(0x18));
    // The comparison came from the flag-setting instruction and the branch.
    assert_eq!(origin_addresses(&after, cond), [0, 1]);
    assert_eq!(value.rule, Some(rules::COND_RECIPE));
    assert_eq!(value.basis, Basis::Derived);
    assert!(!after.origins.truncated(value.origin));
    assert_eq!(stats.fired(rules::COND_RECIPE), 1);
    // No flag tuple survives: nothing else reads it.
    assert!(after.values.iter().all(|value| value.class != Class::Flags));
    assert_eq!(after.blocks[0].body, [cond]);
    // Neither instruction is recorded as eliminated: both are cited.
    assert_eq!(after.insns[0].fate, Fate::Lowered);
    assert_eq!(after.insns[1].fate, Fate::Lowered);
    // The listing line of the comparison carries the two-instruction
    // origin on its token and the lower address as its source.
    let listing = listing::render(&ir, &after, profile::native());
    let line = listing
        .lines
        .iter()
        .find(|line| line.text.contains("= ne(in_rax, 0x18)"))
        .unwrap_or_else(|| panic!("{}", listing.text()));
    assert_eq!(line.source.as_ref().unwrap().address, 0);
    assert_eq!(after.origins.members(line.tokens[0].origin).len(), 2);
    assert!(!line.tokens[0].origin_truncated);
}

#[test]
fn x86_conditions_follow_the_instruction_that_set_the_flags() {
    let cond_of = |head: Vec<crate::ir::InstructionIr>| {
        let ir = two_way(head);
        let before = built(&ir, false);
        let (after, _) = simplified(&before);
        check_structure("x86 condition", &before, &after);
        let cond = branch_condition(&after, 0);
        (after, cond)
    };
    // test eax, eax; je: the low half of rax is zero.
    let (after, cond) = cond_of(vec![
        exact(
            0,
            vec![set_flags(
                FlagRule::X86Logic,
                BinaryOp::And,
                read_bits("rax", 32),
                read_bits("rax", 32),
                32,
            )],
        ),
        exact(1, vec![branch(0x40, Some("e"))]),
    ]);
    let Op::Cmp {
        pred: Pred::Eq,
        a,
        b,
    } = after.value(cond).op
    else {
        panic!("{:?}", after.value(cond).op);
    };
    let Op::Extract { lo: 0, v } = after.value(a).op else {
        panic!("{:?}", after.value(a).op);
    };
    assert!(is_live_in(&after, v, "rax"));
    assert_eq!((after.value(a).bits, constant_of(&after, b)), (32, Some(0)));
    assert_eq!(origin_addresses(&after, cond), [0, 1]);

    // sub rax, rbx; jl: signed less-than of the operands before the
    // subtraction, not of the difference.
    let (after, cond) = cond_of(vec![
        exact(
            0,
            vec![
                write(
                    "rax",
                    binary(BinaryOp::Subtract, read("rax"), read("rbx"), 64),
                ),
                set_flags(
                    FlagRule::X86Subtract,
                    BinaryOp::Subtract,
                    read("rax"),
                    read("rbx"),
                    64,
                ),
            ],
        ),
        exact(1, vec![branch(0x40, Some("l"))]),
    ]);
    let Op::Cmp {
        pred: Pred::Slt,
        a,
        b,
    } = after.value(cond).op
    else {
        panic!("{:?}", after.value(cond).op);
    };
    assert!(is_live_in(&after, a, "rax") && is_live_in(&after, b, "rbx"));

    // cmp rax, rbx; inc rcx; jb: INC keeps the carry flag, so the branch
    // still tests the comparison, and cites all three instructions.
    let (after, cond) = cond_of(vec![
        exact(0, vec![compare(read("rax"), read("rbx"))]),
        exact(
            1,
            vec![
                write("rcx", add(read("rcx"), constant(1))),
                set_flags(
                    FlagRule::X86Increment,
                    BinaryOp::Add,
                    read("rcx"),
                    constant(1),
                    64,
                ),
            ],
        ),
        exact(2, vec![branch(0x40, Some("b"))]),
    ]);
    let Op::Cmp {
        pred: Pred::Ult,
        a,
        b,
    } = after.value(cond).op
    else {
        panic!("{:?}", after.value(cond).op);
    };
    assert!(is_live_in(&after, a, "rax") && is_live_in(&after, b, "rbx"));
    assert_eq!(origin_addresses(&after, cond), [0, 1, 2]);

    // The same with je: INC sets the zero flag, so the branch tests the
    // incremented value: rcx + 1 == 0, which is rcx == -1.
    let (after, cond) = cond_of(vec![
        exact(0, vec![compare(read("rax"), read("rbx"))]),
        exact(
            1,
            vec![
                write("rcx", add(read("rcx"), constant(1))),
                set_flags(
                    FlagRule::X86Increment,
                    BinaryOp::Add,
                    read("rcx"),
                    constant(1),
                    64,
                ),
            ],
        ),
        exact(2, vec![branch(0x40, Some("e"))]),
    ]);
    let Op::Cmp {
        pred: Pred::Eq,
        a,
        b,
    } = after.value(cond).op
    else {
        panic!("{:?}", after.value(cond).op);
    };
    assert!(is_live_in(&after, a, "rcx"));
    assert_eq!(constant_of(&after, b), Some(u128::from(u64::MAX)));

    // shr rax, 3; jz: the zero flag of a shift by a nonzero constant is
    // "result is zero".
    let (after, cond) = cond_of(vec![
        exact(
            0,
            vec![
                write(
                    "rax",
                    binary(BinaryOp::X86ShiftRight, read("rax"), small(3, 8), 64),
                ),
                set_flags(
                    FlagRule::X86Shift,
                    BinaryOp::X86ShiftRight,
                    read("rax"),
                    small(3, 8),
                    64,
                ),
            ],
        ),
        exact(1, vec![branch(0x40, Some("e"))]),
    ]);
    let Op::Cmp {
        pred: Pred::Eq,
        a,
        b,
    } = after.value(cond).op
    else {
        panic!("{:?}", after.value(cond).op);
    };
    let Op::Bin(BinaryOp::ShiftRight, shifted, count) = after.value(a).op else {
        panic!("{:?}", after.value(a).op);
    };
    assert!(is_live_in(&after, shifted, "rax"));
    assert_eq!(constant_of(&after, count), Some(3));
    assert_eq!(constant_of(&after, b), Some(0));
    // The compared value is the one the instruction wrote to rax.
    assert_eq!(a, observed(&after, 1, "rax"));
}

#[test]
fn a_condition_keeps_its_exact_form_where_no_relation_is_proven() {
    let cond_of = |head: Vec<crate::ir::InstructionIr>| {
        let ir = two_way(head);
        let before = built(&ir, false);
        let (after, _) = simplified(&before);
        check_structure("kept condition", &before, &after);
        let cond = branch_condition(&after, 0);
        (after, cond)
    };
    // cmp; jo: overflow has no relational form here.
    let (after, cond) = cond_of(vec![
        exact(0, vec![compare(read("rax"), read("rbx"))]),
        exact(1, vec![branch(0x40, Some("o"))]),
    ]);
    let Op::Cond { flags, .. } = after.value(cond).op else {
        panic!("{:?}", after.value(cond).op);
    };
    assert!(matches!(
        after.value(flags).op,
        Op::Flags {
            rule: FlagRule::X86Subtract,
            ..
        }
    ));
    assert_eq!(after.value(cond).rule, None);

    // call; jne: the flags are whatever the callee left.
    let (after, cond) = cond_of(vec![
        exact(0, vec![call(CallConvention::SysvAmd64, None)]),
        exact(1, vec![branch(0x40, Some("ne"))]),
    ]);
    let Op::Cond { flags, .. } = after.value(cond).op else {
        panic!("{:?}", after.value(cond).op);
    };
    assert!(matches!(after.value(flags).op, Op::Unknown { .. }));
    assert!(after.value(cond).tainted);

    // shl rax, cl; jz: with a count that is not a constant the flags may
    // be the previous ones.
    let (after, cond) = cond_of(vec![
        exact(
            0,
            vec![set_flags(
                FlagRule::X86Shift,
                BinaryOp::X86ShiftLeft,
                read("rax"),
                read_bits("rcx", 8),
                64,
            )],
        ),
        exact(1, vec![branch(0x40, Some("e"))]),
    ]);
    assert!(matches!(after.value(cond).op, Op::Cond { .. }));
}

#[test]
fn undefined_flags_become_unknown_values_never_constants() {
    // One sketch per case: the condition or flag, read from a tuple whose
    // rule leaves it undefined.
    let cases: Vec<(&str, Box<dyn Fn(&mut Sketch) -> ValueId>)> = vec![
        (
            "adjust flag after test",
            Box::new(|s| {
                let (x, y) = (s.int(32), s.int(32));
                s.var(Variable::Flags, 0, Class::Flags);
                let tuple = s.flag_tuple(FlagRule::X86Logic, BinaryOp::And, x, y, None, 32);
                s.op(
                    Op::FlagBit {
                        which: Flag::Adjust,
                        flags: tuple,
                    },
                    1,
                )
            }),
        ),
        (
            "zero flag after imul",
            Box::new(|s| {
                let (x, y) = (s.int(32), s.int(32));
                s.var(Variable::Flags, 0, Class::Flags);
                let tuple = s.flag_tuple(
                    FlagRule::X86SignedMultiply,
                    BinaryOp::Multiply,
                    x,
                    y,
                    None,
                    32,
                );
                s.op(
                    Op::Cond {
                        cc: CondCode::X86(hir::X86Cc::E),
                        flags: tuple,
                    },
                    1,
                )
            }),
        ),
        (
            "signed less-than after a shift by two",
            Box::new(|s| {
                let (x, count, previous) = (s.int(32), s.k(2, 8), s.flags());
                let tuple = s.flag_tuple(
                    FlagRule::X86Shift,
                    BinaryOp::X86ShiftLeft,
                    x,
                    count,
                    Some(previous),
                    32,
                );
                s.op(
                    Op::Cond {
                        cc: CondCode::X86(hir::X86Cc::L),
                        flags: tuple,
                    },
                    1,
                )
            }),
        ),
        (
            "parity after andn",
            Box::new(|s| {
                let (x, y) = (s.int(64), s.int(64));
                s.var(Variable::Flags, 0, Class::Flags);
                let tuple = s.flag_tuple(FlagRule::X86Andn, BinaryOp::And, x, y, None, 64);
                s.op(
                    Op::Cond {
                        cc: CondCode::X86(hir::X86Cc::P),
                        flags: tuple,
                    },
                    1,
                )
            }),
        ),
    ];
    for (name, build) in cases {
        let mut sketch = Sketch::new();
        let root = build(&mut sketch);
        let before = sketch.returning(root);
        let mut after = before.clone();
        run(&mut after, &rules_only());
        after
            .validate()
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let value = after.value(returned(&after, 0));
        assert!(
            matches!(value.op, Op::Unknown { .. }),
            "{name}: {:?}",
            value.op
        );
        assert_eq!(value.basis, Basis::Unknown, "{name}");
        assert!(value.tainted, "{name}");
        assert_eq!((value.bits, value.class), (1, Class::Int), "{name}");
        // The unknown cites the instruction that left the flag undefined.
        assert_eq!(after.origins.members(value.origin), [0], "{name}");
        // Reading an undefined flag makes the function partial, as any
        // other unknown value does.
        assert_eq!(after.status, hir::Status::Partial, "{name}");
        // The evaluator agrees: undefined before, undefined after.
        let inputs: Vec<V> = before
            .vars
            .iter()
            .map(|var| match var.class {
                Class::Int => V::Int(Some(0x1234_5678 & eval::mask(var.bits))),
                _ => V::Flags(FlagsValue {
                    cf: Some(true),
                    pf: Some(false),
                    af: Some(true),
                    zf: Some(false),
                    sf: Some(true),
                    of: Some(false),
                    ..FlagsValue::default()
                }),
            })
            .collect();
        for function in [&before, &after] {
            let trace = eval::run_hir_from(function, 1, 4, Some(&inputs)).unwrap();
            assert_eq!(trace.observed[0].1, V::Int(None), "{name}");
        }
    }
}

#[test]
fn nzcv_conditions_become_relations_on_a64_and_arm() {
    // cmp x0, x1; b.hi 0x40
    let ir = two_way(vec![
        exact(
            0,
            vec![set_flags(
                FlagRule::Aarch64Subtract,
                BinaryOp::Subtract,
                read("x0"),
                read("x1"),
                64,
            )],
        ),
        exact(
            1,
            vec![Effect::Aarch64Branch {
                target: 0x40,
                condition: Aarch64Condition::Nzcv { code: 8 },
            }],
        ),
    ]);
    let before = built(&ir, false);
    let (after, _) = simplified(&before);
    check_structure("a64 hi", &before, &after);
    let cond = branch_condition(&after, 0);
    let Op::Cmp {
        pred: Pred::Ugt,
        a,
        b,
    } = after.value(cond).op
    else {
        panic!("{:?}", after.value(cond).op);
    };
    assert!(is_live_in(&after, a, "x0") && is_live_in(&after, b, "x1"));
    assert_eq!(origin_addresses(&after, cond), [0, 1]);

    // cbz x2: already a comparison with zero; it passes through.
    let ir = two_way(vec![exact(
        0,
        vec![Effect::Aarch64Branch {
            target: 0x40,
            condition: Aarch64Condition::Zero {
                value: read("x2"),
                negate: false,
            },
        }],
    )]);
    let (after, stats) = simplified(&built(&ir, false));
    let cond = branch_condition(&after, 0);
    assert!(matches!(
        after.value(cond).op,
        Op::Cmp { pred: Pred::Eq, .. }
    ));
    assert_eq!(stats.rewrites, 0);

    // cmp r0, r1; cmpne r2, r3; beq 0x40: the second compare runs only
    // when the first found a difference, so the branch is taken when
    // r0 == r1, or else when r2 == r3.
    let arm = |root: &str| read_bits(root, 32);
    let ir = two_way(vec![
        exact(
            0,
            vec![set_flags(
                FlagRule::Arm32Subtract,
                BinaryOp::Subtract,
                arm("arm_r0"),
                arm("arm_r1"),
                32,
            )],
        ),
        exact(
            1,
            vec![Effect::Arm32GuardedFlags {
                condition: 1,
                op: BinaryOp::Subtract,
                rule: FlagRule::Arm32Subtract,
                left: arm("arm_r2"),
                right: arm("arm_r3"),
                bits: 32,
            }],
        ),
        exact(
            2,
            vec![Effect::Arm32Branch {
                target: 0x40,
                condition: Arm32Condition::Nzcv { code: 0 },
            }],
        ),
    ]);
    let before = built(&ir, false);
    let (after, _) = simplified(&before);
    check_structure("arm guarded compare", &before, &after);
    let cond = branch_condition(&after, 0);
    let Op::Select { c, t, f } = after.value(cond).op else {
        panic!("{:?}\n{}", after.value(cond).op, text(&ir, &after));
    };
    let relation = |id: ValueId| match after.value(id).op {
        Op::Cmp { pred, a, b } => (
            pred,
            match after.value(a).op {
                Op::LiveIn(var) => after.var_name(var),
                _ => String::new(),
            },
            match after.value(b).op {
                Op::LiveIn(var) => after.var_name(var),
                _ => String::new(),
            },
        ),
        ref other => panic!("{other:?}"),
    };
    assert_eq!(relation(c), (Pred::Ne, "arm_r0".into(), "arm_r1".into()));
    assert_eq!(relation(t), (Pred::Eq, "arm_r2".into(), "arm_r3".into()));
    assert_eq!(relation(f), (Pred::Eq, "arm_r0".into(), "arm_r1".into()));
    assert!(after.values.iter().all(|value| value.class != Class::Flags));
    let mut tally = Tally::default();
    check_traces("arm guarded compare", &ir, 1..9, &mut tally);
    assert_eq!(tally.compared, 16);
}

#[test]
fn setcc_movzx_test_and_branch_collapse_to_the_first_comparison() {
    let ir = setcc_chain();
    let before = built(&ir, false);
    let (after, _) = simplified(&before);
    check_structure("setcc chain", &before, &after);
    let cond = branch_condition(&after, 0);
    let Op::Cmp {
        pred: Pred::Ult,
        a,
        b,
    } = after.value(cond).op
    else {
        panic!("{:?}\n{}", after.value(cond).op, text(&ir, &after));
    };
    assert!(is_live_in(&after, a, "rax") && is_live_in(&after, b, "rbx"));
    // The comparison is the one SETB computed: it cites CMP and SETB.
    assert_eq!(origin_addresses(&after, cond), [0, 1]);
    // TEST computed nothing that is still read under its own name: it is
    // recorded as forwarded, not lost.
    assert_eq!(
        after.insns[3].fate,
        Fate::Eliminated {
            reason: Elimination::Forwarded
        }
    );
    // The branch instruction stands for the terminator.
    assert_eq!(after.insns[4].fate, Fate::Lowered);
    // Every variable observed: rcx at the exits is the comparison, widened.
    let before = built(&ir, true);
    let (after, _) = simplified(&before);
    let cond = branch_condition(&after, 0);
    let rcx = observed(&after, 1, "rcx");
    assert_eq!(
        after.value(rcx).op,
        Op::Ext {
            signed: false,
            v: cond
        }
    );
    let mut tally = Tally::default();
    check_traces("setcc chain", &ir, 1..9, &mut tally);
    assert_eq!(tally.compared, 16);
}

/// 0: cmp rax, rbx   1: setb al   2: movzx ecx, al   3: test ecx, ecx
/// 4: jne 0x40
fn setcc_chain() -> FunctionIr {
    two_way(vec![
        exact(0, vec![compare(read("rax"), read("rbx"))]),
        exact(
            1,
            vec![write_slice(
                "rax",
                0,
                8,
                IrValue::Select {
                    condition: SelectCondition::X86 {
                        code: "b".to_owned(),
                    },
                    when_true: Box::new(small(1, 8)),
                    when_false: Box::new(small(0, 8)),
                    bits: 8,
                },
                false,
            )],
        ),
        exact(
            2,
            vec![write_slice(
                "rcx",
                0,
                32,
                IrValue::Extend {
                    value: Box::new(read_bits("rax", 8)),
                    bits: 32,
                    signed: false,
                },
                true,
            )],
        ),
        exact(
            3,
            vec![set_flags(
                FlagRule::X86Logic,
                BinaryOp::And,
                read_bits("rcx", 32),
                read_bits("rcx", 32),
                32,
            )],
        ),
        exact(4, vec![branch(0x40, Some("ne"))]),
    ])
}

#[test]
fn register_idioms_fold_to_what_they_compute() {
    // 0: call   1: xor eax, eax   2: ret
    let ir = straight_line(vec![
        exact(0, vec![call(CallConvention::SysvAmd64, None)]),
        exact(
            1,
            vec![
                write_slice(
                    "rax",
                    0,
                    32,
                    binary(
                        BinaryOp::Xor,
                        read_bits("rax", 32),
                        read_bits("rax", 32),
                        32,
                    ),
                    true,
                ),
                set_flags(
                    FlagRule::X86Logic,
                    BinaryOp::Xor,
                    read_bits("rax", 32),
                    read_bits("rax", 32),
                    32,
                ),
            ],
        ),
        exact(2, vec![ret()]),
    ]);
    let before = built(&ir, false);
    // As built, the result reads the register the call left unknown.
    assert!(before.value(observed(&before, 0, "rax")).tainted);
    let (after, _) = simplified(&before);
    check_structure("xor eax eax", &before, &after);
    let rax = observed(&after, 0, "rax");
    assert_eq!(after.value(rax).op, Op::constant(0));
    assert_eq!(after.value(rax).bits, 64);
    assert!(!after.value(rax).tainted);
    assert_eq!(origin_addresses(&after, rax), [1]);
    // The unknown rax is not read any more, so it does not exist.
    assert!(
        !after.values.iter().any(
            |value| matches!(value.op, Op::Unknown { var, .. } if after.var_name(var) == "rax")
        )
    );

    // 0: lea rax, [rbx + 8]   1: add rax, 8   2: mov [rax], rcx   3: ret
    let ir = straight_line(vec![
        exact(
            0,
            vec![write(
                "rax",
                IrValue::Address {
                    address: based("rbx", 8),
                    bits: 64,
                },
            )],
        ),
        exact(
            1,
            vec![
                write("rax", add(read("rax"), constant(8))),
                set_flags(
                    FlagRule::X86Add,
                    BinaryOp::Add,
                    read("rax"),
                    constant(8),
                    64,
                ),
            ],
        ),
        exact(2, vec![store(based("rax", 0), read("rcx"))]),
        exact(3, vec![ret()]),
    ]);
    let before = built(&ir, false);
    let (after, _) = simplified(&before);
    check_structure("lea add", &before, &after);
    let rax = observed(&after, 0, "rax");
    let Op::Bin(BinaryOp::Add, base, offset) = after.value(rax).op else {
        panic!("{:?}", after.value(rax).op);
    };
    assert!(is_live_in(&after, base, "rbx"));
    assert_eq!(constant_of(&after, offset), Some(16));
    assert_eq!(origin_addresses(&after, rax), [0, 1]);
    // The store goes through the same address value.
    let stored_at = after
        .values
        .iter()
        .find_map(|value| match value.op {
            Op::Store { addr, .. } => Some(addr),
            _ => None,
        })
        .unwrap();
    assert_eq!(stored_at, rax);

    // 0: mov ah, 0x12   1: movzx ecx, ah   2: movzx edx, al   3: ret
    let ir = straight_line(vec![
        exact(0, vec![write_slice("rax", 8, 8, small(0x12, 8), false)]),
        exact(
            1,
            vec![write_slice(
                "rcx",
                0,
                32,
                IrValue::Extend {
                    value: Box::new(IrValue::Read {
                        location: Box::new(location("rax", 8, 8)),
                    }),
                    bits: 32,
                    signed: false,
                },
                true,
            )],
        ),
        exact(
            2,
            vec![write_slice(
                "rdx",
                0,
                32,
                IrValue::Extend {
                    value: Box::new(read_bits("rax", 8)),
                    bits: 32,
                    signed: false,
                },
                true,
            )],
        ),
        exact(3, vec![ret()]),
    ]);
    let before = built(&ir, true);
    let (after, _) = simplified(&before);
    check_structure("high byte", &before, &after);
    // AH was just written: the read is the constant.
    assert_eq!(
        after.value(observed(&after, 0, "rcx")).op,
        Op::constant(0x12)
    );
    // AL was not: the read is the low byte of the incoming rax.
    let rdx = observed(&after, 0, "rdx");
    let Op::Ext {
        signed: false,
        v: low,
    } = after.value(rdx).op
    else {
        panic!("{:?}", after.value(rdx).op);
    };
    let Op::Extract { lo: 0, v } = after.value(low).op else {
        panic!("{:?}", after.value(low).op);
    };
    assert!(is_live_in(&after, v, "rax") && after.value(low).bits == 8);
    // rax itself keeps the insertion.
    assert!(matches!(
        after.value(observed(&after, 0, "rax")).op,
        Op::Insert { lo: 8, .. }
    ));
    for (name, ir) in [("high byte", &ir)] {
        let mut tally = Tally::default();
        check_traces(name, ir, 1..5, &mut tally);
        assert_eq!(tally.compared, 8);
    }
}

#[test]
fn stack_offsets_accumulate_on_the_entry_stack_pointer() {
    // 0: sub rsp, 0x28   1: mov [rsp + 0x20], rcx   2: add rsp, 0x28
    // 3: ret
    let ir = straight_line(vec![
        exact(
            0,
            vec![
                write(
                    "rsp",
                    binary(BinaryOp::Subtract, read("rsp"), constant(0x28), 64),
                ),
                set_flags(
                    FlagRule::X86Subtract,
                    BinaryOp::Subtract,
                    read("rsp"),
                    constant(0x28),
                    64,
                ),
            ],
        ),
        exact(1, vec![store(based("rsp", 0x20), read("rcx"))]),
        exact(
            2,
            vec![
                write("rsp", add(read("rsp"), constant(0x28))),
                set_flags(
                    FlagRule::X86Add,
                    BinaryOp::Add,
                    read("rsp"),
                    constant(0x28),
                    64,
                ),
            ],
        ),
        exact(3, vec![ret()]),
    ]);
    let before = built(&ir, false);
    let (after, _) = simplified(&before);
    check_structure("frame", &before, &after);
    // The stack pointer is restored: the return sees the entry value.
    assert!(is_live_in(&after, observed(&after, 0, "rsp"), "rsp"));
    // The store address is entry rsp plus one constant: -0x28 + 0x20.
    let (address, value) = after
        .values
        .iter()
        .find_map(|value| match value.op {
            Op::Store { addr, v, .. } => Some((addr, v)),
            _ => None,
        })
        .unwrap();
    let Op::Bin(BinaryOp::Add, base, offset) = after.value(address).op else {
        panic!("{:?}", after.value(address).op);
    };
    assert!(is_live_in(&after, base, "rsp"));
    assert_eq!(
        constant_of(&after, offset),
        Some(u128::from(0u64.wrapping_sub(8)))
    );
    assert!(is_live_in(&after, value, "rcx"));
    // The epilogue computed nothing that is read under its own name.
    assert_eq!(
        after.insns[2].fate,
        Fate::Eliminated {
            reason: Elimination::Forwarded
        }
    );
    // The prologue's subtraction is consumed by the store address.
    assert_eq!(origin_addresses(&after, address), [0, 1]);
    assert_eq!(after.insns[0].fate, Fate::Lowered);
}

#[test]
fn equal_computations_merge_and_dead_ones_are_recorded() {
    // 0: lea rax, [rbx + 8]   1: mov rdx, [rax]   2: lea rcx, [rbx + 8]
    // 3: mov rsi, [rcx]       4: add rdi, 1 (result overwritten)
    // 5: mov rdi, rdx         6: ret
    let address = || IrValue::Address {
        address: based("rbx", 8),
        bits: 64,
    };
    let ir = straight_line(vec![
        exact(0, vec![write("rax", address())]),
        exact(1, vec![write("rdx", load(based("rax", 0)))]),
        exact(2, vec![write("rcx", address())]),
        exact(3, vec![write("rsi", load(based("rcx", 0)))]),
        exact(
            4,
            vec![
                write("rdi", add(read("rdi"), constant(1))),
                set_flags(
                    FlagRule::X86Add,
                    BinaryOp::Add,
                    read("rdi"),
                    constant(1),
                    64,
                ),
            ],
        ),
        exact(5, vec![write("rdi", read("rdx"))]),
        exact(6, vec![ret()]),
    ]);
    let before = built(&ir, true);
    let (after, stats) = simplified(&before);
    check_structure("merge", &before, &after);
    // One address: it cites both instructions that compute it.
    let (rax, rcx) = (observed(&after, 0, "rax"), observed(&after, 0, "rcx"));
    assert_eq!(rax, rcx);
    assert_eq!(origin_addresses(&after, rax), [0, 2]);
    // Two loads: each instruction observes memory at its own time, so
    // they are not merged although the address and memory state agree.
    let (rdx, rsi) = (observed(&after, 0, "rdx"), observed(&after, 0, "rsi"));
    assert_ne!(rdx, rsi);
    for (load, address) in [(rdx, 1), (rsi, 3)] {
        assert!(matches!(after.value(load).op, Op::Load { addr, .. } if addr == rax));
        assert_eq!(origin_addresses(&after, load), [address]);
    }
    assert_eq!(stats.merged, 1);
    assert_eq!(stats.fired(rules::VALUE_NUMBERING), stats.merged);
    for index in 0..4 {
        assert_eq!(after.insns[index].fate, Fate::Lowered);
    }
    // With every variable observed at the exit the flags of the addition
    // are still read; only its sum is dead, and the instruction stays.
    assert_eq!(after.insns[4].fate, Fate::Lowered);

    // With the default exits nothing reads the addition at all.
    let before = built(&ir, false);
    let (after, stats) = simplified(&before);
    check_structure("dead", &before, &after);
    assert_eq!(
        after.insns[4].fate,
        Fate::Eliminated {
            reason: Elimination::Dead
        }
    );
    assert_eq!(stats.eliminated_dead, 1);
    assert!(stats.dead_values > 0);
}

#[test]
fn a_memory_operand_is_read_once_and_a_repeated_read_stays() {
    // 0: add [rbx], rcx  -- reads [rbx] for the sum and for the flags
    // 1: jne 0x40
    let ir = two_way(vec![
        exact(
            0,
            vec![
                store(based("rbx", 0), add(load(based("rbx", 0)), read("rcx"))),
                set_flags(
                    FlagRule::X86Add,
                    BinaryOp::Add,
                    load(based("rbx", 0)),
                    read("rcx"),
                    64,
                ),
            ],
        ),
        exact(1, vec![branch(0x40, Some("ne"))]),
    ]);
    let before = built(&ir, false);
    let loads = |function: &Function| {
        function
            .values
            .iter()
            .filter(|value| matches!(value.op, Op::Load { .. }))
            .count()
    };
    assert_eq!(loads(&before), 2);
    let (after, _) = simplified(&before);
    check_structure("memory operand", &before, &after);
    assert_eq!(loads(&after), 1);
    // The branch tests the sum the instruction stored.
    let cond = branch_condition(&after, 0);
    let Op::Cmp {
        pred: Pred::Ne,
        a,
        b,
    } = after.value(cond).op
    else {
        panic!("{:?}", after.value(cond).op);
    };
    assert_eq!(constant_of(&after, b), Some(0));
    let stored = after
        .values
        .iter()
        .find_map(|value| match value.op {
            Op::Store { v, .. } => Some(v),
            _ => None,
        })
        .unwrap();
    assert_eq!(a, stored);

    // The retry loop of a lock-free reader:
    // 0x00: mov rax, [rbx]   0x01: mov rcx, [rbx]   0x02: cmp rax, rcx
    // 0x0f: jne 0x00         0x10: ret
    // Nothing is stored between the two reads, yet the loop exists because
    // another writer may change the memory. Both reads and the test stay.
    let ir = function(vec![
        IrBlock {
            start: 0,
            successors: vec![0, 0x10],
            instructions: vec![
                exact(0, vec![write("rax", load(based("rbx", 0)))]),
                exact(1, vec![write("rcx", load(based("rbx", 0)))]),
                exact(2, vec![compare(read("rax"), read("rcx"))]),
                exact(0xf, vec![branch(0, Some("ne"))]),
            ],
        },
        block(0x10, &[], vec![ret()]),
    ]);
    let before = built(&ir, false);
    let (after, stats) = simplified(&before);
    check_structure("retry loop", &before, &after);
    assert_eq!(loads(&after), 2);
    assert_eq!((stats.folded_branches, stats.removed_blocks), (0, 0));
    let looping = after
        .blocks
        .iter()
        .position(|block| matches!(block.term, Terminator::Branch { .. }))
        .expect("the loop still branches");
    let cond = branch_condition(&after, looping);
    let Op::Cmp {
        pred: Pred::Ne,
        a,
        b,
    } = after.value(cond).op
    else {
        panic!("{:?}", after.value(cond).op);
    };
    assert!(a != b);
    assert!(matches!(after.value(a).op, Op::Load { .. }));
    assert!(matches!(after.value(b).op, Op::Load { .. }));
}

#[test]
fn value_numbering_respects_dominance() {
    // b0 computes x * y and branches; b1 and b2 each compute x * y and
    // x + y; b3 joins and computes both again.
    let mut s = Sketch::new();
    let (x, y, c) = (s.int(64), s.int(64), s.int(1));
    let top = s.bin(BinaryOp::Multiply, x, y, 64);
    let (b1, left_product, left_sum) = {
        let block = s.block();
        (
            block,
            s.bin(BinaryOp::Multiply, x, y, 64),
            s.bin(BinaryOp::Add, x, y, 64),
        )
    };
    let (b2, right_product, right_sum) = {
        let block = s.block();
        (
            block,
            s.bin(BinaryOp::Multiply, y, x, 64),
            s.bin(BinaryOp::Add, x, y, 64),
        )
    };
    let b3 = s.block();
    // The join sees each arm's values through phis.
    let product_phi = s.place(
        Op::Phi {
            var: 0,
            inputs: Box::new([(b1, left_product), (b2, right_product)]),
        },
        64,
        Class::Int,
    );
    let sum_phi = s.place(
        Op::Phi {
            var: 1,
            inputs: Box::new([(b1, left_sum), (b2, right_sum)]),
        },
        64,
        Class::Int,
    );
    let join_product = s.bin(BinaryOp::Multiply, x, y, 64);
    let join_sum = s.bin(BinaryOp::Add, y, x, 64);
    s.terminate(
        0,
        Terminator::Branch {
            cond: c,
            then_: b1,
            else_: b2,
        },
    );
    s.terminate(b1, Terminator::Jump(b3));
    s.terminate(b2, Terminator::Jump(b3));
    s.returns(b3, &[top, product_phi, sum_phi, join_product, join_sum]);
    let before = s.finish();
    let (after, stats) = simplified(&before);
    check_structure("dominance", &before, &after);
    let Terminator::Return { values, .. } = &after.blocks[3].term else {
        panic!("expected a return");
    };
    let seen: Vec<ValueId> = values.iter().map(|&(_, value)| value).collect();
    // The product is computed in the entry block, which dominates every
    // other computation of it: the arms' copies, hence their phi, and the
    // join's copy are all that one value.
    assert!(seen[1] == seen[0] && seen[3] == seen[0]);
    assert!(matches!(
        after.value(seen[0]).op,
        Op::Bin(BinaryOp::Multiply, ..)
    ));
    assert_eq!(after.blocks[0].body, [seen[0]]);
    assert_eq!(stats.merged, 3);
    // The sum is computed on each arm. Neither arm dominates the other or
    // the join, so the three computations stay and the phi joins two.
    let Op::Phi { inputs, .. } = &after.value(seen[2]).op else {
        panic!(
            "expected the phi of the sums, found {:?}",
            after.value(seen[2]).op
        );
    };
    let (left, right) = (inputs[0].1, inputs[1].1);
    assert!(left != right && seen[4] != left && seen[4] != right);
    assert_eq!(after.blocks[1].body, [left]);
    assert_eq!(after.blocks[2].body, [right]);
    assert_eq!(after.blocks[3].body, [seen[4]]);
    // Both ways through, with values that distinguish the operations.
    for condition in [0u128, 1] {
        let inputs: Vec<V> = before
            .vars
            .iter()
            .enumerate()
            .map(|(index, _)| {
                V::Int(Some(match index {
                    0 => 0x1_0000_0003,
                    1 => 0x7,
                    2 => condition,
                    _ => 0,
                }))
            })
            .collect();
        let expected = eval::run_hir_from(&before, 1, 8, Some(&inputs)).unwrap();
        let actual = eval::run_hir_from(&after, 1, 8, Some(&inputs)).unwrap();
        eval::check_refines_hir(&expected, &actual).unwrap();
        // 0x1_0000_0003 * 7 and 0x1_0000_0003 + 7, by hand.
        assert_eq!(expected.observed[0].1, V::Int(Some(0x7_0000_0015)));
        assert_eq!(expected.observed[2].1, V::Int(Some(0x1_0000_000a)));
        assert_eq!(actual.observed[4].1, V::Int(Some(0x1_0000_000a)));
    }
}

/// Run a sketch before and after simplification on given inputs.
fn sketch_traces_agree(before: &Function, after: &Function, inputs: &[Vec<V>]) {
    for vector in inputs {
        let expected = eval::run_hir_from(before, 1, 64, Some(vector)).unwrap();
        let actual = eval::run_hir_from(after, 1, 64, Some(vector)).unwrap();
        eval::check_refines_hir(&expected, &actual)
            .unwrap_or_else(|error| panic!("{error} on {vector:?}"));
    }
}

#[test]
fn phis_that_pass_one_value_around_are_that_value() {
    // An irreducible pair of blocks, each entered from b0 and from the
    // other, each with a phi of the same variable:
    //   b1: p1 = phi(b0: x, b2: p2)      b2: p2 = phi(b0: x, b1: p1)
    // and a join b3 with p3 = phi(b1: p1, b2: p2).
    let mut s = Sketch::new();
    let (x, enter, again) = (s.int(64), s.int(1), s.int(1));
    let var = 0;
    let (b1, b2, b3) = {
        let b1 = s.block();
        let b2 = s.block();
        let b3 = s.block();
        (b1, b2, b3)
    };
    // Value identifiers are assigned in order, so the phis can name each
    // other before both exist.
    let p1 = s.function.values.len() as ValueId;
    let p2 = p1 + 1;
    s.at(b1);
    assert_eq!(
        s.place(
            Op::Phi {
                var,
                inputs: Box::new([(0, x), (b2, p2)]),
            },
            64,
            Class::Int,
        ),
        p1
    );
    s.at(b2);
    assert_eq!(
        s.place(
            Op::Phi {
                var,
                inputs: Box::new([(0, x), (b1, p1)]),
            },
            64,
            Class::Int,
        ),
        p2
    );
    s.at(b3);
    let p3 = s.place(
        Op::Phi {
            var,
            inputs: Box::new([(b1, p1), (b2, p2)]),
        },
        64,
        Class::Int,
    );
    let one = s.k(1, 64);
    let result = s.bin(BinaryOp::Add, p3, one, 64);
    s.terminate(
        0,
        Terminator::Branch {
            cond: enter,
            then_: b1,
            else_: b2,
        },
    );
    s.terminate(
        b1,
        Terminator::Branch {
            cond: again,
            then_: b2,
            else_: b3,
        },
    );
    s.terminate(
        b2,
        Terminator::Branch {
            cond: again,
            then_: b3,
            else_: b1,
        },
    );
    s.returns(b3, &[result]);
    let before = s.finish();
    assert_eq!(before.phi_count(), 3);
    let (after, stats) = simplified(&before);
    check_structure("phi cycle", &before, &after);
    assert_eq!(after.phi_count(), 0);
    // The pair is one group; the join phi then has one input value.
    assert_eq!(stats.fired(rules::PHI_CYCLE), 2);
    assert_eq!(stats.fired(rules::PHI_TRIVIAL), 1);
    let Op::Bin(BinaryOp::Add, base, _) = after.value(returned(&after, 3)).op else {
        panic!("expected the addition");
    };
    assert!(matches!(after.value(base).op, Op::LiveIn(0)));
    let inputs: Vec<Vec<V>> = [(0u128, 0u128), (0, 1), (1, 0), (1, 1)]
        .into_iter()
        .map(|(enter, again)| {
            vec![
                V::Int(Some(0x55)),
                V::Int(Some(enter)),
                V::Int(Some(again)),
                V::Int(None),
            ]
        })
        .collect();
    sketch_traces_agree(&before, &after, &inputs);

    // A pair that also receives a second value is not redundant.
    //   b1: p1 = phi(b0: x, b2: p2)      b2: p2 = phi(b0: y, b1: p1)
    let mut s = Sketch::new();
    let (x, y, enter, again) = (s.int(64), s.int(64), s.int(1), s.int(1));
    let (b1, b2, b3) = {
        let b1 = s.block();
        let b2 = s.block();
        let b3 = s.block();
        (b1, b2, b3)
    };
    let p1 = s.function.values.len() as ValueId;
    let p2 = p1 + 1;
    s.at(b1);
    s.place(
        Op::Phi {
            var: 0,
            inputs: Box::new([(0, x), (b2, p2)]),
        },
        64,
        Class::Int,
    );
    s.at(b2);
    s.place(
        Op::Phi {
            var: 0,
            inputs: Box::new([(0, y), (b1, p1)]),
        },
        64,
        Class::Int,
    );
    s.terminate(
        0,
        Terminator::Branch {
            cond: enter,
            then_: b1,
            else_: b2,
        },
    );
    s.terminate(b1, Terminator::Jump(b2));
    s.terminate(
        b2,
        Terminator::Branch {
            cond: again,
            then_: b1,
            else_: b3,
        },
    );
    s.returns(b3, &[p2]);
    let before = s.finish();
    let (after, stats) = simplified(&before);
    check_structure("two-value phi pair", &before, &after);
    assert_eq!(stats.fired(rules::PHI_CYCLE), 0);
    assert_eq!(after.phi_count(), 2);
}

#[test]
fn a_constant_that_survives_a_loop_folds_the_branch_that_tests_it() {
    // 0x00: rbx = 0; rcx = 0
    // 0x10: cmp rbx, 0; jne 0x40          (never taken: rbx stays 0)
    // 0x20: rcx += 1; cmp rcx, 10; jne 0x10; fall to 0x30
    // 0x30: ret
    // 0x40: rbx = 1; store; jmp 0x10      (the only other definition)
    // Folding one value at a time cannot see that rbx is 0 at 0x10: its
    // phi also takes the 1 from 0x40. Propagating along executable edges
    // only never reaches 0x40.
    let ir = function(vec![
        block(
            0,
            &[0x10],
            vec![write("rbx", constant(0)), write("rcx", constant(0))],
        ),
        IrBlock {
            start: 0x10,
            successors: vec![0x40, 0x20],
            instructions: vec![
                exact(0x10, vec![compare(read("rbx"), constant(0))]),
                exact(0x1f, vec![branch(0x40, Some("ne"))]),
            ],
        },
        IrBlock {
            start: 0x20,
            successors: vec![0x10, 0x30],
            instructions: vec![
                exact(0x20, vec![write("rcx", add(read("rcx"), constant(1)))]),
                exact(0x21, vec![compare(read("rcx"), constant(10))]),
                exact(0x2f, vec![branch(0x10, Some("ne"))]),
            ],
        },
        block(0x30, &[], vec![ret()]),
        IrBlock {
            start: 0x40,
            successors: vec![0x10],
            instructions: vec![
                exact(0x40, vec![write("rbx", constant(1))]),
                exact(0x41, vec![store(based("rsp", 8), read("rbx"))]),
                exact(0x42, vec![branch(0x10, None)]),
            ],
        },
    ]);
    let before = built(&ir, false);
    assert_eq!(before.blocks.len(), 5);
    assert!(
        before
            .blocks
            .iter()
            .filter(|block| matches!(block.term, Terminator::Branch { .. }))
            .count()
            == 2
    );
    let (after, stats) = simplified(&before);
    check_structure("loop constant", &before, &after);
    assert_eq!(stats.folded_branches, 1);
    assert_eq!(stats.removed_blocks, 1);
    assert_eq!(after.blocks.len(), 4);
    assert!(after.blocks.iter().all(|block| block.start != 0x40));
    // The three instructions of the removed block are recorded.
    let never: Vec<u64> = after
        .insns
        .iter()
        .filter(|insn| {
            insn.fate
                == Fate::Eliminated {
                    reason: Elimination::NeverExecuted,
                }
        })
        .map(|insn| insn.address)
        .collect();
    assert_eq!(never, [0x40, 0x41, 0x42]);
    assert_eq!(stats.eliminated_never_executed, 3);
    // rbx at the exit is the constant; the store is gone with its block.
    let exit = after
        .blocks
        .iter()
        .position(|block| block.start == 0x30)
        .unwrap();
    assert_eq!(
        after.value(observed(&after, exit, "rbx")).op,
        Op::constant(0)
    );
    assert!(
        !after
            .values
            .iter()
            .any(|value| matches!(value.op, Op::Store { .. }))
    );
    // The loop counter is still a phi, and the loop still branches on it.
    assert_eq!(after.phi_count(), 1);
    let header = after
        .blocks
        .iter()
        .position(|block| block.start == 0x10)
        .unwrap();
    assert!(matches!(after.blocks[header].term, Terminator::Jump(_)));
    // Block order is still a reverse postorder with valid dominators.
    for (index, block) in after.blocks.iter().enumerate().skip(1) {
        assert!((block.idom as usize) < index, "block {index}");
    }
    let mut tally = Tally::default();
    check_traces("loop constant", &ir, 1..6, &mut tally);
    assert_eq!(tally.compared, 10);

    // Without constant propagation the block stays.
    let mut plain = before.clone();
    let stats = run(&mut plain, &rules_only());
    assert_eq!((stats.folded_branches, stats.removed_blocks), (0, 0));
    assert_eq!(plain.blocks.len(), 5);
}

#[test]
fn a_branch_on_a_condition_the_rules_fold_is_folded() {
    // 0: mov eax, 5   1: cmp eax, 5   2: jne 0x40 (never taken)
    // The condition becomes a constant only once the flag recipe has run.
    // Constant propagation then folds the branch, and a second round finds
    // nothing more.
    let ir = two_way(vec![
        exact(0, vec![write_slice("rax", 0, 32, small(5, 32), true)]),
        exact(
            1,
            vec![set_flags(
                FlagRule::X86Subtract,
                BinaryOp::Subtract,
                read_bits("rax", 32),
                small(5, 32),
                32,
            )],
        ),
        exact(2, vec![branch(0x40, Some("ne"))]),
    ]);
    let before = built(&ir, false);
    let (after, stats) = simplified(&before);
    check_structure("second round", &before, &after);
    assert_eq!(stats.rounds, 2);
    assert_eq!((stats.folded_branches, stats.removed_blocks), (1, 1));
    assert_eq!(after.blocks.len(), 2);
    assert!(matches!(after.blocks[0].term, Terminator::Jump(1)));
    assert_eq!(after.blocks[1].start, 3);
    let mut tally = Tally::default();
    check_traces("second round", &ir, 1..4, &mut tally);
    assert_eq!(tally.compared, 6);
}

#[test]
fn a_resource_cap_leaves_a_valid_partially_simplified_function() {
    // cmp; setb; movzx; test; jne: several rules have to fire in turn.
    let name = "setcc chain";
    let ir = &setcc_chain();
    let before = built(ir, false);
    let (full, full_stats) = simplified(&before);
    assert_eq!(full_stats.limit, None);
    assert!(!full.has_issue(IssueKind::SimplifyLimit));
    let mut limited = 0;
    let mut seen_partial_progress = false;
    for budget in (0..full_stats.work + 2).step_by(3) {
        let mut after = before.clone();
        let stats = run(
            &mut after,
            &Options {
                work_budget: budget,
                ..Options::default()
            },
        );
        // Valid wherever it stopped, and still the same function.
        check_structure(name, &before, &after);
        for seed in 1..4 {
            let expected = eval::run_hir(&before, seed, 48).unwrap();
            let actual = eval::run_hir(&after, seed, 48).unwrap();
            eval::check_refines_hir(&expected, &actual)
                .unwrap_or_else(|error| panic!("{name}, budget {budget}: {error}"));
        }
        match stats.limit {
            Some(_) => {
                limited += 1;
                assert!(after.has_issue(IssueKind::SimplifyLimit));
                assert_eq!(after.status, Status::Partial);
                assert!(after.values.len() >= full.values.len());
                seen_partial_progress |= after.values.len() < before.values.len()
                    && after.values.len() > full.values.len();
            }
            None => {
                assert!(!after.has_issue(IssueKind::SimplifyLimit));
                assert_eq!(after.values, full.values);
            }
        }
    }
    assert!(limited > 10, "{limited}");
    assert!(seen_partial_progress);
    // The exact budget the full run used is enough.
    let mut after = before.clone();
    let stats = run(
        &mut after,
        &Options {
            work_budget: full_stats.work,
            ..Options::default()
        },
    );
    assert_eq!(stats.limit, None);
}

#[test]
fn a_call_keeps_its_candidate_arguments_and_target() {
    // 0: mov rdi, 5   1: lea rsi, [rdi + 2] (rsi = 7)   2: call   3: ret
    let ir = straight_line(vec![
        exact(0, vec![write("rdi", constant(5))]),
        exact(1, vec![write("rsi", add(read("rdi"), constant(2)))]),
        exact(2, vec![call(CallConvention::SysvAmd64, None)]),
        exact(3, vec![ret()]),
    ]);
    let before = built(&ir, false);
    let (after, _) = simplified(&before);
    check_structure("call", &before, &after);
    let site = after
        .values
        .iter()
        .find_map(|value| match &value.op {
            Op::Call(site) => Some(site.as_ref().clone()),
            _ => None,
        })
        .unwrap();
    assert_eq!(site.target, Target::Direct { address: 0x9000 });
    let argument = |root: &str| {
        site.args
            .iter()
            .find(|arg| {
                let hir::ArgLoc::Register(var) = arg.loc;
                after.var_name(var) == root
            })
            .map(|arg| after.value(arg.value).op.clone())
    };
    assert_eq!(argument("rdi"), Some(Op::constant(5)));
    assert_eq!(argument("rsi"), Some(Op::constant(7)));
    // The return still observes state the call left unknown.
    assert!(matches!(
        after.value(observed(&after, 0, "rax")).op,
        Op::Unknown { .. }
    ));
    let Terminator::Return { values, .. } = &after.blocks[0].term else {
        panic!("expected a return");
    };
    assert!(
        values
            .iter()
            .any(|(loc, _)| matches!(loc, RetLoc::Memory(_)))
    );
}

#[test]
fn default_options_spend_within_the_function_budget() {
    let options = Options::default();
    assert_eq!(options.work_budget, crate::decompile::limits::WORK_BUDGET);
    assert!(options.constants && options.conditions);
    // Building and simplifying a fixture uses a small part of it.
    let fixtures = shaped_fixtures();
    let build = ssa_build::build(&fixtures[0].1, &BuildOptions::default()).unwrap();
    let mut function = build.function;
    let stats = run(&mut function, &options);
    assert!(stats.work > 0 && stats.work < 100_000, "{}", stats.work);
    assert_eq!(stats.values_before, build.stats.values);
    assert_eq!(stats.values_after, function.values.len());
}

#[test]
fn xor_zero_idiom_folds_across_many_sibling_switch_arms() {
    // 20 sibling arms each compute `Extract(0, r8, 32) ^ Extract(0, r8, 32)`,
    // overflowing the per-key value-numbering candidate list. `Cx::same` must
    // still fold every arm to 0 so `LiveIn(r8)` has no surviving uses.
    let mut s = Sketch::new();
    let r8 = s.int(64);
    let sel = s.int(64);
    let arm_count = 20usize;
    let mut chains = Vec::with_capacity(arm_count);
    let mut conds = Vec::with_capacity(arm_count);
    for i in 0..arm_count {
        let blk = if i == 0 { 0u32 } else { s.block() };
        chains.push(blk);
        let k = s.k(i as u128, 64);
        conds.push(s.place(
            Op::Cmp {
                pred: Pred::Eq,
                a: sel,
                b: k,
            },
            1,
            Class::Int,
        ));
    }
    let mut arms = Vec::with_capacity(arm_count);
    for i in 0..arm_count {
        let arm = s.block();
        let e1 = s.place(Op::Extract { lo: 0, v: r8 }, 32, Class::Int);
        let e2 = s.place(Op::Extract { lo: 0, v: r8 }, 32, Class::Int);
        let zero = s.bin(BinaryOp::Xor, e1, e2, 32);
        let z64 = s.place(
            Op::Ext {
                signed: false,
                v: zero,
            },
            64,
            Class::Int,
        );
        let tag = s.k(i as u128, 64);
        let res = s.bin(BinaryOp::Add, z64, tag, 64);
        s.returns(arm, &[res]);
        arms.push(arm);
    }
    for i in 0..arm_count {
        let cur = chains[i];
        if i + 1 < arm_count {
            s.terminate(
                cur,
                Terminator::Branch {
                    cond: conds[i],
                    then_: arms[i],
                    else_: chains[i + 1],
                },
            );
        } else {
            s.terminate(cur, Terminator::Jump(arms[i]));
        }
    }
    let before = s.finish();
    let (after, _) = simplified(&before);
    check_structure("xor_zero_idiom_20_arms", &before, &after);
    // Every arm returns its tag constant directly; r8 LiveIn is completely gone.
    for (i, &arm) in arms.iter().enumerate() {
        let Terminator::Return { values, .. } = &after.blocks[arm as usize].term else {
            panic!("expected return in arm {i}");
        };
        assert_eq!(after.value(values[0].1).op, Op::constant(i as u128));
    }
}
