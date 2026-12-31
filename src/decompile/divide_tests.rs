//! ARM integer division from instruction bytes. `UDIV` and `SDIV` give zero
//! for a zero divisor, and `SDIV` gives the most negative value for that
//! value over minus one. The text is C's `/` where the function shows that
//! neither can happen, and a call of the helper with the instruction's
//! results (`include/zword.h`) everywhere else. Each expected text is worked
//! out from the instructions.

use super::DecompilationStatus;
use super::calls::NoCallees;
use super::divide_facts::plain_quotient;
use super::dom::tests::Rng;
use super::eval;
use super::hir::{BlockId, Function, Op, Pred, Terminator, ValueId};
use super::pipeline::{GraphSideInfo, build_options, native};
use super::profile::{self, SemanticProfile};
use super::rules::tests::Sketch;
use super::system_float_values_tests::graph;
use crate::analysis::FunctionGraph;
use crate::ir::{BinaryOp, lift_function_for_profile};

/// Blocks of instruction bytes, each with the indexes of its successors. A
/// block without one returns.
type Blocks<'a> = &'a [(&'a [&'a [u8]], &'a [usize])];

fn linked(mut graph: FunctionGraph) -> FunctionGraph {
    for block in &mut graph.blocks {
        let last = block.instructions.len() - 1;
        for (index, record) in block.instructions.iter_mut().enumerate() {
            if index < last {
                record.successors = vec![record.address + u64::from(record.size)].into();
            } else if block.successors.is_empty() {
                record.flow = "return".into();
            } else {
                record.successors = block.successors.clone();
                if block.successors.len() == 2 {
                    record.flow = "conditional_branch".into();
                }
            }
        }
    }
    graph
}

fn t32(blocks: Blocks<'_>) -> FunctionGraph {
    let mut graph = linked(graph("elf", "arm", 0x8000, blocks));
    graph.arm_mode = Some(crate::arm32::ArmMode::Thumb);
    graph
}

fn a64(blocks: Blocks<'_>) -> FunctionGraph {
    linked(graph("elf", "aarch64", 0x10000, blocks))
}

fn shown(graph: &FunctionGraph, dispatcher: &'static SemanticProfile) -> String {
    let profile = profile::for_graph(dispatcher, graph);
    let ir = lift_function_for_profile(graph, profile);
    let side = GraphSideInfo::for_semantics(graph, profile, &NoCallees);
    let output = native(ir, side, profile, &build_options(profile), &NoCallees);
    let text = output.decompilation.text();
    assert_eq!(
        output.decompilation.status,
        DecompilationStatus::Complete,
        "{text}"
    );
    assert!(output.fallback.is_none(), "{text}");
    text
}

/// The current text has `expected`, and in no case a conditional the
/// function does not have.
fn has(graph: &FunctionGraph, expected: &str) {
    let text = shown(graph, profile::current());
    assert!(text.contains(expected), "missing {expected:?} in:\n{text}");
    assert!(!text.contains('?') && !text.contains("({"), "{text}");
}

const BX_LR: &[u8] = &[0x70, 0x47];
/// `udiv r0, r0, r1` and `sdiv r0, r0, r1`.
const UDIV: &[u8] = &[0xb0, 0xfb, 0xf1, 0xf0];
const SDIV: &[u8] = &[0x90, 0xfb, 0xf1, 0xf0];
/// `movs r0, #0`.
const ZERO: &[u8] = &[0x00, 0x20];

/// `first` in front of `udiv`/`sdiv r0, r0, r1; bx lr`.
fn after(first: &[&'static [u8]], divide: &'static [u8]) -> FunctionGraph {
    let code: Vec<&[u8]> = first.iter().copied().chain([divide, BX_LR]).collect();
    t32(&[(&code, &[])])
}

/// `test` ends in a branch that skips the division: the two blocks after it
/// are `udiv`/`sdiv r0, r0, r1; bx lr` and `movs r0, #0; bx lr`.
fn behind(test: &[&[u8]], divide: &[u8]) -> FunctionGraph {
    t32(&[
        (test, &[1, 2]),
        (&[divide, BX_LR], &[]),
        (&[ZERO, BX_LR], &[]),
    ])
}

#[test]
fn an_unguarded_division_is_the_helper_with_dividend_then_divisor() {
    has(&after(&[], UDIV), "return zw_arm_udiv32(arm_r0, arm_r1);");
    has(&after(&[], SDIV), "return zw_arm_sdiv32(arm_r0, arm_r1);");
    // udiv r0, r1, r0
    let reversed = after(&[], &[0xb1, 0xfb, 0xf0, 0xf0]);
    has(&reversed, "return zw_arm_udiv32(arm_r1, arm_r0);");
    // ldrb r1, [r1]: a byte can be zero.
    has(
        &after(&[&[0x09, 0x78]], UDIV),
        "return zw_arm_udiv32(arm_r0, *arm_r1);",
    );
}

#[test]
fn a_constant_divisor_is_plain_c() {
    // movs r1, #10
    let ten: &[u8] = &[0x0a, 0x21];
    has(&after(&[ten], UDIV), "return arm_r0 / 0xa;");
    has(&after(&[ten], SDIV), "return (int32_t)arm_r0 / 0xa;");
    // mvn r1, #9: -10 as a signed divisor, 0xfffffff6 as an unsigned one.
    let minus_ten: &[u8] = &[0x6f, 0xf0, 0x09, 0x01];
    has(&after(&[minus_ten], SDIV), "return (int32_t)arm_r0 / -0xa;");
    has(&after(&[minus_ten], UDIV), "return arm_r0 / 0xfffffff6;");
    // mvn r1, #0: the most negative dividend over -1 overflows in C.
    let minus_one: &[u8] = &[0x6f, 0xf0, 0x00, 0x01];
    has(
        &after(&[minus_one], SDIV),
        "return zw_arm_sdiv32(arm_r0, 0xffffffff);",
    );
    has(&after(&[minus_one], UDIV), "return arm_r0 / 0xffffffff;");
    // uxth r0, r0 first: a dividend that is never negative.
    let halfword: &[u8] = &[0x80, 0xb2];
    let text = shown(&after(&[halfword, minus_one], SDIV), profile::current());
    assert!(text.contains(" / -1;"), "{text}");
    // movs r1, #0
    has(
        &after(&[&[0x00, 0x21]], UDIV),
        "return zw_arm_udiv32(arm_r0, 0);",
    );
}

#[test]
fn bits_of_the_divisor_itself_show_it_is_not_zero() {
    // orr r1, r1, #1: an odd divisor is not 0, and can be -1.
    let odd: &[u8] = &[0x41, 0xf0, 0x01, 0x01];
    has(&after(&[odd], UDIV), "return arm_r0 / (arm_r1 | 1);");
    has(
        &after(&[odd], SDIV),
        "return zw_arm_sdiv32(arm_r0, arm_r1 | 1);",
    );
    // uxtb r1, r1; adds r1, #1: 1 to 256.
    let byte: &[u8] = &[0xc9, 0xb2];
    let plus_one: &[u8] = &[0x01, 0x31];
    has(&after(&[byte, plus_one], UDIV), "return arm_r0 / (");
    has(
        &after(&[byte, plus_one], SDIV),
        "return (int32_t)arm_r0 / (",
    );
    // lsls r1, r1, #1 after both: 2 to 512.
    let twice: &[u8] = &[0x49, 0x00];
    has(&after(&[byte, plus_one, twice], UDIV), "return arm_r0 / (");
    // Without the uxtb, twice 0x80000000 is 0.
    has(
        &after(&[plus_one, twice], UDIV),
        "return zw_arm_udiv32(arm_r0, ",
    );
    // adds r1, #1 alone wraps to 0.
    has(
        &after(&[plus_one], UDIV),
        "return zw_arm_udiv32(arm_r0, arm_r1 + 1);",
    );
    // orr r1, r1, #1; lsls r1, r1, #9: bit 9 is set.
    let by_nine: &[u8] = &[0x49, 0x02];
    has(&after(&[odd, by_nine], UDIV), "return arm_r0 / (");
    // eor r1, r1, #8; lsls r1, r1, #29 after both: every set bit is shifted
    // out.
    let flip: &[u8] = &[0x81, 0xf0, 0x08, 0x01];
    let by_29: &[u8] = &[0x49, 0x07];
    has(
        &after(&[odd, by_nine, flip, by_29], UDIV),
        "return zw_arm_udiv32(arm_r0, ",
    );
}

#[test]
fn a_test_every_path_to_the_division_takes_shows_the_divisor() {
    // cbz r1, 0x8008
    let nonzero: &[&[u8]] = &[&[0x11, 0xb1]];
    has(&behind(nonzero, UDIV), "arm_r0 / arm_r1");
    // Not zero, but -1 is left.
    has(&behind(nonzero, SDIV), "zw_arm_sdiv32(arm_r0, arm_r1)");
    // cmp r1, #0; ble 0x800a: positive.
    let positive: &[&[u8]] = &[&[0x00, 0x29], &[0x02, 0xdd]];
    let text = shown(&behind(positive, SDIV), profile::current());
    assert!(text.contains(" / ") && !text.contains("zw_arm"), "{text}");
    has(&behind(positive, UDIV), "arm_r0 / arm_r1");
    // cmp r1, #1; bls: above 1, and the division is by r1 - 1.
    let above_one = t32(&[
        (&[&[0x01, 0x29], &[0x03, 0xd9]], &[1, 2]),
        (&[&[0x01, 0x39], UDIV, BX_LR], &[]),
        (&[ZERO, BX_LR], &[]),
    ]);
    has(&above_one, "arm_r0 / (arm_r1 - 1)");
    // cmp r1, #5; beq 0x800a: says nothing about zero.
    let not_five: &[&[u8]] = &[&[0x05, 0x29], &[0x02, 0xd0]];
    has(&behind(not_five, UDIV), "zw_arm_udiv32(arm_r0, arm_r1)");
    // cbnz r1, 0x8008: the division runs for a zero divisor only.
    let zero: &[&[u8]] = &[&[0x11, 0xb9]];
    has(&behind(zero, UDIV), "zw_arm_udiv32(arm_r0, arm_r1)");
}

/// The path around the test reaches the division too.
#[test]
fn a_test_some_paths_skip_shows_nothing() {
    let graph = t32(&[
        // cbz r2, 0x8006 (the division)
        (&[&[0x0a, 0xb1]], &[1, 2]),
        // nop; cbz r1, 0x800c
        (&[&[0x00, 0xbf], &[0x11, 0xb1]], &[2, 3]),
        (&[UDIV, BX_LR], &[]),
        (&[ZERO, BX_LR], &[]),
    ]);
    has(&graph, "zw_arm_udiv32(arm_r0, arm_r1)");
}

/// `udiv r0, r0, r1; subs r1, #1; bne` back to the division. The divisor
/// is not zero in a later round; in the first one it is not only where a
/// `cbz r1` stands before the loop.
#[test]
fn a_divisor_that_counts_down_to_zero_is_not_zero_in_its_loop() {
    let count_down = |first: &[u8], into: &[usize]| {
        t32(&[
            (&[first], into),
            (&[UDIV, &[0x01, 0x39], &[0xfb, 0xd1]], &[2, 1]),
            // str r0, [r2]
            (&[&[0x10, 0x60], BX_LR], &[]),
        ])
    };
    // cbz r1, 0x800a
    let text = shown(&count_down(&[0x19, 0xb1], &[1, 2]), profile::current());
    assert!(text.contains(" / "), "{text}");
    assert!(!text.contains("zw_arm"), "{text}");
    // nop
    let text = shown(&count_down(&[0x00, 0xbf], &[1]), profile::current());
    assert!(text.contains("zw_arm_udiv32("), "{text}");
}

/// A divisor that is replaced by 1 when it is zero: by a branch around
/// `movs r1, #1`, and by `cmp w1, #0; csinc w1, w1, wzr, ne`. Each value it
/// can come from is not zero, the first by its condition.
#[test]
fn a_divisor_replaced_when_it_is_zero_is_not_zero() {
    let branch = t32(&[
        // cbnz r1, 0x8004
        (&[&[0x01, 0xb9]], &[1, 2]),
        (&[&[0x01, 0x21]], &[2]),
        (&[UDIV, BX_LR], &[]),
    ]);
    let words = [0x7100_003fu32, 0x1a9f_1421, 0x1ac1_0800].map(u32::to_le_bytes);
    let select = a64(&[(&[&words[0], &words[1], &words[2], RET], &[])]);
    for (graph, dividend) in [(branch, "arm_r0 / "), (select, "(uint32_t)x0 / ")] {
        let text = shown(&graph, profile::current());
        assert!(text.contains(dividend), "{text}");
        assert!(!text.contains("zw_arm"), "{text}");
    }
}

/// `movs r1, #10; sdiv r0, r0, r1; adds r0, #1`: the sum is of the
/// quotient's bits, so it cannot overflow.
#[test]
fn a_signed_quotient_more_is_computed_with_is_unsigned() {
    let ten: &[u8] = &[0x0a, 0x21];
    let plus_one: &[u8] = &[0x01, 0x30];
    has(
        &t32(&[(&[ten, SDIV, plus_one, BX_LR], &[])]),
        "return (uint32_t)((int32_t)arm_r0 / 0xa) + 1;",
    );
}

/// `mls r0, r1, r3, r0` after `udiv r3, r0, r1`: the remainder keeps the
/// quotient it is computed from.
#[test]
fn a_remainder_multiplies_the_quotient_back() {
    let quotient: &[u8] = &[0xb0, 0xfb, 0xf1, 0xf3];
    let back: &[u8] = &[0x01, 0xfb, 0x13, 0x00];
    has(
        &t32(&[(&[quotient, back, BX_LR], &[])]),
        "zw_arm_udiv32(arm_r0, arm_r1)",
    );
}

const RET: &[u8] = &[0xc0, 0x03, 0x5f, 0xd6];

#[test]
fn aarch64_divides_at_the_width_of_its_registers() {
    let one = |word: u32| a64(&[(&[&word.to_le_bytes(), RET], &[])]);
    // udiv x0, x1, x0 / udiv w0, w1, w0
    has(&one(0x9ac0_0820), "return zw_arm_udiv64(x1, x0);");
    has(&one(0x1ac0_0820), "return zw_arm_udiv32(x1, x0);");
    // sdiv x0, x1, x0 / sdiv w0, w1, w0
    has(&one(0x9ac0_0c20), "return zw_arm_sdiv64(x1, x0);");
    has(&one(0x1ac0_0c20), "return zw_arm_sdiv32(x1, x0);");
    // udiv x0, x1, xzr / udiv x0, xzr, x1
    has(&one(0x9adf_0820), "return zw_arm_udiv64(x1, 0);");
    has(&one(0x9ac1_0be0), "return zw_arm_udiv64(0, x1);");
    // udiv x0, x1, x1: 1, or 0 for a zero.
    has(&one(0x9ac1_0820), "return (uint64_t)((uint64_t)x1 != 0);");
}

/// `cbz x1, ...` says nothing about W1, and `cbz w1, ...` does.
#[test]
fn a_test_of_the_whole_register_says_nothing_about_its_low_half() {
    // udiv w0, w0, w1; mov x0, #0
    let divide: &[u8] = &0x1ac1_0800u32.to_le_bytes();
    let zero: &[u8] = &0xd280_0000u32.to_le_bytes();
    let behind = |test: u32| {
        a64(&[
            (&[&test.to_le_bytes()], &[1, 2]),
            (&[divide, RET], &[]),
            (&[zero, RET], &[]),
        ])
    };
    has(&behind(0xb400_0061), "zw_arm_udiv32(x0, x1)");
    // movz w1, #10; sdiv w0, w0, w1: X0 is the quotient's bits, not its sign.
    let words = [0x5280_0141u32, 0x1ac1_0c00].map(u32::to_le_bytes);
    has(
        &a64(&[(&[&words[0], &words[1], RET], &[])]),
        "return (uint32_t)((int32_t)x0 / 0xa);",
    );
    let text = shown(&behind(0x3400_0061), profile::current());
    assert!(text.contains("(uint32_t)x0 / (uint32_t)x1"), "{text}");
}

/// `udiv w0, w0, w1; add x0, x0, #1`: the quotient is read as the whole
/// register, so the sum carries into the upper half.
#[test]
fn a_quotient_read_in_place_has_the_width_of_its_register() {
    let words = [0x1ac1_0800u32, 0x9100_0400].map(u32::to_le_bytes);
    has(
        &a64(&[(&[&words[0], &words[1], RET], &[])]),
        "return (uint64_t)zw_arm_udiv32(x0, x1) + 1;",
    );
}

/// The plans of 0.2.2 end below semantic bit 77: both instruction sets
/// printed an intrinsic with the registers in name order.
#[test]
fn earlier_plans_keep_the_intrinsic() {
    let old = profile::before_exact_division();
    let t32 = after(&[], SDIV);
    let a64 = a64(&[(&[&0x1ac0_0c20u32.to_le_bytes(), RET], &[])]);
    let text = shown(&t32, old);
    assert!(
        text.contains("__aarch64_divide_bits32_signed__arm_r0(arm_r0=arm_r0, arm_r1=arm_r1)"),
        "{text}"
    );
    let text = shown(&a64, old);
    assert!(
        text.contains("__aarch64_divide_bits32_signed__x0(x0=x0, x1=x1)"),
        "{text}"
    );
    // ARM32 division is C from bit 84.
    let text = shown(&t32, profile::before_operand_roles());
    assert!(
        text.contains("__aarch64_divide_bits32_signed__arm_r0("),
        "{text}"
    );
}

/// Random values of a block, by width: 1 bit, and 8 to 64.
#[derive(Clone, Default)]
struct Pool {
    conditions: Vec<ValueId>,
    values: Vec<(ValueId, u16)>,
}

const CONSTANTS: [u64; 14] = [
    0,
    1,
    2,
    7,
    8,
    9,
    0x1d,
    0xff,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_fff0,
    0xffff_ffff,
    0x1_0000_0000,
    u64::MAX,
];

/// One more value of the current block, from those of `pool`.
fn grow(sketch: &mut Sketch, rng: &mut Rng, pool: &mut Pool) {
    let (a, bits) = pool.values[rng.below(pool.values.len() as u64) as usize];
    let other = |sketch: &mut Sketch, rng: &mut Rng| {
        let same: Vec<_> = pool.values.iter().filter(|value| value.1 == bits).collect();
        if rng.below(3) == 0 {
            same[rng.below(same.len() as u64) as usize].0
        } else {
            let constant = CONSTANTS[rng.below(CONSTANTS.len() as u64) as usize];
            sketch.k(u128::from(constant), bits)
        }
    };
    let width = [8, 16, 32, 64][rng.below(4) as usize];
    let op = match rng.below(12) {
        0 | 1 if width > bits => {
            let signed = rng.below(2) == 0;
            pool.values
                .push((sketch.op(Op::Ext { signed, v: a }, width), width));
            return;
        }
        0 | 1 if width < bits => {
            pool.values
                .push((sketch.op(Op::Extract { lo: 0, v: a }, width), width));
            return;
        }
        2 => Op::Not(a),
        3 => Op::Neg(a),
        4 | 5 if !pool.conditions.is_empty() => Op::Select {
            c: pool.conditions[rng.below(pool.conditions.len() as u64) as usize],
            t: a,
            f: other(sketch, rng),
        },
        6 if pool.conditions.len() > 1 => {
            let count = pool.conditions.len() as u64;
            let (a, b) = (rng.below(count) as usize, rng.below(count) as usize);
            let (a, b) = (pool.conditions[a], pool.conditions[b]);
            let op = match rng.below(3) {
                0 => Op::Not(a),
                1 => Op::Bin(BinaryOp::And, a, b),
                _ => Op::Bin(BinaryOp::Or, a, b),
            };
            pool.conditions.push(sketch.op(op, 1));
            return;
        }
        7 | 8 => {
            let pred = [
                Pred::Eq,
                Pred::Ne,
                Pred::Ult,
                Pred::Uge,
                Pred::Slt,
                Pred::Sgt,
            ][rng.below(6) as usize];
            let b = other(sketch, rng);
            pool.conditions.push(sketch.cmp(pred, a, b));
            return;
        }
        _ => {
            let op = [
                BinaryOp::Add,
                BinaryOp::Subtract,
                BinaryOp::Xor,
                BinaryOp::Or,
                BinaryOp::And,
                BinaryOp::ShiftLeft,
                BinaryOp::ShiftRight,
            ][rng.below(7) as usize];
            Op::Bin(op, a, other(sketch, rng))
        }
    };
    pool.values.push((sketch.op(op, bits), bits));
}

/// What a random value gives for the function's inputs.
fn value_of(function: &Function, id: ValueId, held: &[Option<u128>], inputs: &[u128]) -> u128 {
    if let Some(value) = held[id as usize] {
        return value;
    }
    let value = function.value(id);
    let of = |id| value_of(function, id, held, inputs);
    let result = match value.op {
        Op::Const(constant) => constant.get(),
        Op::LiveIn(var) => inputs[usize::from(var)],
        Op::Not(v) => !of(v),
        Op::Neg(v) => of(v).wrapping_neg(),
        Op::Ext { signed, v } => {
            let from = function.value(v).bits;
            let value = of(v);
            if signed && value >> (from - 1) == 1 {
                value | !eval::mask(from)
            } else {
                value
            }
        }
        Op::Extract { lo: 0, v } => of(v),
        Op::Bin(op, a, b) => eval::binary(op, of(a), of(b), value.bits),
        Op::Select { c, t, f } => {
            if of(c) == 1 {
                of(t)
            } else {
                of(f)
            }
        }
        Op::Cmp { pred, a, b } => {
            u128::from(eval::compare(pred, of(a), of(b), function.value(a).bits))
        }
        ref other => unreachable!("{other:?}"),
    };
    result & eval::mask(value.bits)
}

/// Run `function` and give `at` what is held each time `block` runs.
fn run(function: &Function, inputs: &[u128], block: BlockId, at: &mut dyn FnMut(&[Option<u128>])) {
    let mut held = vec![None; function.values.len()];
    let (mut here, mut from) = (0, None);
    for _ in 0..64 {
        let current = &function.blocks[here as usize];
        let joined: Vec<_> = current
            .phis
            .iter()
            .map(|&phi| match &function.value(phi).op {
                Op::Phi { inputs: edges, .. } => {
                    let &(_, input) = edges.iter().find(|edge| Some(edge.0) == from).unwrap();
                    value_of(function, input, &held, inputs)
                }
                _ => unreachable!(),
            })
            .collect();
        for (&phi, value) in current.phis.iter().zip(joined) {
            held[phi as usize] = Some(value);
        }
        for &id in &current.body {
            held[id as usize] = None;
            held[id as usize] = Some(value_of(function, id, &held, inputs));
        }
        if here == block {
            at(&held);
        }
        from = Some(here);
        here = match current.term {
            Terminator::Jump(next) => next,
            Terminator::Branch { cond, then_, else_ } => {
                if value_of(function, cond, &held, inputs) == 1 {
                    then_
                } else {
                    else_
                }
            }
            _ => return,
        };
    }
}

/// Every division judged to be C's is one, on random functions of two
/// shapes run for many inputs: a join of two paths with a branch after it,
/// and a loop.
#[test]
fn no_run_reaches_a_plain_division_with_operands_c_leaves_undefined() {
    let mut rng = Rng(0x5eed);
    let mut plain = [0u32; 2];
    for round in 0..4_000u32 {
        let looping = round % 2 == 1;
        let mut sketch = Sketch::new();
        let mut entry = Pool::default();
        entry.values.push((sketch.int(8), 8));
        entry.values.push((sketch.int(32), 32));
        let zero = sketch.k(0, 32);
        let y = entry.values[1].0;
        entry.conditions.push(sketch.cmp(Pred::Ne, y, zero));
        for _ in 0..rng.below(6) {
            grow(&mut sketch, &mut rng, &mut entry);
        }
        let pick = |rng: &mut Rng, pool: &Pool, bits: u16| {
            let same: Vec<_> = pool.values.iter().filter(|v| v.1 == bits).collect();
            same[rng.below(same.len() as u64) as usize].0
        };
        let any = |rng: &mut Rng, pool: &Pool| {
            pool.conditions[rng.below(pool.conditions.len() as u64) as usize]
        };
        let (cond, query, pool);
        if looping {
            // 0 -> 1 or 3; 1 -> 1 or 2; 2 -> 3
            cond = any(&mut rng, &entry);
            let first = pick(&mut rng, &entry, 32);
            let body = sketch.block();
            let phi = sketch.op(
                Op::Phi {
                    var: 1,
                    inputs: vec![(0, first), (body, first)].into(),
                },
                32,
            );
            let mut inner = entry.clone();
            inner.values.push((phi, 32));
            for _ in 0..2 + rng.below(6) {
                inner.values.push((phi, 32));
                grow(&mut sketch, &mut rng, &mut inner);
            }
            let next = pick(&mut rng, &inner, 32);
            if let Op::Phi { inputs, .. } = &mut sketch.function.values[phi as usize].op {
                inputs[1].1 = next;
            }
            let again = any(&mut rng, &inner);
            let (after, end) = (sketch.block(), sketch.block());
            let (then_, else_) = if rng.below(2) == 0 {
                (body, after)
            } else {
                (after, body)
            };
            sketch.terminate(
                0,
                Terminator::Branch {
                    cond,
                    then_: body,
                    else_: end,
                },
            );
            sketch.terminate(
                body,
                Terminator::Branch {
                    cond: again,
                    then_,
                    else_,
                },
            );
            sketch.terminate(after, Terminator::Jump(end));
            sketch.returns(end, &[]);
            query = if rng.below(2) == 0 { body } else { after };
            pool = inner;
        } else {
            // 0 -> 1 or 2; 1 -> 3 and 2 -> 3, or 0 -> 3 straight; 3 -> 4 or 5
            cond = any(&mut rng, &entry);
            let one = sketch.block();
            let mut left = entry.clone();
            for _ in 0..rng.below(3) {
                grow(&mut sketch, &mut rng, &mut left);
            }
            let l = pick(&mut rng, &left, 32);
            let r = pick(&mut rng, &entry, 32);
            let join = sketch.block();
            let phi = sketch.op(
                Op::Phi {
                    var: 1,
                    inputs: vec![(0, r), (one, l)].into(),
                },
                32,
            );
            let mut inner = entry.clone();
            for _ in 0..1 + rng.below(5) {
                inner.values.push((phi, 32));
                grow(&mut sketch, &mut rng, &mut inner);
            }
            let test = any(&mut rng, &inner);
            let (yes, no) = (sketch.block(), sketch.block());
            sketch.terminate(
                0,
                Terminator::Branch {
                    cond,
                    then_: one,
                    else_: join,
                },
            );
            sketch.terminate(one, Terminator::Jump(join));
            sketch.terminate(
                join,
                Terminator::Branch {
                    cond: test,
                    then_: yes,
                    else_: no,
                },
            );
            sketch.returns(yes, &[]);
            sketch.returns(no, &[]);
            query = if rng.below(2) == 0 { yes } else { no };
            pool = inner;
        }
        let function = sketch.finish();
        let wide: Vec<_> = pool.values.iter().filter(|value| value.1 >= 32).collect();
        for _ in 0..4 {
            let n = wide[rng.below(wide.len() as u64) as usize].0;
            let d = wide[rng.below(wide.len() as u64) as usize].0;
            let signed = rng.below(2) == 0;
            if !plain_quotient(&function, query, Some(n), Some(d), 32, signed) {
                continue;
            }
            let leaf = matches!(function.value(d).op, Op::Const(_));
            plain[usize::from(looping)] += u32::from(!leaf);
            for x in (0..12).chain(124..132).chain(250..256) {
                for y in [
                    0,
                    1,
                    2,
                    9,
                    0x7fff_ffff,
                    0x8000_0000,
                    0xffff_fff0,
                    0xffff_ffff,
                ] {
                    run(&function, &[x, y], query, &mut |held| {
                        let low = |id| value_of(&function, id, held, &[x, y]) & eval::mask(32);
                        let overflow = signed && low(n) == 0x8000_0000 && low(d) == 0xffff_ffff;
                        assert!(
                            low(d) != 0 && !overflow,
                            "round {round}, x {x:#x}, y {y:#x}: v{n} / v{d}, signed {signed}\n\
                             {:#?}\n{:#?}",
                            function.values,
                            function.blocks
                        );
                    });
                }
            }
        }
    }
    // The shapes do exercise the facts.
    assert!(plain[0] > 100 && plain[1] > 100, "{plain:?}");
}
