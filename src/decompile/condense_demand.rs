//! Unknown bits nothing observes.
//!
//! A register a call left unknown is often written in part afterwards and
//! then only read in that part: `mov cl, 1` over what a call left in RCX,
//! with only CL compared or passed on; a call preserving the low half of
//! an AArch64 V8 (D8) and only D8 read again. The merged value then still
//! names the unknown, `(unknown_rcx & ~0xff) | 1`, although no bit of the
//! unknown reaches anything the function computes, stores, compares,
//! returns or passes on.
//!
//! This pass computes, for every value, the bits its readers demand,
//! backwards from everything that observes a value whole (a store, a call,
//! a comparison, an exit, an effect intrinsic) through the operations that
//! read only some bits of an operand (a partial insert, an extract, a
//! mask, a low-bit arithmetic result, a join). An unknown of which no bit
//! is demanded reaches nothing observable: it is replaced by zero, and
//! simplification folds the merges it was part of. An unknown of which
//! some bit is demanded stays as it is. Every value takes part, including
//! values nothing reads any more, so the demand is an over-approximation.
//!
//! On a Delphi image a merge of which only the merged low part is demanded
//! becomes that part ([`drop_merges`]): `mov dl, 1` before a callee that
//! reads only DL sets a byte, whatever EDX held.

use super::hir::{ArgLoc, Class, Function, IntrinsicDef, Op, RetLoc, Target, Terminator, ValueId};
use crate::ir::{BinaryOp, CallConvention, Effect, Location, RegisterSlice, Value};
use crate::ssa::Variable;

/// Rounds of demand propagation over the function at most; joins around
/// loops settle in a few.
const MAX_ROUNDS: usize = 64;

fn mask(bits: u16) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// The bits at and below the highest demanded one: what addition,
/// subtraction, multiplication and negation need of their operands.
fn low_fill(demand: u128) -> u128 {
    if demand == 0 {
        0
    } else {
        mask(128 - demand.leading_zeros() as u16)
    }
}

/// Replace every unknown of which no bit is demanded by zero. Returns
/// whether anything changed.
///
/// `float_slices` (profile bit 66) takes an A64 scalar floating-point
/// operation to demand only the operand slices of the registers it reads
/// as operands ([`slice_reads`]).
pub fn run(function: &mut Function, float_slices: bool) -> bool {
    if !function.delphi
        && !function
            .values
            .iter()
            .any(|value| matches!(value.op, Op::Unknown { .. }))
    {
        return false;
    }
    if function.delphi && function.result_bits.is_none() {
        function.result_bits = narrow_result(function);
    }
    let Some(demand) = demanded_bits(function, float_slices) else {
        return false;
    };
    let mut replaced = function.delphi && drop_merges(function, &demand);
    for (value, wanted) in function.values.iter_mut().zip(demand) {
        if matches!(value.op, Op::Unknown { .. })
            && value.class == Class::Int
            && wanted == 0
            && value.uses > 0
        {
            value.op = Op::constant(0);
            replaced = true;
        }
    }
    replaced | (function.delphi && super::x87_split_stores::run(function))
}

/// Turn each merge into the low part of a value nothing demands the rest of
/// into a zero extension of that part.
fn drop_merges(function: &mut Function, demand: &[u128]) -> bool {
    let mut changed = false;
    for (index, &demanded) in demand.iter().enumerate() {
        let value = &function.values[index];
        let Op::Insert { lo: 0, v, .. } = value.op else {
            continue;
        };
        let part = &function.values[v as usize];
        if value.uses > 0
            && value.class == Class::Int
            && part.class == Class::Int
            && part.bits < value.bits
            && demanded & !mask(part.bits) == 0
        {
            function.values[index].op = Op::Ext { signed: false, v };
            changed = true;
        }
    }
    changed
}

/// The width of the result when every return of a Delphi function finds only
/// the low 8 or 16 bits of EAX set over something else: a Boolean, Byte or
/// Word function (`mov al, [ebp-5]`). Its callers read no more.
fn narrow_result(function: &Function) -> Option<u16> {
    let mut width = None;
    for block in &function.blocks {
        let Terminator::Return { values, .. } = &block.term else {
            continue;
        };
        let (_, value) = values
            .iter()
            .find(|(loc, _)| matches!(loc, RetLoc::Integer(_)))?;
        let Op::Insert { lo: 0, v, .. } = function.value(*value).op else {
            return None;
        };
        let part = function.value(v);
        if part.class != Class::Int
            || !matches!(part.bits, 8 | 16)
            || width.is_some_and(|width| width != part.bits)
        {
            return None;
        }
        width = Some(part.bits);
    }
    width
}

/// Bits each value's readers can observe. A landing pad also needs these
/// masks for entry registers the unwinder restores only in part. No mask
/// is safe to use if propagation did not settle within the bound.
pub(super) fn demanded_bits(function: &Function, float_slices: bool) -> Option<Vec<u128>> {
    let count = function.values.len();
    let mut demand = vec![0u128; count];
    let bits = |id: ValueId| function.values[id as usize].bits;
    let constant = |id: ValueId| match function.values[id as usize].op {
        Op::Const(value) => Some(value.get()),
        _ => None,
    };
    let add = |demand: &mut Vec<u128>, id: ValueId, wanted: u128| -> bool {
        let wanted = wanted & mask(bits(id));
        let slot = &mut demand[id as usize];
        let before = *slot;
        *slot |= wanted;
        *slot != before
    };
    // Exits observe their values whole.
    for block in &function.blocks {
        if let Some(width) = function.result_bits
            && let Terminator::Return { values, target, .. } = &block.term
        {
            for &(loc, value) in values {
                let wanted = match loc {
                    RetLoc::Integer(_) => mask(width),
                    _ => u128::MAX,
                };
                add(&mut demand, value, wanted);
            }
            if let Some(target) = target {
                add(&mut demand, *target, u128::MAX);
            }
            continue;
        }
        block.term.for_each_operand(|operand| {
            if (operand as usize) < count {
                add(&mut demand, operand, u128::MAX);
            }
        });
    }
    // The results of each intrinsic, by index, for the merge source of an
    // A64 floating-point operation.
    let mut results: std::collections::HashMap<ValueId, Vec<(u8, ValueId)>> =
        std::collections::HashMap::new();
    if float_slices {
        for (id, value) in function.values.iter().enumerate() {
            if let Op::Result { of, index } = value.op {
                results.entry(of).or_default().push((index, id as ValueId));
            }
        }
    }
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        // Every value, placed or not, takes part: a value nothing reads
        // can only add demand.
        for (index, value) in function.values.iter().enumerate().rev() {
            let id = index as ValueId;
            let wanted = demand[index];
            match &value.op {
                Op::Phi { inputs, .. } => {
                    for &(_, input) in inputs.iter() {
                        changed |= add(&mut demand, input, wanted);
                    }
                }
                Op::Insert { lo, into, v } => {
                    let field = mask(bits(*v)).checked_shl(u32::from(*lo)).unwrap_or(0);
                    changed |= add(&mut demand, *into, wanted & !field);
                    changed |= add(&mut demand, *v, (wanted & field) >> lo);
                }
                Op::Extract { lo, v } => {
                    let part = (wanted & mask(value.bits))
                        .checked_shl(u32::from(*lo))
                        .unwrap_or(0);
                    changed |= add(&mut demand, *v, part);
                }
                Op::Ext { signed, v } => {
                    let width = bits(*v);
                    let mut part = wanted & mask(width);
                    if *signed && wanted & !mask(width) != 0 && width > 0 {
                        part |= 1u128 << (width - 1);
                    }
                    changed |= add(&mut demand, *v, part);
                }
                Op::Not(v) => changed |= add(&mut demand, *v, wanted),
                Op::Neg(v) => changed |= add(&mut demand, *v, low_fill(wanted)),
                Op::Select { c, t, f } => {
                    changed |= add(&mut demand, *c, u128::MAX);
                    changed |= add(&mut demand, *t, wanted);
                    changed |= add(&mut demand, *f, wanted);
                }
                Op::Bin(op, a, b) => {
                    let (a, b) = (*a, *b);
                    match op {
                        BinaryOp::And => match (constant(a), constant(b)) {
                            (_, Some(c)) => changed |= add(&mut demand, a, wanted & c),
                            (Some(c), _) => changed |= add(&mut demand, b, wanted & c),
                            _ => {
                                changed |= add(&mut demand, a, wanted);
                                changed |= add(&mut demand, b, wanted);
                            }
                        },
                        BinaryOp::Or => match (constant(a), constant(b)) {
                            (_, Some(c)) => changed |= add(&mut demand, a, wanted & !c),
                            (Some(c), _) => changed |= add(&mut demand, b, wanted & !c),
                            _ => {
                                changed |= add(&mut demand, a, wanted);
                                changed |= add(&mut demand, b, wanted);
                            }
                        },
                        BinaryOp::Xor => {
                            changed |= add(&mut demand, a, wanted);
                            changed |= add(&mut demand, b, wanted);
                        }
                        BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply => {
                            changed |= add(&mut demand, a, low_fill(wanted));
                            changed |= add(&mut demand, b, low_fill(wanted));
                        }
                        BinaryOp::ShiftLeft if constant(b).is_some_and(|k| k < 128) => {
                            let k = constant(b).unwrap_or(0) as u32;
                            changed |= add(&mut demand, a, wanted >> k);
                            changed |= add(&mut demand, b, u128::MAX);
                        }
                        BinaryOp::ShiftRight if constant(b).is_some_and(|k| k < 128) => {
                            let k = constant(b).unwrap_or(0) as u32;
                            changed |= add(&mut demand, a, wanted.checked_shl(k).unwrap_or(0));
                            changed |= add(&mut demand, b, u128::MAX);
                        }
                        _ => {
                            changed |= add(&mut demand, a, u128::MAX);
                            changed |= add(&mut demand, b, u128::MAX);
                        }
                    }
                }
                // An A64 scalar floating-point operation reads a source
                // register only through its operand slice (D8 of V8).
                Op::Intrinsic { name, args } if float_slices => {
                    let result = merged_result(function, *name)
                        .and_then(|index| {
                            results.get(&id).map(|list| {
                                list.iter()
                                    .filter(|(at, _)| *at == index)
                                    .fold(0, |wanted, (_, value)| wanted | demand[*value as usize])
                            })
                        })
                        .unwrap_or(0);
                    let reads = slice_reads(function, *name, result);
                    for (index, &operand) in args.iter().enumerate() {
                        if (operand as usize) < count {
                            let wanted = reads
                                .as_ref()
                                .and_then(|reads| reads.get(index).copied())
                                .unwrap_or(u128::MAX);
                            changed |= add(&mut demand, operand, wanted);
                        }
                    }
                }
                // A Delphi callee reads only the low part of a byte or word
                // argument (`I386Call::narrow`).
                Op::Call(site) if function.delphi => {
                    let call = match site.convention {
                        Some(CallConvention::I386(call)) => Some(call),
                        _ => None,
                    };
                    if let Target::Indirect { value } = site.target {
                        changed |= add(&mut demand, value, u128::MAX);
                    }
                    if (site.mem as usize) < count {
                        changed |= add(&mut demand, site.mem, u128::MAX);
                    }
                    for arg in &site.args {
                        let ArgLoc::Register(var) = arg.loc;
                        let bits = ["eax", "ecx", "edx"]
                            .into_iter()
                            .find(|root| function.var_is(var, root))
                            .and_then(|root| call?.narrow_bits(root));
                        changed |= add(&mut demand, arg.value, bits.map_or(u128::MAX, mask));
                    }
                }
                // Everything else reads its operands whole.
                op => {
                    op.for_each_operand(|operand| {
                        if (operand as usize) < count {
                            changed |= add(&mut demand, operand, u128::MAX);
                        }
                    });
                }
            }
        }
        if !changed {
            return Some(demand);
        }
    }
    None
}

/// The bits of each argument an A64 scalar floating-point intrinsic reads,
/// in argument order, or `None` for any other intrinsic. `result` is the
/// demand on the destination register's new value.
///
/// A register read as an operand (`Rn`, `Rm`, `Ra`, or a conversion's
/// source) is read in that slice. The register the result merges into
/// (`merge_from`) supplies only the result's bits above the operation's
/// width, and only when Arm's IsMerging(FPCR) holds; below them the result
/// is the operation's, and without merging the upper bits are zero. So it
/// is read in the upper bits `result` demands. Every other argument (FPCR,
/// FPSR) is read whole.
fn slice_reads(function: &Function, name: u32, result: u128) -> Option<Vec<u128>> {
    let IntrinsicDef::Effect { effect, reads, .. } = function.intrinsics.get(name as usize)? else {
        return None;
    };
    let (operands, merge_from, width): (Vec<&Value>, Option<&RegisterSlice>, u16) =
        match effect.as_ref() {
            Effect::Aarch64Float {
                operands,
                merge_from,
                bits,
                ..
            } => (operands.iter().collect(), merge_from.as_ref(), *bits),
            Effect::Aarch64FloatFixed {
                source,
                merge_from,
                floating_bits,
                ..
            } => (vec![source.as_ref()], merge_from.as_ref(), *floating_bits),
            _ => return None,
        };
    let slices: Vec<&RegisterSlice> = operands
        .iter()
        .filter_map(|operand| match operand {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => Some(slice),
                _ => None,
            },
            _ => None,
        })
        .collect();
    let merged = result & !mask(width);
    Some(
        reads
            .iter()
            .map(|&var| {
                let Some(Variable::Register { root }) =
                    function.vars.get(usize::from(var)).map(|var| &var.variable)
                else {
                    return u128::MAX;
                };
                let merges = merge_from.is_some_and(|slice| slice.root == *root);
                let operand = slices.iter().filter(|slice| slice.root == *root).fold(
                    0u128,
                    |wanted, slice| {
                        wanted
                            | mask(u16::from(slice.bits))
                                .checked_shl(u32::from(slice.low_bit))
                                .unwrap_or(0)
                    },
                );
                if merges {
                    operand | merged
                } else if operand != 0 {
                    operand
                } else {
                    u128::MAX
                }
            })
            .collect(),
    )
}

/// The written register an A64 scalar floating-point intrinsic's
/// `merge_from` names: its result index, or `None`.
fn merged_result(function: &Function, name: u32) -> Option<u8> {
    let IntrinsicDef::Effect { effect, writes, .. } = function.intrinsics.get(name as usize)?
    else {
        return None;
    };
    let merge_from = match effect.as_ref() {
        Effect::Aarch64Float { merge_from, .. } | Effect::Aarch64FloatFixed { merge_from, .. } => {
            merge_from.as_ref()?
        }
        _ => return None,
    };
    writes
        .iter()
        .position(|&var| {
            matches!(function.vars.get(usize::from(var)).map(|var| &var.variable),
                Some(Variable::Register { root }) if *root == merge_from.root)
        })
        .and_then(|index| u8::try_from(index).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::rules::tests::Sketch;
    use crate::ir::{Aarch64FloatOp, RegisterName};

    fn read(root: &str, bits: u8) -> Value {
        Value::Read {
            location: Box::new(Location::Register {
                slice: RegisterSlice {
                    root: RegisterName::from(root),
                    low_bit: 0,
                    bits,
                },
            }),
        }
    }

    fn whole(root: &str) -> RegisterSlice {
        RegisterSlice {
            root: RegisterName::from(root),
            low_bit: 0,
            bits: 128,
        }
    }

    /// `mov dl, [byte]` over an incoming EDX: read only as DL, the merge is
    /// the byte; read whole, or outside a Delphi image, it stays.
    #[test]
    fn a_merge_read_only_in_its_low_part_is_that_part() {
        for (delphi, whole, dropped) in [
            (true, false, true),
            (true, true, false),
            (false, false, false),
        ] {
            let mut sketch = Sketch::new();
            sketch.function.delphi = delphi;
            let before = sketch.int(32);
            let byte = sketch.int(8);
            let merged = sketch.op(
                Op::Insert {
                    lo: 0,
                    into: before,
                    v: byte,
                },
                32,
            );
            let read = if whole {
                sketch.op(Op::Not(merged), 32)
            } else {
                sketch.op(Op::Extract { lo: 0, v: merged }, 8)
            };
            sketch.function.blocks[0].term = Terminator::Return {
                values: vec![(RetLoc::Preserved(0), read)],
                target: None,
                stack_pop_bytes: 0,
            };
            sketch.function.recount();
            run(&mut sketch.function, false);
            assert_eq!(
                matches!(sketch.function.value(merged).op, Op::Ext { signed: false, v } if v == byte),
                dropped,
                "delphi {delphi}, whole {whole}"
            );
        }
    }

    /// `mov al, [byte]; ret` returns a byte.
    #[test]
    fn a_result_set_only_in_its_low_byte_is_a_byte() {
        let mut sketch = Sketch::new();
        sketch.function.delphi = true;
        let before = sketch.int(32);
        let byte = sketch.int(8);
        let merged = sketch.op(
            Op::Insert {
                lo: 0,
                into: before,
                v: byte,
            },
            32,
        );
        sketch.function.blocks[0].term = Terminator::Return {
            values: vec![(RetLoc::Integer(0), merged)],
            target: None,
            stack_pop_bytes: 0,
        };
        sketch.function.recount();
        assert!(run(&mut sketch.function, false));
        assert_eq!(sketch.function.result_bits, Some(8));
        assert!(matches!(
            sketch.function.value(merged).op,
            Op::Ext { signed: false, .. }
        ));
    }

    /// V8 after a call: its low half kept, its upper half unknown, as SSA
    /// construction merges them (`Insert { lo: 0, into: unknown, v: low }`).
    fn after_call(sketch: &mut Sketch, root: &str) -> (VarIdOf, ValueId, ValueId) {
        let before = sketch.int(128);
        let Op::LiveIn(var) = sketch.function.value(before).op else {
            panic!("expected the incoming value");
        };
        sketch.function.vars[usize::from(var)].variable = Variable::Register { root: root.into() };
        let low = sketch.op(Op::Extract { lo: 0, v: before }, 64);
        let unknown = sketch.unknown(128);
        let Op::Unknown { cause, .. } = sketch.function.value(unknown).op else {
            panic!("expected the unknown value");
        };
        sketch.function.values[unknown as usize].op = Op::Unknown { var, cause };
        let merged = sketch.op(
            Op::Insert {
                lo: 0,
                into: unknown,
                v: low,
            },
            128,
        );
        (var, unknown, merged)
    }

    type VarIdOf = super::super::hir::VarId;

    /// `fcmp d8, d8` after a call reads only D8, so the upper half of V8
    /// the call left unknown reaches nothing, with bit 66; without it the
    /// comparison reads its argument whole and the unknown stays.
    #[test]
    fn a_float_comparison_demands_only_its_operand_slices() {
        let build = || {
            let mut sketch = Sketch::new();
            let fpcr = sketch.int(64);
            let Op::LiveIn(fpcr_var) = sketch.function.value(fpcr).op else {
                panic!("expected FPCR's incoming value");
            };
            let (v8, unknown, merged) = after_call(&mut sketch, "v8");
            let nzcv = sketch.var(Variable::Nzcv, 0, Class::Flags);
            sketch.function.intrinsics.push(IntrinsicDef::Effect {
                effect: Box::new(Effect::Aarch64Float {
                    op: Aarch64FloatOp::Compare,
                    bits: 64,
                    operands: vec![read("v8", 64), read("v8", 64)],
                    destination: None,
                    merge_from: None,
                }),
                reads: vec![fpcr_var, v8],
                writes: vec![nzcv],
                side_effect: false,
            });
            let compare = sketch.place(
                Op::Intrinsic {
                    name: 0,
                    args: Box::new([fpcr, merged]),
                },
                0,
                Class::Tuple,
            );
            let flags = sketch.place(
                Op::Result {
                    of: compare,
                    index: 0,
                },
                0,
                Class::Flags,
            );
            (sketch.returning(flags), unknown)
        };
        let (mut before, unknown) = build();
        assert!(!run(&mut before, false));
        assert!(matches!(before.value(unknown).op, Op::Unknown { .. }));
        let (mut after, unknown) = build();
        assert!(run(&mut after, true));
        assert_eq!(after.value(unknown).op, Op::constant(0));
    }

    /// `fmul d9, d0, d9` merges the upper half of V9 into its result only
    /// when IsMerging(FPCR) holds: the old V9 is read in D9 and in the upper
    /// bits the result's readers demand. Read as D9 only, the unknown upper
    /// half reaches nothing; returned whole, it stays.
    #[test]
    fn a_merge_source_is_read_in_the_upper_bits_its_result_supplies() {
        let build = |whole_result: bool| {
            let mut sketch = Sketch::new();
            let fpcr = sketch.int(64);
            let Op::LiveIn(fpcr_var) = sketch.function.value(fpcr).op else {
                panic!("expected FPCR's incoming value");
            };
            let v0 = sketch.int(128);
            let Op::LiveIn(v0_var) = sketch.function.value(v0).op else {
                panic!("expected V0's incoming value");
            };
            sketch.function.vars[usize::from(v0_var)].variable =
                Variable::Register { root: "v0".into() };
            let (v9, unknown, merged) = after_call(&mut sketch, "v9");
            sketch.function.intrinsics.push(IntrinsicDef::Effect {
                effect: Box::new(Effect::Aarch64Float {
                    op: Aarch64FloatOp::Multiply,
                    bits: 64,
                    operands: vec![read("v0", 64), read("v9", 64)],
                    destination: Some(whole("v9")),
                    merge_from: Some(whole("v9")),
                }),
                reads: vec![fpcr_var, v0_var, v9],
                writes: vec![v9],
                side_effect: false,
            });
            let product = sketch.place(
                Op::Intrinsic {
                    name: 0,
                    args: Box::new([fpcr, v0, merged]),
                },
                0,
                Class::Tuple,
            );
            let result = sketch.op(
                Op::Result {
                    of: product,
                    index: 0,
                },
                128,
            );
            let observed = if whole_result {
                result
            } else {
                sketch.op(Op::Extract { lo: 0, v: result }, 64)
            };
            (sketch.returning(observed), unknown)
        };
        let (mut low, unknown) = build(false);
        assert!(!run(&mut low.clone(), false));
        assert!(run(&mut low, true));
        assert_eq!(low.value(unknown).op, Op::constant(0));
        let (mut full, unknown) = build(true);
        assert!(!run(&mut full, true));
        assert!(matches!(full.value(unknown).op, Op::Unknown { .. }));
    }
}
