//! Joins that carry a narrow variable in a wider register.
//!
//! An instruction that writes a 32-bit register clears the upper half, so a
//! loop counter kept in one is a 64-bit join of extended values of which only
//! the low half is read. Such a join becomes a 32-bit one: the text then
//! has one `uint32_t` variable, not a wide one and a copy of its low half.
//! A join of extended characters of which only the character is read becomes
//! an 8-bit one in the same way.

use std::collections::HashMap;

use super::hir::{Class, Function, Op, Value, ValueId};
use super::rules::low_mask;

const WIDE: u16 = 64;
const NARROW: u16 = 32;

/// Narrow the joins of `function` of which only the low half is read;
/// returns how many.
pub(super) fn run(function: &mut Function) -> u32 {
    narrow_to(function, NARROW)
}

/// The same for joins of characters and of 16-bit values, once
/// simplification has dropped the masks that hide them.
pub(super) fn run_characters(function: &mut Function) {
    if narrow_to(function, 8) + narrow_to(function, 16) > 0 {
        function.recount();
    }
}

fn narrow_to(function: &mut Function, bits: u16) -> u32 {
    let mut narrow = low_part_joins(function, bits);
    let joins: Vec<ValueId> = (0..function.values.len() as ValueId)
        .filter(|&id| std::mem::take(&mut narrow[id as usize]))
        .collect();
    if joins.is_empty() {
        return 0;
    }
    for &join in &joins {
        narrow[join as usize] = true;
    }
    for &join in &joins {
        let Op::Phi { var, inputs } = function.value(join).op.clone() else {
            continue;
        };
        let inputs = inputs
            .iter()
            .map(|&(from, input)| {
                let low = if narrow.get(input as usize) == Some(&true) {
                    input
                } else {
                    low_part(function, from as usize, input, bits)
                };
                (from, low)
            })
            .collect();
        function.values[join as usize].op = Op::Phi { var, inputs };
        function.values[join as usize].bits = bits;
    }
    widen_at_use(function, &joins);
    // A read of the low part is the join itself.
    let joined = |function: &Function, id: ValueId| match function.value(id) {
        Value {
            op: Op::Extract { lo: 0, v },
            bits: read,
            ..
        } if *read == bits && narrow.get(*v as usize) == Some(&true) => Some(*v),
        _ => None,
    };
    let same: Vec<ValueId> = (0..function.values.len() as ValueId)
        .map(|id| joined(function, id).unwrap_or(id))
        .collect();
    for value in &mut function.values {
        value.op.map_operands(|operand| same[operand as usize]);
    }
    for block in &mut function.blocks {
        block.body.retain(|&id| same[id as usize] == id);
        block.term.map_operands(|operand| same[operand as usize]);
    }
    joins.len() as u32
}

/// Move the widening of what a narrow join takes to the one other block that
/// reads it: `return sum;` after the loop, not a wide copy on every pass.
fn widen_at_use(function: &mut Function, joins: &[ValueId]) {
    let mut taken = vec![false; function.values.len()];
    for &join in joins {
        function
            .value(join)
            .op
            .for_each_operand(|input| taken[input as usize] = true);
    }
    let mut moves: HashMap<ValueId, Move> = HashMap::new();
    for (home, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            if matches!(function.value(id).op, Op::Ext { v, .. } if taken[v as usize]) {
                moves.insert(id, Move { home, to: None });
            }
        }
    }
    let mut read = |id: ValueId, block: usize, at: Option<usize>| {
        let Some(found) = moves.get_mut(&id) else {
            return;
        };
        match (at, found.to) {
            (Some(at), None) if block != found.home => found.to = Some((block, at)),
            (Some(_), Some((to, _))) if to == block => {}
            _ => drop(moves.remove(&id)),
        }
    };
    for (index, block) in function.blocks.iter().enumerate() {
        for &phi in &block.phis {
            let op = &function.value(phi).op;
            op.for_each_operand(|input| read(input, index, None));
        }
        for (at, &id) in block.body.iter().enumerate() {
            let op = &function.value(id).op;
            op.for_each_operand(|operand| read(operand, index, Some(at)));
        }
        let end = block.body.len();
        block
            .term
            .for_each_operand(|operand| read(operand, index, Some(end)));
    }
    let mut moves: Vec<_> = moves
        .into_iter()
        .filter_map(|(id, found)| Some((found.to?, found.home, id)))
        .collect();
    // The last place first: the others keep their index.
    moves.sort_unstable_by(|a, b| b.cmp(a));
    for &((block, at), _, id) in &moves {
        function.blocks[block].body.insert(at, id);
    }
    for &(_, home, id) in &moves {
        function.blocks[home].body.retain(|&other| other != id);
    }
}

/// Where a value is made, and the block and place to make it instead.
struct Move {
    home: usize,
    to: Option<(usize, usize)>,
}

fn is_constant(function: &Function, id: ValueId) -> bool {
    match function.value(id).op {
        Op::Const(_) => true,
        Op::Ext { v, .. } => matches!(function.value(v).op, Op::Const(_)),
        _ => false,
    }
}

/// Whether a value is a join of 64-bit values, or of 32-bit ones to narrow
/// further.
fn is_wide_join(value: &Value, bits: u16) -> bool {
    matches!(value.op, Op::Phi { .. })
        && value.class == Class::Int
        && (value.bits == WIDE || value.bits == NARROW && bits < NARROW)
}

/// The wide joins that nothing reads but extracts of their low `bits` and
/// other such joins. Below 32 bits each must join values extended from
/// `bits`: a register has no narrower part that arithmetic is done in.
fn low_part_joins(function: &Function, bits: u16) -> Vec<bool> {
    let fits = |input: ValueId| {
        bits == NARROW
            || is_constant(function, input)
            || extended(function, input, bits).is_some()
            || matches!(function.value(input).op, Op::Phi { .. })
    };
    // A join of constants is the value of a condition, which the printer
    // writes as one.
    let mut narrow: Vec<bool> = function
        .values
        .iter()
        .map(|value| {
            is_wide_join(value, bits)
                && matches!(&value.op, Op::Phi { inputs, .. }
                    if inputs.iter().any(|&(_, input)| !is_constant(function, input))
                        && inputs.iter().all(|&(_, input)| fits(input)))
        })
        .collect();
    if !narrow.contains(&true) {
        return narrow;
    }
    let mut wide: Vec<ValueId> = Vec::new();
    let keep = |narrow: &mut Vec<bool>, wide: &mut Vec<ValueId>, id: ValueId| {
        if std::mem::take(&mut narrow[id as usize]) {
            wide.push(id);
        }
    };
    for value in &function.values {
        let low = matches!(value.op, Op::Extract { lo: 0, .. }) && value.bits <= bits;
        if !low && !is_wide_join(value, bits) {
            value
                .op
                .for_each_operand(|operand| keep(&mut narrow, &mut wide, operand));
        }
    }
    for block in &function.blocks {
        block
            .term
            .for_each_operand(|operand| keep(&mut narrow, &mut wide, operand));
    }
    wide.extend(
        (0..function.values.len() as ValueId)
            .filter(|&id| is_wide_join(function.value(id), bits) && !narrow[id as usize]),
    );
    while let Some(id) = wide.pop() {
        function
            .value(id)
            .op
            .for_each_operand(|operand| keep(&mut narrow, &mut wide, operand));
    }
    narrow
}

/// The value of `bits` that `id` extends.
fn extended(function: &Function, mut id: ValueId, bits: u16) -> Option<ValueId> {
    while let Op::Ext { v, .. } = function.value(id).op
        && function.value(v).bits >= bits
    {
        id = v;
        if function.value(id).bits == bits {
            return Some(id);
        }
    }
    None
}

/// The low `bits` of `input` where control leaves block `from`.
fn low_part(function: &mut Function, from: usize, input: ValueId, bits: u16) -> ValueId {
    if let Some(narrow) = extended(function, input, bits) {
        return narrow;
    }
    let op = match function.value(input).op {
        Op::Const(value) => return constant(function, input, value.get(), bits),
        Op::Ext { signed, v } if function.value(v).bits < bits => Op::Ext { signed, v },
        _ => Op::Extract { lo: 0, v: input },
    };
    let value = Value {
        op,
        bits,
        ..function.value(input).clone()
    };
    let id = function.values.len() as ValueId;
    function.values.push(value);
    function.blocks[from].body.push(id);
    id
}

fn constant(function: &mut Function, like: ValueId, value: u128, bits: u16) -> ValueId {
    let value = Value {
        op: Op::constant(value & low_mask(bits)),
        bits,
        ..function.value(like).clone()
    };
    function.values.push(value);
    function.values.len() as ValueId - 1
}
