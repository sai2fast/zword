//! Pushes of argument registers that only move the stack pointer.
//!
//! `push {r3, r4, r5, lr}` keeps the stack aligned and
//! `push {r0, r1, r4, lr}` makes room for locals: the words of r0-r3 are
//! filler, not arguments. Such a store is dropped when nothing can read the
//! word before it is overwritten. A push of argument registers alone (a
//! variadic function's) is kept.

use super::hir::{ArgLoc, Class, Function, Op, Terminator, ValueId, VarId};
use crate::ir::BinaryOp;
use crate::ssa::Variable;

const WORD: i64 = 4;
/// Most constants added to the stack pointer one after another.
const MAX_CHAIN: usize = 16;

/// A pushed argument register: its store, and its slot from the entry SP.
struct Filler {
    store: ValueId,
    offset: i64,
}

fn stack_pointer(function: &Function) -> Option<VarId> {
    function
        .vars
        .iter()
        .position(|var| matches!(&var.variable, Variable::Register { root } if root == "arm_r13"))
        .map(|sp| sp as VarId)
}

/// Drop the filler stores of the function.
pub(crate) fn remove(function: &mut Function) {
    function.padding_pushes = remove_unread(function, true);
}

/// [`remove`], and also drop the stores only an address may lead to: a
/// compiler pushes any register to make room for a local. Returns the
/// registers of those as bits.
pub(super) fn remove_escaped(function: &mut Function) -> u32 {
    remove(function);
    remove_unread(function, false)
        .iter()
        .filter_map(|name| name.strip_prefix("arm_r")?.parse::<u32>().ok())
        .fold(0, |mask, register| mask | 1 << register)
}

/// Drop the filler stores nothing reads, with or without the uses through
/// an address. Returns the registers they stored.
fn remove_unread(function: &mut Function, escapes: bool) -> Vec<String> {
    let Some(sp) = stack_pointer(function) else {
        return Vec::new();
    };
    let fillers = fillers(function, sp);
    if fillers.is_empty() {
        return Vec::new();
    }
    let read = read(function, sp, &fillers, escapes);
    let mut pushed: Vec<String> = fillers
        .iter()
        .enumerate()
        .filter(|(bit, _)| read & (1 << bit) == 0)
        .map(|(_, filler)| drop_store(function, filler.store))
        .collect();
    pushed.sort_unstable();
    pushed.dedup();
    pushed
}

/// `id` as an offset from the SP at entry, through any chain of constants.
fn stack_offset(function: &Function, mut id: ValueId, sp: VarId) -> Option<i64> {
    let mut offset = 0i32;
    for _ in 0..MAX_CHAIN {
        let (base, constant, negative) = match function.value(id).op {
            Op::LiveIn(var) => return (var == sp).then_some(i64::from(offset)),
            Op::Bin(BinaryOp::Add, a, b) => (a, b, false),
            Op::Bin(BinaryOp::Subtract, a, b) => (a, b, true),
            _ => return None,
        };
        let Op::Const(constant) = function.value(constant).op else {
            return None;
        };
        let constant = constant.get() as u32 as i32;
        offset = if negative {
            offset.wrapping_sub(constant)
        } else {
            offset.wrapping_add(constant)
        };
        id = base;
    }
    None
}

/// The stack offsets used as values: anything but an address, the stack
/// pointer at a call, or the base of another offset.
fn escapes(function: &Function, sp: VarId) -> Vec<i64> {
    let mut found = Vec::new();
    let mut escape = |id: ValueId| found.extend(stack_offset(function, id, sp));
    for value in &function.values {
        match &value.op {
            Op::Load { .. } => {}
            Op::Store { v, .. } => escape(*v),
            Op::Call(site) => site
                .args
                .iter()
                .filter(|arg| arg.loc != ArgLoc::Register(sp))
                .for_each(|arg| escape(arg.value)),
            Op::Bin(BinaryOp::Add | BinaryOp::Subtract, _, b)
                if matches!(function.value(*b).op, Op::Const(_)) => {}
            op => op.for_each_operand(&mut escape),
        }
    }
    found
}

/// The number of the core register whose entry value `id` is.
fn entry_register(function: &Function, id: ValueId) -> Option<u8> {
    let Op::LiveIn(var) = function.value(id).op else {
        return None;
    };
    match &function.vars.get(usize::from(var))?.variable {
        Variable::Register { root } => root.strip_prefix("arm_r")?.parse().ok(),
        _ => None,
    }
}

/// The `...` registers of a variadic function, as bits. It saves them right
/// below the stack arguments and takes the address of the first.
pub(super) fn variadic(function: &Function) -> u32 {
    let Some(sp) = stack_pointer(function) else {
        return 0;
    };
    let saved = saved_registers(function, sp);
    let slot = |register: u8| (i64::from(register) - 4) * WORD;
    let is_saved = |register: u8| {
        saved
            .iter()
            .any(|&(_, offset, r)| r == register && offset == slot(register))
    };
    let lowest = (0..4).rev().take_while(|&r| is_saved(r)).last();
    let Some(lowest) = lowest else {
        return 0;
    };
    let escapes = escapes(function, sp);
    (lowest.max(1)..4)
        .find(|&first| escapes.contains(&slot(first)))
        .map_or(0, |first| 0xf & !0u32 << first)
}

/// The words that hold the entry value of a core register: the store, the
/// slot from the entry SP and the register.
fn saved_registers(function: &Function, sp: VarId) -> Vec<(ValueId, i64, u8)> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.body)
        .filter_map(|&id| match function.value(id).op {
            Op::Store { addr, v, .. } if function.value(v).bits == 32 => Some((
                id,
                stack_offset(function, addr, sp)?,
                entry_register(function, v)?,
            )),
            _ => None,
        })
        .collect()
}

/// The r0-r3 stores of pushes that also save a higher register.
fn fillers(function: &Function, sp: VarId) -> Vec<Filler> {
    let instruction = |id: ValueId| {
        let origin = function.value(id).origin;
        function.origins.members(origin).first().copied()
    };
    let stores = saved_registers(function, sp);
    stores
        .iter()
        .filter(|&&(id, offset, register)| {
            register < 4
                && offset < 0
                && stores
                    .iter()
                    .any(|&(other, _, saved)| saved > 3 && instruction(other) == instruction(id))
        })
        .map(|&(store, offset, _)| Filler { store, offset })
        .collect()
}

/// The fillers (by bit) whose word something may read.
fn read(function: &Function, sp: VarId, fillers: &[Filler], through_address: bool) -> u32 {
    let mask = |wanted: &dyn Fn(i64) -> bool| {
        fillers
            .iter()
            .enumerate()
            .filter(|(_, filler)| wanted(filler.offset))
            .fold(0u32, |mask, (bit, _)| mask | 1 << bit)
    };
    let all = mask(&|_| true);
    let lowest = fillers
        .iter()
        .map(|filler| filler.offset)
        .min()
        .unwrap_or(0);
    let escapes = if through_address {
        escapes(function, sp)
    } else {
        Vec::new()
    };
    // An object may start at any lower slot of the same push.
    let escaped = mask(&|offset| escapes.iter().any(|&at| lowest <= at && at < offset + WORD));
    let bytes = |id: ValueId| i64::from(function.value(id).bits.div_ceil(8));
    // For each memory state, the fillers whose word is still in its slot.
    let mut held = vec![0u32; function.values.len()];
    let mut read = 0;
    loop {
        let mut changed = false;
        for block in &function.blocks {
            for &id in block.phis.iter().chain(&block.body) {
                let value = function.value(id);
                let holds = match &value.op {
                    Op::Phi { inputs, .. } if value.class == Class::Mem => inputs
                        .iter()
                        .fold(0, |mask, &(_, input)| mask | held[input as usize]),
                    Op::Store { mem_in, addr, v } => {
                        let own = fillers.iter().position(|filler| filler.store == id);
                        let covered = stack_offset(function, *addr, sp).map_or(0, |at| {
                            mask(&|offset| at <= offset && offset + WORD <= at + bytes(*v))
                        });
                        held[*mem_in as usize] & !covered | own.map_or(0, |bit| 1 << bit)
                    }
                    Op::Load { mem, addr } => {
                        let seen = match stack_offset(function, *addr, sp) {
                            Some(at) => {
                                mask(&|offset| at < offset + WORD && offset < at + bytes(id))
                            }
                            None => escaped,
                        };
                        if value.uses > 0 {
                            read |= held[*mem as usize] & seen;
                        }
                        0
                    }
                    Op::OpaqueEffect { memory: true, .. } => {
                        read |= escaped;
                        0
                    }
                    // The word may have survived what is not modeled.
                    Op::Unknown { .. } if value.class == Class::Mem => all,
                    Op::Phi { .. } => 0,
                    op => {
                        let mut mask = 0;
                        op.for_each_operand(|operand| mask |= held[operand as usize]);
                        if !matches!(op, Op::CallResult { .. } | Op::Result { .. }) {
                            read |= mask & escaped;
                        }
                        mask
                    }
                };
                if holds & !held[id as usize] != 0 {
                    held[id as usize] |= holds;
                    changed = true;
                }
            }
        }
        if !changed || read == all {
            break;
        }
    }
    // Code outside the function may read the slots a jump leaves in place.
    for block in &function.blocks {
        if let Terminator::IndirectJump {
            values, targets, ..
        }
        | Terminator::Unrecovered {
            values, targets, ..
        } = &block.term
        {
            let returned = values.iter().any(|&(loc, value)| {
                loc.var() == sp && stack_offset(function, value, sp) == Some(0)
            });
            if !returned && targets.is_empty() {
                read |= all;
            }
        }
    }
    read
}

/// Take `store` out of the memory chain. Returns the register it stored.
fn drop_store(function: &mut Function, store: ValueId) -> String {
    let Op::Store { mem_in, addr, v } = function.value(store).op else {
        unreachable!("a filler is a store");
    };
    let mut moved = 0;
    let mut map = |id: ValueId| {
        if id == store {
            moved += 1;
            mem_in
        } else {
            id
        }
    };
    for value in &mut function.values {
        value.op.map_operands(&mut map);
    }
    for block in &mut function.blocks {
        block.term.map_operands(&mut map);
    }
    for block in &mut function.blocks {
        block.body.retain(|&id| id != store);
    }
    function.values[mem_in as usize].uses += moved;
    for operand in [mem_in, addr, v] {
        let uses = &mut function.values[operand as usize].uses;
        *uses = uses.saturating_sub(1);
    }
    function.values[store as usize].uses = 0;
    let Op::LiveIn(var) = function.value(v).op else {
        unreachable!("a filler stores an entry value");
    };
    function.var_name(var)
}
