//! The stack arguments of a call whose words lie at the stack pointer of
//! the call, one argument to a word: the values the last stores to those
//! words before the call wrote (the pushes that set the call up).

use crate::ir::{Effect, X86Implicit, X86Repeat};
use crate::ssa::Variable;

use super::super::hir::{ArgLoc, CallSite, Function, IntrinsicDef, Op, ValueId, VarId};
use super::{ArgPlace, Confidence, Frame, MAX_STORE_WALK, RecoveredArg, entry_stack_offset};

/// How many argument words a call is looked at for.
#[derive(Debug, Clone, Copy)]
pub(super) enum WordCount {
    /// The call's evidence says it passes this many.
    Fixed(usize),
    /// Nothing says: at most this many are shown, from the first word up
    /// to the first one that is not found or that the function reads back.
    Guess(usize),
}

/// The leading stack arguments of the call at `site` that are found: words
/// of `word_bytes` bytes, the first of them `base` bytes above the stack
/// pointer at the call, each shown with `confidence`. A word counts as found
/// only where `accepts` takes the store that wrote it, by the memory state it
/// made and the states from the call's back to that one. None without a `frame` or a known stack pointer at the call.
#[allow(clippy::too_many_arguments)]
pub(super) fn arguments(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    word_bytes: u32,
    base: u32,
    count: WordCount,
    confidence: Confidence,
    accepts: &dyn Fn(ValueId, &[ValueId]) -> bool,
) -> Vec<RecoveredArg> {
    let (wanted, fixed) = match count {
        WordCount::Fixed(words) => (words, true),
        WordCount::Guess(words) => (words, false),
    };
    let mut args = Vec::new();
    let Some(frame) = frame else {
        return args;
    };
    let Some(sp_at_call) = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(frame.sp))
        .and_then(|arg| entry_stack_offset(function, arg.value, frame.sp))
    else {
        return args;
    };
    let width = i64::from(word_bytes);
    let first = sp_at_call.wrapping_add(i64::from(base));
    // The last store to each word before the call. The walk ends at the
    // previous call, at a join, or at anything else that is not a store.
    // A store that writes part of a word not yet found leaves that word
    // unknown.
    let mut slots: Vec<Option<Option<ValueId>>> = vec![None; wanted];
    let mut memory = site.mem;
    let mut states = Vec::new();
    for _ in 0..MAX_STORE_WALK {
        states.push(memory);
        if let Some(store) = string_store(function, memory, frame.sp) {
            // `rep movsd` into an argument that is a structure: its words
            // are not what an earlier store left there.
            let Some((offset, bytes)) = store.bytes else {
                break;
            };
            let relative = offset.wrapping_sub(first);
            for (slot, found) in slots.iter_mut().enumerate() {
                let start = width * slot as i64;
                if found.is_none() && relative < start + width && relative + bytes > start {
                    *found = Some(None);
                }
            }
            memory = store.before;
            continue;
        }
        let Some(Op::Store { mem_in, addr, v }) =
            function.values.get(memory as usize).map(|value| &value.op)
        else {
            break;
        };
        if let Some(offset) = entry_stack_offset(function, *addr, frame.sp) {
            let relative = offset.wrapping_sub(first);
            let bytes = i64::from(function.value(*v).bits.div_ceil(8));
            for (slot, found) in slots.iter_mut().enumerate() {
                let start = width * slot as i64;
                if found.is_some() || relative >= start + width || relative + bytes <= start {
                    continue;
                }
                *found = Some(
                    (relative == start && bytes == width && accepts(memory, &states)).then_some(*v),
                );
            }
        } else if fixed {
            // A store to an address not known to be outside the words may
            // have changed one of them.
            break;
        }
        memory = *mem_in;
    }
    for (index, slot) in slots.iter().enumerate() {
        let Some(Some(value)) = slot else {
            break;
        };
        // Without a fixed count only words no load reads back are shown.
        if !fixed && !frame.is_outgoing(first + width * index as i64, width) {
            break;
        }
        args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Stack {
                offset: base + word_bytes * index as u32,
            },
            value: *value,
            confidence,
            float: None,
        });
    }
    args
}

/// What a string instruction stores.
pub(super) struct StringStore {
    /// The memory before it.
    pub(super) before: ValueId,
    /// The offset of its first byte from the stack pointer at entry and the
    /// number of bytes. `None` where the start, the count or the direction
    /// is not known: any byte may then have changed.
    pub(super) bytes: Option<(i64, i64)>,
}

/// The string instruction that left the memory `memory`.
pub(super) fn string_store(function: &Function, memory: ValueId, sp: VarId) -> Option<StringStore> {
    let op = |value: ValueId| function.values.get(value as usize).map(|value| &value.op);
    let intrinsic = match op(memory)? {
        Op::Result { of, .. } => op(*of)?,
        other => other,
    };
    let Op::Intrinsic { name, args } = intrinsic else {
        return None;
    };
    let IntrinsicDef::Effect { effect, reads, .. } = function.intrinsics.get(*name as usize)?
    else {
        return None;
    };
    let Effect::X86String {
        op: operation,
        element_bits,
        repeat,
        ia32: true,
    } = effect.as_ref()
    else {
        return None;
    };
    if !operation.writes_memory() {
        return None;
    }
    let read = |variable: &Variable| {
        let is_it = |var: &VarId| {
            function
                .vars
                .get(usize::from(*var))
                .is_some_and(|var| var.variable == *variable)
        };
        let index = reads.iter().position(is_it)?;
        args.get(index).copied()
    };
    let register = |register: X86Implicit| {
        read(&Variable::Register {
            root: register.root(true).to_owned(),
        })
    };
    let bytes = || {
        let start = entry_stack_offset(function, register(X86Implicit::Di)?, sp)?;
        let count = match repeat {
            X86Repeat::None => 1,
            _ => match op(register(X86Implicit::C)?)? {
                Op::Const(count) => i64::try_from(count.get()).ok()?,
                _ => return None,
            },
        };
        // The convention has the flag clear at entry, and only `std` and
        // `popf` set it.
        let is_upward = match op(read(&Variable::DirectionFlag)?)? {
            Op::Const(flag) => flag.get() == 0,
            Op::LiveIn(_) => true,
            _ => false,
        };
        let bytes = count.checked_mul(i64::from(*element_bits / 8))?;
        is_upward.then_some((start, bytes))
    };
    Some(StringStore {
        before: read(&Variable::Memory)?,
        bytes: bytes(),
    })
}
