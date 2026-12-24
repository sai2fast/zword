//! Arguments of a 32-bit x86 Windows call (`CallConvention::I386`, IR
//! schema 49; see `crate::x86_32_abi`).
//!
//! The register arguments are the convention's (ECX for `__thiscall`, ECX
//! and EDX for `__fastcall`). The stack arguments are the words at the
//! stack pointer of the call: the values the last stores to those slots
//! before the call wrote (the pushes that set the call up). When the call's
//! evidence fixes how many words it passes, exactly those are shown, and a
//! word whose store is not found makes the argument list incomplete;
//! without it, the stored words from the stack pointer up are shown as a
//! guess.

use std::collections::BTreeSet;

use crate::ir::{CallConvention, I386Basis, I386Call, I386Kind};

use super::super::hir::{ArgLoc, CallSite, Function, Op, RetLoc};
use super::super::origin::InsnIx;
use super::{
    ArgPlace, Confidence, Frame, MAX_STACK_ARGUMENTS, MAX_STORE_WALK, RecoveredArg, Source,
    entry_stack_offset, narrow_argument, register,
};

/// Most stack words one call with a fixed count shows.
const MAX_STACK_WORDS: usize = 64;

pub(super) fn arguments(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    call: I386Call,
    calls_at: &BTreeSet<InsnIx>,
) -> (Vec<RecoveredArg>, Source) {
    let source = match (call.basis, call.stack_words) {
        (I386Basis::ImportPrototype, Some(_)) => Source::Prototype,
        (_, Some(_)) => Source::Summary,
        (_, None) => Source::Heuristic,
    };
    let confidence = match call.basis {
        I386Basis::CallerCleanup | I386Basis::CalleeReturns => Confidence::Medium,
        I386Basis::PendingPushes => Confidence::Low,
        _ => Confidence::High,
    };
    let mut args = Vec::new();
    for root in call.kind.argument_registers() {
        let Some(var) = register(function, root) else {
            return (args, source);
        };
        let Some(arg) = site
            .args
            .iter()
            .find(|arg| arg.loc == ArgLoc::Register(var))
        else {
            return (args, source);
        };
        args.push(RecoveredArg {
            place: ArgPlace::Register(var),
            value: call
                .narrow_bits(root)
                .and_then(|bits| low_part(function, arg.value, bits))
                .unwrap_or_else(|| narrow_argument(function, arg.value, calls_at)),
            confidence,
            float: None,
        });
    }
    // The numbers passed on the x87 stack, after the others.
    let floats: Vec<RecoveredArg> = call
        .x87_arguments()
        .iter()
        .filter_map(|root| {
            let var = register(function, root)?;
            let arg = site
                .args
                .iter()
                .find(|arg| arg.loc == ArgLoc::Register(var))?;
            Some(RecoveredArg {
                place: ArgPlace::Register(var),
                value: arg.value,
                confidence,
                float: None,
            })
        })
        .collect();
    let wanted = match call.stack_words {
        Some(words) => usize::from(words).min(MAX_STACK_WORDS),
        None => MAX_STACK_ARGUMENTS,
    };
    if wanted == 0 {
        args.extend(floats);
        return (args, source);
    }
    let Some(frame) = frame else {
        args.extend(floats);
        return (args, source);
    };
    let Some(sp_at_call) = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(frame.sp))
        .and_then(|arg| entry_stack_offset(function, arg.value, frame.sp))
    else {
        args.extend(floats);
        return (args, source);
    };
    // The last store to each word before the call. The walk ends at the
    // previous call, at a join, or at anything else that is not a store.
    // A store that writes part of a word not yet found leaves that word
    // unknown.
    let mut slots: Vec<Option<Option<crate::decompile::hir::ValueId>>> = vec![None; wanted];
    let mut memory = site.mem;
    // A Delphi routine pushes words for a call, makes another call, and
    // pushes the rest. Nothing takes the address of a pushed word, so a call
    // changes only its own argument words and a store through a pointer none.
    let delphi = function.delphi;
    for _ in 0..MAX_STORE_WALK {
        let (mem_in, addr, v) = match function.values.get(memory as usize).map(|value| &value.op) {
            Some(Op::Store { mem_in, addr, v }) => (mem_in, addr, v),
            Some(Op::CallResult {
                call: earlier,
                loc: RetLoc::Memory(_),
            }) if delphi => {
                let Some((before, end)) = own_words_end(function, *earlier, frame) else {
                    break;
                };
                // The words still looked for must lie above the call's own.
                let missing = slots.iter().position(Option::is_none);
                if missing.is_none_or(|slot| sp_at_call + 4 * (slot as i64) < end) {
                    break;
                }
                memory = before;
                continue;
            }
            _ => break,
        };
        if let Some(offset) = entry_stack_offset(function, *addr, frame.sp) {
            let relative = offset.wrapping_sub(sp_at_call);
            let bytes = i64::from(function.value(*v).bits.div_ceil(8));
            for (slot, found) in slots.iter_mut().enumerate() {
                let start = 4 * slot as i64;
                if found.is_some() || relative >= start + 4 || relative + bytes <= start {
                    continue;
                }
                *found = Some((relative == start && bytes == 4).then_some(*v));
            }
        } else if call.stack_words.is_some() && !delphi {
            // A store to an address not known to be outside the words may
            // have changed one of them.
            break;
        }
        memory = *mem_in;
    }
    let confidence = match call.stack_words {
        Some(_) => confidence,
        None => Confidence::Low,
    };
    // The words found without a gap from the stack pointer up. A Delphi
    // register convention lists them from the highest offset down, because
    // it pushes its arguments left to right; the offsets are the same.
    let mut listed: Vec<(usize, &Option<Option<crate::decompile::hir::ValueId>>)> = slots
        .iter()
        .enumerate()
        .take_while(|(_, slot)| matches!(slot, Some(Some(_))))
        .collect();
    if matches!(
        call.kind,
        I386Kind::Register1 | I386Kind::Register2 | I386Kind::Register3
    ) {
        listed.reverse();
    }
    for (index, slot) in listed {
        let Some(Some(value)) = slot else {
            break;
        };
        // Without a fixed count only words no load reads back are shown.
        let offset = sp_at_call + 4 * index as i64;
        if call.stack_words.is_none() && !frame.is_outgoing(offset, 4) {
            break;
        }
        args.push(RecoveredArg {
            place: ArgPlace::Stack {
                offset: (4 * index) as u32,
            },
            value: *value,
            confidence,
            float: None,
        });
    }
    args.extend(floats);
    (args, source)
}

/// The value whose low `bits` the function put into a register it otherwise
/// left as it was (`mov dl, 1`), when the callee reads no more of it.
fn low_part(
    function: &Function,
    mut value: crate::decompile::hir::ValueId,
    bits: u16,
) -> Option<crate::decompile::hir::ValueId> {
    for _ in 0..MAX_STORE_WALK {
        let (lo, into, v) = match function.value(value).op {
            Op::Insert { lo, into, v } => (lo, into, v),
            // What `condense_demand` makes of such a merge.
            Op::Ext { signed: false, v } => (0, v, v),
            _ => return None,
        };
        let part = function.value(v);
        if lo == 0 && part.bits >= bits && part.class == crate::decompile::hir::Class::Int {
            return Some(v);
        }
        if u16::from(lo) < bits {
            return None;
        }
        value = into;
    }
    None
}

/// For an earlier call with a known stack effect: the memory state before it
/// and the entry-relative offset where its own argument words end.
fn own_words_end(
    function: &Function,
    call: crate::decompile::hir::ValueId,
    frame: &Frame,
) -> Option<(crate::decompile::hir::MemId, i64)> {
    let Op::Call(site) = &function.values.get(call as usize)?.op else {
        return None;
    };
    let Some(CallConvention::I386(convention)) = site.convention else {
        return None;
    };
    let sp = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(frame.sp))
        .and_then(|arg| entry_stack_offset(function, arg.value, frame.sp))?;
    let words = convention.stack_words.map_or(0, u16::from) * 4;
    Some((site.mem, sp + i64::from(words.max(convention.callee_pops))))
}

/// The calls of a recovered table whose fixed argument count is not all
/// shown, by instruction address, with the reason the function is partial
/// for it: an argument the call passes is not in the text.
pub(in crate::decompile) fn unlocated(
    function: &Function,
    table: &super::CallTable,
) -> Vec<(u64, String)> {
    table
        .calls
        .iter()
        .filter(|call| !call.tail && incomplete(call.convention, call.args.len()))
        .filter_map(|call| {
            let address = function.insns.get(call.instruction as usize)?.address;
            Some((
                address,
                "32-bit call arguments are not all located: a stack word the call passes is not shown"
                    .to_owned(),
            ))
        })
        .collect()
}

/// Whether a call with a fixed number of arguments shows fewer.
pub(super) fn incomplete(convention: Option<CallConvention>, shown: usize) -> bool {
    match convention {
        Some(CallConvention::I386(call)) => call.stack_words.is_some_and(|words| {
            shown < call.kind.argument_registers().len() + usize::from(words).min(MAX_STACK_WORDS)
        }),
        _ => false,
    }
}
