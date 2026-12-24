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

use crate::ir::{BinaryOp, CallConvention, I386Basis, I386Call};
use crate::ssa::Variable;

use super::super::hir::{
    Arg, ArgLoc, CallSite, Class, Const128, Function, Op, RetLoc, Value, ValueId, Var,
};
use super::super::origin::{Basis, EMPTY_ORIGIN, InsnIx};
use super::{
    ArgPlace, Confidence, Frame, MAX_STACK_ARGUMENTS, MAX_STACK_CHAIN, MAX_STORE_WALK,
    RecoveredArg, Source, narrow_argument, register,
};

/// Most stack words one call with a fixed count shows.
const MAX_STACK_WORDS: usize = 64;

/// The name of a stack argument word of a tail call among its inputs.
fn stack_word(index: usize) -> Variable {
    Variable::Register {
        root: format!("esp+{}", 4 + 4 * index),
    }
}

/// Add to `args`, the inputs of the tail call that ends block `index`, the
/// stack words the callee is passed: those above the return address.
pub(super) fn pass_stack_words(
    function: &mut Function,
    index: usize,
    call: I386Call,
    args: &mut Vec<Arg>,
    mem: ValueId,
) {
    let Some(sp) = register(function, "esp")
        .and_then(|sp| args.iter().find(|arg| arg.loc == ArgLoc::Register(sp)))
        .map(|arg| arg.value)
    else {
        return;
    };
    let words = usize::from(call.stack_words.unwrap_or(0)).min(MAX_STACK_WORDS);
    for word in 0..words {
        let mut add = |op| {
            function.values.push(Value {
                op,
                bits: 32,
                class: Class::Int,
                origin: EMPTY_ORIGIN,
                basis: Basis::Derived,
                uses: 0,
                tainted: false,
                rule: None,
            });
            let value = (function.values.len() - 1) as ValueId;
            function.blocks[index].body.push(value);
            value
        };
        let offset = add(Op::Const(Const128::new(4 + 4 * word as u128)));
        let addr = add(Op::Bin(BinaryOp::Add, sp, offset));
        let value = add(Op::Load { mem, addr });
        let variable = stack_word(word);
        let var = function
            .vars
            .iter()
            .position(|var| var.variable == variable)
            .unwrap_or_else(|| {
                function.vars.push(Var {
                    variable,
                    bits: 32,
                    class: Class::Int,
                });
                function.vars.len() - 1
            });
        args.push(Arg {
            loc: ArgLoc::Register(var as _),
            value,
            written: true,
            spare: false,
        });
    }
}

pub(super) fn arguments(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    call: I386Call,
    tail: bool,
    calls_at: &BTreeSet<InsnIx>,
) -> (Vec<RecoveredArg>, Source) {
    let source = match (call.basis, call.stack_words) {
        (I386Basis::ImportPrototype, Some(_)) => Source::Prototype,
        (_, Some(_)) => Source::Summary,
        (_, None) => Source::Heuristic,
    };
    let confidence = match call.basis {
        I386Basis::CallerCleanup | I386Basis::CalleeReturns | I386Basis::StackBalance => {
            Confidence::Medium
        }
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
            value: narrow_argument(function, arg.value, calls_at),
            confidence,
            float: None,
        });
    }
    let wanted = match call.stack_words {
        Some(words) => usize::from(words).min(MAX_STACK_WORDS),
        None => MAX_STACK_ARGUMENTS,
    };
    if wanted == 0 {
        return (args, source);
    }
    if tail {
        args.extend((0..wanted).map_while(|word| {
            let name = stack_word(word);
            let var = function.vars.iter().position(|var| var.variable == name)?;
            let arg = (site.args.iter()).find(|arg| arg.loc == ArgLoc::Register(var as _))?;
            Some(RecoveredArg {
                place: ArgPlace::Stack {
                    offset: 4 + 4 * word as u32,
                },
                value: narrow_argument(function, arg.value, calls_at),
                confidence,
                float: None,
            })
        }));
        return (args, source);
    }
    let sp = register(function, "esp");
    let Some((base, bottom)) = sp
        .and_then(|sp| site.args.iter().find(|arg| arg.loc == ArgLoc::Register(sp)))
        .map(|arg| place(function, arg.value))
    else {
        return (args, source);
    };
    // Without a fixed count only words no load reads back are shown.
    let guess = call.stack_words.is_none();
    if guess && frame.is_none_or(|frame| function.value(base).op != Op::LiveIn(frame.sp)) {
        return (args, source);
    }
    let slots = pushed_words(function, site, frame, base, bottom, wanted, !guess);
    let confidence = if guess { Confidence::Low } else { confidence };
    let mut index = 0;
    while let Some(&Some(value)) = slots.get(index) {
        if guess && !frame.is_some_and(|frame| frame.is_outgoing(bottom + 4 * index as i64, 4)) {
            break;
        }
        args.push(RecoveredArg {
            place: ArgPlace::Stack {
                offset: (4 * index) as u32,
            },
            value,
            confidence,
            float: None,
        });
        index += words(function, value);
    }
    (args, source)
}

/// Words a value takes on the stack.
fn words(function: &Function, value: ValueId) -> usize {
    usize::from(function.value(value).bits.div_ceil(32)).max(1)
}

/// `value` as an address: a value that is no sum with a constant, and the
/// distance from it.
fn place(function: &Function, mut value: ValueId) -> (ValueId, i64) {
    let constant = |id: ValueId| match function.value(id).op {
        Op::Const(constant) => Some(i64::from(constant.get() as u32 as i32)),
        _ => None,
    };
    let mut offset = 0;
    for _ in 0..MAX_STACK_CHAIN {
        let (next, step) = match function.value(value).op {
            Op::Bin(BinaryOp::Add, a, b) => match (constant(a), constant(b)) {
                (None, Some(step)) => (a, step),
                (Some(step), None) => (b, step),
                _ => break,
            },
            Op::Bin(BinaryOp::Subtract, a, b) => match constant(b) {
                Some(step) => (a, -step),
                None => break,
            },
            _ => break,
        };
        value = next;
        offset += step;
    }
    (value, offset)
}

/// What the last store to each of the `wanted` words at `base + bottom`
/// wrote before the call at `site`. A value of two words is at the first.
///
/// The walk goes past an earlier call only when `exact`, and only for words
/// above that call's own arguments whose address nothing takes. A store
/// through a pointer that is not an address of the frame is taken not to
/// write the words, as for the other conventions.
fn pushed_words(
    function: &Function,
    site: &CallSite,
    frame: Option<&Frame>,
    base: ValueId,
    bottom: i64,
    wanted: usize,
    exact: bool,
) -> Vec<Option<ValueId>> {
    let mut slots: Vec<Option<ValueId>> = vec![None; wanted];
    let mut open: Vec<usize> = (0..wanted).collect();
    let mut memory = site.mem;
    for _ in 0..MAX_STORE_WALK {
        if open.is_empty() {
            break;
        }
        match &function.value(memory).op {
            Op::Store { mem_in, addr, v } => {
                memory = *mem_in;
                let (to, offset) = place(function, *addr);
                if to != base {
                    continue;
                }
                let start = offset - bottom;
                let end = start + i64::from(function.value(*v).bits.div_ceil(8));
                let count = words(function, *v);
                open.retain(|&slot| {
                    let at = 4 * slot as i64;
                    if end <= at || at + 4 <= start {
                        return true;
                    }
                    if start == at && end == at + 4 * count as i64 {
                        slots[slot] = Some(*v);
                    }
                    false
                });
            }
            Op::CallResult {
                call,
                loc: RetLoc::Memory(_),
            } if exact => {
                let Op::Call(inner) = &function.value(*call).op else {
                    break;
                };
                memory = inner.mem;
                if matches!(inner.convention, Some(CallConvention::I386(call))
                    if call.basis == I386Basis::GuardCheck)
                {
                    continue;
                }
                let Some(top) = arguments_end(function, inner, base) else {
                    break;
                };
                open.retain(|&slot| bottom + 4 * slot as i64 >= top);
                let taken = frame.map(|frame| frame.taken(function));
                open.retain(|&slot| {
                    let last = bottom + 4 * slot as i64 + 3;
                    taken.is_some_and(|taken| {
                        taken.range((base, bottom)..=(base, last)).next().is_none()
                    })
                });
            }
            _ => break,
        }
    }
    slots
}

/// The end of the stack words the call at `site` passes, from `base`.
fn arguments_end(function: &Function, site: &CallSite, base: ValueId) -> Option<i64> {
    let Some(CallConvention::I386(call)) = site.convention else {
        return None;
    };
    let sp = register(function, "esp")?;
    let arg = (site.args.iter()).find(|arg| arg.loc == ArgLoc::Register(sp))?;
    let (from, bottom) = place(function, arg.value);
    (from == base).then_some(bottom + 4 * i64::from(call.stack_words?))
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
        .filter(|call| !call.tail && incomplete(function, call.convention, &call.args))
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
pub(super) fn incomplete(
    function: &Function,
    convention: Option<CallConvention>,
    args: &[RecoveredArg],
) -> bool {
    let Some(CallConvention::I386(call)) = convention else {
        return false;
    };
    let shown: usize = args
        .iter()
        .map(|arg| match arg.place {
            ArgPlace::Register(_) => 1,
            ArgPlace::Stack { .. } => words(function, arg.value),
        })
        .sum();
    call.stack_words.is_some_and(|words| {
        shown < call.kind.argument_registers().len() + usize::from(words).min(MAX_STACK_WORDS)
    })
}

impl Frame {
    /// The addresses ([`place`]) the function uses as values.
    fn taken(&self, function: &Function) -> &BTreeSet<(ValueId, i64)> {
        self.taken.get_or_init(|| {
            let is_constant = |id: ValueId| matches!(function.value(id).op, Op::Const(_));
            let mut taken = BTreeSet::new();
            let mut take = |id| {
                taken.insert(place(function, id));
            };
            for value in &function.values {
                match &value.op {
                    Op::Load { .. } => {}
                    Op::Store { v, .. } => take(*v),
                    Op::Call(site) => site
                        .args
                        .iter()
                        .filter(|arg| arg.loc != ArgLoc::Register(self.sp))
                        .for_each(|arg| take(arg.value)),
                    Op::Bin(BinaryOp::Add | BinaryOp::Subtract, a, b)
                        if is_constant(*a) || is_constant(*b) => {}
                    Op::Phi { var, .. } if *var == self.sp => {}
                    op => op.for_each_operand(&mut take),
                }
            }
            taken
        })
    }
}
