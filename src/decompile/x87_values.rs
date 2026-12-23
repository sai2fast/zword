//! x87 code of a Delphi image as values.
//!
//! The x87 registers are a stack, so what ST(1) names depends on how many
//! values are on it. Compiled code has one depth at every instruction: a walk
//! over the blocks finds it, each place in the stack becomes a
//! pseudo-register (`fp0` the deepest), and each instruction an operation on
//! those (`crate::ir::Effect::X87`).
//!
//! A call whose code proves what it takes from the stack and leaves there
//! (`I386Call::x87`) does that; any other is taken to leave the stack as it
//! was. Where the walk does not work out, or the function changes the
//! control word (how results are rounded), nothing is changed and the
//! instructions stay opaque (`i386_bounded`).

use std::collections::HashMap;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic};

use crate::ir::{CallConvention, Effect, FunctionIr, InstructionIr, LiftStatus};
use crate::x87_stack::stack_effect;

/// Rewrite the x87 instructions of a Delphi function. Says why when it has
/// some and they stay as they are.
pub(super) fn rewrite(ir: &mut FunctionIr) -> Result<(), &'static str> {
    if ir.delphi.is_none() {
        return Ok(());
    }
    let mut exact = store_flags(ir);
    let used = ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .any(|instruction| {
            call_stack(instruction).is_some_and(|stack| stack != (0, 0))
                || decoded(instruction).is_some_and(|decoded| stack_effect(&decoded).is_some())
        });
    let shape = if used { shape(ir).map(Some) } else { Ok(None) };
    let found = shape.as_ref().ok().and_then(Option::as_ref);
    ir.x87 = found.map(|shape| shape.own).filter(|&own| own != (0, 0));
    for instruction in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        let depth = found
            .and_then(|shape| shape.before.get(&instruction.address))
            .copied();
        for effect in &mut instruction.effects {
            if let Effect::AbiCall {
                convention: CallConvention::I386(call),
                ..
            } = effect
            {
                call.x87 = call.x87.filter(|&stack| depth.is_some() && stack != (0, 0));
                call.x87_base = match (call.x87, depth) {
                    (Some((takes, _)), Some(depth)) => depth.saturating_sub(takes),
                    _ => 0,
                };
            }
        }
        let Some(depth) = depth.filter(|_| instruction.status == LiftStatus::Opaque) else {
            continue;
        };
        if let Some(decoded) = decoded(instruction)
            && let Some(effects) = crate::ir::i386_x87(&decoded, depth)
        {
            let modeled = !effects
                .iter()
                .any(|effect| matches!(effect, Effect::BoundedOpaque { .. }));
            if modeled {
                instruction.status = LiftStatus::Exact;
                exact += 1;
            }
            instruction.effects = effects;
        }
    }
    ir.exact_count += exact;
    ir.opaque_count = ir.opaque_count.saturating_sub(exact);
    shape.map(|_| ())
}

/// `sahf` copies AH to the flags, on this image as on any other.
fn store_flags(ir: &mut FunctionIr) -> usize {
    let mut exact = 0;
    for instruction in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
        .filter(|instruction| instruction.status == LiftStatus::Opaque)
    {
        if let Some(effects) =
            decoded(instruction).and_then(|decoded| crate::ir::i386_store_flags(&decoded))
        {
            instruction.effects = effects;
            instruction.status = LiftStatus::Exact;
            exact += 1;
        }
    }
    exact
}

fn decoded(instruction: &InstructionIr) -> Option<Instruction> {
    let bytes = crate::ir::decode_hex(instruction.bytes.as_str())?;
    let decoded = Decoder::with_ip(32, &bytes, instruction.address, DecoderOptions::NONE).decode();
    (!decoded.is_invalid() && decoded.len() == bytes.len()).then_some(decoded)
}

/// What a call proves it takes from the x87 stack and leaves there.
fn call_stack(instruction: &InstructionIr) -> Option<(u8, u8)> {
    instruction.effects.iter().find_map(|effect| match effect {
        Effect::AbiCall {
            convention: CallConvention::I386(call),
            ..
        } => call.x87,
        _ => None,
    })
}

/// The x87 stack of a function.
struct Shape {
    /// How many values are on the stack before each x87 instruction and
    /// call, those the function was entered with included.
    before: HashMap<u64, u8>,
    /// What it takes from its caller and leaves there.
    own: (u8, u8),
}

fn shape(ir: &FunctionIr) -> Result<Shape, &'static str> {
    let blocks: HashMap<u64, usize> = ir
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.start, index))
        .collect();
    let mut entries: HashMap<u64, i32> = HashMap::from([(ir.entry, 0)]);
    let mut work = vec![ir.entry];
    let mut before: HashMap<u64, i32> = HashMap::new();
    let (mut low, mut high, mut exit) = (0i32, 0i32, None::<i32>);
    let mut rest = ir.blocks.iter();
    loop {
        let Some(start) = work.pop() else {
            // An exception handler is reached by no edge. The stack is empty
            // there.
            let Some(block) = rest.find(|block| !entries.contains_key(&block.start)) else {
                break;
            };
            entries.insert(block.start, 0);
            work.push(block.start);
            continue;
        };
        let Some(&index) = blocks.get(&start) else {
            if entries[&start] != 0 {
                return Err("leaves with values on the stack");
            }
            continue;
        };
        let block = &ir.blocks[index];
        let mut depth = entries[&start];
        for instruction in &block.instructions {
            let decoded = decoded(instruction).ok_or("bytes that do not decode")?;
            if matches!(
                decoded.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                before.insert(instruction.address, depth);
                let (takes, gives) = call_stack(instruction).unwrap_or((0, 0));
                low = low.min(depth - i32::from(takes));
                depth += i32::from(gives) - i32::from(takes);
            } else if let Some(effect) = stack_effect(&decoded) {
                if matches!(decoded.mnemonic(), Mnemonic::Fldcw | Mnemonic::Fnstcw) {
                    return Err("control word");
                }
                let effect = effect.ok_or("unmodeled stack effect")?;
                before.insert(instruction.address, depth);
                low = low.min(depth - i32::from(effect.reads.max(effect.pops)));
                depth += i32::from(effect.pushes) - i32::from(effect.pops);
            }
            high = high.max(depth);
        }
        let returns = block.instructions.last().is_some_and(|last| {
            last.effects
                .iter()
                .any(|effect| matches!(effect, Effect::Return { .. }))
        });
        if returns {
            if exit.is_some_and(|known| known != depth) {
                return Err("returns with different depths");
            }
            exit = Some(depth);
            continue;
        }
        if block.successors.is_empty()
            && depth != 0
            && !block
                .instructions
                .last()
                .and_then(decoded)
                .is_some_and(|last| last.flow_control() == FlowControl::Call)
        {
            return Err("leaves with values on the stack");
        }
        for &successor in &block.successors {
            match entries.get(&successor) {
                Some(&known) if known != depth => return Err("depths that join unequally"),
                Some(_) => {}
                None => {
                    entries.insert(successor, depth);
                    work.push(successor);
                }
            }
        }
    }
    let takes = -low;
    let gives = exit.unwrap_or(0) + takes;
    if high + takes > 8 || takes > 8 || !(0..=1).contains(&gives) {
        return Err("too deep");
    }
    let own = (takes as u8, gives as u8);
    // A value taken from the caller must be what the callers' own look at
    // this code shows: a call that left one behind looks the same.
    if takes != 0 && ir.x87 != Some(own) {
        return Err("reads a value nothing shows");
    }
    let before = before
        .into_iter()
        .map(|(address, depth)| Some((address, u8::try_from(depth + takes).ok()?)))
        .collect::<Option<_>>()
        .ok_or("too deep")?;
    Ok(Shape { before, own })
}

#[cfg(test)]
#[path = "x87_values_tests.rs"]
mod tests;
