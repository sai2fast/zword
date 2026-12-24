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
//! was, and must find it empty. Where the walk does not work out, or the function changes the
//! control word (how results are rounded) other than for one rounding at a
//! time (`Rounding`), nothing is changed and the instructions stay opaque
//! (`i386_bounded`).

use std::collections::{HashMap, HashSet};

use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, MemorySize,
    Mnemonic, OpAccess, OpKind, Register,
};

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
    let shape = if used {
        shape(ir).and_then(|shape| {
            let effects = lifted(ir, &shape)?;
            Ok(Some((shape, effects)))
        })
    } else {
        Ok(None)
    };
    let (found, mut effects) = match shape {
        Ok(Some((shape, effects))) => (Ok(Some(shape)), effects),
        Ok(None) => (Ok(None), HashMap::new()),
        Err(reason) => (Err(reason), HashMap::new()),
    };
    let shape = found.as_ref().ok().and_then(Option::as_ref);
    ir.x87 = shape.map(|shape| shape.own).filter(|&own| own != (0, 0));
    for instruction in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        let depth = shape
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
        if let Some(effects) = effects.remove(&instruction.address) {
            instruction.status = LiftStatus::Exact;
            instruction.effects = effects;
            exact += 1;
        }
    }
    if shape.is_none() {
        ir.x87_numbers.clear();
    }
    ir.exact_count += exact;
    ir.opaque_count = ir.opaque_count.saturating_sub(exact);
    found.map(|_| ())
}

/// The effects of each x87 instruction of a function whose stack is known.
/// One without a model leaves the function as it is.
fn lifted(ir: &FunctionIr, shape: &Shape) -> Result<HashMap<u64, Vec<Effect>>, &'static str> {
    let mut effects = HashMap::new();
    for instruction in ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|instruction| instruction.status == LiftStatus::Opaque)
    {
        let Some(&depth) = shape.before.get(&instruction.address) else {
            continue;
        };
        let modeled = decoded(instruction).and_then(|decoded| {
            crate::ir::i386_x87(
                &decoded,
                depth,
                shape.truncated.contains(&instruction.address),
                &ir.x87_numbers,
            )
        });
        effects.insert(instruction.address, modeled.ok_or("unmodeled instruction")?);
    }
    Ok(effects)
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
    /// The instructions the control word tells to round toward zero.
    truncated: HashSet<u64>,
}

/// How the control word tells to round, along a block. Delphi's `Trunc` and
/// `Frac` store it twice, set the rounding bits of one copy, load that for
/// one instruction and then load the other again.
#[derive(Default)]
struct Rounding {
    /// The words in memory that hold a control word, by base register and
    /// displacement, and whether it says to round toward zero.
    saved: HashMap<(Register, u32), bool>,
    truncate: bool,
}

impl Rounding {
    /// Follow one instruction. `Err` when it loads a control word that
    /// nothing before it in the block explains.
    fn step(&mut self, instruction: &Instruction) -> Result<(), &'static str> {
        const ERROR: &str = "control word";
        let place = (instruction.memory_index() == Register::None).then(|| {
            (
                instruction.memory_base(),
                instruction.memory_displacement64() as u32,
            )
        });
        match instruction.mnemonic() {
            Mnemonic::Fnstcw | Mnemonic::Fstcw => {
                self.saved.insert(place.ok_or(ERROR)?, self.truncate);
            }
            Mnemonic::Fldcw => {
                self.truncate = *place
                    .and_then(|place| self.saved.get(&place))
                    .ok_or(ERROR)?;
            }
            // Both rounding bits, and full precision, which is set already.
            Mnemonic::Or
                if instruction.memory_size() == MemorySize::UInt16
                    && instruction.op0_kind() == OpKind::Memory
                    && matches!(
                        instruction.op1_kind(),
                        OpKind::Immediate16 | OpKind::Immediate8to16
                    )
                    && instruction.immediate(1) & 0xffff == 0xf00 =>
            {
                if let Some(saved) = place.and_then(|place| self.saved.get_mut(&place)) {
                    *saved = true;
                }
            }
            _ if instruction.flow_control() != FlowControl::Next => self.saved.clear(),
            _ if !self.saved.is_empty() => {
                let mut info = InstructionInfoFactory::new();
                let info = info.info(instruction);
                let writes = |access| !matches!(access, OpAccess::Read | OpAccess::CondRead);
                for used in info.used_registers() {
                    if writes(used.access()) {
                        // The base of a place may have changed.
                        let register = used.register().full_register32();
                        self.saved.retain(|&(base, _), _| base != register);
                    }
                }
                for used in info.used_memory() {
                    if writes(used.access()) {
                        let size = used.memory_size().size() as u32;
                        let start = used.displacement() as u32;
                        self.saved.retain(|&(base, at), _| {
                            size != 0
                                && used.index() == Register::None
                                && used.base() == base
                                && at.wrapping_sub(start) >= size
                                && start.wrapping_sub(at) >= 2
                        });
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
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
    // The most values on the stack at a call of which nothing is known.
    let mut unknown = i32::MIN;
    let mut truncated = HashSet::new();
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
        let mut rounding = Rounding::default();
        for instruction in &block.instructions {
            let decoded = decoded(instruction).ok_or("bytes that do not decode")?;
            if matches!(
                decoded.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                before.insert(instruction.address, depth);
                let stack = call_stack(instruction);
                if stack.is_none() {
                    unknown = unknown.max(depth);
                }
                let (takes, gives) = stack.unwrap_or((0, 0));
                low = low.min(depth - i32::from(takes));
                depth += i32::from(gives) - i32::from(takes);
            } else if let Some(effect) = stack_effect(&decoded) {
                let effect = effect.ok_or("unmodeled stack effect")?;
                if rounding.truncate {
                    match decoded.mnemonic() {
                        Mnemonic::Frndint | Mnemonic::Fist | Mnemonic::Fistp => {
                            truncated.insert(instruction.address);
                        }
                        Mnemonic::Wait | Mnemonic::Fldcw => {}
                        _ => return Err("control word"),
                    }
                }
                before.insert(instruction.address, depth);
                low = low.min(depth - i32::from(effect.reads.max(effect.pops)));
                depth += i32::from(effect.pushes) - i32::from(effect.pops);
            }
            high = high.max(depth);
            rounding.step(&decoded)?;
            if rounding.truncate && decoded.flow_control() != FlowControl::Next {
                return Err("control word");
            }
        }
        if rounding.truncate {
            return Err("control word");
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
    if unknown.saturating_add(takes) > 0 {
        return Err("a call that may take a value");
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
    Ok(Shape {
        before,
        own,
        truncated,
    })
}

#[cfg(test)]
#[path = "x87_values_tests.rs"]
pub(crate) mod tests;
