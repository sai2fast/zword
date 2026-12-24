//! Control Flow Guard checks in ARM64 Windows code.
//!
//! Before an indirect call the compiler calls the check routine of the load
//! configuration with the target in X15 (X11 in ARM64EC code). The routine
//! ends the process on a bad target. Otherwise it returns with X0-X8, Q0-Q7
//! and the target register unchanged, and the code calls through that
//! register. The check is left out, so the call shows its real target and
//! arguments.

use crate::ir::{
    CallConvention, ControlTarget, Effect, EffectiveAddress, FunctionIr, InstructionIr, LiftStatus,
    Location, Value,
};

use super::calls::CalleeSource;

/// The check routines, as `callees` names their slots.
const CHECKS: [&str; 4] = [
    "_guard_check_icall",
    "__os_arm64x_dispatch_call",
    "__os_arm64x_dispatch_icall",
    "__os_arm64x_dispatch_icall_cfg",
];
/// How far back the address of a slot is looked for.
const MAX_DISTANCE: usize = 64;

#[derive(Clone, Copy)]
enum Known {
    Address(u64),
    Loaded(u64),
}

/// Leave the checks out of `ir`. Returns whether there were any.
pub(super) fn leave_out(ir: &mut FunctionIr, callees: &dyn CalleeSource) -> bool {
    let mut found = false;
    for block in &mut ir.blocks {
        for index in 0..block.instructions.len() {
            let (before, rest) = block.instructions.split_at_mut(index);
            if is_check(before, &rest[0], callees) {
                rest[0].effects = vec![Effect::Nop];
                rest[0].status = LiftStatus::Exact;
                found = true;
            }
        }
    }
    found
}

fn is_check(before: &[InstructionIr], call: &InstructionIr, callees: &dyn CalleeSource) -> bool {
    let [
        Effect::AbiCall {
            target,
            convention: CallConvention::Aapcs64,
            ..
        },
    ] = call.effects.as_slice()
    else {
        return false;
    };
    let name = match target {
        ControlTarget::Direct { address } => callees.name(*address),
        ControlTarget::Indirect { value } => {
            let from = before.len().saturating_sub(MAX_DISTANCE);
            match known(value, &before[from..]) {
                Some(Known::Loaded(slot)) => callees.slot_name(slot),
                _ => None,
            }
        }
    };
    name.is_some_and(|name| CHECKS.contains(&name.as_str()))
}

/// What `value` is after the instructions of `before`.
fn known(value: &Value, before: &[InstructionIr]) -> Option<Known> {
    match value {
        Value::Constant { value, bits: 64 } => Some(Known::Address(*value)),
        Value::Address { address, bits: 64 } => known_address(address, before).map(Known::Address),
        Value::Read { location } => match location.as_ref() {
            Location::Memory { address, bits: 64 } => {
                known_address(address, before).map(Known::Loaded)
            }
            Location::Register { slice } if slice.bits == 64 => register(&slice.root, before),
            _ => None,
        },
        _ => None,
    }
}

fn known_address(address: &EffectiveAddress, before: &[InstructionIr]) -> Option<u64> {
    if address.segment.is_some() || address.index.is_some() {
        return None;
    }
    let base = match (address.absolute, &address.base) {
        (Some(absolute), None) => absolute,
        (None, None) => 0,
        (None, Some(base)) => match register(&base.root, before)? {
            Known::Address(value) => value,
            Known::Loaded(_) => return None,
        },
        _ => return None,
    };
    Some(base.wrapping_add_signed(address.displacement))
}

fn register(root: &str, before: &[InstructionIr]) -> Option<Known> {
    for (index, instruction) in before.iter().enumerate().rev() {
        for effect in &instruction.effects {
            match effect {
                Effect::Write {
                    destination: Location::Register { slice },
                    value,
                    ..
                } if slice.root.as_str() == root => return known(value, &before[..index]),
                Effect::Write { .. } | Effect::Nop | Effect::StorePair { .. } => {}
                Effect::AbiCall { convention, .. } if convention.preserves_register(root) => {}
                _ => return None,
            }
        }
    }
    None
}
