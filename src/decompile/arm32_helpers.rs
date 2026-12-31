//! What the run-time helpers of 32-bit ARM code take and return.
//!
//! The run-time ABI (Arm IHI 0043) reserves the names and gives each its
//! parameters and results, all in core registers, in hard-float code too. The
//! convention does not say that `__aeabi_uldivmod` returns the remainder in R2
//! and R3, and no instruction of the caller sets a register that an earlier
//! helper left as the next one takes it. A stripped file has no such names, and
//! its text stays.
//!
//! Not here are the helpers that return flags (`__aeabi_cdcmple`) or that a
//! program may replace (`__aeabi_idiv0`).
//!
//! https://github.com/ARM-software/abi-aa/blob/main/rtabi32/rtabi32.rst

use std::collections::BTreeMap;

use super::callees::RUN_TIME_NAME;
use super::calls::{CalleeSource, argument_registers};
use super::hir::{CallSite, Target};
use crate::ir::{CallConvention, ControlTarget, Effect, FunctionIr};

/// What one helper takes and returns, in words from R0 on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Helper {
    pub parameters: u8,
    pub results: u8,
}

impl Helper {
    /// The registers after R0 that hold a result.
    pub(super) fn further(self) -> &'static [&'static str] {
        &registers(self.results)[1..]
    }
}

/// The helper called `name`.
pub(super) fn named(name: &str) -> Option<Helper> {
    let (parameters, results) = match name.strip_prefix("__aeabi_")? {
        "ldivmod" | "uldivmod" => (4, 4),
        "lmul" | "dadd" | "dsub" | "drsub" | "dmul" | "ddiv" => (4, 2),
        "lcmp" | "ulcmp" => (4, 1),
        "dcmpeq" | "dcmplt" | "dcmple" | "dcmpge" | "dcmpgt" | "dcmpun" => (4, 1),
        "llsl" | "llsr" | "lasr" => (3, 2),
        "idivmod" | "uidivmod" | "d2lz" | "d2ulz" | "l2d" | "ul2d" => (2, 2),
        "idiv" | "uidiv" | "fadd" | "fsub" | "frsub" | "fmul" | "fdiv" => (2, 1),
        "fcmpeq" | "fcmplt" | "fcmple" | "fcmpge" | "fcmpgt" | "fcmpun" => (2, 1),
        "d2iz" | "d2uiz" | "d2f" | "l2f" | "ul2f" => (2, 1),
        "f2lz" | "f2ulz" | "f2d" | "i2d" | "ui2d" => (1, 2),
        "f2iz" | "f2uiz" | "i2f" | "ui2f" => (1, 1),
        _ => return None,
    };
    Some(Helper {
        parameters,
        results,
    })
}

/// The helper at `address`, by the name shown there or by another.
fn at(address: u64, callees: &dyn CalleeSource) -> Option<Helper> {
    let shown = callees.name(address).and_then(|name| named(&name));
    shown.or_else(|| {
        let evidence = callees.name_evidence(address)?;
        named(evidence.strip_prefix(RUN_TIME_NAME)?)
    })
}

/// Whether calls under `convention` can be calls of a helper.
pub(super) fn asked(convention: Option<CallConvention>) -> bool {
    matches!(
        convention,
        Some(CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp)
    )
}

/// The helper that `site` calls directly.
pub(super) fn called(site: &CallSite, callees: &dyn CalleeSource) -> Option<Helper> {
    let Target::Direct { address } = site.target else {
        return None;
    };
    asked(site.convention).then(|| at(address, callees))?
}

/// The calls of a helper and the jumps to one, by address
/// (`xmm_results::Sites::helpers`).
pub(super) fn sites(ir: &FunctionIr, callees: &dyn CalleeSource) -> BTreeMap<u64, Helper> {
    let mut found = BTreeMap::new();
    for instruction in ir.blocks.iter().flat_map(|block| &block.instructions) {
        for effect in &instruction.effects {
            let address = match effect {
                Effect::AbiCall {
                    target: ControlTarget::Direct { address },
                    convention,
                    ..
                } if asked(Some(*convention)) => *address,
                Effect::Branch {
                    target: ControlTarget::Direct { address },
                    condition: None,
                } => *address,
                _ => continue,
            };
            if let Some(helper) = at(address, callees) {
                found.insert(instruction.address, helper);
            }
        }
    }
    found
}

/// The core registers that hold the first `words` words of the arguments.
pub(super) fn registers(words: u8) -> &'static [&'static str] {
    &argument_registers(CallConvention::Aapcs32)[..usize::from(words)]
}
