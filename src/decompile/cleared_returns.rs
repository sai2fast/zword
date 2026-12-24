//! Returns after which the scratch registers are cleared.
//!
//! `-fzero-call-used-regs` (GCC and Clang; hardened builds of OpenSSH and
//! the Linux kernel use it) clears the scratch registers a function used
//! right before `ret`, all but those that hold its result. A register
//! cleared there is no result: a cleared XMM0 is not `return 0.0`, and a
//! function that clears RAX returns nothing in it.
//!
//! The option shows where a register that no System V AMD64 result is
//! returned in is cleared as well: nothing else clears a dead register
//! before a return.

use std::collections::{BTreeMap, HashSet};

use super::hir::{Function, Op, RetLoc, Terminator, ValueId};
use crate::ir::{CallConvention, Effect, FunctionIr};
use crate::ssa::Variable;

const RAX: u8 = 0;
/// RSI, RDI, R9, R10 and R11. RDX is the second result register, and Swift
/// also returns in RCX and R8.
const DEAD: u16 = 1 << 6 | 1 << 7 | 1 << 9 | 1 << 10 | 1 << 11;
/// XMM4 to XMM15: Swift returns in XMM0 to XMM3.
const DEAD_VECTORS: u16 = 0xfff0;

/// The registers that hold no result at one return.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Cleared {
    pub integer: bool,
    pub float: bool,
}

/// The returns of `ir` that clear the scratch registers, by address.
pub(super) fn find(ir: &FunctionIr, convention: Option<CallConvention>) -> BTreeMap<u64, Cleared> {
    let mut found = BTreeMap::new();
    if convention != Some(CallConvention::SysvAmd64) {
        return found;
    }
    for block in &ir.blocks {
        let Some((last, body)) = block.instructions.split_last() else {
            continue;
        };
        if !matches!(last.effects[..], [Effect::Return { .. }]) {
            continue;
        }
        let (mut general, mut vectors) = (0u16, 0u16);
        for instruction in body.iter().rev() {
            if let Some(register) = super::xmm_results::zero_idiom(instruction) {
                vectors |= 1 << register;
            } else if let Some(register) = zeroed(&instruction.bytes, "66450fef") {
                vectors |= 1 << register;
            } else if let Some(register) =
                zeroed(&instruction.bytes, "31").or_else(|| zeroed(&instruction.bytes, "4531"))
            {
                general |= 1 << register;
            } else {
                break;
            }
        }
        if general & DEAD != 0 || vectors & DEAD_VECTORS != 0 {
            let cleared = Cleared {
                integer: general & 1 << RAX != 0,
                float: vectors & 1 != 0,
            };
            found.insert(last.address, cleared);
        }
    }
    found
}

/// The register that an instruction of `opcode` clears by combining it with
/// itself. A prefix of 0x45 names registers 8 to 15.
fn zeroed(bytes: &str, opcode: &str) -> Option<u8> {
    let modrm = u8::from_str_radix(bytes.strip_prefix(opcode)?, 16).ok()?;
    let high = if opcode.contains("45") { 8 } else { 0 };
    (bytes.len() == opcode.len() + 2 && modrm >> 6 == 3 && modrm >> 3 & 7 == modrm & 7)
        .then_some(high | modrm & 7)
}

/// Whether some path of an x86-64 function returns with RAX as it was
/// entered: no caller passes a value there, so the function returns none.
fn entry_result(function: &Function) -> bool {
    let entered = |id: ValueId| match function.value(id).op {
        Op::LiveIn(var) => {
            matches!(&function.vars[usize::from(var)].variable, Variable::Register { root } if root == "rax")
        }
        _ => false,
    };
    let mut seen = HashSet::new();
    let mut pending: Vec<ValueId> = function
        .blocks
        .iter()
        .filter_map(|block| match &block.term {
            Terminator::Return { values, .. } => Some(values),
            _ => None,
        })
        .flatten()
        .filter(|(loc, _)| matches!(loc, RetLoc::Integer(_)))
        .map(|&(_, value)| value)
        .collect();
    while let Some(id) = pending.pop() {
        if entered(id) {
            return true;
        }
        if let Op::Phi { inputs, .. } = &function.value(id).op
            && seen.insert(id)
        {
            pending.extend(inputs.iter().map(|&(_, input)| input));
        }
    }
    false
}

/// Drop the integer result of the returns where its register holds none.
pub(super) fn forget_results(function: &mut Function, cleared: &BTreeMap<u64, Cleared>) {
    let none = entry_result(function);
    for block in &mut function.blocks {
        let Terminator::Return { values, .. } = &mut block.term else {
            continue;
        };
        let last = (block.first_insn + block.insn_count).wrapping_sub(1);
        let here = function
            .insns
            .get(last as usize)
            .and_then(|insn| cleared.get(&insn.address))
            .is_some_and(|cleared| cleared.integer);
        if none || here {
            values.retain(|(loc, _)| matches!(loc, RetLoc::Vector(_)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::zeroed;

    #[test]
    fn only_a_register_cleared_with_itself_counts() {
        assert_eq!(zeroed("31c0", "31"), Some(0));
        assert_eq!(zeroed("31ff", "31"), Some(7));
        assert_eq!(zeroed("4531db", "4531"), Some(11));
        assert_eq!(zeroed("66450fefff", "66450fef"), Some(15));
        assert_eq!(zeroed("31c8", "31"), None);
        assert_eq!(zeroed("3100", "31"), None);
        assert_eq!(zeroed("31c0c3", "31"), None);
    }
}
