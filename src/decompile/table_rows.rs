//! Indirect jumps whose target the image's static data decides (the
//! static-jump-targets layer, `PassSet::STATIC_JUMP_TARGETS`, profile bit
//! 61).
//!
//! A compiler may copy a switch's dispatch into the blocks before it, and
//! the decompiler may then prove the selector of a copy constant (stored to
//! the stack just before, `mov byte [rsp + 0x10], 1`): the copy reads one
//! fixed row of the table. The rows of a recovered table are bytes the
//! image keeps as they are (`Image::read_static_dispatch_table`), so a load
//! of a fixed row is that row's value ([`fold_table_rows`]), and a jump
//! whose target then folds to the start of one of its recorded targets
//! goes there ([`resolve_constant_jumps`]). Only rows the table's recovery
//! read are folded: what lies past them is not known to be part of it.

use super::hir::{BlockId, BlockKind, Function, Op, Terminator};
use crate::fast_hash::FastHashMap;
use crate::jump_table::JumpTableEvidence;

/// Fold every load at a constant address that lies whole in the rows of
/// one of `tables` (the graph's recovered jump tables) to the value the
/// rows hold there. Returns how many loads were folded.
pub(crate) fn fold_table_rows(function: &mut Function, tables: &[(u64, JumpTableEvidence)]) -> u64 {
    if tables.is_empty() || !loads_a_constant_address(function) {
        return 0;
    }
    // The rows of every table, by address: built only for a function that
    // has both a table and a load at a constant address, a few hundred bytes.
    let mut rows: FastHashMap<u64, u8> = FastHashMap::default();
    for (_, evidence) in tables {
        if let Some(bytes) = super::switch::table_bytes(evidence) {
            rows.extend(bytes);
        }
    }
    if rows.is_empty() {
        return 0;
    }
    super::sccp::fold_read_only(function, &|address, bits| {
        let mut value = 0_u128;
        for byte in 0..u64::from(bits / 8) {
            let at = address.checked_add(byte)?;
            value |= u128::from(*rows.get(&at)?) << (8 * byte);
        }
        Some(value)
    })
}

/// Whether some load of the function reads a constant address.
fn loads_a_constant_address(function: &Function) -> bool {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.body)
        .any(|&id| {
            matches!(
                function.values[id as usize].op,
                Op::Load { addr, .. } if matches!(function.values[addr as usize].op, Op::Const(_))
            )
        })
}

/// Turn every indirect jump whose target is a constant, the start of
/// exactly one of the code blocks it records as targets, into a jump to
/// that block. The edges to its other targets go, with their phi inputs.
/// Returns how many jumps were resolved.
pub(crate) fn resolve_constant_jumps(function: &mut Function) -> u32 {
    let mut resolved = 0;
    for index in 0..function.blocks.len() {
        let Terminator::IndirectJump {
            target, targets, ..
        } = &function.blocks[index].term
        else {
            continue;
        };
        let Op::Const(constant) = &function.values[*target as usize].op else {
            continue;
        };
        let Ok(address) = u64::try_from(constant.get()) else {
            continue;
        };
        let mut landing = targets.iter().copied().filter(|&target| {
            let block = &function.blocks[target as usize];
            block.kind == BlockKind::Code && block.start == address
        });
        let (Some(to), None) = (landing.next(), landing.next()) else {
            continue;
        };
        let from = index as BlockId;
        function.blocks[index].term = Terminator::Jump(to);
        // The successors the jump leaves; at most the table's rows.
        let dropped: Vec<BlockId> = function.blocks[index]
            .succs
            .iter()
            .copied()
            .filter(|&successor| successor != to)
            .collect();
        function.blocks[index]
            .succs
            .retain(|&successor| successor == to);
        for successor in dropped {
            let block = &mut function.blocks[successor as usize];
            block.preds.retain(|&pred| pred != from);
            for &phi in &block.phis {
                if let Op::Phi { inputs, .. } = &mut function.values[phi as usize].op
                    && inputs.iter().any(|&(pred, _)| pred == from)
                {
                    let kept: Vec<_> = inputs
                        .iter()
                        .copied()
                        .filter(|&(pred, _)| pred != from)
                        .collect();
                    *inputs = kept.into_boxed_slice();
                }
            }
        }
        resolved += 1;
    }
    resolved
}
