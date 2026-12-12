//! Jumps to another function's start.
//!
//! The graph of a function follows every jump, so a function that ends in
//! a jump to another function (a tail call, or a cold stub that jumps back
//! into a hot function) records that function's blocks as its own. The
//! graph is observed and is stored as recorded. The decompiler instead
//! leaves out a block that a table names as a function start when only
//! jumps reach it: each such jump becomes a tail call to that start (see
//! `calls::prepare`), and the blocks only reachable through it are not
//! decompiled as part of this function.
//!
//! The decision rests on the name source: a symbol, an export or Go's
//! function table names the start. It is not made for the function's own
//! entry, for a start that a conditional branch or a fall-through also
//! reaches, for a start inside a block, nor for a compiler-split fragment
//! (`Start::Fragment`), which runs in its parent's frame.
//!
//! On x86-64 the analysis already leaves such jumps out of the graph where
//! the stack pointer is as at entry over every path (the graph's tail
//! jumps, `GraphSideInfo::tail_jumps`); a start still in the graph is one
//! it kept. Whichever stage left a start out, `calls::prepare` converts
//! the jump exactly once and only in tail position (`calls::
//! in_tail_position`: stack pointer as at entry, and on AArch64 a link
//! register that still holds the caller's return address). A start whose
//! jump is not in tail position is put back (`trim_except`): its blocks
//! are decompiled as part of the function, as before it was left out.
//! Putting one back can expose a jump to a further start that is refused
//! in turn; the pipeline repeats until no jump is refused.

use crate::fast_hash::{FastHashMap, FastHashSet};
use crate::ir::{ControlTarget, Effect, FunctionIr, LiftStatus};

use super::calls::{CalleeSource, Start};

/// Most blocks one function is trimmed over.
const MAX_BLOCKS: usize = 1 << 16;

/// A leaf wrapper has no call to establish its own ABI. The destination's
/// full stack split proves an integer prefix. Require a matching ordinary
/// Go entry and a straight transfer of that prefix, allowing the receiver
/// to select an embedded object. Area equality alone could include results.
pub(super) fn go_forwarder(
    ir: &FunctionIr,
    side: &super::pipeline::GraphSideInfo,
    callees: &dyn CalleeSource,
) -> bool {
    use crate::ir::{BinaryOp, CallConvention, EffectiveAddress, Location, RegisterSlice, Value};
    let [target] = side.go_tail_targets.as_slice() else {
        return false;
    };
    let [block] = ir.blocks.as_slice() else {
        return false;
    };
    let Some((jump, body)) = block.instructions.split_last() else {
        return false;
    };
    if side.architecture != "x86_64"
        || block.start != ir.entry
        || ir.entry == *target
        || jump.status != LiftStatus::Exact
        || !matches!(jump.effects.as_slice(), [Effect::Branch {
            target: ControlTarget::Direct { address }, condition: None
        }] if address == target)
    {
        return false;
    }
    let Some(words @ 1..=9) = callees.go_spilled_inputs(*target) else {
        return false;
    };
    if callees.go_area_words(ir.entry) != Some(words) {
        return false;
    }
    let registers =
        &super::calls::argument_registers(CallConvention::GoInternalAmd64)[..usize::from(words)];
    let full = |s: &RegisterSlice| s.bits == 64 && s.low_bit == 0;
    let based = |addr: &EffectiveAddress, root: &str| {
        addr.address_bits == 64
            && addr.absolute.is_none()
            && addr.index.is_none()
            && addr.segment.is_none()
            && addr.linear_bits.is_none()
            && addr
                .base
                .as_ref()
                .is_some_and(|s| full(s) && s.root.as_str() == root)
    };
    // Follow one receiver chain. DX can be a scratch register only after
    // a load through the receiver, never an incoming closure context.
    let mut receiver = "rax";
    for insn in body {
        if insn.status != LiftStatus::Exact {
            return false;
        }
        match insn.effects.as_slice() {
            [Effect::Nop] => {}
            // TESTB AL, (AX) checks the receiver for nil without writing it.
            [Effect::Flags { .. }] if insn.bytes.as_str() == "8400" && receiver == "rax" => {}
            [
                Effect::Write {
                    destination: Location::Register { slice },
                    value:
                        Value::Binary {
                            op: BinaryOp::Add,
                            left,
                            right,
                            bits: 64,
                        },
                    zero_extend_upper: false,
                },
                rest @ ..,
            ] if receiver == "rax"
                && full(slice)
                && slice.root.as_str() == receiver
                && matches!(&**left, Value::Read { location }
                    if matches!(&**location, Location::Register { slice: src } if src == slice))
                && matches!(&**right, Value::Constant { bits: 64, .. })
                && matches!(
                    rest,
                    [] | [Effect::Flags {
                        op: BinaryOp::Add,
                        ..
                    }]
                ) => {}
            [
                Effect::Write {
                    destination,
                    value: Value::Read { location },
                    zero_extend_upper: false,
                },
            ] => match (destination, &**location) {
                (Location::Register { slice }, Location::Memory { address, bits: 64 })
                    if full(slice) && based(address, receiver) =>
                {
                    receiver = match slice.root.as_str() {
                        "rax" => "rax",
                        "rdx" => "rdx",
                        _ => return false,
                    };
                }
                (Location::Memory { address, bits: 64 }, Location::Register { slice })
                    if full(slice)
                        && based(address, "rsp")
                        && registers.iter().zip(1i64..).any(|(&reg, slot)| {
                            slice.root.as_str() == reg && address.displacement == slot * 8
                        }) => {}
                _ => return false,
            },
            _ => return false,
        }
    }
    receiver == "rax"
}

/// The unconditional direct destination of an instruction, when that is
/// its only control effect.
pub(crate) fn jump_destination(effects: &[Effect]) -> Option<u64> {
    let mut destination = None;
    for effect in effects {
        match effect {
            Effect::Branch {
                target: ControlTarget::Direct { address },
                condition: None,
            } if destination.is_none() => destination = Some(*address),
            Effect::Branch { .. }
            | Effect::Aarch64Branch { .. }
            | Effect::Arm32Branch { .. }
            | Effect::MipsBranch { .. }
            | Effect::RiscvBranch { .. }
            | Effect::X86CountBranch { .. }
            | Effect::Return { .. }
            | Effect::RegisterReturn { .. }
            | Effect::Arm32Return { .. }
            | Effect::MipsReturn { .. }
            | Effect::Call { .. }
            | Effect::AbiCall { .. } => return None,
            _ => {}
        }
    }
    destination
}

/// Leave out of `ir` every block that starts a named function other than
/// this one and that only unconditional jumps reach, with the blocks only
/// reachable through such a block. Returns the starts left out, ascending;
/// the jumps to them are still in `ir`, now to an address without a block.
pub fn trim(ir: &mut FunctionIr, callees: &dyn CalleeSource) -> Vec<u64> {
    trim_except(ir, callees, &[])
}

/// As [`trim`], keeping the starts in `kept` (ascending) as part of the
/// function: the pipeline passes the starts whose jump turned out not to
/// be in tail position (see `calls::refused_tail_targets`).
pub fn trim_except(ir: &mut FunctionIr, callees: &dyn CalleeSource, kept: &[u64]) -> Vec<u64> {
    let starts = tail_starts(ir, callees, kept);
    leave_out(ir, &starts);
    starts
}

/// The starts [`trim_except`] leaves out of `ir`, ascending, without
/// changing it.
pub fn tail_starts(ir: &FunctionIr, callees: &dyn CalleeSource, kept: &[u64]) -> Vec<u64> {
    if ir.blocks.len() > MAX_BLOCKS {
        return Vec::new();
    }
    let mut starts = jumps_out(ir, callees, kept);
    if ir.blocks.len() >= 2 {
        starts.extend(starts_in_graph(ir, callees, kept));
    }
    starts.sort_unstable();
    starts.dedup();
    starts
}

/// Named starts that a direct jump of `ir` reaches without the graph
/// holding a block there: the graph did not follow the jump (its target
/// lies outside the image's own code, as a dyld cache image's jump into
/// the cache's selector stubs does). A name source that knows what starts
/// there makes the jump a tail call; `calls::prepare` still converts it
/// only in tail position.
fn jumps_out(ir: &FunctionIr, callees: &dyn CalleeSource, kept: &[u64]) -> Vec<u64> {
    let blocks: FastHashSet<u64> = ir.blocks.iter().map(|block| block.start).collect();
    ir.blocks
        .iter()
        .filter_map(|block| jump_destination(&block.instructions.last()?.effects))
        .filter(|destination| {
            *destination != ir.entry
                && !blocks.contains(destination)
                && kept.binary_search(destination).is_err()
                && matches!(
                    callees.start(*destination),
                    Some(Start::Function | Start::Go)
                )
        })
        .collect()
}

/// The named starts inside the graph that only jumps reach.
fn starts_in_graph(ir: &FunctionIr, callees: &dyn CalleeSource, kept: &[u64]) -> Vec<u64> {
    let index: FastHashMap<u64, usize> = ir
        .blocks
        .iter()
        .enumerate()
        .map(|(position, block)| (block.start, position))
        .collect();
    let Some(&entry) = index.get(&ir.entry) else {
        return Vec::new();
    };
    // For every block, whether all its predecessors reach it by a jump
    // that ends them, and whether it has any.
    let mut jumped = vec![true; ir.blocks.len()];
    let mut reached = vec![false; ir.blocks.len()];
    for block in &ir.blocks {
        let destination = block
            .instructions
            .last()
            .and_then(|last| jump_destination(&last.effects));
        for successor in &block.successors {
            let Some(&target) = index.get(successor) else {
                continue;
            };
            reached[target] = true;
            if destination != Some(*successor) || block.successors.len() != 1 {
                jumped[target] = false;
            }
        }
    }
    let mut starts: Vec<u64> = ir
        .blocks
        .iter()
        .enumerate()
        .filter(|&(position, block)| {
            position != entry
                && block.start != ir.entry
                && reached[position]
                && jumped[position]
                && kept.binary_search(&block.start).is_err()
                && matches!(
                    callees.start(block.start),
                    Some(Start::Function | Start::Go)
                )
        })
        .map(|(_, block)| block.start)
        .collect();
    starts.sort_unstable();
    starts
}

/// Leave the blocks of `starts` (ascending) out of `ir`, with the blocks
/// only reachable through them.
pub fn leave_out(ir: &mut FunctionIr, starts: &[u64]) {
    if starts.is_empty() {
        return;
    }
    let index: FastHashMap<u64, usize> = ir
        .blocks
        .iter()
        .enumerate()
        .map(|(position, block)| (block.start, position))
        .collect();
    let Some(&entry) = index.get(&ir.entry) else {
        return;
    };
    // What the entry reaches, with and without entering a left-out start.
    let reach = |blocked: &[u64]| {
        let mut seen = vec![false; ir.blocks.len()];
        let mut work = vec![entry];
        seen[entry] = true;
        while let Some(position) = work.pop() {
            for successor in &ir.blocks[position].successors {
                if blocked.binary_search(successor).is_ok() {
                    continue;
                }
                if let Some(&next) = index.get(successor)
                    && !std::mem::replace(&mut seen[next], true)
                {
                    work.push(next);
                }
            }
        }
        seen
    };
    let all = reach(&[]);
    let keep = reach(starts);
    // Only what the left-out starts alone made reachable goes; a block the
    // entry never reached stays, for the builder to report as unreachable.
    let mut position = 0;
    ir.blocks.retain(|_| {
        let kept = keep[position] || !all[position];
        position += 1;
        kept
    });
    let (mut exact, mut partial, mut opaque) = (0, 0, 0);
    for instruction in ir.blocks.iter().flat_map(|block| &block.instructions) {
        match instruction.status {
            LiftStatus::Exact => exact += 1,
            LiftStatus::Partial => partial += 1,
            LiftStatus::Opaque => opaque += 1,
        }
    }
    ir.exact_count = exact;
    ir.partial_count = partial;
    ir.opaque_count = opaque;
}

#[cfg(test)]
#[path = "tailcall_tests.rs"]
mod tests;
