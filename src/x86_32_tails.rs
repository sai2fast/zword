//! Jumps of a PE i386 function to other functions.
//!
//! The graph follows every direct jump, so a function that ends in one to
//! another function would hold that function's code too. A jump leaves the
//! function when the stack pointer is at the return address and its target
//! follows INT3 padding, which only separates functions.

use super::*;
use crate::analysis::{AnalysisStatus, TAIL_JUMP_WARNING_PREFIX};

/// End `graph` at its jumps to other functions, and return those functions.
/// `summaries` describe its direct callees.
pub(super) fn cut(
    image: &Image,
    graph: &mut FunctionGraph,
    summaries: &HashMap<u64, CalleeStack>,
) -> BTreeSet<u64> {
    let mut jumps: HashMap<u64, u64> = graph
        .blocks
        .iter()
        .filter_map(|block| block.instructions.last())
        .filter(|record| record.flow == "branch")
        .filter_map(|record| Some((record.address, decode(record)?.near_branch_target())))
        .filter(|&(_, target)| target != graph.entry && follows_padding(image, target))
        .collect();
    if jumps.is_empty() {
        return BTreeSet::new();
    }
    walk(
        graph,
        &mut |record, call, state| call_step(graph, summaries, record, call, state),
        &mut |record, _, state| {
            if state.esp != Some(0) {
                jumps.remove(&record.address);
            }
        },
        &|_| false,
    );
    let index: HashMap<u64, usize> = (0..)
        .zip(&graph.blocks)
        .map(|(index, block)| (block.start, index))
        .collect();
    // A target the function also reaches another way is its own code.
    let kept = loop {
        let mut kept = vec![false; graph.blocks.len()];
        let mut work = vec![graph.entry];
        while let Some(start) = work.pop() {
            let Some(&at) = index.get(&start) else {
                continue;
            };
            let block = &graph.blocks[at];
            if !std::mem::replace(&mut kept[at], true)
                && !block
                    .instructions
                    .last()
                    .is_some_and(|last| jumps.contains_key(&last.address))
            {
                work.extend(block.successors.iter().copied());
            }
        }
        let count = jumps.len();
        jumps.retain(|_, target| index.get(target).is_none_or(|&at| !kept[at]));
        if jumps.len() == count {
            break kept;
        }
    };
    if jumps.is_empty() {
        return BTreeSet::new();
    }
    let mut kept = kept.into_iter();
    graph.blocks.retain(|_| kept.next() == Some(true));
    let mut left: BTreeSet<u64> = BTreeSet::new();
    let mut calls: BTreeSet<u64> = BTreeSet::new();
    for block in &mut graph.blocks {
        for record in &mut block.instructions {
            left.insert(record.address);
            if record.flow == "call" {
                calls.extend(decode(record).map(|call| call.near_branch_target()));
            }
            if let Some(target) = jumps.get(&record.address) {
                record.successors = crate::analysis::Successors::new();
                graph.warnings.push(format!(
                    "{TAIL_JUMP_WARNING_PREFIX}jump at 0x{:x} to 0x{target:x}, inferred: with the stack pointer at the return address to code after int3 padding",
                    record.address
                ));
            }
        }
        block.successors = block
            .instructions
            .last()
            .map(|last| last.successors.clone())
            .unwrap_or_default();
    }
    graph.call_targets.retain(|target| calls.contains(target));
    graph.instruction_count = left.len();
    graph
        .warnings
        .retain(|warning| warned_address(warning).is_none_or(|address| left.contains(&address)));
    graph.warnings.sort();
    if graph
        .warnings
        .iter()
        .all(|warning| warning.starts_with(TAIL_JUMP_WARNING_PREFIX))
    {
        graph.status = AnalysisStatus::Complete;
    }
    jumps.into_values().collect()
}

/// The convention of each jump by which a PE i386 graph leaves for another
/// function or an import, by the jump's address.
pub(crate) fn conventions(graph: &FunctionGraph) -> Vec<(u64, I386Call)> {
    if graph.format != "pe" || graph.architecture != "i386" {
        return Vec::new();
    }
    let callees = callee_summaries(graph);
    graph
        .blocks
        .iter()
        .filter(|block| block.successors.is_empty())
        .filter_map(|block| block.instructions.last())
        .filter_map(|record| {
            let target = match record.flow.as_str() {
                "branch" => Some(decode(record)?.near_branch_target()),
                "indirect_branch" if record.jump_table.is_none() => None,
                _ => return None,
            };
            let unknown = I386Call {
                kind: I386Kind::Cdecl,
                callee_pops: 0,
                stack_words: None,
                basis: I386Basis::TailJump,
            };
            let call = if target.is_some() || record.pe_import.is_some() {
                decide(target, record, &callees, None, false).unwrap_or(unknown)
            } else {
                unknown
            };
            Some((record.address, call))
        })
        .collect()
}

/// The instruction a warning of the traversal is about.
fn warned_address(warning: &str) -> Option<u64> {
    let (_, rest) = warning.split_once(" at 0x")?;
    let digits = rest.split(|c: char| !c.is_ascii_hexdigit()).next()?;
    u64::from_str_radix(digits, 16).ok()
}

fn follows_padding(image: &Image, target: u64) -> bool {
    target
        .checked_sub(2)
        .and_then(|before| image.read_code(before, 2).ok())
        .is_some_and(|bytes| bytes == [0xcc, 0xcc])
}

/// What a call does to the stack pointer, where that is known.
fn call_step(
    graph: &FunctionGraph,
    summaries: &HashMap<u64, CalleeStack>,
    record: &InstructionRecord,
    call: &Instruction,
    state: &State,
) -> CallStep {
    let target = (call.op0_kind() == OpKind::NearBranch32).then(|| call.near_branch_target());
    if target == Some(call.next_ip()) {
        return CallStep::Pops(-4);
    }
    if let Some(step) = target
        .and_then(|target| summaries.get(&target))
        .and_then(|callee| frame_step(graph, record, state, callee))
    {
        return step;
    }
    let Some((block, index)) = locate(graph, record.address) else {
        return CallStep::Unknown;
    };
    let returns = !record.successors.is_empty();
    let cleanup = caller_cleanup(graph, block, index);
    match decide(target, record, summaries, cleanup, returns) {
        Ok(call) if call.kind != I386Kind::StackProbe => {
            CallStep::Pops(i64::from(call.callee_pops))
        }
        _ => CallStep::Unknown,
    }
}
