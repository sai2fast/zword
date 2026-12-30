//! Calls that end a path to a dispatch because the callee does not return by
//! the word of the compiler: every path through it ends at a call that is the
//! last instruction of its unwind row or, without one, of the range its symbol
//! declares. A function that prints a message and leaves through a
//! pointer (`call [rip + handler]`) looks like that, and nothing in its code
//! says that the pointer's target never returns.
//!
//! A graph goes on behind a call of such a function, so a path the program
//! never takes can lead to a dispatch without the guard or with another
//! table address. The proofs of `values` leave those paths out, and only
//! where they fail without that. The table then carries the assumption: it is
//! the one `analysis::function_end_calls` makes of such a call in the function
//! itself. Graph and text keep the code behind the call.

use std::collections::HashSet;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic};

use super::origin::called_behind;
use super::values::Pass;
use crate::analysis::{Block, FunctionGraph, range_ends_with_call};
use crate::image::Image;

/// Longest function looked at. One that only reports and leaves is short, and
/// the work spent on the others is taken from the tables.
const MAX_CALLEE_BYTES: u64 = 2048;

impl Pass<'_> {
    /// Whether the path that instruction `at` of `block` lies on ends there, by
    /// the rule of this module. It does not where another call can enter the
    /// block behind it. Without `ends_at_callees` only the callee is noted.
    pub(super) fn ends_path(
        &mut self,
        graph: &FunctionGraph,
        block: &Block,
        at: usize,
        instruction: &Instruction,
    ) -> bool {
        if !instruction.is_call_near() {
            return false;
        }
        let callee = instruction.near_branch_target();
        if !self.ends_at_callees {
            self.callees.insert(callee);
            return false;
        }
        let ends = !called_behind(graph, block, at + 1) && self.callee_end(callee).is_some();
        if ends {
            self.callees.insert(callee);
        }
        ends
    }

    /// The assumption by which the function at `callee` does not return, if
    /// it is one of this module's.
    pub(super) fn callee_end(&mut self, callee: u64) -> Option<String> {
        self.spend(1)?;
        if let Some(known) = self.reading.callee_ends.get(&callee) {
            return known.clone();
        }
        let found = self.read_callee(callee);
        self.reading.callee_ends.insert(callee, found.clone());
        found
    }

    fn read_callee(&mut self, callee: u64) -> Option<String> {
        let image = self.image;
        // Go's own tables describe its functions, and its unwinder comes back
        // to a function whose callee panicked.
        if !image.holds_no_go() {
            return None;
        }
        let (end, row) = declared_end(image, callee)?;
        let size = end.checked_sub(callee)?;
        if size > MAX_CALLEE_BYTES {
            return None;
        }
        let code = image
            .read_mapped_prefix(callee, usize::try_from(size).ok()?)
            .ok()?
            .bytes;
        let cover = image.unwind_cover()?;
        let mut last_call = None;
        let mut seen = HashSet::new();
        let mut pending = vec![callee];
        while let Some(address) = pending.pop() {
            if !seen.insert(address) {
                continue;
            }
            self.spend(1)?;
            // A path that leaves the range, over its end too, may return.
            let at = usize::try_from(address.checked_sub(callee)?).ok()?;
            let rest = code.get(at..).filter(|rest| !rest.is_empty())?;
            let instruction = Decoder::with_ip(64, rest, address, DecoderOptions::NONE).decode();
            let next = instruction.next_ip();
            match instruction.flow_control() {
                FlowControl::Next => pending.push(next),
                FlowControl::ConditionalBranch => {
                    pending.extend([next, instruction.near_branch_target()]);
                }
                FlowControl::UnconditionalBranch => pending.push(instruction.near_branch_target()),
                // The decoder calls `syscall` a call too.
                FlowControl::Call | FlowControl::IndirectCall
                    if instruction.is_call_near() || instruction.is_call_near_indirect() =>
                {
                    // What the callee raises may be caught here, and the
                    // function return behind its handler.
                    if !cover.handler_free(address) {
                        return None;
                    }
                    if next == end {
                        last_call = Some(address);
                    } else {
                        pending.push(next);
                    }
                }
                // The program is stopped there. Bytes that are no instruction
                // have the same flow to the decoder, and say nothing.
                FlowControl::Exception if instruction.mnemonic() == Mnemonic::Ud2 => {}
                _ => return None,
            }
        }
        let evidence = range_ends_with_call(callee, end, row);
        last_call.map(|call| {
            format!(
                "no call of 0x{callee:x} returns: every path through it ends at the call at \
                 0x{call:x}, which does not return there, since {evidence}"
            )
        })
    }
}

/// Where the function that starts at `start` ends by its unwind row or, without
/// one, by the size its symbol declares, and whether it is the row that says so.
/// None where the two differ: one of them goes on behind the last instruction
/// of the other.
fn declared_end(image: &Image, start: u64) -> Option<(u64, bool)> {
    let declared = image.function_symbol_end(start);
    // Without an unwind index nothing says which calls have a handler.
    let cover = image.unwind_cover()?;
    match cover.range(start) {
        Some((row, end)) => {
            (row == start && declared.is_none_or(|declared| declared == end)).then_some((end, true))
        }
        // The row was not read, or another overlaps it.
        None if cover.starts_at(start) => None,
        None => declared.map(|end| (end, false)),
    }
}

#[cfg(test)]
#[path = "jump_table_callee_ends_tests.rs"]
mod tests;
#[cfg(test)]
#[path = "jump_table_callee_ends_walks_tests.rs"]
mod walks_tests;
