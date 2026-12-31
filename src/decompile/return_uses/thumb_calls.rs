//! Whether the callers of a Thumb function use what it leaves in R0
//! (`SemanticProfile::has_arm32_unread_results`): what the caller index says of
//! x86-64 code, for the linked ELF executables of a core that runs Thumb code
//! alone.
//!
//! The answer takes a value out of the text, so whatever is in doubt gives
//! none. The bytes of the image are read at every place an instruction or a word
//! can start, whether they are code or not: a chance pattern can only add a call,
//! a jump or an address, and each of those is held against the function. The one
//! exception is an `ADR` in data. A word can also hold the distance of a function
//! from itself or from the start of the table it is in, as the relative vtables of
//! Clang do. Such a table is data without a gap, so a small number is none for the
//! code in front of it. Distances of 16 bits, which no compiler gives a function,
//! are not looked for.

use super::super::arm32_caller_widths::{Class, Effect as Step, t16, t32, walk};
use super::super::arm32_calls::read_segment;
use super::super::hir::{Function, RetLoc, Terminator};
use super::super::shared_results::written_unread;
use super::{MAX_CALL_SITES, MAX_JUMPS, Sites, UnreadResult, UnreadView, foreign_jump};
use crate::analysis::{AnalysisProfile, Limits};
use crate::arm32::{ArmLocation, ArmMode};
use crate::image::Image;
use crate::ir::{Arm32SystemOp, ControlTarget, Effect, FunctionIr, IrBlock, LiftStatus};
use crate::ssa::{Read, Variable, effect_variables, native_arm_effect_variables};
use std::collections::HashSet;

/// The code read behind one call.
const LIMITS: Limits = Limits {
    max_instructions: 48,
    max_blocks: 16,
};
/// The bytes of an image read for its calls.
const MAX_BYTES: u64 = 64 << 20;
/// The addresses in the code that one index keeps.
const MAX_TAKEN: usize = 1 << 22;
/// How far the word that holds a distance is behind the address it counts from.
const MAX_TABLE: u32 = 4 << 10;
/// The code read in front of a function.
const MAX_BEFORE: u64 = 64 << 10;

const CODE: Option<ArmLocation> = Some(ArmLocation::Code(ArmMode::Thumb));

/// The registers a result can be in, each a bit of a mask.
const RESULTS: [&str; 5] = ["arm_r0", "arm_r1", "arm_r2", "arm_r3", "arm_d0"];
const ALL: u8 = 0x1f;
/// R0 and R1: nothing is known of a function until both are written.
const PAIR: u8 = 3;
const R2: u8 = 4;

/// The direct calls and jumps of an image, by their target, and the addresses in
/// its code that something else than those names.
pub(in super::super) struct ThumbCalls {
    calls: Sites,
    jumps: Sites,
    /// Words of the image, `ADR` in code and the entry of the file, sorted.
    taken: Vec<u32>,
    /// The sums of an aligned word and its own address that may lead to code, and
    /// the address, sorted.
    distances: Vec<(u32, u32)>,
    /// What `MOVS`, `MOV` and `MOVW` put in a register, and `MOVT` above it.
    values: HashSet<u32>,
    tops: HashSet<u16>,
    /// The last bytes of the values ARMv6-M code makes from four.
    ends: HashSet<u8>,
}

impl ThumbCalls {
    /// `None` for any other image, for one whose initial data may be packed,
    /// and where a part of the file cannot be read.
    pub(in super::super) fn build(image: &Image) -> Option<Self> {
        let info = &image.info;
        if info.format != "elf"
            || info.architecture != "arm"
            || !image.is_arm32_static_executable()
            || !image.arm32_has_plain_sections()
        {
            return None;
        }
        let mut parts = Vec::new();
        let mut total = 0u64;
        for (index, segment) in info.segments.iter().enumerate() {
            let (start, backed) = (segment.address, segment.file_size.min(segment.memory_size));
            total = total.checked_add(backed).filter(|&sum| sum <= MAX_BYTES)?;
            let mut bytes = Vec::new();
            if segment.executable && backed != 0 {
                image.arm32_elf_core_mode(start)?;
                bytes = read_segment(image, start, backed)?;
            }
            while !segment.executable && (bytes.len() as u64) < backed {
                let want = (backed - bytes.len() as u64).min(64 << 10) as usize;
                let piece = image.read_data_chunk(index, bytes.len() as u64, want);
                bytes.extend(piece.ok().filter(|piece| !piece.is_empty())?);
            }
            if bytes.len() as u64 != backed {
                return None;
            }
            parts.push((start, segment.executable, bytes));
        }
        let code = || parts.iter().filter(|part| part.1 && !part.2.is_empty());
        let end = |part: &(u64, bool, Vec<u8>)| part.0 + part.2.len() as u64;
        let in_code = |address: u64| code().any(|part| (part.0..end(part)).contains(&address));
        let lowest = code().map(|part| part.0).min()?;
        let highest = code().map(end).max().unwrap_or(lowest);
        let sites = || Sites::for_code(lowest, highest);
        let mut index = Self {
            calls: sites(),
            jumps: sites(),
            taken: Vec::new(),
            distances: Vec::new(),
            values: HashSet::new(),
            tops: HashSet::new(),
            ends: HashSet::new(),
        };
        index.take(info.entry.unwrap_or(0));
        for (start, _, bytes) in &parts {
            for (at, word) in bytes.windows(4).enumerate() {
                let at = (*start as u32).wrapping_add(at as u32);
                let word = u32::from_le_bytes(word.try_into().expect("four bytes"));
                if in_code(word.into()) {
                    index.take(word.into());
                }
                // Clang has the lower 31 bits (`R_ARM_PREL31`).
                let sums = [word, word | 1 << 31].map(|word| at.wrapping_add(word));
                let near = lowest..highest + u64::from(MAX_TABLE);
                let near = sums.into_iter().filter(|&sum| near.contains(&sum.into()));
                if at.is_multiple_of(4) {
                    index.distances.extend(near.map(|sum| (sum, at)));
                }
            }
            if index.taken.len().max(index.distances.len()) > MAX_TAKEN
                || super::super::cancel::requested()
            {
                return None;
            }
        }
        for (start, _, bytes) in code() {
            index.scan(image, *start, bytes, &in_code)?;
        }
        index.calls.finish();
        index.jumps.finish();
        index.taken.sort_unstable();
        index.taken.dedup();
        index.distances.sort_unstable();
        index.distances.dedup();
        image.capture_failure().is_none().then_some(index)
    }

    fn take(&mut self, address: u64) {
        self.taken.push(address as u32 & !1);
    }

    /// Every halfword of a piece of code, as if an instruction began there.
    fn scan(
        &mut self,
        image: &Image,
        start: u64,
        bytes: &[u8],
        in_code: &dyn Fn(u64) -> bool,
    ) -> Option<()> {
        let half = |at: usize| Some(u16::from_le_bytes([*bytes.get(at)?, *bytes.get(at + 1)?]));
        let mut at = 0;
        while let Some(first) = half(at) {
            if at % (1 << 16) == 0 && super::super::cancel::requested() {
                return None;
            }
            let pc = start + at as u64;
            let second = half(at + 2);
            let step = match second {
                _ if first < 0xe800 => t16(first.into(), &bytes[at..at + 2], pc),
                Some(second) => t32(first.into(), second.into(), &bytes[at..at + 4], pc),
                None => Step::Unknown,
            };
            match step {
                Step::Call(target, _) if in_code(target) => self.calls.push(target, pc),
                Step::Branch(target, _) if in_code(target) => self.jumps.push(target, pc),
                // No code has the address that a word of data gives as an `ADR`.
                Step::Address(_, target) if image.arm32_location(pc) != Some(ArmLocation::Data) => {
                    self.take(target);
                }
                Step::Write(_, Class::Constant(value)) => {
                    self.values.insert(value & !1);
                }
                Step::Top(_, high) => {
                    self.tops.insert(high);
                }
                _ => {}
            }
            // `lsls rX, rX, #8` and `adds rX, #byte`.
            let (from, to) = (first >> 3 & 7, first & 7);
            if first >> 6 == 8
                && from == to
                && let Some(second) = second.filter(|second| second >> 8 == 0x30 | to)
            {
                self.ends.insert(second as u8);
            }
            // `add rX, pc` and `mov rX, pc`: the address of anything.
            if matches!(first & 0xff78, 0x4478 | 0x4678) && image.arm32_location(pc) == CODE {
                return None;
            }
            at += 2;
        }
        Some(())
    }

    /// Whether something may hold the address of the function at `entry`.
    fn named(&self, image: &Image, entry: u32) -> bool {
        let (low, high) = (entry & 0xffff, (entry >> 16) as u16);
        // `.word f - table`, some words into the table.
        let thumb = entry | 1;
        let first = self.distances.partition_point(|row| row.0 < thumb);
        let rows = self.distances[first..].iter();
        rows.map(|&(sum, at)| (sum - thumb, at))
            .take_while(|&(into, _)| into <= MAX_TABLE)
            .any(|(into, at)| into % 4 == 0 && is_table(image, at.wrapping_sub(into), at))
            || self.taken.binary_search(&entry).is_ok()
            || self.values.contains(&entry)
            || self.values.contains(&low) && self.tops.contains(&high)
            || self.ends.contains(&(entry as u8 | 1))
    }

    /// The calls of the function at `entry` and the jumps there, where every
    /// call is followed by writes of R0 and R1 before anything can read what the
    /// function left, and nothing else than those enters it.
    pub(in super::super) fn unread_result(
        &self,
        image: &Image,
        analysis: AnalysisProfile,
        entry: u64,
    ) -> Option<UnreadResult> {
        let (calls, jumps) = (self.calls.targeting(entry), self.jumps.targeting(entry));
        if calls.is_empty()
            || calls.len() > MAX_CALL_SITES
            || jumps.len() > MAX_JUMPS
            || self.named(image, u32::try_from(entry).ok()?)
            || runs_into(image, entry)
        {
            return None;
        }
        let calls: Vec<u64> = calls.iter().map(|row| row.1).collect();
        let mut sites = calls.iter();
        sites
            .all(|&call| overwritten(image, analysis, call))
            .then(|| UnreadResult {
                jumps: jumps.iter().map(|row| row.1).collect(),
                calls,
                float_handed_on: false,
                vector: None,
                handed_on: Vec::new(),
                reached_calls: Default::default(),
                entered_above: false,
                entered_from: None,
                past_switch: false,
                jumps_in_own_row: false,
            })
    }
}

/// Whether the image has data alone from `start` to the word at `last`.
fn is_table(image: &Image, start: u32, last: u32) -> bool {
    let (start, last) = (u64::from(start), u64::from(last));
    let mut segments = image.info.segments.iter();
    if !segments.any(|segment| {
        let end = segment.address.saturating_add(segment.file_size);
        segment.address <= start && start <= last && last < end
    }) {
        return false;
    }
    let mut place = start;
    while place <= last {
        if matches!(image.arm32_location(place), Some(ArmLocation::Code(_))) {
            return false;
        }
        let Some(next) = image.arm32_mode_boundary(place) else {
            break;
        };
        place = next;
    }
    true
}

/// Whether the code in front of `entry` may go on into it.
fn runs_into(image: &Image, entry: u64) -> bool {
    if image.arm32_location(entry.wrapping_sub(2)) != CODE {
        return false;
    }
    let Some((&start, _)) = image.function_extents().range(..entry).next_back() else {
        return true;
    };
    // From the last data in front of it on.
    let mut start = start;
    while let Some(next) = image
        .arm32_mode_boundary(start)
        .filter(|&next| next < entry)
    {
        start = next;
    }
    if entry - start > MAX_BEFORE {
        return true;
    }
    let Some(bytes) = read_segment(image, start, entry - start) else {
        return true;
    };
    let (mut left, mut predicated) = (false, 0u8);
    let read = walk(start, &bytes, &|_| false, &mut |pc, _, step, _| {
        let always = predicated == 0;
        predicated = predicated.saturating_sub(1);
        let at = (pc - start) as usize;
        // `nop`, `nop.w`, `mov r8, r8` and zeros.
        let filler = matches!(
            bytes[at..],
            [0, 0xbf, ..] | [0xaf, 0xf3, 0, 0x80, ..] | [0xc0, 0x46, ..] | [0, 0, ..]
        );
        left = match step {
            _ if left && filler => true,
            Step::End | Step::Table(_) | Step::Branch(_, false) => always,
            _ => false,
        };
        if let Step::It(count) = step {
            predicated = count;
        }
        Some(())
    });
    read.is_none() || !left
}

/// Whether the code behind `call` writes R0 and R1 on every path before it
/// reads one of [`RESULTS`] as the call left it, or leaves what is known.
fn overwritten(image: &Image, analysis: AnalysisProfile, call: u64) -> bool {
    let next = call + 4;
    if image.arm32_location(call) != CODE || image.arm32_location(next) != CODE {
        return false;
    }
    let mode = Some(ArmMode::Thumb);
    let graph = crate::analysis::analyze_function_with_profile(image, next, LIMITS, analysis, mode);
    let Ok(graph) = graph else {
        return false;
    };
    let profile = super::super::profile::current();
    let profile = super::super::profile::for_graph(profile, &graph);
    let ir = crate::ir::lift_function_for_profile(&graph, profile);
    let at = |start: u64| ir.blocks.iter().position(|block| block.start == start);
    let Some(first) = at(ir.entry) else {
        return false;
    };
    // What a path comes to a block with, as the call left it.
    let mut comes = vec![0; ir.blocks.len()];
    comes[first] = ALL;
    let mut waiting = vec![first];
    let mut written = false;
    while let Some(index) = waiting.pop() {
        let block = &ir.blocks[index];
        let Some(left) = left_behind(block, comes[index], ir.schema_version) else {
            return false;
        };
        let done = left & PAIR == 0;
        written |= done;
        // A path that is cut short may go on to read R2.
        let open = left & (PAIR | R2) != 0;
        if block.successors.is_empty() && open {
            return false;
        }
        for &to in &block.successors {
            match at(to) {
                Some(to) if comes[to] | left != comes[to] => {
                    comes[to] |= left;
                    waiting.push(to);
                }
                None if open => return false,
                _ => {}
            }
        }
    }
    written
}

/// Which of the registers in `left` still hold what the call left there behind
/// `block`: none where the path is at its end. `None` where something may read
/// one.
fn left_behind(block: &IrBlock, mut left: u8, schema: u32) -> Option<u8> {
    let bit = |one: &Read<'_>| {
        let name = match one {
            Read::Root(name) => name,
            Read::Variable(Variable::Register { root }) => root.as_str(),
            Read::Variable(_) => return 0,
        };
        let place = RESULTS.iter().position(|root| *root == name);
        place.map_or(0, |place| 1u8 << place)
    };
    for instruction in &block.instructions {
        // A call may take R2 as an argument: a helper that returns four words
        // leaves the second half there.
        if instruction.effects.iter().any(is_call) {
            return (left & (PAIR | R2) == 0).then_some(0);
        }
        if instruction.status != LiftStatus::Exact || instruction.effects.iter().any(leaves) {
            return (left & PAIR == 0).then_some(0);
        }
        for effect in &instruction.effects {
            let (mut reads, mut writes) = (0, 0);
            if let Some((read, written)) = effect_variables(effect, schema) {
                let bits = |one| bit(&Read::Variable(one));
                reads = read.into_iter().map(bits).fold(0, |all, one| all | one);
                writes = written.into_iter().map(bits).fold(0, |all, one| all | one);
            } else if native_arm_effect_variables(
                effect,
                &mut |one| reads |= bit(&one),
                &mut |one| writes |= bit(&one),
            )
            .is_none()
            {
                return (left & PAIR == 0).then_some(0);
            }
            if left & reads != 0 {
                return None;
            }
            left &= !writes;
        }
    }
    Some(left)
}

fn is_call(effect: &Effect) -> bool {
    matches!(effect, Effect::Call { .. } | Effect::AbiCall { .. })
}

/// Whether nothing is known of the registers behind an effect. A debugger reads
/// R0 and R1 at a breakpoint (semihosting).
fn leaves(effect: &Effect) -> bool {
    matches!(
        effect,
        Effect::Opaque { .. }
            | Effect::BoundedOpaque { .. }
            | Effect::Return { .. }
            | Effect::RegisterReturn { .. }
            | Effect::Arm32Return { .. }
            | Effect::Branch {
                target: ControlTarget::Indirect { .. },
                ..
            }
            | Effect::Arm32System {
                op: Arm32SystemOp::SupervisorCall | Arm32SystemOp::Breakpoint,
                ..
            }
    )
}

/// Takes R0 out of the returns of a function whose callers do not use it, unless
/// its own code speaks for a result: it makes a value in R0 or R1 for a return
/// alone, it ends in another function, or its returns observe D0, as they do under
/// the hard-float convention where it or a call may have written that register.
pub(super) fn forget(
    ir: &FunctionIr,
    function: &mut Function,
    unread: &UnreadResult,
) -> Option<()> {
    let more = |term: &Terminator| match term {
        Terminator::TailCall { .. } => true,
        Terminator::Return { values, .. } => values
            .iter()
            .any(|(place, _)| matches!(place, RetLoc::Second(_) | RetLoc::Vector(_))),
        _ => false,
    };
    if function.blocks.iter().any(|block| more(&block.term))
        || foreign_jump(ir, function, unread, UnreadView::default()).is_some()
        || written_unread(ir, "arm_r0", true) != Some(false)
    {
        return None;
    }
    for block in &mut function.blocks {
        if let Terminator::Return { values, .. } = &mut block.term {
            values.retain(|(place, _)| !matches!(place, RetLoc::Integer(_)));
        }
    }
    function.recount();
    Some(())
}

#[cfg(test)]
#[path = "thumb_calls_tests.rs"]
mod tests;
