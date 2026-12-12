//! Guarded x86-64 dispatch tables in the forms the fixed sequence of
//! [`super::infer_guarded`] does not cover:
//!
//! * MSVC image-relative tables: `mov ecx, [rbase + rax*4 + rva]`,
//!   `add rcx, rbase`, `jmp rcx`, where `rbase` holds the image base and
//!   each row is an unsigned 32-bit RVA;
//! * MSVC byte maps that translate the guarded selector to a slot in
//!   a second, immutable table of 32-bit image-relative rows;
//! * absolute 8-byte tables of non-PIE ELF images:
//!   `jmp qword ptr [rax*8 + table]` or a load of the row and `jmp rax`;
//! * GCC and Clang tables whose base register was loaded outside the
//!   dispatch block, whose selector is reloaded from the memory operand the
//!   guard compared, or whose index is sign-extended (`movsxd`, `cdqe`) from
//!   a value the unsigned guard bounds below 2^31;
//! * with `unoptimized` (one-function commands on ELF x86-64), the
//!   sequences GCC emits without optimization, which form the row's
//!   address in steps: the index scaled by `lea r, [idx*4]` or `shl`, the
//!   row read as `mov r32, [scaled + table]` and sign-extended by `cdqe`
//!   (`lea rdx, [rax*4]`, `lea rax, [rip+T]`, `mov eax, [rdx+rax]`,
//!   `cdqe`, `lea rdx, [rip+T]`, `add rax, rdx`), or an absolute row's
//!   address formed in one register (`shl rax, 3`, `add rax, T`,
//!   `mov rax, [rax]`), and a 64-bit selector reloaded from the compared
//!   memory operand.
//!
//! Register contents at the guard come from a forward data-flow pass over
//! the function graph that tracks two facts per general-purpose register:
//! an address loaded by `lea reg, [rip + disp]`, and an upper bound on the
//! register's set bits from a zero-extending write (a 32-bit destination,
//! `movzx`). A call keeps only the registers the image's calling convention
//! preserves, and a table whose recovery relies on such a register records
//! that assumption in its evidence.

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register,
};

use super::{
    Dispatch, IndexRemapEvidence, JumpTableEntry, JumpTableEvidence, PeSwitchProfile,
    SelectorProof, decode_any,
};
use crate::analysis::{FunctionGraph, InstructionRecord};
use crate::fast_hash::FastHashMap;
use crate::image::Image;

/// Largest table this recovery reads. The guard's bound gives the count.
const MAX_ENTRIES: u64 = 512;
/// Longest dispatch block, in instructions, between the guard and the jump.
const MAX_DISPATCH_INSTRUCTIONS: usize = 12;
/// Allows a short prologue between the bounds check and table load.
const MAX_PROSPERO_DISPATCH_INSTRUCTIONS: usize = 16;
/// Bound on data-flow block visits per block.
const MAX_VISITS_PER_BLOCK: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fact {
    Unknown,
    /// Bits at and above `bits` are zero.
    Narrow {
        bits: u8,
        assumed: bool,
    },
    /// All 64 bits are the sign extension of the low 32 bits.
    SignExtended32 {
        assumed: bool,
    },
    /// The address `lea reg, [rip + disp]` produced.
    Address {
        address: u64,
        assumed: bool,
        // Set only in the discharge pass. It follows address copies and
        // joins, even when a different call also requires an assumption.
        imported: bool,
    },
}

impl Fact {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (a, b) if a == b => a,
            (
                Self::Narrow {
                    bits: a,
                    assumed: x,
                },
                Self::Narrow {
                    bits: b,
                    assumed: y,
                },
            ) => Self::Narrow {
                bits: a.max(b),
                assumed: x || y,
            },
            (
                Self::Address {
                    address: a,
                    assumed: x,
                    imported: from_import,
                },
                Self::Address {
                    address: b,
                    assumed: y,
                    imported: other_import,
                },
            ) if a == b => Self::Address {
                address: a,
                assumed: x || y,
                imported: from_import || other_import,
            },
            (Self::SignExtended32 { assumed: a }, Self::SignExtended32 { assumed: b }) => {
                Self::SignExtended32 { assumed: a || b }
            }
            _ => Self::Unknown,
        }
    }

    fn assume(self) -> Self {
        match self {
            Self::Narrow { bits, .. } => Self::Narrow {
                bits,
                assumed: true,
            },
            Self::Address {
                address, imported, ..
            } => Self::Address {
                address,
                imported,
                assumed: true,
            },
            Self::SignExtended32 { .. } => Self::SignExtended32 { assumed: true },
            Self::Unknown => Self::Unknown,
        }
    }
}

type State = [Fact; 16];

/// The distinct block starts of a graph in ascending order, each with the
/// position of the last block that starts there (the block a map collected
/// from the blocks in order would keep).
struct BlockIndex(Vec<(u64, usize)>);

impl BlockIndex {
    fn new(blocks: &[crate::analysis::Block]) -> Self {
        let mut starts = blocks
            .iter()
            .enumerate()
            .map(|(position, block)| (block.start, position))
            .collect::<Vec<_>>();
        starts.sort_unstable();
        starts.dedup_by(|later, kept| {
            let same = later.0 == kept.0;
            if same {
                kept.1 = later.1;
            }
            same
        });
        Self(starts)
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    /// The slot of a block start, an index into per-start tables.
    fn slot(&self, start: u64) -> Option<usize> {
        self.0.binary_search_by_key(&start, |&(key, _)| key).ok()
    }

    fn position(&self, slot: usize) -> usize {
        self.0[slot].1
    }
}

/// Entry states of the blocks reached so far, by block-start slot. Only a
/// reached block holds a state, so a large graph whose dispatch is not yet
/// resolved keeps little more than a word per block.
struct EntryStates {
    /// Position in `states` of each slot's state, or `u32::MAX`.
    of_slot: Vec<u32>,
    states: Vec<State>,
}

impl EntryStates {
    fn new(slots: usize) -> Self {
        Self {
            of_slot: vec![u32::MAX; slots],
            states: Vec::new(),
        }
    }

    fn get(&self, slot: usize) -> Option<&State> {
        self.states.get(self.of_slot[slot] as usize)
    }

    fn get_mut(&mut self, slot: usize) -> Option<&mut State> {
        self.states.get_mut(self.of_slot[slot] as usize)
    }

    fn set(&mut self, slot: usize, state: State) {
        match self.get_mut(slot) {
            Some(known) => *known = state,
            None => {
                self.of_slot[slot] = self.states.len() as u32;
                self.states.push(state);
            }
        }
    }
}

fn gpr(register: Register) -> Option<usize> {
    let full = register.full_register();
    (Register::RAX..=Register::R15)
        .contains(&full)
        .then(|| full as usize - Register::RAX as usize)
}

/// Registers a callee preserves: RBX, RBP, RSP and R12 to R15 under the
/// System V AMD64 ABI, and RSI and RDI as well under the Microsoft x64
/// convention.
fn preserved(format: &str, index: usize) -> bool {
    matches!(index, 3 | 4 | 5 | 12..=15) || (format == "pe" && matches!(index, 6 | 7))
}

/// Register facts at the start of every block, by block-start slot.
pub(super) struct Facts {
    index: BlockIndex,
    entry: EntryStates,
    tracks_address_copies: bool,
    reject_interior_calls: bool,
    pe_profile: PeSwitchProfile,
    interior_call_paths: BTreeSet<u64>,
    unknown_interior_call_path: bool,
    /// The registers (bit `n` for register `n`) each direct call, by its
    /// address, is proved to keep: across it they keep their facts as
    /// they are, not as the convention has them.
    kept: FastHashMap<u64, super::CallPreservation>,
}

impl Facts {
    pub(super) fn compute(
        image: &Image,
        graph: &FunctionGraph,
        prospero: bool,
        pe_profile: PeSwitchProfile,
    ) -> Self {
        let format = image.info.format.as_str();
        Self::compute_with_policy(
            format,
            graph,
            true,
            prospero,
            pe_profile,
            FastHashMap::default(),
        )
    }

    #[cfg(test)]
    fn compute_for(
        format: &str,
        graph: &FunctionGraph,
        tracks_address_copies: bool,
        pe_profile: PeSwitchProfile,
    ) -> Self {
        Self::compute_with_policy(
            format,
            graph,
            tracks_address_copies,
            tracks_address_copies,
            pe_profile,
            FastHashMap::default(),
        )
    }

    fn compute_with_policy(
        format: &str,
        graph: &FunctionGraph,
        tracks_address_copies: bool,
        reject_interior_calls: bool,
        pe_profile: PeSwitchProfile,
        kept: FastHashMap<u64, super::CallPreservation>,
    ) -> Self {
        let index = BlockIndex::new(&graph.blocks);
        // Only block starts are ever read; an entry that starts no block
        // is never traversed.
        let mut entry = EntryStates::new(index.len());
        if let Some(slot) = index.slot(graph.entry) {
            entry.set(slot, [Fact::Unknown; 16]);
        }
        let mut visits = vec![0usize; graph.blocks.len()];
        let mut work = vec![graph.entry];
        while let Some(start) = work.pop() {
            let Some(slot) = index.slot(start) else {
                continue;
            };
            let position = index.position(slot);
            visits[position] += 1;
            if visits[position] > MAX_VISITS_PER_BLOCK {
                // Give up on precision rather than iterate without bound:
                // the block starts with nothing known, and that state still
                // flows to its successors below, so no successor keeps a
                // fact computed from an earlier, more precise entry state.
                // Unknown is the bottom of the meet, so the entry cannot
                // change again and the block is not revisited.
                entry.set(slot, [Fact::Unknown; 16]);
            }
            let block = &graph.blocks[position];
            let mut state = *entry.get(slot).expect("a queued block has an entry state");
            for record in &block.instructions {
                transfer_kept(
                    format,
                    record,
                    &mut state,
                    tracks_address_copies,
                    pe_profile,
                    kept.get(&record.address).copied(),
                );
            }
            for successor in &block.successors {
                let Some(successor_slot) = index.slot(*successor) else {
                    continue;
                };
                let merged = match entry.get(successor_slot) {
                    None => state,
                    Some(previous) => {
                        let mut merged = *previous;
                        for (fact, incoming) in merged.iter_mut().zip(state) {
                            *fact = fact.meet(incoming);
                        }
                        merged
                    }
                };
                if entry.get(successor_slot) != Some(&merged) {
                    entry.set(successor_slot, merged);
                    work.push(*successor);
                }
            }
        }
        // A block reached by an edge from outside the graph, such as the
        // entry of a loop that is also the function entry, keeps the meet.
        if let Some(state) = index.slot(graph.entry).and_then(|slot| entry.get_mut(slot))
            && graph
                .blocks
                .iter()
                .any(|block| block.successors.contains(&graph.entry))
        {
            // The entry also has unknown incoming state from the caller.
            *state = [Fact::Unknown; 16];
        }
        // An interior call can enter a block without executing instructions
        // that established its incoming register or flag facts. Only paths
        // reachable from those entries can affect a dispatch proof.
        let mut interior_call_paths = BTreeSet::new();
        let mut unknown_interior_call_path = false;
        if tracks_address_copies || pe_profile >= PeSwitchProfile::Reentry {
            let mut work = Vec::new();
            for &target in &graph.call_targets {
                if target == graph.entry {
                    continue;
                }
                let previous = graph.blocks.partition_point(|block| block.start <= target);
                if let Some(block) = previous.checked_sub(1).map(|index| &graph.blocks[index])
                    && block.instructions.last().is_some_and(|last| {
                        target < last.address.saturating_add(u64::from(last.size))
                    })
                {
                    if block
                        .instructions
                        .binary_search_by_key(&target, |record| record.address)
                        .is_err()
                    {
                        unknown_interior_call_path = true;
                    }
                    work.push(block.start);
                }
            }
            while let Some(start) = work.pop() {
                if let Some(position) = index.slot(start).map(|slot| index.position(slot))
                    && interior_call_paths.insert(start)
                {
                    let block = &graph.blocks[position];
                    unknown_interior_call_path |= block.instructions.last().is_some_and(|record| {
                        record.flow == "indirect_branch" && record.successors.is_empty()
                    });
                    work.extend(block.successors.iter().copied());
                }
            }
        }
        Self {
            index,
            entry,
            tracks_address_copies,
            reject_interior_calls,
            pe_profile,
            interior_call_paths,
            unknown_interior_call_path,
            kept,
        }
    }

    fn entry_at(&self, start: u64) -> Option<State> {
        self.entry.get(self.index.slot(start)?).copied()
    }

    fn at(&self, format: &str, block: &crate::analysis::Block, end: usize) -> Option<State> {
        if self.reject_interior_calls
            && (self.unknown_interior_call_path || self.interior_call_paths.contains(&block.start))
        {
            return None;
        }
        let mut state = self.entry_at(block.start)?;
        if !self.reject_interior_calls && self.interior_call_paths.contains(&block.start) {
            for fact in &mut state {
                if matches!(fact, Fact::Address { .. }) {
                    *fact = Fact::Unknown;
                }
            }
        }
        for record in block.instructions.get(..end)? {
            transfer_kept(
                format,
                record,
                &mut state,
                self.tracks_address_copies,
                self.pe_profile,
                self.kept.get(&record.address).copied(),
            );
        }
        Some(state)
    }

    /// The RIP-relative address `register` holds right before
    /// `block.instructions[end]`, together with whether that address survived
    /// a call under the image's calling convention.
    pub(super) fn address_at(
        &self,
        format: &str,
        block: &crate::analysis::Block,
        end: usize,
        register: Register,
    ) -> Option<(u64, bool)> {
        let slot = gpr(register)?;
        let state = self.at(format, block, end)?;
        match state[slot] {
            Fact::Address {
                address, assumed, ..
            } => Some((address, assumed)),
            _ => None,
        }
    }
}

/// [`transfer`], with the registers in `kept` (bit `n` for register `n`)
/// proved kept by the call `record` is: those the convention has a callee
/// preserve keep their facts across it as they were, with no assumption.
fn transfer_kept(
    format: &str,
    record: &InstructionRecord,
    state: &mut State,
    tracks_address_copies: bool,
    pe_profile: PeSwitchProfile,
    kept: Option<super::CallPreservation>,
) {
    let before = *state;
    transfer(format, record, state, tracks_address_copies, pe_profile);
    if record.flow != "call" || record.go_call.is_some() {
        return;
    }
    match kept {
        Some(super::CallPreservation::Proven(mask)) => {
            for (index, fact) in state.iter_mut().enumerate() {
                if mask & (1 << index) != 0 && preserved(format, index) {
                    *fact = before[index];
                }
            }
        }
        Some(super::CallPreservation::Import) => {
            for fact in state {
                if let Fact::Address { imported, .. } = fact {
                    *imported = true;
                }
            }
        }
        None => {}
    }
}

fn transfer(
    format: &str,
    record: &InstructionRecord,
    state: &mut State,
    tracks_address_copies: bool,
    pe_profile: PeSwitchProfile,
) {
    if matches!(record.flow.as_str(), "call" | "indirect_call") {
        // A call the Go runtime tables name follows Go's internal ABI, which
        // has no callee-saved general-purpose register: only the stack
        // pointer comes back as it was.
        let go = record.go_call.is_some();
        for (index, fact) in state.iter_mut().enumerate() {
            let kept = if go {
                index == 4
            } else {
                preserved(format, index)
            };
            *fact = if kept { fact.assume() } else { Fact::Unknown };
        }
        return;
    }
    let Some(instruction) = decode_any(record) else {
        *state = [Fact::Unknown; 16];
        return;
    };
    // A full-width register move or base+disp LEA can carry a RIP-relative
    // table base through a loop or temporary register on a path to the guard.
    let copy = if tracks_address_copies
        && matches!(instruction.code(), Code::Mov_r64_rm64 | Code::Mov_rm64_r64)
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
    {
        gpr(instruction.op1_register())
            .map(|index| state[index])
            .filter(|fact| matches!(fact, Fact::Address { .. }))
    } else if tracks_address_copies
        && instruction.code() == Code::Lea_r64_m
        && !instruction.is_ip_rel_memory_operand()
        && instruction.memory_base() != Register::None
        && instruction.memory_index() == Register::None
    {
        gpr(instruction.memory_base()).and_then(|index| match state[index] {
            Fact::Address {
                address,
                assumed,
                imported,
            } => Some(Fact::Address {
                imported,
                address: address.wrapping_add(instruction.memory_displacement64()),
                assumed,
            }),
            _ => None,
        })
    } else {
        None
    };
    let mut factory = InstructionInfoFactory::new();
    let info = factory.info(&instruction);
    for used in info.used_registers() {
        if matches!(
            used.access(),
            OpAccess::Read | OpAccess::CondRead | OpAccess::None
        ) {
            continue;
        }
        let Some(index) = gpr(used.register()) else {
            continue;
        };
        state[index] = written_fact(
            &instruction,
            used.register(),
            used.access(),
            copy,
            pe_profile,
        );
    }
}

fn written_fact(
    instruction: &Instruction,
    register: Register,
    access: OpAccess,
    copy: Option<Fact>,
    pe_profile: PeSwitchProfile,
) -> Fact {
    let destination = instruction.op_count() > 0
        && instruction.op0_kind() == OpKind::Register
        && instruction.op0_register().full_register() == register.full_register()
        && matches!(access, OpAccess::Write | OpAccess::ReadWrite);
    if !destination {
        return Fact::Unknown;
    }
    if let Some(copy) = copy {
        return copy;
    }
    match instruction.code() {
        Code::Movsxd_r64_rm32 if pe_profile >= PeSwitchProfile::Reentry => {
            Fact::SignExtended32 { assumed: false }
        }
        // A sign-extended byte or word also equals a sign extension of its
        // low DWORD. The 32-bit destination forms zero the upper half.
        Code::Movsx_r64_rm8 | Code::Movsx_r64_rm16 if pe_profile == PeSwitchProfile::Bounds => {
            Fact::SignExtended32 { assumed: false }
        }
        Code::Lea_r64_m if instruction.is_ip_rel_memory_operand() => Fact::Address {
            address: instruction.ip_rel_memory_address(),
            imported: false,
            assumed: false,
        },
        Code::Movzx_r32_rm8 => Fact::Narrow {
            bits: 8,
            assumed: false,
        },
        Code::Movzx_r32_rm16 => Fact::Narrow {
            bits: 16,
            assumed: false,
        },
        // iced reports a 32-bit destination as a write of the 64-bit
        // register it zero-extends into.
        _ if instruction.op0_register().size() == 4 => Fact::Narrow {
            bits: 32,
            assumed: false,
        },
        _ => Fact::Unknown,
    }
}

/// The bounded quantity of a guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Selector {
    /// A register whose low `bits` were compared.
    Register { index: usize, bits: u8 },
    /// A memory operand the guard compared, reloaded by the dispatch.
    Memory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Abstract {
    Unknown,
    /// The low `bits` of the register are the guarded selector; bits above
    /// them are unknown.
    Low(u8),
    /// The whole register is the guarded selector, below the count.
    Index,
    /// The zero-extended byte read from the selector map.
    RemappedIndex(u64),
    Constant(u64),
    /// `table + selector * scale` in the whole register: the address of
    /// the selector's row in a table of `scale`-byte rows, `table` 0 for
    /// the scaled selector alone. Only the unoptimized forms make it.
    RowAddress {
        table: u64,
        scale: u8,
    },
    Row {
        table: u64,
        bytes: u8,
        signed: bool,
        remap_address: Option<u64>,
    },
    Target {
        table: u64,
        base: u64,
        signed: bool,
        remap_address: Option<u64>,
    },
}

pub(super) fn infer(
    image: &Image,
    graph: &FunctionGraph,
    facts: &Facts,
    block: &crate::analysis::Block,
    prospero: bool,
    pe_profile: PeSwitchProfile,
    unoptimized: bool,
) -> Option<Dispatch> {
    let format = image.info.format.as_str();
    let [.., compare_record, branch_record] = block.instructions.as_slice() else {
        return None;
    };
    let compare = decode_any(compare_record)?;
    let branch = decode_any(branch_record)?;
    // Clang without optimization tests `sub r32, imm` and keeps the
    // selector in a frame slot for the dispatch (`spilled_selector`).
    let subtracted = unoptimized
        && matches!(
            compare.code(),
            Code::Sub_rm32_imm8
                | Code::Sub_rm32_imm32
                | Code::Sub_EAX_imm32
                | Code::Sub_rm64_imm8
                | Code::Sub_rm64_imm32
                | Code::Sub_RAX_imm32
        )
        && compare.op0_kind() == OpKind::Register;
    let is_ja = matches!(branch.code(), Code::Ja_rel8_64 | Code::Ja_rel32_64);
    let is_jae = !prospero && matches!(branch.code(), Code::Jae_rel8_64 | Code::Jae_rel32_64);
    let is_jbe = !prospero && matches!(branch.code(), Code::Jbe_rel8_64 | Code::Jbe_rel32_64);
    let is_jb = !prospero && matches!(branch.code(), Code::Jb_rel8_64 | Code::Jb_rel32_64);
    let is_fallthrough_guard = is_ja || is_jae;
    let is_taken_guard = is_jbe || is_jb;
    let strict_lt = is_jae || is_jb;
    if (!is_fallthrough_guard && !is_taken_guard)
        || (subtracted && !is_ja)
        || compare.next_ip() != branch.ip()
        || (compare.mnemonic() != iced_x86::Mnemonic::Cmp && !subtracted)
        || !plain(compare_record)
    {
        return None;
    }
    let spill = if subtracted {
        let before = &block.instructions[..block.instructions.len() - 2];
        Some(spilled_selector(before, compare.op0_register())?)
    } else {
        None
    };
    let immediate_count = guarded_count_for(&compare, strict_lt);
    if immediate_count.is_none()
        && (!is_fallthrough_guard
            || pe_profile != PeSwitchProfile::Bounds
            || !matches!(compare.code(), Code::Cmp_rm32_r32 | Code::Cmp_r32_rm32)
            || compare.op0_kind() != OpKind::Register
            || compare.op1_kind() != OpKind::Register)
    {
        return None;
    }
    let (selector, selector_name) = if spill.is_some() {
        (Selector::Memory, "memory".to_owned())
    } else {
        compare_selector(&compare)?
    };
    let (default_address, dispatch_start) = if is_fallthrough_guard {
        (branch.near_branch_target(), branch.next_ip())
    } else {
        (branch.next_ip(), branch.near_branch_target())
    };
    let dispatch = graph
        .blocks
        .iter()
        .find(|candidate| candidate.start == dispatch_start)?;
    let max_instructions = if prospero {
        MAX_PROSPERO_DISPATCH_INSTRUCTIONS
    } else {
        MAX_DISPATCH_INSTRUCTIONS
    };
    if dispatch.instructions.len() > max_instructions
        || (prospero && facts.interior_call_paths.contains(&dispatch.start))
    {
        return None;
    }
    let (count, selector_proof) = match immediate_count {
        Some(count) => (count, None),
        None if is_fallthrough_guard
            && pe_profile == PeSwitchProfile::Bounds
            && !facts.unknown_interior_call_path
            && !facts.interior_call_paths.contains(&block.start)
            && !facts.interior_call_paths.contains(&dispatch.start)
            && dispatch.instructions.last()?.flow == "indirect_branch" =>
        {
            let proof = super::constant::prove(graph, block, &compare)?;
            let count = if strict_lt {
                u64::from(proof.value)
            } else {
                u64::from(proof.value) + 1
            };
            if !(2..=MAX_ENTRIES).contains(&count) {
                return None;
            }
            (
                count,
                Some(SelectorProof::RegisterBound {
                    compare_address: compare.ip(),
                    bound_register: format!("{:?}", compare.op1_register()).to_ascii_lowercase(),
                    upper_bound: if strict_lt {
                        proof.value.checked_sub(1)?
                    } else {
                        proof.value
                    },
                    definition_addresses: proof.definition_addresses,
                }),
            )
        }
        None => return None,
    };
    let mut state = facts.at(format, block, block.instructions.len() - 2)?;
    let mut assumptions = Vec::new();
    let mut alternate_guard_address = None;
    let mut extra_guard_addresses = Vec::new();
    // Verify every other predecessor entering `dispatch_start` (GCC/Clang can
    // duplicate a bounds check across multiple predecessors with JA/JAE/JBE/JB).
    // The admitted paths must all bound the same selector <= `count` and agree
    // on the incoming register facts used to evaluate the table.
    for predecessor in graph.blocks.iter().filter(|candidate| {
        candidate.start != block.start && candidate.successors.contains(&dispatch_start)
    }) {
        let [.., other_compare, other_branch] = predecessor.instructions.as_slice() else {
            return None;
        };
        let other_cmp = decode_any(other_compare)?;
        let other_jump = decode_any(other_branch)?;
        let other_ja = matches!(other_jump.code(), Code::Ja_rel8_64 | Code::Ja_rel32_64)
            && other_jump.next_ip() == dispatch_start;
        let other_jae = !prospero
            && matches!(other_jump.code(), Code::Jae_rel8_64 | Code::Jae_rel32_64)
            && other_jump.next_ip() == dispatch_start;
        let other_jbe = matches!(other_jump.code(), Code::Jbe_rel8_64 | Code::Jbe_rel32_64)
            && other_jump.near_branch_target() == dispatch_start;
        let other_jb = !prospero
            && matches!(other_jump.code(), Code::Jb_rel8_64 | Code::Jb_rel32_64)
            && other_jump.near_branch_target() == dispatch_start;
        let other_fallthrough = other_ja || other_jae;
        let other_taken = other_jbe || other_jb;
        let other_strict_lt = other_jae || other_jb;
        if prospero {
            if alternate_guard_address.is_some()
                || other_compare.bytes != compare_record.bytes
                || other_cmp.next_ip() != other_jump.ip()
                || !other_jbe
                || other_jump.next_ip() != default_address
            {
                return None;
            }
        } else {
            if is_fallthrough_guard
                && pe_profile >= PeSwitchProfile::Reentry
                && matches!(other_jump.code(), Code::Jmp_rel8_64 | Code::Jmp_rel32_64)
            {
                // Leave unconditional PE/ELF reentry bridges to
                // `jump_table_reentry::prove` in `analysis.rs`.
                continue;
            }
            if (!other_fallthrough && !other_taken)
                || other_cmp.next_ip() != other_jump.ip()
                || other_cmp.mnemonic() != iced_x86::Mnemonic::Cmp
                || !plain(other_compare)
            {
                return None;
            }
            let (other_selector, _) = compare_selector(&other_cmp)?;
            if other_selector != selector
                || (selector == Selector::Memory && other_compare.bytes != compare_record.bytes)
            {
                return None;
            }
            let other_count = guarded_count_for(&other_cmp, other_strict_lt)?;
            if other_count > count {
                return None;
            }
            // Keep canonical primary selection deterministic when multiple
            // guards enter `dispatch_start`: prefer a fallthrough guard over
            // a taken guard, then higher bound, then lower guard address.
            if is_taken_guard
                && (other_fallthrough || (other_count == count && other_jump.ip() < branch.ip()))
            {
                return None;
            }
        }
        let other = facts.at(format, predecessor, predecessor.instructions.len() - 2)?;
        for (fact, incoming) in state.iter_mut().zip(other) {
            *fact = fact.meet(incoming);
        }
        if alternate_guard_address.is_none() {
            alternate_guard_address = Some(other_jump.ip());
        } else {
            extra_guard_addresses.push(other_jump.ip());
        }
    }
    extra_guard_addresses.sort_unstable();
    let mut registers = [Abstract::Unknown; 16];
    for (index, fact) in state.iter().enumerate() {
        if let Fact::Address {
            address, assumed, ..
        } = fact
        {
            registers[index] = Abstract::Constant(*address);
            if *assumed {
                assumptions.push(index);
            }
        }
    }
    if let Selector::Register { index, bits } = selector {
        registers[index] = match state[index] {
            Fact::Narrow {
                bits: narrow,
                assumed,
            } if narrow <= bits => {
                if assumed {
                    assumptions.push(index);
                }
                Abstract::Index
            }
            Fact::SignExtended32 { assumed }
                if bits == 32
                    && count <= 1 << 31
                    && !facts.unknown_interior_call_path
                    && !facts.interior_call_paths.contains(&block.start)
                    && !facts.interior_call_paths.contains(&dispatch.start) =>
            {
                // The unsigned CMP/JA excludes every low DWORD with bit 31
                // set, so the earlier sign extension leaves the upper bits zero.
                if assumed {
                    assumptions.push(index);
                }
                Abstract::Index
            }
            _ if bits == 64 => Abstract::Index,
            _ => Abstract::Low(bits),
        };
    }
    let EvaluatedDispatch {
        jump,
        table_address,
        row_bytes,
        signed,
        base,
        remap_address,
    } = {
        // The dispatch reloads the selector from the spill slot, not from
        // anything the subtraction read.
        let source = spill.as_ref().unwrap_or(&compare);
        // The unoptimized forms are tried only where the others find no
        // table, so that every table they find is found as before.
        evaluate_dispatch(
            dispatch, source, selector, count, registers, pe_profile, false,
        )
        .or_else(|| {
            unoptimized
                .then(|| {
                    evaluate_dispatch(
                        dispatch, source, selector, count, registers, pe_profile, true,
                    )
                })
                .flatten()
        })?
    };
    let dispatch_end = jump.next_ip();
    let guarded_start = compare.ip();
    let protected_start = if is_taken_guard {
        dispatch.start
    } else {
        guarded_start.checked_add(1)?
    };
    let valid_destination = |address: u64| {
        let forbidden = if is_taken_guard {
            (dispatch.start..dispatch_end).contains(&address)
                || address == compare.ip()
                || address == branch.ip()
        } else {
            (guarded_start..dispatch_end).contains(&address)
        };
        !forbidden && image.is_executable_code_address(address)
    };
    if !valid_destination(default_address) || table_address % u64::from(row_bytes) != 0 {
        return None;
    }
    let width = usize::from(row_bytes);
    let len = count as usize * width;
    let remap = match remap_address {
        Some(address) => Some(super::remap::read(image, address, count, table_address)?),
        None => None,
    };
    let data_spans = match (remap_address, &remap) {
        (Some(address), Some(remap)) => Some([
            address..address.checked_add(count)?,
            table_address..table_address.checked_add(remap.target_rows.len() as u64)?,
        ]),
        _ => None,
    };
    if let Some(spans) = &data_spans
        && (facts.interior_call_paths.contains(&block.start)
            || facts.interior_call_paths.contains(&dispatch.start)
            || facts.unknown_interior_call_path
            || graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .any(|instruction| {
                    spans.iter().any(|span| {
                        instruction.address < span.end
                            && span.start
                                < instruction
                                    .address
                                    .saturating_add(u64::from(instruction.size))
                    })
                }))
    {
        return None;
    }
    let outside_data = |address| {
        data_spans
            .as_ref()
            .is_none_or(|spans| spans.iter().all(|span| !span.contains(&address)))
    };
    if !outside_data(default_address) {
        return None;
    }
    let (table_file_offset, bytes) = if let Some(remap) = &remap {
        (remap.target_file_offset, Vec::new())
    } else if prospero {
        if row_bytes != 4 || !signed || base != Some(table_address) || selector == Selector::Memory
        {
            return None;
        }
        image
            .read_prospero_dispatch_table(table_address, len)
            .ok()?
    } else if row_bytes == 8 && base.is_none() && image.info.format == "pe" {
        image
            .read_static_dispatch_table(table_address, len)
            .or_else(|_| image.read_pe_absolute_dispatch_table(table_address, len))
            .ok()?
    } else {
        image.read_static_dispatch_table(table_address, len).ok()?
    };
    let mut entries = Vec::with_capacity(count as usize);
    for index in 0..count as usize {
        let mapped_row;
        let (slot, row) = if let Some(remap) = &remap {
            let (slot, raw) = remap.target_row(index)?;
            mapped_row = raw;
            (usize::from(slot), &mapped_row[..])
        } else {
            (index, bytes.get(index * width..(index + 1) * width)?)
        };
        let target_address = match (row_bytes, base) {
            (4, Some(base)) => {
                let word = u32::from_le_bytes(row.try_into().ok()?);
                if signed {
                    base.checked_add_signed(i64::from(word as i32))?
                } else {
                    base.checked_add(u64::from(word))?
                }
            }
            (8, None) => u64::from_le_bytes(row.try_into().ok()?),
            _ => return None,
        };
        if !valid_destination(target_address) || !outside_data(target_address) {
            return None;
        }
        let offset = (slot * width) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table_address.checked_add(offset)?,
            file_offset: table_file_offset.checked_add(offset)?,
            bytes: row.iter().map(|byte| format!("{byte:02x}")).collect(),
            target_address,
        });
    }
    let index_remap = remap_address
        .zip(remap)
        .map(|(address, remap)| IndexRemapEvidence {
            address,
            file_offset: remap.remap_file_offset,
            bytes: remap
                .remap_bytes
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect(),
        });
    let encoding = table_encoding(row_bytes, signed, base, table_address);
    let mut notes = Vec::new();
    assumptions.sort_unstable();
    assumptions.dedup();
    for index in assumptions {
        notes.push(kept_register_note(format, index));
    }
    if prospero {
        notes.push(
            "Prospero table bytes are invariant under the validated static fixup map".to_owned(),
        );
    }
    if spill.is_some() {
        notes.push(
            "the frame slot the guard's block stored the selector to holds it when the \
             dispatch reloads it"
                .to_owned(),
        );
    } else if selector == Selector::Memory {
        notes.push(
            "the compared memory operand holds the same value when the dispatch reloads it"
                .to_owned(),
        );
    }
    Some(Dispatch {
        jump_address: jump.ip(),
        protected_start,
        compare_address: guarded_start,
        evidence: JumpTableEvidence {
            encoding: encoding.to_owned(),
            selector: selector_name,
            guard_address: branch.ip(),
            alternate_guard_address,
            extra_guard_addresses,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address,
            table_file_offset,
            target_base: base.filter(|base| *base != table_address),
            index_remap,
            selector_proof,
            entries,
            assumptions: notes,
        },
    })
}

/// The store that keeps Clang's unoptimized selector for its dispatch. Clang
/// without optimization guards a table with `sub r32, imm` and `ja`, which
/// tests the register's value before the subtraction as `cmp` would, and
/// reads the selector back from a frame slot it stored earlier in the
/// guard's block:
///
/// ```text
/// mov ecx, eax                 ; rcx = the selector, zero-extended
/// mov qword ptr [rbp-0x10], rcx
/// sub eax, 6
/// ja default
/// mov rax, qword ptr [rbp-0x10]
/// ```
///
/// or, for a selector loaded at 32 bits, `mov rax, ...` stored and
/// subtracted whole (`mov qword ptr [rbp-0x10], rax`, `sub rax, 6`).
///
/// `before` is the guard's block ahead of the subtraction and `register`
/// the subtracted register. The slot holds the selector when nothing after
/// the store writes memory, the slot's base register or `register`, or
/// calls out, and the stored register is `register` itself (64 bits), or
/// was last written by a 32-bit copy of `register` or, being `register`'s
/// own, by any write of its 32-bit half (both zero-extend), with nothing
/// writing `register` from there to the subtraction.
fn spilled_selector(before: &[InstructionRecord], register: Register) -> Option<Instruction> {
    if !matches!(register.size(), 4 | 8) {
        return None;
    }
    let mut factory = InstructionInfoFactory::new();
    // Full registers written after the instruction being looked at.
    let mut written: Vec<Register> = Vec::new();
    let mut store: Option<Instruction> = None;
    for record in before.iter().rev() {
        if matches!(record.flow.as_str(), "call" | "indirect_call") || !plain(record) {
            return None;
        }
        let instruction = decode_any(record)?;
        let info = factory.info(&instruction);
        let writes: Vec<Register> = info
            .used_registers()
            .iter()
            .filter(|used| {
                !matches!(
                    used.access(),
                    OpAccess::Read | OpAccess::CondRead | OpAccess::None
                )
            })
            .map(|used| used.register().full_register())
            .collect();
        match store {
            None if instruction.code() == Code::Mov_rm64_r64
                && instruction.op0_kind() == OpKind::Memory
                && instruction.op1_kind() == OpKind::Register
                && matches!(instruction.memory_base(), Register::RBP | Register::RSP)
                && instruction.memory_index() == Register::None
                && instruction.segment_prefix() == Register::None
                && !written.contains(&instruction.memory_base())
                && !written.contains(&register.full_register()) =>
            {
                // A 64-bit subtraction tests the stored register whole.
                if register.size() == 8 {
                    return (instruction.op1_register() == register).then_some(instruction);
                }
                store = Some(instruction);
            }
            None => {
                let writes_memory = info.used_memory().iter().any(|used| {
                    !matches!(
                        used.access(),
                        OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess
                    )
                });
                if writes_memory {
                    return None;
                }
            }
            Some(stored) => {
                let source = stored.op1_register();
                if writes.contains(&source) {
                    // The last write of the stored register before the store.
                    let writes_low_half = instruction.op0_kind() == OpKind::Register
                        && instruction.op0_register().size() == 4
                        && instruction.op0_register().full_register() == source
                        && matches!(info.op0_access(), OpAccess::Write | OpAccess::ReadWrite);
                    let copies =
                        matches!(instruction.code(), Code::Mov_r32_rm32 | Code::Mov_rm32_r32)
                            && instruction.op1_kind() == OpKind::Register
                            && instruction.op1_register() == register;
                    let own = source == register.full_register();
                    return (writes_low_half
                        && (copies || own)
                        && !written.contains(&register.full_register()))
                    .then_some(stored);
                }
            }
        }
        written.extend(writes);
    }
    None
}

fn compare_selector(compare: &Instruction) -> Option<(Selector, String)> {
    match compare.op0_kind() {
        OpKind::Register => {
            let register = compare.op0_register();
            let index = gpr(register)?;
            let bits = (register.size() * 8) as u8;
            if register_is_high_byte(register) {
                return None;
            }
            Some((
                Selector::Register { index, bits },
                format!("{register:?}").to_ascii_lowercase(),
            ))
        }
        OpKind::Memory => Some((Selector::Memory, "memory".to_owned())),
        _ => None,
    }
}

fn guarded_count_for(compare: &Instruction, strict_lt: bool) -> Option<u64> {
    let limit = match compare.op1_kind() {
        OpKind::Immediate8 => u64::from(compare.immediate8()),
        OpKind::Immediate16 => u64::from(compare.immediate16()),
        OpKind::Immediate32 => u64::from(compare.immediate32()),
        OpKind::Immediate8to16 => u64::from(compare.immediate8to16() as u16),
        OpKind::Immediate8to32 => u64::from(compare.immediate8to32() as u32),
        OpKind::Immediate8to64 => compare.immediate8to64() as u64,
        OpKind::Immediate32to64 => compare.immediate32to64() as u64,
        _ => return None,
    };
    if strict_lt {
        (2..=MAX_ENTRIES).contains(&limit).then_some(limit)
    } else {
        limit.checked_add(1).filter(|count| *count <= MAX_ENTRIES)
    }
}

struct EvaluatedDispatch {
    jump: Instruction,
    table_address: u64,
    row_bytes: u8,
    signed: bool,
    base: Option<u64>,
    remap_address: Option<u64>,
}

fn evaluate_dispatch(
    dispatch: &crate::analysis::Block,
    compare: &Instruction,
    selector: Selector,
    count: u64,
    mut registers: [Abstract; 16],
    pe_profile: PeSwitchProfile,
    unoptimized: bool,
) -> Option<EvaluatedDispatch> {
    let mut expected = dispatch.start;
    let [setup @ .., jump_record] = dispatch.instructions.as_slice() else {
        return None;
    };
    for (position, record) in setup.iter().enumerate() {
        if record.address != expected {
            return None;
        }
        let instruction = decode_any(record)?;
        expected = instruction.next_ip();
        if instruction.flow_control() != FlowControl::Next {
            return None;
        }
        // A decoded multi-byte NOP has no register or memory effect even
        // when the compiler pads it with repeated operand-size prefixes.
        if pe_profile == PeSwitchProfile::Bounds
            && instruction.mnemonic() == iced_x86::Mnemonic::Nop
        {
            continue;
        }
        if !plain(record) {
            return None;
        }
        step(
            &instruction,
            compare,
            selector,
            position,
            count,
            pe_profile,
            unoptimized,
            &mut registers,
        )?;
    }
    if jump_record.address != expected {
        return None;
    }
    let jump = super::decode_jump(jump_record)?;
    let (table_address, row_bytes, signed, base, remap_address) = match jump.code() {
        Code::Jmp_rm64 if jump.op0_kind() == OpKind::Register => {
            match registers[gpr(jump.op0_register())?] {
                Abstract::Target {
                    table: at,
                    base,
                    signed,
                    remap_address,
                } => (at, 4_u8, signed, Some(base), remap_address),
                Abstract::Row {
                    table: at,
                    bytes: 8,
                    ..
                } => (at, 8, false, None, None),
                _ => return None,
            }
        }
        Code::Jmp_rm64 if jump.op0_kind() == OpKind::Memory => {
            let (at, bytes, None) = row_address(&jump, &registers, unoptimized)? else {
                return None;
            };
            if bytes != 8 || jump.memory_size().size() != 8 {
                return None;
            }
            (at, 8, false, None, None)
        }
        _ => return None,
    };
    Some(EvaluatedDispatch {
        jump,
        table_address,
        row_bytes,
        signed,
        base,
        remap_address,
    })
}

fn table_encoding(
    row_bytes: u8,
    signed: bool,
    base: Option<u64>,
    table_address: u64,
) -> &'static str {
    match (row_bytes, signed, base) {
        (8, _, _) => "x86_64_absolute_u64",
        (_, true, Some(base)) if base == table_address => "x86_64_rip_relative_i32",
        (_, true, _) => "x86_64_base_relative_i32",
        (_, false, _) => "x86_64_base_relative_u32",
    }
}

/// A secondary guard bounds only the selector. Prove that the dispatch
/// still reaches the same immutable table without relying on any other
/// register values or unguarded high bits from its primary predecessor.
/// The note a table records for a register whose value across a call it
/// takes for granted, as the image's calling convention has it.
fn kept_register_note(format: &str, index: usize) -> String {
    format!(
        "{} {KEPT_NOTE_MIDDLE}{}{KEPT_NOTE_END}",
        REGISTER_NAMES[index],
        kept_note_convention(format)
    )
}

/// The parts of [`kept_register_note`] around the register and the
/// convention, read back by [`kept_register_of`] without building the note.
const KEPT_NOTE_MIDDLE: &str = "keeps its value across a call, as the ";
const KEPT_NOTE_END: &str = " calling convention requires";

fn kept_note_convention(format: &str) -> &'static str {
    if format == "pe" {
        "Microsoft x64"
    } else {
        "System V AMD64"
    }
}

/// The register whose [`kept_register_note`] under `format` is `note`.
fn kept_register_of(format: &str, note: &str) -> Option<usize> {
    let (name, rest) = note.split_once(' ')?;
    let convention = rest
        .strip_prefix(KEPT_NOTE_MIDDLE)?
        .strip_suffix(KEPT_NOTE_END)?;
    if convention != kept_note_convention(format) {
        return None;
    }
    (0..REGISTER_NAMES.len())
        .find(|&index| preserved(format, index) && REGISTER_NAMES[index] == name)
}

/// The registers (bit `n` for register `n`) whose value across a call the
/// evidence takes for granted, when that is all it takes for granted.
pub(super) fn kept_registers(format: &str, evidence: &JumpTableEvidence) -> Option<u16> {
    if evidence.assumptions.is_empty() {
        return None;
    }
    let mut registers = 0u16;
    for assumption in &evidence.assumptions {
        registers |= 1 << kept_register_of(format, assumption)?;
    }
    Some(registers)
}

/// The block that ends in the indirect jump at `jump`, and the blocks
/// that enter it.
fn dispatch_and_entries(
    graph: &FunctionGraph,
    jump: u64,
) -> Option<(&crate::analysis::Block, Vec<&crate::analysis::Block>)> {
    let dispatch = graph.blocks.iter().find(|block| {
        block
            .instructions
            .last()
            .is_some_and(|last| last.address == jump && last.flow == "indirect_branch")
    })?;
    let entries: Vec<_> = graph
        .blocks
        .iter()
        .filter(|block| block.successors.contains(&dispatch.start))
        .collect();
    (!entries.is_empty()).then_some((dispatch, entries))
}

/// The direct calls (address, raw target) of the blocks from which control
/// can reach one of the dispatches that end at `jumps`: the only calls whose
/// effect can reach the facts their guards see. Sorted, each once; one walk
/// over the function for all its tables.
pub(super) fn calls_reaching(
    graph: &FunctionGraph,
    jumps: impl Iterator<Item = u64>,
) -> Vec<(u64, u64)> {
    let mut entries = Vec::new();
    for jump in jumps {
        if let Some((_, more)) = dispatch_and_entries(graph, jump) {
            entries.extend(more);
        }
    }
    if entries.is_empty() {
        return Vec::new();
    }
    let index: BTreeMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(position, block)| (block.start, position))
        .collect();
    let mut predecessors: Vec<Vec<usize>> = vec![Vec::new(); graph.blocks.len()];
    for (position, block) in graph.blocks.iter().enumerate() {
        for successor in &block.successors {
            if let Some(&to) = index.get(successor) {
                predecessors[to].push(position);
            }
        }
    }
    let mut seen = vec![false; graph.blocks.len()];
    let mut work: Vec<usize> = entries
        .iter()
        .filter_map(|block| index.get(&block.start).copied())
        .collect();
    let mut calls = Vec::new();
    while let Some(position) = work.pop() {
        if std::mem::replace(&mut seen[position], true) {
            continue;
        }
        for record in &graph.blocks[position].instructions {
            if record.flow == "call"
                && let Some(target) = crate::analysis::direct_record_target(
                    crate::analysis::InstructionSet::X86,
                    record,
                )
            {
                calls.push((record.address, target));
            }
        }
        work.extend(predecessors[position].iter().copied());
    }
    // Each block is walked once, so each call is listed once.
    calls.sort_unstable();
    calls
}

/// For each table, by the address of its jump with the registers it takes as
/// kept across calls (from [`kept_registers`]), whether those registers are
/// kept without that assumption when each direct call in `kept` keeps the
/// registers it names: the facts every guard sees for them are the ones the
/// convention gives, and none of them rests on a call that is not proved to
/// keep it. The facts are computed once for all the tables.
pub(super) fn proves_kept(
    format: &str,
    graph: &FunctionGraph,
    tables: &[(u64, u16, u64)],
    kept: FastHashMap<u64, super::CallPreservation>,
    guarded_entries: bool,
) -> Vec<super::TableBasis> {
    use super::TableBasis;
    if kept.is_empty() {
        return vec![TableBasis::Unknown; tables.len()];
    }
    let facts = |calls| {
        Facts::compute_with_policy(format, graph, true, false, PeSwitchProfile::Bounds, calls)
    };
    let assumed = facts(FastHashMap::default());
    let checked = facts(kept);
    // One result per dispatch, independent of the lifetime of the two states.
    tables
        .iter()
        .map(|&(jump, registers, table)| {
            let Some((_, entries)) = dispatch_and_entries(graph, jump) else {
                return TableBasis::Unknown;
            };
            if registers == 0 || (guarded_entries && !entries.iter().all(|entry| is_guard(entry))) {
                return TableBasis::Unknown;
            }
            entries_keep(format, &assumed, &checked, &entries, registers, table)
        })
        .collect()
}

/// Whether a block ends in a guard: a `cmp` and the conditional jump right
/// after it, the only entries `infer` reads facts at (a bridging `jmp` it
/// skips is none).
fn is_guard(block: &crate::analysis::Block) -> bool {
    let [.., compare, branch] = block.instructions.as_slice() else {
        return false;
    };
    branch.flow == "conditional_branch"
        && decode_any(compare).is_some_and(|instruction| {
            instruction.mnemonic() == iced_x86::Mnemonic::Cmp
                && instruction.next_ip() == branch.address
        })
}

fn entries_keep(
    format: &str,
    assumed: &Facts,
    proved: &Facts,
    entries: &[&crate::analysis::Block],
    registers: u16,
    table: u64,
) -> super::TableBasis {
    use super::TableBasis;
    let mut basis = TableBasis::Proven;
    for entry in entries {
        let Some(end) = entry.instructions.len().checked_sub(2) else {
            return TableBasis::Unknown;
        };
        let (Some(conventional), Some(shown)) = (
            assumed.at(format, entry, end),
            proved.at(format, entry, end),
        ) else {
            return TableBasis::Unknown;
        };
        for index in (0..conventional.len()).filter(|&i| registers & (1 << i) != 0) {
            let (under, without) = (conventional[index], shown[index]);
            // An import crossing a selector or an unrelated live address
            // says nothing about this base. A mixed path is still partial.
            if matches!(without, Fact::Address { address, imported: true, .. } if address == table)
            {
                return TableBasis::ImportAbi;
            }
            if under == Fact::Unknown
                || under.assume() != under
                || without.assume() != under
                || without == under
            {
                basis = TableBasis::Unknown;
            }
        }
    }
    basis
}

pub(super) fn replay_from_guard(graph: &FunctionGraph, table: &Dispatch) -> Option<()> {
    let primary = graph.blocks.iter().find(|block| {
        block
            .instructions
            .last()
            .is_some_and(|record| record.address == table.evidence.guard_address)
    })?;
    let [.., cmp, branch] = primary.instructions.as_slice() else {
        return None;
    };
    let compare = decode_any(cmp)?;
    let guard = decode_any(branch)?;
    let is_jae = matches!(guard.code(), Code::Jae_rel8_64 | Code::Jae_rel32_64);
    if compare.ip() != table.compare_address
        || compare.next_ip() != guard.ip()
        || !plain(cmp)
        || compare.mnemonic() != iced_x86::Mnemonic::Cmp
        || compare.op0_kind() != OpKind::Register
        || (!is_jae && !matches!(guard.code(), Code::Ja_rel8_64 | Code::Ja_rel32_64))
        || Some(guard.near_branch_target()) != table.evidence.default_address
    {
        return None;
    }
    let count = guarded_count_for(&compare, is_jae)?;
    if count as usize != table.evidence.entries.len() {
        return None;
    }
    let block = graph
        .blocks
        .iter()
        .find(|block| block.start == guard.next_ip())?;
    if block.instructions.len() > MAX_DISPATCH_INSTRUCTIONS {
        return None;
    }
    let register = compare.op0_register();
    if register_is_high_byte(register) {
        return None;
    }
    let index = gpr(register)?;
    let bits = (register.size() * 8) as u8;
    let mut registers = [Abstract::Unknown; 16];
    registers[index] = if bits == 64 {
        Abstract::Index
    } else {
        Abstract::Low(bits)
    };
    let EvaluatedDispatch {
        jump,
        table_address: address,
        row_bytes: width,
        signed,
        base,
        remap_address,
    } = evaluate_dispatch(
        block,
        &compare,
        Selector::Register { index, bits },
        count,
        registers,
        if table.evidence.index_remap.is_some() {
            PeSwitchProfile::Remapped
        } else {
            PeSwitchProfile::Original
        },
        false,
    )?;
    (jump.ip() == table.jump_address
        && address == table.evidence.table_address
        && remap_address
            == table
                .evidence
                .index_remap
                .as_ref()
                .map(|evidence| evidence.address)
        && table_encoding(width, signed, base, address) == table.evidence.encoding
        && base.filter(|base| *base != address) == table.evidence.target_base)
        .then_some(())
}

const REGISTER_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

fn register_is_high_byte(register: Register) -> bool {
    matches!(
        register,
        Register::AH | Register::BH | Register::CH | Register::DH
    )
}

/// Whether the record has no prefix other than REX, the operand-size prefix
/// of a 16-bit operation (66) or a CET notrack (3E): segment overrides and
/// address-size prefixes change addressing, and lock and repeat prefixes
/// change the operation.
fn plain(record: &InstructionRecord) -> bool {
    let Some((bytes, size)) = super::record_bytes(record) else {
        return false;
    };
    let bytes = &bytes[..size];
    let rest = bytes
        .strip_prefix(&[0x3e])
        .or_else(|| bytes.strip_prefix(&[0x66]))
        .unwrap_or(bytes);
    super::plain_prefixes(rest)
}

/// The table address and row size of a memory operand indexed by the
/// guarded selector: `[base + index*scale + disp]` with a constant base or
/// none. With `unoptimized`, also a row address formed in registers
/// ([`unoptimized_row_address`]).
fn row_address(
    instruction: &Instruction,
    registers: &[Abstract; 16],
    unoptimized: bool,
) -> Option<(u64, u8, Option<u64>)> {
    // A DS override (the CET notrack prefix) addresses the flat segment.
    if instruction.is_ip_rel_memory_operand()
        || !matches!(instruction.segment_prefix(), Register::None | Register::DS)
    {
        return None;
    }
    if unoptimized && let Some((address, scale)) = unoptimized_row_address(instruction, registers) {
        return Some((address, scale, None));
    }
    let index = gpr(instruction.memory_index())?;
    if instruction.memory_index().size() != 8 {
        return None;
    }
    let remap_address = match registers[index] {
        Abstract::Index => None,
        Abstract::RemappedIndex(address) => Some(address),
        _ => return None,
    };
    let base = match instruction.memory_base() {
        Register::None => 0,
        register => match registers[gpr(register)?] {
            Abstract::Constant(value) if register.size() == 8 => value,
            _ => return None,
        },
    };
    let displacement = instruction.memory_displacement64();
    let address = base.wrapping_add(displacement);
    let scale = instruction.memory_index_scale();
    Some((address, scale as u8, remap_address))
}

/// The row a memory operand addresses through a register that holds a row
/// address ([`Abstract::RowAddress`]): `[r + disp]`, or `[r + c*1 + disp]`
/// and `[c + r*1 + disp]` where `c` holds a constant. Only the unoptimized
/// forms make row addresses.
fn unoptimized_row_address(
    instruction: &Instruction,
    registers: &[Abstract; 16],
) -> Option<(u64, u8)> {
    let value = |register: Register| match register {
        Register::None => Some(Abstract::Constant(0)),
        register if register.size() == 8 => gpr(register).map(|index| registers[index]),
        _ => None,
    };
    if instruction.memory_index() != Register::None && instruction.memory_index_scale() != 1 {
        return None;
    }
    let (table, scale, offset) = match (
        value(instruction.memory_base())?,
        value(instruction.memory_index())?,
    ) {
        (Abstract::RowAddress { table, scale }, Abstract::Constant(offset))
        | (Abstract::Constant(offset), Abstract::RowAddress { table, scale }) => {
            (table, scale, offset)
        }
        _ => return None,
    };
    let address = table
        .wrapping_add(offset)
        .wrapping_add(instruction.memory_displacement64());
    Some((address, scale))
}

/// Apply one dispatch instruction to the abstract registers. `None` when
/// the instruction does something this recovery does not follow.
fn step(
    instruction: &Instruction,
    compare: &Instruction,
    selector: Selector,
    position: usize,
    count: u64,
    pe_profile: PeSwitchProfile,
    unoptimized: bool,
    registers: &mut [Abstract; 16],
) -> Option<()> {
    let destination = |instruction: &Instruction| {
        (instruction.op0_kind() == OpKind::Register)
            .then(|| gpr(instruction.op0_register()))
            .flatten()
    };
    // AH, BH, CH and DH are bits 15:8 of their register, not its low byte:
    // they never carry the low bits of a tracked value.
    let source = |registers: &[Abstract; 16]| {
        (instruction.op1_kind() == OpKind::Register
            && !register_is_high_byte(instruction.op1_register()))
        .then(|| gpr(instruction.op1_register()).map(|index| registers[index]))
        .flatten()
    };
    let reload = |bits: u32| {
        // The selector reloaded from the compared operand, before
        // anything else can write it.
        selector == Selector::Memory
            && position == 0
            && instruction.op1_kind() == OpKind::Memory
            && compare.op0_kind() == OpKind::Memory
            && instruction.memory_base() == compare.memory_base()
            && instruction.memory_index() == compare.memory_index()
            && instruction.memory_index_scale() == compare.memory_index_scale()
            && instruction.memory_displacement64() == compare.memory_displacement64()
            && instruction.segment_prefix() == compare.segment_prefix()
            && compare.memory_size().size() as u32 * 8 == bits
            && instruction
                .memory_base()
                .full_register()
                .ne(&instruction.op0_register().full_register())
    };
    let index_of = |value: Option<Abstract>, bits: u8| match value {
        Some(Abstract::Index) => true,
        Some(Abstract::Low(low)) => low == bits,
        _ => false,
    };
    let result = match instruction.code() {
        Code::Mov_r32_rm32 | Code::Mov_rm32_r32 if instruction.op1_kind() == OpKind::Register => {
            index_of(source(registers), 32).then_some(Abstract::Index)
        }
        Code::Mov_r32_rm32 if reload(32) => Some(Abstract::Index),
        Code::Movzx_r32_rm8 if instruction.op1_kind() == OpKind::Register => {
            index_of(source(registers), 8).then_some(Abstract::Index)
        }
        Code::Movzx_r32_rm8 if reload(8) => Some(Abstract::Index),
        Code::Movzx_r32_rm8
            if pe_profile >= PeSwitchProfile::Remapped
                && instruction.op1_kind() == OpKind::Memory =>
        {
            row_address(instruction, registers, false).and_then(|(address, scale, remap)| {
                (scale == 1 && remap.is_none()).then_some(Abstract::RemappedIndex(address))
            })
        }
        Code::Movzx_r32_rm16 if reload(16) => Some(Abstract::Index),
        Code::Movzx_r32_rm16 if instruction.op1_kind() == OpKind::Register => {
            index_of(source(registers), 16).then_some(Abstract::Index)
        }
        // A sign extension of a value the unsigned guard keeps below 2^31
        // is its zero extension.
        Code::Movsxd_r64_rm32 if instruction.op1_kind() == OpKind::Register => {
            (count <= 1 << 31 && index_of(source(registers), 32)).then_some(Abstract::Index)
        }
        Code::Movsx_r64_rm16 | Code::Movsx_r32_rm16
            if instruction.op1_kind() == OpKind::Register =>
        {
            (count <= 1 << 15 && index_of(source(registers), 16)).then_some(Abstract::Index)
        }
        Code::Movsx_r64_rm8 | Code::Movsx_r32_rm8 if instruction.op1_kind() == OpKind::Register => {
            (count <= 1 << 7 && index_of(source(registers), 8)).then_some(Abstract::Index)
        }
        // CDQE of a 32-bit row MOV read (zero-extended into RAX) is that
        // row sign-extended, as MOVSXD would have read it.
        Code::Cdqe
            if unoptimized
                && matches!(
                    registers[0],
                    Abstract::Row {
                        bytes: 4,
                        signed: false,
                        remap_address: None,
                        ..
                    }
                ) =>
        {
            let Abstract::Row { table, .. } = registers[0] else {
                return None;
            };
            Some(Abstract::Row {
                table,
                bytes: 4,
                signed: true,
                remap_address: None,
            })
        }
        Code::Cdqe => {
            (count <= 1 << 31 && index_of(Some(registers[0]), 32)).then_some(Abstract::Index)
        }
        Code::Mov_r64_rm64 | Code::Mov_rm64_r64 if instruction.op1_kind() == OpKind::Register => {
            source(registers).filter(|value| !matches!(value, Abstract::Unknown))
        }
        Code::Lea_r64_m if instruction.is_ip_rel_memory_operand() => {
            Some(Abstract::Constant(instruction.ip_rel_memory_address()))
        }
        Code::Lea_r64_m
            if !instruction.is_ip_rel_memory_operand()
                && instruction.memory_index() == Register::None
                && matches!(instruction.segment_prefix(), Register::None | Register::DS)
                && instruction.memory_base().size() == 8 =>
        {
            match gpr(instruction.memory_base()).map(|index| registers[index]) {
                Some(Abstract::Constant(base)) => Some(Abstract::Constant(
                    base.wrapping_add(instruction.memory_displacement64()),
                )),
                _ => None,
            }
        }
        // The guarded selector scaled to a row offset: `lea r, [idx*s]`
        // with no base and no displacement. The guard keeps the selector
        // below 512, so the product is exact.
        Code::Lea_r64_m
            if unoptimized
                && instruction.memory_base() == Register::None
                && instruction.memory_index().size() == 8
                && instruction.memory_displacement64() == 0
                && matches!(instruction.memory_index_scale(), 2 | 4 | 8) =>
        {
            matches!(registers[gpr(instruction.memory_index())?], Abstract::Index).then_some(
                Abstract::RowAddress {
                    table: 0,
                    scale: instruction.memory_index_scale() as u8,
                },
            )
        }
        // The same by a shift of 1 to 3 bits. A 32-bit shift of the
        // selector's low half is exact and zero-extends; a 64-bit shift
        // needs the whole register to be the selector.
        Code::Shl_rm64_imm8 | Code::Shl_rm32_imm8 | Code::Shl_rm64_1 | Code::Shl_rm32_1
            if unoptimized && instruction.op0_kind() == OpKind::Register =>
        {
            let shift = match instruction.code() {
                Code::Shl_rm64_1 | Code::Shl_rm32_1 => 1,
                _ => instruction.immediate8(),
            };
            let value = Some(registers[destination(instruction)?]);
            let selector = if instruction.op0_register().size() == 8 {
                value == Some(Abstract::Index)
            } else {
                index_of(value, 32)
            };
            (selector && (1..=3).contains(&shift)).then_some(Abstract::RowAddress {
                table: 0,
                scale: 1 << shift,
            })
        }
        // A table address added to a row offset.
        Code::Add_rm64_imm8 | Code::Add_rm64_imm32 | Code::Add_RAX_imm32
            if unoptimized && instruction.op0_kind() == OpKind::Register =>
        {
            match registers[destination(instruction)?] {
                Abstract::RowAddress { table, scale } => Some(Abstract::RowAddress {
                    table: table.wrapping_add(instruction.immediate(1)),
                    scale,
                }),
                _ => None,
            }
        }
        // A 64-bit selector reloaded from the compared operand.
        Code::Mov_r64_rm64 if unoptimized && reload(64) => Some(Abstract::Index),
        // A load of a table row. Any other load (a spill reloaded between
        // the guard and the jump, `mov r10, [rbp-0x60]`) is no row: it is
        // judged below like any other instruction, by what it writes.
        Code::Movsxd_r64_rm32 | Code::Mov_r32_rm32 | Code::Mov_r64_rm64
            if instruction.op1_kind() == OpKind::Memory =>
        {
            let bytes = if instruction.code() == Code::Mov_r64_rm64 {
                8
            } else {
                4
            };
            row_address(instruction, registers, unoptimized)
                .filter(|&(_, scale, remap)| {
                    scale == bytes && (remap.is_none() || instruction.code() == Code::Mov_r32_rm32)
                })
                .map(|(table, _, remap_address)| Abstract::Row {
                    table,
                    bytes,
                    signed: instruction.code() == Code::Movsxd_r64_rm32,
                    remap_address,
                })
        }
        Code::Add_r64_rm64 | Code::Add_rm64_r64 if instruction.op1_kind() == OpKind::Register => {
            let target = registers[destination(instruction)?];
            let other = source(registers)?;
            match (target, other) {
                (
                    Abstract::Row {
                        table,
                        bytes: 4,
                        signed,
                        remap_address,
                    },
                    Abstract::Constant(base),
                )
                | (
                    Abstract::Constant(base),
                    Abstract::Row {
                        table,
                        bytes: 4,
                        signed,
                        remap_address,
                    },
                ) => Some(Abstract::Target {
                    table,
                    base,
                    signed,
                    remap_address,
                }),
                (Abstract::RowAddress { table, scale }, Abstract::Constant(base))
                | (Abstract::Constant(base), Abstract::RowAddress { table, scale })
                    if unoptimized =>
                {
                    Some(Abstract::RowAddress {
                        table: table.wrapping_add(base),
                        scale,
                    })
                }
                _ => None,
            }
        }
        _ => None,
    };
    match result {
        // CDQE names RAX implicitly.
        Some(value) if instruction.code() == Code::Cdqe => registers[0] = value,
        Some(value) => registers[destination(instruction)?] = value,
        None => {
            // Anything else may run in the dispatch block as long as it
            // writes no register this recovery follows and no flags-only
            // trick changes the path: clear what it writes.
            let mut factory = InstructionInfoFactory::new();
            let info = factory.info(instruction);
            for used in info.used_registers() {
                if matches!(
                    used.access(),
                    OpAccess::Read | OpAccess::CondRead | OpAccess::None
                ) {
                    continue;
                }
                if let Some(index) = gpr(used.register()) {
                    if !matches!(registers[index], Abstract::Unknown) {
                        return None;
                    }
                }
            }
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence, Limits};

    fn record(address: u64, bytes: &[u8]) -> InstructionRecord {
        InstructionRecord {
            address,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::new(&bytes),
            text: String::new(),
            flow: "next".into(),
            successors: smallvec::SmallVec::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    /// `op r32/r64, ...` with register `n` as both operands: REX (with W for
    /// 64-bit), the opcode bytes and a register-direct ModRM (Intel SDM
    /// volume 2, sections 2.1.5 and 2.2.1).
    fn same_register(n: u8, wide: bool, opcode: &[u8]) -> Vec<u8> {
        let high = n >> 3;
        let mut bytes = vec![0x40 | (u8::from(wide) << 3) | (high << 2) | high];
        bytes.extend_from_slice(opcode);
        bytes.push(0xc0 | ((n & 7) << 3) | (n & 7));
        bytes
    }

    /// Across a call, System V AMD64 keeps RBX, RBP, RSP and R12 to R15
    /// (AMD64 psABI section 3.2.1, figure 3.4) and Microsoft x64 also RSI
    /// and RDI. Go's internal ABI (Go `abi-internal.md`, amd64 register
    /// table) keeps no general-purpose register a table base could live in,
    /// so a call the Go tables describe keeps nothing but RSP.
    #[test]
    fn only_a_compare_and_its_conditional_jump_is_a_guard() {
        let mut ja = record(0x1003, &[0x77, 0x10]);
        ja.flow = "conditional_branch".into();
        let mut bridge = record(0x1002, &[0xeb, 0x10]);
        bridge.flow = "branch".into();
        let block = |instructions| crate::analysis::Block {
            start: 0x1000,
            instructions,
            successors: smallvec::smallvec![],
        };
        // cmp ebx, 3; ja
        assert!(is_guard(&block(vec![
            record(0x1000, &[0x83, 0xfb, 0x03]),
            ja
        ])));
        // mov eax, ebx; jmp: a bridge `infer` skips, whose facts it never read.
        assert!(!is_guard(&block(vec![
            record(0x1000, &[0x89, 0xd8]),
            bridge
        ])));
    }

    #[test]
    fn calls_keep_only_what_their_convention_preserves() {
        let mut call = record(0x1000, &[0xe8, 0, 0, 0, 0]);
        call.flow = "call".into();
        let start = || {
            let mut state = [Fact::Unknown; 16];
            for (index, fact) in state.iter_mut().enumerate() {
                *fact = Fact::Address {
                    address: 0x5000 + index as u64,
                    imported: false,
                    assumed: false,
                };
            }
            state
        };
        let kept = |format: &str, call: &InstructionRecord| -> Vec<usize> {
            let mut state = start();
            transfer(format, call, &mut state, false, PeSwitchProfile::Original);
            (0..16)
                .filter(|&index| {
                    state[index]
                        == Fact::Address {
                            address: 0x5000 + index as u64,
                            imported: false,
                            assumed: true,
                        }
                })
                .collect()
        };
        assert_eq!(kept("elf", &call), [3, 4, 5, 12, 13, 14, 15]);
        assert_eq!(kept("pe", &call), [3, 4, 5, 6, 7, 12, 13, 14, 15]);
        call.go_call = Some(Box::new(crate::analysis::GoCallEvidence {
            layout: crate::go_pclntab::GoPclnLayout::Go120,
            caller_entry: 0x1000,
            caller_table_entry_file_offset: 0,
            callee: None,
            stack_callee: None,
            abi: None,
        }));
        assert_eq!(kept("elf", &call), [4]);
    }

    #[test]
    fn pe_selector_sign_extension_survives_only_a_preserving_path() {
        let save = record(0x1000, &[0x48, 0x63, 0xe8]); // movsxd rbp, eax
        let volatile = record(0x1003, &[0x48, 0x63, 0xc8]); // movsxd rcx, eax
        let mut call = record(0x1006, &[0xe8, 0, 0, 0, 0]);
        call.flow = "call".into();
        let clobber = record(0x100b, &[0x40, 0xb5, 1]); // mov bpl, 1
        let mut state = [Fact::Unknown; 16];
        transfer("pe", &save, &mut state, false, PeSwitchProfile::Original);
        assert_eq!(state[5], Fact::Unknown);
        transfer("pe", &save, &mut state, false, PeSwitchProfile::Reentry);
        transfer("pe", &volatile, &mut state, false, PeSwitchProfile::Reentry);
        assert_eq!(state[5], Fact::SignExtended32 { assumed: false });
        assert_eq!(state[1], Fact::SignExtended32 { assumed: false });
        transfer("pe", &call, &mut state, false, PeSwitchProfile::Reentry);
        assert_eq!(state[5], Fact::SignExtended32 { assumed: true });
        assert_eq!(state[1], Fact::Unknown);
        transfer("pe", &clobber, &mut state, false, PeSwitchProfile::Reentry);
        assert_eq!(state[5], Fact::Unknown);
    }

    #[test]
    fn verified_full_width_register_moves_keep_the_table_base() {
        let saved = record(0x1000, &[0x4d, 0x89, 0xe5]); // mov r13, r12
        let restored = record(0x1003, &[0x4d, 0x89, 0xec]); // mov r12, r13
        let truncated = record(0x1006, &[0x45, 0x89, 0xec]); // mov r12d, r13d
        let base = Fact::Address {
            address: 0x1_0000_4320,
            imported: false,
            assumed: true,
        };
        let mut state = [Fact::Unknown; 16];
        state[12] = base;
        transfer("elf", &saved, &mut state, false, PeSwitchProfile::Original);
        assert_eq!(state[13], Fact::Unknown);
        transfer("elf", &saved, &mut state, true, PeSwitchProfile::Original);
        assert_eq!(state[13], base);
        state[12] = Fact::Unknown;
        transfer(
            "elf",
            &restored,
            &mut state,
            true,
            PeSwitchProfile::Original,
        );
        assert_eq!(state[12], base);
        transfer(
            "elf",
            &truncated,
            &mut state,
            true,
            PeSwitchProfile::Original,
        );
        assert_eq!(
            state[12],
            Fact::Narrow {
                bits: 32,
                assumed: false
            }
        );
    }

    /// GNU tar 1.35 (`elf-x64-tar` at 0x4912e) reloads a spilled register
    /// between the guard and the jump: `lea rsi, [rip+0x14b33]`,
    /// `mov eax, r11d`, `mov r10, [rbp-0x60]`, `movsxd rax, [rsi+rax*4]`,
    /// `add rax, rsi`, `notrack jmp rax`. The reload is no table row and
    /// writes no register the recovery follows, so it is stepped over;
    /// the same load into a followed register still stops the recovery.
    #[test]
    fn a_reload_into_an_unfollowed_register_does_not_stop_the_dispatch() {
        let decode = |address: u64, bytes: &[u8]| {
            decode_any(&record(address, bytes)).expect("valid instruction")
        };
        // cmp r11d, 0xa (41 83 FB 0A)
        let compare = decode(0x49124, &[0x41, 0x83, 0xfb, 0x0a]);
        let selector = Selector::Register {
            index: 11,
            bits: 32,
        };
        let mut registers = [Abstract::Unknown; 16];
        registers[11] = Abstract::Index;
        let sequence: [(u64, &[u8]); 5] = [
            (0x4912e, &[0x48, 0x8d, 0x35, 0x33, 0x4b, 0x01, 0x00]), // lea rsi, [rip+0x14b33]
            (0x49135, &[0x44, 0x89, 0xd8]),                         // mov eax, r11d
            (0x49138, &[0x4c, 0x8b, 0x55, 0xa0]),                   // mov r10, [rbp-0x60]
            (0x4913c, &[0x48, 0x63, 0x04, 0x86]),                   // movsxd rax, [rsi+rax*4]
            (0x49140, &[0x48, 0x01, 0xf0]),                         // add rax, rsi
        ];
        for (position, (address, bytes)) in sequence.iter().enumerate() {
            let instruction = decode(*address, bytes);
            step(
                &instruction,
                &compare,
                selector,
                position,
                11,
                PeSwitchProfile::Original,
                false,
                &mut registers,
            )
            .unwrap_or_else(|| panic!("stopped at {address:#x}"));
        }
        // RIP-relative: 0x49135 + 0x14b33 = 0x5dc68, the table and the base.
        assert_eq!(
            registers[0],
            Abstract::Target {
                table: 0x5dc68,
                base: 0x5dc68,
                signed: true,
                remap_address: None,
            }
        );
        assert_eq!(registers[10], Abstract::Unknown);
        // mov rsi, [rbp-0x60] (48 8B 75 A0) would overwrite the table base.
        let mut followed = [Abstract::Unknown; 16];
        followed[6] = Abstract::Constant(0x5dc68);
        let clobber = decode(0x49138, &[0x48, 0x8b, 0x75, 0xa0]);
        assert!(
            step(
                &clobber,
                &compare,
                selector,
                0,
                11,
                PeSwitchProfile::Original,
                false,
                &mut followed
            )
            .is_none()
        );
    }

    /// The block of `(address, bytes)` records, the last an indirect jump.
    fn dispatch_block(records: &[(u64, &[u8])]) -> Block {
        let mut block = Block {
            start: records[0].0,
            instructions: records
                .iter()
                .map(|(address, bytes)| record(*address, bytes))
                .collect(),
            successors: Default::default(),
        };
        block.instructions.last_mut().unwrap().flow = "indirect_branch".into();
        block
    }

    /// GCC without optimization, as in libselinux 3.x
    /// (`selinux_get_callback`, DecBench O0): the guard compares the
    /// variable in memory, `cmp dword [rbp-0x14], 4` (83 7D EC 04), and the
    /// dispatch reads it again, scales it with `lea`, reads the row with
    /// `mov` and sign-extends it with `cdqe`. Only `unoptimized` follows it.
    #[test]
    fn unoptimized_gcc_rows_read_by_mov_and_cdqe_resolve_only_when_asked() {
        let compare = decode_any(&record(0xe034, &[0x83, 0x7d, 0xec, 0x04])).unwrap();
        let block = dispatch_block(&[
            (0xe03a, &[0x8b, 0x45, 0xec]),                   // mov eax, [rbp-0x14]
            (0xe03d, &[0x48, 0x8d, 0x14, 0x85, 0, 0, 0, 0]), // lea rdx, [rax*4+0]
            (0xe045, &[0x48, 0x8d, 0x05, 0x6c, 0xe5, 0x01, 0x00]), // lea rax, [rip+0x1e56c]
            (0xe04c, &[0x8b, 0x04, 0x02]),                   // mov eax, [rdx+rax*1]
            (0xe04f, &[0x48, 0x98]),                         // cdqe
            (0xe051, &[0x48, 0x8d, 0x15, 0x60, 0xe5, 0x01, 0x00]), // lea rdx, [rip+0x1e560]
            (0xe058, &[0x48, 0x01, 0xd0]),                   // add rax, rdx
            (0xe05b, &[0x3e, 0xff, 0xe0]),                   // notrack jmp rax
        ]);
        let evaluate = |unoptimized| {
            evaluate_dispatch(
                &block,
                &compare,
                Selector::Memory,
                5,
                [Abstract::Unknown; 16],
                PeSwitchProfile::Original,
                unoptimized,
            )
        };
        assert!(evaluate(false).is_none());
        let dispatch = evaluate(true).expect("the unoptimized sequence");
        // 0xe04c + 0x1e56c and 0xe058 + 0x1e560: the table is its own base.
        assert_eq!(dispatch.table_address, 0x2c5b8);
        assert_eq!(dispatch.base, Some(0x2c5b8));
        assert_eq!((dispatch.row_bytes, dispatch.signed), (4, true));
        assert_eq!(dispatch.jump.ip(), 0xe05b);

        // A guard on a register: the reload is not the selector.
        let register = decode_any(&record(0xe034, &[0x83, 0xf8, 0x04])).unwrap();
        assert!(
            evaluate_dispatch(
                &block,
                &register,
                Selector::Register { index: 0, bits: 32 },
                5,
                [Abstract::Unknown; 16],
                PeSwitchProfile::Original,
                true,
            )
            .is_none()
        );
    }

    /// GCC without optimization and without PIE, for a 64-bit selector:
    /// `cmp qword [rbp-8], 7` (48 83 7D F8 07), then `mov rax, [rbp-8]`,
    /// `shl rax, 3`, `add rax, 0x4020f8`, `mov rax, [rax]`: the row's
    /// address is formed in RAX.
    #[test]
    fn unoptimized_absolute_rows_addressed_in_one_register_resolve() {
        let compare = decode_any(&record(0x40120e, &[0x48, 0x83, 0x7d, 0xf8, 0x07])).unwrap();
        let block = dispatch_block(&[
            (0x401215, &[0x48, 0x8b, 0x45, 0xf8]), // mov rax, [rbp-8]
            (0x401219, &[0x48, 0xc1, 0xe0, 0x03]), // shl rax, 3
            (0x40121d, &[0x48, 0x05, 0xf8, 0x20, 0x40, 0x00]), // add rax, 0x4020f8
            (0x401223, &[0x48, 0x8b, 0x00]),       // mov rax, [rax]
            (0x401226, &[0x3e, 0xff, 0xe0]),       // notrack jmp rax
        ]);
        let evaluate = |block: &Block, unoptimized| {
            evaluate_dispatch(
                block,
                &compare,
                Selector::Memory,
                8,
                [Abstract::Unknown; 16],
                PeSwitchProfile::Original,
                unoptimized,
            )
        };
        assert!(evaluate(&block, false).is_none());
        let dispatch = evaluate(&block, true).expect("the unoptimized sequence");
        assert_eq!(dispatch.table_address, 0x4020f8);
        assert_eq!((dispatch.row_bytes, dispatch.base), (8, None));
        // A shift by 4 scales past the row: not a row address.
        let mut wide = block.clone();
        wide.instructions[1] = record(0x401219, &[0x48, 0xc1, 0xe0, 0x04]);
        assert!(evaluate(&wide, true).is_none());
        // The reload must read what the guard compared: another slot is
        // not the selector.
        let mut other = block;
        other.instructions[0] = record(0x401215, &[0x48, 0x8b, 0x45, 0xf0]);
        assert!(evaluate(&other, true).is_none());
    }

    /// Clang 18 without optimization guards with `sub` and reads the
    /// selector back from a frame slot stored in the guard's block.
    #[test]
    fn clang_spilled_selectors_are_proved_from_the_guard_block() {
        // sw(int): mov eax, [rbp-4]; mov [rbp-0x10], rax; then sub rax, 6.
        let whole = [
            record(0x116b, &[0x8b, 0x45, 0xfc]),
            record(0x116e, &[0x48, 0x89, 0x45, 0xf0]),
        ];
        let store = spilled_selector(&whole, Register::RAX).expect("the stored selector");
        assert_eq!(store.ip(), 0x116e);
        // Stored whole, tested at 32 bits: the 32-bit load zero-extended it.
        assert!(spilled_selector(&whole, Register::EAX).is_some());
        // Another register stored: not the tested one.
        assert!(spilled_selector(&whole, Register::RCX).is_none());
        // sw(int x - 10): mov eax, [rbp-8]; add eax, -10; mov ecx, eax;
        // mov [rbp-0x10], rcx; then sub eax, 7.
        let copied = [
            record(0x120b, &[0x8b, 0x45, 0xf8]),
            record(0x120e, &[0x83, 0xc0, 0xf6]),
            record(0x1211, &[0x89, 0xc1]),
            record(0x1213, &[0x48, 0x89, 0x4d, 0xf0]),
        ];
        assert_eq!(
            spilled_selector(&copied, Register::EAX).map(|store| store.ip()),
            Some(0x1213)
        );
        // EAX changed after the copy: the slot holds an older value.
        let mut changed = copied.to_vec();
        changed.push(record(0x1217, &[0x83, 0xc0, 0x01])); // add eax, 1
        assert!(spilled_selector(&changed, Register::EAX).is_none());
        // A store after the spill may overwrite the slot.
        let mut stored = copied.to_vec();
        stored.push(record(0x1217, &[0x89, 0x45, 0xf8])); // mov [rbp-8], eax
        assert!(spilled_selector(&stored, Register::EAX).is_none());
        // RCX copied from EDX: not the selector.
        let mut other = copied.to_vec();
        other[2] = record(0x1211, &[0x89, 0xd1]); // mov ecx, edx
        assert!(spilled_selector(&other, Register::EAX).is_none());
        // The dispatch then reads the slot the store wrote.
        let store = spilled_selector(&copied, Register::EAX).unwrap();
        let block = dispatch_block(&[
            (0x1220, &[0x48, 0x8b, 0x45, 0xf0]), // mov rax, [rbp-0x10]
            (0x1224, &[0x48, 0x8d, 0x0d, 0xf1, 0x0d, 0x00, 0x00]), // lea rcx, [rip+0xdf1]
            (0x122b, &[0x48, 0x63, 0x04, 0x81]), // movsxd rax, [rcx+rax*4]
            (0x122f, &[0x48, 0x01, 0xc8]),       // add rax, rcx
            (0x1232, &[0xff, 0xe0]),             // jmp rax
        ]);
        let dispatch = evaluate_dispatch(
            &block,
            &store,
            Selector::Memory,
            8,
            [Abstract::Unknown; 16],
            PeSwitchProfile::Original,
            true,
        )
        .expect("the reloaded selector indexes the table");
        assert_eq!(dispatch.table_address, 0x201c);
    }

    #[test]
    fn pe_bounds_accept_architectural_nop_padding_without_accepting_prefixed_writes() {
        let compare = decode_any(&record(0x1000, &[0x41, 0x83, 0xf8, 0x0f])).unwrap();
        let nop = [0x66, 0x66, 0x66, 0x66, 0xf, 0x1f, 0x84, 0, 0, 0, 0, 0];
        let mut block = Block {
            start: 0x1008,
            instructions: vec![
                record(0x1008, &nop),
                record(0x1014, &[0x47, 0x8b, 0x8c, 0x82, 0x90, 0xfb, 0x14, 0]),
                record(0x101c, &[0x4d, 0x03, 0xca]),
                record(0x101f, &[0x41, 0xff, 0xe1]),
            ],
            successors: smallvec::smallvec![],
        };
        block.instructions.last_mut().unwrap().flow = "indirect_branch".into();
        let selector = Selector::Register { index: 8, bits: 32 };
        let mut registers = [Abstract::Unknown; 16];
        registers[8] = Abstract::Index;
        registers[10] = Abstract::Constant(0x180000000);
        let evaluate = |block: &Block, profile| {
            evaluate_dispatch(block, &compare, selector, 16, registers, profile, false)
        };
        assert!(evaluate(&block, PeSwitchProfile::Remapped).is_none());
        let dispatch = evaluate(&block, PeSwitchProfile::Bounds).unwrap();
        assert_eq!(dispatch.table_address, 0x18014fb90);
        assert_eq!(dispatch.base, Some(0x180000000));
        assert_eq!(dispatch.jump.ip(), 0x101f);

        let write = [
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x31, 0xc0,
        ];
        block.instructions[0] = record(0x1008, &write);
        assert!(evaluate(&block, PeSwitchProfile::Bounds).is_none());
    }

    #[test]
    fn pe_bounds_track_full_width_sign_extensions_from_a_byte_or_word() {
        for opcode in [0xbe, 0xbf] {
            let movsx = record(0x1000, &[0x49, 0x0f, opcode, 0xc0]);
            let mut state = [Fact::Unknown; 16];
            transfer("pe", &movsx, &mut state, false, PeSwitchProfile::Remapped);
            assert_eq!(state[0], Fact::Unknown);
            transfer("pe", &movsx, &mut state, false, PeSwitchProfile::Bounds);
            assert_eq!(state[0], Fact::SignExtended32 { assumed: false });
        }
    }

    /// A data-flow solution is sound when no block's entry state claims
    /// more than what some predecessor's exit state supplies: for every
    /// edge, meeting the entry with the predecessor's exit leaves it as it
    /// is.
    #[test]
    fn facts_stay_a_sound_solution_when_a_block_hits_the_visit_bound() {
        // Every register but RSP and RBP starts zero-extended from a byte
        // (MOVZX r32, r8: 0F B6). The loop head at 0x2000 is entered back
        // from 42 blocks, each weakening one register once: MOVZX r32, r16
        // (0F B7) to 16 bits, MOV r/m32, r32 (89) to 32 bits, MOV r/m64,
        // r64 (REX.W 89) to nothing known. The head's entry state can
        // weaken 42 times, far past the per-block visit bound.
        let registers: Vec<u8> = (0..16).filter(|n| !matches!(n, 4 | 5)).collect();
        let mut instructions = Vec::new();
        let mut address = 0x1000;
        for &n in &registers {
            let bytes = same_register(n, false, &[0x0f, 0xb6]);
            instructions.push(record(address, &bytes));
            address += bytes.len() as u64;
        }
        let mut blocks = vec![Block {
            start: 0x1000,
            instructions,
            successors: smallvec::smallvec![0x2000],
        }];
        let mut weakening = Vec::new();
        for &n in &registers {
            // Listed strongest last: the work list visits the successors
            // of the head in reverse, so each register weakens in three
            // steps rather than at once.
            weakening.push(same_register(n, true, &[0x89]));
            weakening.push(same_register(n, false, &[0x89]));
            weakening.push(same_register(n, false, &[0x0f, 0xb7]));
        }
        let starts: Vec<u64> = (0..weakening.len() as u64)
            .map(|k| 0x3000 + k * 0x10)
            .collect();
        blocks.push(Block {
            start: 0x2000,
            instructions: vec![record(0x2000, &[0x90])],
            successors: starts.clone().into(),
        });
        for (start, bytes) in starts.iter().zip(&weakening) {
            blocks.push(Block {
                start: *start,
                instructions: vec![record(*start, bytes)],
                successors: smallvec::smallvec![0x2000],
            });
        }
        let graph = FunctionGraph {
            schema_version: 2,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 4096,
                max_blocks: 256,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 0,
            blocks,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let facts = Facts::compute_for("elf", &graph, false, PeSwitchProfile::Original);
        for block in &graph.blocks {
            let exit = facts
                .at("elf", block, block.instructions.len())
                .expect("every block is reached");
            for successor in &block.successors {
                let entry = facts.entry_at(*successor).expect("a successor is reached");
                for (register, (claimed, supplied)) in entry.iter().zip(exit).enumerate() {
                    assert_eq!(
                        claimed.meet(supplied),
                        *claimed,
                        "{:#x} -> {successor:#x}: {} is {claimed:?} at entry but {supplied:?} on the edge",
                        block.start,
                        REGISTER_NAMES[register]
                    );
                }
            }
        }
        // Every weakening reaches the head, so nothing is known there.
        for &n in &registers {
            assert_eq!(
                facts.entry_at(0x2000).expect("the head is reached")[usize::from(n)],
                Fact::Unknown
            );
        }
    }

    #[test]
    fn loop_carried_pic_base_with_mov_and_lea_offset_survives_loop() {
        // 0x1000: 4c 8d 25 f9 2f 00 00   lea r12, [rip + 0x2ff9] -> 0x4000
        // 0x2000: 4d 89 e5               mov r13, r12
        // 0x2003: 49 8d 55 20            lea rdx, [r13 + 0x20]   -> 0x4020
        // 0x2007: 90                     nop (loops back to 0x2000)
        let graph = FunctionGraph {
            schema_version: 2,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: 4,
            blocks: vec![
                Block {
                    start: 0x1000,
                    instructions: vec![record(0x1000, &[0x4c, 0x8d, 0x25, 0xf9, 0x2f, 0x00, 0x00])],
                    successors: smallvec::smallvec![0x2000],
                },
                Block {
                    start: 0x2000,
                    instructions: vec![
                        record(0x2000, &[0x4d, 0x89, 0xe5]),
                        record(0x2003, &[0x49, 0x8d, 0x55, 0x20]),
                        record(0x2007, &[0x90]),
                    ],
                    successors: smallvec::smallvec![0x2000],
                },
            ],
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        let facts = Facts::compute_for("elf", &graph, true, PeSwitchProfile::Original);
        let at_end = facts.at("elf", &graph.blocks[1], 3).expect("loop state");
        assert_eq!(
            at_end[12],
            Fact::Address {
                address: 0x4000,
                imported: false,
                assumed: false
            }
        );
        assert_eq!(
            at_end[13],
            Fact::Address {
                address: 0x4000,
                imported: false,
                assumed: false
            }
        );
        assert_eq!(
            at_end[2],
            Fact::Address {
                address: 0x4020,
                imported: false,
                assumed: false
            }
        );
    }

    fn elf_with_code_and_rodata(code: &[u8], rodata: &[u8]) -> Image {
        // Two PT_LOAD segments: RX at 0x1000 (file off 0x1000), R at 0x4000 (file off 0x2000).
        let mut bytes = vec![0_u8; 0x3000];
        let put = |buf: &mut [u8], at: usize, src: &[u8]| {
            buf[at..at + src.len()].copy_from_slice(src);
        };
        put(&mut bytes, 0, b"\x7fELF\x02\x01\x01");
        put(&mut bytes, 16, &2_u16.to_le_bytes()); // ET_EXEC
        put(&mut bytes, 18, &62_u16.to_le_bytes()); // EM_X86_64
        put(&mut bytes, 20, &1_u32.to_le_bytes());
        put(&mut bytes, 24, &0x1000_u64.to_le_bytes());
        put(&mut bytes, 32, &64_u64.to_le_bytes());
        put(&mut bytes, 52, &64_u16.to_le_bytes());
        put(&mut bytes, 54, &56_u16.to_le_bytes());
        put(&mut bytes, 56, &2_u16.to_le_bytes());
        for (idx, (flags, foff, vaddr, sz)) in [
            (5_u32, 0x1000_u64, 0x1000_u64, 0x1000_u64),
            (4_u32, 0x2000_u64, 0x4000_u64, 0x1000_u64),
        ]
        .into_iter()
        .enumerate()
        {
            let at = 64 + idx * 56;
            put(&mut bytes, at, &1_u32.to_le_bytes());
            put(&mut bytes, at + 4, &flags.to_le_bytes());
            for (field, val) in [foff, vaddr, vaddr, sz, sz, 0x1000].into_iter().enumerate() {
                put(&mut bytes, at + 8 + field * 8, &val.to_le_bytes());
            }
        }
        put(&mut bytes, 0x1000, code);
        put(&mut bytes, 0x2000, rodata);
        let path = std::env::temp_dir().join(format!(
            "zword-jt-general-{}-{}.elf",
            std::process::id(),
            code.len()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let image = Image::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        image
    }

    #[test]
    fn multi_predecessor_guards_and_jbe_primary_recover_standard_elf_switches() {
        // Four-entry RIP-relative i32 jump table at 0x4000 targeting 0x1080..0x1083 (ret).
        let mut rodata = Vec::new();
        for target in [0x1080_i64, 0x1081, 0x1082, 0x1083] {
            let rel = (target - 0x4000_i64) as i32;
            rodata.extend_from_slice(&rel.to_le_bytes());
        }
        // Build code at 0x1000:
        let mut code = vec![0x90_u8; 0x90];
        // Exact offsets:
        // 0x1000 (7): lea r12, [rip+0x2ff9] (address 0x4000)
        // 0x1007 (2): test edi, edi
        // 0x1009 (2): je 0x1014 (disp = 0x1014 - 0x100b = 9)
        // 0x100b (2): mov eax, esi
        // 0x100d (3): cmp eax, 3
        // 0x1010 (2): jbe 0x1028 (disp = 0x1028 - 0x1012 = 0x16)
        // 0x1012 (2): jmp 0x1080 (disp = 0x1080 - 0x1014 = 0x6c)
        // 0x1014 (2): test edx, edx
        // 0x1016 (2): je 0x1021 (disp = 0x1021 - 0x1018 = 9)
        // 0x1018 (2): mov eax, ecx
        // 0x101a (3): cmp eax, 2
        // 0x101d (2): jbe 0x1028 (disp = 0x1028 - 0x101f = 9)
        // 0x101f (2): jmp 0x1080 (disp = 0x1080 - 0x1021 = 0x5f)
        // 0x1021 (2): mov eax, edi
        // 0x1023 (3): cmp eax, 3
        // 0x1026 (2): ja 0x1080 (disp = 0x1080 - 0x1028 = 0x58)
        // 0x1028 (3): 4c 89 e2       mov rdx, r12 (copied PIC base)
        // 0x102b (4): 48 63 04 82    movsxd rax, [rdx + rax*4]
        // 0x102f (3): 48 01 d0       add rax, rdx
        // 0x1032 (2): ff e0          jmp rax
        let multi_code: &[u8] = &[
            0x4c, 0x8d, 0x25, 0xf9, 0x2f, 0x00, 0x00, // 0x1000
            0x85, 0xff, // 0x1007
            0x74, 0x09, // 0x1009 to 0x1014
            0x89, 0xf0, // 0x100b
            0x83, 0xf8, 0x03, // 0x100d
            0x76, 0x16, // 0x1010 to 0x1028
            0xeb, 0x6c, // 0x1012 to 0x1080
            0x85, 0xd2, // 0x1014
            0x74, 0x09, // 0x1016 to 0x1021
            0x89, 0xc8, // 0x1018
            0x83, 0xf8, 0x02, // 0x101a
            0x76, 0x09, // 0x101d to 0x1028
            0xeb, 0x5f, // 0x101f to 0x1080
            0x89, 0xf8, // 0x1021
            0x83, 0xf8, 0x03, // 0x1023
            0x77, 0x58, // 0x1026 to 0x1080
            0x4c, 0x89, 0xe2, // 0x1028: mov rdx, r12
            0x48, 0x63, 0x04, 0x82, // 0x102b: movsxd rax, [rdx + rax*4]
            0x48, 0x01, 0xd0, // 0x102f: add rax, rdx
            0xff, 0xe0, // 0x1032: jmp rax
        ];
        code[..multi_code.len()].copy_from_slice(multi_code);
        code[0x80..0x84].copy_from_slice(&[0xc3, 0xc3, 0xc3, 0xc3]);
        let limits = Limits {
            max_instructions: 4096,
            max_blocks: 256,
        };
        let image = elf_with_code_and_rodata(&code, &rodata);
        let graph = crate::analysis::analyze_function(&image, 0x1000, limits)
            .expect("multi-predecessor switch analyzes");
        assert_eq!(graph.status, AnalysisStatus::Complete);
        let jt = graph
            .blocks
            .iter()
            .filter_map(|b| b.instructions.last())
            .find_map(|i| i.jump_table.as_ref())
            .expect("jump table recovered across 3 guarded predecessors + copied PIC base");
        assert_eq!(jt.entries.len(), 4);
        assert_eq!(jt.guard_address, 0x1026);
        assert_eq!(jt.alternate_guard_address, Some(0x1010));
        assert_eq!(jt.extra_guard_addresses, vec![0x101d]);

        // Case B: out-of-bounds alternate guard (cmp eax, 4 > primary 3) must be rejected.
        let mut bad_code = code.clone();
        bad_code[0x1c] = 0x04; // cmp eax, 4 at 0x101a
        let bad_image = elf_with_code_and_rodata(&bad_code, &rodata);
        let bad_graph = crate::analysis::analyze_function(&bad_image, 0x1000, limits)
            .expect("analyzes partial");
        assert!(
            bad_graph
                .blocks
                .iter()
                .filter_map(|b| b.instructions.last())
                .all(|i| i.jump_table.is_none()),
            "out-of-bounds alternate guard must not recover table"
        );

        // Case C: primary JBE guard jumping to dispatch (fallthrough is default).
        // 0x1000 (7): lea r12, [rip+0x2ff9] (address 0x4000)
        // 0x1007 (2): mov eax, edi
        // 0x1009 (3): cmp eax, 3
        // 0x100c (2): jbe 0x1010 (disp = 2)
        // 0x100e (2): jmp 0x1080 (disp = 0x70)
        // 0x1010 (3): mov rdx, r12
        // 0x1013 (4): movsxd rax, [rdx + rax*4]
        // 0x1017 (3): add rax, rdx
        // 0x101a (2): jmp rax
        let mut jbe_code = vec![0x90_u8; 0x90];
        let jbe_prog: &[u8] = &[
            0x4c, 0x8d, 0x25, 0xf9, 0x2f, 0x00, 0x00, // 0x1000
            0x89, 0xf8, // 0x1007
            0x83, 0xf8, 0x03, // 0x1009
            0x76, 0x02, // 0x100c to 0x1010
            0xeb, 0x70, // 0x100e to 0x1080
            0x4c, 0x89, 0xe2, // 0x1010
            0x48, 0x63, 0x04, 0x82, // 0x1013
            0x48, 0x01, 0xd0, // 0x1017
            0xff, 0xe0, // 0x101a
        ];
        jbe_code[..jbe_prog.len()].copy_from_slice(jbe_prog);
        jbe_code[0x80..0x84].copy_from_slice(&[0xc3, 0xc3, 0xc3, 0xc3]);
        let jbe_image = elf_with_code_and_rodata(&jbe_code, &rodata);
        let jbe_graph = crate::analysis::analyze_function(&jbe_image, 0x1000, limits)
            .expect("jbe primary switch analyzes");
        assert_eq!(jbe_graph.status, AnalysisStatus::Complete);
        let jbe_jt = jbe_graph
            .blocks
            .iter()
            .filter_map(|b| b.instructions.last())
            .find_map(|i| i.jump_table.as_ref())
            .expect("jbe primary jump table recovered");
        assert_eq!(jbe_jt.entries.len(), 4);
        assert_eq!(jbe_jt.guard_address, 0x100c);

        // Case D: JAE guard (`cmp eax, 4; jae 0x1080`) admits 0..4 (4 entries).
        let mut jae_code = vec![0x90_u8; 0x90];
        let jae_prog: &[u8] = &[
            0x4c, 0x8d, 0x25, 0xf9, 0x2f, 0x00,
            0x00, // 0x1000: lea r12, [rip+0x2ff9] (0x4000)
            0x89, 0xf8, // 0x1007: mov eax, edi
            0x83, 0xf8, 0x04, // 0x1009: cmp eax, 4
            0x73, 0x72, // 0x100c: jae 0x1080
            0x4c, 0x89, 0xe2, // 0x100e: mov rdx, r12
            0x48, 0x63, 0x04, 0x82, // 0x1011: movsxd rax, [rdx + rax*4]
            0x48, 0x01, 0xd0, // 0x1015: add rax, rdx
            0xff, 0xe0, // 0x1018: jmp rax
        ];
        jae_code[..jae_prog.len()].copy_from_slice(jae_prog);
        jae_code[0x80..0x84].copy_from_slice(&[0xc3, 0xc3, 0xc3, 0xc3]);
        let jae_image = elf_with_code_and_rodata(&jae_code, &rodata);
        let jae_graph = crate::analysis::analyze_function(&jae_image, 0x1000, limits)
            .expect("jae switch analyzes");
        assert_eq!(jae_graph.status, AnalysisStatus::Complete);
        let jae_jt = jae_graph
            .blocks
            .iter()
            .filter_map(|b| b.instructions.last())
            .find_map(|i| i.jump_table.as_ref())
            .expect("jae jump table recovered");
        assert_eq!(jae_jt.entries.len(), 4);
        assert_eq!(jae_jt.guard_address, 0x100c);

        // Case E: JB guard (`cmp eax, 4; jb 0x1010`) admits 0..4 (4 entries).
        let mut jb_code = jbe_code.clone();
        jb_code[0x0b] = 0x04; // cmp eax, 4
        jb_code[0x0c] = 0x72; // jb 0x1010
        let jb_image = elf_with_code_and_rodata(&jb_code, &rodata);
        let jb_graph = crate::analysis::analyze_function(&jb_image, 0x1000, limits)
            .expect("jb switch analyzes");
        assert_eq!(jb_graph.status, AnalysisStatus::Complete);
        let jb_jt = jb_graph
            .blocks
            .iter()
            .filter_map(|b| b.instructions.last())
            .find_map(|i| i.jump_table.as_ref())
            .expect("jb jump table recovered");
        assert_eq!(jb_jt.entries.len(), 4);
        assert_eq!(jb_jt.guard_address, 0x100c);
    }
}
