//! How many stack words a call of a DOS program passes, where the code says
//! it.
//!
//! DOS code follows no one convention, so nothing is assumed of a call whose
//! code says nothing. Two things do: the function called takes the words off
//! the stack itself (`ret N` in it, which the analysis notes at the call), as
//! Pascal and Watcom code does, or the caller takes them off where the call
//! comes back, as C code does. Watcom code passes registers beside the words,
//! so a count by the function called may not be all of the arguments.
//!
//! `add sp, N` also releases room the function made for locals. So the words
//! the caller takes off are arguments only where pushes wrote them. `pop cx`
//! also fetches a saved value back, so a run of them counts nothing where
//! the code behind it shows that, or is not followed to its end.
//!
//! The code behind a call is read for at most [`MAX_STEPS`] instructions;
//! where that does not settle it, the pops count nothing.

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{Code, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, Register};
use serde::{Deserialize, Serialize};

use crate::analysis::{Block, FunctionGraph, InstructionRecord};

/// The most bytes a caller's `add sp` is read as removing arguments.
const MAX_CLEANUP: u16 = 128;

/// The most instructions read behind one call, over all paths. Calls share
/// tails, so without it a file costs their product.
const MAX_STEPS: usize = 128;

/// What says how many words a call passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Evidence {
    /// The function called takes them. It may take arguments in registers as
    /// well. The `pop cx` where the call comes back are `behind` in number;
    /// they give back saved values or contradict the count.
    CalleeTakes { behind: u16 },
    /// The caller, by `add sp`: the C convention, under which the words are
    /// all of the arguments.
    CallerAdds,
    /// The same by `pop cx`, which also gives back a CX the function saved
    /// around the call.
    CallerPops,
}

/// The stack words a call passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Passed {
    pub(crate) words: u16,
    /// Bytes between the stack pointer at the call and the first word: a far
    /// function called by `push cs` and a near call has that CS in between.
    pub(crate) base: u8,
    pub(crate) evidence: Evidence,
}

/// The calls of a function whose code counts the words they pass.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Counted {
    /// By the address of the call.
    pub(crate) calls: BTreeMap<u64, Passed>,
    /// The pushes of the function by their address, each with whether it
    /// pushes CX. Empty without a call above.
    pub(crate) pushes: BTreeMap<u64, bool>,
}

impl Counted {
    pub(crate) fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }
}

/// An instruction by its block and its place there.
type At = (usize, usize);

/// What the caller takes off the stack where a call comes back.
enum Cleanup {
    Adds(u16),
    Pops(u16),
}

/// The calls of the DOS program's function `graph` whose code counts the
/// words they pass.
pub(crate) fn counted(graph: &FunctionGraph) -> Counted {
    let code = Code16::new(graph);
    let mut counted = Counted::default();
    for (block, instructions) in graph.blocks.iter().map(|b| &b.instructions).enumerate() {
        for (index, record) in instructions.iter().enumerate() {
            if let Some(passed) = code.passed((block, index), record) {
                counted.calls.insert(record.address, passed);
            }
        }
    }
    if !counted.is_empty() {
        counted.pushes = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|record| {
                let instruction = decode(record)?;
                (instruction.mnemonic() == Mnemonic::Push)
                    .then(|| (record.address, instruction.op0_register() == Register::CX))
            })
            .collect();
    }
    counted
}

struct Code16<'a> {
    blocks: &'a [Block],
    /// The blocks each block goes on in; `None` where one of them is not
    /// read with the function.
    successors: Vec<Option<Vec<usize>>>,
    /// The addresses behind each `push cs`.
    behind_push_cs: BTreeSet<u64>,
}

impl<'a> Code16<'a> {
    fn new(graph: &'a FunctionGraph) -> Self {
        let starts: BTreeMap<u64, usize> = graph
            .blocks
            .iter()
            .enumerate()
            .map(|(index, block)| (block.start, index))
            .collect();
        let successors = graph
            .blocks
            .iter()
            .map(|block| {
                block
                    .successors
                    .iter()
                    .map(|next| {
                        let &index = starts.get(next)?;
                        (!graph.blocks[index].instructions.is_empty()).then_some(index)
                    })
                    .collect()
            })
            .collect();
        let behind_push_cs = graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|record| {
                decode(record).is_some_and(|instruction| crate::mz::pushes_cs(&instruction))
            })
            .filter_map(|record| record.address.checked_add(u64::from(record.size)))
            .collect();
        Self {
            blocks: &graph.blocks,
            successors,
            behind_push_cs,
        }
    }

    /// The instructions that may run right after that at `at`, whatever
    /// else leads to them; `None` where that is not known.
    fn follow(&self, (block, index): At) -> Option<Vec<At>> {
        if index + 1 < self.blocks[block].instructions.len() {
            return Some(vec![(block, index + 1)]);
        }
        let next = self.successors[block].as_ref()?;
        (!next.is_empty()).then(|| next.iter().map(|&block| (block, 0)).collect())
    }

    /// The next instruction behind `at` that is no `jmp`: compilers merge
    /// tails, so the code behind a call may go on elsewhere. Takes one of
    /// `steps` for each instruction passed.
    fn after(&self, mut at: At, steps: &mut usize) -> Option<At> {
        loop {
            *steps = steps.checked_sub(1)?;
            let &[next] = self.follow(at)?.as_slice() else {
                return None;
            };
            at = next;
            if self.instruction(at)?.mnemonic() != Mnemonic::Jmp {
                return Some(at);
            }
        }
    }

    fn instruction(&self, (block, index): At) -> Option<Instruction> {
        decode(&self.blocks[block].instructions[index])
    }

    fn passed(&self, at: At, record: &InstructionRecord) -> Option<Passed> {
        let instruction = decode(record)?;
        if instruction.mnemonic() != Mnemonic::Call {
            return None;
        }
        // A call of the next instruction only reads its address.
        if crate::mz::pushes_own_address(record.address, &instruction) {
            return None;
        }
        let note = record
            .pe_import
            .as_ref()
            .and_then(|note| note.dos_program());
        if note.is_some_and(|note| note.reason.is_some()) {
            return None;
        }
        let facts = note.map(|note| note.facts).unwrap_or_default();
        let base: u8 = if facts.near_to_far { 2 } else { 0 };
        // The bytes of arguments the function called takes off the stack.
        let taken = facts.call.map(|change| i32::from(change) - i32::from(base));
        let (words, evidence) = match taken {
            Some(taken) if taken > 0 && taken % 2 == 0 => {
                // An `add sp` as well is of something else, or the count is.
                let behind = match self.cleanup(at) {
                    Some(Cleanup::Adds(_)) => return None,
                    Some(Cleanup::Pops(pops)) => pops,
                    None => 0,
                };
                (
                    u16::try_from(taken / 2).ok()?,
                    Evidence::CalleeTakes { behind },
                )
            }
            None | Some(0) => {
                let near = matches!(instruction.code(), Code::Call_rel16 | Code::Call_rm16);
                if facts.call.is_none() && near && self.behind_push_cs.contains(&record.address) {
                    return None;
                }
                match self.cleanup(at)? {
                    Cleanup::Adds(words) => (words, Evidence::CallerAdds),
                    Cleanup::Pops(words) => (words, Evidence::CallerPops),
                }
            }
            _ => return None,
        };
        Some(Passed {
            words,
            base,
            evidence,
        })
    }

    /// The words the caller takes off the stack where the call at `at` comes
    /// back.
    fn cleanup(&self, at: At) -> Option<Cleanup> {
        let mut steps = MAX_STEPS;
        let mut next = self.after(at, &mut steps)?;
        if let Some(bytes) = added_to_sp(&self.instruction(next)?) {
            return ((2..=MAX_CLEANUP).contains(&bytes) && bytes % 2 == 0)
                .then_some(Cleanup::Adds(bytes / 2));
        }
        let mut pops = 0;
        let behind = loop {
            let instruction = self.instruction(next)?;
            if !pops_cx(&instruction) {
                break instruction;
            }
            pops += 1;
            // More of them may follow where the code is not followed.
            next = self.after(next, &mut steps)?;
        };
        // A pop into another register that holds values: some of the run
        // fetched saved values as well.
        let fetches = behind.mnemonic() == Mnemonic::Pop
            && matches!(
                behind.op0_register(),
                Register::AX | Register::BX | Register::DX
            );
        (pops > 0 && !fetches && !self.may_read_cx(next, steps)).then_some(Cleanup::Pops(pops))
    }

    /// Whether some path from `from` may read CX before it has written it,
    /// up to a call or a return; also where `steps` instructions or the code
    /// read with the function do not settle it.
    fn may_read_cx(&self, from: At, mut steps: usize) -> bool {
        let mut factory = InstructionInfoFactory::new();
        // Each place with the halves of CX written on the way there.
        let mut open = vec![(from, false, false)];
        let mut seen = BTreeSet::new();
        while let Some((at, mut low, mut high)) = open.pop() {
            if !seen.insert((at, low, high)) {
                continue;
            }
            let Some(left) = steps.checked_sub(1) else {
                return true;
            };
            steps = left;
            let Some(instruction) = self.instruction(at) else {
                return true;
            };
            // What an interrupt takes in CX is not said by the instruction.
            if matches!(
                instruction.mnemonic(),
                Mnemonic::Int | Mnemonic::Int1 | Mnemonic::Int3 | Mnemonic::Into
            ) {
                return true;
            }
            let used = factory.info(&instruction).used_registers();
            let of_cx = used
                .iter()
                .filter(|used| used.register().full_register() == Register::RCX);
            let halves = |register: Register| (register != Register::CH, register != Register::CL);
            for used in of_cx.clone() {
                let (reads_low, reads_high) = halves(used.register());
                let reads = matches!(
                    used.access(),
                    OpAccess::Read
                        | OpAccess::CondRead
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                );
                if reads && (reads_low && !low || reads_high && !high) {
                    return true;
                }
            }
            for used in of_cx {
                if matches!(used.access(), OpAccess::Write | OpAccess::ReadWrite) {
                    let (writes_low, writes_high) = halves(used.register());
                    low |= writes_low;
                    high |= writes_high;
                }
            }
            let ends = matches!(
                instruction.mnemonic(),
                Mnemonic::Call | Mnemonic::Ret | Mnemonic::Retf | Mnemonic::Iret
            );
            if ends || low && high {
                continue;
            }
            let Some(next) = self.follow(at) else {
                return true;
            };
            open.extend(next.into_iter().map(|at| (at, low, high)));
        }
        false
    }
}

fn decode(record: &InstructionRecord) -> Option<Instruction> {
    crate::ir::dos_instruction(record).ok()
}

/// The constant of an `add sp, n`.
fn added_to_sp(instruction: &Instruction) -> Option<u16> {
    let immediate = match instruction.code() {
        Code::Add_rm16_imm8 => instruction.immediate8to16() as u16,
        Code::Add_rm16_imm16 => instruction.immediate16(),
        _ => return None,
    };
    (instruction.op0_register() == Register::SP).then_some(immediate)
}

fn pops_cx(instruction: &Instruction) -> bool {
    instruction.mnemonic() == Mnemonic::Pop && instruction.op0_register() == Register::CX
}
