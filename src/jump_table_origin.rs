//! Where the value of a register or stack slot was made, when every path to
//! an instruction brings the same one there.
//!
//! A compiler can take the sum of a table's row and base apart from the jump:
//!
//! ```text
//! add  rcx, rax                     lea  rsi, [rdx + rax]
//! mov  [rbp - 0x60], rcx            L: jmp rsi
//! ...
//! L: jmp [rbp - 0x60]               mov  [rbp - 0x48], rsi
//! ...                               call malloc
//! jmp  L                            mov  rsi, [rbp - 0x48]
//!                                   jmp  L
//! ```
//!
//! [`jump_sum`] finds the one sum all paths to the jump bring there, and
//! [`table_base`] the one table address they bring to the load of a row. A
//! path that shows no such instruction refuses the table, also one from the
//! function's entry: these values are not checked by anything the code does
//! later, as the one a guard compares is.
//!
//! [`index_from_slot`] finds that the index of a table is what a guard reads
//! from a stack slot, though the code loaded it from there long before:
//!
//! ```text
//! mov  esi, [rbp + 0x18]
//! mov  [rbp - 0x30], rsi
//! ...
//! L: cmp dword ptr [rbp + 0x18], 6; ja default
//! mov  rcx, [rbp - 0x30]
//! movsxd rcx, dword ptr [r12 + rcx*4]
//! ```
//!
//! A stack slot is followed only where the whole graph shows that no pointer
//! to it is made ([`Frame`]). Which rows the table has is not known when the
//! jump is read first. The graph with their paths in it is read again
//! (`analysis::refine`), and a path that brings another value then refuses it.

use std::collections::BTreeSet;
use std::rc::Rc;

use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpKind, Register,
};

use super::decode_any;
use super::unguarded::is_add;
use super::values::{Copies, Pass, Place, Walk, is_jump, survives_calls, walk_back, writes_any};
use crate::analysis::{Block, FunctionGraph};
use crate::ir::may_write;

/// What a value takes for granted on its way.
#[derive(Default)]
pub(super) struct Way {
    /// It lay in a stack slot, which only the instructions that name the slot
    /// are taken to change.
    pub(super) slot: bool,
    /// The registers it stayed in over a call.
    pub(super) kept: Vec<Register>,
}

/// The sum of a row and the base of its table, made for a jump elsewhere.
pub(super) struct Sum<'a> {
    pub(super) block: &'a Block,
    /// Its position in the block.
    pub(super) at: usize,
    pub(super) way: Way,
}

/// The two registers whose sum the instruction leaves in `destination`: `add
/// destination, other`, or `lea destination, [a + b]`.
pub(super) fn summands(
    instruction: &Instruction,
    destination: Register,
) -> Option<(Register, Register)> {
    if is_add(instruction, destination) {
        return Some((destination, instruction.op1_register().full_register()));
    }
    (instruction.code() == Code::Lea_r64_m
        && instruction.op0_register().full_register() == destination
        && instruction.memory_base().is_gpr64()
        && instruction.memory_index().is_gpr64()
        && instruction.memory_base() != instruction.memory_index()
        && instruction.memory_index_scale() == 1
        && instruction.memory_displacement64() == 0)
        .then(|| (instruction.memory_base(), instruction.memory_index()))
}

/// Whether the instruction copies all of a register or stack slot into
/// `place`, and from where.
pub(super) fn copied_from(instruction: &Instruction, place: Place) -> Option<Place> {
    if !matches!(instruction.code(), Code::Mov_r64_rm64 | Code::Mov_rm64_r64)
        || Copies::operand(instruction, 0) != Some((place, 64))
    {
        return None;
    }
    match Copies::operand(instruction, 1)? {
        (source @ (Place::Register(_) | Place::Slot(..)), 64) => Some(source),
        _ => None,
    }
}

/// The sum that every path to the jump at the end of `block` brings to its
/// operand, a register or a slot named from the frame pointer.
pub(super) fn jump_sum<'a>(
    graph: &'a FunctionGraph,
    block: &'a Block,
    jump: &Instruction,
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'a>,
) -> Option<Sum<'a>> {
    let place = match jump.op0_kind() {
        OpKind::Register => Place::Register(jump.op0_register().full_register()),
        // `notrack jmp` has the prefix of the DS segment, whose base is 0.
        OpKind::Memory
            if jump.memory_base() == Register::RBP
                && jump.memory_index() == Register::None
                && matches!(jump.segment_prefix(), Register::None | Register::DS) =>
        {
            Place::Slot(Register::RBP, jump.memory_displacement64() as i64)
        }
        _ => return None,
    };
    let at = block.instructions.len().checked_sub(1)?;
    let mut found = None;
    let way = made(
        graph,
        (block, at, place),
        None,
        info,
        pass,
        |instruction, place| {
            let Place::Register(register) = place else {
                return None;
            };
            summands(instruction, register)?;
            (*found.get_or_insert(instruction.ip()) == instruction.ip()).then_some(())
        },
    )?;
    let (block, at) = position(graph, found?)?;
    Some(Sum { block, at, way })
}

/// The block that holds the instruction at `address`, and its position there.
fn position(graph: &FunctionGraph, address: u64) -> Option<(&Block, usize)> {
    let after = graph.blocks.partition_point(|block| block.start <= address);
    let block = graph.blocks.get(after.checked_sub(1)?)?;
    let at = block
        .instructions
        .binary_search_by_key(&address, |record| record.address)
        .ok()?;
    Some((block, at))
}

/// The one address that every path to instruction `at` of `block` loads into
/// `base` with a `lea`.
pub(super) fn table_base<'a>(
    graph: &'a FunctionGraph,
    (block, at, base): (&'a Block, usize, Register),
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'a>,
) -> Option<(u64, Way)> {
    let mut found = None;
    let place = Place::Register(base);
    let way = made(
        graph,
        (block, at, place),
        None,
        info,
        pass,
        |instruction, place| {
            let address = instruction.memory_displacement64();
            (matches!(place, Place::Register(_))
                && instruction.code() == Code::Lea_r64_m
                && instruction.memory_base() == Register::RIP
                && *found.get_or_insert(address) == address)
                .then_some(())
        },
    )?;
    Some((found?, way))
}

/// Whether the row index is the 32-bit value that a comparison reads from the
/// stack slot `slot`, extended with zeroes. `way` leads from the block of the
/// comparison, at `compare_at`, to that of the row load, at `load_at`, which
/// takes the index from `selector`. If so, the registers that must survive a
/// call.
///
/// The place that holds the index at the comparison is followed back over
/// every path to the one load of the slot that filled it, and nothing on such
/// a path may write the slot. That nothing writes the slot behind its last
/// load would not do: a loop can load it again and keep the older index.
pub(super) fn index_from_slot<'a>(
    graph: &'a FunctionGraph,
    way: &[&'a Block],
    (compare_at, load_at): (usize, usize),
    (selector, slot): (Register, (Register, i64)),
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'a>,
) -> Option<Vec<Register>> {
    let frame = Frame::of(graph, info, pass)?;
    let (guard, behind) = way.split_first()?;
    let (dispatch, between) = behind.split_last()?;
    // A call into the way brings an index the comparison did not see. The
    // rest of the block of the comparison is looked at below.
    if behind.iter().any(|block| called_behind(graph, block, 0)) {
        return None;
    }
    let mut place = Place::Register(selector);
    let mut copied = Way::default();
    let parts = std::iter::once(dispatch.instructions.get(..load_at)?)
        .chain(between.iter().rev().map(|block| &block.instructions[..]))
        .chain([guard.instructions.get(compare_at..)?]);
    for record in parts.flat_map(|part| part.iter().rev()) {
        pass.spend(1)?;
        let instruction = decode_any(record)?;
        if is_jump(&instruction) {
            continue;
        }
        if let Place::Slot(base, at) = place {
            frame.is_apart(base, at)?;
        }
        match frame.before(info, &mut copied, &instruction, place)? {
            Before::In(source) => place = source,
            // Made behind the comparison.
            Before::Made => return None,
        }
    }
    let mut load = None;
    let loaded = made(
        graph,
        (guard, compare_at, place),
        Some(slot),
        info,
        pass,
        |instruction, place| {
            // The load clears the other half of the register (Intel SDM
            // volume 1, section 3.4.1.1); `movsxd` would fill it with the
            // sign.
            (instruction.code() == Code::Mov_r32_rm32
                && Copies::operand(instruction, 0) == Some((place, 32))
                && Copies::operand(instruction, 1) == Some((Place::Slot(slot.0, slot.1), 32))
                && *load.get_or_insert(instruction.ip()) == instruction.ip())
            .then_some(())
        },
    )?;
    let (block, at) = position(graph, load?)?;
    if called_behind(graph, block, at + 1) {
        return None;
    }
    copied.kept.extend(loaded.kept);
    Some(copied.kept)
}

/// Whether a call can enter `block` behind its first `from` instructions.
pub(super) fn called_behind(graph: &FunctionGraph, block: &Block, from: usize) -> bool {
    let records = block.instructions.get(from..).unwrap_or_default();
    let (Some(first), Some(last)) = (records.first(), records.last()) else {
        return false;
    };
    let next = graph
        .call_targets
        .partition_point(|&target| target < first.address);
    graph
        .call_targets
        .get(next)
        .is_some_and(|&target| target <= last.address)
}

/// Follows what `place` holds at instruction `at` of `block` back over every
/// path, through 64-bit moves, to the instructions that make it. `makes` says
/// whether such an instruction is one that is looked for. No instruction on
/// the way may change the stack slot `unchanged`. Where every path ends at a
/// call ([`Pass::ends_path`]) `makes` sees no instruction, and this says
/// nothing: a caller needs what `makes` found.
fn made<'a>(
    graph: &'a FunctionGraph,
    from: (&'a Block, usize, Place),
    unchanged: Option<(Register, i64)>,
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'a>,
    mut makes: impl FnMut(&Instruction, Place) -> Option<()>,
) -> Option<Way> {
    let frame = Frame::of(graph, info, pass)?;
    let mut way = Way::default();
    if let Place::Slot(base, at) = from.2 {
        way.slot = true;
        frame.is_private(base, at)?;
    }
    if let Some((base, at)) = unchanged {
        frame.is_apart(base, at)?;
    }
    let mut passed = Vec::new();
    walk_back(
        graph,
        from,
        pass,
        |instruction, place| {
            if let Some((base, at)) = unchanged {
                let kept = if instruction.flow_control() == FlowControl::Next {
                    !frame.changes(info, instruction, Place::Slot(base, at))?
                } else {
                    frame.outlives_calls(base, at)
                };
                kept.then_some(())?;
                if let Place::Slot(base, at) = place {
                    frame.is_apart(base, at)?;
                }
            }
            Some(match frame.before(info, &mut way, instruction, place)? {
                Before::In(source) => Walk::On(source),
                Before::Made => {
                    makes(instruction, place)?;
                    Walk::Settled
                }
            })
        },
        |block| {
            passed.push(block);
            (block.start != graph.entry && !called_behind(graph, block, 0)).then_some(())
        },
    )?;
    // Something the graph does not show enters a block without a way in.
    for block in passed {
        if pass.predecessors(graph, block)?.is_empty() {
            return None;
        }
    }
    Some(way)
}

/// Where a value was before an instruction.
enum Before {
    In(Place),
    /// Nowhere: the instruction makes it.
    Made,
}

/// What the whole graph shows of the stack frame.
pub(super) struct Frame {
    /// The frame pointer is set in the entry block and given up only where
    /// the function is left.
    framed: bool,
    /// The stack pointer moves only in the entry block and where the function
    /// is left.
    still: bool,
    /// How far the entry block leaves it below the frame pointer.
    depth: i64,
    /// Whether the frame pointer or the stack pointer goes to another
    /// register or to memory.
    copied: [bool; 2],
    /// Whether an address is made from one of them and an index.
    indexed: bool,
    /// The addresses made from the frame pointer and from the stack pointer.
    named: [BTreeSet<i64>; 2],
}

const POINTERS: [Register; 2] = [Register::RBP, Register::RSP];

impl Frame {
    fn of(
        graph: &FunctionGraph,
        info: &mut InstructionInfoFactory,
        pass: &mut Pass<'_>,
    ) -> Option<Rc<Self>> {
        if let Some(known) = &pass.frame {
            return known.clone();
        }
        pass.spend(
            graph
                .blocks
                .iter()
                .map(|block| block.instructions.len() + 1)
                .sum(),
        )?;
        let frame = Self::read(graph, info).map(Rc::new);
        pass.frame = Some(frame.clone());
        frame
    }

    fn read(graph: &FunctionGraph, info: &mut InstructionInfoFactory) -> Option<Self> {
        let mut frame = Self {
            framed: false,
            still: true,
            depth: 0,
            copied: [false; 2],
            indexed: false,
            named: [BTreeSet::new(), BTreeSet::new()],
        };
        // A loop back to the entry sets up another frame.
        let mut lost = graph
            .blocks
            .iter()
            .any(|block| block.successors.contains(&graph.entry));
        frame.still = !lost;
        for block in &graph.blocks {
            let entry = block.start == graph.entry;
            let leaves = !block.successors.iter().any(|next| {
                graph
                    .blocks
                    .binary_search_by_key(next, |block| block.start)
                    .is_ok()
            });
            for record in &block.instructions {
                let instruction = decode_any(record)?;
                frame.note_copies(&instruction);
                let sets_frame = is_move(&instruction, Register::RBP, Register::RSP);
                if sets_frame && entry && !frame.framed {
                    frame.framed = true;
                    frame.depth = 0;
                } else if writes_any(info, &instruction, &[Register::RBP]) && !leaves {
                    lost = true;
                }
                if instruction.flow_control() == FlowControl::Next
                    && writes_any(info, &instruction, &[Register::RSP])
                {
                    match lowered_by(&instruction) {
                        Some(bytes) if entry => {
                            frame.depth = frame.depth.checked_add(bytes)?;
                            // An address made before is not where the same
                            // name leads afterwards.
                            frame.copied[1] |= !frame.named[1].is_empty();
                        }
                        None if leaves => {}
                        _ => frame.still = false,
                    }
                }
            }
        }
        frame.framed &= !lost;
        Some(frame)
    }

    /// Notes where the instruction makes a pointer into the frame.
    fn note_copies(&mut self, instruction: &Instruction) {
        for (which, pointer) in POINTERS.into_iter().enumerate() {
            if instruction.memory_index() == pointer {
                self.copied[which] = true;
            }
            if instruction.mnemonic() == Mnemonic::Lea && instruction.memory_base() == pointer {
                if instruction.memory_index() != Register::None {
                    self.indexed = true;
                }
                self.named[which].insert(instruction.memory_displacement64() as i64);
            }
            let is_pointer = |index| {
                instruction.op_kind(index) == OpKind::Register
                    && instruction.op_register(index).full_register() == pointer
            };
            let harmless = matches!(instruction.mnemonic(), Mnemonic::Cmp | Mnemonic::Test)
                || is_move(instruction, Register::RBP, Register::RSP)
                || is_move(instruction, Register::RSP, Register::RBP)
                // The caller's frame pointer.
                || (instruction.mnemonic() == Mnemonic::Push
                    && pointer == Register::RBP
                    && !self.framed);
            // The first operand is written, unless there is no second one.
            let first = u32::from(!matches!(
                instruction.mnemonic(),
                Mnemonic::Push | Mnemonic::Xchg | Mnemonic::Xadd
            ));
            if !harmless && (first..instruction.op_count()).any(is_pointer) {
                self.copied[which] = true;
            }
        }
    }

    /// The distance of an address named from one of the two pointers from the
    /// other one.
    fn seen_from(&self, base: Register, named: Register, at: i64) -> Option<i64> {
        if base == named {
            return Some(at);
        }
        if !self.framed || !self.still {
            return None;
        }
        match base {
            Register::RBP => at.checked_sub(self.depth),
            _ => at.checked_add(self.depth),
        }
    }

    /// Refuses a slot that is not private or that lies above an address made
    /// from the frame or the stack pointer. A slot that the program compares
    /// may be a field, and a pointer to the whole object begins below it.
    fn is_apart(&self, base: Register, at: i64) -> Option<()> {
        self.is_private(base, at)?;
        for (named, made) in POINTERS.into_iter().zip(&self.named) {
            let Some(&lowest) = made.first() else {
                continue;
            };
            // Without a frame, RBP is a register like the others.
            if (named != Register::RBP || self.framed)
                && lowest < self.seen_from(named, base, at)?
            {
                return None;
            }
        }
        Some(())
    }

    /// Refuses a slot that a pointer made somewhere in the graph leads into.
    /// A pointer that begins below the slot is accepted: that nothing reaches
    /// the slot through it is an assumption, which the evidence names. A slot
    /// that holds the address of a jump is the compiler's own, not a field.
    fn is_private(&self, base: Register, at: i64) -> Option<()> {
        let sound = match base {
            Register::RBP => self.framed,
            _ => self.still,
        };
        // Without a frame, RBP is a register like the others.
        let own = [self.framed, true];
        if !sound || self.indexed || (0..2).any(|which| own[which] && self.copied[which]) {
            return None;
        }
        for (which, named) in POINTERS.into_iter().enumerate() {
            if !own[which] || self.named[which].is_empty() {
                continue;
            }
            // The slot as this pointer names it.
            let first = self.seen_from(named, base, at)?;
            if self.named[which]
                .range(first..first.checked_add(8)?)
                .next()
                .is_some()
            {
                return None;
            }
        }
        Some(())
    }

    /// Whether a call leaves the slot alone: it lies above the stack pointer,
    /// and is named from the pointer the call keeps.
    fn outlives_calls(&self, base: Register, at: i64) -> bool {
        base == Register::RBP && self.framed && self.still && at >= -self.depth
    }

    /// Where the value that is in `place` behind the instruction was before
    /// it. None when that is not known.
    fn before(
        &self,
        info: &mut InstructionInfoFactory,
        way: &mut Way,
        instruction: &Instruction,
        place: Place,
    ) -> Option<Before> {
        if instruction.flow_control() != FlowControl::Next {
            let call = matches!(
                instruction.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            );
            match place {
                Place::Register(register) if call && survives_calls(register) => {
                    if !way.kept.contains(&register) {
                        way.kept.push(register);
                    }
                }
                Place::Slot(base, at) if call && self.outlives_calls(base, at) => {}
                _ => return None,
            }
            return Some(Before::In(place));
        }
        if let Some(source) = copied_from(instruction, place) {
            if let Place::Slot(base, at) = source {
                way.slot = true;
                self.is_private(base, at)?;
            }
            return Some(Before::In(source));
        }
        Some(if self.changes(info, instruction, place)? {
            Before::Made
        } else {
            Before::In(place)
        })
    }

    /// Whether the instruction changes what `place` holds. None when that is
    /// not known, or it changes which slot the place names.
    fn changes(
        &self,
        info: &mut InstructionInfoFactory,
        instruction: &Instruction,
        place: Place,
    ) -> Option<bool> {
        let (base, at) = match place {
            Place::Register(register) => return Some(writes_any(info, instruction, &[register])),
            Place::Slot(base, at) => (base, at),
            Place::Memory(..) => return None,
        };
        // Also where only the other pointer moves: a store named from the
        // stack pointer is somewhere else before it.
        if writes_any(info, instruction, &POINTERS) {
            return None;
        }
        let mut changed = false;
        for memory in info.info(instruction).used_memory() {
            if !may_write(memory.access()) || !POINTERS.contains(&memory.base()) {
                continue;
            }
            let size = i64::try_from(memory.memory_size().size()).ok()?;
            if memory.index() != Register::None || size == 0 {
                return None;
            }
            let start = self.seen_from(base, memory.base(), memory.displacement() as i64)?;
            changed |= start < at.checked_add(8)? && at < start.checked_add(size)?;
        }
        Some(changed)
    }
}

/// Whether the instruction is `mov to, from`.
fn is_move(instruction: &Instruction, to: Register, from: Register) -> bool {
    matches!(instruction.code(), Code::Mov_r64_rm64 | Code::Mov_rm64_r64)
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
        && instruction.op0_register() == to
        && instruction.op1_register() == from
}

/// How many bytes the instruction reserves on the stack; None when it does
/// anything else to the stack pointer.
fn lowered_by(instruction: &Instruction) -> Option<i64> {
    match instruction.mnemonic() {
        Mnemonic::Sub if instruction.op0_register() != Register::RSP => None,
        Mnemonic::Push => Some(-i64::from(instruction.stack_pointer_increment())),
        Mnemonic::Sub if !matches!(instruction.op1_kind(), OpKind::Register | OpKind::Memory) => {
            i64::try_from(instruction.immediate(1)).ok()
        }
        _ => None,
    }
}
