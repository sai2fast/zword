//! What the values of a dispatch are, followed through its instructions and
//! backward over the paths that lead there: which registers and stack slots
//! hold a copy of the selector, what the guards in front of the dispatch prove
//! of it, and where the table's address comes from. All of it counts its work
//! against one bound for the function ([`Reading`]). The table reader itself
//! is `checked_rows`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use iced_x86::{
    Code, ConditionCode, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess,
    OpKind, Register,
};

use super::origin::index_from_slot;
use super::{decode_any, general};
use crate::analysis::{Block, FunctionGraph, InstructionRecord, TABLE_PROPOSALS_WARNING_PREFIX};
use crate::image::Image;
use crate::ir::may_write;

/// Most rows the guards of a dispatch may admit.
pub(crate) const MAX_GUARDED_ROWS: usize = 4096;

/// On which side of a bound values lie.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Below,
    Above,
}

impl Side {
    fn other(self) -> Self {
        match self {
            Self::Below => Self::Above,
            Self::Above => Self::Below,
        }
    }
}

/// The branch that ends a block when it is an unsigned comparison's.
struct UnsignedBranch {
    /// The position of the comparison in the block. Instructions behind it
    /// that leave the flags alone may stand before the branch.
    compare_at: usize,
    compare: Instruction,
    branch: Instruction,
    /// Which values take the branch.
    side: Side,
    /// How many values beyond the constant `n` lie below the bound.
    more: u64,
}

/// On which side of the bound the unsigned condition of a branch holds, and
/// how many values beyond the constant `n` lie below the bound. Conditional
/// moves and sets have a condition too, but no way out.
fn unsigned_condition(branch: &Instruction) -> Option<(Side, u64)> {
    if branch.flow_control() != FlowControl::ConditionalBranch {
        return None;
    }
    match branch.condition_code() {
        ConditionCode::a => Some((Side::Above, 1)),
        ConditionCode::ae => Some((Side::Above, 0)),
        ConditionCode::b => Some((Side::Below, 0)),
        ConditionCode::be => Some((Side::Below, 1)),
        _ => None,
    }
}

impl UnsignedBranch {
    /// Another branch on the same comparison.
    fn with_branch(&self, branch: Instruction) -> Option<Self> {
        let (side, more) = unsigned_condition(&branch)?;
        Some(Self {
            compare_at: self.compare_at,
            compare: self.compare,
            branch,
            side,
            more,
        })
    }

    /// How many values of the compared operand take the branch to `block`,
    /// and on which side of the bound they are.
    fn admits(&self, block: &Block) -> Option<(usize, Side)> {
        if self.branch.next_ip() == self.branch.near_branch_target() {
            return None;
        }
        let side = if self.branch.near_branch_target() == block.start {
            self.side
        } else {
            self.side.other()
        };
        let bits = match self.compare.op0_kind() {
            OpKind::Register => self.compare.op0_register().size() * 8,
            OpKind::Memory => self.compare.memory_size().size() * 8,
            _ => return None,
        };
        if !(8..=64).contains(&bits) {
            return None;
        }
        let constant = self.compare.immediate(1) & (u64::MAX >> (64 - bits));
        let under = u128::from(constant) + u128::from(self.more);
        let values = match side {
            Side::Below => under,
            Side::Above => (1 << bits) - under,
        };
        Some((usize::try_from(values).ok()?, side))
    }
}

/// The branch that ends `block` when it is an unsigned comparison's with a
/// constant.
fn unsigned_branch(block: &Block) -> Option<UnsignedBranch> {
    let (branch, earlier) = block.instructions.split_last()?;
    let branch = decode_any(branch)?;
    let (side, more) = unsigned_condition(&branch)?;
    for (compare_at, record) in earlier.iter().enumerate().rev() {
        let compare = decode_any(record)?;
        if compare.flow_control() != FlowControl::Next {
            return None;
        }
        if compare.rflags_modified() == 0 {
            continue;
        }
        let constant = matches!(compare.mnemonic(), Mnemonic::Cmp | Mnemonic::Sub)
            && !matches!(compare.op1_kind(), OpKind::Register | OpKind::Memory);
        return constant.then_some(UnsignedBranch {
            compare_at,
            compare,
            branch,
            side,
            more,
        });
    }
    None
}

/// Most work done to read the tables of one function, over all graphs of its
/// analysis: an instruction, an edge, a value or a row looked at counts one.
/// A jump that is left when it is used up stays unresolved. About forty times
/// the most any function of the programs the reader was measured on takes.
pub(super) const MAX_WORK: usize = 1 << 21;

/// The reading of one function's tables, over all graphs its analysis makes.
pub(crate) struct Reading {
    /// The jumps whose tables are wanted, or all.
    pub(super) jumps: Option<HashSet<u64>>,
    /// Most tables to read for one graph.
    pub(super) tables: usize,
    /// The work left for all graphs; none once some was refused.
    pub(super) left: Option<usize>,
    /// The function whose instruction starts were read last, and they: the
    /// bytes of the image alone say them, whatever the graph.
    pub(super) starts: Option<(std::ops::Range<u64>, Vec<bool>)>,
    /// For each callee looked at, the assumption by which no call of it
    /// returns, if there is one (`callee_ends`): the image alone says it too.
    pub(super) callee_ends: HashMap<u64, Option<String>>,
}

impl Reading {
    pub(crate) fn new() -> Self {
        Self {
            jumps: None,
            tables: 0,
            left: Some(MAX_WORK),
            starts: None,
            callee_ends: HashMap::new(),
        }
    }

    /// Reads the first `tables` tables of the next graph.
    pub(crate) fn first(&mut self, tables: usize) -> &mut Self {
        self.jumps = None;
        self.tables = tables;
        self
    }

    /// Reads the tables of `jumps` alone in the next graph.
    pub(crate) fn of(&mut self, jumps: impl IntoIterator<Item = u64>) -> &mut Self {
        let jumps: HashSet<u64> = jumps.into_iter().collect();
        self.tables = jumps.len();
        self.jumps = Some(jumps);
        self
    }

    /// The warning when some work was refused, so that a table may be missing.
    pub(crate) fn warning(&self) -> Option<String> {
        self.left.is_none().then(|| {
            format!(
                "{TABLE_PROPOSALS_WARNING_PREFIX}the work allowed to read tables without a \
                 bounds check in one function was used up, so a table may be missing"
            )
        })
    }
}

/// What the jumps of one graph share while their tables are read.
pub(super) struct Pass<'a> {
    pub(super) image: &'a Image,
    /// The blocks that lead to each block, by its start.
    pub(super) into: Option<HashMap<u64, Vec<&'a Block>>>,
    /// What the graph shows of the stack frame, once it was asked.
    pub(super) frame: Option<Option<Rc<super::origin::Frame>>>,
    pub(super) reading: &'a mut Reading,
    /// Whether a path ends at a call of a function that does not return by
    /// `callee_ends`.
    pub(super) ends_at_callees: bool,
    /// The functions called on the paths looked at for one jump or, with
    /// `ends_at_callees`, those of them that a path ended at.
    pub(super) callees: BTreeSet<u64>,
    /// Whether `Calls::Forget` gave up a value that the convention keeps.
    pub(super) forgot_kept: bool,
}

impl<'a> Pass<'a> {
    pub(super) fn new(image: &'a Image, reading: &'a mut Reading) -> Self {
        Self {
            image,
            into: None,
            frame: None,
            reading,
            ends_at_callees: false,
            callees: BTreeSet::new(),
            forgot_kept: false,
        }
    }

    /// Counts `work`; `None` once there was too much.
    pub(super) fn spend(&mut self, work: usize) -> Option<()> {
        let left = &mut self.reading.left;
        *left = left.and_then(|left| left.checked_sub(work));
        left.map(drop)
    }

    /// [`Copies::step`], which looks through every value known so far.
    fn step(
        &mut self,
        copies: &mut Copies,
        info: &mut InstructionInfoFactory,
        instruction: &Instruction,
    ) -> Option<()> {
        self.spend(copies.held.len())?;
        copies.step(info, instruction);
        Some(())
    }

    /// [`Pass::step`] for each of `records`.
    fn follow(
        &mut self,
        copies: &mut Copies,
        info: &mut InstructionInfoFactory,
        records: &[InstructionRecord],
    ) -> Option<()> {
        records
            .iter()
            .try_for_each(|record| self.step(copies, info, &decode_any(record)?))
    }

    /// The blocks of the graph that lead to `block`.
    pub(super) fn predecessors(
        &mut self,
        graph: &'a FunctionGraph,
        block: &Block,
    ) -> Option<Vec<&'a Block>> {
        let into = self.into.get_or_insert_with(|| {
            let mut into: HashMap<u64, Vec<&Block>> = HashMap::new();
            for from in &graph.blocks {
                for &to in &from.successors {
                    let known = into.entry(to).or_default();
                    // A block can name one successor twice.
                    if known.last().is_none_or(|last| last.start != from.start) {
                        known.push(from);
                    }
                }
            }
            into
        });
        let found = into.get(&block.start).cloned().unwrap_or_default();
        self.spend(found.len() + 1)?;
        Some(found)
    }

    /// Where the instructions of the function at `extent` start.
    pub(super) fn starts(
        &mut self,
        image: &Image,
        extent: &std::ops::Range<u64>,
    ) -> Option<&[bool]> {
        let known = self.reading.starts.as_ref();
        if known.is_none_or(|(of, _)| of != extent) {
            self.spend(usize::try_from((extent.end - extent.start) / 4).ok()?)?;
            self.reading.starts = Some((
                extent.clone(),
                crate::x86_code_scan::instruction_starts(image, extent)?,
            ));
        }
        self.reading
            .starts
            .as_ref()
            .map(|(_, starts)| starts.as_slice())
    }
}

/// Whether a way into `block` is a branch on an unsigned comparison with a
/// constant, or too much work was done to tell.
pub(super) fn follows_guard<'a>(
    graph: &'a FunctionGraph,
    block: &Block,
    pass: &mut Pass<'a>,
) -> bool {
    pass.predecessors(graph, block)
        .is_none_or(|from| from.into_iter().any(|from| unsigned_branch(from).is_some()))
}

/// Where a value sits: a register, or eight bytes at a fixed distance from a
/// register, on the stack or in other memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Place {
    Register(Register),
    Slot(Register, i64),
    Memory(Register, i64),
}

/// The low `bits` bits of the value `id`, extended with zeroes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Held {
    id: u32,
    bits: usize,
    /// Which read of memory brought the value, when that memory had been
    /// read before and only counts as unchanged since; otherwise 0.
    reread: u32,
}

/// A place whose value is known.
struct Known {
    place: Place,
    held: Held,
    /// Whether a slot was read: the next read of it takes for granted that
    /// nothing else wrote it.
    read: bool,
}

/// Which registers and stack slots hold the same value, over the
/// instructions of a guard and of the dispatch behind it. Unoptimized code
/// spills the selector, compares one copy and indexes the table with
/// another.
#[derive(Default)]
pub(super) struct Copies {
    held: Vec<Known>,
    next: u32,
    /// The values computed from another one, by their number.
    computed: Vec<(u32, Held, Computed)>,
    /// The values that a register held over a call, by their number.
    kept: Vec<(u32, Register)>,
}

/// What becomes of the known values at a call behind the guard.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Calls {
    /// All are given up.
    Forget,
    /// The registers the convention preserves keep theirs.
    KeepRegisters,
}

/// How a 32-bit value was computed from another one.
#[derive(Clone, Copy)]
enum Computed {
    /// Shifted right.
    Shift(u32),
    /// The sum with a constant, modulo 2^32.
    Plus(u32),
}

impl Copies {
    fn get(&mut self, place: Place) -> Held {
        match self.held.iter().find(|known| known.place == place) {
            Some(known) => known.held,
            None => self.fresh(place, 64),
        }
    }

    /// A value of `bits` bits not seen before, in `place`.
    fn fresh(&mut self, place: Place, bits: usize) -> Held {
        self.next += 1;
        let held = Held {
            id: self.next,
            bits,
            reread: 0,
        };
        self.put(place, held);
        held
    }

    /// Records that `place` now holds the value.
    fn put(&mut self, place: Place, held: Held) {
        self.held.push(Known {
            place,
            held,
            read: false,
        });
    }

    /// The place operand `index` names from its lowest byte on, and how many
    /// bits of it.
    pub(super) fn operand(instruction: &Instruction, index: u32) -> Option<(Place, usize)> {
        match instruction.op_kind(index) {
            OpKind::Register => {
                let register = instruction.op_register(index);
                let high = matches!(
                    register,
                    Register::AH | Register::BH | Register::CH | Register::DH
                );
                (register.is_gpr() && !high).then(|| {
                    let place = Place::Register(register.full_register());
                    (place, register.size() * 8)
                })
            }
            OpKind::Memory => {
                let base = instruction.memory_base();
                (base.is_gpr64()
                    && instruction.memory_index() == Register::None
                    && instruction.segment_prefix() == Register::None)
                    .then(|| {
                        let at = instruction.memory_displacement64() as i64;
                        let place = match base {
                            Register::RBP | Register::RSP => Place::Slot(base, at),
                            _ => Place::Memory(base, at),
                        };
                        (place, instruction.memory_size().size() * 8)
                    })
            }
            _ => None,
        }
    }

    /// The value of operand `index` before the instruction.
    fn read(&mut self, instruction: &Instruction, index: u32) -> Option<Held> {
        let (place, bits) = Self::operand(instruction, index)?;
        let seen = self.held.iter().any(|known| known.place == place);
        let mut held = self.get(place);
        let again = match place {
            Place::Register(_) => false,
            // What the function stored on its own stack is read back once
            // without a doubt.
            Place::Slot(..) => {
                let slot = self.held.iter_mut().find(|known| known.place == place);
                slot.is_some_and(|slot| std::mem::replace(&mut slot.read, true))
            }
            // Other memory may change behind a store as behind a read.
            Place::Memory(..) => seen,
        };
        held.bits = held.bits.min(bits);
        if again {
            self.next += 1;
            held.reread = self.next;
        }
        Some(held)
    }

    /// Whether a register that a call preserves holds a value.
    fn survive_a_call(&self) -> bool {
        self.held.iter().any(
            |known| matches!(known.place, Place::Register(register) if survives_calls(register)),
        )
    }

    /// Goes on behind a call, which keeps the registers of its convention.
    /// The callee may write any memory: a slot whose address it was given or
    /// that holds an argument, which belongs to the callee (AMD64 psABI
    /// section 3.2.3).
    fn step_over_call(&mut self) {
        self.held.retain(
            |known| matches!(known.place, Place::Register(register) if survives_calls(register)),
        );
        let kept = self.held.iter().filter_map(|known| match known.place {
            Place::Register(register) => Some((known.held.id, register)),
            _ => None,
        });
        self.kept.extend(kept);
    }

    /// Forgets what the instruction writes, and keeps the value a move
    /// copies.
    fn step(&mut self, info: &mut InstructionInfoFactory, instruction: &Instruction) {
        if instruction.flow_control() != FlowControl::Next {
            self.held.clear();
            return;
        }
        let moved = matches!(instruction.mnemonic(), Mnemonic::Mov | Mnemonic::Movzx)
            .then(|| self.read(instruction, 1))
            .flatten();
        let computed = self.computed(instruction);
        let used = info.info(instruction);
        for memory in used
            .used_memory()
            .iter()
            .filter(|used| may_write(used.access()))
        {
            let start = memory.displacement() as i64;
            let size = memory.memory_size().size();
            let end = start.saturating_add(size as i64);
            // A size the decoder does not know may cover any slot.
            let known = matches!(memory.base(), Register::RBP | Register::RSP)
                && memory.index() == Register::None
                && size != 0;
            self.held.retain(|held| match held.place {
                Place::Register(_) => true,
                Place::Slot(base, at) => {
                    known && base == memory.base() && (end <= at || at + 8 <= start)
                }
                // Below the stack pointer there is no object.
                Place::Memory(..) => instruction.mnemonic() == Mnemonic::Push,
            });
        }
        for register in used
            .used_registers()
            .iter()
            .filter(|used| may_write(used.access()))
        {
            let register = register.register().full_register();
            self.held.retain(|held| match held.place {
                Place::Register(known) | Place::Slot(known, _) | Place::Memory(known, _) => {
                    known != register
                }
            });
        }
        let Some((place, bits)) = (instruction.op_count() != 0)
            .then(|| Self::operand(instruction, 0))
            .flatten()
        else {
            return;
        };
        // A write to a 32-bit register clears the rest of it; a narrower one
        // keeps the rest of its place.
        let clears = bits == 32 && matches!(place, Place::Register(_));
        if self.held.iter().any(|known| known.place == place) {
            // Read only.
        } else if let Some(held) = moved.filter(|_| bits == 64 || clears) {
            self.put(place, held);
        } else if clears && moved_or_computed(instruction) {
            let held = self.fresh(place, 32);
            self.computed
                .extend(computed.map(|(from, how)| (held.id, from, how)));
        }
    }

    /// The value from which the instruction computes a 32-bit register, and
    /// how, for the ways a compiler brings the index of a table to zero.
    fn computed(&mut self, instruction: &Instruction) -> Option<(Held, Computed)> {
        let how = match instruction.code() {
            Code::Shr_rm32_imm8 if (1..32).contains(&instruction.immediate8()) => {
                Computed::Shift(instruction.immediate8().into())
            }
            Code::Add_rm32_imm8 | Code::Add_rm32_imm32 | Code::Add_EAX_imm32 => {
                Computed::Plus(instruction.immediate(1) as u32)
            }
            Code::Sub_rm32_imm8 | Code::Sub_rm32_imm32 | Code::Sub_EAX_imm32 => {
                Computed::Plus((instruction.immediate(1) as u32).wrapping_neg())
            }
            Code::Lea_r32_m
                if instruction.memory_base().is_gpr64()
                    && instruction.memory_index() == Register::None =>
            {
                let mut held = self.get(Place::Register(instruction.memory_base()));
                held.bits = held.bits.min(32);
                let plus = Computed::Plus(instruction.memory_displacement64() as u32);
                return Some((held, plus));
            }
            _ => return None,
        };
        (instruction.op0_kind() == OpKind::Register)
            .then(|| self.read(instruction, 0))
            .flatten()
            .map(|held| (held, how))
    }

    /// Whether `index` and `compared` are one value only as long as the
    /// memory it was read from stays the same between two reads.
    fn reread(&self, index: Held, compared: Held) -> bool {
        let from = match self.computed.iter().find(|(id, ..)| *id == index.id) {
            Some((_, from, _)) if index.id != compared.id => *from,
            _ => index,
        };
        from.reread != compared.reread
    }

    /// How many rows `index` can name when `admitted` values of `compared`
    /// lead to the dispatch, the lowest or the highest ones by their `side`
    /// of the bound.
    fn rows(&self, index: Held, compared: Held, admitted: usize, side: Side) -> Option<usize> {
        if index.id == compared.id {
            return (side == Side::Below && index.bits <= compared.bits).then_some(admitted);
        }
        let (_, from, how) = self.computed.iter().find(|(id, ..)| *id == index.id)?;
        if from.id != compared.id || index.bits != 32 {
            return None;
        }
        match how {
            Computed::Shift(count) if side == Side::Below && from.bits <= compared.bits => {
                Some((admitted.checked_sub(1)? >> count) + 1)
            }
            // The lowest value that takes the branch must become row 0.
            Computed::Plus(plus)
                if side == Side::Above && from.bits == 32 && compared.bits == 32 =>
            {
                let lowest = (1_u64 << 32).checked_sub(admitted as u64)?;
                (lowest + u64::from(*plus) == 1 << 32).then_some(admitted)
            }
            _ => None,
        }
    }
}

/// Whether the instruction always writes the whole of its first operand.
fn moved_or_computed(instruction: &Instruction) -> bool {
    matches!(
        instruction.mnemonic(),
        Mnemonic::Mov
            | Mnemonic::Movzx
            | Mnemonic::Movsx
            | Mnemonic::Lea
            | Mnemonic::Add
            | Mnemonic::Sub
            | Mnemonic::And
            | Mnemonic::Or
            | Mnemonic::Xor
            | Mnemonic::Inc
            | Mnemonic::Dec
            | Mnemonic::Not
            | Mnemonic::Neg
    ) || (instruction.mnemonic() == Mnemonic::Shr
        && instruction.op1_kind() == OpKind::Immediate8
        && instruction.immediate8() & 31 != 0)
}

/// What the guards of a dispatch prove.
pub(super) struct Guarded {
    pub(super) rows: usize,
    /// A guard compares a value that the dispatch reads from memory again.
    pub(super) reloaded: bool,
    /// A guard compares the stack slot the index was loaded from before
    /// ([`super::origin::index_from_slot`]).
    pub(super) from_slot: bool,
    /// The registers that must survive a call.
    pub(super) kept: Vec<Register>,
}

/// Most blocks on a way that does not begin at a guard yet, the dispatch
/// among them, so that at most three lie between a guard and the dispatch.
/// And most ways looked at.
const MAX_WAY: usize = 4;
const MAX_WAYS: usize = 64;

/// Whether code outside the graph can enter `block`: as the function's entry,
/// or by a call.
fn entered_from_outside(graph: &FunctionGraph, block: &Block) -> bool {
    block.start == graph.entry || graph.call_targets.contains(&block.start)
}

/// Whether the instruction is a jump, which changes no register.
pub(super) fn is_jump(instruction: &Instruction) -> bool {
    matches!(
        instruction.flow_control(),
        FlowControl::ConditionalBranch
            | FlowControl::UnconditionalBranch
            | FlowControl::IndirectBranch
    )
}

/// Whether a call keeps the value in the 64-bit register, by the System V
/// AMD64 convention. The stack pointer comes back too, but holds no value
/// that is followed here.
pub(super) fn survives_calls(register: Register) -> bool {
    register != Register::RSP
        && general::gpr(register).is_some_and(|index| general::preserved("elf", index))
}

/// How a backward walk goes on in front of an instruction.
pub(super) enum Walk<S> {
    /// It looks for this.
    On(S),
    /// It does not: this path is done.
    Settled,
}

/// Walks every path to instruction `at` of `block` backward, looking for
/// `state`. `at_instruction` says for each instruction but the jumps what is
/// looked for in front of it, and `at_start` whether a path may go on from
/// the start of a block to the ones that lead there. A path that ends at a call
/// ([`Pass::ends_path`]) is left out. None as soon as one of
/// the two refuses, an instruction does not decode, or there was too much
/// work.
pub(super) fn walk_back<'a, S: Copy + Eq + std::hash::Hash>(
    graph: &'a FunctionGraph,
    (block, at, state): (&'a Block, usize, S),
    pass: &mut Pass<'a>,
    mut at_instruction: impl FnMut(&Instruction, S) -> Option<Walk<S>>,
    mut at_start: impl FnMut(&'a Block) -> Option<()>,
) -> Option<()> {
    let mut pending = vec![(block, at, state)];
    let mut seen: HashSet<(u64, S)> = HashSet::new();
    'paths: while let Some((block, at, mut state)) = pending.pop() {
        for (at, record) in block.instructions[..at].iter().enumerate().rev() {
            pass.spend(1)?;
            let instruction = decode_any(record)?;
            if is_jump(&instruction) {
                continue;
            }
            if pass.ends_path(graph, block, at, &instruction) {
                continue 'paths;
            }
            match at_instruction(&instruction, state)? {
                Walk::On(next) => state = next,
                Walk::Settled => continue 'paths,
            }
        }
        at_start(block)?;
        if seen.insert((block.start, state)) {
            let into = pass.predecessors(graph, block)?.into_iter();
            pending.extend(into.map(|from| (from, from.instructions.len(), state)));
        }
    }
    Some(())
}

/// Whether all of `register` above its low `bits` bits is zero before
/// instruction `at` of `block`, for 32 bits when those are below 2^31: on
/// every path the last instruction to set it writes 32 bits or extends them,
/// or, for fewer bits, zero-extends no more than those. If so, the registers
/// that a call on such a path must keep.
fn rest_is_clear<'a>(
    graph: &'a FunctionGraph,
    block: &'a Block,
    at: usize,
    (register, bits): (Register, usize),
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'a>,
) -> Option<Vec<Register>> {
    let mut kept = Vec::new();
    let mut set = false;
    walk_back(
        graph,
        (block, at, register),
        pass,
        |instruction, register| {
            if instruction.flow_control() != FlowControl::Next {
                if !survives_calls(register) {
                    return None;
                }
                if !kept.contains(&register) {
                    kept.push(register);
                }
                return Some(Walk::On(register));
            }
            if !writes_any(info, instruction, &[register]) {
                return Some(Walk::On(register));
            }
            let sets = instruction.op0_kind() == OpKind::Register
                && instruction.op0_register().full_register() == register
                && matches!(
                    info.info(instruction).op0_access(),
                    OpAccess::Write | OpAccess::ReadWrite
                );
            let clears = if bits == 32 {
                // The guard bounds the lower half below the sign bit.
                instruction.op0_register().size() == 4
                    || instruction.code() == Code::Movsxd_r64_rm32
            } else {
                match instruction.code() {
                    Code::Movzx_r32_rm8 | Code::Movzx_r64_rm8 => true,
                    Code::Movzx_r32_rm16 | Code::Movzx_r64_rm16 => bits >= 16,
                    _ => false,
                }
            };
            if sets && clears {
                set = true;
                return Some(Walk::Settled);
            }
            if sets
                && matches!(instruction.code(), Code::Mov_r64_rm64 | Code::Mov_rm64_r64)
                && instruction.op1_kind() == OpKind::Register
            {
                return Some(Walk::On(instruction.op1_register()));
            }
            None
        },
        |block| (!entered_from_outside(graph, block)).then_some(()),
    )?;
    // Paths that all end at calls prove nothing.
    set.then_some(kept)
}

/// The rows the selector admits when every way into `block` is the in-range
/// side of an unsigned comparison with a constant: the highest of the
/// bounds. The compared value is the row index itself or, before a zero
/// extension, at least as much of it as the index keeps, or what the index
/// is computed from ([`Computed`]), or a stack slot from which the index was
/// loaded before, however far away. The compiler repeats the guard of a
/// dispatch that several paths lead to; the readers of one guard refuse such
/// a table. A block between the guard and the dispatch, such as the prologue
/// an early exit comes before, is looked through.
pub(super) fn guarded_rows<'a>(
    graph: &'a FunctionGraph,
    block: &'a Block,
    before: &[InstructionRecord],
    selector: Register,
    calls: Calls,
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'a>,
) -> Option<Guarded> {
    if entered_from_outside(graph, block) {
        return None;
    }
    let mut rows = None;
    let mut reloaded = false;
    let mut from_slot = false;
    let mut kept = Vec::new();
    let mut tried = 0;
    // Each way in, by its last blocks: the first of them may hold the guard.
    let mut ways: Vec<Vec<&Block>> = pass
        .predecessors(graph, block)?
        .into_iter()
        .map(|from| vec![from, block])
        .collect();
    while let Some(way) = ways.pop() {
        tried += 1;
        let (from, next) = (way[0], way[1]);
        pass.spend(way.iter().map(|block| block.instructions.len()).sum())?;
        let Some(guard) = unsigned_branch(from) else {
            let mut ends = false;
            for (at, record) in from.instructions.iter().enumerate() {
                ends |= pass.ends_path(graph, from, at, &decode_any(record)?);
            }
            if ends {
                continue;
            }
            if tried > MAX_WAYS || way.len() > MAX_WAY || entered_from_outside(graph, from) {
                return None;
            }
            let known = ways.len();
            ways.extend(pass.predecessors(graph, from)?.into_iter().map(|earlier| {
                std::iter::once(earlier)
                    .chain(way.iter().copied())
                    .collect()
            }));
            if ways.len() == known {
                return None;
            }
            continue;
        };
        let (mut admitted, side) = guard.admits(next)?;
        // `cmp rax, 10; ja out; jae ten`: a block between that is only a
        // branch on the same comparison admits fewer values still.
        for (at, between) in way[1..way.len() - 1].iter().enumerate() {
            let [only] = between.instructions.as_slice() else {
                break;
            };
            let Some(second) = guard.with_branch(decode_any(only)?) else {
                break;
            };
            if let Some((fewer, same)) = second.admits(way[at + 2])
                && same == side
            {
                admitted = admitted.min(fewer);
            }
        }
        let UnsignedBranch {
            compare_at,
            compare,
            ..
        } = guard;
        let mut copies = Copies::default();
        pass.follow(&mut copies, info, &from.instructions[..compare_at])?;
        let compared = copies.read(&compare, 0)?;
        let behind = &from.instructions[compare_at..from.instructions.len() - 1];
        pass.follow(&mut copies, info, behind)?;
        let between = way[1..way.len() - 1]
            .iter()
            .flat_map(|block| &block.instructions);
        for record in between.chain(before) {
            let instruction = decode_any(record)?;
            if is_jump(&instruction) {
                continue;
            }
            // `syscall` and the like are calls to the decoder too, but the
            // convention says nothing of them.
            let call = instruction.mnemonic() == Mnemonic::Call;
            if call && calls == Calls::KeepRegisters {
                pass.spend(copies.held.len())?;
                copies.step_over_call();
            } else {
                pass.forgot_kept |= call && copies.survive_a_call();
                pass.step(&mut copies, info, &instruction)?;
            }
        }
        let mut index = copies.get(Place::Register(selector));
        // A comparison of the low part bounds the whole register where every
        // instruction that sets it clears the rest.
        if index.id == compared.id
            && index.bits == 64
            && compared.bits < 64
            && compare.op0_kind() == OpKind::Register
        {
            let register = compare.op0_register().full_register();
            let low = (register, compared.bits);
            for register in rest_is_clear(graph, from, compare_at, low, info, pass)? {
                if !kept.contains(&register) {
                    kept.push(register);
                }
            }
            index.bits = compared.bits;
        }
        if let Some(known) = copies.rows(index, compared, admitted, side) {
            rows = rows.max(Some(known));
            for &(id, register) in &copies.kept {
                if (id == index.id || id == compared.id) && !kept.contains(&register) {
                    kept.push(register);
                }
            }
            reloaded |= copies.reread(index, compared);
            continue;
        }
        // A table read over calls keeps nothing in stack slots, and its
        // reader does not record what this proof assumes.
        let (Calls::Forget, Side::Below, Some((Place::Slot(base, slot), 32))) =
            (calls, side, Copies::operand(&compare, 0))
        else {
            return None;
        };
        let ends = (compare_at, before.len());
        let compared = (selector, (base, slot));
        for register in index_from_slot(graph, &way, ends, compared, info, pass)? {
            if !kept.contains(&register) {
                kept.push(register);
            }
        }
        rows = rows.max(Some(admitted));
        from_slot = true;
    }
    rows.filter(|rows| (2..=MAX_GUARDED_ROWS).contains(rows))
        .map(|rows| Guarded {
            rows,
            reloaded,
            from_slot,
            kept,
        })
}

/// The address `register` holds before instruction `at` of `block`, when
/// every path to it that sets the register does so by a `lea` of that
/// address, through moves between registers and to and from the stack; a
/// slot named from the stack pointer is not followed over a call. A path
/// that leaves it undefined (behind a call that overwrites it, or from
/// the entry) is one the graph has and the program does not take, such as
/// the one behind a call not known not to return. So may be a path on which
/// another value stays in the register over a call; without a call, that
/// value reaches the dispatch. Taken for granted, as `SAVED_BASE` of
/// `unguarded` records: that, that a call keeps the registers its convention
/// preserves, and that nothing but the instructions that name a stack slot
/// writes it.
pub(super) fn reaching_address<'a>(
    graph: &'a FunctionGraph,
    block: &'a Block,
    at: usize,
    register: Register,
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'a>,
) -> Option<u64> {
    let mut found = None;
    walk_back(
        graph,
        // With each place, whether a call lies between it and the dispatch.
        (block, at, (Place::Register(register), false)),
        pass,
        |instruction, (place, called)| {
            if instruction.flow_control() != FlowControl::Next {
                let kept = match place {
                    Place::Slot(Register::RBP, _) => true,
                    // Such a slot outlives the call like the others, so the
                    // path may well be taken. It is not followed.
                    Place::Slot(..) => return None,
                    Place::Memory(..) => false,
                    Place::Register(register) => survives_calls(register),
                };
                // No code reads what a call left in another register: the
                // call does not return, or the path is not taken.
                return Some(if kept {
                    Walk::On((place, true))
                } else {
                    Walk::Settled
                });
            }
            let mut copies = Copies::default();
            let held = copies.fresh(place, 64);
            copies.step(info, instruction);
            if copies
                .held
                .iter()
                .any(|known| known.place == place && known.held == held)
            {
                return Some(Walk::On((place, called)));
            }
            // Written here: by a `lea` of an address, or a 64-bit move.
            if instruction.code() == Code::Lea_r64_m && instruction.memory_base() == Register::RIP {
                let address = instruction.memory_displacement64();
                if found.is_some_and(|known| known != address) {
                    return None;
                }
                found = Some(address);
            } else if matches!(instruction.code(), Code::Mov_r64_rm64 | Code::Mov_rm64_r64)
                && Copies::operand(instruction, 0) == Some((place, 64))
                && let Some((source, 64)) = Copies::operand(instruction, 1)
                && !matches!(source, Place::Memory(..))
            {
                return Some(Walk::On((source, called)));
            } else if !called {
                return None;
            }
            Some(Walk::Settled)
        },
        // The entry sets no such register: that path is not taken.
        |_| Some(()),
    )?;
    found
}

pub(super) fn writes_any(
    info: &mut InstructionInfoFactory,
    instruction: &Instruction,
    registers: &[Register],
) -> bool {
    info.info(instruction).used_registers().iter().any(|used| {
        may_write(used.access()) && registers.contains(&used.register().full_register())
    })
}
