//! The bytes a 32-bit call removes, from the stack balance of its caller.
//!
//! Every path to a point of compiled code has the same stack depth, and a
//! return finds the return address on top. Where the depth is known on both
//! sides of a call, the difference is what the callee removed. Where only
//! the depth before it is known, the callee is taken to remove what was
//! pushed for it, as `__stdcall` and `__thiscall` do.

use std::collections::{BTreeMap, HashMap};

use iced_x86::{InstructionInfoFactory, Mnemonic, OpKind, Register};

use super::{CallStep, ESP, InstructionRecord, MAX_STACK_WORDS, State, decode, index_of, transfer};
use crate::analysis::FunctionGraph;

/// Most calls one function is solved for.
const MAX_CALLS: usize = 1024;

/// The step of a call and the bytes of arguments it leaves, or `None` for a
/// call to solve.
type KnownCall<'a> = &'a dyn Fn(&InstructionRecord) -> Option<(CallStep, Option<i64>)>;

/// What the walk knows before an instruction.
#[derive(Clone, Copy)]
pub(super) struct Before {
    /// `State::ebp`.
    pub ebp: Option<i64>,
    /// `State::entry`.
    pub entry: u8,
}

/// A stack depth: an offset from the pointer at entry, or from the one an
/// instruction set to a value that is not followed (`and esp, -8`).
#[derive(Clone, Copy, PartialEq, Eq)]
struct Depth {
    region: u64,
    offset: i64,
}

/// The stack at one point.
#[derive(Clone, Copy)]
struct Stack {
    depth: Depth,
    /// Bytes pushed for a call that is still to come.
    pending: i64,
    /// Bytes of arguments a call left for the caller to remove.
    left: i64,
}

/// What one instruction does to the stack pointer.
#[derive(Clone, Copy)]
enum Step {
    /// Bytes pushed, which may be arguments.
    Push(i64),
    /// A move by a constant that passes no argument.
    Move(i64),
    /// The entry stack pointer plus a constant.
    Set(i64),
    /// A value that is not followed.
    Lost,
    /// A modeled call: the bytes it removes, and those of the arguments it
    /// leaves, when known.
    Call(i64, Option<i64>),
    /// A call to solve.
    Unknown,
}

#[derive(Default)]
struct Block {
    steps: Vec<(u64, Step)>,
    next: Vec<usize>,
    previous: Vec<usize>,
    returns: bool,
    entry: Option<Stack>,
}

/// The bytes each call `call_step` leaves `None` removes, by address, or
/// nothing when no answer balances every path. It gives any other call's step
/// and the bytes of arguments it leaves. `states` has what the walk
/// knows before each instruction.
pub(super) fn solve(
    graph: &FunctionGraph,
    states: &HashMap<u64, Before>,
    call_step: KnownCall<'_>,
) -> Option<BTreeMap<u64, u16>> {
    let mut blocks = read(graph, states, call_step)?;
    let entry = graph
        .blocks
        .iter()
        .position(|block| block.start == graph.entry)?;
    blocks[entry].entry = Some(Stack::at(Depth {
        region: 0,
        offset: 0,
    }));
    let mut solver = Solver {
        blocks,
        before: BTreeMap::new(),
        solved: BTreeMap::new(),
        work: Vec::new(),
    };
    solver.work = (0..solver.blocks.len()).rev().collect();
    let mut left = MAX_CALLS;
    loop {
        solver.settle()?;
        let Some((&address, &(block, stack))) = solver
            .before
            .iter()
            .find(|(address, _)| !solver.solved.contains_key(address))
        else {
            break;
        };
        left = left.checked_sub(1)?;
        solver.solved.insert(address, removed(stack.pending)?);
        solver.work.push(block);
    }
    (!solver.solved.is_empty()).then_some(solver.solved)
}

fn removed(bytes: i64) -> Option<u16> {
    (bytes % 4 == 0 && (0..=i64::from(MAX_STACK_WORDS) * 4).contains(&bytes))
        .then_some(bytes as u16)
}

struct Solver {
    blocks: Vec<Block>,
    /// Calls to solve whose stack before is known, with their block.
    before: BTreeMap<u64, (usize, Stack)>,
    solved: BTreeMap<u64, u16>,
    work: Vec<usize>,
}

impl Solver {
    /// Carry known depths over the blocks both ways until nothing changes.
    /// `None` where two paths disagree.
    fn settle(&mut self) -> Option<()> {
        while let Some(index) = self.work.pop() {
            let after = self.forward(index);
            if let Some(after) = after {
                for next in self.blocks[index].next.clone() {
                    self.enter(next, after)?;
                }
            }
            let end = if self.blocks[index].returns {
                Some(Depth {
                    region: 0,
                    offset: 0,
                })
            } else {
                self.blocks[index]
                    .next
                    .iter()
                    .find_map(|&next| self.blocks[next].entry)
                    .map(|stack| stack.depth)
            };
            if let Some(end) = end {
                self.backward(index, end)?;
            }
        }
        Some(())
    }

    fn enter(&mut self, index: usize, stack: Stack) -> Option<()> {
        match self.blocks[index].entry {
            Some(Stack { depth, .. }) => (depth.region != stack.depth.region
                || depth.offset == stack.depth.offset)
                .then_some(()),
            None => {
                self.blocks[index].entry = Some(stack);
                self.work.extend(self.blocks[index].previous.iter());
                self.work.push(index);
                Some(())
            }
        }
    }

    /// The stack at the block's end, when it is known.
    fn forward(&mut self, index: usize) -> Option<Stack> {
        let block = &self.blocks[index];
        let mut state = block.entry;
        for &(address, step) in &block.steps {
            state = match (step, state) {
                (Step::Set(offset), _) => Some(Stack::at(Depth { region: 0, offset })),
                (Step::Lost, _) => Some(Stack::at(Depth {
                    region: address,
                    offset: 0,
                })),
                (_, None) => None,
                (Step::Push(bytes), Some(stack)) => Some(Stack {
                    depth: stack.depth.plus(-bytes),
                    pending: stack.pending + bytes,
                    ..stack
                }),
                (Step::Move(bytes), Some(stack)) => Some(stack.moved(bytes)),
                (Step::Call(bytes, left), Some(stack)) => Some(stack.called(bytes, left)),
                (Step::Unknown, Some(stack)) => {
                    self.before.insert(address, (index, stack));
                    self.solved
                        .get(&address)
                        .map(|&bytes| stack.called(i64::from(bytes), None))
                }
            };
        }
        state
    }

    fn backward(&mut self, index: usize, mut depth: Depth) -> Option<()> {
        for at in (0..self.blocks[index].steps.len()).rev() {
            let (address, step) = self.blocks[index].steps[at];
            depth = match step {
                Step::Push(bytes) => depth.plus(bytes),
                Step::Move(bytes) | Step::Call(bytes, _) => depth.plus(-bytes),
                Step::Set(_) | Step::Lost => return Some(()),
                Step::Unknown => match self.solved.get(&address) {
                    Some(&bytes) => depth.plus(-i64::from(bytes)),
                    None => {
                        if let Some((_, before)) = self.before.get(&address)
                            && before.depth.region == depth.region
                        {
                            let bytes = removed(depth.offset - before.depth.offset)?;
                            self.solved.insert(address, bytes);
                            self.work.push(index);
                        }
                        return Some(());
                    }
                },
            };
        }
        if self.blocks[index].entry.is_none() {
            self.enter(index, Stack::at(depth))?;
        }
        Some(())
    }
}

impl Stack {
    fn at(depth: Depth) -> Self {
        Self {
            depth,
            pending: 0,
            left: 0,
        }
    }

    /// After a move that passes nothing: what a call left goes first.
    fn moved(self, bytes: i64) -> Self {
        let depth = self.depth.plus(bytes);
        if bytes < 0 {
            return Self::at(depth);
        }
        let left = bytes.min(self.left);
        Self {
            depth,
            pending: (self.pending - (bytes - left)).max(0),
            left: self.left - left,
        }
    }

    /// After a call that removes `bytes` and leaves `left`: the arguments
    /// pushed for it when it removes nothing and `left` is not known.
    fn called(self, bytes: i64, left: Option<i64>) -> Self {
        let left = left.unwrap_or(if bytes == 0 { self.pending } else { 0 });
        Self {
            depth: self.depth.plus(bytes),
            pending: (self.pending - bytes - left).max(0),
            left: self.left + left,
        }
    }
}

impl Depth {
    fn plus(self, bytes: i64) -> Self {
        Self {
            offset: self.offset + bytes,
            ..self
        }
    }
}

fn read(
    graph: &FunctionGraph,
    states: &HashMap<u64, Before>,
    call_step: KnownCall<'_>,
) -> Option<Vec<Block>> {
    let starts: HashMap<u64, usize> = (0..)
        .zip(&graph.blocks)
        .map(|(index, block)| (block.start, index))
        .collect();
    let mut factory = InstructionInfoFactory::new();
    let mut blocks: Vec<Block> = Vec::with_capacity(graph.blocks.len());
    for block in &graph.blocks {
        let mut read = Block {
            next: block
                .successors
                .iter()
                .filter_map(|next| starts.get(next).copied())
                .collect(),
            ..Block::default()
        };
        for record in &block.instructions {
            // A block the walk does not reach says nothing.
            let Some(state) = states.get(&record.address) else {
                break;
            };
            if record.flow == "return" {
                read.returns = true;
                break;
            }
            if let Some(step) = step_of(
                &mut factory,
                record,
                state,
                block.start == graph.entry,
                call_step,
            )? {
                read.steps.push((record.address, step));
            }
        }
        blocks.push(read);
    }
    for index in 0..blocks.len() {
        for next in blocks[index].next.clone() {
            blocks[next].previous.push(index);
        }
    }
    Some(blocks)
}

/// What `record`, in the block of the function's entry or not, does to the stack pointer, read from the walk's own
/// transfer with a stack and a frame pointer far apart.
fn step_of(
    factory: &mut InstructionInfoFactory,
    record: &InstructionRecord,
    before: &Before,
    prologue: bool,
    call_step: KnownCall<'_>,
) -> Option<Option<Step>> {
    const FRAME: i64 = 1 << 40;
    let instruction = decode(record)?;
    if record.flow == "call" || record.flow == "indirect_call" {
        return Some(Some(match call_step(record) {
            None => Step::Unknown,
            Some((CallStep::Pops(bytes), left)) => Step::Call(bytes, left),
            Some((CallStep::Frame { esp, .. }, _)) => Step::Move(esp),
            Some((CallStep::Unknown, _)) => Step::Lost,
        }));
    }
    let mut after = State {
        ebp: Some(FRAME),
        ..State::entry()
    };
    transfer(
        factory,
        &mut after,
        &instruction,
        None,
        &|_| false,
        record.address,
    );
    Some(match after.esp {
        None => Some(Step::Lost),
        Some(0) => None,
        Some(-4) if instruction.mnemonic() == Mnemonic::Push => {
            let register = (instruction.op0_kind() == OpKind::Register)
                .then(|| index_of(instruction.op0_register()))
                .flatten();
            // A register still holding its entry value is saved, or pushed
            // to make room.
            let saved = register
                .is_some_and(|index| index != ESP && before.entry & (1 << index) != 0)
                && instruction.op0_register() != Register::EDX
                && instruction.op0_register() != Register::EAX;
            Some(if saved { Step::Move(-4) } else { Step::Push(4) })
        }
        // Room for a floating-point argument.
        Some(bytes @ (-16 | -8)) if !prologue => Some(Step::Push(-bytes)),
        Some(bytes) if bytes < FRAME / 2 => Some(Step::Move(bytes)),
        Some(bytes) => Some(match before.ebp {
            Some(ebp) => Step::Set(ebp + bytes - FRAME),
            None => Step::Lost,
        }),
    })
}
