//! Whether a function of unoptimized code returns a value.
//!
//! An unoptimized compiler translates each statement on its own: `return x;`
//! sets the result register and goes to the epilogue, so where a function
//! returns a value, setting it is the last thing every path does. A path
//! that reaches the epilogue straight from a store, a test or the `nop` of
//! a bare `return;` returns nothing, and then neither does the function.
//! What the register holds there is left over from the last statement. Three
//! endings say nothing where another path sets a result: a `nop`, which may
//! end a conditional expression, a store of the result register itself
//! (`return x = f();`) and a test of it (`return x ? x : y;`). A store of
//! what was just computed from it leaves the old value: `return n++;`.
//!
//! In any code, a function that checks its stack canary in the result
//! register returns nothing in it.

use super::cleared_returns::Cleared;
use super::emit::source_returns::unoptimized_frame;
use crate::ir::{CallConvention, Effect, FunctionIr, InstructionIr, IrBlock, Location, Value};
use crate::ssa::{Variable, effect_variables};

/// Blocks followed back from a return.
const MAX_BLOCKS: usize = 8;
const ARGUMENTS: [&str; 10] = [
    "rdi", "rsi", "rdx", "rcx", "r8", "r9", "arm_r0", "arm_r1", "arm_r2", "arm_r3",
];
const RESULTS: [&str; 2] = ["rax", "arm_r0"];
/// The registers an epilogue writes: the frame's and the preserved ones.
const EPILOGUE: [&str; 17] = [
    "rsp", "rbp", "rbx", "r12", "r13", "r14", "r15", "arm_r13", "arm_r14", "arm_r4", "arm_r5",
    "arm_r6", "arm_r7", "arm_r8", "arm_r9", "arm_r10", "arm_r11",
];
/// `sub rax, fs:[0x28]` and `xor rax, fs:[0x28]`.
const CANARY_IN_RAX: [&str; 2] = ["64482b042528000000", "644833042528000000"];
/// `nop` of x86, Thumb and ARM.
const NOPS: [&str; 3] = ["90", "00bf", "00f020e3"];

/// What the paths to the returns of a function end with.
#[derive(Default)]
struct Paths {
    /// Some path writes the result register last (a call may do so without
    /// a result, and says nothing).
    sets: bool,
    /// Some path sets no result.
    unset: bool,
    /// Some path ends with a `nop` at the end of its block, or with a store
    /// or a test of the result register.
    marked: bool,
    /// The stack canary is checked in RAX, which holds no result then.
    canary: bool,
    /// Some path ends with a `nop` and then takes the frame down, which no
    /// optimizing compiler leaves.
    nop: bool,
}

/// The return instructions of `ir` when it returns nothing, each with the
/// result registers that hold none.
pub(super) fn find(
    ir: &FunctionIr,
    convention: Option<CallConvention>,
) -> impl Iterator<Item = (u64, Cleared)> {
    let paths = paths(ir, convention);
    let none = paths.unset || paths.nop;
    let cleared = Cleared {
        integer: none || paths.canary,
        float: none,
    };
    returns(ir)
        .filter(move |_| cleared.integer)
        .filter_map(move |block| Some((block.instructions.last()?.address, cleared)))
}

/// Whether `ir` sets a result for its callers.
pub(super) fn sets_result(ir: &FunctionIr, convention: Option<CallConvention>) -> bool {
    let paths = paths(ir, convention);
    paths.sets && !(paths.unset || paths.nop || paths.canary)
}

fn returns(ir: &FunctionIr) -> impl Iterator<Item = &IrBlock> {
    ir.blocks.iter().filter(|block| {
        block.instructions.last().is_some_and(|last| {
            last.effects
                .iter()
                .any(|effect| matches!(effect, Effect::Return { .. } | Effect::Arm32Return { .. }))
        })
    })
}

fn paths(ir: &FunctionIr, convention: Option<CallConvention>) -> Paths {
    let mut paths = Paths::default();
    if !matches!(
        convention,
        Some(CallConvention::SysvAmd64 | CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp)
    ) {
        return paths;
    }
    for block in returns(ir) {
        let end = block.instructions.len() - 1;
        // `pop {r7, pc}` takes the frame down itself.
        let frame = block.instructions[end]
            .effects
            .iter()
            .filter_map(|effect| effect_variables(effect, ir.schema_version))
            .any(|(_, written)| written.iter().any(is_arm_stack_pointer));
        follow(ir, block, end, 0, frame, &mut paths);
    }
    let ends = paths.sets || paths.unset || paths.marked;
    if ends && !unoptimized_frame(ir, convention, &ARGUMENTS, true) {
        (paths.sets, paths.unset, paths.marked) = (false, false, false);
    }
    paths.unset |= paths.marked && !paths.sets;
    paths.nop &= !paths.sets;
    paths
}

fn is_arm_stack_pointer(variable: &Variable) -> bool {
    matches!(variable, Variable::Register { root } if root == "arm_r13")
}

/// Find what the paths to the instruction at `end` of `block` do last, with
/// only the epilogue in between, which took down a `frame` so far.
fn follow(
    ir: &FunctionIr,
    block: &IrBlock,
    end: usize,
    depth: usize,
    mut frame: bool,
    paths: &mut Paths,
) {
    let schema = ir.schema_version;
    let mut rest = &block.instructions[..end];
    while let Some((last, before)) = rest.split_last() {
        rest = if checks_canary(last) {
            if CANARY_IN_RAX.contains(&last.bytes.as_str()) {
                paths.canary = true;
            }
            // The check loads the canary first.
            before.split_last().map_or(before, |(_, before)| before)
        } else {
            match step(last, schema) {
                Step::Epilogue => {
                    frame = true;
                    before
                }
                // One that ends a block may only align the next.
                Step::Nop if end == block.instructions.len() => return paths.marked = true,
                Step::Nop if frame => return paths.nop = true,
                Step::Nop => return,
                Step::Statement if before.last().is_some_and(|set| steps_result(set, schema)) => {
                    return paths.sets = true;
                }
                Step::Statement => return paths.unset = true,
                Step::Kept => return paths.marked = true,
                Step::Result => return paths.sets = true,
                Step::Other => return,
            }
        };
    }
    if depth == MAX_BLOCKS {
        return;
    }
    for from in &ir.blocks {
        let Some((last, before)) = from.instructions.split_last() else {
            continue;
        };
        if !from.successors.contains(&block.start) {
            continue;
        }
        let jump = last.effects.iter().find_map(|effect| match effect {
            Effect::Branch { condition, .. } => Some(condition.is_some()),
            _ => None,
        });
        match jump {
            // A test that leads straight to the epilogue.
            Some(true) if !before.last().is_some_and(checks_canary) => {
                match before.last().and_then(|test| registers(test, schema)) {
                    Some((read, _)) if read.iter().any(is_result) => paths.marked = true,
                    _ => paths.unset = true,
                }
            }
            Some(_) => follow(ir, from, before.len(), depth + 1, frame, paths),
            None => follow(ir, from, before.len() + 1, depth + 1, frame, paths),
        }
    }
}

/// `sub reg, fs:[0x28]` or `xor reg, fs:[0x28]`.
fn checks_canary(instruction: &InstructionIr) -> bool {
    let bytes = instruction.bytes.as_str();
    (bytes.starts_with("64482b") || bytes.starts_with("644833")) && bytes.ends_with("2528000000")
}

fn is_result(variable: &Variable) -> bool {
    matches!(variable, Variable::Register { root } if RESULTS.contains(&root.as_str()))
}

/// What an instruction reads and writes.
fn registers(instruction: &InstructionIr, schema: u32) -> Option<(Vec<Variable>, Vec<Variable>)> {
    let mut all = (Vec::new(), Vec::new());
    for effect in &instruction.effects {
        let (read, written) = effect_variables(effect, schema)?;
        all.0.extend(read);
        all.1.extend(written);
    }
    Some(all)
}

/// `lea edx, [rax + 1]`.
fn steps_result(instruction: &InstructionIr, schema: u32) -> bool {
    registers(instruction, schema).is_some_and(|(read, written)| {
        matches!(read.as_slice(), [one] if is_result(one))
            && matches!(written.as_slice(), [one @ Variable::Register { .. }] if !is_result(one))
    })
}

enum Step {
    /// Takes the frame down or restores a register.
    Epilogue,
    Nop,
    /// Ends a statement and leaves no value in a register.
    Statement,
    /// Stores the result register, which keeps the value.
    Kept,
    /// Writes the result register alone.
    Result,
    Other,
}

fn step(instruction: &InstructionIr, schema: u32) -> Step {
    if NOPS.contains(&instruction.bytes.as_str())
        && matches!(instruction.effects[..], [] | [Effect::Nop])
    {
        return Step::Nop;
    }
    let mut writes = Vec::new();
    for effect in &instruction.effects {
        if !matches!(effect, Effect::Write { .. } | Effect::Flags { .. }) {
            return Step::Other;
        }
        let Some((_, written)) = effect_variables(effect, schema) else {
            return Step::Other;
        };
        writes.extend(written);
    }
    let stores = writes.contains(&Variable::Memory);
    let registers: Vec<&str> = writes
        .iter()
        .filter_map(|variable| match variable {
            Variable::Register { root } => Some(root.as_str()),
            _ => None,
        })
        .collect();
    let kept = instruction.effects.iter().any(|effect| {
        matches!(effect, Effect::Write { value: Value::Read { location }, .. }
            if matches!(location.as_ref(), Location::Register { slice }
                if RESULTS.contains(&slice.root.as_str())))
    });
    match (stores, registers.as_slice()) {
        (true, []) if kept => Step::Kept,
        (true, []) => Step::Statement,
        (false, [root]) if RESULTS.contains(root) => Step::Result,
        (false, [_, ..]) if registers.iter().all(|root| EPILOGUE.contains(root)) => Step::Epilogue,
        _ => Step::Other,
    }
}
