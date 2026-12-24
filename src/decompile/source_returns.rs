//! Returns where an unoptimized frame has them (the source-returns layer,
//! `PassSet::SOURCE_RETURNS`, profile bit 42).
//!
//! A compiler that does not optimize translates each statement on its own,
//! in source order, and keeps every variable in the frame. It never copies
//! a block and never merges two, so the blocks of such a function are the
//! statements its source wrote, where the source wrote them. GCC at `-O0`
//! makes one epilogue for the whole function and reaches it from each
//! `return`: `return x;` is a block that sets the return register and
//! jumps (or falls) to the epilogue, a void `return;` is a block that holds
//! a `nop` (the statement's place) and goes on to the epilogue, and the end
//! of a void function's body, or an `if` around the rest of it, goes to the
//! epilogue directly. The arm of an `if` is the code its test falls through
//! to; a test whose arm is only a jump jumps to the arm's target instead
//! (`if (c) return;` jumps to the `nop`).
//!
//! The layout (`emit::Builder`) normally prints a short tail of the
//! function again wherever it is reached, joins returns whose arms meet,
//! and nests the smaller arm of a branch. For a frame with the evidence of
//! unoptimized code (`unoptimized_frame`) this layer lays the function out
//! as the binary has it instead (`reshape`):
//!
//! * Only the bare epilogue is printed again where it is reached: the block
//!   that returns and the blocks before it that print nothing and only jump
//!   on to it (a folded stack canary check).
//! * A block that jumps to the epilogue and sets the returned value (or
//!   prints nothing) is a `return` where it stands and ends its path. Where
//!   several places reach one, they are a chain of tests (`if (a || b)
//!   return v;`): it is copied under each test, and the text prints the
//!   copies once; reached from several places otherwise, it is where they
//!   meet. A block that only leaves the function some other way (an error
//!   path ending in a call that does not return) is copied under a chain of
//!   tests that reaches it in the same way.
//! * A void return's `nop` block is a `return;` where it stands and is
//!   printed again at each jump to it. It and the epilogue are where paths
//!   that reach them directly meet: `if (c) x = 0; return;`, or an `if`
//!   that wraps the rest of a void function. An arm that is only the jump
//!   to a `nop` block the other arm does not reach is `if (c) return;`.
//! * No other block with statements is printed twice: a region is copied
//!   only as the other arm of a short-circuit condition, which the text
//!   prints once, and a short block that jumps on only when it prints
//!   nothing. Guard clauses are not moved first, and no return is hoisted
//!   out of the arms that print it.
//! * Where the arms of a branch never meet, the arm nested under the test
//!   is a return printed again where several places reach it, else the arm
//!   the branch falls through to, else a bare return.
//!
//! Every path runs the same blocks in the same order as before: the layer
//! only changes which blocks are printed again and which arm is nested, as
//! the readability layer's choices do.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    CallConvention, ControlTarget, Effect, FunctionIr, IrBlock, Location, RegisterSlice, Value,
};
use crate::ssa::Variable;

use super::{Graph, Kind, Plan, common_dominator, ends_function};
use crate::decompile::dom::NONE;
use crate::decompile::hir::{BlockId, Fate, Function, Op, Terminator};
use crate::decompile::limits::{Budget, LimitHit};

/// `endbr64` and `endbr32`, which may come before the prologue.
const END_BRANCH: [&str; 2] = ["f30f1efa", "f30f1efb"];
/// `push rbp` (and `push ebp`).
const PUSH_FRAME_POINTER: &str = "55";
/// `mov rbp, rsp` in its two encodings.
const SET_RBP: [&str; 2] = ["4889e5", "488bec"];
/// `mov ebp, esp` in its two encodings.
const SET_EBP: [&str; 2] = ["89e5", "8bec"];

/// Registers whose value may flow from one block into another in an
/// unoptimized frame: the stack and frame pointers, which address the
/// frame, and the registers that carry a returned value to the epilogue
/// (or a conditional expression's value to where it is stored).
const CARRIED_X64: [&str; 7] = ["rsp", "rbp", "rip", "rax", "rdx", "xmm0", "xmm1"];
const CARRIED_X86: [&str; 5] = ["esp", "ebp", "eip", "eax", "edx"];
/// The stack, frame and instruction pointers, which address the frame.
const FRAME: [&str; 7] = ["rsp", "rbp", "rip", "esp", "ebp", "eip", "arm_r13"];
/// Registers a call preserves; a call defines the others.
const PRESERVED_SYSV: [&str; 7] = ["rbx", "rbp", "rsp", "r12", "r13", "r14", "r15"];
const PRESERVED_MICROSOFT: [&str; 9] = [
    "rbx", "rbp", "rsp", "rsi", "rdi", "r12", "r13", "r14", "r15",
];
const PRESERVED_X86: [&str; 5] = ["ebx", "ebp", "esp", "esi", "edi"];
const PRESERVED_ARM: [&str; 10] = [
    "arm_r4", "arm_r5", "arm_r6", "arm_r7", "arm_r8", "arm_r9", "arm_r10", "arm_r11", "arm_r13",
    "arm_r14",
];
/// A conditional expression's value is computed in any of R0 to R3.
const CARRIED_ARM: [&str; 11] = [
    "arm_r13", "arm_r14", "arm_r15", "arm_r7", "arm_r11", "arm_r0", "arm_r1", "arm_r2", "arm_r3",
    "arm_d0", "arm_d7",
];
const FRAME_BASES: [&str; 5] = ["rsp", "rbp", "arm_r13", "arm_r7", "arm_r11"];
/// Registers that hold modes, not values.
const STATE: [&str; 2] = ["mxcsr", "arm_fpscr"];
/// `cmp rsp, r11`, the test of the loop that touches each page of a large
/// frame.
const PROBES_STACK: &str = "4c39dc";
/// Blocks followed back from the return through blocks that only jump on.
const MAX_EPILOGUE_BLOCKS: usize = 8;

/// The frame pointer set at entry. A saved RBP puts the base eight bytes
/// below entry RSP. A push alone (including an alignment push) is insufficient.
fn frame_pointer(entry: &IrBlock) -> Option<&str> {
    let mut prologue = entry
        .instructions
        .iter()
        .map(|insn| insn.bytes.as_str())
        .skip_while(|bytes| END_BRANCH.contains(bytes));
    if prologue.next() != Some(PUSH_FRAME_POINTER) {
        return None;
    }
    prologue.next()
}

pub(crate) fn sets_rbp(ir: &FunctionIr) -> bool {
    ir.blocks
        .iter()
        .find(|block| block.start == ir.entry)
        .and_then(frame_pointer)
        .is_some_and(|bytes| SET_RBP.contains(&bytes))
}

/// Whether the function's frame has the evidence of code built without
/// optimization, on x86:
/// - an entry that sets up the frame pointer (`push rbp; mov rbp, rsp`,
///   after an end-branch marker if there is one) and reads its register
///   parameters only to store them to the frame (`spills_parameters`);
/// - no register that carries a value from one block into another other
///   than the stack and frame pointers and the return registers;
/// - no value a test read used again after the test, except by a block
///   that only tests again or jumps through a table by it, and no call's
///   result returned as it came by a block a test of it leads to;
/// - one body from the entry on, which no jump leaves for another function.
///
/// Unoptimized code keeps every variable, parameters included, in the frame
/// and reloads it in each statement: no other register is live where a
/// block starts, a test uses up what it loaded, and code is never moved
/// away (a cold part) or shared (a tail call). An optimizing compiler, even
/// one that keeps the frame pointer, keeps arguments and values in
/// registers: it tests or moves a parameter where it came, keeps a tested
/// value for after the test, moves rarely run code away, or jumps to the
/// function it calls last.
pub(crate) fn unoptimized_frame(
    ir: &FunctionIr,
    convention: Option<CallConvention>,
    params: &[&str],
    read_back: bool,
) -> bool {
    let Some(entry) = ir.blocks.iter().find(|block| block.start == ir.entry) else {
        return false;
    };
    let read_back = read_back && reads_back(ir);
    let arm = matches!(
        convention,
        Some(CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp)
    );
    let wide = match frame_pointer(entry) {
        Some(bytes) if SET_RBP.contains(&bytes) => true,
        Some(bytes) if SET_EBP.contains(&bytes) => false,
        _ if read_back
            && (arm
                || matches!(
                    convention,
                    Some(CallConvention::SysvAmd64 | CallConvention::MicrosoftX64)
                )) =>
        {
            true
        }
        _ => return false,
    };
    let preserved: &[&str] = match (wide, convention) {
        (false, _) => &PRESERVED_X86,
        (true, Some(CallConvention::MicrosoftX64)) => &PRESERVED_MICROSOFT,
        (true, _) if arm => &PRESERVED_ARM,
        (true, _) => &PRESERVED_SYSV,
    };
    // Where a slot read back is what tells the code is not optimized, no
    // parameter may stay in a register.
    let kept: &[&str] = if read_back { preserved } else { &[] };
    if !spills_parameters(entry, params, kept, ir.schema_version) {
        return false;
    }
    // One body from the entry on: no block before it (a cold part), and no
    // jump out of it to another function (a tail call).
    let starts: BTreeSet<u64> = ir.blocks.iter().map(|block| block.start).collect();
    let leaves = ir.blocks.iter().any(|block| {
        block.start < ir.entry
            || block.instructions.iter().any(|insn| {
                insn.effects.iter().any(|effect| {
                    matches!(
                        effect,
                        Effect::Branch {
                            target: ControlTarget::Direct { address },
                            condition: None,
                        } if !starts.contains(address)
                    )
                })
            })
    });
    if leaves {
        return false;
    }
    let returned: &str = match wide {
        _ if arm => "arm_r0",
        true => "rax",
        false => "eax",
    };
    // What each conditional branch tested, by the blocks it leads to, and
    // the blocks a branch leads to after testing a call's result as it came.
    let mut tested: BTreeMap<u64, BTreeSet<String>> = BTreeMap::new();
    let mut call_tested: BTreeSet<u64> = BTreeSet::new();
    for block in &ir.blocks {
        let conditional = block.instructions.last().is_some_and(|insn| {
            insn.effects.iter().any(|effect| {
                matches!(
                    effect,
                    Effect::Branch {
                        condition: Some(_),
                        ..
                    }
                )
            })
        });
        if !conditional {
            continue;
        }
        let mut read: BTreeSet<String> = BTreeSet::new();
        // Whether the returned register holds a call's result, and whether
        // the last test read it so.
        let (mut result, mut result_tested) = (false, false);
        for effect in block.instructions.iter().flat_map(|insn| &insn.effects) {
            match effect {
                Effect::Call { .. } | Effect::AbiCall { .. } => result = true,
                Effect::Write {
                    destination: Location::Register { slice },
                    ..
                } if slice.root.to_string() == returned => result = false,
                _ => {}
            }
            if let Effect::Flags { .. } = effect {
                // The last test decides the branch.
                read.clear();
                // The stack and frame pointers only address the frame.
                if let Some((reads, _)) = effect_registers(effect, ir.schema_version) {
                    read.extend(reads.into_iter().filter_map(|variable| match variable {
                        Variable::Register { root } if !FRAME.contains(&root.as_str()) => {
                            Some(root)
                        }
                        _ => None,
                    }));
                }
                result_tested = result && read.contains(returned);
            }
        }
        for &successor in &block.successors {
            tested
                .entry(successor)
                .or_default()
                .extend(read.iter().cloned());
            if result_tested {
                call_tested.insert(successor);
            }
        }
    }
    let carried: &[&str] = match wide {
        _ if arm => &CARRIED_ARM,
        true => &CARRIED_X64,
        false => &CARRIED_X86,
    };
    ir.blocks
        .iter()
        .filter(|block| block.start != ir.entry)
        .all(|block| {
            // What a test before the block read, unless the block only
            // tests again or jumps through a table by it (a dispatch on one
            // value, such as a switch on `x - 7`).
            let effects = || block.instructions.iter().flat_map(|insn| &insn.effects);
            let dispatches = effects().all(|effect| {
                matches!(
                    effect,
                    Effect::Flags { .. } | Effect::Branch { .. } | Effect::Nop
                )
            }) || effects().any(|effect| {
                matches!(
                    effect,
                    Effect::Branch {
                        target: ControlTarget::Indirect { .. },
                        ..
                    }
                )
            });
            let used_up: BTreeSet<String> = match tested.get(&block.start) {
                Some(read) if !dispatches => read.clone(),
                _ => BTreeSet::new(),
            };
            // A block that returns a call's result the test before it read,
            // as it came: an unoptimized compiler stores a result it keeps
            // and marks a return statement with a `nop`.
            let marked = block.instructions.first().is_some_and(|insn| {
                insn.effects
                    .iter()
                    .all(|effect| matches!(effect, Effect::Nop))
            });
            let keeps_result = call_tested.contains(&block.start) && !marked;
            // The registers the block itself wrote so far, and whether a
            // call (which defines every register it does not preserve) ran.
            let mut defined: BTreeSet<String> = BTreeSet::new();
            let mut called = false;
            for insn in &block.instructions {
                // An instruction reads the state on entry; its writes are
                // seen from the next one on. A zeroing idiom reads nothing.
                let mut written: Vec<Variable> = Vec::new();
                let mut calls = false;
                let zeroes = !arm && zeroing_idiom(insn.bytes.as_str());
                for effect in &insn.effects {
                    let Some((reads, writes)) = effect_registers(effect, ir.schema_version) else {
                        return false;
                    };
                    for variable in reads.iter().filter(|_| !zeroes) {
                        let Variable::Register { root } = variable else {
                            continue;
                        };
                        // A `register` variable, half of an expression with a
                        // conditional in it, or what holds no variable.
                        if read_back
                            && (preserved.contains(&root.as_str())
                                || STATE.contains(&root.as_str())
                                || insn.bytes.as_str() == PROBES_STACK
                                || stores_whole(effect, root))
                        {
                            continue;
                        }
                        let set_here = defined.contains(root)
                            || (called && !preserved.contains(&root.as_str()));
                        if !set_here
                            && (used_up.contains(root.as_str())
                                || !carried.contains(&root.as_str()))
                        {
                            return false;
                        }
                    }
                    if keeps_result
                        && matches!(effect, Effect::Return { .. })
                        && !(defined.contains(returned) || called)
                    {
                        return false;
                    }
                    calls |= matches!(
                        effect,
                        Effect::Call { .. } | Effect::AbiCall { .. } | Effect::Opaque { .. }
                    );
                    written.extend(writes);
                }
                called |= calls;
                for variable in written {
                    if let Variable::Register { root } = variable {
                        defined.insert(root);
                    }
                }
            }
            true
        })
}

/// Whether an instruction stores to a frame slot that the next one reads:
/// one statement ends with a variable the next begins with. An optimizing
/// compiler uses the register it has just stored.
fn reads_back(ir: &FunctionIr) -> bool {
    let load = |value: &Value| {
        let value = match value {
            Value::Extend { value, .. } => value,
            other => other,
        };
        match value {
            Value::Read { location } => match location.as_ref() {
                Location::Memory { address, .. } => Some(address.clone()),
                Location::Register { .. } => None,
            },
            _ => None,
        }
    };
    ir.blocks.iter().any(|block| {
        block.instructions.windows(2).any(|pair| {
            pair[0].effects.iter().any(|effect| {
                let Effect::Write {
                    destination: Location::Memory { address, .. },
                    ..
                } = effect
                else {
                    return false;
                };
                address.index.is_none()
                    && address
                        .base
                        .as_ref()
                        .is_some_and(|base| FRAME_BASES.contains(&base.root.as_str()))
                    && pair[1].effects.iter().any(|next| match next {
                        Effect::Write { value, .. } => load(value).as_ref() == Some(address),
                        Effect::Flags { left, .. } => load(left).as_ref() == Some(address),
                        _ => false,
                    })
            })
        })
    })
}

/// Whether `effect` stores register `root` as it came: the registers a
/// variadic function saves on entry.
fn stores_whole(effect: &Effect, root: &str) -> bool {
    matches!(effect, Effect::Write {
        destination: Location::Memory { .. },
        value: Value::Read { location },
        ..
    } if root.starts_with("xmm")
        && matches!(location.as_ref(), Location::Register { slice } if slice.root == root))
}

/// Whether nothing in the entry block before its first call reads a
/// register parameter but a store of it to memory, directly (`mov [rbp-8],
/// rdi`) or through a register it is first copied to (`mov eax, edi; mov
/// [rbp-4], al`): an unoptimized compiler stores every parameter to the
/// frame first and reads it from there. An optimizing one tests, moves or
/// computes with it where it came. A parameter written before it is read
/// was none (the calls' inferred arguments only supposed it).
///
/// Copying one to a register of `kept` keeps it there.
fn spills_parameters(entry: &IrBlock, params: &[&str], kept: &[&str], schema: u32) -> bool {
    // Each parameter not stored yet, and the registers holding a copy.
    let mut pending: BTreeSet<&str> = params.iter().copied().collect();
    let mut copies: Vec<(String, &str)> = Vec::new();
    for insn in &entry.instructions {
        if insn.effects.iter().any(|effect| {
            matches!(
                effect,
                Effect::Call { .. } | Effect::AbiCall { .. } | Effect::Opaque { .. }
            )
        }) {
            return true;
        }
        for effect in &insn.effects {
            let read = |value: &Value| match value {
                Value::Read { location } => match location.as_ref() {
                    Location::Register { slice } => Some(slice.root.to_string()),
                    Location::Memory { .. } => None,
                },
                _ => None,
            };
            match effect {
                Effect::Write {
                    destination: Location::Memory { .. },
                    value,
                    ..
                } if read(value)
                    .is_some_and(|root| parameter_held(&root, &pending, &copies).is_some()) =>
                {
                    if let Some(param) =
                        read(value).and_then(|root| parameter_held(&root, &pending, &copies))
                    {
                        pending.remove(param);
                    }
                    continue;
                }
                Effect::Write {
                    destination: Location::Register { slice },
                    value,
                    ..
                } if read(value)
                    .is_some_and(|root| parameter_held(&root, &pending, &copies).is_some()) =>
                {
                    if let Some(param) =
                        read(value).and_then(|root| parameter_held(&root, &pending, &copies))
                    {
                        let copy = slice.root.to_string();
                        if kept.contains(&copy.as_str()) {
                            return false;
                        }
                        pending.remove(copy.as_str());
                        copies.retain(|(other, _)| *other != copy);
                        copies.push((copy, param));
                    }
                    continue;
                }
                _ => {}
            }
            let Some((reads, writes)) = effect_registers(effect, schema) else {
                return false;
            };
            let touched = |variable: &Variable| match variable {
                Variable::Register { root } => parameter_held(root, &pending, &copies).is_some(),
                _ => false,
            };
            if reads.iter().any(touched) {
                return false;
            }
            for variable in &writes {
                if let Variable::Register { root } = variable {
                    pending.remove(root.as_str());
                    copies.retain(|(copy, _)| copy != root);
                }
            }
        }
    }
    true
}

/// The parameter `root` holds: one not stored yet, or the one a copy in
/// `root` came from (`spills_parameters`).
fn parameter_held<'p>(
    root: &str,
    pending: &BTreeSet<&'p str>,
    copies: &[(String, &'p str)],
) -> Option<&'p str> {
    pending.get(root).copied().or_else(|| {
        copies
            .iter()
            .find(|(copy, _)| copy == root)
            .map(|(_, param)| *param)
    })
}

/// Whether an instruction's bytes are a zeroing idiom, whose result is zero
/// whatever its register held: `xor` or `sub` of a general register with
/// itself, or `pxor`, `xorps` or `xorpd` of an XMM register with itself.
fn zeroing_idiom(text: &str) -> bool {
    if text.len() > 10 || text.len() % 2 != 0 {
        return false;
    }
    let Some(bytes) = (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(text.get(at..at + 2)?, 16).ok())
        .collect::<Option<Vec<u8>>>()
    else {
        return false;
    };
    // A REX prefix must extend both operands alike.
    let rex_same = |rex: u8| (0x40..=0x4f).contains(&rex) && (rex >> 2) & 1 == rex & 1;
    let same = |modrm: u8| modrm >> 6 == 3 && (modrm >> 3) & 7 == modrm & 7;
    match bytes.as_slice() {
        [0x31 | 0x33 | 0x29 | 0x2b, modrm] => same(*modrm),
        [rex, 0x31 | 0x33 | 0x29 | 0x2b, modrm] => rex_same(*rex) && same(*modrm),
        [0x66, 0x0f, 0xef | 0x57, modrm] | [0x0f, 0x57, modrm] => same(*modrm),
        [0x66, rex, 0x0f, 0xef | 0x57, modrm] | [rex, 0x0f, 0x57, modrm] => {
            rex_same(*rex) && same(*modrm)
        }
        _ => false,
    }
}

/// The registers one effect reads and writes, as the SSA builder takes
/// them, except that a call reads only its target (its argument registers
/// are the convention's, whether or not the caller set them) and a write
/// of part of a register does not read the rest of it (the old bits are
/// kept, not used).
fn effect_registers(effect: &Effect, schema: u32) -> Option<(BTreeSet<Variable>, Vec<Variable>)> {
    match effect {
        Effect::Call { target } | Effect::AbiCall { target, .. } => match target {
            ControlTarget::Indirect { value } => {
                let call = Effect::Call {
                    target: ControlTarget::Indirect {
                        value: value.clone(),
                    },
                };
                crate::ssa::effect_variables(&call, schema).map(|(reads, _)| (reads, Vec::new()))
            }
            ControlTarget::Direct { .. } => Some((BTreeSet::new(), Vec::new())),
        },
        Effect::Opaque { .. } => Some((BTreeSet::new(), Vec::new())),
        // A register written with its own value (what a call is known to
        // preserve, `callee_effects::keep_across_calls`) changes nothing.
        Effect::Write {
            destination: Location::Register { slice },
            value: crate::ir::Value::Read { location },
            ..
        } if matches!(location.as_ref(), Location::Register { slice: read } if read == slice) => {
            Some((BTreeSet::new(), Vec::new()))
        }
        Effect::Write {
            destination: Location::Register { slice },
            value,
            ..
        } if slice.low_bit != 0 || slice.bits != slice.root_bits() => {
            let whole = Effect::Write {
                destination: Location::Register {
                    slice: RegisterSlice {
                        root: slice.root.clone(),
                        low_bit: 0,
                        bits: slice.root_bits(),
                    },
                },
                value: value.clone(),
                zero_extend_upper: false,
            };
            crate::ssa::effect_variables(&whole, schema)
        }
        _ => crate::ssa::effect_variables(effect, schema),
    }
}

/// What `reshape` found: the arm each two-way branch falls through to.
pub(super) struct Shape {
    /// The two-way branches' fall-through successors (`NONE` where the
    /// branch has none among its arms).
    pub(super) fall: Vec<u32>,
}

/// The number of statements a block prints itself.
fn statements(function: &Function, plan: &Plan, block: BlockId) -> usize {
    function.blocks[block as usize]
        .body
        .iter()
        .filter(|&&id| matches!(plan.kind[id as usize], Kind::Var | Kind::Effect))
        .count()
}

/// Whether a block prints nothing and computes nothing it hands on: every
/// value of its body is unused, a constant, an entry value or a memory
/// state.
fn silent(function: &Function, plan: &Plan, block: BlockId) -> bool {
    function.blocks[block as usize].body.iter().all(|&id| {
        matches!(
            plan.kind[id as usize],
            Kind::Skip | Kind::Leaf | Kind::Trivial | Kind::Mem
        )
    })
}

/// Whether the block that returns sets the constant it returns: a `return 1;`
/// that the paths before it meet at, not the epilogue each `return` goes to.
pub(super) fn sets_its_result(function: &Function, block: usize) -> bool {
    let block = &function.blocks[block];
    let Terminator::Return { values, .. } = &block.term else {
        return false;
    };
    super::returned(function, values).is_some_and(|value| {
        let value = function.value(value);
        let own = block.first_insn..block.first_insn + block.insn_count;
        let mut set = function.origins.members(value.origin).iter();
        matches!(value.op, Op::Const(_)) && set.any(|insn| own.contains(insn))
    })
}

/// The successor of a block that ends in an unconditional jump.
fn jump_target(function: &Function, block: BlockId) -> Option<BlockId> {
    match function.blocks[block as usize].term {
        Terminator::Jump(next) => Some(next),
        Terminator::Branch { then_, else_, .. } if then_ == else_ => Some(then_),
        _ => None,
    }
}

/// Whether a block is GCC's block for a void `return;`: a `nop` (an
/// instruction without an effect), then at most the jump to the epilogue,
/// and nothing else.
pub(super) fn nop_block(function: &Function, plan: &Plan, block: BlockId) -> bool {
    let source = &function.blocks[block as usize];
    let first = source.first_insn as usize;
    let count = source.insn_count as usize;
    (1..=2).contains(&count)
        && function
            .insns
            .get(first)
            .is_some_and(|insn| insn.fate == Fate::NoEffect)
        && source.body.is_empty()
        && source
            .phis
            .iter()
            .all(|&phi| plan.kind[phi as usize] != Kind::Phi)
        && jump_target(function, block).is_some()
}

/// Whether the predecessors of `block` are one chain of tests, each of
/// which branches to `block`: a first test, then tests each reached only
/// from the one before through its other arm, that join no value, the last
/// of which falls through to `block`. That is how an unoptimized compiler
/// lays out `if (a || b) block`: every test but the last jumps to the arm
/// and the last falls into it (the arm the tests of `if (a && b) x;
/// block` share is the one they all jump to). The layout copies `block`
/// under each test, and the text prints the copies once, as one `if (a ||
/// b)`, with the statements a later test runs first in its condition (`if
/// (a || (p = f(), p == 0))`).
fn tested_in_chain(function: &Function, plan: &Plan, fall: &[u32], block: BlockId) -> bool {
    let preds = &function.blocks[block as usize].preds;
    if preds.len() < 2 {
        return false;
    }
    let other = |test: BlockId| match function.blocks[test as usize].term {
        Terminator::Branch { then_, else_, .. } if then_ != else_ && then_ == block => Some(else_),
        Terminator::Branch { then_, else_, .. } if then_ != else_ && else_ == block => Some(then_),
        _ => None,
    };
    let mut firsts = 0;
    for &test in preds {
        let Some(next) = other(test) else {
            return false;
        };
        // The last test: its other arm leaves the chain.
        if !preds.contains(&next) && fall.get(test as usize) != Some(&block) {
            return false;
        }
        match function.blocks[test as usize].preds.as_slice() {
            &[before] if preds.contains(&before) && other(before) == Some(test) => {
                if function.blocks[test as usize]
                    .phis
                    .iter()
                    .any(|&phi| plan.kind[phi as usize] == Kind::Phi)
                {
                    return false;
                }
            }
            _ => firsts += 1,
        }
    }
    firsts == 1
}

/// The fall-through successor of each two-way branch: the arm that starts
/// where the branch's last instruction ends.
fn fall_through(function: &Function) -> Vec<u32> {
    function
        .blocks
        .iter()
        .map(|block| {
            let Terminator::Branch { then_, else_, .. } = block.term else {
                return NONE;
            };
            if then_ == else_ || block.insn_count == 0 {
                return NONE;
            }
            let Some(last) = function
                .insns
                .get((block.first_insn + block.insn_count - 1) as usize)
            else {
                return NONE;
            };
            let next = last.address.wrapping_add(u64::from(last.size));
            if function.blocks[then_ as usize].start == next {
                then_
            } else if function.blocks[else_ as usize].start == next {
                else_
            } else {
                NONE
            }
        })
        .collect()
}

/// Lay out the returns of an unoptimized frame where the binary has them:
/// rewrite `tail` (the blocks printed again where reached), `leaving` (the
/// blocks whose paths end without meeting others) and `passing` (the short
/// blocks copied where a jump to them would be). `None`, with nothing
/// changed, for a function without exactly one block that returns.
#[allow(clippy::too_many_arguments)]
pub(super) fn reshape(
    function: &Function,
    plan: &Plan,
    graph: &Graph,
    bare_exit: &[bool],
    readable: bool,
    tail: &mut [bool],
    leaving: &mut [bool],
    passing: &mut [Option<BlockId>],
    budget: &mut Budget,
) -> Result<Option<Shape>, LimitHit> {
    let count = function.blocks.len();
    let reachable = |block: usize| graph.dom.idom[block] != NONE;
    let mut returns = (0..count).filter(|&block| {
        reachable(block) && matches!(function.blocks[block].term, Terminator::Return { .. })
    });
    let (Some(ret), None) = (returns.next(), returns.next()) else {
        return Ok(None);
    };
    let ret = ret as BlockId;
    let fall = fall_through(function);
    // The bare epilogue: the return when it prints nothing but `return`,
    // and the blocks before it that print nothing, join nothing new and
    // only jump on to it, one at a time.
    let mut epilogue = vec![false; count];
    let mut head = NONE;
    if bare_exit[ret as usize] {
        epilogue[ret as usize] = true;
        head = ret;
        for _ in 0..MAX_EPILOGUE_BLOCKS {
            let &[before] = function.blocks[head as usize].preds.as_slice() else {
                break;
            };
            if before == 0
                || epilogue[before as usize]
                || graph.loops[before as usize].is_some()
                || jump_target(function, before) != Some(head)
                || !silent(function, plan, before)
                || nop_block(function, plan, before)
            {
                break;
            }
            epilogue[before as usize] = true;
            head = before;
        }
    }
    // The returns: the blocks that jump to the epilogue and set the value
    // it returns, or print nothing (a void return's `nop` block, or a block
    // whose value the text does not show).
    let returns_value = match &function.blocks[ret as usize].term {
        Terminator::Return { values, .. } => super::returned(function, values).is_some(),
        _ => false,
    };
    let mut site = vec![false; count];
    if head != NONE {
        for &before in &function.blocks[head as usize].preds {
            let slot = before as usize;
            if epilogue[slot] || !reachable(slot) || jump_target(function, before) != Some(head) {
                continue;
            }
            site[slot] = returns_value
                || nop_block(function, plan, before)
                || statements(function, plan, before) == 0;
        }
    }
    // A return that sets a value ends its path where it stands: it is one
    // `return` of the source, which only a chain of tests reaches from
    // several places (`if (a || b) return v;`, whose copies the text prints
    // once). Reached from several places otherwise, it is where they meet
    // (code after an `if`). A void return's `nop` block, which every
    // `return;` jumps to, is printed again at each jump to it and is where
    // the arms of an `if` before a `return;` meet (`Builder::finish` nests
    // an arm that is only that jump, `if (c) return;`).
    let mut ends = vec![false; count];
    let mut nop = vec![false; count];
    for block in 0..count {
        let id = block as BlockId;
        if !site[block] || block == 0 {
            continue;
        }
        nop[block] = nop_block(function, plan, id);
        let preds = function.blocks[block].preds.len();
        ends[block] = !nop[block] && (preds == 1 || tested_in_chain(function, plan, &fall, id));
    }
    // The blocks every path from which leaves the function without passing
    // a block twice, successors first.
    let mut finite = vec![false; count];
    let mut done = vec![false; count];
    for &block in graph.dom.rpo.iter().rev() {
        let slot = block as usize;
        let source = &function.blocks[slot];
        done[slot] = true;
        finite[slot] = if ends_function(&source.term, readable) {
            source.succs.is_empty()
        } else {
            matches!(source.term, Terminator::Jump(_) | Terminator::Branch { .. })
                && !source.succs.is_empty()
                && source
                    .succs
                    .iter()
                    .all(|&next| done[next as usize] && finite[next as usize])
        };
    }
    // The blocks every path from which stops without returning (in a call
    // that does not return, or a trap), successors first.
    let mut stops = vec![false; count];
    for &block in graph.dom.rpo.iter().rev() {
        let slot = block as usize;
        let source = &function.blocks[slot];
        stops[slot] = finite[slot]
            && if source.succs.is_empty() {
                !matches!(source.term, Terminator::Return { .. })
            } else {
                source.succs.iter().all(|&next| stops[next as usize])
            };
    }
    // Such a block (an error path) that a chain of tests reaches is copied
    // under each test too, and ends its path there.
    let mut chained = vec![false; count];
    for block in 1..count {
        chained[block] = !epilogue[block]
            && !site[block]
            && stops[block]
            && tested_in_chain(function, plan, &fall, block as BlockId);
    }
    // Copied: the epilogue, a void return's `nop` block, a return that ends
    // its path and prints no statement of its own or is reached by a chain
    // of tests, and a block that only leaves and that a chain reaches.
    for block in 0..count {
        let id = block as BlockId;
        tail[block] = epilogue[block]
            || nop[block]
            || chained[block]
            || (ends[block]
                && (statements(function, plan, id) == 0 || function.blocks[block].preds.len() > 1));
    }
    // A short block that only jumps on is copied only when it prints
    // nothing, edge copies included.
    for (block, next) in passing.iter_mut().enumerate() {
        if let Some(target) = *next
            && (statements(function, plan, block as BlockId) > 0
                || function.blocks[target as usize]
                    .phis
                    .iter()
                    .any(|&phi| plan.kind[phi as usize] == Kind::Phi))
        {
            *next = None;
        }
    }
    // Leaving, successors first: the epilogue is where the paths that
    // reach it directly meet; a return ends its path where it stands
    // unless it is a block with statements that several places reach,
    // which is where they meet; any other block leaves when it has one
    // predecessor and dominates every block after it that does not leave.
    let mut lowest = vec![NONE; count];
    for &block in graph.dom.rpo.iter().rev() {
        let slot = block as usize;
        let source = &function.blocks[slot];
        let only_leaves = finite[slot];
        let mut top = block;
        if only_leaves {
            for &next in &source.succs {
                if leaving[next as usize] {
                    continue;
                }
                top = common_dominator(&graph.dom, top, lowest[next as usize], budget)?;
            }
        }
        lowest[slot] = top;
        leaving[slot] = if epilogue[slot] {
            false
        } else if site[slot] {
            ends[slot]
        } else if chained[slot] {
            true
        } else {
            block != 0 && only_leaves && source.preds.len() == 1 && top == block
        };
    }
    Ok(Some(Shape { fall }))
}
