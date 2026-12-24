//! Thumb jump tables in the forms GCC and Clang emit for a dense `switch`:
//!
//! ```text
//!     cmp   sel, #N
//!     bhi   default
//!     tbb   [pc, sel]              // or: tbh [pc, sel, lsl #1]
//!
//!     cmp   sel, #N
//!     bhi   default
//!     adr   base, table
//!     ldr.w pc, [base, sel, lsl #2]
//! ```
//!
//! The compare and the branch end one block, and the dispatch is the block
//! that follows. Other instructions may stand between them when they leave
//! the selector, and before the guard the flags, alone. The table is read as
//! the code around it is, from the file.

use crate::analysis::{Block, FunctionGraph, InstructionRecord};
use crate::image::Image;
use crate::ir::{self, Arm32Condition, BinaryOp, Effect, Location, Value};
use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};

const MAX_ROWS: u32 = 512;
const PC: usize = 15;
const UNSIGNED_HIGHER: u8 = 8;

/// The tables of a function in Thumb code.
pub(crate) fn infer_all(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    graph
        .blocks
        .iter()
        .filter(|block| {
            block
                .instructions
                .last()
                .is_some_and(|last| last.flow == "indirect_branch" && last.thumb_it.is_none())
        })
        .filter_map(|block| infer(image, graph, block))
        .collect()
}

/// What the code from the guard's block on leaves in the registers.
#[derive(Default)]
struct State {
    constants: [Option<u32>; 16],
    /// The register and constant of the compare that set the flags.
    flags: Option<(usize, u32)>,
    /// The same, once the guard has tested it.
    bound: Option<(usize, u32)>,
}

impl State {
    fn step(&mut self, record: &InstructionRecord) {
        let effects = match ir::lift_thumb_record(record) {
            Some(effects) if record.flow == "next" => effects,
            _ => return *self = Self::default(),
        };
        // Every operand is read before the first write.
        let compared = effects.iter().find_map(compare);
        for effect in &effects {
            match effect {
                Effect::Write {
                    destination: Location::Register { slice },
                    value,
                    ..
                } => {
                    let Some(register) = number(&slice.root) else {
                        continue;
                    };
                    self.constants[register] = constant(value);
                    for last in [&mut self.flags, &mut self.bound] {
                        *last = last.filter(|&(compared, _)| compared != register);
                    }
                }
                Effect::Write { .. } | Effect::StoreWords32 { .. } => {}
                Effect::Flags { .. } => self.flags = compared,
                _ => return *self = Self::default(),
            }
        }
    }
}

fn number(root: &str) -> Option<usize> {
    root.strip_prefix("arm_r")?.parse().ok().filter(|&n| n < 16)
}

fn constant(value: &Value) -> Option<u32> {
    match value {
        Value::Constant { value, .. } => u32::try_from(*value).ok(),
        _ => None,
    }
}

/// `CMP Rn, #N`.
fn compare(effect: &Effect) -> Option<(usize, u32)> {
    let Effect::Flags {
        op: BinaryOp::Subtract,
        left: Value::Read { location },
        right,
        bits: 32,
        ..
    } = effect
    else {
        return None;
    };
    let Location::Register { slice } = &**location else {
        return None;
    };
    Some((number(&slice.root)?, constant(right)?))
}

fn end(record: &InstructionRecord) -> Option<u64> {
    record.address.checked_add(u64::from(record.size))
}

fn infer(image: &Image, graph: &FunctionGraph, dispatch: &Block) -> Option<Dispatch> {
    let (jump, setup) = dispatch.instructions.split_last()?;
    let (guard, before) = graph
        .blocks
        .iter()
        .filter_map(|block| block.instructions.split_last())
        .find(|(last, _)| end(last) == Some(dispatch.start))?;
    let default = match ir::lift_thumb_record(guard)?[..] {
        [
            Effect::Arm32Branch {
                target,
                condition:
                    Arm32Condition::Nzcv {
                        code: UNSIGNED_HIGHER,
                    },
            },
        ] => target,
        _ => return None,
    };
    let mut state = State::default();
    before.iter().for_each(|record| state.step(record));
    state.bound = state.flags;
    setup.iter().for_each(|record| state.step(record));

    let (selector, limit) = state.bound?;
    let mut bytes = [0; 4];
    let length = ir::decode_hex_into(&jump.bytes, &mut bytes)?;
    let (base, index, width) = ir::thumb_table_branch(&bytes[..length])?;
    let jump_end = end(jump)?;
    let table = if base == PC {
        jump_end
    } else {
        u64::from(state.constants[base]?)
    };
    if index != selector || limit >= MAX_ROWS || !table.is_multiple_of(width.min(4) as u64) {
        return None;
    }
    // A loader may move the addresses of an image that is not static.
    if width == 4 && !image.is_arm32_static_executable() {
        return None;
    }
    let len = (limit as usize + 1) * width;
    let rows = image.read_code_evidence(table, len).ok()?;
    if rows.bytes.len() != len {
        return None;
    }
    let table_end = table + len as u64;
    let is_code = |address: u64| {
        !(guard.address..jump_end).contains(&address)
            && !(table..table_end).contains(&address)
            && image.is_executable_address(address)
    };
    let entries = rows
        .bytes
        .chunks_exact(width)
        .enumerate()
        .map(|(index, row)| {
            let raw = row.iter().rev().fold(0, |sum, &b| sum << 8 | u64::from(b));
            let target_address = match width {
                // An address with the Thumb bit.
                4 => (raw & 1 == 1).then_some(raw & !1)?,
                _ => jump_end + raw * 2,
            };
            let offset = (index * width) as u64;
            is_code(target_address).then(|| JumpTableEntry {
                index: index as u32,
                entry_address: table + offset,
                file_offset: rows.file_offset + offset,
                bytes: crate::analysis::hex(row),
                target_address,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    is_code(default).then(|| Dispatch {
        jump_address: jump.address,
        protected_start: dispatch.start,
        compare_address: guard.address,
        evidence: JumpTableEvidence {
            encoding: match width {
                1 => "arm32_tbb",
                2 => "arm32_tbh",
                _ => "arm32_thumb_absolute_u32",
            }
            .to_owned(),
            selector: format!("r{selector}"),
            guard_address: guard.address,
            alternate_guard_address: None,
            reentry_guards: Vec::new(),
            default_address: Some(default),
            table_address: table,
            table_file_offset: rows.file_offset,
            target_base: (width != 4 && table != jump_end).then_some(jump_end),
            index_remap: None,
            selector_proof: None,
            entries,
            assumptions: Vec::new(),
        },
    })
}
