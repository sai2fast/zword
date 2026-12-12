//! RISC-V jump tables in the shape LLVM and GCC emit for a dense `switch`:
//!
//! ```text
//!     li    t, N                 # bound
//!     bltu  t, sel, default      # or: bgeu sel, t, default (N rows)
//!     slli  s, sel, 2|3
//!     auipc b, %pcrel_hi(table)  # or: lui b, %hi(table)
//!     addi  b, b, %lo(table)
//!     add   s, s, b
//!     lw|lwu|ld e, 0(s)
//!     add   e, e, b              # only for table-relative rows
//!     jr    e
//! ```
//!
//! The guard and the dispatch must be exactly this: the guard is the last
//! two instructions of a block, the dispatch is the block its fallthrough
//! starts, and the setup registers are followed through that block alone.
//! The rows are read from file-backed bytes; every destination must be
//! 2-byte aligned, executable, and outside the guard and dispatch. The
//! traversal then checks that nothing else enters the protected range.

use crate::analysis::{FunctionGraph, InstructionRecord};
use crate::image::Image;
use crate::ir::decode_hex_into;
use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};
use crate::riscv::{self, Instruction, Xlen, ZERO};

const MAX_ENTRIES: u64 = 512;
const MAX_SETUP: usize = 8;

pub(crate) fn infer_all(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    let Some(xlen) = Xlen::for_architecture(&image.info.architecture) else {
        return Vec::new();
    };
    if image.info.format != "elf" {
        return Vec::new();
    }
    let constants = Constants::of(graph, xlen);
    graph
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(index, block)| {
            let [before @ .., branch] = block.instructions.as_slice() else {
                return None;
            };
            infer_guarded(image, graph, xlen, &constants, index, before, branch)
        })
        .collect()
}

/// Registers written exactly once in the whole function, by an
/// instruction whose value is a constant (`li`, `lui`, `auipc`, or `addi`
/// of such a register). Such a value holds at an instruction when its
/// definition dominates it (see [`Constants::holds_at`]).
struct Constants {
    /// Per register: value, block index and address of the definition.
    values: [Option<(u64, usize, u64)>; 32],
    /// Per defining block, the blocks reachable from the entry without
    /// passing it, computed on first use. At most 31 blocks define a
    /// constant, so dominance costs at most 31 graph walks per function
    /// rather than one per register of every candidate (P2-M8).
    avoiding: std::cell::RefCell<std::collections::HashMap<usize, Option<Vec<bool>>>>,
}

impl Constants {
    fn of(graph: &FunctionGraph, xlen: Xlen) -> Self {
        let mut writes = [0_u32; 32];
        let mut definitions: [Option<(Instruction, usize, u64)>; 32] = [None; 32];
        // `auipc r` or `lui r` immediately followed by `addi r, r, lo` is
        // one definition of r: the upper part never reaches another use.
        let mut merged: [Option<u64>; 32] = [None; 32];
        for (index, block) in graph.blocks.iter().enumerate() {
            let mut upper: Option<(u8, u64, u64)> = None;
            for record in &block.instructions {
                let Some(instruction) = decode(record, xlen) else {
                    // An undecoded instruction may write anything.
                    return Self::new([None; 32]);
                };
                let rd = usize::from(instruction.rd);
                let pending = upper.take();
                if let Some((register, value, next)) = pending
                    && instruction.mnemonic == "addi"
                    && instruction.rd == register
                    && instruction.rs1 == register
                    && next == record.address
                {
                    merged[rd] = Some(value.wrapping_add_signed(instruction.imm));
                    definitions[rd] = Some((instruction, index, record.address));
                    continue;
                }
                if rd != 0 && rd < 32 {
                    writes[rd] += 1;
                    definitions[rd] = Some((instruction, index, record.address));
                    merged[rd] = None;
                    // A record may end at the top of the address space
                    // (P2-L8e); then nothing can follow it in the block.
                    let next = record.address.checked_add(u64::from(record.size));
                    upper = match instruction.mnemonic {
                        "auipc" => next.map(|next| {
                            (
                                instruction.rd,
                                record.address.wrapping_add_signed(instruction.imm),
                                next,
                            )
                        }),
                        "lui" => next.map(|next| (instruction.rd, instruction.imm as u64, next)),
                        _ => None,
                    };
                }
                // A call may change every register it does not preserve.
                if matches!(record.flow.as_str(), "call" | "indirect_call") {
                    for (register, count) in writes.iter_mut().enumerate() {
                        if !matches!(register, 2 | 3 | 4 | 8 | 9 | 18..=27) {
                            *count += 2;
                        }
                    }
                }
            }
        }
        let mut values: [Option<(u64, usize, u64)>; 32] = [None; 32];
        // Resolve `addi` chains a bounded number of times.
        for _ in 0..4 {
            for register in 1..32 {
                if writes[register] != 1 || values[register].is_some() {
                    continue;
                }
                let Some((instruction, block, address)) = definitions[register] else {
                    continue;
                };
                let value = match instruction.mnemonic {
                    _ if merged[register].is_some() => merged[register],
                    "addi" if instruction.rs1 == ZERO => Some(instruction.imm as u64),
                    "lui" => Some(instruction.imm as u64),
                    "auipc" => Some(address.wrapping_add_signed(instruction.imm)),
                    "addi" => values[usize::from(instruction.rs1 & 31)]
                        .filter(|&(_, base_block, base_address)| {
                            base_block == block && base_address < address
                        })
                        .map(|(base, _, _)| base.wrapping_add_signed(instruction.imm)),
                    _ => None,
                };
                values[register] = value.map(|value| (mask(xlen, value), block, address));
            }
        }
        Self::new(values)
    }

    fn new(values: [Option<(u64, usize, u64)>; 32]) -> Self {
        Self {
            values,
            avoiding: Default::default(),
        }
    }

    /// The constant `register` holds at `address` in block `block`: its one
    /// definition comes earlier in the same block, or in a block every path
    /// from the entry to `block` passes.
    fn holds_at(
        &self,
        graph: &FunctionGraph,
        register: u8,
        block: usize,
        address: u64,
    ) -> Option<u64> {
        let (value, defined_in, defined_at) = self.values[usize::from(register & 31)]?;
        if defined_in == block {
            return (defined_at < address).then_some(value);
        }
        let mut avoiding = self.avoiding.borrow_mut();
        let reached = avoiding
            .entry(defined_in)
            .or_insert_with(|| reachable_avoiding(graph, defined_in));
        dominates(reached.as_deref(), block).then_some(value)
    }
}

/// Whether every path from the function entry to block `target` passes the
/// block whose [`reachable_avoiding`] set is `reached`.
fn dominates(reached: Option<&[bool]>, target: usize) -> bool {
    match reached {
        // The entry is unknown: nothing is proved.
        None => false,
        Some(reached) => !reached.get(target).copied().unwrap_or(false),
    }
}

/// The blocks reachable from the function entry without passing block
/// `dominator`, or `None` when the entry is not a block. When `dominator` is
/// the entry, nothing is reachable without it.
fn reachable_avoiding(graph: &FunctionGraph, dominator: usize) -> Option<Vec<bool>> {
    let index_of = |address: u64| {
        graph
            .blocks
            .binary_search_by_key(&address, |block| block.start)
            .ok()
    };
    let entry = index_of(graph.entry)?;
    let mut seen = vec![false; graph.blocks.len()];
    if entry == dominator {
        return Some(seen);
    }
    let mut stack = vec![entry];
    seen[entry] = true;
    while let Some(current) = stack.pop() {
        #[cfg(test)]
        WORK.with(|work| work.set(work.get() + 1));
        for &successor in &graph.blocks[current].successors {
            let Some(next) = index_of(successor) else {
                continue;
            };
            if next != dominator && !seen[next] {
                seen[next] = true;
                stack.push(next);
            }
        }
    }
    Some(seen)
}

#[cfg(test)]
thread_local! {
    /// Blocks the dominance walks visited on this thread.
    static WORK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn decode(record: &InstructionRecord, xlen: Xlen) -> Option<Instruction> {
    let mut bytes = [0; 4];
    let length = decode_hex_into(&record.bytes, &mut bytes)?;
    if length != record.size as usize || !matches!(length, 2 | 4) {
        return None;
    }
    match riscv::decode(xlen, record.address, &bytes[..length]) {
        (Some(instruction), len) if len == length => Some(instruction),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Unknown,
    Selector,
    Scaled(i64),
    Upper(u64),
    Base(u64),
    Slot {
        table: u64,
        shift: i64,
    },
    Row {
        table: u64,
        width: usize,
        signed: bool,
    },
    Relative {
        table: u64,
        base: u64,
    },
}

fn infer_guarded(
    image: &Image,
    graph: &FunctionGraph,
    xlen: Xlen,
    constants: &Constants,
    block_index: usize,
    before: &[InstructionRecord],
    branch_record: &InstructionRecord,
) -> Option<Dispatch> {
    let branch = decode(branch_record, xlen)?;
    let (selector, bound_register) = match branch.mnemonic {
        "bltu" => (branch.rs2, branch.rs1),
        "bgeu" => (branch.rs1, branch.rs2),
        _ => return None,
    };
    if selector == bound_register || bound_register == ZERO {
        return None;
    }
    // The bound: the last write of its register earlier in this block, a
    // `li`; or, with no write in this block, a dominating constant.
    let mut bound = None;
    for record in before.iter().rev() {
        let instruction = decode(record, xlen)?;
        if instruction.rd == bound_register {
            if instruction.mnemonic != "addi" || instruction.rs1 != ZERO {
                return None;
            }
            bound = Some(instruction.imm as u64);
            break;
        }
    }
    let limit = match bound {
        Some(limit) => limit,
        None => constants.holds_at(graph, bound_register, block_index, branch_record.address)?,
    };
    if limit >= MAX_ENTRIES {
        return None;
    }
    let count = if branch.mnemonic == "bltu" {
        // Taken when N < selector: rows 0..=N.
        limit + 1
    } else {
        // Taken when selector >= N: rows 0..N.
        limit
    };
    if selector == ZERO || count == 0 || count > MAX_ENTRIES {
        return None;
    }
    let default_address = branch.target?;
    let fallthrough = branch_record
        .address
        .checked_add(u64::from(branch_record.size))?;
    let dispatch = graph
        .blocks
        .iter()
        .find(|block| block.start == fallthrough)?;
    let [setup @ .., jump_record] = dispatch.instructions.as_slice() else {
        return None;
    };
    if setup.len() > MAX_SETUP {
        return None;
    }
    let dispatch_index = graph
        .blocks
        .binary_search_by_key(&fallthrough, |block| block.start)
        .ok()?;
    let mut registers = [Value::Unknown; 32];
    for register in 1..32_u8 {
        if let Some(value) = constants.holds_at(graph, register, dispatch_index, dispatch.start) {
            registers[usize::from(register)] = Value::Base(value);
        }
    }
    registers[usize::from(selector)] = Value::Selector;
    let mut expected = fallthrough;
    for record in setup {
        if record.address != expected {
            return None;
        }
        expected = record.address.checked_add(u64::from(record.size))?;
        let instruction = decode(record, xlen)?;
        let rd = usize::from(instruction.rd);
        let rs1 = registers[usize::from(instruction.rs1 & 31)];
        let rs2 = registers[usize::from(instruction.rs2 & 31)];
        let value = match instruction.mnemonic {
            "slli" if rs1 == Value::Selector && matches!(instruction.imm, 2 | 3) => {
                Value::Scaled(instruction.imm)
            }
            "auipc" => Value::Upper(mask(
                xlen,
                record.address.wrapping_add_signed(instruction.imm),
            )),
            "lui" => Value::Upper(mask(xlen, instruction.imm as u64)),
            "addi" => match rs1 {
                Value::Upper(value) | Value::Base(value) => {
                    Value::Base(mask(xlen, value.wrapping_add_signed(instruction.imm)))
                }
                _ => Value::Unknown,
            },
            "add" => match (rs1, rs2) {
                (Value::Scaled(shift), Value::Base(table))
                | (Value::Base(table), Value::Scaled(shift)) => Value::Slot { table, shift },
                (
                    Value::Row {
                        table,
                        width: 4,
                        signed: true,
                    },
                    Value::Base(base),
                )
                | (
                    Value::Base(base),
                    Value::Row {
                        table,
                        width: 4,
                        signed: true,
                    },
                ) => Value::Relative { table, base },
                _ => Value::Unknown,
            },
            "lw" | "lwu" | "ld" if instruction.imm == 0 => match rs1 {
                Value::Slot { table, shift } => {
                    let width = if instruction.mnemonic == "ld" { 8 } else { 4 };
                    if (width == 8) != (shift == 3) {
                        return None;
                    }
                    Value::Row {
                        table,
                        width,
                        signed: instruction.mnemonic == "lw",
                    }
                }
                _ => Value::Unknown,
            },
            _ => Value::Unknown,
        };
        if rd != 0 && rd < 32 {
            registers[rd] = value;
        }
    }
    if jump_record.address != expected {
        return None;
    }
    let jump = decode(jump_record, xlen)?;
    if jump.mnemonic != "jalr" || jump.rd != ZERO || jump.imm != 0 {
        return None;
    }
    let (table, width, signed, base, encoding) = match registers[usize::from(jump.rs1 & 31)] {
        Value::Relative { table, base } if base == table => {
            (table, 4, true, Some(base), "riscv_table_relative_i32")
        }
        Value::Row {
            table,
            width: 8,
            signed: false,
        } => (table, 8, false, None, "riscv_absolute_u64"),
        Value::Row {
            table,
            width: 4,
            signed,
        } => (
            table,
            4,
            signed,
            None,
            if signed {
                "riscv_absolute_i32"
            } else {
                "riscv_absolute_u32"
            },
        ),
        _ => return None,
    };
    let dispatch_end = jump_record
        .address
        .checked_add(u64::from(jump_record.size))?;
    let valid_destination = |address: u64| {
        address.is_multiple_of(2)
            && !(branch_record.address..dispatch_end).contains(&address)
            && image.is_executable_address(address)
    };
    if !valid_destination(default_address) || !table.is_multiple_of(width as u64) {
        return None;
    }
    let (table_file_offset, bytes) = image
        .read_static_jump_table(table, (count as usize).checked_mul(width)?)
        .ok()?;
    let mut entries = Vec::with_capacity(count as usize);
    for (index, row) in bytes.chunks_exact(width).enumerate() {
        let raw = match *row {
            [a, b, c, d] if signed => i64::from(i32::from_le_bytes([a, b, c, d])) as u64,
            [a, b, c, d] => u64::from(u32::from_le_bytes([a, b, c, d])),
            [a, b, c, d, e, f, g, h] => u64::from_le_bytes([a, b, c, d, e, f, g, h]),
            _ => return None,
        };
        let target_address = mask(
            xlen,
            match base {
                Some(base) => base.wrapping_add(raw),
                None => raw,
            },
        );
        if !valid_destination(target_address) {
            return None;
        }
        let row_offset = (index * width) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table.checked_add(row_offset)?,
            file_offset: table_file_offset.checked_add(row_offset)?,
            bytes: row.iter().map(|byte| format!("{byte:02x}")).collect(),
            target_address,
        });
    }
    Some(Dispatch {
        jump_address: jump_record.address,
        protected_start: fallthrough,
        compare_address: branch_record.address,
        evidence: JumpTableEvidence {
            encoding: encoding.to_owned(),
            selector: riscv::register_name(selector).to_owned(),
            guard_address: branch_record.address,
            alternate_guard_address: None,
            extra_guard_addresses: Vec::new(),
            index_remap: None,
            selector_proof: None,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address: table,
            table_file_offset,
            target_base: base,
            entries,
            assumptions: Vec::new(),
        },
    })
}

fn mask(xlen: Xlen, address: u64) -> u64 {
    match xlen {
        Xlen::Rv32 => address & 0xffff_ffff,
        Xlen::Rv64 => address,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, Block, BoundaryConfidence, Limits};

    fn block(start: u64, successors: &[u64]) -> Block {
        Block {
            start,
            instructions: vec![InstructionRecord {
                address: start,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex("13000000").unwrap(),
                text: String::new(),
                flow: Default::default(),
                successors: successors.into(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            }],
            successors: successors.into(),
        }
    }

    /// The entry leads to a dead-end chain of `side` blocks and to block D,
    /// which alone leads to block T. Returns the graph and the indices of D
    /// and T.
    fn side_chain(side: u64) -> (FunctionGraph, usize, usize) {
        const ENTRY: u64 = 0x1000;
        const SIDE: u64 = 0x2000;
        let d = SIDE + 4 * side;
        let t = d + 4;
        let mut blocks = vec![block(ENTRY, &[SIDE, d])];
        for index in 0..side {
            let start = SIDE + 4 * index;
            let next = [start + 4];
            blocks.push(block(start, if index + 1 < side { &next } else { &[] }));
        }
        blocks.push(block(d, &[t]));
        blocks.push(block(t, &[]));
        let (d, t) = (blocks.len() - 2, blocks.len() - 1);
        let graph = FunctionGraph {
            schema_version: 1,
            stage: String::new(),
            format: "elf".to_owned(),
            architecture: "riscv64".to_owned(),
            arm_mode: None,
            entry: ENTRY,
            limits: Limits {
                max_instructions: 8192,
                max_blocks: 2048,
            },
            status: AnalysisStatus::Partial,
            boundary_confidence: BoundaryConfidence::Verified,
            instruction_count: blocks.len(),
            blocks,
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        (graph, d, t)
    }

    /// P2-L8e: an `auipc` or `lui` that ends at the top of the address space
    /// defines nothing for a following `addi`, and computing its end does
    /// not overflow.
    #[test]
    fn upper_immediate_at_the_top_of_the_address_space() {
        let (mut graph, _, _) = side_chain(1);
        let top = u64::MAX - 3;
        for bytes in ["97020000", "b7120000"] {
            let mut last = block(top, &[]);
            last.instructions[0].bytes = crate::analysis::RecordBytes::from_hex(bytes).unwrap();
            graph.blocks.push(last);
            let constants = Constants::of(&graph, Xlen::Rv64);
            assert!(constants.values[5].is_some(), "{bytes}");
            graph.blocks.pop();
        }
    }

    /// P2-M8: asking whether a definition dominates a block walks the graph
    /// once per defining block, not once per register of every candidate.
    #[test]
    fn dominance_is_walked_once_per_defining_block() {
        const SIDE: u64 = 1000;
        const CANDIDATES: usize = 50;
        let (graph, d, t) = side_chain(SIDE);
        let mut values = [None; 32];
        for (register, value) in values.iter_mut().enumerate().skip(1) {
            *value = Some((register as u64, d, graph.blocks[d].start));
        }
        let constants = Constants::new(values);
        WORK.with(|work| work.set(0));
        for _ in 0..CANDIDATES {
            for register in 1..32_u8 {
                assert_eq!(
                    constants.holds_at(&graph, register, t, graph.blocks[t].start),
                    Some(u64::from(register))
                );
                // The side chain is reached without passing D.
                assert_eq!(constants.holds_at(&graph, register, 5, 0), None);
            }
        }
        let work = WORK.with(std::cell::Cell::get);
        assert!(work <= 4 * (SIDE + 3), "{work} blocks visited");
    }
}
