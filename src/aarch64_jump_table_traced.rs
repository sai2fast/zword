//! Guarded AArch64 dispatches read by following register values, for Mach-O
//! and PE code whose instruction order the fixed forms do not match: a table
//! base set before a loop, a selector kept in a stack slot by unoptimized
//! code, and the signed, scaled rows MSVC writes.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};

use super::{NOP, adr, adr_immediate, signed};
use crate::analysis::{Block, FunctionGraph, InstructionRecord};
use crate::image::Image;
use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};

const MAX_ENTRIES: u32 = 512;
/// Blocks searched for the value a register has on entry to a block.
const MAX_SEARCHED_BLOCKS: usize = 4096;
const SP: usize = 31;
const FP: usize = 29;
/// X0 to X18 and X30, which a call may change.
const CALL_CLOBBERED: u32 = 0x4007_ffff;

fn word(record: &InstructionRecord) -> Option<u32> {
    let bytes = record.bytes.as_slice().try_into().ok()?;
    record
        .address
        .is_multiple_of(4)
        .then(|| u32::from_le_bytes(bytes))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Row {
    table: u64,
    width: u8,
    signed: bool,
}

/// A value an instruction or the code before the block produced, named by
/// the instruction's address (or `None`) and the register it is in.
type Source = (Option<u64>, usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    /// A value nothing is known about, and whether its upper half is clear.
    Other {
        source: Source,
        narrow: bool,
    },
    /// The value the guard bounds.
    Selector,
    /// A register whose low 32 bits are the selector.
    SelectorLow,
    Const(u64),
    Row(Row),
    Target {
        row: Row,
        base: u64,
        scaled: bool,
    },
}

impl Value {
    fn low(self) -> Self {
        match self {
            Self::Const(value) => Self::Const(value & 0xffff_ffff),
            Self::Other { source, .. } => Self::Other {
                source,
                narrow: true,
            },
            Self::SelectorLow => Self::Selector,
            _ => self,
        }
    }

    /// The value once the guard has bounded `selector`.
    fn guarded(self, selector: Self) -> Self {
        let (
            Self::Other { source, narrow },
            Self::Other {
                source: bounded,
                narrow: low,
            },
        ) = (self, selector)
        else {
            return self;
        };
        match source == bounded {
            true if narrow || !low => Self::Selector,
            true => Self::SelectorLow,
            false => self,
        }
    }
}

struct Trace {
    registers: [Value; 31],
    /// Stack slots by base register and offset.
    slots: BTreeMap<(usize, i64), (bool, Value)>,
}

impl Trace {
    fn new() -> Self {
        Self {
            registers: std::array::from_fn(|register| Value::Other {
                source: (None, register),
                narrow: false,
            }),
            slots: BTreeMap::new(),
        }
    }

    fn get(&self, register: usize) -> Option<Value> {
        self.registers.get(register).copied()
    }

    fn step(
        &mut self,
        graph: &Constants<'_>,
        block: u64,
        record: &InstructionRecord,
    ) -> Option<()> {
        let at = record.address;
        let word = word(record)?;
        if matches!(&*record.flow, "call" | "indirect_call") {
            self.clobber(CALL_CLOBBERED, at, false);
            self.slots.clear();
            return Some(());
        }
        if word == NOP {
            return Some(());
        }
        if let Some(access) = stack_access(word) {
            self.access(access, at);
            return Some(());
        }
        let destination = (word & 31) as usize;
        if let Some(value) = self.value(graph, block, word, at) {
            if destination < 31 {
                self.registers[destination] = value;
                self.slots.retain(|&(base, _), _| base != destination);
            }
            return Some(());
        }
        if is_store(word) {
            self.slots.clear();
        }
        let (registers, narrow) = written(word);
        self.clobber(registers, at, narrow);
        Some(())
    }

    fn access(&mut self, access: StackAccess, at: u64) {
        let StackAccess {
            store,
            wide,
            register,
            slot,
        } = access;
        let narrowed = |value: Value| if wide { value } else { value.low() };
        if store {
            self.slots
                .retain(|&(base, offset), _| base == slot.0 && (offset - slot.1).abs() >= 8);
            if let Some(value) = self.get(register) {
                self.slots.insert(slot, (wide, narrowed(value)));
            }
            return;
        }
        let value = match self.slots.get(&slot) {
            Some(&(stored_wide, value)) if stored_wide || !wide => narrowed(value),
            _ => {
                let value = Value::Other {
                    source: (Some(at), register),
                    narrow: !wide,
                };
                self.slots.insert(slot, (wide, value));
                value
            }
        };
        if let Some(target) = self.registers.get_mut(register) {
            *target = value;
            self.slots.retain(|&(base, _), _| base != register);
        }
    }

    fn clobber(&mut self, written: u32, at: u64, narrow: bool) {
        for (register, value) in self.registers.iter_mut().enumerate() {
            if written >> register & 1 == 1 {
                *value = Value::Other {
                    source: (Some(at), register),
                    narrow,
                };
            }
        }
        self.slots.retain(|&(base, _), _| written >> base & 1 == 0);
    }

    fn constant(&self, graph: &Constants<'_>, block: u64, register: usize) -> Option<u64> {
        match self.get(register)? {
            Value::Const(value) => Some(value),
            Value::Other {
                source: (None, register),
                narrow: false,
            } => graph.on_entry(block, register),
            _ => None,
        }
    }

    /// The value of an instruction that takes part in a dispatch.
    fn value(&self, graph: &Constants<'_>, block: u64, word: u32, at: u64) -> Option<Value> {
        let n = (word >> 5 & 31) as usize;
        let m = (word >> 16 & 31) as usize;
        if word & 0x9f00_0000 == 0x9000_0000 {
            let page = (at & !0xfff).checked_add_signed(adr_immediate(word) * 4096)?;
            return Some(Value::Const(page));
        }
        if let Some(address) = adr(word, at) {
            return Some(Value::Const(address));
        }
        if word & 0xff80_0000 == 0x9100_0000 && n != SP {
            let shift = if word >> 22 & 1 == 1 { 12 } else { 0 };
            let base = self.constant(graph, block, n)?;
            return Some(Value::Const(
                base.checked_add(u64::from(word >> 10 & 0xfff) << shift)?,
            ));
        }
        // MOV Rd, Rm.
        if word & 0x7fe0_ffe0 == 0x2a00_03e0 {
            let value = self.get(m)?;
            return Some(if word >> 31 == 1 { value } else { value.low() });
        }
        // LDRB, LDRH, LDRSB, LDRSH and LDRSW with a register offset.
        if word & 0x3f20_0c00 == 0x3820_0800 {
            let (width, signed) = match word >> 22 {
                0x0e1 => (1, false),
                0x0e2 => (1, true),
                0x1e1 => (2, false),
                0x1e2 => (2, true),
                0x2e2 => (4, true),
                _ => return None,
            };
            let index = match word >> 13 & 7 {
                2 => self.get(m)?.low(),
                3 => self.get(m)?,
                _ => return None,
            };
            if index != Value::Selector || (word >> 12 & 1 == 0 && width != 1) {
                return None;
            }
            return Some(Value::Row(Row {
                table: self.constant(graph, block, n)?,
                width,
                signed,
            }));
        }
        // ADD Xd, Xbase, Xrow{, LSL #2}.
        if word & 0xffe0_f400 == 0x8b00_0000 || word & 0xffe0_fc00 == 0x8b00_0800 {
            let scaled = word >> 11 & 1 == 1;
            let (base, row) = match (self.get(n)?, self.get(m)?) {
                (_, Value::Row(row)) => (n, row),
                (Value::Row(row), _) if !scaled => (m, row),
                _ => return None,
            };
            return Some(Value::Target {
                row,
                base: self.constant(graph, block, base)?,
                scaled,
            });
        }
        None
    }
}

/// `STR` and `LDR` of a 32-bit or 64-bit register in a slot of the frame.
struct StackAccess {
    store: bool,
    wide: bool,
    register: usize,
    slot: (usize, i64),
}

fn stack_access(word: u32) -> Option<StackAccess> {
    let base = (word >> 5 & 31) as usize;
    if !matches!(base, SP | FP) || word >> 31 == 0 {
        return None;
    }
    let wide = word >> 30 & 1 == 1;
    let (store, offset) = match word & 0xbfe0_0c00 {
        0xb800_0000 => (true, signed(word >> 12 & 0x1ff, 9)),
        0xb840_0000 => (false, signed(word >> 12 & 0x1ff, 9)),
        _ => {
            let offset = i64::from(word >> 10 & 0xfff) * if wide { 8 } else { 4 };
            match word & 0xbfc0_0000 {
                0xb900_0000 => (true, offset),
                0xb940_0000 => (false, offset),
                _ => return None,
            }
        }
    };
    Some(StackAccess {
        store,
        wide,
        register: (word & 31) as usize,
        slot: (base, offset),
    })
}

/// The registers an instruction may write, one bit each (bit 31 is SP), and
/// whether it clears their upper halves.
fn written(word: u32) -> (u32, bool) {
    let d = word & 31;
    let load = word >> 22 & 3;
    match word >> 24 & 0x1f {
        // Data processing with an immediate or registers writes Rd only.
        0x10..=0x13 | 0x0a | 0x0b | 0x1a | 0x1b => {
            let compare = match word >> 24 & 0x1f {
                0x0b | 0x11 => word >> 29 & 1 == 1,
                0x12 => word >> 29 & 3 == 3,
                0x10 | 0x13 => true,
                _ => word >> 24 & 0x1f != 0x0b,
            };
            let sp = d == 31 && !compare;
            (
                if d == 31 { u32::from(sp) << 31 } else { 1 << d },
                word >> 31 == 0,
            )
        }
        // LDR and STR without writeback: an offset, or a register offset.
        0x18 | 0x19 if word >> 28 & 3 == 3 && plain_offset(word) => {
            let stores = load == 0 || word >> 30 == 3 && load == 2;
            (
                if stores || d == 31 { 0 } else { 1 << d },
                load != 2 && !(word >> 30 == 3),
            )
        }
        // LDP and STP with an offset.
        0x09 if word >> 23 & 1 == 0 => {
            let second = word >> 10 & 31;
            let pair = (1 << d | 1 << second) & 0x7fff_ffff;
            (if load & 1 == 1 { pair } else { 0 }, word >> 30 == 0)
        }
        _ => (crate::analysis::aarch64_written(word), false),
    }
}

/// Whether an instruction surely leaves the condition flags alone: a plain
/// load or store, or arithmetic without the flag-setting bit.
fn keeps_flags(word: u32) -> bool {
    match word >> 24 & 0x1f {
        0x10 | 0x13 | 0x1b => true,
        0x0b | 0x11 => word >> 29 & 1 == 0,
        0x0a | 0x12 => word >> 29 & 3 != 3 || word & 0x1f80_0000 == 0x1280_0000,
        0x08 | 0x09 | 0x0c | 0x0d => word >> 29 & 1 == 1,
        0x18 | 0x19 | 0x1c | 0x1d => word >> 28 & 3 == 3,
        _ => false,
    }
}

fn plain_offset(word: u32) -> bool {
    word >> 24 & 1 == 1 || matches!(word >> 10 & 3 | word >> 19 & 4, 0 | 6)
}

/// Whether an instruction of the load and store classes may store.
fn is_store(word: u32) -> bool {
    word & 0x0a00_0000 == 0x0800_0000 && (word & 0x3b40_0000 != 0x3940_0000)
}

/// Constants registers hold on entry to a block, by every path to it.
struct Constants<'a> {
    graph: &'a FunctionGraph,
    predecessors: OnceCell<HashMap<u64, Vec<&'a Block>>>,
    known: RefCell<HashMap<(u64, usize), Option<u64>>>,
}

impl<'a> Constants<'a> {
    fn on_entry(&self, start: u64, register: usize) -> Option<u64> {
        if let Some(&known) = self.known.borrow().get(&(start, register)) {
            return known;
        }
        let found = self.search(start, register);
        self.known.borrow_mut().insert((start, register), found);
        found
    }

    fn search(&self, start: u64, register: usize) -> Option<u64> {
        let predecessors = self.predecessors.get_or_init(|| {
            let mut map: HashMap<u64, Vec<&Block>> = HashMap::new();
            for block in &self.graph.blocks {
                for &next in &block.successors {
                    map.entry(next).or_default().push(block);
                }
            }
            map
        });
        let mut pending = vec![start];
        let mut seen = HashSet::from([start]);
        let mut found = None;
        while let Some(start) = pending.pop() {
            if start == self.graph.entry || seen.len() > MAX_SEARCHED_BLOCKS {
                return None;
            }
            for block in predecessors.get(&start)? {
                match written_constant(block, register)? {
                    Some(value) if found.is_none_or(|known| known == value) => found = Some(value),
                    Some(_) => return None,
                    None if seen.insert(block.start) => pending.push(block.start),
                    None => {}
                }
            }
        }
        found
    }
}

/// The constant `block` leaves in `register`: `Some(None)` where it does not
/// write it, `None` where it writes anything else.
fn written_constant(block: &Block, register: usize) -> Option<Option<u64>> {
    let writes = |record: &InstructionRecord| {
        let Some(word) = word(record) else {
            return true;
        };
        let written = if matches!(&*record.flow, "call" | "indirect_call") {
            CALL_CLOBBERED
        } else {
            written(word).0
        };
        written >> register & 1 == 1
    };
    let Some(last) = block.instructions.iter().rposition(writes) else {
        return Some(None);
    };
    let mut added = 0;
    let mut register = register;
    for record in block.instructions[..=last].iter().rev() {
        let word = word(record)?;
        if matches!(&*record.flow, "call" | "indirect_call") {
            if CALL_CLOBBERED >> register & 1 == 1 {
                return None;
            }
            continue;
        }
        if (word & 31) as usize == register {
            if let Some(address) = adr(word, record.address) {
                return Some(Some(address.checked_add(added)?));
            }
            if word & 0x9f00_0000 == 0x9000_0000 {
                let page =
                    (record.address & !0xfff).checked_add_signed(adr_immediate(word) * 4096)?;
                return Some(Some(page.checked_add(added)?));
            }
            if word & 0xffc0_0000 == 0x9100_0000 && word >> 5 & 31 != 31 {
                added += u64::from(word >> 10 & 0xfff);
                register = (word >> 5 & 31) as usize;
                continue;
            }
        }
        if written(word).0 >> register & 1 == 1 {
            return None;
        }
    }
    None
}

pub(super) fn infer(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    let constants = Constants {
        graph,
        predecessors: Default::default(),
        known: Default::default(),
    };
    let blocks = super::BlockLookup::new(&graph.blocks);
    graph
        .blocks
        .iter()
        .filter_map(|guard| {
            // CMP or SUBS Rn, #imm12 and B.HI, then a block that ends in BR.
            let (branch, body) = guard.instructions.split_last()?;
            let branch_word = word(branch)?;
            if branch_word & 0xff00_001f != 0x5400_0008 {
                return None;
            }
            let dispatch = blocks.at(branch.address.checked_add(4)?)?;
            let (jump, setup) = dispatch.instructions.split_last()?;
            let jump_word = word(jump)?;
            if jump_word & 0xffff_fc1f != 0xd61f_0000 {
                return None;
            }
            let at = body
                .iter()
                .rposition(|record| !word(record).is_some_and(keeps_flags))?;
            let compare = &body[at];
            let compare_word = word(compare)?;
            if compare_word & 0x7fc0_0000 != 0x7100_0000 {
                return None;
            }
            let mut trace = Trace::new();
            for record in &body[..at] {
                trace.step(&constants, guard.start, record)?;
            }
            let wide = compare_word >> 31 == 1;
            let selector = (compare_word >> 5 & 31) as usize;
            let compared = trace.get(selector)?;
            let bounded = if wide { compared } else { compared.low() };
            for record in &body[at..] {
                trace.step(&constants, guard.start, record)?;
            }
            for value in &mut trace.registers {
                *value = value.guarded(bounded);
            }
            for (_, value) in trace.slots.values_mut() {
                *value = value.guarded(bounded);
            }
            for record in setup {
                trace.step(&constants, guard.start, record)?;
            }
            let Value::Target { row, base, scaled } = trace.get((jump_word >> 5 & 31) as usize)?
            else {
                return None;
            };
            read(
                image,
                Found {
                    compare_address: compare.address,
                    guard_address: branch.address,
                    default_address: branch
                        .address
                        .checked_add_signed(signed(branch_word >> 5 & 0x7ffff, 19) * 4)?,
                    jump_address: jump.address,
                    selector: format!("{}{selector}", if wide { "x" } else { "w" }),
                    count: (compare_word >> 10 & 0xfff) + 1,
                    row,
                    base,
                    scaled,
                },
            )
        })
        .collect()
}

struct Found {
    compare_address: u64,
    guard_address: u64,
    default_address: u64,
    jump_address: u64,
    selector: String,
    count: u32,
    row: Row,
    base: u64,
    scaled: bool,
}

fn read(image: &Image, found: Found) -> Option<Dispatch> {
    let Row {
        table,
        width,
        signed,
    } = found.row;
    let encoding = match (width, signed, found.scaled) {
        (1, false, true) => "aarch64_pc_relative_u8_scaled4",
        (2, false, true) => "aarch64_pc_relative_u16_scaled4",
        (1, true, true) => "aarch64_pc_relative_i8_scaled4",
        (2, true, true) => "aarch64_pc_relative_i16_scaled4",
        (4, true, true) => "aarch64_pc_relative_i32_scaled4",
        (4, true, false) => "aarch64_pc_relative_i32",
        _ => return None,
    };
    let own = found.compare_address..found.jump_address.checked_add(4)?;
    let valid = |address: u64| {
        address.is_multiple_of(4) && !own.contains(&address) && image.is_executable_address(address)
    };
    let step = u64::from(width);
    if found.count > MAX_ENTRIES || !valid(found.default_address) || !table.is_multiple_of(step) {
        return None;
    }
    let size = found.count as usize * usize::from(width);
    let (table_file_offset, bytes) = image.read_static_dispatch_table(table, size).ok()?;
    if bytes.len() != size {
        return None;
    }
    let entries = bytes
        .chunks_exact(usize::from(width))
        .zip(0u32..)
        .map(|(row, index)| {
            let offset = match (row, signed) {
                (&[a], false) => i64::from(a),
                (&[a], true) => i64::from(a as i8),
                (&[a, b], false) => i64::from(u16::from_le_bytes([a, b])),
                (&[a, b], true) => i64::from(i16::from_le_bytes([a, b])),
                (&[a, b, c, d], true) => i64::from(i32::from_le_bytes([a, b, c, d])),
                _ => return None,
            };
            let offset = if found.scaled { offset * 4 } else { offset };
            let target_address = found.base.checked_add_signed(offset)?;
            valid(target_address).then_some(JumpTableEntry {
                index,
                entry_address: table.checked_add(u64::from(index) * step)?,
                file_offset: table_file_offset.checked_add(u64::from(index) * step)?,
                bytes: crate::analysis::hex(row),
                target_address,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(Dispatch {
        jump_address: found.jump_address,
        protected_start: found.compare_address.checked_add(4)?,
        compare_address: found.compare_address,
        evidence: JumpTableEvidence {
            encoding: encoding.to_owned(),
            selector: found.selector,
            guard_address: found.guard_address,
            alternate_guard_address: None,
            index_remap: None,
            selector_proof: None,
            reentry_guards: Vec::new(),
            default_address: Some(found.default_address),
            table_address: table,
            table_file_offset,
            target_base: Some(found.base),
            entries,
            assumptions: Vec::new(),
        },
    })
}
