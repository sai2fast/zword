//! Data addresses in the code of a DOS program.
//!
//! 16-bit code names data by an offset, in a segment that a segment register
//! holds. An offset alone says little: every small number is one. An address
//! is therefore reported only where the code itself joins an offset to a
//! segment that is known:
//!
//! - a memory operand at a fixed offset, through `ds`, `es` or `cs`
//! - a far pointer that is pushed: the segment, then the offset
//! - the pointer in `ds:dx` that a DOS service takes, where the code loads `ah`
//!   and `dx` with numbers
//! - a far pointer in two registers or two memory words, set by instructions
//!   next to each other
//!
//! Segments are known from the words the loader adjusts, and from the
//! program's data segment, which `ds` holds unless the function loads
//! another. Other near pointers, which are plain offsets, are not reported.
//!
//! Code is read in address order and not along its branches, so a reference
//! is an inference.

use std::collections::BTreeMap;

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpAccess, OpKind, Register,
};

use crate::image::Image;
use crate::mz;
use crate::quick_refs::RefKind;

/// Instructions read from the entry point for the first load of `ds`.
const STARTUP_INSTRUCTIONS: usize = 64;

/// Instructions between a segment number and the load of `ds` it is for.
const LOAD_INSTRUCTIONS: usize = 6;

/// The most bytes of one instruction.
const MAX_INSTRUCTION_BYTES: usize = 15;

/// What is known of a DOS program's segments.
pub(crate) struct Segments {
    /// The segment number at each code address where the loader adjusts one
    /// that belongs to no far call or jump.
    words: BTreeMap<u64, u16>,
    /// The segment `ds` holds in most of the program.
    data: Option<u16>,
}

impl Segments {
    /// Read the segments of `program`, which `image` was opened from.
    pub(crate) fn new(image: &Image, program: mz::Program) -> Self {
        let code: Vec<u16> = program
            .segments
            .iter()
            .filter(|segment| segment.is_code)
            .map(|segment| segment.paragraph)
            .collect();
        let words = program.segment_words;
        let load = |address, limit| {
            loaded_data_segment(image, &words, address, limit)
                .filter(|segment| !code.contains(segment))
        };

        // DOS starts a program with the segment of its PSP in `ds`. A `.COM`
        // program has its code there too.
        let shared =
            (program.entry >> 16 == u64::from(mz::PSP_PARAGRAPH)).then_some(mz::PSP_PARAGRAPH);
        let data = shared
            .or_else(|| load(program.entry, STARTUP_INSTRUCTIONS))
            .or_else(|| {
                let mut counts = BTreeMap::<u16, usize>::new();
                // The opcode of `mov reg, imm16` is one byte before its word.
                for segment in words
                    .keys()
                    .filter_map(|word| load(word.checked_sub(1)?, LOAD_INSTRUCTIONS))
                {
                    *counts.entry(segment).or_default() += 1;
                }
                counts
                    .into_iter()
                    .max_by_key(|&(_, count)| count)
                    .map(|(segment, _)| segment)
            });

        Self { words, data }
    }
}

/// The segment the first load of `ds` takes, within `limit` instructions
/// from `address`.
fn loaded_data_segment(
    image: &Image,
    words: &BTreeMap<u64, u16>,
    address: u64,
    limit: usize,
) -> Option<u16> {
    let bytes = (1..=limit * MAX_INSTRUCTION_BYTES)
        .rev()
        .step_by(MAX_INSTRUCTION_BYTES)
        .find_map(|size| image.read_code(address, size).ok())?;
    let mut decoder = Decoder::with_ip(16, &bytes, address, DecoderOptions::NONE);
    let mut registers = [None; 8];
    for _ in 0..limit {
        let instruction = decoder.decode();
        if instruction.is_invalid() {
            return None;
        }
        if instruction.mnemonic() != Mnemonic::Mov {
            continue;
        }
        if instruction.op0_register() == Register::DS {
            return registers[general(instruction.op1_register())?];
        }
        if let Some(register) = general(instruction.op0_register()) {
            registers[register] = immediate_segment(words, &decoder, &instruction);
        }
    }

    None
}

/// The number of a 16-bit general register.
fn general(register: Register) -> Option<usize> {
    register
        .is_gpr16()
        .then(|| register.number())
        .filter(|&number| number < 8)
}

/// The segment number an instruction holds as its immediate operand.
fn immediate_segment(
    words: &BTreeMap<u64, u16>,
    decoder: &Decoder<'_>,
    instruction: &Instruction,
) -> Option<u16> {
    let offsets = decoder.get_constant_offsets(instruction);
    if !offsets.has_immediate() {
        return None;
    }

    words
        .get(&(instruction.ip() + offsets.immediate_offset() as u64))
        .copied()
}

/// A 16-bit value the code has set.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    /// A segment number.
    Segment(u16),
    /// Any other number, maybe an offset.
    Number(u16),
}

/// Where half of a far pointer went, for the instruction after it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// To a register.
    Register(Register),
    /// To memory: the segment register, base, index and displacement.
    Memory(Register, Register, Register, u16),
}

/// Reads the data addresses of one function, one instruction after another.
pub(crate) struct Reader<'a> {
    /// The program's segments.
    segments: &'a Segments,
    /// The segment in `ds`.
    ds: Option<u16>,
    /// The segment in `es`.
    es: Option<u16>,
    /// What the general registers hold.
    registers: [Option<Value>; 8],
    /// The number in `ah`, which names a DOS service.
    ah: Option<u8>,
    /// The segment on top of the stack, until something else is pushed.
    pushed: Option<u16>,
    /// The half of a far pointer the last instruction set.
    half: Option<(Place, Value)>,
}

impl<'a> Reader<'a> {
    /// Start a function: `ds` holds the program's data segment.
    pub(crate) const fn new(segments: &'a Segments) -> Self {
        Self {
            segments,
            ds: segments.data,
            es: None,
            registers: [None; 8],
            ah: None,
            pushed: None,
            half: None,
        }
    }

    /// Read the next instruction. Returns the data address it names, if any,
    /// and what it does there.
    pub(crate) fn read(
        &mut self,
        decoder: &Decoder<'_>,
        instruction: &Instruction,
        info: &mut InstructionInfoFactory,
    ) -> Option<(RefKind, u64)> {
        let found = self
            .memory_operand(instruction, info)
            .or_else(|| self.far_pointer(decoder, instruction))
            .or_else(|| self.dos_argument(instruction));
        self.update(decoder, instruction, info);

        found
    }

    /// The address of a memory operand at a fixed offset, and its access.
    fn memory_operand(
        &self,
        instruction: &Instruction,
        info: &mut InstructionInfoFactory,
    ) -> Option<(RefKind, u64)> {
        let has_memory =
            (0..instruction.op_count()).any(|op| instruction.op_kind(op) == OpKind::Memory);
        if !has_memory
            || instruction.memory_base() != Register::None
            || instruction.memory_index() != Register::None
        {
            return None;
        }

        let segment = self.segment_register(instruction.memory_segment(), instruction)?;
        let offset = u16::try_from(instruction.memory_displacement64()).ok()?;
        let access = info
            .info(instruction)
            .used_memory()
            .first()
            .map(|memory| memory.access());
        let kind = match (instruction.flow_control(), access) {
            (FlowControl::IndirectCall, _) => RefKind::IndirectCallSlot,
            (FlowControl::IndirectBranch, _) => RefKind::IndirectJumpSlot,
            (_, Some(OpAccess::Write | OpAccess::CondWrite)) => RefKind::DataWrite,
            (_, Some(OpAccess::ReadWrite | OpAccess::ReadCondWrite)) => RefKind::DataReadWrite,
            (_, Some(OpAccess::Read | OpAccess::CondRead)) => RefKind::DataRead,
            _ => RefKind::DataAddress,
        };

        Some((kind, mz::linear(segment, offset)))
    }

    /// The far pointer this instruction completes.
    fn far_pointer(
        &self,
        decoder: &Decoder<'_>,
        instruction: &Instruction,
    ) -> Option<(RefKind, u64)> {
        let (segment, offset) = if instruction.mnemonic() == Mnemonic::Push {
            let Value::Number(offset) = self.value(decoder, instruction, 0)? else {
                return None;
            };
            (self.pushed?, offset)
        } else {
            let (place, value) = self.set_half(decoder, instruction)?;
            let (before, other) = self.half?;
            match (other, value) {
                (Value::Segment(segment), Value::Number(offset)) if is_pair(place, before) => {
                    (segment, offset)
                }
                (Value::Number(offset), Value::Segment(segment)) if is_pair(before, place) => {
                    (segment, offset)
                }
                _ => return None,
            }
        };

        Some((RefKind::DataAddress, mz::linear(segment, offset)))
    }

    /// The data that a call of a DOS service names in `ds:dx`.
    fn dos_argument(&self, instruction: &Instruction) -> Option<(RefKind, u64)> {
        if instruction.mnemonic() != Mnemonic::Int || instruction.immediate8() != 0x21 {
            return None;
        }
        if !self.ah.is_some_and(takes_pointer_in_dx) {
            return None;
        }
        let Value::Number(offset) = self.registers[Register::DX.number()]? else {
            return None;
        };

        Some((RefKind::DataAddress, mz::linear(self.ds?, offset)))
    }

    /// The place and value of a `mov` that may set half of a far pointer.
    fn set_half(&self, decoder: &Decoder<'_>, instruction: &Instruction) -> Option<(Place, Value)> {
        if instruction.mnemonic() != Mnemonic::Mov {
            return None;
        }

        let value = self.value(decoder, instruction, 1)?;
        let place = match instruction.op0_kind() {
            OpKind::Register => {
                general(instruction.op0_register())?;
                Place::Register(instruction.op0_register())
            }
            OpKind::Memory => Place::Memory(
                instruction.memory_segment(),
                instruction.memory_base(),
                instruction.memory_index(),
                u16::try_from(instruction.memory_displacement64()).ok()?,
            ),
            _ => return None,
        };

        Some((place, value))
    }

    /// The known value of a 16-bit operand.
    fn value(
        &self,
        decoder: &Decoder<'_>,
        instruction: &Instruction,
        operand: u32,
    ) -> Option<Value> {
        match instruction.op_kind(operand) {
            OpKind::Register => {
                let register = instruction.op_register(operand);
                match general(register) {
                    Some(number) => self.registers[number],
                    None => self
                        .segment_register(register, instruction)
                        .map(Value::Segment),
                }
            }
            OpKind::Immediate16 | OpKind::Immediate8to16 => Some(
                immediate_segment(&self.segments.words, decoder, instruction).map_or_else(
                    || Value::Number(immediate(instruction, operand)),
                    Value::Segment,
                ),
            ),
            _ => None,
        }
    }

    /// The segment a segment register holds at `instruction`.
    fn segment_register(&self, register: Register, instruction: &Instruction) -> Option<u16> {
        match register {
            Register::CS => u16::try_from(instruction.ip() >> 16).ok(),
            Register::DS => self.ds,
            Register::ES => self.es,
            _ => None,
        }
    }

    /// Note what the instruction changes.
    fn update(
        &mut self,
        decoder: &Decoder<'_>,
        instruction: &Instruction,
        info: &mut InstructionInfoFactory,
    ) {
        let source = (instruction.op_count() == 2)
            .then(|| self.value(decoder, instruction, 1))
            .flatten();
        self.half = self.set_half(decoder, instruction);
        self.pushed = match instruction.mnemonic() {
            Mnemonic::Push => match self.value(decoder, instruction, 0) {
                Some(Value::Segment(segment)) => Some(segment),
                _ => None,
            },
            // The offset may be loaded between the two pushes.
            Mnemonic::Mov => self.pushed,
            _ => None,
        };

        if instruction.flow_control() != FlowControl::Next {
            // What a call returns or another path sets is not known.
            self.registers = [None; 8];
            self.ah = None;
            self.es = None;
            return;
        }
        for used in info.info(instruction).used_registers() {
            if !matches!(used.access(), OpAccess::Read | OpAccess::CondRead) {
                self.forget(used.register());
            }
        }
        self.load(instruction, source);
    }

    /// Forget what a written register held.
    fn forget(&mut self, register: Register) {
        match register {
            Register::DS => self.ds = None,
            Register::ES => self.es = None,
            _ => {
                let whole = register.full_register();
                if whole.is_gpr() && whole.number() < 8 {
                    self.registers[whole.number()] = None;
                }
                if whole == Register::RAX && register != Register::AL {
                    self.ah = None;
                }
            }
        }
    }

    /// Note the value a register was loaded with.
    fn load(&mut self, instruction: &Instruction, source: Option<Value>) {
        if instruction.code() == Code::Popw_DS {
            // The function restores what it had saved.
            self.ds = self.segments.data;
            return;
        }
        if instruction.mnemonic() != Mnemonic::Mov {
            return;
        }

        let segment = match source {
            Some(Value::Segment(segment)) => Some(segment),
            _ => None,
        };
        match instruction.op0_register() {
            Register::AH if instruction.op1_kind() == OpKind::Immediate8 => {
                self.ah = Some(instruction.immediate8());
            }
            Register::DS => self.ds = segment,
            Register::ES => self.es = segment,
            register => {
                if let Some(number) = general(register) {
                    self.registers[number] = source;
                }
                if let (Register::AX, Some(Value::Number(value))) = (register, source) {
                    self.ah = Some(value.to_be_bytes()[0]);
                }
            }
        }
    }
}

/// Whether the `int 21h` service `ah` takes a pointer to data in `ds:dx`:
/// text, a buffer, a file name or a file control block.
const fn takes_pointer_in_dx(ah: u8) -> bool {
    matches!(
        ah,
        0x09 | 0x0a | 0x0f..=0x17 | 0x1a | 0x21..=0x24 | 0x27 | 0x28 | 0x39..=0x3d
            | 0x3f..=0x41 | 0x43 | 0x4b | 0x4e | 0x56 | 0x5a | 0x5b
    )
}

/// The immediate operand of a 16-bit instruction.
fn immediate(instruction: &Instruction, operand: u32) -> u16 {
    (instruction.immediate(operand) & 0xffff) as u16
}

/// Whether the two places hold one far pointer: two registers, or two
/// neighbouring words of memory with the segment in the upper one.
fn is_pair(offset: Place, segment: Place) -> bool {
    match (offset, segment) {
        (Place::Register(offset), Place::Register(segment)) => offset != segment,
        (
            Place::Memory(by, base, index, low),
            Place::Memory(other_by, other_base, other_index, high),
        ) => (by, base, index, low.wrapping_add(2)) == (other_by, other_base, other_index, high),
        _ => false,
    }
}

#[cfg(test)]
#[path = "dos_data_tests.rs"]
mod tests;
