//! Decoded instructions in the form a search matches, and instruction
//! patterns: a mnemonic and positional operand constraints per instruction.
//!
//! Every field of an [`Insn`] is read from the decoder's output for the
//! instruction bytes (observed). A pc-relative target or address is computed
//! from the encoded offset and the instruction address.

use std::fmt::Write as _;

use anyhow::{Result, bail, ensure};
use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Formatter, Instruction as X86, MasmFormatter, Mnemonic,
    OpKind, Register,
};
use yaxpeax_arm::armv8::a64::{Instruction as A64, Opcode, Operand, SizeCode};

/// Instructions in one pattern.
pub const MAX_SEQUENCE: usize = 8;
/// Operand constraints of one instruction.
pub const MAX_OPERAND_PATTERNS: usize = 5;
/// Alternatives of one mnemonic (`a|b|c`).
const MAX_ALTERNATIVES: usize = 16;
const MAX_OPERANDS: usize = 5;
const NAME_BYTES: usize = 16;

/// An instruction set this search decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    X86_64,
    X86_32,
    A64,
}

impl Arch {
    /// The decoder for a layout architecture name, or `None` when zword
    /// does not decode instructions of it for search.
    pub fn from_layout(architecture: &str) -> Option<Self> {
        match architecture {
            "x86_64" => Some(Self::X86_64),
            "i386" => Some(Self::X86_32),
            "aarch64" | "aarch64_ilp32" | "arm64_32" => Some(Self::A64),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::X86_32 => "i386",
            Self::A64 => "aarch64",
        }
    }

    /// Longest encoding, in bytes.
    pub fn max_len(self) -> usize {
        match self {
            Self::A64 => 4,
            _ => 15,
        }
    }

    /// Bytes to step over an undecodable position.
    pub fn step(self) -> u64 {
        match self {
            Self::A64 => 4,
            _ => 1,
        }
    }
}

/// An AArch64 register as a search names it. SIMD registers are matched
/// by number whatever the width the instruction uses (`v3`, `q3`, `d3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A64Reg {
    X(u8),
    W(u8),
    Xzr,
    Wzr,
    Sp,
    Wsp,
    V(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reg {
    X86(Register),
    A64(A64Reg),
}

/// One decoded operand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    Reg(Reg),
    /// An immediate: `value` at `width` bits as the instruction uses it,
    /// and the encoded value and width when the encoding is narrower and
    /// sign-extended (x86 `imm8`, `imm32` to 64 bits).
    Imm {
        value: u64,
        width: u8,
        encoded: Option<(u64, u8)>,
    },
    /// A memory operand. `address` is the statically known address: x86
    /// RIP-relative or absolute, AArch64 literal loads.
    Mem {
        base: Option<Reg>,
        index: Option<Reg>,
        displacement: i64,
        address: Option<u64>,
    },
    /// The target of a direct branch or call.
    Target(u64),
    /// An address an instruction computes without accessing memory
    /// (AArch64 `adr`, and the page of `adrp`).
    Address(u64),
    Other,
}

/// How an instruction transfers control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    Next,
    Call,
    Branch,
    Other,
}

/// One decoded instruction.
#[derive(Debug, Clone, Copy)]
pub struct Insn {
    pub address: u64,
    pub len: u8,
    pub bytes: [u8; 15],
    pub mnemonic: MnemonicId,
    pub flow: Flow,
    ops: [Op; MAX_OPERANDS],
    op_count: u8,
    /// AArch64: the opcode name and the first word of the text (the
    /// alias the disassembly shows, such as `mov` for `orr`).
    names: [[u8; NAME_BYTES]; 2],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MnemonicId {
    X86(Mnemonic),
    A64(Opcode),
}

fn fixed_name(text: &str) -> [u8; NAME_BYTES] {
    let mut name = [0; NAME_BYTES];
    let bytes = text.as_bytes();
    let length = bytes.len().min(NAME_BYTES);
    name[..length].copy_from_slice(&bytes[..length]);
    name
}

fn name_text(name: &[u8; NAME_BYTES]) -> &str {
    let end = name
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(NAME_BYTES);
    std::str::from_utf8(&name[..end]).unwrap_or("")
}

impl Insn {
    pub fn ops(&self) -> &[Op] {
        &self.ops[..usize::from(self.op_count)]
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }

    pub fn end(&self) -> u64 {
        self.address.wrapping_add(u64::from(self.len))
    }

    /// Disassembly text, from the bytes.
    pub fn text(&self, arch: Arch) -> String {
        match arch {
            Arch::X86_64 | Arch::X86_32 => {
                let bits = if arch == Arch::X86_64 { 64 } else { 32 };
                let mut decoder =
                    Decoder::with_ip(bits, self.bytes(), self.address, DecoderOptions::NONE);
                let instruction = decoder.decode();
                let mut text = String::new();
                MasmFormatter::new().format(&instruction, &mut text);
                text
            }
            Arch::A64 => match crate::aarch64::decode(self.bytes()) {
                Ok(instruction) => instruction.to_string(),
                Err(_) => String::from("(undecodable)"),
            },
        }
    }

    /// The target of a direct branch or call.
    pub fn direct_target(&self) -> Option<u64> {
        self.ops().iter().find_map(|op| match op {
            Op::Target(address) => Some(*address),
            _ => None,
        })
    }

    /// The address of the instruction's static memory operand or computed
    /// address, when it has one.
    pub fn static_address(&self) -> Option<u64> {
        self.ops().iter().find_map(|op| match op {
            Op::Mem {
                address: Some(address),
                ..
            }
            | Op::Address(address) => Some(*address),
            _ => None,
        })
    }
}

/// The search spelling of an iced-x86 mnemonic: its name in lower case.
pub fn x86_name(mnemonic: Mnemonic) -> String {
    format!("{mnemonic:?}").to_ascii_lowercase()
}

/// Decode one x86 instruction at the start of `bytes`. `None` when the bytes
/// are not a valid instruction.
pub fn decode_x86(bits: u32, bytes: &[u8], address: u64) -> Option<Insn> {
    let window = &bytes[..bytes.len().min(15)];
    let mut decoder = Decoder::with_ip(bits, window, address, DecoderOptions::NONE);
    if !decoder.can_decode() {
        return None;
    }
    let instruction = decoder.decode();
    if instruction.is_invalid() {
        return None;
    }
    Some(from_x86(&instruction, window))
}

fn x86_immediate_widths(kind: OpKind) -> Option<(u8, Option<u8>)> {
    Some(match kind {
        OpKind::Immediate8 | OpKind::Immediate8_2nd => (8, None),
        OpKind::Immediate16 => (16, None),
        OpKind::Immediate32 => (32, None),
        OpKind::Immediate64 => (64, None),
        OpKind::Immediate8to16 => (16, Some(8)),
        OpKind::Immediate8to32 => (32, Some(8)),
        OpKind::Immediate8to64 => (64, Some(8)),
        OpKind::Immediate32to64 => (64, Some(32)),
        _ => return None,
    })
}

fn mask(width: u8) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1_u64 << width) - 1
    }
}

fn x86_register(register: Register) -> Option<Reg> {
    (register != Register::None).then_some(Reg::X86(register))
}

fn from_x86(instruction: &X86, window: &[u8]) -> Insn {
    let mut ops = [Op::Other; MAX_OPERANDS];
    let count = instruction.op_count().min(MAX_OPERANDS as u32);
    for (index, slot) in ops.iter_mut().enumerate().take(count as usize) {
        let operand = index as u32;
        let kind = instruction.op_kind(operand);
        *slot = match kind {
            OpKind::Register => Op::Reg(Reg::X86(instruction.op_register(operand))),
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
                Op::Target(instruction.near_branch_target())
            }
            OpKind::Memory => {
                let address = if instruction.is_ip_rel_memory_operand() {
                    Some(instruction.ip_rel_memory_address())
                } else if instruction.memory_base() == Register::None
                    && instruction.memory_index() == Register::None
                    && !matches!(instruction.memory_segment(), Register::FS | Register::GS)
                {
                    Some(instruction.memory_displacement64())
                } else {
                    None
                };
                Op::Mem {
                    base: x86_register(instruction.memory_base()),
                    index: x86_register(instruction.memory_index()),
                    displacement: if instruction.is_ip_rel_memory_operand() {
                        0
                    } else {
                        instruction.memory_displacement64() as i64
                    },
                    address,
                }
            }
            _ => match x86_immediate_widths(kind) {
                Some((width, encoded)) => {
                    let value = instruction.immediate(operand) & mask(width);
                    Op::Imm {
                        value,
                        width,
                        encoded: encoded.map(|bits| (value & mask(bits), bits)),
                    }
                }
                None => Op::Other,
            },
        };
    }
    let flow = match instruction.flow_control() {
        FlowControl::Call | FlowControl::IndirectCall => Flow::Call,
        FlowControl::UnconditionalBranch
        | FlowControl::ConditionalBranch
        | FlowControl::IndirectBranch => Flow::Branch,
        FlowControl::Next => Flow::Next,
        _ => Flow::Other,
    };
    let len = instruction.len().min(15);
    let mut bytes = [0; 15];
    bytes[..len].copy_from_slice(&window[..len]);
    Insn {
        address: instruction.ip(),
        len: len as u8,
        bytes,
        mnemonic: MnemonicId::X86(instruction.mnemonic()),
        flow,
        ops,
        op_count: count as u8,
        names: [[0; NAME_BYTES]; 2],
    }
}

/// Decode one A64 instruction. `None` when the word is not an instruction
/// the decoder knows.
pub fn decode_a64(bytes: &[u8], address: u64, scratch: &mut String) -> Option<Insn> {
    let word = bytes.get(..4)?;
    let instruction = crate::aarch64::decode(word).ok()?;
    if instruction.opcode == Opcode::Invalid {
        return None;
    }
    Some(from_a64(&instruction, word, address, scratch))
}

fn a64_register(size: SizeCode, number: u16, sp: bool) -> Reg {
    let number = (number & 31) as u8;
    Reg::A64(match (size, number, sp) {
        (SizeCode::X, 31, true) => A64Reg::Sp,
        (SizeCode::W, 31, true) => A64Reg::Wsp,
        (SizeCode::X, 31, false) => A64Reg::Xzr,
        (SizeCode::W, 31, false) => A64Reg::Wzr,
        (SizeCode::X, number, _) => A64Reg::X(number),
        (SizeCode::W, number, _) => A64Reg::W(number),
    })
}

fn a64_base(number: u16) -> Reg {
    a64_register(SizeCode::X, number, true)
}

fn from_a64(instruction: &A64, word: &[u8], address: u64, scratch: &mut String) -> Insn {
    let mut ops = [Op::Other; MAX_OPERANDS];
    let mut count = 0;
    let branch = matches!(
        instruction.opcode,
        Opcode::B
            | Opcode::BL
            | Opcode::Bcc(_)
            | Opcode::BCcc(_)
            | Opcode::CBZ
            | Opcode::CBNZ
            | Opcode::TBZ
            | Opcode::TBNZ
    );
    for operand in instruction.operands.iter() {
        let op = match *operand {
            Operand::Nothing => break,
            Operand::Register(size, number) => a64_register(size, number, false).into(),
            Operand::RegisterPair(size, number) | Operand::RegisterOrSP(size, number) => {
                a64_register(size, number, true).into()
            }
            Operand::RegShift(_, _, size, number) => a64_register(size, number, false).into(),
            Operand::SIMDRegister(_, number)
            | Operand::SIMDRegisterElements(_, number, _)
            | Operand::SIMDRegisterElementsLane(_, number, _, _)
            | Operand::SIMDRegisterElementsMultipleLane(_, number, _, _, _)
            | Operand::SIMDRegisterGroup(_, number, _, _)
            | Operand::SIMDRegisterGroupLane(number, _, _, _) => {
                Op::Reg(Reg::A64(A64Reg::V((number & 31) as u8)))
            }
            Operand::PCOffset(offset) => {
                if branch {
                    Op::Target(address.wrapping_add_signed(offset))
                } else if instruction.opcode == Opcode::ADRP {
                    Op::Address((address & !0xfff).wrapping_add_signed(offset))
                } else if instruction.opcode == Opcode::ADR {
                    Op::Address(address.wrapping_add_signed(offset))
                } else {
                    Op::Mem {
                        base: None,
                        index: None,
                        displacement: 0,
                        address: Some(address.wrapping_add_signed(offset)),
                    }
                }
            }
            Operand::Immediate(value) => Op::Imm {
                value: u64::from(value),
                width: 32,
                encoded: None,
            },
            Operand::Imm64(value) => Op::Imm {
                value,
                width: 64,
                encoded: None,
            },
            Operand::Imm16(value) => Op::Imm {
                value: u64::from(value),
                width: 16,
                encoded: None,
            },
            Operand::ImmShift(value, shift) => Op::Imm {
                value: u64::from(value).checked_shl(u32::from(shift)).unwrap_or(0),
                width: 64,
                encoded: Some((u64::from(value), 16)),
            },
            Operand::RegPreIndex(base, displacement, _) => Op::Mem {
                base: Some(a64_base(base)),
                index: None,
                displacement: i64::from(displacement),
                address: None,
            },
            Operand::RegPostIndex(base, displacement) => Op::Mem {
                base: Some(a64_base(base)),
                index: None,
                displacement: i64::from(displacement),
                address: None,
            },
            Operand::RegRegOffset(base, index, size, _, _) => Op::Mem {
                base: Some(a64_base(base)),
                index: Some(a64_register(size, index, false)),
                displacement: 0,
                address: None,
            },
            Operand::RegPostIndexReg(base, _) => Op::Mem {
                base: Some(a64_base(base)),
                index: None,
                displacement: 0,
                address: None,
            },
            _ => Op::Other,
        };
        if count < MAX_OPERANDS {
            ops[count] = op;
            count += 1;
        }
    }
    let flow = match crate::aarch64::flow(instruction) {
        Some(FlowControl::Call | FlowControl::IndirectCall) => Flow::Call,
        Some(
            FlowControl::UnconditionalBranch
            | FlowControl::ConditionalBranch
            | FlowControl::IndirectBranch,
        ) => Flow::Branch,
        Some(FlowControl::Next) => Flow::Next,
        _ => Flow::Other,
    };
    scratch.clear();
    let _ = write!(scratch, "{}", instruction.opcode);
    let opcode_name = fixed_name(scratch);
    scratch.clear();
    let _ = write!(scratch, "{instruction}");
    let alias = fixed_name(scratch.split_whitespace().next().unwrap_or(""));
    let mut bytes = [0; 15];
    bytes[..4].copy_from_slice(&word[..4]);
    Insn {
        address,
        len: 4,
        bytes,
        mnemonic: MnemonicId::A64(instruction.opcode),
        flow,
        ops,
        op_count: count as u8,
        names: [opcode_name, alias],
    }
}

impl From<Reg> for Op {
    fn from(register: Reg) -> Self {
        Op::Reg(register)
    }
}

/// A register class a pattern names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    R8,
    R16,
    R32,
    R64,
    Xmm,
    Ymm,
    Zmm,
    Segment,
    A64X,
    A64W,
    A64Simd,
}

impl Class {
    fn parse(text: &str, arch: Arch) -> Option<Self> {
        Some(match (text, arch) {
            ("r8", Arch::X86_64 | Arch::X86_32) => Self::R8,
            ("r16", Arch::X86_64 | Arch::X86_32) => Self::R16,
            ("r32", Arch::X86_64 | Arch::X86_32) => Self::R32,
            ("r64", Arch::X86_64 | Arch::X86_32) => Self::R64,
            ("xmm", Arch::X86_64 | Arch::X86_32) => Self::Xmm,
            ("ymm", Arch::X86_64 | Arch::X86_32) => Self::Ymm,
            ("zmm", Arch::X86_64 | Arch::X86_32) => Self::Zmm,
            ("seg", Arch::X86_64 | Arch::X86_32) => Self::Segment,
            ("x", Arch::A64) => Self::A64X,
            ("w", Arch::A64) => Self::A64W,
            ("simd", Arch::A64) => Self::A64Simd,
            _ => return None,
        })
    }

    fn holds(self, register: Reg) -> bool {
        match register {
            Reg::X86(register) => match self {
                Self::R8 => register.is_gpr8(),
                Self::R16 => register.is_gpr16(),
                Self::R32 => register.is_gpr32(),
                Self::R64 => register.is_gpr64(),
                Self::Xmm => register.is_xmm(),
                Self::Ymm => register.is_ymm(),
                Self::Zmm => register.is_zmm(),
                Self::Segment => register.is_segment_register(),
                _ => false,
            },
            Reg::A64(register) => match self {
                Self::A64X => matches!(register, A64Reg::X(_) | A64Reg::Xzr | A64Reg::Sp),
                Self::A64W => matches!(register, A64Reg::W(_) | A64Reg::Wzr | A64Reg::Wsp),
                Self::A64Simd => matches!(register, A64Reg::V(_)),
                _ => false,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum OperandPattern {
    Any,
    AnyRegister,
    Class(Class),
    Register(Reg),
    AnyImmediate,
    /// An immediate, or a direct target or computed address, equal to the
    /// number.
    Number(i128),
    Immediate(i128),
    Memory {
        displacement: Option<i128>,
        base: Option<Reg>,
        address: Option<u64>,
    },
    /// Resolved addresses of a `->` constraint (several for a name).
    Target(Vec<u64>),
}

#[derive(Debug, Clone, PartialEq)]
struct InsnPattern {
    /// `None` for `*`.
    mnemonics: Option<Vec<String>>,
    x86: Vec<Mnemonic>,
    operands: Vec<OperandPattern>,
    /// The `->name` constraints, resolved by [`Pattern::resolve`].
    targets: Vec<(usize, String)>,
}

/// A parsed instruction pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct Pattern {
    arch: Arch,
    instructions: Vec<InsnPattern>,
    /// The pattern as written, normalized.
    text: String,
}

/// Parse a number: decimal or `0x` hexadecimal, with an optional `-`.
pub fn parse_number(text: &str) -> Result<i128> {
    let text = text.trim();
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let magnitude = if let Some(hex) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        ensure!(
            (1..=16).contains(&hex.len())
                && hex.bytes().all(|b| b.is_ascii_hexdigit() || b == b'_'),
            "`{text}` is not a number: use decimal or 0x hexadecimal of at most 64 bits"
        );
        i128::from(u64::from_str_radix(&hex.replace('_', ""), 16)?)
    } else {
        ensure!(
            (1..=20).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_digit()),
            "`{text}` is not a number: use decimal or 0x hexadecimal of at most 64 bits"
        );
        i128::from(digits.parse::<u64>()?)
    };
    let value = if negative { -magnitude } else { magnitude };
    ensure!(
        value >= i128::from(i64::MIN),
        "`{text}` is below the smallest 64-bit signed number"
    );
    Ok(value)
}

/// True when `wanted` equals `value` read at `width` bits, signed or not.
pub fn equal_at_width(wanted: i128, value: u64, width: u8) -> bool {
    let mask = mask(width);
    if wanted < 0 {
        let low = -(1_i128 << (width - 1));
        wanted >= low && (wanted as u64) & mask == value & mask
    } else {
        wanted <= i128::from(mask) && wanted as u64 == value & mask
    }
}

/// The 32-bit value a 64-bit value is the sign extension of, when bit 31 is
/// set and every bit above it too: `0xffff_ffff_edb8_8320` holds
/// `0xedb8_8320`. A 32-bit constant put in a 64-bit register (AArch64
/// `movn`/`movk`, x86 `movabs`) is often built or printed this way.
pub fn sign_extended_low32(value: u64) -> Option<u64> {
    (value >> 31 == 0x1_ffff_ffff).then_some(value & 0xffff_ffff)
}

/// True when a value of `width` bits holds `wanted` at that width, or, for a
/// 64-bit value, as the sign extension of a 32-bit `wanted`; the width that
/// matched.
pub fn value_equals(wanted: i128, value: u64, width: u8) -> Option<u8> {
    if equal_at_width(wanted, value, width) {
        return Some(width);
    }
    match sign_extended_low32(value) {
        Some(low) if width == 64 && equal_at_width(wanted, low, 32) => Some(32),
        _ => None,
    }
}

/// True when an immediate operand holds `wanted` at its own width or at its
/// encoded width (or as a sign-extended 32-bit value, [`value_equals`]).
pub fn immediate_equals(op: &Op, wanted: i128) -> Option<u8> {
    let Op::Imm {
        value,
        width,
        encoded,
    } = *op
    else {
        return None;
    };
    if let Some(width) = value_equals(wanted, value, width) {
        return Some(width);
    }
    match encoded {
        Some((value, width)) if equal_at_width(wanted, value, width) => Some(width),
        _ => None,
    }
}

/// The search spelling of x86 condition aliases: `jz` is `je`.
fn x86_alias(name: &str) -> String {
    const SUFFIXES: &[(&str, &str)] = &[
        ("z", "e"),
        ("nz", "ne"),
        ("c", "b"),
        ("nc", "ae"),
        ("nae", "b"),
        ("nb", "ae"),
        ("na", "be"),
        ("nbe", "a"),
        ("nge", "l"),
        ("nl", "ge"),
        ("ng", "le"),
        ("nle", "g"),
        ("pe", "p"),
        ("po", "np"),
    ];
    for prefix in ["cmov", "set", "j"] {
        if let Some(suffix) = name.strip_prefix(prefix)
            && let Some((_, canonical)) = SUFFIXES.iter().find(|(alias, _)| *alias == suffix)
        {
            return format!("{prefix}{canonical}");
        }
    }
    name.to_owned()
}

fn x86_mnemonic(name: &str) -> Option<Mnemonic> {
    let wanted = x86_alias(name);
    Mnemonic::values().find(|mnemonic| x86_name(*mnemonic) == wanted)
}

fn parse_register(text: &str, arch: Arch) -> Option<Reg> {
    match arch {
        Arch::X86_64 | Arch::X86_32 => Register::values()
            .find(|register| {
                *register != Register::None && format!("{register:?}").eq_ignore_ascii_case(text)
            })
            .map(Reg::X86),
        Arch::A64 => {
            let register = match text {
                "sp" => A64Reg::Sp,
                "wsp" => A64Reg::Wsp,
                "xzr" => A64Reg::Xzr,
                "wzr" => A64Reg::Wzr,
                "fp" => A64Reg::X(29),
                "lr" => A64Reg::X(30),
                _ => {
                    let (class, number) = text.split_at(1.min(text.len()));
                    let number: u8 = number.parse().ok()?;
                    match class {
                        "x" if number <= 30 => A64Reg::X(number),
                        "w" if number <= 30 => A64Reg::W(number),
                        "v" | "q" | "d" | "s" | "h" | "b" if number <= 31 => A64Reg::V(number),
                        _ => return None,
                    }
                }
            };
            Some(Reg::A64(register))
        }
    }
}

fn parse_operand(
    text: &str,
    arch: Arch,
    position: usize,
    targets: &mut Vec<(usize, String)>,
) -> Result<OperandPattern> {
    let text = text.trim();
    let lower = text.to_ascii_lowercase();
    ensure!(
        !lower.is_empty(),
        "an operand constraint is empty; use `_` for any operand"
    );
    if let Some(target) = text.strip_prefix("->") {
        let target = target.trim();
        ensure!(!target.is_empty(), "`->` needs an address or a name");
        if target.starts_with("0x") || target.starts_with("0X") {
            let value = parse_number(target)?;
            ensure!(value >= 0, "a target address cannot be negative");
            return Ok(OperandPattern::Target(vec![value as u64]));
        }
        ensure!(target.len() <= 512, "a target name is at most 512 bytes");
        targets.push((position, target.to_owned()));
        return Ok(OperandPattern::Target(Vec::new()));
    }
    Ok(match lower.as_str() {
        "_" => OperandPattern::Any,
        "reg" => OperandPattern::AnyRegister,
        "imm" => OperandPattern::AnyImmediate,
        "mem" => OperandPattern::Memory {
            displacement: None,
            base: None,
            address: None,
        },
        _ => {
            if let Some(name) = lower.strip_prefix("reg=") {
                let example = match arch {
                    Arch::A64 => "x0",
                    Arch::X86_64 | Arch::X86_32 => "rax",
                };
                OperandPattern::Register(parse_register(name.trim(), arch).ok_or_else(|| {
                    anyhow::anyhow!(
                        "`{text}` is not a valid {} register; use `reg=<name>` with a supported name such as `reg={example}`",
                        arch.name()
                    )
                })?)
            } else if let Some(class) = Class::parse(&lower, arch) {
                OperandPattern::Class(class)
            } else if let Some(value) = lower.strip_prefix("imm=") {
                OperandPattern::Immediate(parse_number(value)?)
            } else if let Some(fields) = lower.strip_prefix("mem:") {
                let mut displacement = None;
                let mut base = None;
                let mut address = None;
                for field in fields.split(':') {
                    let Some((key, value)) = field.split_once('=') else {
                        bail!("memory constraint `{field}` must be disp=, base= or addr=");
                    };
                    match key.trim() {
                        "disp" => displacement = Some(parse_number(value)?),
                        "base" => {
                            base = Some(parse_register(value.trim(), arch).ok_or_else(|| {
                                anyhow::anyhow!("`{value}` is not a {} register name", arch.name())
                            })?)
                        }
                        "addr" => {
                            let value = parse_number(value)?;
                            ensure!(value >= 0, "an address cannot be negative");
                            address = Some(value as u64);
                        }
                        other => bail!("memory constraint `{other}` must be disp, base or addr"),
                    }
                }
                OperandPattern::Memory {
                    displacement,
                    base,
                    address,
                }
            } else if lower.starts_with(|c: char| c.is_ascii_digit() || c == '-') {
                OperandPattern::Number(parse_number(&lower)?)
            } else if let Some(register) = parse_register(&lower, arch) {
                OperandPattern::Register(register)
            } else {
                bail!(
                    "operand constraint `{text}` is not understood. Use _, reg, a register class \
                     (x86 `r8` means any 8-bit register), `reg=<name>` for an exact {} register, \
                     imm, imm=<n>, a number, mem, mem:disp=<n>, \
                     mem:base=<reg>, mem:addr=<n>, or -><address or name>",
                    arch.name()
                );
            }
        }
    })
}

impl Pattern {
    /// Parse `mnemonic op, op; mnemonic op ...` for `arch`.
    pub fn parse(text: &str, arch: Arch) -> Result<Self> {
        ensure!(
            text.len() <= 4096,
            "an instruction pattern is at most 4096 bytes"
        );
        let mut instructions = Vec::new();
        let mut normalized = Vec::new();
        for part in text.split(';') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            ensure!(
                instructions.len() < MAX_SEQUENCE,
                "an instruction pattern has at most {MAX_SEQUENCE} instructions"
            );
            let (mnemonic, rest) = match part.find(char::is_whitespace) {
                Some(at) => (&part[..at], part[at..].trim()),
                None => (part, ""),
            };
            let mnemonic = mnemonic.to_ascii_lowercase();
            let (mnemonics, x86) = if mnemonic == "*" {
                (None, Vec::new())
            } else {
                let names: Vec<String> = mnemonic.split('|').map(str::to_owned).collect();
                ensure!(
                    names.len() <= MAX_ALTERNATIVES && names.iter().all(|name| !name.is_empty()),
                    "a mnemonic has 1 to {MAX_ALTERNATIVES} alternatives separated by `|`"
                );
                let mut x86 = Vec::new();
                if arch != Arch::A64 {
                    for name in &names {
                        match x86_mnemonic(name) {
                            Some(found) => x86.push(found),
                            None => bail!(
                                "`{name}` is not an x86 mnemonic of the decoder (iced-x86 \
                                 names in lower case, such as mov, call, jne, cmovae)"
                            ),
                        }
                    }
                }
                (Some(names), x86)
            };
            let mut operands = Vec::new();
            let mut targets = Vec::new();
            if !rest.is_empty() {
                for (position, operand) in rest.split(',').enumerate() {
                    ensure!(
                        position < MAX_OPERAND_PATTERNS,
                        "an instruction has at most {MAX_OPERAND_PATTERNS} operand constraints"
                    );
                    operands.push(parse_operand(operand, arch, position, &mut targets)?);
                }
            }
            normalized.push(if rest.is_empty() {
                mnemonic.clone()
            } else {
                format!(
                    "{mnemonic} {}",
                    rest.split(',')
                        .map(str::trim)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            });
            instructions.push(InsnPattern {
                mnemonics,
                x86,
                operands,
                targets,
            });
        }
        ensure!(
            !instructions.is_empty(),
            "an instruction pattern needs at least one instruction"
        );
        Ok(Self {
            arch,
            instructions,
            text: normalized.join("; "),
        })
    }

    pub fn len(&self) -> usize {
        self.instructions.len()
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    /// Every `->name` constraint, for resolution.
    pub fn target_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for instruction in &self.instructions {
            for (_, name) in &instruction.targets {
                if !names.contains(name) {
                    names.push(name.clone());
                }
            }
        }
        names
    }

    /// Resolve the `->` constraints: `resolve` maps a name to its addresses.
    pub fn resolve(&mut self, resolve: &dyn Fn(&str) -> Vec<u64>) {
        for instruction in &mut self.instructions {
            for (position, name) in &instruction.targets {
                instruction.operands[*position] = OperandPattern::Target(resolve(name));
            }
        }
    }

    /// True when the instructions of `window` (consecutive, oldest first)
    /// match the pattern.
    #[cfg(test)]
    pub fn matches(&self, window: &[Insn]) -> bool {
        window.len() == self.instructions.len() && self.matches_by(|index| &window[index])
    }

    /// As [`Pattern::matches`], with instruction `i` of the window given by
    /// `insn(i)` for each `i` below [`Pattern::len`].
    pub fn matches_by<'a>(&self, insn: impl Fn(usize) -> &'a Insn) -> bool {
        self.instructions
            .iter()
            .enumerate()
            .all(|(index, pattern)| pattern.matches(insn(index), self.arch))
    }
}

impl InsnPattern {
    fn mnemonic_matches(&self, insn: &Insn) -> bool {
        let Some(names) = &self.mnemonics else {
            return true;
        };
        match insn.mnemonic {
            MnemonicId::X86(mnemonic) => self.x86.contains(&mnemonic),
            MnemonicId::A64(_) => {
                let opcode = name_text(&insn.names[0]);
                let alias = name_text(&insn.names[1]);
                names.iter().any(|name| name == opcode || name == alias)
            }
        }
    }

    fn matches(&self, insn: &Insn, _arch: Arch) -> bool {
        if !self.mnemonic_matches(insn) {
            return false;
        }
        let ops = insn.ops();
        if self.operands.len() > ops.len() {
            return false;
        }
        self.operands
            .iter()
            .zip(ops)
            .all(|(pattern, op)| operand_matches(pattern, op, insn.flow))
    }
}

fn operand_matches(pattern: &OperandPattern, op: &Op, flow: Flow) -> bool {
    match pattern {
        OperandPattern::Any => true,
        OperandPattern::AnyRegister => matches!(op, Op::Reg(_)),
        OperandPattern::Class(class) => matches!(op, Op::Reg(register) if class.holds(*register)),
        OperandPattern::Register(wanted) => matches!(op, Op::Reg(register) if register == wanted),
        OperandPattern::AnyImmediate => matches!(op, Op::Imm { .. }),
        OperandPattern::Immediate(value) => immediate_equals(op, *value).is_some(),
        OperandPattern::Number(value) => match op {
            Op::Imm { .. } => immediate_equals(op, *value).is_some(),
            Op::Target(address) | Op::Address(address) => *value >= 0 && *value as u64 == *address,
            _ => false,
        },
        OperandPattern::Memory {
            displacement,
            base,
            address,
        } => {
            let Op::Mem {
                base: op_base,
                displacement: op_displacement,
                address: op_address,
                ..
            } = op
            else {
                // `mem:addr=` also matches an address computed without a
                // memory access (AArch64 adr, adrp).
                return matches!(
                    (op, displacement, base, address),
                    (Op::Address(found), None, None, Some(wanted)) if found == wanted
                );
            };
            displacement.is_none_or(|wanted| wanted == i128::from(*op_displacement))
                && base.is_none_or(|wanted| *op_base == Some(wanted))
                && address.is_none_or(|wanted| *op_address == Some(wanted))
        }
        OperandPattern::Target(addresses) => match op {
            Op::Target(address) => addresses.contains(address),
            Op::Mem {
                address: Some(slot),
                ..
            } if matches!(flow, Flow::Call | Flow::Branch) => addresses.contains(slot),
            _ => false,
        },
    }
}

/// Keys of the persistent search index (`super::index`): an instruction is
/// filed under its mnemonic and the kind (or register) of its first operand.
/// A pattern instruction names the keys every instruction it can match is
/// filed under, so the index's candidates are a superset of the matches;
/// each candidate is then matched exactly.
pub mod keys {
    use super::*;

    /// `insn` key class: x86 mnemonic, AArch64 opcode or alias name.
    const X86: u64 = 1;
    const A64: u64 = 2;

    /// The first operand's descriptor: 0 none, 1 immediate, 2 memory,
    /// 3 direct target, 4 computed address, 5 other, 0x100 + a register.
    fn descriptor(op: Option<&Op>) -> u16 {
        match op {
            None => 0,
            Some(Op::Imm { .. }) => 1,
            Some(Op::Mem { .. }) => 2,
            Some(Op::Target(_)) => 3,
            Some(Op::Address(_)) => 4,
            Some(Op::Other) => 5,
            Some(Op::Reg(register)) => 0x100 + register_code(*register),
        }
    }

    fn register_code(register: Reg) -> u16 {
        match register {
            Reg::X86(register) => register as u16,
            Reg::A64(register) => match register {
                A64Reg::X(n) => u16::from(n),
                A64Reg::W(n) => 32 + u16::from(n),
                A64Reg::Xzr => 64,
                A64Reg::Wzr => 65,
                A64Reg::Sp => 66,
                A64Reg::Wsp => 67,
                A64Reg::V(n) => 80 + u16::from(n),
            },
        }
    }

    /// FNV-1a of a name, 32 bits (a collision only adds candidates).
    fn name_code(name: &str) -> u64 {
        let mut hash: u32 = 0x811c_9dc5;
        for byte in name.bytes() {
            hash = (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193);
        }
        u64::from(hash)
    }

    fn key(class: u64, mnemonic: u64, descriptor: u16) -> u64 {
        (class << 56) | (mnemonic << 16) | u64::from(descriptor)
    }

    /// The prefix range of every key of a mnemonic, whatever its operand.
    fn all(class: u64, mnemonic: u64) -> (u64, u64) {
        (key(class, mnemonic, 0), key(class, mnemonic, u16::MAX))
    }

    /// The keys an instruction is filed under (one or two).
    pub fn of(insn: &Insn, out: &mut Vec<u64>) {
        let descriptor = descriptor(insn.ops().first());
        match insn.mnemonic {
            MnemonicId::X86(mnemonic) => out.push(key(X86, mnemonic as u64, descriptor)),
            MnemonicId::A64(_) => {
                let opcode = name_text(&insn.names[0]);
                let alias = name_text(&insn.names[1]);
                out.push(key(A64, name_code(opcode), descriptor));
                if alias != opcode {
                    out.push(key(A64, name_code(alias), descriptor));
                }
            }
        }
    }

    /// Key ranges (inclusive) that hold every instruction pattern
    /// instruction `index` can match, or `None` when it can match any
    /// mnemonic (`*`).
    pub fn ranges(pattern: &Pattern, index: usize) -> Option<Vec<(u64, u64)>> {
        let instruction = pattern.instructions.get(index)?;
        let names = instruction.mnemonics.as_ref()?;
        let mnemonics: Vec<(u64, u64)> = match pattern.arch {
            Arch::A64 => names.iter().map(|name| (A64, name_code(name))).collect(),
            _ => instruction
                .x86
                .iter()
                .map(|mnemonic| (X86, *mnemonic as u64))
                .collect(),
        };
        let descriptors = descriptors(instruction.operands.first(), pattern.arch);
        let mut out = Vec::new();
        for (class, mnemonic) in mnemonics {
            match &descriptors {
                None => out.push(all(class, mnemonic)),
                Some(descriptors) => {
                    for descriptor in descriptors {
                        let key = key(class, mnemonic, *descriptor);
                        out.push((key, key));
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        Some(out)
    }

    /// The first-operand descriptors a constraint admits, `None` for any.
    fn descriptors(constraint: Option<&OperandPattern>, arch: Arch) -> Option<Vec<u16>> {
        let registers = |filter: &dyn Fn(Reg) -> bool| -> Vec<u16> {
            let all: Vec<Reg> = match arch {
                Arch::A64 => (0..31)
                    .flat_map(|n| [A64Reg::X(n), A64Reg::W(n)])
                    .chain([A64Reg::Xzr, A64Reg::Wzr, A64Reg::Sp, A64Reg::Wsp])
                    .chain((0..32).map(A64Reg::V))
                    .map(Reg::A64)
                    .collect(),
                _ => Register::values()
                    .filter(|register| *register != Register::None)
                    .map(Reg::X86)
                    .collect(),
            };
            all.into_iter()
                .filter(|register| filter(*register))
                .map(|register| 0x100 + register_code(register))
                .collect()
        };
        Some(match constraint? {
            OperandPattern::Any => return None,
            OperandPattern::AnyRegister => registers(&|_| true),
            OperandPattern::Class(class) => registers(&|register| class.holds(register)),
            OperandPattern::Register(wanted) => vec![0x100 + register_code(*wanted)],
            OperandPattern::AnyImmediate | OperandPattern::Immediate(_) => vec![1],
            OperandPattern::Number(_) => vec![1, 3, 4],
            OperandPattern::Memory { .. } => vec![2, 4],
            OperandPattern::Target(_) => vec![2, 3],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x64(bytes: &[u8], address: u64) -> Insn {
        decode_x86(64, bytes, address).expect("decodes")
    }

    fn a64(word: u32, address: u64) -> Insn {
        decode_a64(&word.to_le_bytes(), address, &mut String::new()).expect("decodes")
    }

    fn matches(pattern: &str, arch: Arch, window: &[Insn]) -> bool {
        Pattern::parse(pattern, arch).unwrap().matches(window)
    }

    #[test]
    fn x86_mnemonics_registers_immediates_and_memory() {
        // mov eax, 0xedb88320
        let mov = x64(&[0xb8, 0x20, 0x83, 0xb8, 0xed], 0x1000);
        assert!(matches("mov eax, 0xedb88320", Arch::X86_64, &[mov]));
        assert!(matches("mov r32, imm", Arch::X86_64, &[mov]));
        assert!(matches("mov|xor reg", Arch::X86_64, &[mov]));
        assert!(matches("* _, imm=-306674912", Arch::X86_64, &[mov]));
        assert!(!matches("mov rax, imm", Arch::X86_64, &[mov]));
        assert!(!matches("mov eax, 0xedb88321", Arch::X86_64, &[mov]));
        // sub rsp, 0x28 (imm8 sign-extended to 64 bits)
        let sub = x64(&[0x48, 0x83, 0xec, 0x28], 0x1005);
        assert!(matches("sub rsp, 0x28", Arch::X86_64, &[sub]));
        // and rax, -16: encoded imm8 0xf0, value 0xffff_ffff_ffff_fff0
        let and = x64(&[0x48, 0x83, 0xe0, 0xf0], 0x1009);
        assert!(matches("and rax, -16", Arch::X86_64, &[and]));
        assert!(matches("and rax, 0xf0", Arch::X86_64, &[and]));
        // mov rax, [rip + 0x10]: 7 bytes, address 0x100d + 7 + 0x10
        let load = x64(&[0x48, 0x8b, 0x05, 0x10, 0, 0, 0], 0x100d);
        assert!(matches("mov rax, mem:addr=0x1024", Arch::X86_64, &[load]));
        assert!(!matches("mov rax, mem:base=rbp", Arch::X86_64, &[load]));
        // mov rcx, [rbp - 8]
        let local = x64(&[0x48, 0x8b, 0x4d, 0xf8], 0x2000);
        assert!(matches(
            "mov r64, mem:base=rbp:disp=-8",
            Arch::X86_64,
            &[local]
        ));
        assert!(matches(
            "mov r64, mem:base=rbp; sub rsp, 0x28",
            Arch::X86_64,
            &[local, sub]
        ));
    }

    #[test]
    fn x86_exact_register_does_not_confuse_r8_with_byte_register_class() {
        // mov [rdx + 0x58], r8; mov [rdx + 0x58], r9; mov [rdx + 0x58], al
        let store_r8 = x64(&[0x4c, 0x89, 0x42, 0x58], 0x3000);
        let store_r9 = x64(&[0x4c, 0x89, 0x4a, 0x58], 0x3004);
        let store_al = x64(&[0x88, 0x42, 0x58], 0x3008);
        assert!(matches(
            "mov mem:disp=0x58, reg=r8",
            Arch::X86_64,
            &[store_r8]
        ));
        assert!(!matches(
            "mov mem:disp=0x58, reg=r8",
            Arch::X86_64,
            &[store_r9]
        ));
        assert!(!matches(
            "mov mem:disp=0x58, reg=r8",
            Arch::X86_64,
            &[store_al]
        ));
        assert!(!matches("mov mem:disp=0x58, r8", Arch::X86_64, &[store_r8]));
        assert!(matches("mov mem:disp=0x58, r8", Arch::X86_64, &[store_al]));
        assert!(matches(
            "mov mem:disp=0x58, reg=al",
            Arch::X86_64,
            &[store_al]
        ));
        assert!(!matches(
            "mov mem:disp=0x58, reg=al",
            Arch::X86_64,
            &[store_r8]
        ));
    }

    #[test]
    fn x86_branch_targets_and_condition_aliases() {
        // jne 0x1010 from 0x1000 (75 0e)
        let jne = x64(&[0x75, 0x0e], 0x1000);
        assert!(matches("jnz ->0x1010", Arch::X86_64, &[jne]));
        assert!(matches("jne 0x1010", Arch::X86_64, &[jne]));
        assert!(!matches("je ->0x1010", Arch::X86_64, &[jne]));
        // call [rip + 0x100] at 0x2000: slot 0x2000 + 6 + 0x100
        let call = x64(&[0xff, 0x15, 0x00, 0x01, 0, 0], 0x2000);
        let mut pattern = Pattern::parse("call ->CreateFileW", Arch::X86_64).unwrap();
        assert_eq!(pattern.target_names(), ["CreateFileW"]);
        pattern.resolve(&|name| {
            if name == "CreateFileW" {
                vec![0x2106]
            } else {
                Vec::new()
            }
        });
        assert!(pattern.matches(&[call]));
        assert!(
            !Pattern::parse("call ->0x2107", Arch::X86_64)
                .unwrap()
                .matches(&[call])
        );
    }

    #[test]
    fn a64_opcodes_aliases_and_addresses() {
        // movz x0, #0x8320 ; movk x0, #0xedb8, lsl #16
        let movz = a64(0xd290_6400, 0x4000);
        let movk = a64(0xf2bd_b700, 0x4004);
        assert!(matches("movz x0, imm; movk x0", Arch::A64, &[movz, movk]));
        assert!(matches("mov|movz x", Arch::A64, &[movz]));
        // bl from 0x4008, imm26 0x3fe words: 0x5000
        let bl = a64(0x9400_03fe, 0x4008);
        assert!(matches("bl ->0x5000", Arch::A64, &[bl]));
        assert!(!matches("bl ->0x4ff0", Arch::A64, &[bl]));
        // adrp x1, page +0x1000
        let adrp = a64(0xb000_0001, 0x4010);
        assert!(matches("adrp x1, mem:addr=0x5000", Arch::A64, &[adrp]));
        // mov x29, sp (add x29, sp, #0)
        let mov = a64(0x9100_03fd, 0x4014);
        assert!(matches("mov fp, sp", Arch::A64, &[mov]));
        assert!(matches("add x29, sp, 0", Arch::A64, &[mov]));
        assert!(matches("movz reg=x0, imm", Arch::A64, &[movz]));
        assert!(!matches("movz reg=x1, imm", Arch::A64, &[movz]));
        assert!(matches("movz x, imm", Arch::A64, &[movz]));
    }

    #[test]
    fn rejects_malformed_patterns() {
        for bad in [
            "",
            ";;",
            "notamnemonic rax",
            "mov rax, 0xzz",
            "mov rax, mem:size=4",
            "mov rax, ",
            "mov a, b, c, d, e, f",
            "mov ->",
            "mov 99999999999999999999999",
            "mov -0x8000000000000001",
        ] {
            assert!(Pattern::parse(bad, Arch::X86_64).is_err(), "{bad:?}");
        }
        let long = ["nop"; MAX_SEQUENCE + 1].join(";");
        assert!(Pattern::parse(&long, Arch::X86_64).is_err());
        assert!(Pattern::parse("ldr x0, w99", Arch::A64).is_err());
        assert!(Pattern::parse(&"x".repeat(5000), Arch::A64).is_err());
        for bad in ["mov reg=", "mov reg=notareg", "mov reg=x0"] {
            let error = Pattern::parse(bad, Arch::X86_64).unwrap_err();
            assert!(error.to_string().contains("reg=<name>"), "{bad:?}: {error}");
        }
        for bad in ["mov reg=x31", "mov reg=rax"] {
            let error = Pattern::parse(bad, Arch::A64).unwrap_err();
            assert!(error.to_string().contains("reg=<name>"), "{bad:?}: {error}");
        }
    }

    #[test]
    fn widths_compare_signed_and_unsigned() {
        assert!(equal_at_width(-1, 0xff, 8));
        assert!(equal_at_width(255, 0xff, 8));
        assert!(!equal_at_width(256, 0x00, 8));
        assert!(!equal_at_width(-129, 0x7f, 8));
        assert!(equal_at_width(-1, u64::MAX, 64));
        assert!(equal_at_width(i128::from(u64::MAX), u64::MAX, 64));
    }
}
