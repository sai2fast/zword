//! MIPS32/MIPS64 semantics for zword IR (O32, N32 and N64, either byte
//! order), from the MIPS64 Architecture for Programmers Volume II.
//!
//! Register roots are `mips32_*` (O32: 32-bit GPRs, HI/LO and FPRs) and
//! `mips64_*` (N32/N64: 64-bit). zword's memory is little-endian, so a
//! big-endian access is a whole-value `ByteSwap` of it (exact for every
//! consumer; the pseudocode prints it as a plain dereference).
//!
//! A delayed transfer and its slot are lifted together: the transfer's record
//! carries the latched operands the slot overwrites, the link write when the
//! slot reads the link register, then the slot's own effects; the slot's
//! record carries the control effect alone. The slot runs after the branch
//! reads its operands and before control moves, so this order is exact, and
//! the control effect stays last in its block. A branch-likely's taken slot
//! is its own block (as the traversal builds it).
//!
//! Exact: integer arithmetic, logic, shifts and rotates, set-less-than,
//! conditional moves, bit-field extract and insert, sign extensions and byte
//! swaps, HI/LO multiplies and moves, aligned loads and stores, FPR loads,
//! stores and GPR moves, `rdhwr $29`, hints. Partial on a defined domain:
//! division (no zero divisor, no signed overflow) and the conditional traps
//! (the path that does not trap). Calls through `$ra` are `AbiCall` under
//! the image's convention (an assumption about the callee: `partial`).
//! Everything else is an opaque effect naming the instruction.

use crate::analysis::{Block, InstructionRecord, MIPS_BEFORE_SLOT, MIPS_LOCAL_CALL, MIPS_SLOT_END};
use crate::ir::{
    Aarch64TrapKind, BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress,
    EffectiveAddressParts, InstructionIr, LiftStatus, Location, MipsPredicate, RegisterSlice,
    SelectCondition, Value, decode_hex_into, opaque,
};
use crate::mips64::{Abi, Flow, Insn, Op, Variant};

macro_rules! roots {
    ($prefix:literal) => {
        [
            concat!($prefix, "0"),
            concat!($prefix, "1"),
            concat!($prefix, "2"),
            concat!($prefix, "3"),
            concat!($prefix, "4"),
            concat!($prefix, "5"),
            concat!($prefix, "6"),
            concat!($prefix, "7"),
            concat!($prefix, "8"),
            concat!($prefix, "9"),
            concat!($prefix, "10"),
            concat!($prefix, "11"),
            concat!($prefix, "12"),
            concat!($prefix, "13"),
            concat!($prefix, "14"),
            concat!($prefix, "15"),
            concat!($prefix, "16"),
            concat!($prefix, "17"),
            concat!($prefix, "18"),
            concat!($prefix, "19"),
            concat!($prefix, "20"),
            concat!($prefix, "21"),
            concat!($prefix, "22"),
            concat!($prefix, "23"),
            concat!($prefix, "24"),
            concat!($prefix, "25"),
            concat!($prefix, "26"),
            concat!($prefix, "27"),
            concat!($prefix, "28"),
            concat!($prefix, "29"),
            concat!($prefix, "30"),
            concat!($prefix, "31"),
        ]
    };
}

/// The register roots of one register width.
pub(crate) struct Names {
    pub(crate) gpr: [&'static str; 32],
    pub(crate) fpr: [&'static str; 32],
    pub(crate) hi: &'static str,
    pub(crate) lo: &'static str,
    /// The UserLocal register `rdhwr $29` reads (the thread pointer).
    pub(crate) ulr: &'static str,
    latch: [&'static str; 3],
}

pub(crate) static MIPS32: Names = Names {
    gpr: roots!("mips32_r"),
    fpr: roots!("mips32_f"),
    hi: "mips32_hi",
    lo: "mips32_lo",
    ulr: "mips32_ulr",
    latch: ["mips32_latch0", "mips32_latch1", "mips32_latch2"],
};

pub(crate) static MIPS64: Names = Names {
    gpr: roots!("mips64_r"),
    fpr: roots!("mips64_f"),
    hi: "mips64_hi",
    lo: "mips64_lo",
    ulr: "mips64_ulr",
    latch: ["mips64_latch0", "mips64_latch1", "mips64_latch2"],
};

pub(crate) fn names(variant: Variant) -> &'static Names {
    match variant.abi {
        Abi::O32 => &MIPS32,
        _ => &MIPS64,
    }
}

/// A register root of this family (for the decompiler's partial-domain
/// rule and root widths).
pub(crate) fn is_root(root: &str) -> bool {
    root.starts_with("mips32_") || root.starts_with("mips64_")
}

/// The convention calls follow in an image of this variant.
pub(crate) fn convention(variant: Variant) -> CallConvention {
    match (variant.abi, variant.big_endian) {
        (Abi::O32, false) => CallConvention::Mips32O32,
        (Abi::O32, true) => CallConvention::Mips32O32Be,
        (Abi::N32, false) => CallConvention::MipsN32,
        (Abi::N32, true) => CallConvention::MipsN32Be,
        (Abi::N64, false) => CallConvention::MipsN64,
        (Abi::N64, true) => CallConvention::MipsN64Be,
    }
}

/// The variant of one of this family's conventions.
pub(crate) fn convention_variant(convention: CallConvention) -> Option<Variant> {
    Some(match convention {
        CallConvention::Mips32O32 => Variant::new(Abi::O32, false),
        CallConvention::Mips32O32Be => Variant::new(Abi::O32, true),
        CallConvention::MipsN32 => Variant::new(Abi::N32, false),
        CallConvention::MipsN32Be => Variant::new(Abi::N32, true),
        CallConvention::MipsN64 => Variant::new(Abi::N64, false),
        CallConvention::MipsN64Be => Variant::new(Abi::N64, true),
        _ => return None,
    })
}

/// A partial instruction of this family whose partial state is only the
/// domain of its values (division without a zero divisor or overflow) or
/// the non-trapping path of a conditional trap: every effect is a write of
/// one of this family's registers (or none), so no other register becomes
/// unknown.
pub(crate) fn defined_domain_partial(instruction: &InstructionIr) -> bool {
    instruction.status == LiftStatus::Partial
        && instruction.effects.iter().all(|effect| match effect {
            Effect::Nop => true,
            Effect::Write {
                destination: Location::Register { slice },
                ..
            } => is_root(&slice.root),
            Effect::Aarch64Divide { destination, .. } => is_root(&destination.root),
            _ => false,
        })
}

mod ce;
pub(crate) use ce::Plan as CePlan;

pub(crate) fn lift_block(block: &Block, variant: Variant, entry: u64) -> Vec<InstructionIr> {
    lift_with_ce_pairs(block, variant, entry, None)
}

pub(crate) fn lift_with_ce_pairs(
    block: &Block,
    variant: Variant,
    entry: u64,
    ce: Option<&CePlan>,
) -> Vec<InstructionIr> {
    let lifter = Lifter::new(variant);
    lifter
        .entry_t9
        .set((block.start == entry).then(|| variant.wrap(entry)));
    let mut lifted = Vec::with_capacity(block.instructions.len());
    let mut rows = block.instructions.iter().peekable();
    while let Some(record) = rows.next() {
        if matches!(record.flow.as_str(), MIPS_BEFORE_SLOT | MIPS_LOCAL_CALL)
            && let Some(slot) = rows.peek()
            && slot.flow == MIPS_SLOT_END
            && variant.advance(record.address, 4) == slot.address
        {
            let slot = rows.next().expect("peeked delay slot");
            lifted.extend(lifter.pair(
                record,
                slot,
                ce.and_then(|plan| plan.words.get(&slot.address)),
                ce.is_some_and(|plan| plan.checked.contains(&slot.address)),
            ));
            lifter.observe_writes(record);
            lifter.observe_writes(slot);
        } else if record.flow == "conditional_branch"
            && let Some(insn) = lifter.decode(record)
            && insn.likely
            && record
                .successors
                .contains(&variant.advance(record.address, 4))
        {
            // Branch likely: taken, control enters the slot's own block.
            let slot = variant.advance(record.address, 4);
            lifted.push(match lifter.condition(&insn) {
                Some((predicate, left, right)) => instruction(
                    record,
                    LiftStatus::Exact,
                    vec![Effect::RiscvBranch {
                        target: slot,
                        predicate,
                        left,
                        right: Box::new(right),
                    }],
                ),
                None => opaque(
                    record,
                    &format!("MIPS {} condition is not modelled", insn.name),
                ),
            });
        } else {
            let mut result = match ce.and_then(|plan| plan.words.get(&record.address)) {
                Some(effect) => instruction(record, LiftStatus::Exact, vec![effect.clone()]),
                None => lifter.scalar_record(record),
            };
            if result.status == LiftStatus::Partial
                && ce.is_some_and(|plan| plan.divisions.contains(&record.address))
            {
                result.status = LiftStatus::Exact;
            }
            // The taken slot of a branch likely continues at the target.
            if record.flow == MIPS_SLOT_END
                && let [target] = record.successors.as_slice()
            {
                result.effects.push(Effect::Branch {
                    target: ControlTarget::Direct { address: *target },
                    condition: None,
                });
            }
            lifted.push(result);
            lifter.observe_writes(record);
        }
    }
    lifted
}

fn instruction(
    record: &InstructionRecord,
    status: LiftStatus,
    effects: Vec<Effect>,
) -> InstructionIr {
    InstructionIr {
        address: record.address,
        size: record.size,
        bytes: record.bytes.as_str().into(),
        status,
        effects: if effects.is_empty() {
            vec![Effect::Nop]
        } else {
            effects
        },
        pe_import: None,
    }
}

fn constant(value: u64, bits: u16) -> Value {
    let value = if bits >= 64 {
        value
    } else {
        value & ((1_u64 << bits) - 1)
    };
    Value::Constant { value, bits }
}

fn binary(op: BinaryOp, left: Value, right: Value, bits: u16) -> Value {
    Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits,
    }
}

fn extend(value: Value, bits: u16, signed: bool) -> Value {
    Value::Extend {
        value: Box::new(value),
        bits,
        signed,
    }
}

fn select(
    predicate: MipsPredicate,
    left: Value,
    right: Value,
    yes: Value,
    no: Value,
    bits: u16,
) -> Value {
    Value::Select {
        condition: SelectCondition::Compare {
            predicate,
            operands: Box::new([left, right]),
        },
        when_true: Box::new(yes),
        when_false: Box::new(no),
        bits,
    }
}

/// The low `bits` of a wider value.
fn truncate(value: Value, bits: u16) -> Value {
    binary(BinaryOp::Or, value, constant(0, bits), bits)
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    }
}

type Lifted = (LiftStatus, Vec<Effect>);

struct Lifter {
    variant: Variant,
    names: &'static Names,
    /// The general register width.
    bits: u16,
    /// In the entry block, until the code writes `$t9`: the function's own
    /// address, which `$t9` holds at entry under the PIC calling sequence
    /// (inferred from the ABI, so `$gp` setups become constants).
    entry_t9: std::cell::Cell<Option<u64>>,
}

impl Lifter {
    fn new(variant: Variant) -> Self {
        Self {
            variant,
            names: names(variant),
            bits: u16::from(variant.gpr_bits()),
            entry_t9: std::cell::Cell::new(None),
        }
    }

    /// Forget the entry value of `$t9` once a record writes it.
    fn observe_writes(&self, record: &InstructionRecord) {
        if self.entry_t9.get().is_some()
            && self
                .decode(record)
                .is_none_or(|insn| insn.writes & (1 << 25) != 0)
        {
            self.entry_t9.set(None);
        }
    }

    fn decode(&self, record: &InstructionRecord) -> Option<Insn> {
        let mut bytes = [0; 4];
        if record.size != 4 || decode_hex_into(&record.bytes, &mut bytes) != Some(4) {
            return None;
        }
        crate::mips64::decode(self.variant, record.address, &bytes)
    }

    fn wide(&self) -> bool {
        self.bits == 64
    }

    fn slice(root: &'static str, bits: u16) -> RegisterSlice {
        RegisterSlice {
            root: root.into(),
            low_bit: 0,
            bits: bits as u8,
        }
    }

    fn location(root: &'static str, bits: u16) -> Location {
        Location::Register {
            slice: Self::slice(root, bits),
        }
    }

    fn read_root(root: &'static str, bits: u16) -> Value {
        Value::Read {
            location: Box::new(Self::location(root, bits)),
        }
    }

    /// The low `bits` of a GPR; `$zero` reads as 0.
    fn gpr(&self, register: u8, bits: u16) -> Value {
        if register == 0 {
            return constant(0, bits);
        }
        if register == 25
            && let Some(entry) = self.entry_t9.get()
        {
            return constant(entry, bits);
        }
        Self::read_root(self.names.gpr[usize::from(register & 31)], bits)
    }

    fn reg(&self, register: u8) -> Value {
        self.gpr(register, self.bits)
    }

    fn write_root(root: &'static str, bits: u16, value: Value) -> Effect {
        Effect::Write {
            destination: Self::location(root, bits),
            value,
            zero_extend_upper: false,
        }
    }

    /// A whole-register write; a write of `$zero` has no effect.
    fn put(&self, register: u8, value: Value) -> Effect {
        if register == 0 {
            return Effect::Nop;
        }
        Self::write_root(self.names.gpr[usize::from(register & 31)], self.bits, value)
    }

    /// A 32-bit result written to a register: sign-extended on 64-bit code.
    fn put32(&self, register: u8, value: Value) -> Effect {
        self.put(register, self.sext32(value))
    }

    fn sext32(&self, value: Value) -> Value {
        if self.wide() {
            extend(value, 64, true)
        } else {
            value
        }
    }

    fn imm(&self, value: i64) -> Value {
        constant(value as u64, self.bits)
    }

    fn address_bits(&self) -> u16 {
        if self.variant.wide() { 64 } else { 32 }
    }

    fn address(&self, base: u8, offset: i64) -> EffectiveAddress {
        let bits = self.address_bits();
        let absolute = (base == 0).then(|| (offset as u64) & mask(u32::from(bits)));
        EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            linear_bits: None,
            base: (base != 0).then(|| Self::slice(self.names.gpr[usize::from(base & 31)], bits)),
            index: None,
            index_signed: false,
            scale: 1,
            displacement: if base == 0 { 0 } else { offset },
            address_bits: bits as u8,
            absolute,
        })
    }

    /// A value of `bits` read from memory in the target's byte order.
    fn load_value(&self, address: EffectiveAddress, bits: u16) -> Value {
        let raw = Value::Read {
            location: Box::new(Location::Memory { address, bits }),
        };
        if self.variant.big_endian && bits > 8 {
            Value::ByteSwap {
                value: Box::new(raw),
                bits,
                lane_bits: bits,
            }
        } else {
            raw
        }
    }

    fn store_value(&self, address: EffectiveAddress, bits: u16, value: Value) -> Effect {
        let value = if self.variant.big_endian && bits > 8 {
            Value::ByteSwap {
                value: Box::new(value),
                bits,
                lane_bits: bits,
            }
        } else {
            value
        };
        Effect::Write {
            destination: Location::Memory { address, bits },
            value,
            zero_extend_upper: false,
        }
    }

    fn load(&self, register: u8, base: u8, offset: i16, bits: u16, signed: bool) -> Effect {
        let address = self.address(base, i64::from(offset));
        if register == 0 {
            return Effect::DiscardLoad { address, bits };
        }
        let value = self.load_value(address, bits);
        self.put(
            register,
            if bits == self.bits {
                value
            } else {
                extend(value, self.bits, signed)
            },
        )
    }

    fn store(&self, register: u8, base: u8, offset: i16, bits: u16) -> Effect {
        let address = self.address(base, i64::from(offset));
        self.store_value(address, bits, self.gpr(register, bits))
    }

    fn fpr(&self, register: u8, bits: u16) -> Value {
        Self::read_root(self.names.fpr[usize::from(register & 31)], bits)
    }

    fn put_fpr(&self, register: u8, bits: u16, value: Value) -> Effect {
        Self::write_root(self.names.fpr[usize::from(register & 31)], bits, value)
    }

    fn hi_lo(&self, high: bool) -> &'static str {
        if high { self.names.hi } else { self.names.lo }
    }

    /// HI and LO from a 32-bit multiply or accumulate result (64 bits).
    fn product_halves(&self, product: Value) -> Vec<Effect> {
        let low = truncate(product.clone(), 32);
        let high = truncate(
            binary(BinaryOp::ShiftRight, product, constant(32, 64), 64),
            32,
        );
        vec![
            Self::write_root(self.names.lo, self.bits, self.sext32(low)),
            Self::write_root(self.names.hi, self.bits, self.sext32(high)),
        ]
    }

    fn compare(&self, predicate: MipsPredicate, left: Value, right: Value) -> Value {
        select(
            predicate,
            left,
            right,
            constant(1, self.bits),
            constant(0, self.bits),
            self.bits,
        )
    }

    /// The compare a conditional branch tests, on the register width.
    fn condition(&self, insn: &Insn) -> Option<(MipsPredicate, Value, Value)> {
        let r = |index: usize| match insn.ops[index] {
            Op::Gpr(register) => Some(register),
            _ => None,
        };
        let zero = constant(0, self.bits);
        Some(match insn.name {
            "beq" | "beql" => (MipsPredicate::Eq, self.reg(r(0)?), self.reg(r(1)?)),
            "bne" | "bnel" => (MipsPredicate::Ne, self.reg(r(0)?), self.reg(r(1)?)),
            "blez" | "blezl" => (MipsPredicate::Le, self.reg(r(0)?), zero),
            "bgtz" | "bgtzl" => (MipsPredicate::Gt, self.reg(r(0)?), zero),
            "bltz" | "bltzl" => (MipsPredicate::Lt, self.reg(r(0)?), zero),
            "bgez" | "bgezl" => (MipsPredicate::Ge, self.reg(r(0)?), zero),
            "bbit0" | "bbit032" | "bbit1" | "bbit132" if self.wide() => {
                let Op::Imm(bit) = insn.ops[1] else {
                    return None;
                };
                let bit = bit as u64 + if insn.name.ends_with("32") { 32 } else { 0 };
                let tested = binary(
                    BinaryOp::And,
                    binary(
                        BinaryOp::ShiftRight,
                        self.reg(r(0)?),
                        constant(bit & 63, 64),
                        64,
                    ),
                    constant(1, 64),
                    64,
                );
                let predicate = if insn.name.starts_with("bbit0") {
                    MipsPredicate::Eq
                } else {
                    MipsPredicate::Ne
                };
                (predicate, tested, zero)
            }
            _ => return None,
        })
    }

    fn scalar_record(&self, record: &InstructionRecord) -> InstructionIr {
        let Some(insn) = self.decode(record) else {
            return opaque(record, "invalid or unrecognized MIPS instruction bytes");
        };
        if insn.delay || !matches!(record.flow.as_str(), "next" | "trap" | MIPS_SLOT_END) {
            return opaque(record, "MIPS transfer has no modelled delay-slot context");
        }
        let (status, effects) = self.scalar(&insn);
        instruction(record, status, effects)
    }

    fn opaque_insn(insn: &Insn, why: &str) -> Lifted {
        (
            LiftStatus::Opaque,
            vec![Effect::Opaque {
                reason: format!("MIPS {} {why}", insn.name),
            }],
        )
    }

    /// One instruction without a delay slot.
    fn scalar(&self, insn: &Insn) -> Lifted {
        if insn.delay {
            return Self::opaque_insn(insn, "is a transfer without its delay slot");
        }
        match self.scalar_effects(insn) {
            Some((status, effects)) => (
                status,
                effects
                    .into_iter()
                    .filter(|effect| !matches!(effect, Effect::Nop))
                    .collect(),
            ),
            None => Self::opaque_insn(insn, "is not modelled"),
        }
    }

    fn scalar_effects(&self, insn: &Insn) -> Option<Lifted> {
        use BinaryOp::*;
        let ops = insn.ops;
        let g = |index: usize| match ops[index] {
            Op::Gpr(register) => Some(register),
            _ => None,
        };
        let f = |index: usize| match ops[index] {
            Op::Fpr(register) => Some(register),
            _ => None,
        };
        let i = |index: usize| match ops[index] {
            Op::Imm(value) => Some(value),
            _ => None,
        };
        let m = |index: usize| match ops[index] {
            Op::Mem { base, offset } => Some((base, offset)),
            _ => None,
        };
        let exact = |effects: Vec<Effect>| Some((LiftStatus::Exact, effects));
        let wide = self.wide();
        let bits = self.bits;
        // 64-bit operations do not exist for O32 code.
        let doubleword = insn.name.starts_with('d')
            && !matches!(
                insn.name,
                "di" | "deret" | "div" | "divu" | "div.s" | "div.d"
            )
            || matches!(
                insn.name,
                "ld" | "sd"
                    | "lwu"
                    | "lld"
                    | "scd"
                    | "ldl"
                    | "ldr"
                    | "sdl"
                    | "sdr"
                    | "baddu"
                    | "seq"
                    | "sne"
                    | "seqi"
                    | "snei"
                    | "exts"
                    | "exts32"
                    | "cins"
                    | "cins32"
                    | "pop"
                    | "dpop"
            );
        if doubleword && !wide {
            return Some(Self::opaque_insn(
                insn,
                "is a 64-bit instruction in O32 code",
            ));
        }
        let alu32 = |op: BinaryOp| -> Option<Lifted> {
            let value = binary(op, self.gpr(g(1)?, 32), self.gpr(g(2)?, 32), 32);
            exact(vec![self.put32(g(0)?, value)])
        };
        let alu = |op: BinaryOp| -> Option<Lifted> {
            exact(vec![self.put(
                g(0)?,
                binary(op, self.reg(g(1)?), self.reg(g(2)?), bits),
            )])
        };
        let alu_imm = |op: BinaryOp, value: u64| -> Option<Lifted> {
            exact(vec![self.put(
                g(0)?,
                binary(op, self.reg(g(1)?), constant(value, bits), bits),
            )])
        };
        let shift32 = |op: BinaryOp| -> Option<Lifted> {
            let value = binary(op, self.gpr(g(1)?, 32), constant(i(2)? as u64 & 31, 32), 32);
            exact(vec![self.put32(g(0)?, value)])
        };
        let shift32v = |op: BinaryOp| -> Option<Lifted> {
            let count = binary(And, self.gpr(g(2)?, 32), constant(31, 32), 32);
            exact(vec![
                self.put32(g(0)?, binary(op, self.gpr(g(1)?, 32), count, 32)),
            ])
        };
        let shift64 = |op: BinaryOp, add: u64| -> Option<Lifted> {
            let count = constant((i(2)? as u64 + add) & 63, 64);
            exact(vec![
                self.put(g(0)?, binary(op, self.reg(g(1)?), count, 64)),
            ])
        };
        let shift64v = |op: BinaryOp| -> Option<Lifted> {
            let count = binary(And, self.reg(g(2)?), constant(63, 64), 64);
            exact(vec![
                self.put(g(0)?, binary(op, self.reg(g(1)?), count, 64)),
            ])
        };
        let load = |bits: u16, signed: bool| -> Option<Lifted> {
            let (base, offset) = m(1)?;
            exact(vec![self.load(g(0)?, base, offset, bits, signed)])
        };
        let store = |bits: u16| -> Option<Lifted> {
            let (base, offset) = m(1)?;
            exact(vec![self.store(g(0)?, base, offset, bits)])
        };
        let trap = || Some((LiftStatus::Partial, vec![Effect::Nop]));
        match insn.name {
            "addu" => alu32(Add),
            "subu" => alu32(Subtract),
            "daddu" => alu(Add),
            "dsubu" => alu(Subtract),
            "and" => alu(And),
            "or" => alu(Or),
            "xor" => alu(Xor),
            "nor" => exact(vec![self.put(
                g(0)?,
                binary(
                    Xor,
                    binary(Or, self.reg(g(1)?), self.reg(g(2)?), bits),
                    constant(u64::MAX, bits),
                    bits,
                ),
            )]),
            "addiu" => {
                let value = binary(Add, self.gpr(g(1)?, 32), constant(i(2)? as u64, 32), 32);
                exact(vec![self.put32(g(0)?, value)])
            }
            "daddiu" => alu_imm(Add, i(2)? as u64),
            "andi" => alu_imm(And, i(2)? as u64),
            "ori" => alu_imm(Or, i(2)? as u64),
            "xori" => alu_imm(Xor, i(2)? as u64),
            "lui" => {
                exact(vec![self.put(
                    g(0)?,
                    self.imm(i64::from(((i(1)? as u32) << 16) as i32)),
                )])
            }
            "slt" | "sltu" => {
                let predicate = if insn.name == "slt" {
                    MipsPredicate::Lt
                } else {
                    MipsPredicate::Ltu
                };
                exact(vec![self.put(
                    g(0)?,
                    self.compare(predicate, self.reg(g(1)?), self.reg(g(2)?)),
                )])
            }
            "slti" | "sltiu" => {
                let predicate = if insn.name == "slti" {
                    MipsPredicate::Lt
                } else {
                    MipsPredicate::Ltu
                };
                exact(vec![self.put(
                    g(0)?,
                    self.compare(predicate, self.reg(g(1)?), self.imm(i(2)?)),
                )])
            }
            "sll" => shift32(ShiftLeft),
            "srl" => shift32(ShiftRight),
            "sra" => shift32(ShiftArithmeticRight),
            "rotr" => shift32(RotateRight),
            "sllv" => shift32v(ShiftLeft),
            "srlv" => shift32v(ShiftRight),
            "srav" => shift32v(ShiftArithmeticRight),
            "rotrv" => shift32v(RotateRight),
            "dsll" => shift64(ShiftLeft, 0),
            "dsrl" => shift64(ShiftRight, 0),
            "dsra" => shift64(ShiftArithmeticRight, 0),
            "drotr" => shift64(RotateRight, 0),
            "dsll32" => shift64(ShiftLeft, 32),
            "dsrl32" => shift64(ShiftRight, 32),
            "dsra32" => shift64(ShiftArithmeticRight, 32),
            "drotr32" => shift64(RotateRight, 32),
            "dsllv" => shift64v(ShiftLeft),
            "dsrlv" => shift64v(ShiftRight),
            "dsrav" => shift64v(ShiftArithmeticRight),
            "drotrv" => shift64v(RotateRight),
            "movz" | "movn" => {
                let predicate = if insn.name == "movz" {
                    MipsPredicate::Eq
                } else {
                    MipsPredicate::Ne
                };
                let destination = g(0)?;
                exact(vec![self.put(
                    destination,
                    select(
                        predicate,
                        self.reg(g(2)?),
                        constant(0, bits),
                        self.reg(g(1)?),
                        self.reg(destination),
                        bits,
                    ),
                )])
            }
            "mult" | "multu" => {
                let signed = insn.name == "mult";
                let product = binary(
                    Multiply,
                    extend(self.gpr(g(0)?, 32), 64, signed),
                    extend(self.gpr(g(1)?, 32), 64, signed),
                    64,
                );
                exact(self.product_halves(product))
            }
            "dmult" | "dmultu" => {
                let (left, right) = (self.reg(g(0)?), self.reg(g(1)?));
                exact(vec![
                    Self::write_root(
                        self.names.lo,
                        64,
                        binary(Multiply, left.clone(), right.clone(), 64),
                    ),
                    Self::write_root(
                        self.names.hi,
                        64,
                        Value::MultiplyHigh {
                            left: Box::new(left),
                            right: Box::new(right),
                            signed: insn.name == "dmult",
                        },
                    ),
                ])
            }
            "madd" | "maddu" | "msub" | "msubu" => {
                let signed = matches!(insn.name, "madd" | "msub");
                let accumulator = binary(
                    Or,
                    binary(
                        ShiftLeft,
                        extend(Self::read_root(self.names.hi, 32), 64, false),
                        constant(32, 64),
                        64,
                    ),
                    extend(Self::read_root(self.names.lo, 32), 64, false),
                    64,
                );
                let product = binary(
                    Multiply,
                    extend(self.gpr(g(0)?, 32), 64, signed),
                    extend(self.gpr(g(1)?, 32), 64, signed),
                    64,
                );
                let op = if insn.name.starts_with("madd") {
                    Add
                } else {
                    Subtract
                };
                exact(self.product_halves(binary(op, accumulator, product, 64)))
            }
            // SPECIAL2 MUL also leaves HI and LO unpredictable; that state
            // is not modelled (compilers never read it).
            "mul" => {
                let value = binary(Multiply, self.gpr(g(1)?, 32), self.gpr(g(2)?, 32), 32);
                exact(vec![self.put32(g(0)?, value)])
            }
            "dmul" => alu(Multiply),
            "div" | "divu" => {
                let signed = insn.name == "div";
                let half = |remainder| Value::MipsDivide {
                    left: Box::new(self.gpr(g(0).unwrap_or(0), 32)),
                    right: Box::new(self.gpr(g(1).unwrap_or(0), 32)),
                    signed,
                    remainder,
                };
                g(1)?;
                Some((
                    LiftStatus::Partial,
                    vec![
                        Self::write_root(self.names.lo, bits, self.sext32(half(false))),
                        Self::write_root(self.names.hi, bits, self.sext32(half(true))),
                    ],
                ))
            }
            // The quotient is exact on its domain. The IR has no 64-bit
            // remainder value, and the effects of one instruction read the
            // state before it, so HI is a bounded unknown.
            "ddiv" | "ddivu" => Some((
                LiftStatus::Partial,
                vec![
                    Effect::Aarch64Divide {
                        destination: Self::slice(self.names.lo, 64),
                        dividend: self.reg(g(0)?),
                        divisor: Box::new(self.reg(g(1)?)),
                        bits: 64,
                        signed: insn.name == "ddiv",
                    },
                    Effect::BoundedOpaque {
                        reason: format!("MIPS {} remainder (HI) is not modelled", insn.name),
                        registers: vec![self.names.hi.to_owned()],
                        segment_bases: Vec::new(),
                        flags: false,
                        direction_flag: false,
                        memory: false,
                    },
                ],
            )),
            "mfhi" | "mflo" => exact(vec![self.put(
                g(0)?,
                Self::read_root(self.hi_lo(insn.name == "mfhi"), bits),
            )]),
            "mthi" | "mtlo" => exact(vec![Self::write_root(
                self.hi_lo(insn.name == "mthi"),
                bits,
                self.reg(g(0)?),
            )]),
            "seb" | "seh" => {
                let width = if insn.name == "seb" { 8 } else { 16 };
                exact(vec![
                    self.put(g(0)?, extend(self.gpr(g(1)?, width), bits, true)),
                ])
            }
            "wsbh" => exact(vec![self.put32(
                g(0)?,
                Value::ByteSwap {
                    value: Box::new(self.gpr(g(1)?, 32)),
                    bits: 32,
                    lane_bits: 16,
                },
            )]),
            "dsbh" => exact(vec![self.put(
                g(0)?,
                Value::ByteSwap {
                    value: Box::new(self.reg(g(1)?)),
                    bits: 64,
                    lane_bits: 16,
                },
            )]),
            "clz" | "clo" => {
                let value = self.gpr(g(1)?, 32);
                let value = if insn.name == "clo" {
                    binary(Xor, value, constant(u64::MAX, 32), 32)
                } else {
                    value
                };
                let count = Value::CountLeadingZeros {
                    value: Box::new(value),
                    bits: 32,
                };
                exact(vec![self.put(g(0)?, extend(count, bits, false))])
            }
            "dclz" | "dclo" => {
                let value = self.reg(g(1)?);
                let value = if insn.name == "dclo" {
                    binary(Xor, value, constant(u64::MAX, 64), 64)
                } else {
                    value
                };
                exact(vec![self.put(
                    g(0)?,
                    Value::CountLeadingZeros {
                        value: Box::new(value),
                        bits: 64,
                    },
                )])
            }
            "ext" => {
                let (position, size) = (i(2)? as u64, i(3)? as u64);
                if position + size > 32 || size == 0 {
                    return None;
                }
                let value = binary(
                    And,
                    binary(ShiftRight, self.gpr(g(1)?, 32), constant(position, 32), 32),
                    constant(mask(size as u32), 32),
                    32,
                );
                exact(vec![self.put32(g(0)?, value)])
            }
            "dext" | "dextm" | "dextu" => {
                let (position, size) = (i(2)? as u64, i(3)? as u64);
                if position + size > 64 || size == 0 {
                    return None;
                }
                let value = binary(
                    And,
                    binary(ShiftRight, self.reg(g(1)?), constant(position, 64), 64),
                    constant(mask(size as u32), 64),
                    64,
                );
                exact(vec![self.put(g(0)?, value)])
            }
            "ins" | "dins" | "dinsm" | "dinsu" => {
                let width: u16 = if insn.name == "ins" { 32 } else { 64 };
                let (position, size) = (i(2)? as u64, i(3)? as u64);
                if size == 0 || position + size > u64::from(width) {
                    return None;
                }
                let field = mask(size as u32) << position;
                let destination = g(0)?;
                let value = binary(
                    Or,
                    binary(
                        And,
                        self.gpr(destination, width),
                        constant(!field, width),
                        width,
                    ),
                    binary(
                        And,
                        binary(
                            ShiftLeft,
                            self.gpr(g(1)?, width),
                            constant(position, width),
                            width,
                        ),
                        constant(field, width),
                        width,
                    ),
                    width,
                );
                exact(vec![if width == 32 {
                    self.put32(destination, value)
                } else {
                    self.put(destination, value)
                }])
            }
            // Octeon.
            "baddu" => exact(vec![self.put(
                g(0)?,
                extend(
                    binary(Add, self.gpr(g(1)?, 8), self.gpr(g(2)?, 8), 8),
                    64,
                    false,
                ),
            )]),
            "seq" | "sne" => {
                let predicate = if insn.name == "seq" {
                    MipsPredicate::Eq
                } else {
                    MipsPredicate::Ne
                };
                exact(vec![self.put(
                    g(0)?,
                    self.compare(predicate, self.reg(g(1)?), self.reg(g(2)?)),
                )])
            }
            "seqi" | "snei" => {
                let predicate = if insn.name == "seqi" {
                    MipsPredicate::Eq
                } else {
                    MipsPredicate::Ne
                };
                exact(vec![self.put(
                    g(0)?,
                    self.compare(predicate, self.reg(g(1)?), self.imm(i(2)?)),
                )])
            }
            "exts" | "exts32" => {
                let position = i(2)? as u64 + if insn.name == "exts32" { 32 } else { 0 };
                let length = i(3)? as u64 + 1;
                if position + length > 64 {
                    return None;
                }
                let value = binary(
                    ShiftArithmeticRight,
                    binary(
                        ShiftLeft,
                        self.reg(g(1)?),
                        constant(64 - position - length, 64),
                        64,
                    ),
                    constant(64 - length, 64),
                    64,
                );
                exact(vec![self.put(g(0)?, value)])
            }
            "cins" | "cins32" => {
                let position = i(2)? as u64 + if insn.name == "cins32" { 32 } else { 0 };
                let length = i(3)? as u64 + 1;
                if position + length > 64 {
                    return None;
                }
                let value = binary(
                    ShiftLeft,
                    binary(And, self.reg(g(1)?), constant(mask(length as u32), 64), 64),
                    constant(position, 64),
                    64,
                );
                exact(vec![self.put(g(0)?, value)])
            }
            // Loads and stores.
            "lb" => load(8, true),
            "lbu" => load(8, false),
            "lh" => load(16, true),
            "lhu" => load(16, false),
            "lw" => load(32, true),
            "lwu" => load(32, false),
            "ld" => load(64, false),
            // LL also sets the link bit a later SC tests; that state is not
            // modelled (SC itself is opaque).
            "ll" => load(32, true),
            "lld" => load(64, false),
            "sb" => store(8),
            "sh" => store(16),
            "sw" => store(32),
            "sd" => store(64),
            "lwc1" | "swc1" | "ldc1" | "sdc1" => self.fpr_memory(insn.name, f(0)?, m(1)?),
            "mfc1" => exact(vec![self.put32(g(0)?, self.fpr(f(1)?, 32))]),
            "mtc1" => exact(vec![self.put_fpr(f(1)?, 32, self.gpr(g(0)?, 32))]),
            "dmfc1" => exact(vec![self.put(g(0)?, self.fpr(f(1)?, 64))]),
            "dmtc1" => exact(vec![self.put_fpr(f(1)?, 64, self.reg(g(0)?))]),
            "mov.s" => exact(vec![self.put_fpr(f(0)?, 32, self.fpr(f(1)?, 32))]),
            "mov.d" if wide => exact(vec![self.put_fpr(f(0)?, 64, self.fpr(f(1)?, 64))]),
            "mov.d" => {
                let (to, from) = (f(0)?, f(1)?);
                if to % 2 != 0 || from % 2 != 0 {
                    return None;
                }
                exact(vec![
                    self.put_fpr(to, 32, self.fpr(from, 32)),
                    self.put_fpr(to + 1, 32, self.fpr(from + 1, 32)),
                ])
            }
            "rdhwr" if ops[1] == Op::Hwr(29) => {
                exact(vec![self.put(g(0)?, Self::read_root(self.names.ulr, bits))])
            }
            // Hints and barriers: no single-thread effect.
            "pref" | "prefx" | "sync" | "synci" => exact(vec![Effect::Nop]),
            "teq" | "tne" | "tge" | "tgeu" | "tlt" | "tltu" | "teqi" | "tnei" | "tgei"
            | "tgeiu" | "tlti" | "tltiu" => trap(),
            "break" | "sdbbp" => exact(vec![Effect::Aarch64Trap {
                trap: Aarch64TrapKind::Breakpoint,
                immediate: i(0).unwrap_or(0) as u16,
            }]),
            // Trapping arithmetic: the result on the path that does not
            // overflow (the overflow exception is outside the domain).
            "add" | "sub" | "addi" | "dadd" | "dsub" | "daddi" => {
                let (_, effects) = match insn.name {
                    "add" => alu32(Add)?,
                    "sub" => alu32(Subtract)?,
                    "addi" => {
                        let value =
                            binary(Add, self.gpr(g(1)?, 32), constant(i(2)? as u64, 32), 32);
                        (LiftStatus::Exact, vec![self.put32(g(0)?, value)])
                    }
                    "dadd" => alu(Add)?,
                    "dsub" => alu(Subtract)?,
                    _ => alu_imm(Add, i(2)? as u64)?,
                };
                Some((LiftStatus::Partial, effects))
            }
            "syscall" => Some(Self::opaque_insn(insn, "kernel effects are not modelled")),
            _ => None,
        }
    }

    fn fpr_memory(&self, name: &str, register: u8, (base, offset): (u8, i16)) -> Option<Lifted> {
        let address = self.address(base, i64::from(offset));
        let effects = match (name, self.wide()) {
            ("lwc1", _) => vec![self.put_fpr(register, 32, self.load_value(address, 32))],
            ("swc1", _) => vec![self.store_value(address, 32, self.fpr(register, 32))],
            ("ldc1", true) => vec![self.put_fpr(register, 64, self.load_value(address, 64))],
            ("sdc1", true) => vec![self.store_value(address, 64, self.fpr(register, 64))],
            // O32 (FR=0): a double is the even/odd register pair, the even
            // register holding the low word.
            ("ldc1", false) if register % 2 == 0 => {
                let value = self.load_value(address, 64);
                vec![
                    self.put_fpr(register, 32, truncate(value.clone(), 32)),
                    self.put_fpr(
                        register + 1,
                        32,
                        truncate(
                            binary(BinaryOp::ShiftRight, value, constant(32, 64), 64),
                            32,
                        ),
                    ),
                ]
            }
            ("sdc1", false) if register % 2 == 0 => {
                let value = binary(
                    BinaryOp::Or,
                    binary(
                        BinaryOp::ShiftLeft,
                        extend(self.fpr(register + 1, 32), 64, false),
                        constant(32, 64),
                        64,
                    ),
                    extend(self.fpr(register, 32), 64, false),
                    64,
                );
                vec![self.store_value(address, 64, value)]
            }
            _ => return None,
        };
        Some((LiftStatus::Exact, effects))
    }

    /// A delayed transfer and its slot: see the module documentation.
    fn pair(
        &self,
        record: &InstructionRecord,
        slot: &InstructionRecord,
        ce_word: Option<&Effect>,
        checked_division: bool,
    ) -> [InstructionIr; 2] {
        let (Some(transfer), slot_insn) = (self.decode(record), self.decode(slot)) else {
            return [
                opaque(record, "invalid or unrecognized MIPS transfer bytes"),
                self.scalar_record(slot),
            ];
        };
        let incomplete = |reason: String| {
            [
                opaque(record, &reason),
                instruction(slot, LiftStatus::Opaque, vec![Effect::Opaque { reason }]),
            ]
        };
        let Some(slot_insn) = slot_insn else {
            return incomplete("MIPS delay slot holds an unrecognized word".to_owned());
        };
        if slot_insn.delay || !matches!(slot_insn.flow, Flow::Next | Flow::Syscall) {
            return incomplete("MIPS delay slot holds a control transfer".to_owned());
        }
        let link_address = self.variant.advance(record.address, 8);
        let mut before = Vec::new();
        let mut latch_index = 0;
        // Read a register the slot may overwrite through a latch.
        let mut operand = |value: Value, register: u8, before: &mut Vec<Effect>| {
            let overwritten = register != 0 && slot_insn.writes & (1 << register) != 0;
            if !overwritten {
                return value;
            }
            let root = self.names.latch[latch_index.min(2)];
            latch_index += 1;
            before.push(Self::write_root(root, self.bits, value));
            Self::read_root(root, self.bits)
        };
        let gpr_op = |index: usize| match transfer.ops[index] {
            Op::Gpr(register) => register,
            _ => 0,
        };
        let mut control_status = LiftStatus::Exact;
        let mut link_write = false;
        let control: Vec<Effect> = match transfer.flow {
            Flow::Branch => {
                let Some((predicate, left, right)) = self.condition(&transfer) else {
                    return incomplete(format!("MIPS {} condition is not modelled", transfer.name));
                };
                let left = operand(left, gpr_op(0), &mut before);
                let right = match transfer.ops[1] {
                    Op::Gpr(register) => operand(right, register, &mut before),
                    _ => right,
                };
                let Some(target) = transfer.target else {
                    return incomplete("MIPS branch has no target".to_owned());
                };
                vec![Effect::RiscvBranch {
                    target,
                    predicate,
                    left,
                    right: Box::new(right),
                }]
            }
            Flow::Jump => vec![Effect::Branch {
                target: ControlTarget::Direct {
                    address: transfer.target.unwrap_or_default(),
                },
                condition: None,
            }],
            Flow::Return => {
                let register = gpr_op(if transfer.name == "jalr" { 1 } else { 0 });
                let value = operand(self.reg(register), register, &mut before);
                vec![Effect::RegisterReturn { target: value }]
            }
            Flow::JumpRegister => {
                let register = gpr_op(if transfer.name.starts_with("jalr") {
                    1
                } else {
                    0
                });
                let value = operand(self.reg(register), register, &mut before);
                vec![Effect::Branch {
                    target: ControlTarget::Indirect { value },
                    condition: None,
                }]
            }
            Flow::Call | Flow::CallRegister => {
                if transfer.name == "jalx" {
                    return incomplete("MIPS jalx changes the ISA mode".to_owned());
                }
                let target = if transfer.flow == Flow::Call {
                    ControlTarget::Direct {
                        address: transfer.target.unwrap_or_default(),
                    }
                } else {
                    let register = gpr_op(1);
                    ControlTarget::Indirect {
                        value: operand(self.reg(register), register, &mut before),
                    }
                };
                let link = transfer.link.unwrap_or(31);
                control_status = LiftStatus::Partial;
                if link == 31 {
                    // The callee sees the return address the transfer wrote;
                    // the slot sees it too when it reads `$ra`.
                    link_write = slot_insn.reads & (1 << 31) != 0;
                    vec![Effect::AbiCall {
                        target,
                        convention: convention(self.variant),
                        link_address: Some(link_address),
                        go_evidence: None,
                    }]
                } else {
                    link_write = true;
                    vec![
                        Effect::Call { target },
                        Effect::Opaque {
                            reason: format!(
                                "MIPS call linking ${link} does not follow the {} convention",
                                convention(self.variant).name()
                            ),
                        },
                    ]
                }
            }
            _ => {
                return incomplete(format!(
                    "MIPS {} conditional call or transfer is not modelled",
                    transfer.name
                ));
            }
        };
        // The effects of one IR instruction read the state before it, so a
        // slot that reads or writes the link register cannot share the
        // transfer's record with the link write.
        if let Some(link) = transfer.link
            && (slot_insn.reads | slot_insn.writes) & (1 << link) != 0
        {
            return incomplete(format!(
                "MIPS delay slot uses the link register ${link} its transfer writes"
            ));
        }
        if link_write && let Some(link) = transfer.link {
            before.push(self.put(link, constant(link_address, self.bits)));
        }
        let (mut slot_status, mut slot_effects) = match ce_word {
            Some(effect) => (LiftStatus::Exact, vec![effect.clone()]),
            None => self.scalar(&slot_insn),
        };
        if checked_division
            && matches!(slot_insn.name, "div" | "divu")
            && slot_status == LiftStatus::Partial
        {
            ce::guard_operands(&mut slot_effects);
            slot_status = LiftStatus::Exact;
        }
        let status = match slot_status {
            LiftStatus::Exact => LiftStatus::Exact,
            other => other,
        };
        let mut effects = before;
        if slot_status == LiftStatus::Opaque {
            effects.retain(|effect| !matches!(effect, Effect::Nop));
        }
        effects.extend(slot_effects);
        [
            instruction(record, status, effects),
            instruction(slot, control_status, control),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(
        address: u64,
        word: u32,
        big_endian: bool,
        flow: &str,
        successors: Vec<u64>,
    ) -> InstructionRecord {
        let bytes = if big_endian {
            word.to_be_bytes()
        } else {
            word.to_le_bytes()
        };
        InstructionRecord {
            address,
            size: 4,
            bytes: crate::analysis::RecordBytes::new(&bytes),
            text: String::new(),
            flow: flow.to_owned().into(),
            successors: successors.into(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    fn block(records: Vec<InstructionRecord>) -> Block {
        Block {
            start: records[0].address,
            instructions: records,
            successors: smallvec::SmallVec::new(),
        }
    }

    const BE32: Variant = Variant::new(Abi::O32, true);
    const BE64: Variant = Variant::new(Abi::N64, true);

    #[test]
    fn big_endian_loads_swap_and_word_results_sign_extend() {
        // lw $v0, 8($a0) ; addiu $v0, $v0, -1 (N64)
        let lifted = lift_block(
            &block(vec![
                record(0x1000, 0x8c82_0008, true, "next", vec![0x1004]),
                record(0x1004, 0x2442_ffff, true, "next", vec![0x1008]),
            ]),
            BE64,
            0,
        );
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        let [
            Effect::Write {
                value, destination, ..
            },
        ] = lifted[0].effects.as_slice()
        else {
            panic!("{:?}", lifted[0].effects)
        };
        assert!(
            matches!(destination, Location::Register { slice } if slice.root == "mips64_r2" && slice.bits == 64)
        );
        assert!(
            matches!(value, Value::Extend { signed: true, bits: 64, value }
            if matches!(value.as_ref(), Value::ByteSwap { bits: 32, lane_bits: 32, .. }))
        );
        assert!(matches!(
            &lifted[1].effects[..],
            [Effect::Write {
                value: Value::Extend {
                    bits: 64,
                    signed: true,
                    ..
                },
                ..
            }]
        ));
        // Little-endian code reads memory directly.
        let lifted = lift_block(
            &block(vec![record(
                0x1000,
                0x8c82_0008,
                false,
                "next",
                vec![0x1004],
            )]),
            Variant::new(Abi::O32, false),
            0,
        );
        assert!(matches!(
            &lifted[0].effects[..],
            [Effect::Write {
                value: Value::Read { .. },
                ..
            }]
        ));
    }

    #[test]
    fn delay_pairs_hoist_the_slot_and_latch_overwritten_operands() {
        // bne $a0, $zero, 0x1010 ; addiu $a0, $a0, 1 (slot overwrites $a0)
        let lifted = lift_block(
            &block(vec![
                record(0x1000, 0x1480_0003, true, MIPS_BEFORE_SLOT, vec![0x1004]),
                record(
                    0x1004,
                    0x2484_0001,
                    true,
                    MIPS_SLOT_END,
                    vec![0x1010, 0x1008],
                ),
            ]),
            BE32,
            0,
        );
        assert_eq!(lifted.len(), 2);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert!(matches!(&lifted[0].effects[..], [
            Effect::Write { destination: Location::Register { slice }, .. },
            Effect::Write { .. },
        ] if slice.root == "mips32_latch0"));
        assert!(matches!(
            &lifted[1].effects[..],
            [Effect::RiscvBranch {
                target: 0x1010,
                predicate: MipsPredicate::Ne,
                left: Value::Read { .. },
                ..
            }]
        ));
        // jal 0x2000 ; move $a0, $s0 : the call follows the slot.
        let lifted = lift_block(
            &block(vec![
                record(0x1000, 0x0c00_0800, true, MIPS_BEFORE_SLOT, vec![0x1004]),
                record(0x1004, 0x0200_2025, true, MIPS_SLOT_END, vec![0x1008]),
            ]),
            BE32,
            0,
        );
        assert_eq!(lifted[1].status, LiftStatus::Partial);
        assert!(matches!(
            &lifted[1].effects[..],
            [Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x2000 },
                convention: CallConvention::Mips32O32Be,
                link_address: Some(0x1008),
                ..
            }]
        ));
        // jr $ra ; nop
        let lifted = lift_block(
            &block(vec![
                record(0x1000, 0x03e0_0008, true, MIPS_BEFORE_SLOT, vec![0x1004]),
                record(0x1004, 0, true, MIPS_SLOT_END, vec![]),
            ]),
            BE32,
            0,
        );
        assert_eq!(lifted[0].effects, [Effect::Nop]);
        assert!(matches!(
            &lifted[1].effects[..],
            [Effect::RegisterReturn { .. }]
        ));
    }

    #[test]
    fn division_and_traps_are_partial_on_their_domain_and_o32_rejects_doublewords() {
        // div $zero, $a0, $a1 ; teq $a1, $zero, 7
        let lifted = lift_block(
            &block(vec![
                record(0x1000, 0x0085_001a, true, "next", vec![0x1004]),
                record(0x1004, 0x00a0_01f4, true, "next", vec![0x1008]),
            ]),
            BE32,
            0,
        );
        assert!(lifted.iter().all(|ir| ir.status == LiftStatus::Partial));
        assert!(lifted.iter().all(defined_domain_partial));
        // daddu $v0, $a0, $a1 is opaque in O32 code and exact in N64 code.
        let daddu = record(0x1000, 0x0085_102d, true, "next", vec![0x1004]);
        assert_eq!(
            lift_block(&block(vec![daddu.clone()]), BE32, 0)[0].status,
            LiftStatus::Opaque
        );
        assert_eq!(
            lift_block(&block(vec![daddu]), BE64, 0)[0].status,
            LiftStatus::Exact
        );
        // Unrecognized bytes stay opaque.
        let mut bad = record(0x1000, 0, true, "next", vec![]);
        bad.bytes = crate::analysis::RecordBytes::from_hex("00").unwrap();
        assert_eq!(
            lift_block(&block(vec![bad]), BE32, 0)[0].status,
            LiftStatus::Opaque
        );
    }

    #[test]
    fn conventions_round_trip() {
        for variant in Variant::ALL {
            assert_eq!(convention_variant(convention(variant)), Some(variant));
        }
        assert_eq!(convention_variant(CallConvention::MipsO32), None);
    }
}
