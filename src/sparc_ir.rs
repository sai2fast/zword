//! SPARC semantics for zword IR, from "The SPARC Architecture Manual,
//! Version 8" and "Version 9" (chapters 5 and 6 and appendix A).
//!
//! Register roots: `sparc_g1`..`sparc_g7`, `sparc_o0`..`sparc_o5`,
//! `sparc_sp` (`%o6`), `sparc_o7`, `sparc_l0`..`sparc_l7`,
//! `sparc_i0`..`sparc_i5`, `sparc_fp` (`%i6`), `sparc_i7` (64 bits; the
//! 32-bit variant uses the `sparc32_` prefix and 32 bits), `sparc_y` (32
//! bits) and the condition codes as 1-bit roots (`sparc_icc_n`, ...,
//! `sparc_xcc_c`). `%g0` reads as zero and writes to it are dropped.
//!
//! Register windows: `save` copies the caller's ins and locals to window-save
//! roots (`sparc_wsave_i0`, ..., `sparc_wsave_l7`) and the outs to the ins;
//! `restore` copies the ins to the outs and the window-save roots back. So
//! a function reads its arguments as `%o0`..`%o5` at entry whether or not
//! it saves, and its caller finds the result in `%o0` and its own ins and
//! locals unchanged. One set of window-save roots holds one window: a
//! `save` that is not the function's first instruction window (a second
//! `save` on a path) cannot be told apart here and is lifted the same way,
//! which is exact for the code compilers emit (one `save` per path).
//!
//! The V9 stack bias: `%sp` and `%fp` point 2047 bytes below the frame. The
//! `sparc_sp` and `sparc_fp` roots of the 64-bit variant hold the unbiased
//! addresses (register + 2047), an exact change of representation that
//! makes frame accesses read as ordinary offsets from the stack pointer.
//!
//! Delay slots: a transfer and its slot are lifted together (see
//! [`lift_block`]): the transfer's instruction holds what the transfer
//! reads (latched into scratch roots when the slot overwrites it) and the
//! slot's effects; the slot's instruction holds the transfer itself. So the
//! effect order is execution order, and a call is a single `AbiCall` the
//! decompiler reads like any other.
//!
//! Memory is big-endian: a load or store of more than one byte is a byte
//! swap of zword's little-endian memory access (exact for every consumer).
//!
//! Not modelled (an explicit opaque effect naming the instruction):
//! floating point and VIS, atomics, alternate-space accesses, tagged
//! arithmetic, `mulscc`, the multiply and divide `cc` forms, `popc`,
//! privileged and state registers other than `%y`, traps and system calls.
//! `udiv`/`sdiv` are lifted (as `partial`, on the defined domain) only when
//! this block shows `%y` holding the dividend's high word (zero, or the sign
//! of the dividend).

use crate::analysis::{Block, InstructionRecord};
use crate::ir::{
    BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts,
    InstructionIr, LiftStatus, Location, MipsPredicate, RegisterSlice, SelectCondition, Value,
    opaque,
};
use crate::sparc::{Delay, Flow, Insn, V9_STACK_BIAS, Variant};

/// Condition codes, N, Z, V, C.
pub(crate) const ICC: [&str; 4] = ["sparc_icc_n", "sparc_icc_z", "sparc_icc_v", "sparc_icc_c"];
pub(crate) const XCC: [&str; 4] = ["sparc_xcc_n", "sparc_xcc_z", "sparc_xcc_v", "sparc_xcc_c"];
pub(crate) const Y: &str = "sparc_y";

/// 1-bit roots, for `crate::ir::register_root_bits`.
pub(crate) fn is_bit_root(root: &str) -> bool {
    root.starts_with("sparc_icc_") || root.starts_with("sparc_xcc_")
}

/// Register root names of one variant.
pub(crate) struct Names {
    pub bits: u8,
    /// By register number; entry 0 (`%g0`) is never used.
    pub gpr: [&'static str; 32],
    pub wsave_i: [&'static str; 8],
    pub wsave_l: [&'static str; 8],
    pub latch_target: &'static str,
}

macro_rules! names {
    ($p:literal) => {
        Names {
            bits: 0,
            gpr: [
                concat!($p, "g0"),
                concat!($p, "g1"),
                concat!($p, "g2"),
                concat!($p, "g3"),
                concat!($p, "g4"),
                concat!($p, "g5"),
                concat!($p, "g6"),
                concat!($p, "g7"),
                concat!($p, "o0"),
                concat!($p, "o1"),
                concat!($p, "o2"),
                concat!($p, "o3"),
                concat!($p, "o4"),
                concat!($p, "o5"),
                concat!($p, "sp"),
                concat!($p, "o7"),
                concat!($p, "l0"),
                concat!($p, "l1"),
                concat!($p, "l2"),
                concat!($p, "l3"),
                concat!($p, "l4"),
                concat!($p, "l5"),
                concat!($p, "l6"),
                concat!($p, "l7"),
                concat!($p, "i0"),
                concat!($p, "i1"),
                concat!($p, "i2"),
                concat!($p, "i3"),
                concat!($p, "i4"),
                concat!($p, "i5"),
                concat!($p, "fp"),
                concat!($p, "i7"),
            ],
            wsave_i: [
                concat!($p, "wsave_i0"),
                concat!($p, "wsave_i1"),
                concat!($p, "wsave_i2"),
                concat!($p, "wsave_i3"),
                concat!($p, "wsave_i4"),
                concat!($p, "wsave_i5"),
                concat!($p, "wsave_i6"),
                concat!($p, "wsave_i7"),
            ],
            wsave_l: [
                concat!($p, "wsave_l0"),
                concat!($p, "wsave_l1"),
                concat!($p, "wsave_l2"),
                concat!($p, "wsave_l3"),
                concat!($p, "wsave_l4"),
                concat!($p, "wsave_l5"),
                concat!($p, "wsave_l6"),
                concat!($p, "wsave_l7"),
            ],
            latch_target: concat!($p, "latch_target"),
        }
    };
}

pub(crate) const NAMES64: Names = Names {
    bits: 64,
    ..names!("sparc_")
};
pub(crate) const NAMES32: Names = Names {
    bits: 32,
    ..names!("sparc32_")
};

pub(crate) fn names(variant: Variant) -> &'static Names {
    match variant {
        Variant::Sparc32 => &NAMES32,
        Variant::Sparc64 => &NAMES64,
    }
}

/// The calling convention of an image's code.
pub(crate) fn convention(variant: Variant) -> CallConvention {
    match variant {
        Variant::Sparc32 => CallConvention::Sparc32,
        Variant::Sparc64 => CallConvention::Sparc64,
    }
}

/// Registers a SPARC callee leaves as they were (the ABI's nonvolatile
/// set): the stack pointer, the ins and locals (the callee's `save` and
/// `restore` keep them), the window-save roots of this function's own
/// window, and `%g2`, `%g3`, `%g6`, `%g7` (application and system globals).
pub(crate) fn preserves(names: &Names, root: &str) -> bool {
    names.gpr[14] == root
        || names.gpr[16..32].contains(&root)
        || names.wsave_i.contains(&root)
        || names.wsave_l.contains(&root)
        || [2, 3, 6, 7].iter().any(|&n| names.gpr[n] == root)
}

/// The slot word ends this function's frame: `restore`, or a write of
/// `%o7` (a leaf function's tail call restores its return address).
pub(crate) fn ends_frame(slot: &Insn) -> bool {
    let word = slot.word;
    word >> 30 == 2
        && ((word >> 19) & 63 == 0x3d || ((word >> 25) & 31 == 15 && slot.flow == Flow::Next))
}

fn constant(value: u64, bits: u16) -> Value {
    let value = if bits >= 64 {
        value
    } else {
        value & ((1 << bits) - 1)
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

/// A 1-bit value: 1 when `left predicate right` holds.
fn bit(predicate: MipsPredicate, left: Value, right: Value) -> Value {
    select(predicate, left, right, constant(1, 1), constant(0, 1), 1)
}

fn reg(root: &str, bits: u8) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: root.into(),
            low_bit: 0,
            bits,
        },
    }
}

fn read_loc(location: Location) -> Value {
    Value::Read {
        location: Box::new(location),
    }
}

fn write_loc(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

type Lifted = Option<(LiftStatus, Vec<Effect>)>;

fn exact(effects: Vec<Effect>) -> Lifted {
    Some((LiftStatus::Exact, effects))
}

/// Fields of a format-3 word.
#[derive(Clone, Copy)]
struct W(u32);

impl W {
    fn rd(self) -> u8 {
        ((self.0 >> 25) & 31) as u8
    }
    fn op3(self) -> u32 {
        (self.0 >> 19) & 63
    }
    fn rs1(self) -> u8 {
        ((self.0 >> 14) & 31) as u8
    }
    fn i(self) -> bool {
        self.0 & (1 << 13) != 0
    }
    fn rs2(self) -> u8 {
        (self.0 & 31) as u8
    }
    fn simm(self, bits: u32) -> i64 {
        let shift = 64 - bits;
        ((u64::from(self.0) << shift) as i64) >> shift
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cc {
    Icc,
    Xcc,
}

/// What set a condition-code set, when a later branch may use it directly.
#[derive(Clone)]
enum Compared {
    /// `subcc left, right` (`cmp`).
    Sub { left: Value, right: Value },
    /// A logical `cc` instruction: its result compared with zero, C and V
    /// clear.
    Logic { result: Value },
}

#[derive(Clone)]
struct Fused {
    compared: Compared,
    bits: u16,
    /// Register roots the operands read.
    reads: Vec<&'static str>,
}

/// What `%y` holds, as this block shows it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum YState {
    Unknown,
    Zero,
    /// The sign of register `n` (all ones or zero), `n` unchanged since.
    SignOf(u8),
}

struct Lifter {
    variant: Variant,
    names: &'static Names,
    bits: u16,
    fused: [Option<Fused>; 2],
    y: YState,
    /// `sign_of[rd] = Some(rs)`: `rd` holds `rs >> 31` (arithmetic).
    sign_of: [Option<u8>; 32],
    /// While a delay slot is lifted: the link register its transfer wrote
    /// and the value (the transfer's address), which the slot reads.
    link_override: Option<(u8, u64)>,
    /// The address of the instruction being lifted.
    pc: u64,
}

/// Lift every record of a block in order (see the module comment for
/// delay slots).
pub(crate) fn lift_block(block: &Block, variant: Variant) -> Vec<InstructionIr> {
    let mut lifter = Lifter {
        variant,
        names: names(variant),
        bits: u16::from(names(variant).bits),
        fused: Default::default(),
        y: YState::Unknown,
        sign_of: [None; 32],
        link_override: None,
        pc: 0,
    };
    let mut lifted = Vec::with_capacity(block.instructions.len());
    let mut records = block.instructions.iter().peekable();
    while let Some(record) = records.next() {
        if record.flow == crate::analysis::SPARC_BEFORE_SLOT
            && let Some(slot) = records.peek()
            && slot.flow == crate::analysis::SPARC_SLOT_END
            && record.address.checked_add(4) == Some(slot.address)
        {
            let slot = records.next().expect("peeked delay slot");
            lifted.extend(lifter.pair(record, slot));
        } else {
            lifted.push(lifter.single(record));
        }
    }
    lifted
}

fn decode(record: &InstructionRecord, variant: Variant) -> Option<Insn> {
    if record.size != 4 || record.flow == "invalid" {
        return None;
    }
    crate::sparc::decode_word(
        variant,
        record.address,
        crate::sparc::record_word(&record.bytes.as_str())?,
    )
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
        effects,
        pe_import: None,
    }
}

fn not_modelled(instruction: &Insn) -> String {
    let mut name = instruction.mnemonic.to_owned();
    if instruction.annul {
        name.push_str(",a");
    }
    format!("SPARC {name} is not modelled")
}

/// Register roots an effect list writes; `None` when it may write anything.
fn written_roots(effects: &[Effect]) -> Option<Vec<&str>> {
    let mut written = Vec::new();
    for effect in effects {
        match effect {
            Effect::Write {
                destination: Location::Register { slice },
                ..
            } => written.push(slice.root.as_str()),
            Effect::Write { .. } | Effect::Nop => {}
            Effect::Aarch64Divide { destination, .. } => written.push(destination.root.as_str()),
            _ => return None,
        }
    }
    Some(written)
}

impl Lifter {
    fn root(&self, n: u8) -> &'static str {
        self.names.gpr[usize::from(n & 31)]
    }

    fn c(&self, value: u64) -> Value {
        constant(value, self.bits)
    }

    fn bin(&self, op: BinaryOp, left: Value, right: Value) -> Value {
        binary(op, left, right, self.bits)
    }

    fn biased(&self, n: u8) -> bool {
        self.variant == Variant::Sparc64 && matches!(n, 14 | 30)
    }

    fn raw(&self, root: &str) -> Value {
        read_loc(reg(root, self.names.bits))
    }

    /// The architectural value of register `n`.
    fn read(&self, n: u8) -> Value {
        match n & 31 {
            0 => self.c(0),
            n if self.link_override.is_some_and(|(link, _)| link == n) => {
                self.c(self.link_override.map_or(0, |(_, value)| value))
            }
            n if self.biased(n) => self.bin(
                BinaryOp::Subtract,
                self.raw(self.root(n)),
                self.c(V9_STACK_BIAS as u64),
            ),
            n => self.raw(self.root(n)),
        }
    }

    /// The low 32 bits of register `n`.
    fn read32(&self, n: u8) -> Value {
        match n & 31 {
            0 => constant(0, 32),
            n if self.link_override.is_some_and(|(link, _)| link == n) => {
                constant(self.link_override.map_or(0, |(_, value)| value), 32)
            }
            n if self.biased(n) => binary(
                BinaryOp::Subtract,
                read_loc(reg(self.root(n), 32)),
                constant(V9_STACK_BIAS as u64, 32),
                32,
            ),
            n => read_loc(reg(self.root(n), 32)),
        }
    }

    fn write(&self, n: u8, value: Value) -> Effect {
        match n & 31 {
            0 => Effect::Nop,
            n if self.biased(n) => write_loc(
                reg(self.root(n), self.names.bits),
                self.bin(BinaryOp::Add, value, self.c(V9_STACK_BIAS as u64)),
            ),
            n => write_loc(reg(self.root(n), self.names.bits), value),
        }
    }

    fn copy(&self, to: &str, from: &str) -> Effect {
        write_loc(reg(to, self.names.bits), self.raw(from))
    }

    /// The second operand: `rs2` or the sign-extended 13-bit immediate.
    fn op2(&self, w: W) -> Value {
        if w.i() {
            self.c(w.simm(13) as u64)
        } else {
            self.read(w.rs2())
        }
    }

    fn op2_32(&self, w: W) -> Value {
        if w.i() {
            constant(w.simm(13) as u64, 32)
        } else {
            self.read32(w.rs2())
        }
    }

    fn reads(&self, w: W) -> Vec<&'static str> {
        let mut roots = Vec::new();
        if w.rs1() != 0 {
            roots.push(self.root(w.rs1()));
        }
        if !w.i() && w.rs2() != 0 {
            roots.push(self.root(w.rs2()));
        }
        roots
    }

    /// The address `rs1 + rs2` or `rs1 + simm13` of a memory access.
    fn address(&self, w: W) -> EffectiveAddress {
        let bits = self.names.bits;
        let mut displacement = if w.i() { w.simm(13) } else { 0 };
        let mut base = None;
        let mut index = None;
        for n in [Some(w.rs1()), (!w.i()).then_some(w.rs2())]
            .into_iter()
            .flatten()
        {
            if n == 0 {
                continue;
            }
            if self.biased(n) {
                displacement -= V9_STACK_BIAS;
            }
            let slice = RegisterSlice {
                root: self.root(n).into(),
                low_bit: 0,
                bits,
            };
            if base.is_none() {
                base = Some(slice);
            } else {
                index = Some(slice);
            }
        }
        let absolute = base
            .is_none()
            .then(|| self.variant.wrap(displacement as u64));
        EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            linear_bits: None,
            base,
            index,
            index_signed: false,
            scale: 1,
            displacement: if absolute.is_some() { 0 } else { displacement },
            address_bits: bits,
            absolute,
            align_down: 0,
        })
    }

    fn with_displacement(address: &EffectiveAddress, extra: i64) -> EffectiveAddress {
        let mut parts = address.clone().into_parts();
        match parts.absolute {
            Some(absolute) => {
                let wrapped = absolute.wrapping_add_signed(extra);
                parts.absolute = Some(if parts.address_bits == 32 {
                    wrapped & 0xffff_ffff
                } else {
                    wrapped
                });
            }
            None => parts.displacement += extra,
        }
        EffectiveAddress::from(parts)
    }

    /// A big-endian memory value.
    fn load(address: EffectiveAddress, bits: u16) -> Value {
        let raw = read_loc(Location::Memory { address, bits });
        if bits > 8 {
            Value::ByteSwap {
                value: Box::new(raw),
                bits,
                lane_bits: bits,
            }
        } else {
            raw
        }
    }

    fn store(address: EffectiveAddress, bits: u16, value: Value) -> Effect {
        let value = if bits > 8 {
            Value::ByteSwap {
                value: Box::new(value),
                bits,
                lane_bits: bits,
            }
        } else {
            value
        };
        write_loc(Location::Memory { address, bits }, value)
    }

    fn flag(cc: Cc, index: usize) -> Location {
        reg(
            if cc == Cc::Icc {
                ICC[index]
            } else {
                XCC[index]
            },
            1,
        )
    }

    fn read_flag(cc: Cc, index: usize) -> Value {
        read_loc(Self::flag(cc, index))
    }

    /// The four flag writes of one condition-code set for `left op right =
    /// result`, all `bits` wide.
    fn flag_writes(
        cc: Cc,
        kind: FlagKind,
        left: Value,
        right: Value,
        result: Value,
        bits: u16,
    ) -> Vec<Effect> {
        let zero = || constant(0, bits);
        let ones = || constant(u64::MAX, bits);
        let n = bit(MipsPredicate::Lt, result.clone(), zero());
        let z = bit(MipsPredicate::Eq, result.clone(), zero());
        let (v, c) = match kind {
            FlagKind::Logic => (constant(0, 1), constant(0, 1)),
            FlagKind::Add { carry } => {
                // Overflow: the operands have one sign and the result the other.
                let same = binary(
                    BinaryOp::Xor,
                    binary(BinaryOp::Xor, left.clone(), right.clone(), bits),
                    ones(),
                    bits,
                );
                let changed = binary(BinaryOp::Xor, left.clone(), result.clone(), bits);
                let v = bit(
                    MipsPredicate::Lt,
                    binary(BinaryOp::And, same, changed, bits),
                    zero(),
                );
                let c = bit(MipsPredicate::Ltu, result.clone(), left.clone());
                let c = match carry {
                    None => c,
                    Some(carry) => binary(
                        BinaryOp::Or,
                        c,
                        binary(
                            BinaryOp::And,
                            carry,
                            bit(MipsPredicate::Eq, result, left),
                            1,
                        ),
                        1,
                    ),
                };
                (v, c)
            }
            FlagKind::Sub { carry } => {
                let differ = binary(BinaryOp::Xor, left.clone(), right.clone(), bits);
                let changed = binary(BinaryOp::Xor, left.clone(), result, bits);
                let v = bit(
                    MipsPredicate::Lt,
                    binary(BinaryOp::And, differ, changed, bits),
                    zero(),
                );
                let c = bit(MipsPredicate::Ltu, left.clone(), right.clone());
                let c = match carry {
                    None => c,
                    Some(carry) => binary(
                        BinaryOp::Or,
                        c,
                        binary(BinaryOp::And, carry, bit(MipsPredicate::Eq, left, right), 1),
                        1,
                    ),
                };
                (v, c)
            }
        };
        vec![
            write_loc(Self::flag(cc, 0), n),
            write_loc(Self::flag(cc, 1), z),
            write_loc(Self::flag(cc, 2), v),
            write_loc(Self::flag(cc, 3), c),
        ]
    }

    /// The condition `cond` of `cc` as a comparison.
    fn condition(
        &self,
        cc: Cc,
        cond: u32,
    ) -> Option<(MipsPredicate, Value, Value, Vec<&'static str>)> {
        use MipsPredicate::*;
        let slot = usize::from(cc == Cc::Xcc);
        if let Some(fused) = &self.fused[slot] {
            let reads = fused.reads.clone();
            let zero = constant(0, fused.bits);
            let found = match &fused.compared {
                Compared::Sub { left, right } => {
                    let (l, r) = (left.clone(), right.clone());
                    match cond {
                        1 => Some((Eq, l, r)),
                        9 => Some((Ne, l, r)),
                        3 => Some((Lt, l, r)),
                        11 => Some((Ge, l, r)),
                        2 => Some((Le, l, r)),
                        10 => Some((Gt, l, r)),
                        5 => Some((Ltu, l, r)),
                        13 => Some((Geu, l, r)),
                        // a <=u b is b >=u a; a >u b is b <u a.
                        4 => Some((Geu, r, l)),
                        12 => Some((Ltu, r, l)),
                        _ => None,
                    }
                }
                Compared::Logic { result } => {
                    let r = result.clone();
                    match cond {
                        1 | 4 => Some((Eq, r, zero)),
                        9 | 12 => Some((Ne, r, zero)),
                        3 | 6 => Some((Lt, r, zero)),
                        11 | 14 => Some((Ge, r, zero)),
                        2 => Some((Le, r, zero)),
                        10 => Some((Gt, r, zero)),
                        _ => None,
                    }
                }
            };
            if let Some((predicate, left, right)) = found {
                return Some((predicate, left, right, reads));
            }
        }
        let flag = |index| Self::read_flag(cc, index);
        let or = |a, b| binary(BinaryOp::Or, a, b, 1);
        let xor = |a, b| binary(BinaryOp::Xor, a, b, 1);
        let (n, z, v, c) = (flag(0), flag(1), flag(2), flag(3));
        let (value, taken_when_set) = match cond {
            1 => (z, true),
            9 => (z, false),
            2 => (or(z, xor(n, v)), true),
            10 => (or(z, xor(n, v)), false),
            3 => (xor(n, v), true),
            11 => (xor(n, v), false),
            4 => (or(c, z), true),
            12 => (or(c, z), false),
            5 => (c, true),
            13 => (c, false),
            6 => (n, true),
            14 => (n, false),
            7 => (v, true),
            15 => (v, false),
            _ => return None,
        };
        let reads = (0..4)
            .map(|index| {
                if cc == Cc::Icc {
                    ICC[index]
                } else {
                    XCC[index]
                }
            })
            .collect();
        Some((
            if taken_when_set { Ne } else { Eq },
            extend(value, 32, false),
            constant(0, 32),
            reads,
        ))
    }

    /// `rs1` compared with zero by a V9 register condition (`rcond`).
    fn register_condition(
        &self,
        rs1: u8,
        rcond: u32,
    ) -> Option<(MipsPredicate, Value, Value, Vec<&'static str>)> {
        use MipsPredicate::*;
        let predicate = match rcond {
            1 => Eq,
            2 => Le,
            3 => Lt,
            5 => Ne,
            6 => Gt,
            7 => Ge,
            _ => return None,
        };
        let reads = if rs1 == 0 {
            Vec::new()
        } else {
            vec![self.root(rs1)]
        };
        Some((predicate, self.read(rs1), self.c(0), reads))
    }

    /// Forget fused compares and `%y` facts this instruction's effects may
    /// change, then remember what it set.
    fn update(
        &mut self,
        effects: &[Effect],
        set: [Option<Fused>; 2],
        y: Option<YState>,
        sign: Option<(u8, u8)>,
    ) {
        match written_roots(effects) {
            None => {
                self.fused = Default::default();
                self.y = YState::Unknown;
                self.sign_of = [None; 32];
            }
            Some(written) => {
                let flags_written = written.iter().any(|root| is_bit_root(root));
                for (index, slot) in self.fused.iter_mut().enumerate() {
                    let cleared = slot
                        .as_ref()
                        .is_some_and(|f| f.reads.iter().any(|root| written.contains(root)))
                        || (flags_written && set[index].is_none());
                    if cleared {
                        *slot = None;
                    }
                }
                for n in 1..32_u8 {
                    let root = self.root(n);
                    if written.contains(&root) {
                        self.sign_of[usize::from(n)] = None;
                        for entry in &mut self.sign_of {
                            if *entry == Some(n) {
                                *entry = None;
                            }
                        }
                        if self.y == YState::SignOf(n) {
                            self.y = YState::Unknown;
                        }
                    }
                }
                if written.contains(&Y) {
                    self.y = YState::Unknown;
                }
            }
        }
        for (index, fused) in set.into_iter().enumerate() {
            if fused.is_some() {
                self.fused[index] = fused;
            }
        }
        if let Some(y) = y {
            self.y = y;
        }
        if let Some((rd, rs)) = sign {
            self.sign_of[usize::from(rd)] = Some(rs);
        }
    }

    /// One record that is not the first half of a transfer-and-slot pair.
    fn single(&mut self, record: &InstructionRecord) -> InstructionIr {
        let Some(decoded) = decode(record, self.variant) else {
            self.update(
                &[Effect::Opaque {
                    reason: String::new(),
                }],
                Default::default(),
                None,
                None,
            );
            return opaque(record, "invalid or unrecognized SPARC instruction bytes");
        };
        match record.flow.as_str() {
            // An annulled conditional branch: its taken path is the slot.
            "conditional_branch" if decoded.delay == Delay::IfTaken => {
                let slot = self.variant.wrap(record.address.wrapping_add(4));
                match self.branch_condition(&decoded) {
                    Some((predicate, left, right, _)) => instruction(
                        record,
                        LiftStatus::Exact,
                        vec![Effect::RiscvBranch {
                            target: slot,
                            predicate,
                            left,
                            right: Box::new(right),
                        }],
                    ),
                    None => opaque(record, &not_modelled(&decoded)),
                }
            }
            // `ba,a` / `bn,a`.
            "branch" => match decoded.target {
                Some(address) => instruction(
                    record,
                    LiftStatus::Exact,
                    vec![Effect::Branch {
                        target: ControlTarget::Direct { address },
                        condition: None,
                    }],
                ),
                None => opaque(record, &not_modelled(&decoded)),
            },
            // The slot of an annulled branch, in its own block.
            crate::analysis::SPARC_SLOT_END => {
                let mut lifted = self.scalar_record(record, &decoded);
                if let [target] = record.successors.as_slice() {
                    lifted.effects.push(Effect::Branch {
                        target: ControlTarget::Direct { address: *target },
                        condition: None,
                    });
                }
                lifted
            }
            "next" => self.scalar_record(record, &decoded),
            _ => {
                self.update(
                    &[Effect::Opaque {
                        reason: String::new(),
                    }],
                    Default::default(),
                    None,
                    None,
                );
                opaque(record, &not_modelled(&decoded))
            }
        }
    }

    fn scalar_record(&mut self, record: &InstructionRecord, decoded: &Insn) -> InstructionIr {
        let (status, effects) = self.scalar(record.address, decoded);
        instruction(record, status, effects)
    }

    /// Lift a non-transfer instruction and update the block state.
    fn scalar(&mut self, pc: u64, decoded: &Insn) -> (LiftStatus, Vec<Effect>) {
        let mut set: [Option<Fused>; 2] = Default::default();
        let mut y = None;
        let mut sign = None;
        self.pc = pc;
        let lifted = if decoded.delay != Delay::None || decoded.flow != Flow::Next {
            None
        } else {
            self.lift_one(pc, W(decoded.word), &mut set, &mut y, &mut sign)
        };
        let (status, effects) = lifted.unwrap_or_else(|| {
            (
                LiftStatus::Opaque,
                vec![Effect::Opaque {
                    reason: not_modelled(decoded),
                }],
            )
        });
        self.update(&effects, set, y, sign);
        (status, effects)
    }

    fn lift_one(
        &mut self,
        _pc: u64,
        w: W,
        set: &mut [Option<Fused>; 2],
        y: &mut Option<YState>,
        sign: &mut Option<(u8, u8)>,
    ) -> Lifted {
        match w.0 >> 30 {
            0 => {
                // sethi (and nop); `bn` is a branch never, sequential.
                match (w.0 >> 22) & 7 {
                    4 => {
                        let value = u64::from(w.0 & 0x3f_ffff) << 10;
                        exact(vec![self.write(w.rd(), self.c(value))])
                    }
                    1 | 2 | 3 | 5 | 6 => exact(vec![Effect::Nop]),
                    _ => None,
                }
            }
            2 => self.arith(w, set, y, sign),
            3 => self.memory(w),
            _ => None,
        }
    }

    fn arith(
        &mut self,
        w: W,
        set: &mut [Option<Fused>; 2],
        y: &mut Option<YState>,
        sign: &mut Option<(u8, u8)>,
    ) -> Lifted {
        let wide = self.variant == Variant::Sparc64;
        let op3 = w.op3();
        let a = || self.read(w.rs1());
        let b = || self.op2(w);

        // Logical and arithmetic operations, with and without `cc`.
        if op3 < 0x20 && !matches!(op3 & 0xf, 0x9 | 0xa | 0xb | 0xd | 0xe | 0xf) {
            let cc = op3 & 0x10 != 0;
            let base = op3 & 0xf;
            let carry = |cc_kind: Cc| extend(Self::read_flag(cc_kind, 3), self.bits, false);
            let compute = |a: Value, b: Value, bits: u16, carry_in: Option<Value>| -> Value {
                let not =
                    |value: Value| binary(BinaryOp::Xor, value, constant(u64::MAX, bits), bits);
                match base {
                    0x0 => binary(BinaryOp::Add, a, b, bits),
                    0x1 => binary(BinaryOp::And, a, b, bits),
                    0x2 => binary(BinaryOp::Or, a, b, bits),
                    0x3 => binary(BinaryOp::Xor, a, b, bits),
                    0x4 => binary(BinaryOp::Subtract, a, b, bits),
                    0x5 => binary(BinaryOp::And, a, not(b), bits),
                    0x6 => binary(BinaryOp::Or, a, not(b), bits),
                    0x7 => not(binary(BinaryOp::Xor, a, b, bits)),
                    0x8 => binary(
                        BinaryOp::Add,
                        binary(BinaryOp::Add, a, b, bits),
                        carry_in.expect("addx carry"),
                        bits,
                    ),
                    _ => binary(
                        BinaryOp::Subtract,
                        binary(BinaryOp::Subtract, a, b, bits),
                        carry_in.expect("subx carry"),
                        bits,
                    ),
                }
            };
            let carry_in = matches!(base, 0x8 | 0xc).then(|| carry(Cc::Icc));
            let result = compute(a(), b(), self.bits, carry_in.clone());
            let mut effects = vec![self.write(w.rd(), result.clone())];
            if cc {
                let kind = |bits: u16| {
                    let carry = matches!(base, 0x8 | 0xc).then(|| Self::read_flag(Cc::Icc, 3));
                    let _ = bits;
                    match base {
                        0x0 | 0x8 => FlagKind::Add { carry },
                        0x4 | 0xc => FlagKind::Sub { carry },
                        _ => FlagKind::Logic,
                    }
                };
                // icc on the low 32 bits.
                let (a32, b32) = (self.read32(w.rs1()), self.op2_32(w));
                let carry32 = matches!(base, 0x8 | 0xc)
                    .then(|| extend(Self::read_flag(Cc::Icc, 3), 32, false));
                let r32 = compute(a32.clone(), b32.clone(), 32, carry32);
                effects.extend(Self::flag_writes(
                    Cc::Icc,
                    kind(32),
                    a32.clone(),
                    b32.clone(),
                    r32.clone(),
                    32,
                ));
                if wide {
                    effects.extend(Self::flag_writes(
                        Cc::Xcc,
                        kind(64),
                        a(),
                        b(),
                        result.clone(),
                        64,
                    ));
                }
                let reads = self.reads(w);
                let fuse = |left: Value, right: Value, result: Value, bits: u16| match base {
                    0x4 => Some(Fused {
                        compared: Compared::Sub { left, right },
                        bits,
                        reads: reads.clone(),
                    }),
                    0x1 | 0x2 | 0x3 | 0x5 | 0x6 | 0x7 => Some(Fused {
                        compared: Compared::Logic { result },
                        bits,
                        reads: reads.clone(),
                    }),
                    _ => None,
                };
                set[0] = fuse(a32, b32, r32, 32);
                if wide {
                    set[1] = fuse(a(), b(), result, 64);
                }
            }
            return exact(effects);
        }
        match op3 {
            // umul, smul: the 64-bit product of the low words; %y gets its
            // high word, rd the low word (V8) or the whole product (V9).
            0x0a | 0x0b => {
                let signed = op3 == 0x0b;
                let product = binary(
                    BinaryOp::Multiply,
                    extend(self.read32(w.rs1()), 64, signed),
                    extend(self.op2_32(w), 64, signed),
                    64,
                );
                let high = binary(BinaryOp::ShiftRight, product.clone(), constant(32, 64), 64);
                exact(vec![
                    write_loc(reg(Y, 32), high),
                    self.write(w.rd(), product),
                ])
            }
            0x09 if wide => exact(vec![
                self.write(w.rd(), self.bin(BinaryOp::Multiply, a(), b())),
            ]),
            0x0d | 0x2d if wide => {
                if self.biased(w.rd()) || w.rd() == 0 {
                    return None;
                }
                Some((
                    LiftStatus::Partial,
                    vec![Effect::Aarch64Divide {
                        destination: RegisterSlice {
                            root: self.root(w.rd()).into(),
                            low_bit: 0,
                            bits: 64,
                        },
                        dividend: a(),
                        divisor: Box::new(b()),
                        bits: 64,
                        signed: op3 == 0x2d,
                    }],
                ))
            }
            // udiv, sdiv: (%y:rs1) / op2; lifted when %y is known to hold
            // the dividend's high word.
            0x0e | 0x0f => {
                let signed = op3 == 0x0f;
                let known = match self.y {
                    YState::Zero => !signed,
                    YState::SignOf(n) => signed && n == w.rs1(),
                    YState::Unknown => false,
                };
                if !known || w.rd() == 0 || self.biased(w.rd()) {
                    return None;
                }
                let quotient = Value::MipsDivide {
                    left: Box::new(self.read32(w.rs1())),
                    right: Box::new(self.op2_32(w)),
                    signed,
                    remainder: false,
                };
                let value = if wide {
                    extend(quotient, 64, signed)
                } else {
                    quotient
                };
                Some((LiftStatus::Partial, vec![self.write(w.rd(), value)]))
            }
            // Shifts.
            0x25..=0x27 => {
                let x = w.0 & (1 << 12) != 0;
                if x && !wide {
                    return None;
                }
                let mask = if x { 63 } else { 31 };
                let count = if w.i() {
                    self.c(u64::from(w.0 & mask))
                } else {
                    self.bin(BinaryOp::And, self.read(w.rs2()), self.c(u64::from(mask)))
                };
                let value = match (op3, x || !wide) {
                    (0x25, _) => self.bin(BinaryOp::ShiftLeft, a(), count),
                    (0x26, true) => self.bin(BinaryOp::ShiftRight, a(), count),
                    (0x27, true) => self.bin(BinaryOp::ShiftArithmeticRight, a(), count),
                    // V9 32-bit right shifts: the low word, extended.
                    (0x26, false) => self.bin(
                        BinaryOp::ShiftRight,
                        extend(self.read32(w.rs1()), 64, false),
                        count,
                    ),
                    _ => self.bin(
                        BinaryOp::ShiftArithmeticRight,
                        extend(self.read32(w.rs1()), 64, true),
                        count,
                    ),
                };
                if op3 == 0x27 && !x && w.i() && w.0 & 31 == 31 && w.rd() != 0 {
                    *sign = Some((w.rd(), w.rs1()));
                }
                exact(vec![self.write(w.rd(), value)])
            }
            // rd %y; stbar / membar.
            0x28 => match (w.rs1(), w.rd()) {
                (0, rd) => exact(vec![
                    self.write(rd, extend(read_loc(reg(Y, 32)), self.bits, false)),
                ])
                .map(|(status, effects)| {
                    if self.bits == 32 {
                        (status, vec![self.write(rd, read_loc(reg(Y, 32)))])
                    } else {
                        (status, effects)
                    }
                }),
                (15, 0) => exact(vec![Effect::Nop]),
                // rd %pc (V9): the instruction's address.
                (5, rd) if wide => exact(vec![self.write(rd, self.c(self.pc))]),
                _ => None,
            },
            // flushw: spill the register windows (no effect on this model).
            0x2b if w.rd() == 0 && w.rs1() == 0 && !w.i() => exact(vec![Effect::Nop]),
            // movcc on the integer condition codes.
            0x2c => {
                let cc2 = w.0 & (1 << 18) != 0;
                let cc = (w.0 >> 11) & 3;
                if !cc2 || !matches!(cc, 0 | 2) || w.rd() == 0 {
                    return None;
                }
                let cc = if cc == 0 { Cc::Icc } else { Cc::Xcc };
                let cond = (w.0 >> 14) & 15;
                let source = if w.i() {
                    self.c(w.simm(11) as u64)
                } else {
                    self.read(w.rs2())
                };
                let value = match cond {
                    8 => source,
                    0 => return exact(vec![Effect::Nop]),
                    _ => {
                        let (predicate, left, right, _) = self.condition(cc, cond)?;
                        select(predicate, left, right, source, self.read(w.rd()), self.bits)
                    }
                };
                exact(vec![self.write(w.rd(), value)])
            }
            // movr.
            0x2f if wide => {
                let rcond = (w.0 >> 10) & 7;
                let (predicate, left, right, _) = self.register_condition(w.rs1(), rcond)?;
                let source = if w.i() {
                    self.c(w.simm(10) as u64)
                } else {
                    self.read(w.rs2())
                };
                let value = select(predicate, left, right, source, self.read(w.rd()), self.bits);
                exact(vec![self.write(w.rd(), value)])
            }
            // wr %y: rs1 xor op2.
            0x30 if w.rd() == 0 => {
                let value = binary(BinaryOp::Xor, self.read32(w.rs1()), self.op2_32(w), 32);
                let zero_op2 = if w.i() { w.simm(13) == 0 } else { w.rs2() == 0 };
                // The one register written to %y (the other operand zero).
                let only = match (w.rs1(), zero_op2) {
                    (0, true) => Some(0),
                    (n, true) => Some(n),
                    (0, false) if !w.i() => Some(w.rs2()),
                    _ => None,
                };
                *y = Some(match only {
                    Some(0) => YState::Zero,
                    Some(n) => self.sign_of[usize::from(n)].map_or(YState::Unknown, YState::SignOf),
                    None => YState::Unknown,
                });
                exact(vec![write_loc(reg(Y, 32), value)])
            }
            // flush: instruction-cache coherence only.
            0x3b => exact(vec![Effect::Nop]),
            0x3c => exact(self.save(w)),
            0x3d => exact(self.restore(w)),
            _ => None,
        }
    }

    /// `save`: the sum in the old window lands in `rd` of the new one. The
    /// effects of one instruction all read the state before it.
    fn save(&self, w: W) -> Vec<Effect> {
        let value = self.bin(BinaryOp::Add, self.read(w.rs1()), self.op2(w));
        let skip = (w.rd() != 0).then(|| self.root(w.rd()));
        let mut effects = Vec::with_capacity(25);
        for k in 0..8 {
            effects.push(self.copy(self.names.wsave_i[k], self.names.gpr[24 + k]));
            effects.push(self.copy(self.names.wsave_l[k], self.names.gpr[16 + k]));
        }
        for k in 0..8 {
            if skip != Some(self.names.gpr[24 + k]) {
                effects.push(self.copy(self.names.gpr[24 + k], self.names.gpr[8 + k]));
            }
        }
        effects.push(self.write(w.rd(), value));
        effects
    }

    /// `restore`: the sum in the current window lands in `rd` of the
    /// restored one.
    fn restore(&self, w: W) -> Vec<Effect> {
        let value = self.bin(BinaryOp::Add, self.read(w.rs1()), self.op2(w));
        let skip = (w.rd() != 0).then(|| self.root(w.rd()));
        let mut effects = self.window_back(skip);
        if w.rd() != 0 {
            effects.push(self.write(w.rd(), value));
        }
        effects
    }

    /// The shift back of `restore` (and of V9 `return`), leaving out the
    /// register `skip` that the instruction writes itself.
    fn window_back(&self, skip: Option<&str>) -> Vec<Effect> {
        let mut effects = Vec::with_capacity(24);
        let mut copy = |to: &'static str, from: &'static str| {
            if skip != Some(to) {
                effects.push(self.copy(to, from));
            }
        };
        for k in 0..8 {
            copy(self.names.gpr[8 + k], self.names.gpr[24 + k]);
        }
        for k in 0..8 {
            copy(self.names.gpr[24 + k], self.names.wsave_i[k]);
            copy(self.names.gpr[16 + k], self.names.wsave_l[k]);
        }
        effects
    }

    fn memory(&self, w: W) -> Lifted {
        let op3 = w.op3();
        let address = self.address(w);
        let rd = w.rd();
        let wide = self.variant == Variant::Sparc64;
        let load = |bits: u16, signed: bool| -> Lifted {
            if rd == 0 {
                return exact(vec![Effect::DiscardLoad {
                    address: address.clone(),
                    bits,
                }]);
            }
            let value = Self::load(address.clone(), bits);
            let value = if bits < self.bits {
                extend(value, self.bits, signed)
            } else {
                value
            };
            exact(vec![self.write(rd, value)])
        };
        let store = |bits: u16| exact(vec![Self::store(address.clone(), bits, self.low(rd, bits))]);
        match op3 {
            0x00 => load(32, false),
            0x01 => load(8, false),
            0x02 => load(16, false),
            0x08 if wide => load(32, true),
            0x09 => load(8, true),
            0x0a => load(16, true),
            0x0b if wide => load(64, false),
            0x04 => store(32),
            0x05 => store(8),
            0x06 => store(16),
            0x0e if wide => store(64),
            // ldd: rd gets the word at the address, rd+1 the next one.
            0x03 if rd & 1 == 0 => {
                let widen = |value: Value| {
                    if wide {
                        extend(value, 64, false)
                    } else {
                        value
                    }
                };
                let first = widen(Self::load(address.clone(), 32));
                let second = widen(Self::load(Self::with_displacement(&address, 4), 32));
                if rd == 0 {
                    return exact(vec![self.write(1, second)]);
                }
                exact(vec![self.write(rd, first), self.write(rd + 1, second)])
            }
            // std: one big-endian doubleword, rd then rd+1 (one memory
            // write per instruction).
            0x07 if rd & 1 == 0 => {
                let pair = binary(
                    BinaryOp::Or,
                    binary(
                        BinaryOp::ShiftLeft,
                        extend(self.low(rd, 32), 64, false),
                        constant(32, 64),
                        64,
                    ),
                    extend(self.low(rd + 1, 32), 64, false),
                    64,
                );
                exact(vec![Self::store(address, 64, pair)])
            }
            // prefetch: a hint.
            0x2d if wide => exact(vec![Effect::Nop]),
            _ => None,
        }
    }

    /// The low `bits` of register `n` (architectural value).
    fn low(&self, n: u8, bits: u16) -> Value {
        if bits == u16::from(self.names.bits) {
            self.read(n)
        } else if n == 0 {
            constant(0, bits)
        } else if let Some((link, value)) = self.link_override
            && link == n
        {
            constant(value, bits)
        } else if self.biased(n) {
            binary(
                BinaryOp::Subtract,
                read_loc(reg(self.root(n), bits as u8)),
                constant(V9_STACK_BIAS as u64, bits),
                bits,
            )
        } else {
            read_loc(reg(self.root(n), bits as u8))
        }
    }

    fn branch_condition(
        &self,
        decoded: &Insn,
    ) -> Option<(MipsPredicate, Value, Value, Vec<&'static str>)> {
        let w = decoded.word;
        if w >> 30 != 0 {
            return None;
        }
        let cond = (w >> 25) & 15;
        match (w >> 22) & 7 {
            2 => self.condition(Cc::Icc, cond),
            1 => match (w >> 20) & 3 {
                0 => self.condition(Cc::Icc, cond),
                2 => self.condition(Cc::Xcc, cond),
                _ => None,
            },
            3 => self.register_condition(((w >> 14) & 31) as u8, (w >> 25) & 7),
            _ => None,
        }
    }

    /// A delayed transfer and its slot (see the module comment). All the
    /// effects of one instruction read the state before it, so a commit
    /// placed with the slot's effects reads what the transfer read.
    fn pair(&mut self, record: &InstructionRecord, slot: &InstructionRecord) -> [InstructionIr; 2] {
        let transfer = decode(record, self.variant);
        let slot_decoded = decode(slot, self.variant);
        let (Some(transfer), Some(slot_decoded)) = (transfer, slot_decoded) else {
            self.forget();
            return [
                opaque(record, "SPARC delayed transfer with an undecoded word"),
                opaque(slot, "SPARC delay slot of an undecoded transfer"),
            ];
        };
        let pc = record.address;
        let w = W(transfer.word);
        let after = self.variant.wrap(pc.wrapping_add(8));
        let jmpl = w.0 >> 30 == 2 && w.op3() == 0x38;
        let v9_return = transfer.flow == Flow::Return
            && w.0 >> 30 == 2
            && w.op3() == 0x39
            && self.variant == Variant::Sparc64;
        // What the transfer reads, in the state before the slot.
        let jump = (jmpl || v9_return).then(|| {
            (
                self.bin(BinaryOp::Add, self.read(w.rs1()), self.op2(w)),
                self.reads(w),
            )
        });
        let condition = (transfer.flow == Flow::Conditional)
            .then(|| self.branch_condition(&transfer))
            .flatten();
        let link = match transfer.flow {
            Flow::Call => Some(15),
            _ if jmpl && w.rd() != 0 => Some(w.rd()),
            _ => None,
        };
        let call = matches!(transfer.flow, Flow::Call)
            || (transfer.flow == Flow::IndirectCall && jmpl && w.rd() == 15);
        let tail = call && ends_frame(&slot_decoded);
        // The slot, reading the link register as the transfer wrote it.
        self.link_override = link.filter(|_| !tail).map(|n| (n, pc));
        let (slot_status, slot_effects) = self.scalar(slot.address, &slot_decoded);
        self.link_override = None;
        let slot_written = written_roots(&slot_effects);
        let slot_writes = |root: &str| {
            slot_written
                .as_ref()
                .is_none_or(|written| written.contains(&root))
        };
        let names = self.names;
        let link_write = link
            .filter(|&n| !tail && !slot_writes(self.root(n)))
            .map(|n| self.write(n, self.c(pc)));
        let worst = |a: LiftStatus, b: LiftStatus| {
            let rank = |s: LiftStatus| match s {
                LiftStatus::Exact => 0,
                LiftStatus::Partial => 1,
                LiftStatus::Opaque => 2,
            };
            if rank(a) >= rank(b) { a } else { b }
        };
        let direct = |address: u64| Effect::Branch {
            target: ControlTarget::Direct { address },
            condition: None,
        };
        let abi_call = |target: ControlTarget| Effect::AbiCall {
            target,
            convention: convention(self.variant),
            link_address: Some(pc),
            go_evidence: None,
        };
        let (first, second): (Vec<Effect>, (LiftStatus, Vec<Effect>)) = if call && !tail {
            // A returning call: the link write and the slot run before the
            // call, which is an `AbiCall` of its own.
            let mut first: Vec<Effect> = Vec::new();
            let commit = if transfer.flow == Flow::Call {
                let target = transfer.target.unwrap_or(after);
                if target == after {
                    // `call .+8`: reads the PC into %o7.
                    (LiftStatus::Exact, Effect::Nop)
                } else {
                    (
                        LiftStatus::Partial,
                        abi_call(ControlTarget::Direct { address: target }),
                    )
                }
            } else {
                let (value, reads) = jump.clone().expect("jmpl target");
                let value = if reads
                    .iter()
                    .any(|root| slot_writes(root) || Some(*root) == link.map(|n| self.root(n)))
                {
                    first.push(write_loc(reg(names.latch_target, names.bits), value));
                    self.raw(names.latch_target)
                } else {
                    value
                };
                (
                    LiftStatus::Partial,
                    abi_call(ControlTarget::Indirect { value }),
                )
            };
            first.extend(link_write);
            first.extend(slot_effects);
            (first, (commit.0, vec![commit.1]))
        } else if v9_return {
            // V9 `return`: the window is restored before the slot runs.
            let (value, _) = jump.clone().expect("return target");
            let mut first = vec![write_loc(reg(names.latch_target, names.bits), value)];
            first.extend(self.window_back(None));
            let mut second = slot_effects;
            second.push(Effect::RegisterReturn {
                target: self.raw(names.latch_target),
            });
            // The slot's lift above read the callee's window: lift it again
            // in the caller's (the state after the shift).
            (first, (slot_status, second))
        } else {
            let commit = match transfer.flow {
                _ if tail => (
                    LiftStatus::Exact,
                    match (transfer.flow, transfer.target, jump.clone()) {
                        (Flow::Call, Some(target), _) => direct(target),
                        (_, _, Some((value, _))) => Effect::Branch {
                            target: ControlTarget::Indirect { value },
                            condition: None,
                        },
                        _ => Effect::Opaque {
                            reason: not_modelled(&transfer),
                        },
                    },
                ),
                Flow::Branch => (LiftStatus::Exact, direct(transfer.target.unwrap_or(after))),
                Flow::Conditional => match (transfer.target, condition) {
                    (Some(target), Some((predicate, left, right, _))) => (
                        LiftStatus::Exact,
                        Effect::RiscvBranch {
                            target,
                            predicate,
                            left,
                            right: Box::new(right),
                        },
                    ),
                    _ => (
                        LiftStatus::Opaque,
                        Effect::Opaque {
                            reason: not_modelled(&transfer),
                        },
                    ),
                },
                Flow::Return if jmpl => (
                    LiftStatus::Exact,
                    Effect::RegisterReturn {
                        target: jump.clone().expect("return target").0,
                    },
                ),
                Flow::IndirectBranch | Flow::IndirectCall if jmpl => (
                    LiftStatus::Exact,
                    Effect::Branch {
                        target: ControlTarget::Indirect {
                            value: jump.clone().expect("jump target").0,
                        },
                        condition: None,
                    },
                ),
                _ => (
                    LiftStatus::Opaque,
                    Effect::Opaque {
                        reason: not_modelled(&transfer),
                    },
                ),
            };
            let mut second = slot_effects;
            let status = worst(slot_status, commit.0);
            second.push(commit.1);
            (link_write.into_iter().collect(), (status, second))
        };
        let first_status = if call && !tail {
            slot_status
        } else {
            LiftStatus::Exact
        };
        let first = if first.is_empty() {
            vec![Effect::Nop]
        } else {
            first
        };
        if call || matches!(second.1.last(), Some(Effect::Opaque { .. })) {
            self.forget();
        }
        [
            instruction(record, first_status, first),
            instruction(slot, second.0, second.1),
        ]
    }

    fn forget(&mut self) {
        self.update(
            &[Effect::Opaque {
                reason: String::new(),
            }],
            Default::default(),
            None,
            None,
        );
    }
}

#[derive(Clone)]
enum FlagKind {
    Logic,
    Add { carry: Option<Value> },
    Sub { carry: Option<Value> },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(address: u64, word: u32, flow: &str, successors: Vec<u64>) -> InstructionRecord {
        InstructionRecord {
            address,
            size: 4,
            bytes: crate::analysis::RecordBytes::from_hex(&format!("{word:08x}")).unwrap(),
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

    fn lift(variant: Variant, rows: &[(u32, &str)]) -> Vec<InstructionIr> {
        let block = Block {
            start: 0x1000,
            instructions: rows
                .iter()
                .enumerate()
                .map(|(index, (word, flow))| {
                    record(0x1000 + 4 * index as u64, *word, flow, Vec::new())
                })
                .collect(),
            successors: smallvec::SmallVec::new(),
        };
        lift_block(&block, variant)
    }

    #[test]
    fn lifts_arithmetic_loads_and_the_stack_bias() {
        // add %o0, 3, %o0 (V8).
        let lifted = lift(Variant::Sparc32, &[(0x9002_2003, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert_eq!(
            lifted[0].effects,
            [write_loc(
                reg("sparc32_o0", 32),
                binary(
                    BinaryOp::Add,
                    read_loc(reg("sparc32_o0", 32)),
                    constant(3, 32),
                    32
                )
            )]
        );
        // ldx [%fp+2039], %o0 (V9): fp's root is unbiased, so the address
        // is fp - 8.
        let lifted = lift(Variant::Sparc64, &[(0xd05f_a7f7, "next")]);
        let Effect::Write {
            value: Value::ByteSwap {
                value, bits: 64, ..
            },
            ..
        } = &lifted[0].effects[0]
        else {
            panic!("{:?}", lifted[0].effects)
        };
        let Value::Read { location } = value.as_ref() else {
            panic!("load")
        };
        let Location::Memory { address, bits: 64 } = location.as_ref() else {
            panic!("memory")
        };
        assert_eq!(address.displacement, -8);
        assert_eq!(address.base.as_ref().unwrap().root.as_str(), "sparc_fp");
    }

    #[test]
    fn fuses_compares_with_branches_and_keeps_slots_in_order() {
        // cmp %o0, 5; bl 0x1010; mov 1, %o1 (V8).
        let lifted = lift(
            Variant::Sparc32,
            &[
                (0x80a2_2005, "next"),
                (0x0680_0003, crate::analysis::SPARC_BEFORE_SLOT),
                (0x9210_2001, crate::analysis::SPARC_SLOT_END),
            ],
        );
        // The transfer itself has no effect; the slot's write and the
        // branch, on the compared values, share the slot's instruction (all
        // effects of one instruction read the state before it).
        assert_eq!(lifted[1].effects, [Effect::Nop]);
        let [
            Effect::Write { .. },
            Effect::RiscvBranch {
                predicate,
                left,
                target,
                ..
            },
        ] = &lifted[2].effects[..]
        else {
            panic!("{:?}", lifted[2].effects)
        };
        assert_eq!((*predicate, *target), (MipsPredicate::Lt, 0x1010));
        assert_eq!(*left, read_loc(reg("sparc32_o0", 32)));
        // A slot that writes the compared register: the branch still reads
        // the value before the slot.
        let lifted = lift(
            Variant::Sparc32,
            &[
                (0x80a2_2005, "next"),
                (0x0680_0003, crate::analysis::SPARC_BEFORE_SLOT),
                (0x9010_2001, crate::analysis::SPARC_SLOT_END),
            ],
        );
        let [Effect::Write { .. }, Effect::RiscvBranch { left, .. }] = &lifted[2].effects[..]
        else {
            panic!("branch")
        };
        assert_eq!(*left, read_loc(reg("sparc32_o0", 32)));
    }

    #[test]
    fn calls_returns_and_windows() {
        // call 0x1010; mov 7, %o0: the argument is set before the call.
        let lifted = lift(
            Variant::Sparc64,
            &[
                (0x4000_0004, crate::analysis::SPARC_BEFORE_SLOT),
                (0x9010_2007, crate::analysis::SPARC_SLOT_END),
            ],
        );
        assert_eq!(lifted[0].effects.len(), 2);
        assert!(matches!(
            lifted[1].effects[..],
            [Effect::AbiCall {
                convention: CallConvention::Sparc64,
                ..
            }]
        ));
        // ret; restore: the restore and the return share an instruction, so
        // the return reads %i7 before the restore.
        let lifted = lift(
            Variant::Sparc64,
            &[
                (0x81c7_e008, crate::analysis::SPARC_BEFORE_SLOT),
                (0x81e8_0000, crate::analysis::SPARC_SLOT_END),
            ],
        );
        assert_eq!(lifted[0].effects, [Effect::Nop]);
        assert!(matches!(
            lifted[1].effects.last(),
            Some(Effect::RegisterReturn { .. })
        ));
        assert_eq!(lifted[1].effects.len(), 24 + 1);
        // save %sp, -176, %sp: 16 window saves, 8 copies, the new %sp.
        let lifted = lift(Variant::Sparc64, &[(0x9de3_bf50, "next")]);
        assert_eq!(lifted[0].effects.len(), 25);
        // call f; restore is a tail call.
        let lifted = lift(
            Variant::Sparc32,
            &[
                (0x4000_0004, crate::analysis::SPARC_BEFORE_SLOT),
                (0x81e8_0000, crate::analysis::SPARC_SLOT_END),
            ],
        );
        assert!(matches!(
            lifted[1].effects.last(),
            Some(Effect::Branch { .. })
        ));
        let lifted = lift(Variant::Sparc32, &[(0x81a0_0821, "next")]);
        assert_eq!(lifted[0].status, LiftStatus::Opaque);
        assert_eq!(
            lifted[0].effects,
            [Effect::Opaque {
                reason: "SPARC fadds is not modelled".into()
            }]
        );
    }
}
