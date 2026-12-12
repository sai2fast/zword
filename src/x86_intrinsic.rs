//! Exact x86 SSE, SSSE3, SSE4.1, AVX and AVX2 vector operations without a
//! first-class IR value, from IR schema 50. `Value::X86Intrinsic` names one;
//! this module defines what it computes, and its name: the Intel intrinsic
//! a C programmer writes for it (`_mm_cmpeq_epi8`).
//!
//! Every vector operand and result is 128 bits: a 256-bit AVX instruction is
//! lifted as two operations, one per 128-bit half (`ymmhN` holds the upper
//! half of YMM N). Lane zero is the least significant lane. An immediate is
//! a constant operand, so it prints as the last argument of the call, as in
//! C. A floating-point operation reads the MXCSR control register (the
//! pseudo-register `mxcsr`) as its first operand; its `status` twin computes
//! the MXCSR exception flags (`mxcsr_status`) the operation leaves.
//!
//! The emulator and the decompiler's reference evaluator both use
//! [`evaluate`], which follows the operation sections of the Intel SDM,
//! Volume 2. It answers `None` where the result depends on what the IR does
//! not hold (a rounding mode other than nearest, DAZ or FTZ, the
//! implementation-specific approximations of RCPPS and RSQRTPS) or where an
//! exception flag is not computed exactly here (tiny results, denormal
//! operands, fused multiply-add flags, NaN inputs of a fused multiply-add).

use serde::{Deserialize, Serialize};

/// A lane-wise integer operation of two 128-bit operands.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86LaneOp {
    Add,
    Subtract,
    AddSaturate,
    AddSaturateUnsigned,
    SubtractSaturate,
    SubtractSaturateUnsigned,
    CompareEqual,
    /// Signed greater-than.
    CompareGreater,
    Minimum,
    MinimumUnsigned,
    Maximum,
    MaximumUnsigned,
    /// PAVGB, PAVGW: `(a + b + 1) >> 1` unsigned.
    AverageUnsigned,
    /// PMULLW, PMULLD: the low half of each product.
    MultiplyLow,
    /// PMULHW: the high half of each signed product.
    MultiplyHigh,
    /// PMULHUW.
    MultiplyHighUnsigned,
    /// PMULHRSW: `((a * b >> 14) + 1) >> 1`, signed.
    MultiplyHighRound,
    /// PMULDQ: signed products of the even 32-bit lanes, 64 bits each.
    MultiplyEven,
    /// PMULUDQ.
    MultiplyEvenUnsigned,
    /// PMADDWD: sums of adjacent signed 16-bit products, 32 bits each.
    MultiplyAdd,
    /// PMADDUBSW: sums of adjacent products of unsigned bytes of the first
    /// operand by signed bytes of the second, saturated to 16 bits.
    MultiplyAddUnsignedSigned,
    /// PSADBW: the sums of absolute byte differences of each 64-bit half.
    SumAbsoluteDifferences,
    /// PSIGNB, PSIGNW, PSIGND.
    Sign,
    /// PHADDW, PHADDD: sums of adjacent lanes, the first operand's first.
    HorizontalAdd,
    /// PHSUBW, PHSUBD.
    HorizontalSubtract,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86Shift {
    Left,
    RightLogical,
    RightArithmetic,
}

/// The one-source shuffles controlled by an immediate.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86ImmediateShuffle {
    /// PSHUFD: each doubleword chosen by two bits of the immediate.
    Dwords,
    /// PSHUFLW: the low four words shuffled, the high four kept.
    LowWords,
    /// PSHUFHW.
    HighWords,
    /// VPERMILPS with an immediate: as PSHUFD, named for single precision.
    Singles,
    /// VPERMILPD with an immediate: bit `i` chooses quadword `i`'s source.
    Doubles,
}

/// Floating-point arithmetic.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86FloatArith {
    Add,
    Subtract,
    Multiply,
    Divide,
    /// MINPS: the second operand when either is a NaN or both are zero.
    Minimum,
    Maximum,
    SquareRoot,
    /// ADDSUBPS: even lanes subtract, odd lanes add.
    AddSubtract,
    /// HADDPS: sums of adjacent lanes, the first operand's first.
    HorizontalAdd,
    HorizontalSubtract,
    /// RCPPS: an approximation the IR does not determine.
    Reciprocal,
    /// RSQRTPS: an approximation the IR does not determine.
    ReciprocalSquareRoot,
    /// ROUNDPS: rounding by the immediate's mode (or MXCSR's, bit 2).
    Round,
}

impl X86FloatArith {
    /// One source: the packed form reads `[mxcsr, source]`, the scalar form
    /// `[mxcsr, upper, source]`. The others read two (`[mxcsr, a, b]`).
    const fn unary(self) -> bool {
        matches!(
            self,
            Self::SquareRoot | Self::Reciprocal | Self::ReciprocalSquareRoot | Self::Round
        )
    }

    const fn horizontal(self) -> bool {
        matches!(
            self,
            Self::AddSubtract | Self::HorizontalAdd | Self::HorizontalSubtract
        )
    }
}

/// 3-operand VEX scalar float/integer conversion (`op0 != op1`, IR schema 51).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X86ScalarConvertKind {
    I32ToF32,
    I64ToF32,
    I32ToF64,
    I64ToF64,
    F32ToF64,
    F64ToF32,
}

impl X86ScalarConvertKind {
    pub(crate) const fn dst_lane_bits(self) -> u8 {
        match self {
            Self::I32ToF32 | Self::I64ToF32 | Self::F64ToF32 => 32,
            Self::I32ToF64 | Self::I64ToF64 | Self::F32ToF64 => 64,
        }
    }

    pub(crate) const fn src_bits(self) -> u16 {
        match self {
            Self::I32ToF32 | Self::I32ToF64 | Self::F32ToF64 => 32,
            Self::I64ToF32 | Self::I64ToF64 | Self::F64ToF32 => 64,
        }
    }
}

/// Scalar x87 arithmetic operation on 64-bit IEEE-754 double values.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum X87ArithOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    SquareRoot,
}

/// One operation. `lane` is the lane width in bits; `float` chooses the
/// floating-point name of an operation that does not depend on the lane
/// type (`_mm_unpacklo_ps` for `_mm_unpacklo_epi32`). Operands are listed
/// with each variant; `imm8` is an 8-bit constant.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum X86IntrinsicOp {
    /// `[a, b]`.
    Lanes { lanes: X86LaneOp, lane: u8 },
    /// PSHUFB: `[a, indices]`; an index with bit 7 set gives zero.
    ShuffleBytes,
    /// PUNPCKL*, PUNPCKH*, UNPCKL*, UNPCKH*: `[a, b]`, lanes interleaved
    /// from the low (or high) halves, `a`'s first.
    Unpack { high: bool, lane: u8, float: bool },
    /// PACKSSWB, PACKSSDW (`unsigned` false), PACKUSWB, PACKUSDW: `[a, b]`
    /// of `lane`-bit lanes saturated to half that width, `a`'s first.
    Pack { unsigned: bool, lane: u8 },
    /// PANDN, ANDNPS, ANDNPD: `!a & b`.
    AndNot { float: bool, lane: u8 },
    /// PSLLW and the like with a register count: `[a, count]`; the count
    /// is the low 64 bits of the second operand.
    ShiftByCount { shift: X86Shift, lane: u8 },
    /// The same with an immediate count: `[a, imm8]`.
    ShiftImmediate { shift: X86Shift, lane: u8 },
    /// VPSLLVD and the like: `[a, counts]`, one count per lane.
    ShiftVariable { shift: X86Shift, lane: u8 },
    /// PMOVMSKB, MOVMSKPS, MOVMSKPD: `[a]`, the sign bit of each lane; a
    /// 32-bit result.
    MoveMask { lane: u8 },
    /// PABSB, PABSW, PABSD: `[a]`.
    Absolute { lane: u8 },
    /// PMOVZX*, PMOVSX*: `[x]`, the `128 / to` low lanes of `from` bits of
    /// the source (so `x` has `from * 128 / to` bits), extended.
    Extend { signed: bool, from: u8, to: u8 },
    /// VPBROADCAST*, VBROADCASTSS and the like, MOVDDUP: `[x]` of `lane`
    /// bits in every lane.
    Broadcast { lane: u8, float: bool },
    /// `[a, imm8]`.
    ShuffleImmediate { shuffle: X86ImmediateShuffle },
    /// SHUFPS (`lane` 32), SHUFPD: `[a, b, imm8]`; the low result lanes
    /// come from `a`, the high ones from `b`.
    ShuffleFloat { lane: u8 },
    /// PALIGNR: `[a, b, imm8]`: bytes `imm8` onwards of `a:b`.
    AlignRight,
    /// PBLENDW, BLENDPS, BLENDPD, VPBLENDD: `[a, b, imm8]`; bit `i` of
    /// the immediate takes lane `i` from `b`.
    Blend { lane: u8, float: bool },
    /// PBLENDVB, BLENDVPS, BLENDVPD: `[a, b, mask]`; a lane whose mask
    /// sign bit is set comes from `b`.
    BlendVariable { lane: u8, float: bool },
    /// PINSRB, PINSRW, PINSRD, PINSRQ: `[a, x, imm8]`, `x` of `lane` bits
    /// into lane `imm8` modulo the lane count.
    Insert { lane: u8 },
    /// INSERTPS: `[a, b, imm8]`: lane `imm8[7:6]` of `b` into lane
    /// `imm8[5:4]`, then the lanes of `imm8[3:0]` cleared.
    InsertFloat,
    /// MOVSHDUP (`odd`), MOVSLDUP: `[a]`, each odd (even) single repeated.
    Duplicate { odd: bool },
    /// PCLMULQDQ: `[a, b, imm8]`, the carry-less product of quadword
    /// `imm8[0]` of `a` and quadword `imm8[4]` of `b`.
    CarrylessMultiply,
    /// Packed (or `scalar`: lane 0 only, the others from the first
    /// operand) arithmetic on `lane`-bit floats. Operands: `[mxcsr, a, b]`,
    /// or for a one-source operation `[mxcsr, source]` packed and `[mxcsr,
    /// upper, source]` scalar; `Round` adds `imm8` last. With `status` the
    /// operands start with the old MXCSR flags (`[status, mxcsr, ...]`) and
    /// the result is the 64-bit `mxcsr_status` the operation leaves.
    Float {
        arith: X86FloatArith,
        lane: u8,
        scalar: bool,
        status: bool,
    },
    /// CMPPS, CMPSS and their VEX forms: `[mxcsr, a, b]`, all-ones lanes
    /// where `predicate` (0 to 31, as the immediate) holds. `status` as
    /// for `Float`.
    FloatCompare {
        predicate: u8,
        lane: u8,
        scalar: bool,
        status: bool,
    },
    /// VFMADD*, VFMSUB*, VFNMADD*, VFNMSUB*: `[mxcsr, a, b, c]`, `a * b +
    /// c` rounded once, with the product negated (`negate`) or `c`
    /// subtracted (`subtract`). `status` as for `Float`.
    FusedMultiply {
        negate: bool,
        subtract: bool,
        lane: u8,
        scalar: bool,
        status: bool,
    },
    /// One half of VPERMQ or VPERMPD: `[low, high, imm8]`, the two halves
    /// of the source; quadwords 2 and 3 of the result with `high`.
    Permute4x64 { high: bool, float: bool },
    /// One half of VPERMD or VPERMPS: `[indices, low, high]`, the half of
    /// the index vector and both halves of the source.
    PermuteVar8x32 { high: bool, float: bool },
    /// SSE4.2 CRC32 (Castagnoli polynomial 0x82f63b78): `[acc32, data]` where
    /// `data` has `data_bits` (8, 16, 32, or 64) bits, returning a 32-bit CRC.
    Crc32 { data_bits: u8 },
    /// VPMASKMOVD / VPMASKMOVQ load (128-bit half): `[mask, mem]`; each lane
    /// whose mask sign bit is set takes `mem`, otherwise 0.
    MaskLoad { lane: u8 },
    /// VPMASKMOVD / VPMASKMOVQ store (128-bit half): `[old_mem, mask, src]`;
    /// each lane whose mask sign bit is set takes `src`, otherwise `old_mem`.
    MaskStore { lane: u8 },
    /// One 128-bit output quarter of VPCOMPRESSD / VPCOMPRESSQ across
    /// `quarters` (1, 2, or 4) 128-bit input quarters:
    /// `[mask64, src_0..]` when `zeroing`, or `[mask64, old_dst_q, src_0..]`
    /// when merging.
    Compress {
        lane: u8,
        quarters: u8,
        quarter: u8,
        zeroing: bool,
    },
    /// AVX-512 opmask lane blend / masked move:
    /// - `zeroing: true`: `[mask_bits (64), src (128)]` -> lane `i` is `src[i]` if bit `i` of mask is 1 else `0`.
    /// - `zeroing: false`: `[mask_bits (64), fallback (128), src (128)]` -> lane `i` is `src[i]` if bit `i` of mask is 1 else `fallback[i]`.
    OpmaskBlend { lane: u8, zeroing: bool },
    /// x87 80-bit extended memory load (`[raw80 (80)]`) -> 64-bit IEEE double.
    X87Load80,
    /// x87 80-bit extended memory store (`[val (64)]`) -> 80-bit extended float.
    X87Store80,
    /// x87 32-bit float to 64-bit double (`[val (32)]`) -> 64 bits.
    X87FromF32,
    /// x87 64-bit double to 32-bit float (`[val (64)]`) -> 32 bits.
    X87ToF32,
    /// x87 signed 64-bit integer to 64-bit double (`[val (64)]`) -> 64 bits.
    X87FromInt,
    /// x87 64-bit double to signed 16/32/64-bit integer:
    /// - `truncate: true` (`fisttp`): `[val (64)]` -> `bits`-bit integer.
    /// - `truncate: false` (`fist`/`fistp`): `[val (64), x87_cw (16)]` -> `bits`-bit integer.
    X87ToInt { truncate: bool, bits: u8 },
    /// x87 scalar floating-point arithmetic (`[a (64), b (64)]` or `[a (64)]` for sqrt) -> 64 bits.
    X87Arith { arith: X87ArithOp },
    /// 3-operand VEX scalar conversion (`VCVTSI2SS`, `VCVTSI2SD`, `VCVTSS2SD`,
    /// `VCVTSD2SS`) when `op0 != op1`: `[mxcsr (64), upper (128), src (src_bits)]`
    /// -> 128-bit XMM with lane 0 converted and upper bits copied from `upper`.
    ScalarConvert {
        kind: X86ScalarConvertKind,
        status: bool,
    },
}

const STATUS_BITS: u16 = 64;
const MXCSR_BITS: u16 = 64;

fn mask(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

fn get(value: u128, index: u32, lane: u32) -> u128 {
    (value >> (index * lane)) & mask(lane)
}

fn put(value: u128, index: u32, lane: u32) -> u128 {
    (value & mask(lane)) << (index * lane)
}

fn signed(value: u128, bits: u32) -> i128 {
    let shift = 128 - bits;
    ((value << shift) as i128) >> shift
}

/// Whether `lane` is one of `allowed`.
fn one_of(lane: u8, allowed: &[u8]) -> bool {
    allowed.contains(&lane)
}

impl X86IntrinsicOp {
    /// The width of the result.
    pub(crate) fn result_bits(self) -> u16 {
        match self {
            Self::MoveMask { .. } | Self::Crc32 { .. } | Self::X87ToF32 => 32,
            Self::X87Store80 => 80,
            Self::X87ToInt { bits, .. } => u16::from(bits),
            Self::X87Load80 | Self::X87FromF32 | Self::X87FromInt | Self::X87Arith { .. } => 64,
            Self::Float { status: true, .. }
            | Self::FloatCompare { status: true, .. }
            | Self::FusedMultiply { status: true, .. }
            | Self::ScalarConvert { status: true, .. } => STATUS_BITS,
            _ => 128,
        }
    }

    /// The widths of the operands, in order.
    pub(crate) fn operand_bits(self) -> &'static [u16] {
        match self {
            Self::Lanes { .. }
            | Self::ShuffleBytes
            | Self::Unpack { .. }
            | Self::Pack { .. }
            | Self::AndNot { .. }
            | Self::ShiftByCount { .. }
            | Self::ShiftVariable { .. } => &[128, 128],
            Self::ShiftImmediate { .. } | Self::ShuffleImmediate { .. } => &[128, 8],
            Self::MoveMask { .. } | Self::Absolute { .. } | Self::Duplicate { .. } => &[128],
            Self::Extend { from, to, .. } => match u32::from(from) * 128 / u32::from(to.max(1)) {
                16 => &[16],
                32 => &[32],
                _ => &[64],
            },
            Self::Broadcast { lane, .. } => match lane {
                8 => &[8],
                16 => &[16],
                32 => &[32],
                _ => &[64],
            },
            Self::ShuffleFloat { .. }
            | Self::AlignRight
            | Self::Blend { .. }
            | Self::InsertFloat
            | Self::CarrylessMultiply => &[128, 128, 8],
            Self::BlendVariable { .. } | Self::PermuteVar8x32 { .. } => &[128, 128, 128],
            Self::Permute4x64 { .. } => &[128, 128, 8],
            Self::Insert { lane } => match lane {
                8 => &[128, 8, 8],
                16 => &[128, 16, 8],
                32 => &[128, 32, 8],
                _ => &[128, 64, 8],
            },
            Self::Float {
                arith,
                scalar,
                status,
                ..
            } => match (arith.unary(), arith == X86FloatArith::Round, scalar, status) {
                (true, true, false, false) => &[MXCSR_BITS, 128, 8],
                (true, true, false, true) => &[STATUS_BITS, MXCSR_BITS, 128, 8],
                (true, true, true, false) => &[MXCSR_BITS, 128, 128, 8],
                (true, true, true, true) => &[STATUS_BITS, MXCSR_BITS, 128, 128, 8],
                (true, false, false, false) => &[MXCSR_BITS, 128],
                (true, false, false, true) => &[STATUS_BITS, MXCSR_BITS, 128],
                (_, _, _, false) => &[MXCSR_BITS, 128, 128],
                (_, _, _, true) => &[STATUS_BITS, MXCSR_BITS, 128, 128],
            },
            Self::FloatCompare { status, .. } => {
                if status {
                    &[STATUS_BITS, MXCSR_BITS, 128, 128]
                } else {
                    &[MXCSR_BITS, 128, 128]
                }
            }
            Self::FusedMultiply { status, .. } => {
                if status {
                    &[STATUS_BITS, MXCSR_BITS, 128, 128, 128]
                } else {
                    &[MXCSR_BITS, 128, 128, 128]
                }
            }
            Self::ScalarConvert { kind, status } => match (kind.src_bits(), status) {
                (32, false) => &[MXCSR_BITS, 128, 32],
                (32, true) => &[STATUS_BITS, MXCSR_BITS, 128, 32],
                (_, false) => &[MXCSR_BITS, 128, 64],
                (_, true) => &[STATUS_BITS, MXCSR_BITS, 128, 64],
            },
            Self::Crc32 { data_bits } => match data_bits {
                8 => &[32, 8],
                16 => &[32, 16],
                32 => &[32, 32],
                _ => &[32, 64],
            },
            Self::MaskLoad { .. } => &[128, 128],
            Self::MaskStore { .. } => &[128, 128, 128],
            Self::Compress {
                quarters, zeroing, ..
            } => match (quarters, zeroing) {
                (1, true) => &[64, 128],
                (1, false) => &[64, 128, 128],
                (2, true) => &[64, 128, 128],
                (2, false) => &[64, 128, 128, 128],
                (4, true) => &[64, 128, 128, 128, 128],
                _ => &[64, 128, 128, 128, 128, 128],
            },
            Self::OpmaskBlend { zeroing: true, .. } => &[64, 128],
            Self::OpmaskBlend { zeroing: false, .. } => &[64, 128, 128],
            Self::X87Load80 => &[80],
            Self::X87FromF32 => &[32],
            Self::X87ToInt {
                truncate: false, ..
            } => &[64, 16],
            Self::X87Store80
            | Self::X87ToF32
            | Self::X87FromInt
            | Self::X87ToInt { truncate: true, .. }
            | Self::X87Arith {
                arith: X87ArithOp::SquareRoot,
            } => &[64],
            Self::X87Arith { .. } => &[64, 64],
        }
    }

    /// How many leading operands the text does not show: the MXCSR state
    /// a floating-point operation reads.
    pub(crate) fn hidden_operands(self) -> usize {
        match self {
            Self::Float { status, .. }
            | Self::FloatCompare { status, .. }
            | Self::FusedMultiply { status, .. } => 1 + usize::from(status),
            _ => 0,
        }
    }

    /// The same operation computing its MXCSR flags instead of its value,
    /// for a floating-point operation.
    pub(crate) fn status(self) -> Option<Self> {
        match self {
            Self::Float {
                arith,
                lane,
                scalar,
                status: false,
            } => Some(Self::Float {
                arith,
                lane,
                scalar,
                status: true,
            }),
            Self::FloatCompare {
                predicate,
                lane,
                scalar,
                status: false,
            } => Some(Self::FloatCompare {
                predicate,
                lane,
                scalar,
                status: true,
            }),
            Self::FusedMultiply {
                negate,
                subtract,
                lane,
                scalar,
                status: false,
            } => Some(Self::FusedMultiply {
                negate,
                subtract,
                lane,
                scalar,
                status: true,
            }),
            Self::ScalarConvert {
                kind,
                status: false,
            } => Some(Self::ScalarConvert { kind, status: true }),
            _ => None,
        }
    }

    /// Whether the lane widths and flags name an instruction form.
    pub(crate) fn valid(self) -> bool {
        use X86LaneOp::*;
        match self {
            Self::Lanes { lanes, lane } => match lanes {
                Add | Subtract | CompareEqual | CompareGreater => one_of(lane, &[8, 16, 32, 64]),
                AddSaturate
                | AddSaturateUnsigned
                | SubtractSaturate
                | SubtractSaturateUnsigned
                | AverageUnsigned => one_of(lane, &[8, 16]),
                Minimum | MinimumUnsigned | Maximum | MaximumUnsigned => {
                    one_of(lane, &[8, 16, 32, 64])
                }
                Sign => one_of(lane, &[8, 16, 32]),
                MultiplyLow | HorizontalAdd | HorizontalSubtract => one_of(lane, &[16, 32]),
                MultiplyHigh | MultiplyHighUnsigned | MultiplyHighRound | MultiplyAdd => lane == 16,
                MultiplyEven | MultiplyEvenUnsigned => lane == 32,
                MultiplyAddUnsignedSigned | SumAbsoluteDifferences => lane == 8,
            },
            Self::Unpack { lane, float, .. } => {
                if float {
                    one_of(lane, &[32, 64])
                } else {
                    one_of(lane, &[8, 16, 32, 64])
                }
            }
            Self::Pack { lane, .. } => one_of(lane, &[16, 32]),
            Self::AndNot { float, lane } => {
                if float {
                    one_of(lane, &[32, 64])
                } else {
                    lane == 128
                }
            }
            Self::ShiftByCount { lane, .. } | Self::ShiftImmediate { lane, .. } => {
                one_of(lane, &[16, 32, 64])
            }
            Self::ShiftVariable { lane, .. } => one_of(lane, &[32, 64]),
            Self::MoveMask { lane } => one_of(lane, &[8, 32, 64]),
            Self::Absolute { lane } => one_of(lane, &[8, 16, 32]),
            Self::Extend { from, to, .. } => {
                one_of(from, &[8, 16, 32]) && one_of(to, &[16, 32, 64]) && from < to
            }
            Self::Broadcast { lane, float } => {
                if float {
                    one_of(lane, &[32, 64])
                } else {
                    one_of(lane, &[8, 16, 32, 64])
                }
            }
            Self::ShuffleFloat { lane } => one_of(lane, &[32, 64]),
            Self::Blend { lane, float } => {
                if float {
                    one_of(lane, &[32, 64])
                } else {
                    one_of(lane, &[16, 32])
                }
            }
            Self::BlendVariable { lane, float } => {
                if float {
                    one_of(lane, &[32, 64])
                } else {
                    lane == 8
                }
            }
            Self::Insert { lane } => one_of(lane, &[8, 16, 32, 64]),
            Self::Float {
                arith,
                lane,
                scalar,
                ..
            } => {
                one_of(lane, &[32, 64])
                    && !(scalar && arith.horizontal())
                    && !(lane == 64
                        && matches!(
                            arith,
                            X86FloatArith::Reciprocal | X86FloatArith::ReciprocalSquareRoot
                        ))
            }
            Self::FloatCompare {
                predicate, lane, ..
            } => predicate < 32 && one_of(lane, &[32, 64]),
            Self::FusedMultiply { lane, .. } => one_of(lane, &[32, 64]),
            Self::Crc32 { data_bits } => one_of(data_bits, &[8, 16, 32, 64]),
            Self::MaskLoad { lane } | Self::MaskStore { lane } => one_of(lane, &[32, 64]),
            Self::Compress {
                lane,
                quarters,
                quarter,
                ..
            } => one_of(lane, &[32, 64]) && one_of(quarters, &[1, 2, 4]) && quarter < quarters,
            Self::OpmaskBlend { lane, .. } => one_of(lane, &[8, 16, 32, 64]),
            Self::X87ToInt { bits, .. } => one_of(bits, &[16, 32, 64]),
            Self::X87Load80
            | Self::X87Store80
            | Self::X87FromF32
            | Self::X87ToF32
            | Self::X87FromInt
            | Self::X87Arith { .. }
            | Self::ScalarConvert { .. }
            | Self::ShuffleBytes
            | Self::ShuffleImmediate { .. }
            | Self::AlignRight
            | Self::InsertFloat
            | Self::Duplicate { .. }
            | Self::CarrylessMultiply
            | Self::Permute4x64 { .. }
            | Self::PermuteVar8x32 { .. } => true,
        }
    }

    /// The name of the Intel intrinsic that computes the operation, or a
    /// name in the same style for a half of a 256-bit permute.
    pub(crate) fn name(self) -> &'static str {
        use X86LaneOp::*;
        let by_lane = |names: [&'static str; 4], lane: u8| match lane {
            8 => names[0],
            16 => names[1],
            32 => names[2],
            _ => names[3],
        };
        let ps_pd = |names: [&'static str; 2], lane: u8| {
            if lane == 32 { names[0] } else { names[1] }
        };
        let float4 = |names: [&'static str; 4], lane: u8, scalar: bool| match (lane, scalar) {
            (32, false) => names[0],
            (64, false) => names[1],
            (32, true) => names[2],
            _ => names[3],
        };
        match self {
            Self::Lanes { lanes, lane } => match lanes {
                Add => by_lane(
                    [
                        "_mm_add_epi8",
                        "_mm_add_epi16",
                        "_mm_add_epi32",
                        "_mm_add_epi64",
                    ],
                    lane,
                ),
                Subtract => by_lane(
                    [
                        "_mm_sub_epi8",
                        "_mm_sub_epi16",
                        "_mm_sub_epi32",
                        "_mm_sub_epi64",
                    ],
                    lane,
                ),
                AddSaturate => by_lane(["_mm_adds_epi8", "_mm_adds_epi16", "", ""], lane),
                AddSaturateUnsigned => by_lane(["_mm_adds_epu8", "_mm_adds_epu16", "", ""], lane),
                SubtractSaturate => by_lane(["_mm_subs_epi8", "_mm_subs_epi16", "", ""], lane),
                SubtractSaturateUnsigned => {
                    by_lane(["_mm_subs_epu8", "_mm_subs_epu16", "", ""], lane)
                }
                CompareEqual => by_lane(
                    [
                        "_mm_cmpeq_epi8",
                        "_mm_cmpeq_epi16",
                        "_mm_cmpeq_epi32",
                        "_mm_cmpeq_epi64",
                    ],
                    lane,
                ),
                CompareGreater => by_lane(
                    [
                        "_mm_cmpgt_epi8",
                        "_mm_cmpgt_epi16",
                        "_mm_cmpgt_epi32",
                        "_mm_cmpgt_epi64",
                    ],
                    lane,
                ),
                Minimum => by_lane(
                    [
                        "_mm_min_epi8",
                        "_mm_min_epi16",
                        "_mm_min_epi32",
                        "_mm_min_epi64",
                    ],
                    lane,
                ),
                MinimumUnsigned => by_lane(
                    [
                        "_mm_min_epu8",
                        "_mm_min_epu16",
                        "_mm_min_epu32",
                        "_mm_min_epu64",
                    ],
                    lane,
                ),
                Maximum => by_lane(
                    [
                        "_mm_max_epi8",
                        "_mm_max_epi16",
                        "_mm_max_epi32",
                        "_mm_max_epi64",
                    ],
                    lane,
                ),
                MaximumUnsigned => by_lane(
                    [
                        "_mm_max_epu8",
                        "_mm_max_epu16",
                        "_mm_max_epu32",
                        "_mm_max_epu64",
                    ],
                    lane,
                ),
                AverageUnsigned => by_lane(["_mm_avg_epu8", "_mm_avg_epu16", "", ""], lane),
                MultiplyLow => by_lane(["", "_mm_mullo_epi16", "_mm_mullo_epi32", ""], lane),
                MultiplyHigh => "_mm_mulhi_epi16",
                MultiplyHighUnsigned => "_mm_mulhi_epu16",
                MultiplyHighRound => "_mm_mulhrs_epi16",
                MultiplyEven => "_mm_mul_epi32",
                MultiplyEvenUnsigned => "_mm_mul_epu32",
                MultiplyAdd => "_mm_madd_epi16",
                MultiplyAddUnsignedSigned => "_mm_maddubs_epi16",
                SumAbsoluteDifferences => "_mm_sad_epu8",
                Sign => by_lane(
                    ["_mm_sign_epi8", "_mm_sign_epi16", "_mm_sign_epi32", ""],
                    lane,
                ),
                HorizontalAdd => by_lane(["", "_mm_hadd_epi16", "_mm_hadd_epi32", ""], lane),
                HorizontalSubtract => by_lane(["", "_mm_hsub_epi16", "_mm_hsub_epi32", ""], lane),
            },
            Self::ShuffleBytes => "_mm_shuffle_epi8",
            Self::Unpack { high, lane, float } => match (high, float) {
                (false, false) => by_lane(
                    [
                        "_mm_unpacklo_epi8",
                        "_mm_unpacklo_epi16",
                        "_mm_unpacklo_epi32",
                        "_mm_unpacklo_epi64",
                    ],
                    lane,
                ),
                (true, false) => by_lane(
                    [
                        "_mm_unpackhi_epi8",
                        "_mm_unpackhi_epi16",
                        "_mm_unpackhi_epi32",
                        "_mm_unpackhi_epi64",
                    ],
                    lane,
                ),
                (false, true) => ps_pd(["_mm_unpacklo_ps", "_mm_unpacklo_pd"], lane),
                (true, true) => ps_pd(["_mm_unpackhi_ps", "_mm_unpackhi_pd"], lane),
            },
            Self::Pack { unsigned, lane } => match (unsigned, lane) {
                (false, 16) => "_mm_packs_epi16",
                (false, _) => "_mm_packs_epi32",
                (true, 16) => "_mm_packus_epi16",
                (true, _) => "_mm_packus_epi32",
            },
            Self::AndNot { float, lane } => {
                if float {
                    ps_pd(["_mm_andnot_ps", "_mm_andnot_pd"], lane)
                } else {
                    "_mm_andnot_si128"
                }
            }
            Self::ShiftByCount { shift, lane } => match shift {
                X86Shift::Left => by_lane(
                    ["", "_mm_sll_epi16", "_mm_sll_epi32", "_mm_sll_epi64"],
                    lane,
                ),
                X86Shift::RightLogical => by_lane(
                    ["", "_mm_srl_epi16", "_mm_srl_epi32", "_mm_srl_epi64"],
                    lane,
                ),
                X86Shift::RightArithmetic => by_lane(
                    ["", "_mm_sra_epi16", "_mm_sra_epi32", "_mm_sra_epi64"],
                    lane,
                ),
            },
            Self::ShiftImmediate { shift, lane } => match shift {
                X86Shift::Left => by_lane(
                    ["", "_mm_slli_epi16", "_mm_slli_epi32", "_mm_slli_epi64"],
                    lane,
                ),
                X86Shift::RightLogical => by_lane(
                    ["", "_mm_srli_epi16", "_mm_srli_epi32", "_mm_srli_epi64"],
                    lane,
                ),
                X86Shift::RightArithmetic => by_lane(
                    ["", "_mm_srai_epi16", "_mm_srai_epi32", "_mm_srai_epi64"],
                    lane,
                ),
            },
            Self::ShiftVariable { shift, lane } => match shift {
                X86Shift::Left => by_lane(["", "", "_mm_sllv_epi32", "_mm_sllv_epi64"], lane),
                X86Shift::RightLogical => {
                    by_lane(["", "", "_mm_srlv_epi32", "_mm_srlv_epi64"], lane)
                }
                X86Shift::RightArithmetic => {
                    by_lane(["", "", "_mm_srav_epi32", "_mm_srav_epi64"], lane)
                }
            },
            Self::MoveMask { lane } => by_lane(
                [
                    "_mm_movemask_epi8",
                    "",
                    "_mm_movemask_ps",
                    "_mm_movemask_pd",
                ],
                lane,
            ),
            Self::Absolute { lane } => {
                by_lane(["_mm_abs_epi8", "_mm_abs_epi16", "_mm_abs_epi32", ""], lane)
            }
            Self::Extend { signed, from, to } => match (signed, from, to) {
                (false, 8, 16) => "_mm_cvtepu8_epi16",
                (false, 8, 32) => "_mm_cvtepu8_epi32",
                (false, 8, _) => "_mm_cvtepu8_epi64",
                (false, 16, 32) => "_mm_cvtepu16_epi32",
                (false, 16, _) => "_mm_cvtepu16_epi64",
                (false, _, _) => "_mm_cvtepu32_epi64",
                (true, 8, 16) => "_mm_cvtepi8_epi16",
                (true, 8, 32) => "_mm_cvtepi8_epi32",
                (true, 8, _) => "_mm_cvtepi8_epi64",
                (true, 16, 32) => "_mm_cvtepi16_epi32",
                (true, 16, _) => "_mm_cvtepi16_epi64",
                (true, _, _) => "_mm_cvtepi32_epi64",
            },
            Self::Broadcast { lane, float } => {
                if float {
                    ps_pd(["_mm_set1_ps", "_mm_set1_pd"], lane)
                } else {
                    by_lane(
                        [
                            "_mm_set1_epi8",
                            "_mm_set1_epi16",
                            "_mm_set1_epi32",
                            "_mm_set1_epi64x",
                        ],
                        lane,
                    )
                }
            }
            Self::ShuffleImmediate { shuffle } => match shuffle {
                X86ImmediateShuffle::Dwords => "_mm_shuffle_epi32",
                X86ImmediateShuffle::LowWords => "_mm_shufflelo_epi16",
                X86ImmediateShuffle::HighWords => "_mm_shufflehi_epi16",
                X86ImmediateShuffle::Singles => "_mm_permute_ps",
                X86ImmediateShuffle::Doubles => "_mm_permute_pd",
            },
            Self::ShuffleFloat { lane } => ps_pd(["_mm_shuffle_ps", "_mm_shuffle_pd"], lane),
            Self::AlignRight => "_mm_alignr_epi8",
            Self::Blend { lane, float } => match (float, lane) {
                (false, 16) => "_mm_blend_epi16",
                (false, _) => "_mm_blend_epi32",
                (true, _) => ps_pd(["_mm_blend_ps", "_mm_blend_pd"], lane),
            },
            Self::BlendVariable { lane, float } => {
                if float {
                    ps_pd(["_mm_blendv_ps", "_mm_blendv_pd"], lane)
                } else {
                    "_mm_blendv_epi8"
                }
            }
            Self::Insert { lane } => by_lane(
                [
                    "_mm_insert_epi8",
                    "_mm_insert_epi16",
                    "_mm_insert_epi32",
                    "_mm_insert_epi64",
                ],
                lane,
            ),
            Self::InsertFloat => "_mm_insert_ps",
            Self::Duplicate { odd } => {
                if odd {
                    "_mm_movehdup_ps"
                } else {
                    "_mm_moveldup_ps"
                }
            }
            Self::CarrylessMultiply => "_mm_clmulepi64_si128",
            Self::Crc32 { data_bits } => match data_bits {
                8 => "_mm_crc32_u8",
                16 => "_mm_crc32_u16",
                32 => "_mm_crc32_u32",
                _ => "_mm_crc32_u64",
            },
            Self::MaskLoad { lane } => {
                if lane == 32 {
                    "_mm_maskload_epi32"
                } else {
                    "_mm_maskload_epi64"
                }
            }
            Self::MaskStore { lane } => {
                if lane == 32 {
                    "_mm_maskstore_epi32"
                } else {
                    "_mm_maskstore_epi64"
                }
            }
            Self::Compress { lane, zeroing, .. } => match (lane, zeroing) {
                (32, true) => "_mm_maskz_compress_epi32",
                (32, false) => "_mm_mask_compress_epi32",
                (_, true) => "_mm_maskz_compress_epi64",
                (_, false) => "_mm_mask_compress_epi64",
            },
            Self::OpmaskBlend { lane, zeroing } => match (lane, zeroing) {
                (8, true) => "_mm_maskz_mov_epi8",
                (16, true) => "_mm_maskz_mov_epi16",
                (32, true) => "_mm_maskz_mov_epi32",
                (_, true) => "_mm_maskz_mov_epi64",
                (8, false) => "_mm_mask_blend_epi8",
                (16, false) => "_mm_mask_blend_epi16",
                (32, false) => "_mm_mask_blend_epi32",
                (_, false) => "_mm_mask_blend_epi64",
            },
            Self::X87Load80 => "__x87_load_f80",
            Self::X87Store80 => "__x87_store_f80",
            Self::X87FromF32 => "__x87_from_f32",
            Self::X87ToF32 => "__x87_to_f32",
            Self::X87FromInt => "__x87_from_i64",
            Self::X87ToInt {
                truncate: false,
                bits: 16,
            } => "__x87_to_i16",
            Self::X87ToInt {
                truncate: false,
                bits: 32,
            } => "__x87_to_i32",
            Self::X87ToInt {
                truncate: false, ..
            } => "__x87_to_i64",
            Self::X87ToInt {
                truncate: true,
                bits: 16,
            } => "__x87_trunc_i16",
            Self::X87ToInt {
                truncate: true,
                bits: 32,
            } => "__x87_trunc_i32",
            Self::X87ToInt { truncate: true, .. } => "__x87_trunc_i64",
            Self::X87Arith { arith } => match arith {
                X87ArithOp::Add => "__x87_add",
                X87ArithOp::Subtract => "__x87_sub",
                X87ArithOp::Multiply => "__x87_mul",
                X87ArithOp::Divide => "__x87_div",
                X87ArithOp::SquareRoot => "__x87_sqrt",
            },
            Self::Float { status: true, .. }
            | Self::FloatCompare { status: true, .. }
            | Self::FusedMultiply { status: true, .. }
            | Self::ScalarConvert { status: true, .. } => "__mxcsr_status_after",
            Self::ScalarConvert {
                kind,
                status: false,
            } => match kind {
                X86ScalarConvertKind::I32ToF32 => "_mm_cvtsi32_ss",
                X86ScalarConvertKind::I64ToF32 => "_mm_cvtsi64_ss",
                X86ScalarConvertKind::I32ToF64 => "_mm_cvtsi32_sd",
                X86ScalarConvertKind::I64ToF64 => "_mm_cvtsi64_sd",
                X86ScalarConvertKind::F32ToF64 => "_mm_cvtss_sd",
                X86ScalarConvertKind::F64ToF32 => "_mm_cvtsd_ss",
            },
            Self::Float {
                arith,
                lane,
                scalar,
                ..
            } => match arith {
                X86FloatArith::Add => float4(
                    ["_mm_add_ps", "_mm_add_pd", "_mm_add_ss", "_mm_add_sd"],
                    lane,
                    scalar,
                ),
                X86FloatArith::Subtract => float4(
                    ["_mm_sub_ps", "_mm_sub_pd", "_mm_sub_ss", "_mm_sub_sd"],
                    lane,
                    scalar,
                ),
                X86FloatArith::Multiply => float4(
                    ["_mm_mul_ps", "_mm_mul_pd", "_mm_mul_ss", "_mm_mul_sd"],
                    lane,
                    scalar,
                ),
                X86FloatArith::Divide => float4(
                    ["_mm_div_ps", "_mm_div_pd", "_mm_div_ss", "_mm_div_sd"],
                    lane,
                    scalar,
                ),
                X86FloatArith::Minimum => float4(
                    ["_mm_min_ps", "_mm_min_pd", "_mm_min_ss", "_mm_min_sd"],
                    lane,
                    scalar,
                ),
                X86FloatArith::Maximum => float4(
                    ["_mm_max_ps", "_mm_max_pd", "_mm_max_ss", "_mm_max_sd"],
                    lane,
                    scalar,
                ),
                X86FloatArith::SquareRoot => float4(
                    ["_mm_sqrt_ps", "_mm_sqrt_pd", "_mm_sqrt_ss", "_mm_sqrt_sd"],
                    lane,
                    scalar,
                ),
                X86FloatArith::AddSubtract => ps_pd(["_mm_addsub_ps", "_mm_addsub_pd"], lane),
                X86FloatArith::HorizontalAdd => ps_pd(["_mm_hadd_ps", "_mm_hadd_pd"], lane),
                X86FloatArith::HorizontalSubtract => ps_pd(["_mm_hsub_ps", "_mm_hsub_pd"], lane),
                X86FloatArith::Reciprocal => {
                    if scalar {
                        "_mm_rcp_ss"
                    } else {
                        "_mm_rcp_ps"
                    }
                }
                X86FloatArith::ReciprocalSquareRoot => {
                    if scalar {
                        "_mm_rsqrt_ss"
                    } else {
                        "_mm_rsqrt_ps"
                    }
                }
                X86FloatArith::Round => float4(
                    [
                        "_mm_round_ps",
                        "_mm_round_pd",
                        "_mm_round_ss",
                        "_mm_round_sd",
                    ],
                    lane,
                    scalar,
                ),
            },
            Self::FloatCompare {
                predicate,
                lane,
                scalar,
                ..
            } => compare_name(predicate, lane, scalar),
            Self::FusedMultiply {
                negate,
                subtract,
                lane,
                scalar,
                ..
            } => match (negate, subtract) {
                (false, false) => float4(
                    [
                        "_mm_fmadd_ps",
                        "_mm_fmadd_pd",
                        "_mm_fmadd_ss",
                        "_mm_fmadd_sd",
                    ],
                    lane,
                    scalar,
                ),
                (false, true) => float4(
                    [
                        "_mm_fmsub_ps",
                        "_mm_fmsub_pd",
                        "_mm_fmsub_ss",
                        "_mm_fmsub_sd",
                    ],
                    lane,
                    scalar,
                ),
                (true, false) => float4(
                    [
                        "_mm_fnmadd_ps",
                        "_mm_fnmadd_pd",
                        "_mm_fnmadd_ss",
                        "_mm_fnmadd_sd",
                    ],
                    lane,
                    scalar,
                ),
                (true, true) => float4(
                    [
                        "_mm_fnmsub_ps",
                        "_mm_fnmsub_pd",
                        "_mm_fnmsub_ss",
                        "_mm_fnmsub_sd",
                    ],
                    lane,
                    scalar,
                ),
            },
            Self::Permute4x64 { high, float } => match (high, float) {
                (false, false) => "_mm256_permute4x64_epi64_lo",
                (true, false) => "_mm256_permute4x64_epi64_hi",
                (false, true) => "_mm256_permute4x64_pd_lo",
                (true, true) => "_mm256_permute4x64_pd_hi",
            },
            Self::PermuteVar8x32 { high, float } => match (high, float) {
                (false, false) => "_mm256_permutevar8x32_epi32_lo",
                (true, false) => "_mm256_permutevar8x32_epi32_hi",
                (false, true) => "_mm256_permutevar8x32_ps_lo",
                (true, true) => "_mm256_permutevar8x32_ps_hi",
            },
        }
    }

    /// An argument the text adds after the operands: the predicate of a
    /// compare that has no name of its own, as C spells it.
    pub(crate) fn trailing_argument(self) -> Option<&'static str> {
        match self {
            Self::FloatCompare {
                predicate,
                status: false,
                ..
            } if named_compare(predicate).is_none() => {
                PREDICATES.get(usize::from(predicate)).copied()
            }
            _ => None,
        }
    }
}

/// `_CMP_*` predicate names, by immediate.
const PREDICATES: [&str; 32] = [
    "_CMP_EQ_OQ",
    "_CMP_LT_OS",
    "_CMP_LE_OS",
    "_CMP_UNORD_Q",
    "_CMP_NEQ_UQ",
    "_CMP_NLT_US",
    "_CMP_NLE_US",
    "_CMP_ORD_Q",
    "_CMP_EQ_UQ",
    "_CMP_NGE_US",
    "_CMP_NGT_US",
    "_CMP_FALSE_OQ",
    "_CMP_NEQ_OQ",
    "_CMP_GE_OS",
    "_CMP_GT_OS",
    "_CMP_TRUE_UQ",
    "_CMP_EQ_OS",
    "_CMP_LT_OQ",
    "_CMP_LE_OQ",
    "_CMP_UNORD_S",
    "_CMP_NEQ_US",
    "_CMP_NLT_UQ",
    "_CMP_NLE_UQ",
    "_CMP_ORD_S",
    "_CMP_EQ_US",
    "_CMP_NGE_UQ",
    "_CMP_NGT_UQ",
    "_CMP_FALSE_OS",
    "_CMP_NEQ_OS",
    "_CMP_GE_OQ",
    "_CMP_GT_OQ",
    "_CMP_TRUE_US",
];

/// The predicates SSE intrinsics name: index into the name tables below.
fn named_compare(predicate: u8) -> Option<usize> {
    match predicate {
        0..=7 => Some(usize::from(predicate)),
        9 => Some(8),
        10 => Some(9),
        13 => Some(10),
        14 => Some(11),
        _ => None,
    }
}

fn compare_name(predicate: u8, lane: u8, scalar: bool) -> &'static str {
    const PS: [&str; 12] = [
        "_mm_cmpeq_ps",
        "_mm_cmplt_ps",
        "_mm_cmple_ps",
        "_mm_cmpunord_ps",
        "_mm_cmpneq_ps",
        "_mm_cmpnlt_ps",
        "_mm_cmpnle_ps",
        "_mm_cmpord_ps",
        "_mm_cmpnge_ps",
        "_mm_cmpngt_ps",
        "_mm_cmpge_ps",
        "_mm_cmpgt_ps",
    ];
    const PD: [&str; 12] = [
        "_mm_cmpeq_pd",
        "_mm_cmplt_pd",
        "_mm_cmple_pd",
        "_mm_cmpunord_pd",
        "_mm_cmpneq_pd",
        "_mm_cmpnlt_pd",
        "_mm_cmpnle_pd",
        "_mm_cmpord_pd",
        "_mm_cmpnge_pd",
        "_mm_cmpngt_pd",
        "_mm_cmpge_pd",
        "_mm_cmpgt_pd",
    ];
    const SS: [&str; 12] = [
        "_mm_cmpeq_ss",
        "_mm_cmplt_ss",
        "_mm_cmple_ss",
        "_mm_cmpunord_ss",
        "_mm_cmpneq_ss",
        "_mm_cmpnlt_ss",
        "_mm_cmpnle_ss",
        "_mm_cmpord_ss",
        "_mm_cmpnge_ss",
        "_mm_cmpngt_ss",
        "_mm_cmpge_ss",
        "_mm_cmpgt_ss",
    ];
    const SD: [&str; 12] = [
        "_mm_cmpeq_sd",
        "_mm_cmplt_sd",
        "_mm_cmple_sd",
        "_mm_cmpunord_sd",
        "_mm_cmpneq_sd",
        "_mm_cmpnlt_sd",
        "_mm_cmpnle_sd",
        "_mm_cmpord_sd",
        "_mm_cmpnge_sd",
        "_mm_cmpngt_sd",
        "_mm_cmpge_sd",
        "_mm_cmpgt_sd",
    ];
    let table = match (lane, scalar) {
        (32, false) => &PS,
        (64, false) => &PD,
        (32, true) => &SS,
        _ => &SD,
    };
    match named_compare(predicate) {
        Some(index) => table[index],
        None => match (lane, scalar) {
            (32, false) => "_mm_cmp_ps",
            (64, false) => "_mm_cmp_pd",
            (32, true) => "_mm_cmp_ss",
            _ => "_mm_cmp_sd",
        },
    }
}

/// The result of `op` over operands already reduced to their widths, or
/// `None` where the IR does not determine it (see the module comment).
pub(crate) fn evaluate(op: X86IntrinsicOp, operands: &[u128]) -> Option<u128> {
    if !op.valid() || operands.len() != op.operand_bits().len() {
        return None;
    }
    let lane = |l: u8| u32::from(l);
    Some(match op {
        X86IntrinsicOp::Lanes { lanes, lane: l } => {
            integer_lanes(lanes, lane(l), operands[0], operands[1])
        }
        X86IntrinsicOp::ShuffleBytes => {
            let (a, indices) = (operands[0], operands[1]);
            (0..16).fold(0, |result, i| {
                let index = get(indices, i, 8);
                if index & 0x80 != 0 {
                    result
                } else {
                    result | put(get(a, (index & 15) as u32, 8), i, 8)
                }
            })
        }
        X86IntrinsicOp::Unpack { high, lane: l, .. } => {
            let l = lane(l);
            let half = 64 / l;
            let base = if high { half } else { 0 };
            (0..half).fold(0, |result, i| {
                result
                    | put(get(operands[0], base + i, l), 2 * i, l)
                    | put(get(operands[1], base + i, l), 2 * i + 1, l)
            })
        }
        X86IntrinsicOp::Pack { unsigned, lane: l } => {
            let l = lane(l);
            let narrow = l / 2;
            let count = 128 / l;
            let saturate = |value: i128| -> u128 {
                let (low, high) = if unsigned {
                    (0, (1i128 << narrow) - 1)
                } else {
                    (-(1i128 << (narrow - 1)), (1i128 << (narrow - 1)) - 1)
                };
                (value.clamp(low, high) as u128) & mask(narrow)
            };
            (0..count).fold(0, |result, i| {
                result
                    | put(saturate(signed(get(operands[0], i, l), l)), i, narrow)
                    | put(
                        saturate(signed(get(operands[1], i, l), l)),
                        count + i,
                        narrow,
                    )
            })
        }
        X86IntrinsicOp::AndNot { .. } => !operands[0] & operands[1],
        X86IntrinsicOp::ShiftByCount { shift, lane: l } => {
            let count = operands[1] & mask(64);
            shift_lanes(operands[0], lane(l), shift, |_| count)
        }
        X86IntrinsicOp::ShiftImmediate { shift, lane: l } => {
            let count = operands[1];
            shift_lanes(operands[0], lane(l), shift, |_| count)
        }
        X86IntrinsicOp::ShiftVariable { shift, lane: l } => {
            let l = lane(l);
            shift_lanes(operands[0], l, shift, |i| get(operands[1], i, l))
        }
        X86IntrinsicOp::MoveMask { lane: l } => {
            let l = lane(l);
            (0..128 / l).fold(0, |result, i| {
                result | (get(operands[0], i, l) >> (l - 1)) << i
            })
        }
        X86IntrinsicOp::Absolute { lane: l } => {
            let l = lane(l);
            map_lanes(operands[0], l, |x| signed(x, l).unsigned_abs() & mask(l))
        }
        X86IntrinsicOp::Extend {
            signed: sign,
            from,
            to,
        } => {
            let (from, to) = (lane(from), lane(to));
            (0..128 / to).fold(0, |result, i| {
                let value = get(operands[0], i, from);
                let value = if sign {
                    signed(value, from) as u128
                } else {
                    value
                };
                result | put(value, i, to)
            })
        }
        X86IntrinsicOp::Broadcast { lane: l, .. } => {
            let l = lane(l);
            (0..128 / l).fold(0, |result, i| result | put(operands[0], i, l))
        }
        X86IntrinsicOp::ShuffleImmediate { shuffle } => {
            let (a, imm) = (operands[0], operands[1]);
            let pick = |i: u32| ((imm >> (2 * i)) & 3) as u32;
            match shuffle {
                X86ImmediateShuffle::Dwords | X86ImmediateShuffle::Singles => {
                    (0..4).fold(0, |result, i| result | put(get(a, pick(i), 32), i, 32))
                }
                X86ImmediateShuffle::LowWords => {
                    let low = (0..4).fold(0, |result, i| result | put(get(a, pick(i), 16), i, 16));
                    low | (a & !mask(64))
                }
                X86ImmediateShuffle::HighWords => {
                    let high = (0..4).fold(0, |result, i| {
                        result | put(get(a, 4 + pick(i), 16), 4 + i, 16)
                    });
                    high | (a & mask(64))
                }
                X86ImmediateShuffle::Doubles => (0..2).fold(0, |result, i| {
                    result | put(get(a, ((imm >> i) & 1) as u32, 64), i, 64)
                }),
            }
        }
        X86IntrinsicOp::ShuffleFloat { lane: l } => {
            let (a, b, imm) = (operands[0], operands[1], operands[2]);
            if l == 32 {
                let pick = |i: u32| ((imm >> (2 * i)) & 3) as u32;
                put(get(a, pick(0), 32), 0, 32)
                    | put(get(a, pick(1), 32), 1, 32)
                    | put(get(b, pick(2), 32), 2, 32)
                    | put(get(b, pick(3), 32), 3, 32)
            } else {
                put(get(a, (imm & 1) as u32, 64), 0, 64)
                    | put(get(b, ((imm >> 1) & 1) as u32, 64), 1, 64)
            }
        }
        X86IntrinsicOp::AlignRight => {
            let (a, b, imm) = (operands[0], operands[1], operands[2]);
            let shift = imm * 8;
            if shift >= 256 {
                0
            } else if shift >= 128 {
                a >> (shift - 128)
            } else if shift == 0 {
                b
            } else {
                (b >> shift) | (a << (128 - shift))
            }
        }
        X86IntrinsicOp::Blend { lane: l, .. } => {
            let (a, b, imm) = (operands[0], operands[1], operands[2]);
            let l = lane(l);
            (0..128 / l).fold(0, |result, i| {
                let source = if (imm >> i) & 1 != 0 { b } else { a };
                result | put(get(source, i, l), i, l)
            })
        }
        X86IntrinsicOp::BlendVariable { lane: l, .. } => {
            let (a, b, selector) = (operands[0], operands[1], operands[2]);
            let l = lane(l);
            (0..128 / l).fold(0, |result, i| {
                let source = if get(selector, i, l) >> (l - 1) != 0 {
                    b
                } else {
                    a
                };
                result | put(get(source, i, l), i, l)
            })
        }
        X86IntrinsicOp::Insert { lane: l } => {
            let l = lane(l);
            let index = (operands[2] as u32) & (128 / l - 1);
            (operands[0] & !put(mask(l), index, l)) | put(operands[1], index, l)
        }
        X86IntrinsicOp::InsertFloat => {
            let (a, b, imm) = (operands[0], operands[1], operands[2] as u32);
            let value = get(b, (imm >> 6) & 3, 32);
            let destination = (imm >> 4) & 3;
            let inserted = (a & !put(mask(32), destination, 32)) | put(value, destination, 32);
            (0..4).fold(inserted, |result, i| {
                if (imm >> i) & 1 != 0 {
                    result & !put(mask(32), i, 32)
                } else {
                    result
                }
            })
        }
        X86IntrinsicOp::Duplicate { odd } => {
            let base = u32::from(odd);
            let a = operands[0];
            put(get(a, base, 32), 0, 32)
                | put(get(a, base, 32), 1, 32)
                | put(get(a, 2 + base, 32), 2, 32)
                | put(get(a, 2 + base, 32), 3, 32)
        }
        X86IntrinsicOp::CarrylessMultiply => {
            let imm = operands[2];
            let left = get(operands[0], (imm & 1) as u32, 64);
            let right = get(operands[1], ((imm >> 4) & 1) as u32, 64);
            (0..64).fold(0, |result, i| {
                if (right >> i) & 1 != 0 {
                    result ^ (left << i)
                } else {
                    result
                }
            })
        }
        X86IntrinsicOp::Crc32 { data_bits } => {
            let mut crc = operands[0] as u32;
            let data = operands[1];
            let bytes = u32::from(data_bits) / 8;
            for byte in 0..bytes {
                crc ^= ((data >> (byte * 8)) & 0xff) as u32;
                for _ in 0..8 {
                    let low = crc & 1;
                    crc >>= 1;
                    if low != 0 {
                        crc ^= 0x82f6_3b78;
                    }
                }
            }
            u128::from(crc)
        }
        X86IntrinsicOp::MaskLoad { lane: l } => {
            let l = lane(l);
            let sign = 1u128 << (l - 1);
            zip_lanes(operands[0], operands[1], l, |m, v| {
                if m & sign != 0 { v } else { 0 }
            })
        }
        X86IntrinsicOp::MaskStore { lane: l } => {
            let l = lane(l);
            let sign = 1u128 << (l - 1);
            let (old_mem, m, src) = (operands[0], operands[1], operands[2]);
            (0..128 / l).fold(0, |result, i| {
                let val = if get(m, i, l) & sign != 0 {
                    get(src, i, l)
                } else {
                    get(old_mem, i, l)
                };
                result | put(val, i, l)
            })
        }
        X86IntrinsicOp::Compress {
            lane: l,
            quarters,
            quarter,
            zeroing,
        } => {
            let l = lane(l);
            let per_q = 128 / l;
            let mask_bits = operands[0] as u64;
            let (old_dst, src_start) = if zeroing {
                (0u128, 1usize)
            } else {
                (operands[1], 2usize)
            };
            let mut packed = [0u128; 16];
            let mut count = 0usize;
            for q in 0..usize::from(quarters) {
                let src = operands[src_start + q];
                for i in 0..per_q {
                    let bit = q * (per_q as usize) + (i as usize);
                    if (mask_bits >> bit) & 1 != 0 {
                        packed[count] = get(src, i, l);
                        count += 1;
                    }
                }
            }
            let out_base = usize::from(quarter) * (per_q as usize);
            (0..per_q).fold(0, |result, i| {
                let idx = out_base + (i as usize);
                let val = if idx < count {
                    packed[idx]
                } else if zeroing {
                    0
                } else {
                    get(old_dst, i, l)
                };
                result | put(val, i, l)
            })
        }
        X86IntrinsicOp::OpmaskBlend { lane: l, zeroing } => {
            let l = lane(l);
            let mask_bits = operands[0] as u64;
            let (fallback, src) = if zeroing {
                (0u128, operands[1])
            } else {
                (operands[1], operands[2])
            };
            (0..128 / l).fold(0, |result, i| {
                let val = if (mask_bits >> i) & 1 != 0 {
                    get(src, i, l)
                } else if zeroing {
                    0
                } else {
                    get(fallback, i, l)
                };
                result | put(val, i, l)
            })
        }
        X86IntrinsicOp::X87Load80 => {
            let lo = (operands[0] & u128::from(u64::MAX)) as u64;
            let hi = ((operands[0] >> 64) & 0xffff) as u16;
            u128::from(f80_to_f64_bits(lo, hi))
        }
        X86IntrinsicOp::X87Store80 => {
            let (lo, hi) = f64_to_f80_parts(operands[0] as u64);
            u128::from(lo) | (u128::from(hi) << 64)
        }
        X86IntrinsicOp::X87FromF32 => {
            u128::from(f64::from(f32::from_bits(operands[0] as u32)).to_bits())
        }
        X86IntrinsicOp::X87ToF32 => {
            u128::from((f64::from_bits(operands[0] as u64) as f32).to_bits())
        }
        X86IntrinsicOp::X87FromInt => u128::from((operands[0] as i64 as f64).to_bits()),
        X86IntrinsicOp::X87ToInt { truncate, bits } => {
            let v = f64::from_bits(operands[0] as u64);
            let rounded = if truncate {
                v.trunc()
            } else {
                match (operands[1] >> 10) & 3 {
                    1 => v.floor(),
                    2 => v.ceil(),
                    3 => v.trunc(),
                    _ => v.round_ties_even(),
                }
            };
            let (min, max_excl, width_mask) = match bits {
                16 => (i16::MIN as f64, 32_768.0_f64, 0xffff_u128),
                32 => (i32::MIN as f64, 2_147_483_648.0_f64, 0xffff_ffff_u128),
                _ => (
                    i64::MIN as f64,
                    9_223_372_036_854_775_808.0_f64,
                    u128::from(u64::MAX),
                ),
            };
            if !rounded.is_finite() || rounded < min || rounded >= max_excl {
                1_u128 << (u32::from(bits) - 1)
            } else {
                u128::from((rounded as i64) as u64) & width_mask
            }
        }
        X86IntrinsicOp::X87Arith { arith } => {
            let a = f64::from_bits(operands[0] as u64);
            let r = match arith {
                X87ArithOp::Add => a + f64::from_bits(operands[1] as u64),
                X87ArithOp::Subtract => a - f64::from_bits(operands[1] as u64),
                X87ArithOp::Multiply => a * f64::from_bits(operands[1] as u64),
                X87ArithOp::Divide => a / f64::from_bits(operands[1] as u64),
                X87ArithOp::SquareRoot => a.sqrt(),
            };
            u128::from(r.to_bits())
        }
        X86IntrinsicOp::Permute4x64 { high, .. } => {
            let (low, upper, imm) = (operands[0], operands[1], operands[2]);
            let quad = |i: u128| {
                let i = (i & 3) as u32;
                if i < 2 {
                    get(low, i, 64)
                } else {
                    get(upper, i - 2, 64)
                }
            };
            let first = if high { 2 } else { 0 };
            put(quad(imm >> (2 * first)), 0, 64) | put(quad(imm >> (2 * first + 2)), 1, 64)
        }
        X86IntrinsicOp::PermuteVar8x32 { .. } => {
            let (indices, low, upper) = (operands[0], operands[1], operands[2]);
            (0..4).fold(0, |result, i| {
                let index = (get(indices, i, 32) & 7) as u32;
                let value = if index < 4 {
                    get(low, index, 32)
                } else {
                    get(upper, index - 4, 32)
                };
                result | put(value, i, 32)
            })
        }
        X86IntrinsicOp::Float {
            arith,
            lane: l,
            scalar,
            status,
        } => {
            return if status {
                float_status(arith, l, scalar, operands)
            } else {
                float_lanes(arith, l, scalar, operands)
            };
        }
        X86IntrinsicOp::FloatCompare {
            predicate,
            lane: l,
            scalar,
            status,
        } => {
            return if status {
                compare_status(predicate, l, scalar, operands)
            } else {
                compare_lanes(predicate, l, scalar, operands)
            };
        }
        X86IntrinsicOp::FusedMultiply {
            negate,
            subtract,
            lane: l,
            scalar,
            status,
        } => {
            return if status {
                None
            } else {
                fused_lanes(negate, subtract, l, scalar, operands)
            };
        }
        X86IntrinsicOp::ScalarConvert { kind, status } => {
            if status || !default_control(operands[0]) {
                return None;
            }
            let upper = operands[1];
            let src = operands[2];
            let (low, lane_bits) = match kind {
                X86ScalarConvertKind::I32ToF32 => (u128::from(((src as i32) as f32).to_bits()), 32),
                X86ScalarConvertKind::I64ToF32 => (u128::from(((src as i64) as f32).to_bits()), 32),
                X86ScalarConvertKind::I32ToF64 => (u128::from(((src as i32) as f64).to_bits()), 64),
                X86ScalarConvertKind::I64ToF64 => (u128::from(((src as i64) as f64).to_bits()), 64),
                X86ScalarConvertKind::F32ToF64 => {
                    let f = f32::from_bits(src as u32);
                    if f.is_subnormal() || f.is_nan() {
                        return None;
                    }
                    (u128::from((f as f64).to_bits()), 64)
                }
                X86ScalarConvertKind::F64ToF32 => {
                    let d = f64::from_bits(src as u64);
                    if d.is_subnormal() || d.is_nan() {
                        return None;
                    }
                    (u128::from((d as f32).to_bits()), 32)
                }
            };
            (upper & !mask(lane_bits)) | low
        }
    })
}

fn map_lanes(value: u128, lane: u32, f: impl Fn(u128) -> u128) -> u128 {
    (0..128 / lane).fold(0, |result, i| result | put(f(get(value, i, lane)), i, lane))
}

fn zip_lanes(a: u128, b: u128, lane: u32, f: impl Fn(u128, u128) -> u128) -> u128 {
    (0..128 / lane).fold(0, |result, i| {
        result | put(f(get(a, i, lane), get(b, i, lane)), i, lane)
    })
}

fn shift_lanes(value: u128, lane: u32, shift: X86Shift, count: impl Fn(u32) -> u128) -> u128 {
    (0..128 / lane).fold(0, |result, i| {
        let x = get(value, i, lane);
        let n = count(i);
        let shifted = match shift {
            X86Shift::Left if n < u128::from(lane) => x << n,
            X86Shift::RightLogical if n < u128::from(lane) => x >> n,
            X86Shift::Left | X86Shift::RightLogical => 0,
            X86Shift::RightArithmetic => {
                let n = n.min(u128::from(lane - 1)) as u32;
                (signed(x, lane) >> n) as u128
            }
        };
        result | put(shifted, i, lane)
    })
}

fn integer_lanes(op: X86LaneOp, lane: u32, a: u128, b: u128) -> u128 {
    use X86LaneOp::*;
    let s = |x: u128| signed(x, lane);
    let clamp_signed = |value: i128| -> u128 {
        let limit = 1i128 << (lane - 1);
        (value.clamp(-limit, limit - 1) as u128) & mask(lane)
    };
    let all = |condition: bool| if condition { mask(lane) } else { 0 };
    match op {
        Add => zip_lanes(a, b, lane, |x, y| x.wrapping_add(y)),
        Subtract => zip_lanes(a, b, lane, |x, y| x.wrapping_sub(y)),
        AddSaturate => zip_lanes(a, b, lane, |x, y| clamp_signed(s(x) + s(y))),
        SubtractSaturate => zip_lanes(a, b, lane, |x, y| clamp_signed(s(x) - s(y))),
        AddSaturateUnsigned => zip_lanes(a, b, lane, |x, y| (x + y).min(mask(lane))),
        SubtractSaturateUnsigned => zip_lanes(a, b, lane, |x, y| x.saturating_sub(y)),
        CompareEqual => zip_lanes(a, b, lane, |x, y| all(x == y)),
        CompareGreater => zip_lanes(a, b, lane, |x, y| all(s(x) > s(y))),
        Minimum => zip_lanes(a, b, lane, |x, y| if s(x) < s(y) { x } else { y }),
        Maximum => zip_lanes(a, b, lane, |x, y| if s(x) > s(y) { x } else { y }),
        MinimumUnsigned => zip_lanes(a, b, lane, u128::min),
        MaximumUnsigned => zip_lanes(a, b, lane, u128::max),
        AverageUnsigned => zip_lanes(a, b, lane, |x, y| (x + y + 1) >> 1),
        MultiplyLow => zip_lanes(a, b, lane, |x, y| x.wrapping_mul(y)),
        MultiplyHigh => zip_lanes(a, b, lane, |x, y| ((s(x) * s(y)) >> lane) as u128),
        MultiplyHighUnsigned => zip_lanes(a, b, lane, |x, y| (x * y) >> lane),
        MultiplyHighRound => zip_lanes(a, b, lane, |x, y| {
            ((((s(x) * s(y)) >> 14) + 1) >> 1) as u128
        }),
        MultiplyEven | MultiplyEvenUnsigned => (0..2).fold(0, |result, i| {
            let (x, y) = (get(a, 2 * i, 32), get(b, 2 * i, 32));
            let product = if op == MultiplyEven {
                (signed(x, 32) * signed(y, 32)) as u128
            } else {
                x * y
            };
            result | put(product, i, 64)
        }),
        MultiplyAdd => (0..4).fold(0, |result, i| {
            let term = |k: u32| signed(get(a, k, 16), 16) * signed(get(b, k, 16), 16);
            result | put((term(2 * i) + term(2 * i + 1)) as u128, i, 32)
        }),
        MultiplyAddUnsignedSigned => (0..8).fold(0, |result, i| {
            let term = |k: u32| get(a, k, 8) as i128 * signed(get(b, k, 8), 8);
            let sum = (term(2 * i) + term(2 * i + 1)).clamp(-0x8000, 0x7fff);
            result | put(sum as u128, i, 16)
        }),
        SumAbsoluteDifferences => (0..2).fold(0, |result, half| {
            let sum: u128 = (0..8)
                .map(|k| {
                    let (x, y) = (get(a, 8 * half + k, 8), get(b, 8 * half + k, 8));
                    x.abs_diff(y)
                })
                .sum();
            result | put(sum, half, 64)
        }),
        Sign => zip_lanes(a, b, lane, |x, y| match s(y).signum() {
            -1 => x.wrapping_neg() & mask(lane),
            0 => 0,
            _ => x,
        }),
        HorizontalAdd | HorizontalSubtract => {
            let count = 128 / lane;
            let pair = |source: u128, k: u32| {
                let (x, y) = (get(source, 2 * k, lane), get(source, 2 * k + 1, lane));
                if op == HorizontalAdd {
                    x.wrapping_add(y)
                } else {
                    x.wrapping_sub(y)
                }
            };
            (0..count / 2).fold(0, |result, k| {
                result | put(pair(a, k), k, lane) | put(pair(b, k), count / 2 + k, lane)
            })
        }
    }
}

/// One floating-point lane width, as the SDM describes its values.
trait Lane: Copy + PartialOrd + std::ops::Neg<Output = Self> {
    const BITS: u32;
    const INDEFINITE: u128;
    fn from_raw(raw: u128) -> Self;
    fn raw(self) -> u128;
    fn is_nan(self) -> bool;
    fn is_signaling(self) -> bool;
    fn is_subnormal(self) -> bool;
    fn is_infinite(self) -> bool;
    fn quiet(self) -> u128;
    fn arith(self, op: X86FloatArith, other: Self) -> Self;
    fn sqrt(self) -> Self;
    fn round(self, mode: u128) -> Self;
    fn mul_add(self, b: Self, c: Self) -> Self;
    fn zero(self) -> bool;
    /// Whether `self op other` rounded to `result` lost bits, when the
    /// operation neither overflowed nor gave a tiny result.
    fn inexact(self, op: X86FloatArith, other: Self, result: Self) -> bool;
    fn tiny(self) -> bool;
}

macro_rules! lane_impl {
    ($float:ty, $bits:expr, $indefinite:expr, $quiet:expr, $wide:ty) => {
        impl Lane for $float {
            const BITS: u32 = $bits;
            const INDEFINITE: u128 = $indefinite;
            fn from_raw(raw: u128) -> Self {
                <$float>::from_bits(raw as _)
            }
            fn raw(self) -> u128 {
                u128::from(self.to_bits())
            }
            fn is_nan(self) -> bool {
                <$float>::is_nan(self)
            }
            fn is_signaling(self) -> bool {
                self.is_nan() && self.raw() & $quiet == 0
            }
            fn is_subnormal(self) -> bool {
                <$float>::is_subnormal(self)
            }
            fn is_infinite(self) -> bool {
                <$float>::is_infinite(self)
            }
            fn quiet(self) -> u128 {
                self.raw() | $quiet
            }
            fn arith(self, op: X86FloatArith, other: Self) -> Self {
                match op {
                    X86FloatArith::Subtract => self - other,
                    X86FloatArith::Multiply => self * other,
                    X86FloatArith::Divide => self / other,
                    _ => self + other,
                }
            }
            fn sqrt(self) -> Self {
                <$float>::sqrt(self)
            }
            fn round(self, mode: u128) -> Self {
                match mode & 3 {
                    0 => <$float>::round_ties_even(self),
                    1 => <$float>::floor(self),
                    2 => <$float>::ceil(self),
                    _ => <$float>::trunc(self),
                }
            }
            fn mul_add(self, b: Self, c: Self) -> Self {
                <$float>::mul_add(self, b, c)
            }
            fn zero(self) -> bool {
                self == 0.0
            }
            fn inexact(self, op: X86FloatArith, other: Self, result: Self) -> bool {
                match op {
                    // Two-sum: the rounding error of an addition is exact.
                    X86FloatArith::Add | X86FloatArith::Subtract => {
                        let other = if op == X86FloatArith::Subtract {
                            -other
                        } else {
                            other
                        };
                        let virtual_other = result - self;
                        let error = (self - (result - virtual_other)) + (other - virtual_other);
                        error != 0.0
                    }
                    X86FloatArith::Multiply => {
                        <$wide>::mul_add(self as $wide, other as $wide, -(result as $wide)) != 0.0
                            || <$float>::mul_add(self, other, -result) != 0.0
                    }
                    X86FloatArith::Divide => <$float>::mul_add(-result, other, self) != 0.0,
                    _ => <$float>::mul_add(result, result, -self) != 0.0,
                }
            }
            fn tiny(self) -> bool {
                self.abs() < <$float>::MIN_POSITIVE
            }
        }
    };
}

lane_impl!(f32, 32, 0xffc0_0000, 0x0040_0000, f64);
lane_impl!(f64, 64, 0xfff8_0000_0000_0000, 0x0008_0000_0000_0000, f64);

/// The rounding mode, DAZ and FTZ fields the IR determines: nearest and
/// both off, MXCSR's reset state.
fn default_control(mxcsr: u128) -> bool {
    mxcsr & 0xe040 == 0
}

fn float_lanes(arith: X86FloatArith, lane: u8, scalar: bool, operands: &[u128]) -> Option<u128> {
    if lane == 32 {
        float_lanes_of::<f32>(arith, scalar, operands)
    } else {
        float_lanes_of::<f64>(arith, scalar, operands)
    }
}

/// The x86 result of a two-operand operation on one lane: the first NaN
/// operand made quiet, the real indefinite for an invalid operation.
fn binary_lane<F: Lane>(op: X86FloatArith, a: F, b: F) -> u128 {
    match op {
        X86FloatArith::Minimum => return if a < b { a.raw() } else { b.raw() },
        X86FloatArith::Maximum => return if a > b { a.raw() } else { b.raw() },
        _ => {}
    }
    if a.is_nan() {
        return a.quiet();
    }
    if b.is_nan() {
        return b.quiet();
    }
    let result = a.arith(op, b);
    if result.is_nan() {
        F::INDEFINITE
    } else {
        result.raw()
    }
}

fn unary_lane<F: Lane>(op: X86FloatArith, x: F, imm: u128, mxcsr: u128) -> Option<u128> {
    if x.is_nan() {
        return Some(x.quiet());
    }
    Some(match op {
        X86FloatArith::SquareRoot => {
            let result = x.sqrt();
            if result.is_nan() {
                F::INDEFINITE
            } else {
                result.raw()
            }
        }
        X86FloatArith::Round => {
            let mode = if imm & 4 != 0 { mxcsr >> 13 } else { imm };
            x.round(mode).raw()
        }
        _ => return None,
    })
}

fn float_lanes_of<F: Lane>(arith: X86FloatArith, scalar: bool, operands: &[u128]) -> Option<u128> {
    let bits = F::BITS;
    let mxcsr = operands[0];
    let round = arith == X86FloatArith::Round;
    // Round's mode may come from MXCSR (imm8 bit 2); every other operation
    // rounds by MXCSR.
    let imm = if round {
        operands[operands.len() - 1]
    } else {
        0
    };
    if !default_control(mxcsr) && !(round && imm & 4 == 0 && mxcsr & 0x8040 == 0) {
        return None;
    }
    let count = 128 / bits;
    let lane = |value: u128, i: u32| F::from_raw(get(value, i, bits));
    if arith.unary() {
        let (upper, source) = if scalar {
            (operands[1], operands[2])
        } else {
            (0, operands[1])
        };
        if scalar {
            let low = unary_lane(arith, lane(source, 0), imm, mxcsr)?;
            return Some((upper & !mask(bits)) | low);
        }
        return (0..count).try_fold(0, |result, i| {
            Some(result | put(unary_lane(arith, lane(source, i), imm, mxcsr)?, i, bits))
        });
    }
    let (a, b) = (operands[1], operands[2]);
    if scalar {
        return Some((a & !mask(bits)) | binary_lane(arith, lane(a, 0), lane(b, 0)));
    }
    Some(match arith {
        X86FloatArith::AddSubtract => (0..count).fold(0, |result, i| {
            let op = if i % 2 == 0 {
                X86FloatArith::Subtract
            } else {
                X86FloatArith::Add
            };
            result | put(binary_lane(op, lane(a, i), lane(b, i)), i, bits)
        }),
        X86FloatArith::HorizontalAdd | X86FloatArith::HorizontalSubtract => {
            let op = if arith == X86FloatArith::HorizontalAdd {
                X86FloatArith::Add
            } else {
                X86FloatArith::Subtract
            };
            (0..count / 2).fold(0, |result, k| {
                let from_a = binary_lane(op, lane(a, 2 * k), lane(a, 2 * k + 1));
                let from_b = binary_lane(op, lane(b, 2 * k), lane(b, 2 * k + 1));
                result | put(from_a, k, bits) | put(from_b, count / 2 + k, bits)
            })
        }
        _ => (0..count).fold(0, |result, i| {
            result | put(binary_lane(arith, lane(a, i), lane(b, i)), i, bits)
        }),
    })
}

/// The MXCSR exception flags (IE, DE, ZE, OE, UE, PE: bits 0 to 5) one
/// lane of a two-operand operation raises, where this module computes them
/// exactly: no denormal operand and no tiny result.
fn binary_flags<F: Lane>(op: X86FloatArith, a: F, b: F) -> Option<u128> {
    const INVALID: u128 = 1;
    const DIVIDE: u128 = 4;
    const OVERFLOW: u128 = 8;
    const PRECISION: u128 = 32;
    if a.is_subnormal() || b.is_subnormal() {
        return None;
    }
    if matches!(op, X86FloatArith::Minimum | X86FloatArith::Maximum) {
        return Some(if a.is_nan() || b.is_nan() { INVALID } else { 0 });
    }
    if a.is_nan() || b.is_nan() {
        return Some(if a.is_signaling() || b.is_signaling() {
            INVALID
        } else {
            0
        });
    }
    if op == X86FloatArith::Divide && b.zero() && !a.zero() && !a.is_infinite() {
        return Some(DIVIDE);
    }
    let result = a.arith(op, b);
    if result.is_nan() {
        return Some(INVALID);
    }
    if result.is_infinite() {
        let finite = !a.is_infinite() && !b.is_infinite();
        return Some(if finite { OVERFLOW | PRECISION } else { 0 });
    }
    if a.is_infinite() || b.is_infinite() {
        return Some(0);
    }
    if result.tiny() && !(result.zero() && (a.zero() || (b.zero() && op != X86FloatArith::Divide)))
    {
        return None;
    }
    Some(if a.inexact(op, b, result) {
        PRECISION
    } else {
        0
    })
}

fn unary_flags<F: Lane>(op: X86FloatArith, x: F, imm: u128, mxcsr: u128) -> Option<u128> {
    const INVALID: u128 = 1;
    const PRECISION: u128 = 32;
    if x.is_subnormal() {
        return None;
    }
    if x.is_nan() {
        return Some(if x.is_signaling() { INVALID } else { 0 });
    }
    match op {
        X86FloatArith::Reciprocal | X86FloatArith::ReciprocalSquareRoot => Some(0),
        X86FloatArith::SquareRoot => {
            let result = x.sqrt();
            if result.is_nan() {
                Some(INVALID)
            } else if x.is_infinite() || x.zero() {
                Some(0)
            } else {
                Some(if x.inexact(op, x, result) {
                    PRECISION
                } else {
                    0
                })
            }
        }
        X86FloatArith::Round => {
            // imm8 bit 3 suppresses the precision exception; bit 2 selects
            // MXCSR's rounding mode instead of imm8[1:0].
            let mode = if imm & 4 != 0 { mxcsr >> 13 } else { imm };
            let changed = x.round(mode).raw() != x.raw();
            Some(if changed && imm & 8 == 0 {
                PRECISION
            } else {
                0
            })
        }
        _ => None,
    }
}

fn float_status(arith: X86FloatArith, lane: u8, scalar: bool, operands: &[u128]) -> Option<u128> {
    let (status, rest) = operands.split_first()?;
    let flags = if lane == 32 {
        status_of::<f32>(arith, scalar, rest)?
    } else {
        status_of::<f64>(arith, scalar, rest)?
    };
    Some(*status | flags)
}

fn status_of<F: Lane>(arith: X86FloatArith, scalar: bool, operands: &[u128]) -> Option<u128> {
    let bits = F::BITS;
    let mxcsr = operands[0];
    let round = arith == X86FloatArith::Round;
    let imm = if round {
        operands[operands.len() - 1]
    } else {
        0
    };
    if !default_control(mxcsr) && !(round && imm & 4 == 0 && mxcsr & 0x8040 == 0) {
        return None;
    }
    let count = if scalar { 1 } else { 128 / bits };
    let lane = |value: u128, i: u32| F::from_raw(get(value, i, bits));
    if arith.unary() {
        let source = operands[if scalar { 2 } else { 1 }];
        return (0..count).try_fold(0, |flags, i| {
            Some(flags | unary_flags(arith, lane(source, i), imm, mxcsr)?)
        });
    }
    let (a, b) = (operands[1], operands[2]);
    match arith {
        X86FloatArith::AddSubtract => (0..count).try_fold(0, |flags, i| {
            let op = if i % 2 == 0 {
                X86FloatArith::Subtract
            } else {
                X86FloatArith::Add
            };
            Some(flags | binary_flags(op, lane(a, i), lane(b, i))?)
        }),
        X86FloatArith::HorizontalAdd | X86FloatArith::HorizontalSubtract => {
            let op = if arith == X86FloatArith::HorizontalAdd {
                X86FloatArith::Add
            } else {
                X86FloatArith::Subtract
            };
            (0..count / 2).try_fold(0, |flags, k| {
                let from_a = binary_flags(op, lane(a, 2 * k), lane(a, 2 * k + 1))?;
                let from_b = binary_flags(op, lane(b, 2 * k), lane(b, 2 * k + 1))?;
                Some(flags | from_a | from_b)
            })
        }
        _ => (0..count).try_fold(0, |flags, i| {
            Some(flags | binary_flags(arith, lane(a, i), lane(b, i))?)
        }),
    }
}

/// Whether a compare predicate holds for one pair of lanes.
fn predicate_holds<F: Lane>(predicate: u8, a: F, b: F) -> bool {
    let unordered = a.is_nan() || b.is_nan();
    match predicate & 15 {
        0 => !unordered && a == b,
        1 => !unordered && a < b,
        2 => !unordered && a <= b,
        3 => unordered,
        4 => unordered || a != b,
        5 => unordered || a >= b,
        6 => unordered || a > b,
        7 => !unordered,
        8 => unordered || a == b,
        9 => unordered || a < b,
        10 => unordered || a <= b,
        11 => false,
        12 => !unordered && a != b,
        13 => !unordered && a >= b,
        14 => !unordered && a > b,
        _ => true,
    }
}

/// Whether a predicate raises the invalid exception for a quiet NaN.
fn signaling(predicate: u8) -> bool {
    matches!(predicate & 15, 1 | 2 | 5 | 6 | 9 | 10 | 13 | 14) != (predicate >= 16)
}

fn compare_lanes(predicate: u8, lane: u8, scalar: bool, operands: &[u128]) -> Option<u128> {
    if !default_control(operands[0]) {
        return None;
    }
    let (a, b) = (operands[1], operands[2]);
    let bits = u32::from(lane);
    let count = if scalar { 1 } else { 128 / bits };
    let result = (0..count).fold(0, |result, i| {
        let holds = if lane == 32 {
            predicate_holds(
                predicate,
                f32::from_raw(get(a, i, 32)),
                f32::from_raw(get(b, i, 32)),
            )
        } else {
            predicate_holds(
                predicate,
                f64::from_raw(get(a, i, 64)),
                f64::from_raw(get(b, i, 64)),
            )
        };
        result | if holds { put(mask(bits), i, bits) } else { 0 }
    });
    Some(if scalar {
        (a & !mask(bits)) | result
    } else {
        result
    })
}

fn compare_status(predicate: u8, lane: u8, scalar: bool, operands: &[u128]) -> Option<u128> {
    let (status, rest) = operands.split_first()?;
    if !default_control(rest[0]) {
        return None;
    }
    let bits = u32::from(lane);
    let count = if scalar { 1 } else { 128 / bits };
    let (a, b) = (rest[1], rest[2]);
    let mut flags = 0;
    for i in 0..count {
        let (subnormal, nan, signaling_nan) = if lane == 32 {
            let (x, y) = (f32::from_raw(get(a, i, 32)), f32::from_raw(get(b, i, 32)));
            (
                x.is_subnormal() || y.is_subnormal(),
                x.is_nan() || y.is_nan(),
                x.is_signaling() || y.is_signaling(),
            )
        } else {
            let (x, y) = (f64::from_raw(get(a, i, 64)), f64::from_raw(get(b, i, 64)));
            (
                x.is_subnormal() || y.is_subnormal(),
                x.is_nan() || y.is_nan(),
                x.is_signaling() || y.is_signaling(),
            )
        };
        if subnormal {
            return None;
        }
        if signaling_nan || (nan && signaling(predicate)) {
            flags |= 1;
        }
    }
    Some(*status | flags)
}

fn fused_lanes(
    negate: bool,
    subtract: bool,
    lane: u8,
    scalar: bool,
    operands: &[u128],
) -> Option<u128> {
    fn of<F: Lane>(negate: bool, subtract: bool, a: F, b: F, c: F) -> Option<u128> {
        // The SDM orders NaN operands by the instruction's own operand
        // order (132, 213, 231), which the IR does not keep.
        if a.is_nan() || b.is_nan() || c.is_nan() {
            return None;
        }
        let a = if negate { -a } else { a };
        let c = if subtract { -c } else { c };
        let result = a.mul_add(b, c);
        Some(if result.is_nan() {
            F::INDEFINITE
        } else {
            result.raw()
        })
    }
    if !default_control(operands[0]) {
        return None;
    }
    let (a, b, c) = (operands[1], operands[2], operands[3]);
    let bits = u32::from(lane);
    let count = if scalar { 1 } else { 128 / bits };
    let result = (0..count).try_fold(0, |result, i| {
        let value = if lane == 32 {
            of(
                negate,
                subtract,
                f32::from_raw(get(a, i, 32)),
                f32::from_raw(get(b, i, 32)),
                f32::from_raw(get(c, i, 32)),
            )?
        } else {
            of(
                negate,
                subtract,
                f64::from_raw(get(a, i, 64)),
                f64::from_raw(get(b, i, 64)),
                f64::from_raw(get(c, i, 64)),
            )?
        };
        Some(result | put(value, i, bits))
    })?;
    Some(if scalar {
        (a & !mask(bits)) | result
    } else {
        result
    })
}

/// Evaluate SSE4.2 PCMPISTRI / VPCMPISTRI per Intel SDM Vol. 2.
/// Returns `(ecx, cf, zf, sf, of)`.
pub(crate) fn evaluate_pcmpistri(
    left: u128,
    right: u128,
    imm8: u8,
) -> (u32, bool, bool, bool, bool) {
    let words = imm8 & 1 != 0;
    let is_signed = imm8 & 2 != 0;
    let agg = (imm8 >> 2) & 3;
    let polarity = (imm8 >> 4) & 3;
    let msb_index = imm8 & 0x40 != 0;
    let count: u32 = if words { 8 } else { 16 };
    let lane_bits: u32 = if words { 16 } else { 8 };
    let lane_val = |v: u128, i: u32| -> u16 { get(v, i, lane_bits) as u16 };
    let lane_signed = |v: u128, i: u32| -> i32 {
        let raw = lane_val(v, i);
        if words {
            i32::from(raw as i16)
        } else {
            i32::from(raw as u8 as i8)
        }
    };
    let len_of = |v: u128| -> u32 { (0..count).find(|&i| lane_val(v, i) == 0).unwrap_or(count) };
    let len_a = len_of(left);
    let len_b = len_of(right);

    let mut res1: u32 = 0;
    match agg {
        // Equal any
        0 => {
            for j in 0..len_b {
                let b = lane_val(right, j);
                if (0..len_a).any(|i| lane_val(left, i) == b) {
                    res1 |= 1u32 << j;
                }
            }
        }
        // Ranges (pairs (a[2k], a[2k+1]))
        1 => {
            for j in 0..len_b {
                let mut hit = false;
                let mut i = 0;
                while i + 1 < len_a {
                    if is_signed {
                        let b = lane_signed(right, j);
                        if b >= lane_signed(left, i) && b <= lane_signed(left, i + 1) {
                            hit = true;
                            break;
                        }
                    } else {
                        let b = lane_val(right, j);
                        if b >= lane_val(left, i) && b <= lane_val(left, i + 1) {
                            hit = true;
                            break;
                        }
                    }
                    i += 2;
                }
                if hit {
                    res1 |= 1u32 << j;
                }
            }
        }
        // Equal each
        2 => {
            for j in 0..count {
                let matched = if j < len_a && j < len_b {
                    lane_val(left, j) == lane_val(right, j)
                } else {
                    j >= len_a && j >= len_b
                };
                if matched {
                    res1 |= 1u32 << j;
                }
            }
        }
        // Equal ordered (substring search)
        _ => {
            for j in 0..count {
                let mut matched = true;
                for k in 0..(count - j) {
                    if k >= len_a {
                        break;
                    }
                    if j + k >= len_b || lane_val(left, k) != lane_val(right, j + k) {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    res1 |= 1u32 << j;
                }
            }
        }
    }

    let full_mask = (1u32 << count) - 1;
    let res2 = match polarity {
        1 => (!res1) & full_mask,
        3 => {
            let valid_b = if len_b == 0 { 0 } else { (1u32 << len_b) - 1 };
            (res1 & !valid_b) | ((!res1) & valid_b)
        }
        _ => res1 & full_mask,
    };
    let ecx = if res2 == 0 {
        count
    } else if msb_index {
        31 - res2.leading_zeros()
    } else {
        res2.trailing_zeros()
    };
    let cf = res2 != 0;
    let zf = len_b < count;
    let sf = len_a < count;
    let of = (res2 & 1) != 0;
    (ecx, cf, zf, sf, of)
}

/// Convert an x87 80-bit extended floating-point value (`significand` bits 0..64,
/// `sign_exp` bits 64..80) to IEEE-754 binary64 bits.
fn f80_to_f64_bits(significand: u64, sign_exp: u16) -> u64 {
    let sign = u64::from(sign_exp >> 15) << 63;
    let exp = i32::from(sign_exp & 0x7fff);
    if exp == 0 {
        return sign;
    }
    if exp == 0x7fff {
        // Pseudo-infinity / unsupported encoding (explicit integer bit 63 == 0)
        // is an invalid NaN on x87, never a real infinity.
        if (significand >> 63) == 0 {
            return sign | (0x7ff_u64 << 52) | (1_u64 << 51);
        }
        let frac = significand & 0x7fff_ffff_ffff_ffff;
        if frac == 0 {
            return sign | (0x7ff_u64 << 52);
        }
        return sign | (0x7ff_u64 << 52) | (1_u64 << 51) | (frac >> 11);
    }
    let mut exp64 = exp - 16383 + 1023;
    if exp64 >= 0x7ff {
        return sign | (0x7ff_u64 << 52);
    }
    if exp64 <= 0 {
        let shift = (12 - exp64) as u32;
        if shift > 64 {
            return sign;
        }
        if shift == 64 {
            let rounded = u64::from(significand > (1_u64 << 63));
            return sign | rounded;
        }
        let mut mant = significand >> shift;
        let half = 1_u64 << (shift - 1);
        let rem = significand & ((1_u64 << shift) - 1);
        if rem > half || (rem == half && (mant & 1) != 0) {
            mant += 1;
        }
        return sign | mant;
    }
    let mut mant = (significand >> 11) & ((1_u64 << 52) - 1);
    let rem = significand & 0x7ff;
    if rem > 0x400 || (rem == 0x400 && (mant & 1) != 0) {
        mant += 1;
        if mant == (1_u64 << 52) {
            mant = 0;
            exp64 += 1;
            if exp64 >= 0x7ff {
                return sign | (0x7ff_u64 << 52);
            }
        }
    }
    sign | ((exp64 as u64) << 52) | mant
}

/// Convert IEEE-754 binary64 bits to x87 80-bit extended `(significand, sign_exp)`.
fn f64_to_f80_parts(bits: u64) -> (u64, u16) {
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1_u64 << 52) - 1);
    if exp == 0 {
        if frac == 0 {
            return (0, sign);
        }
        let lead = frac.leading_zeros() as i32 - 11;
        let norm_frac = frac << (lead as u32);
        let exp80 = (16383 - 1022 - lead) as u16;
        return ((1_u64 << 63) | (norm_frac << 11), sign | exp80);
    }
    if exp == 0x7ff {
        let sig = if frac == 0 {
            1_u64 << 63
        } else {
            (1_u64 << 63) | (1_u64 << 62) | (frac << 11)
        };
        return (sig, sign | 0x7fff);
    }
    let exp80 = (exp - 1023 + 16383) as u16;
    ((1_u64 << 63) | (frac << 11), sign | exp80)
}

#[cfg(test)]
#[path = "x86_intrinsic_tests.rs"]
mod tests;
