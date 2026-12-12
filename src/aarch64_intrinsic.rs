//! Exact A64 operations without a first-class IR value, from IR schema 47:
//! CRC32, the FEAT_CSSC integer operations and Advanced SIMD lane operations
//! (compares, table lookups, extracts, reductions, shifts, permutes,
//! polynomial multiplication). `Value::Aarch64Intrinsic` names one; this
//! module defines what it computes. The emulator and the decompiler's
//! reference evaluator both use [`evaluate`], and the AArch64 replay checks
//! (`benchmarks/replay/aarch64-system`) compare it with real execution.
//!
//! Lane zero is the least significant lane. A vector result is always the
//! full 128-bit register: a 64-bit form clears bits 127:64, as an A64 write
//! of a D-sized vector does.

use serde::{Deserialize, Serialize};

/// A lane condition of the vector compares (CMEQ, CMHI, CMHS, CMGT, CMGE,
/// CMTST and the compares against zero CMLE and CMLT).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64VectorCompare {
    Equal,
    UnsignedHigher,
    UnsignedHigherOrSame,
    SignedGreater,
    SignedGreaterOrEqual,
    SignedLessOrEqual,
    SignedLess,
    Test,
}

/// Across-lane reductions (ADDV, UADDLV, SADDLV, UMAXV, UMINV, SMAXV, SMINV).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64Reduction {
    Add,
    UnsignedAddLong,
    SignedAddLong,
    UnsignedMaximum,
    UnsignedMinimum,
    SignedMaximum,
    SignedMinimum,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Aarch64Permute {
    Zip1,
    Zip2,
    Unzip1,
    Unzip2,
    Transpose1,
    Transpose2,
}

/// One operation. `bits` is the operand register width (32 or 64 for the
/// scalar forms, 64 or 128 for vectors) and `lane` the lane width the
/// arrangement names. Operands are listed with each variant.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Aarch64IntrinsicOp {
    /// CRC32{B,H,W,X} and CRC32C{B,H,W,X}: the accumulator (32 bits) and
    /// the data (`data_bits`); bit-reflected, no inversion. 32-bit result.
    Crc32 {
        castagnoli: bool,
        data_bits: u8,
    },
    /// UMAX, SMAX, UMIN, SMIN (register or immediate): two `bits` operands.
    Maximum {
        signed: bool,
        bits: u8,
    },
    Minimum {
        signed: bool,
        bits: u8,
    },
    /// ABS: two's complement magnitude; the most negative value stays.
    Absolute {
        bits: u8,
    },
    /// CNT (FEAT_CSSC): the number of set bits.
    CountOnes {
        bits: u8,
    },
    /// CTZ: trailing zero bits; zero yields `bits`.
    CountTrailingZeros {
        bits: u8,
    },
    /// Lane compares: left and right (`bits` each); all-ones lanes where
    /// the condition holds.
    VectorCompare {
        condition: Aarch64VectorCompare,
        bits: u8,
        lane: u8,
    },
    /// TBL (`extend` false) or TBX: `registers` table registers (128 bits
    /// each, consecutive), the index vector (`bits`), and for TBX the old
    /// destination (`bits`). An index past the table gives zero (TBL) or
    /// keeps the destination byte (TBX).
    TableLookup {
        registers: u8,
        extend: bool,
        bits: u8,
    },
    /// EXT: bytes `byte` onwards of the concatenation high:low of the two
    /// operands (`bits` each; the first operand is the low one).
    Extract {
        bits: u8,
        byte: u8,
    },
    /// CNT (vector): set bits of each byte lane.
    CountLaneOnes {
        bits: u8,
    },
    /// Across-lane reduction of one operand into the lowest lane of the
    /// result (`lane` wide, or twice that for the long forms).
    Reduce {
        reduction: Aarch64Reduction,
        bits: u8,
        lane: u8,
    },
    /// USHR, SSHR (`accumulate` false, `insert` false), USRA, SSRA
    /// (`accumulate`), SRI (`insert`): the source, and for the accumulating
    /// and inserting forms the old destination. `amount` is 1..=lane.
    ShiftRight {
        signed: bool,
        accumulate: bool,
        insert: bool,
        bits: u8,
        lane: u8,
        amount: u8,
    },
    /// SLI: the source and the old destination; `amount` is 0..lane.
    ShiftLeftInsert {
        bits: u8,
        lane: u8,
        amount: u8,
    },
    /// USHLL, SSHLL, SHLL and their `upper` (2) forms: the 128-bit source;
    /// lanes of `lane` bits from its low or high half, widened and shifted.
    ShiftLeftLong {
        signed: bool,
        upper: bool,
        lane: u8,
        amount: u8,
    },
    /// SHRN and XTN (`amount` 0), and their `upper` forms: the 128-bit
    /// source of lanes twice `lane`, and for an upper form the old
    /// destination whose low half is kept.
    ShiftRightNarrow {
        upper: bool,
        lane: u8,
        amount: u8,
    },
    /// REV16, REV32, REV64 (vector): lanes reversed within each container.
    ReverseLanes {
        bits: u8,
        lane: u8,
        container: u8,
    },
    /// UADDLP, SADDLP, UADALP, SADALP: the source (`bits`) and for the
    /// accumulating forms the old destination; adjacent `lane` pairs summed
    /// into lanes twice as wide.
    PairwiseAddLong {
        signed: bool,
        accumulate: bool,
        bits: u8,
        lane: u8,
    },
    /// UMAXP, SMAXP, UMINP, SMINP: two `bits` operands concatenated and
    /// reduced pairwise into `bits / lane` lanes of width `lane` (8, 16 or 32).
    PairwiseExtreme {
        maximum: bool,
        signed: bool,
        bits: u8,
        lane: u8,
    },
    /// ZIP1/2, UZP1/2, TRN1/2: two `bits` operands.
    Permute {
        permute: Aarch64Permute,
        bits: u8,
        lane: u8,
    },
    /// PMULL (`lane` 8 or 64) and PMULL2 (`upper`): carry-less products of
    /// the low or high halves of two 128-bit operands, into lanes twice
    /// `lane`.
    PolynomialMultiplyLong {
        upper: bool,
        lane: u8,
    },
    /// USHL, SSHL: each lane shifted by the signed low byte of the same
    /// lane of the second operand (negative shifts right).
    ShiftByRegister {
        signed: bool,
        bits: u8,
        lane: u8,
    },
    /// UADDW, SADDW and their `upper` forms: the wide operand (lanes twice
    /// `lane`) and the 128-bit narrow one.
    AddWide {
        signed: bool,
        upper: bool,
        lane: u8,
    },
    /// NEG (vector): two's complement negation of each lane.
    Negate {
        bits: u8,
        lane: u8,
    },
    /// ABS (vector).
    LaneAbsolute {
        bits: u8,
        lane: u8,
    },
    /// EOR3 (FEAT_SHA3): the exclusive or of three 128-bit operands.
    ExclusiveOr3,
    /// BCAX: first ^ (second & !third), 128 bits.
    BitClearExclusiveOr,
    /// RAX1: first ^ (second rotated left by one), per 64-bit lane.
    RotateExclusiveOr,
    /// XAR: (first ^ second) rotated right by `amount`, per 64-bit lane.
    ExclusiveOrRotate {
        amount: u8,
    },
}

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

fn sign_extend(value: u128, bits: u32) -> i128 {
    let shift = 128 - bits;
    ((value << shift) as i128) >> shift
}

fn vector_shape(bits: u8, lane: u8) -> bool {
    matches!(bits, 64 | 128) && matches!(lane, 8 | 16 | 32 | 64) && lane <= bits
}

impl Aarch64IntrinsicOp {
    /// The width of the result.
    pub(crate) fn result_bits(self) -> u16 {
        match self {
            Self::Crc32 { .. } => 32,
            Self::Maximum { bits, .. }
            | Self::Minimum { bits, .. }
            | Self::Absolute { bits }
            | Self::CountOnes { bits }
            | Self::CountTrailingZeros { bits } => u16::from(bits),
            _ => 128,
        }
    }

    /// The widths of the operands, in order.
    pub(crate) fn operand_bits(self) -> Vec<u16> {
        let b = |bits: u8| u16::from(bits);
        match self {
            Self::Crc32 { data_bits, .. } => vec![32, b(data_bits)],
            Self::Maximum { bits, .. } | Self::Minimum { bits, .. } => vec![b(bits), b(bits)],
            Self::Absolute { bits }
            | Self::CountOnes { bits }
            | Self::CountTrailingZeros { bits } => vec![b(bits)],
            Self::VectorCompare { bits, .. }
            | Self::Extract { bits, .. }
            | Self::Permute { bits, .. }
            | Self::ShiftByRegister { bits, .. }
            | Self::PairwiseExtreme { bits, .. } => vec![b(bits), b(bits)],
            Self::TableLookup {
                registers,
                extend,
                bits,
            } => {
                let mut widths = vec![128; usize::from(registers)];
                widths.push(b(bits));
                if extend {
                    widths.push(b(bits));
                }
                widths
            }
            Self::CountLaneOnes { bits }
            | Self::Reduce { bits, .. }
            | Self::ReverseLanes { bits, .. }
            | Self::Negate { bits, .. }
            | Self::LaneAbsolute { bits, .. } => vec![b(bits)],
            Self::ShiftRight {
                accumulate,
                insert,
                bits,
                ..
            } => {
                if accumulate || insert {
                    vec![b(bits), b(bits)]
                } else {
                    vec![b(bits)]
                }
            }
            Self::ShiftLeftInsert { bits, .. } => vec![b(bits), b(bits)],
            Self::ShiftLeftLong { .. } => vec![128],
            Self::ShiftRightNarrow { upper, .. } => {
                if upper {
                    vec![128, 128]
                } else {
                    vec![128]
                }
            }
            Self::PairwiseAddLong {
                accumulate, bits, ..
            } => {
                if accumulate {
                    vec![b(bits), b(bits)]
                } else {
                    vec![b(bits)]
                }
            }
            Self::PolynomialMultiplyLong { .. }
            | Self::AddWide { .. }
            | Self::RotateExclusiveOr
            | Self::ExclusiveOrRotate { .. } => vec![128, 128],
            Self::ExclusiveOr3 | Self::BitClearExclusiveOr => vec![128, 128, 128],
        }
    }

    /// Whether the fields describe an encodable operation.
    pub(crate) fn valid(self) -> bool {
        let scalar = |bits: u8| matches!(bits, 32 | 64);
        match self {
            Self::Crc32 { data_bits, .. } => matches!(data_bits, 8 | 16 | 32 | 64),
            Self::Maximum { bits, .. }
            | Self::Minimum { bits, .. }
            | Self::Absolute { bits }
            | Self::CountOnes { bits }
            | Self::CountTrailingZeros { bits } => scalar(bits),
            Self::VectorCompare { bits, lane, .. } | Self::Permute { bits, lane, .. } => {
                vector_shape(bits, lane) && lane < bits
            }
            Self::ShiftByRegister { bits, lane, .. }
            | Self::Negate { bits, lane }
            | Self::LaneAbsolute { bits, lane } => vector_shape(bits, lane) && lane <= bits,
            Self::TableLookup {
                registers, bits, ..
            } => (1..=4).contains(&registers) && matches!(bits, 64 | 128),
            Self::Extract { bits, byte } => matches!(bits, 64 | 128) && byte < bits / 8,
            Self::CountLaneOnes { bits } => matches!(bits, 64 | 128),
            Self::Reduce {
                reduction,
                bits,
                lane,
            } => {
                let lanes = bits / lane.max(1);
                vector_shape(bits, lane)
                    && lane <= 32
                    && lanes >= 2
                    && !(lanes == 2 && !matches!(reduction, Aarch64Reduction::Add))
                    || (reduction == Aarch64Reduction::Add && bits == 128 && lane == 64)
            }
            Self::ShiftRight {
                bits,
                lane,
                amount,
                accumulate,
                insert,
                ..
            } => {
                vector_shape(bits, lane) && (1..=lane).contains(&amount) && !(accumulate && insert)
            }
            Self::ShiftLeftInsert { bits, lane, amount } => {
                vector_shape(bits, lane) && amount < lane
            }
            Self::ShiftLeftLong { lane, amount, .. } => {
                matches!(lane, 8 | 16 | 32) && amount <= lane
            }
            Self::ShiftRightNarrow { lane, amount, .. } => {
                matches!(lane, 8 | 16 | 32) && amount <= lane
            }
            Self::ReverseLanes {
                bits,
                lane,
                container,
            } => vector_shape(bits, lane) && matches!(container, 16 | 32 | 64) && lane < container,
            Self::PairwiseAddLong { bits, lane, .. } | Self::PairwiseExtreme { bits, lane, .. } => {
                vector_shape(bits, lane) && lane <= 32 && lane < bits
            }
            Self::PolynomialMultiplyLong { lane, .. } => matches!(lane, 8 | 64),
            Self::AddWide { lane, .. } => matches!(lane, 8 | 16 | 32),
            Self::ExclusiveOr3 | Self::BitClearExclusiveOr | Self::RotateExclusiveOr => true,
            Self::ExclusiveOrRotate { amount } => amount < 64,
        }
    }

    /// The name the pseudocode gives the operation.
    pub(crate) fn name(self) -> String {
        let arrangement = |bits: u8, lane: u8| {
            let count = bits / lane.max(1);
            let kind = match lane {
                8 => 'b',
                16 => 'h',
                32 => 's',
                _ => 'd',
            };
            format!("{count}{kind}")
        };
        let size = |bits: u8| if bits == 64 { "x" } else { "w" };
        match self {
            Self::Crc32 {
                castagnoli,
                data_bits,
            } => format!(
                "crc32{}{}",
                if castagnoli { "c" } else { "" },
                match data_bits {
                    8 => 'b',
                    16 => 'h',
                    32 => 'w',
                    _ => 'x',
                }
            ),
            Self::Maximum { signed, bits } => {
                format!("{}max_{}", if signed { 's' } else { 'u' }, size(bits))
            }
            Self::Minimum { signed, bits } => {
                format!("{}min_{}", if signed { 's' } else { 'u' }, size(bits))
            }
            Self::Absolute { bits } => format!("abs_{}", size(bits)),
            Self::CountOnes { bits } => format!("cnt_{}", size(bits)),
            Self::CountTrailingZeros { bits } => format!("ctz_{}", size(bits)),
            Self::VectorCompare {
                condition,
                bits,
                lane,
            } => {
                let name = match condition {
                    Aarch64VectorCompare::Equal => "cmeq",
                    Aarch64VectorCompare::UnsignedHigher => "cmhi",
                    Aarch64VectorCompare::UnsignedHigherOrSame => "cmhs",
                    Aarch64VectorCompare::SignedGreater => "cmgt",
                    Aarch64VectorCompare::SignedGreaterOrEqual => "cmge",
                    Aarch64VectorCompare::SignedLessOrEqual => "cmle",
                    Aarch64VectorCompare::SignedLess => "cmlt",
                    Aarch64VectorCompare::Test => "cmtst",
                };
                format!("{name}_{}", arrangement(bits, lane))
            }
            Self::TableLookup {
                registers,
                extend,
                bits,
            } => format!(
                "{}{registers}_{}",
                if extend { "tbx" } else { "tbl" },
                arrangement(bits, 8)
            ),
            Self::Extract { bits, byte } => format!("ext_{}_{byte}", arrangement(bits, 8)),
            Self::CountLaneOnes { bits } => format!("cnt_{}", arrangement(bits, 8)),
            Self::Reduce {
                reduction,
                bits,
                lane,
            } => {
                let name = match reduction {
                    Aarch64Reduction::Add => "addv",
                    Aarch64Reduction::UnsignedAddLong => "uaddlv",
                    Aarch64Reduction::SignedAddLong => "saddlv",
                    Aarch64Reduction::UnsignedMaximum => "umaxv",
                    Aarch64Reduction::UnsignedMinimum => "uminv",
                    Aarch64Reduction::SignedMaximum => "smaxv",
                    Aarch64Reduction::SignedMinimum => "sminv",
                };
                format!("{name}_{}", arrangement(bits, lane))
            }
            Self::ShiftRight {
                signed,
                accumulate,
                insert,
                bits,
                lane,
                amount,
            } => {
                let name = match (insert, accumulate, signed) {
                    (true, _, _) => "sri",
                    (_, true, true) => "ssra",
                    (_, true, false) => "usra",
                    (_, false, true) => "sshr",
                    (_, false, false) => "ushr",
                };
                format!("{name}_{}_{amount}", arrangement(bits, lane))
            }
            Self::ShiftLeftInsert { bits, lane, amount } => {
                format!("sli_{}_{amount}", arrangement(bits, lane))
            }
            Self::ShiftLeftLong {
                signed,
                upper,
                lane,
                amount,
            } => format!(
                "{}shll{}_{}_{amount}",
                if signed { 's' } else { 'u' },
                if upper { "2" } else { "" },
                arrangement(64, lane)
            ),
            Self::ShiftRightNarrow {
                upper,
                lane,
                amount,
            } => {
                let base = if amount == 0 { "xtn" } else { "shrn" };
                format!(
                    "{base}{}_{}_{amount}",
                    if upper { "2" } else { "" },
                    arrangement(64, lane)
                )
            }
            Self::ReverseLanes {
                bits,
                lane,
                container,
            } => format!("rev{container}_{}", arrangement(bits, lane)),
            Self::PairwiseAddLong {
                signed,
                accumulate,
                bits,
                lane,
            } => format!(
                "{}{}_{}",
                if signed { 's' } else { 'u' },
                if accumulate { "adalp" } else { "addlp" },
                arrangement(bits, lane)
            ),
            Self::PairwiseExtreme {
                maximum,
                signed,
                bits,
                lane,
            } => format!(
                "{}{}_{}",
                if signed { 's' } else { 'u' },
                if maximum { "maxp" } else { "minp" },
                arrangement(bits, lane)
            ),
            Self::Permute {
                permute,
                bits,
                lane,
            } => {
                let name = match permute {
                    Aarch64Permute::Zip1 => "zip1",
                    Aarch64Permute::Zip2 => "zip2",
                    Aarch64Permute::Unzip1 => "uzp1",
                    Aarch64Permute::Unzip2 => "uzp2",
                    Aarch64Permute::Transpose1 => "trn1",
                    Aarch64Permute::Transpose2 => "trn2",
                };
                format!("{name}_{}", arrangement(bits, lane))
            }
            Self::PolynomialMultiplyLong { upper, lane } => {
                format!(
                    "pmull{}_{}",
                    if upper { "2" } else { "" },
                    arrangement(64, lane)
                )
            }
            Self::ShiftByRegister { signed, bits, lane } => format!(
                "{}shl_{}",
                if signed { 's' } else { 'u' },
                arrangement(bits, lane)
            ),
            Self::AddWide {
                signed,
                upper,
                lane,
            } => format!(
                "{}addw{}_{}",
                if signed { 's' } else { 'u' },
                if upper { "2" } else { "" },
                arrangement(64, lane)
            ),
            Self::Negate { bits, lane } => format!("neg_{}", arrangement(bits, lane)),
            Self::LaneAbsolute { bits, lane } => format!("abs_{}", arrangement(bits, lane)),
            Self::ExclusiveOr3 => "eor3_16b".to_owned(),
            Self::BitClearExclusiveOr => "bcax_16b".to_owned(),
            Self::RotateExclusiveOr => "rax1_2d".to_owned(),
            Self::ExclusiveOrRotate { amount } => format!("xar_2d_{amount}"),
        }
    }
}

fn crc32(mut crc: u32, data: u128, bytes: u32, polynomial: u32) -> u32 {
    for index in 0..bytes {
        crc ^= ((data >> (8 * index)) & 0xff) as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ polynomial
            } else {
                crc >> 1
            };
        }
    }
    crc
}

fn carryless(left: u128, right: u128, bits: u32) -> u128 {
    let mut product = 0u128;
    for bit in 0..bits {
        if (right >> bit) & 1 != 0 {
            product ^= left << bit;
        }
    }
    product
}

/// Compute an operation from its operands, each already reduced to its
/// width. `None` when the operation or the operand count is malformed.
pub(crate) fn evaluate(op: Aarch64IntrinsicOp, operands: &[u128]) -> Option<u128> {
    if !op.valid() || operands.len() != op.operand_bits().len() {
        return None;
    }
    let widths = op.operand_bits();
    let operand = |index: usize| operands[index] & mask(u32::from(widths[index]));
    Some(match op {
        Aarch64IntrinsicOp::Crc32 {
            castagnoli,
            data_bits,
        } => {
            let polynomial = if castagnoli { 0x82f6_3b78 } else { 0xedb8_8320 };
            u128::from(crc32(
                operand(0) as u32,
                operand(1),
                u32::from(data_bits) / 8,
                polynomial,
            ))
        }
        Aarch64IntrinsicOp::Maximum { signed, bits }
        | Aarch64IntrinsicOp::Minimum { signed, bits } => {
            let bits = u32::from(bits);
            let (left, right) = (operand(0), operand(1));
            let left_first = if signed {
                sign_extend(left, bits) >= sign_extend(right, bits)
            } else {
                left >= right
            };
            let maximum = matches!(op, Aarch64IntrinsicOp::Maximum { .. });
            if left_first == maximum { left } else { right }
        }
        Aarch64IntrinsicOp::Absolute { bits } => {
            let bits = u32::from(bits);
            (sign_extend(operand(0), bits).unsigned_abs()) & mask(bits)
        }
        Aarch64IntrinsicOp::CountOnes { .. } => u128::from(operand(0).count_ones()),
        Aarch64IntrinsicOp::CountTrailingZeros { bits } => {
            u128::from(operand(0).trailing_zeros().min(u32::from(bits)))
        }
        Aarch64IntrinsicOp::VectorCompare {
            condition,
            bits,
            lane,
        } => {
            let (bits, lane) = (u32::from(bits), u32::from(lane));
            let (left, right) = (operand(0), operand(1));
            let mut result = 0;
            for index in 0..bits / lane {
                let (a, b) = (get(left, index, lane), get(right, index, lane));
                let (sa, sb) = (sign_extend(a, lane), sign_extend(b, lane));
                let holds = match condition {
                    Aarch64VectorCompare::Equal => a == b,
                    Aarch64VectorCompare::UnsignedHigher => a > b,
                    Aarch64VectorCompare::UnsignedHigherOrSame => a >= b,
                    Aarch64VectorCompare::SignedGreater => sa > sb,
                    Aarch64VectorCompare::SignedGreaterOrEqual => sa >= sb,
                    Aarch64VectorCompare::SignedLessOrEqual => sa <= sb,
                    Aarch64VectorCompare::SignedLess => sa < sb,
                    Aarch64VectorCompare::Test => a & b != 0,
                };
                if holds {
                    result |= put(u128::MAX, index, lane);
                }
            }
            result
        }
        Aarch64IntrinsicOp::TableLookup {
            registers,
            extend,
            bits,
        } => {
            let registers = usize::from(registers);
            let indices = operand(registers);
            let mut result = if extend { operand(registers + 1) } else { 0 };
            for index in 0..u32::from(bits) / 8 {
                let selector = get(indices, index, 8) as usize;
                if selector < registers * 16 {
                    let table = operand(selector / 16);
                    let byte = get(table, (selector % 16) as u32, 8);
                    result = (result & !put(0xff, index, 8)) | put(byte, index, 8);
                } else if !extend {
                    result &= !put(0xff, index, 8);
                }
            }
            result
        }
        Aarch64IntrinsicOp::Extract { bits, byte } => {
            let bits = u32::from(bits);
            let joined = if bits == 128 {
                // 256 bits: take 16 bytes starting at `byte`.
                let (low, high) = (operand(0), operand(1));
                let shift = u32::from(byte) * 8;
                if shift == 0 {
                    low
                } else {
                    (low >> shift) | (high << (128 - shift))
                }
            } else {
                let joined = operand(0) | (operand(1) << 64);
                (joined >> (u32::from(byte) * 8)) & mask(64)
            };
            joined
        }
        Aarch64IntrinsicOp::CountLaneOnes { bits } => {
            let value = operand(0);
            let mut result = 0;
            for index in 0..u32::from(bits) / 8 {
                result |= put(u128::from(get(value, index, 8).count_ones()), index, 8);
            }
            result
        }
        Aarch64IntrinsicOp::Reduce {
            reduction,
            bits,
            lane,
        } => {
            let (bits, lane) = (u32::from(bits), u32::from(lane));
            let value = operand(0);
            let lanes = (0..bits / lane).map(|index| get(value, index, lane));
            match reduction {
                Aarch64Reduction::Add => lanes.fold(0u128, |a, b| a.wrapping_add(b)) & mask(lane),
                Aarch64Reduction::UnsignedAddLong => lanes.sum::<u128>() & mask(lane * 2),
                Aarch64Reduction::SignedAddLong => {
                    (lanes.map(|v| sign_extend(v, lane)).sum::<i128>() as u128) & mask(lane * 2)
                }
                Aarch64Reduction::UnsignedMaximum => lanes.max().unwrap_or(0),
                Aarch64Reduction::UnsignedMinimum => lanes.min().unwrap_or(0),
                Aarch64Reduction::SignedMaximum => {
                    (lanes.map(|v| sign_extend(v, lane)).max().unwrap_or(0) as u128) & mask(lane)
                }
                Aarch64Reduction::SignedMinimum => {
                    (lanes.map(|v| sign_extend(v, lane)).min().unwrap_or(0) as u128) & mask(lane)
                }
            }
        }
        Aarch64IntrinsicOp::ShiftRight {
            signed,
            accumulate,
            insert,
            bits,
            lane,
            amount,
        } => {
            let (bits, lane, amount) = (u32::from(bits), u32::from(lane), u32::from(amount));
            let source = operand(0);
            let old = if accumulate || insert { operand(1) } else { 0 };
            let mut result = 0;
            for index in 0..bits / lane {
                let value = get(source, index, lane);
                // A signed shift by the full lane width is the sign fill,
                // which a shift by lane - 1 gives.
                let shifted = if signed {
                    ((sign_extend(value, lane) >> amount.min(lane - 1)) as u128) & mask(lane)
                } else if amount >= lane {
                    0
                } else {
                    value >> amount
                };
                let old_lane = get(old, index, lane);
                let lane_value = if insert {
                    if amount >= lane {
                        old_lane
                    } else {
                        let kept = mask(lane) & !(mask(lane) >> amount);
                        (old_lane & kept) | (value >> amount)
                    }
                } else if accumulate {
                    old_lane.wrapping_add(shifted) & mask(lane)
                } else {
                    shifted
                };
                result |= put(lane_value, index, lane);
            }
            result
        }
        Aarch64IntrinsicOp::ShiftLeftInsert { bits, lane, amount } => {
            let (bits, lane, amount) = (u32::from(bits), u32::from(lane), u32::from(amount));
            let (source, old) = (operand(0), operand(1));
            let mut result = 0;
            for index in 0..bits / lane {
                let inserted = (mask(lane) << amount) & mask(lane);
                let value = ((get(source, index, lane) << amount) & inserted)
                    | (get(old, index, lane) & !inserted & mask(lane));
                result |= put(value, index, lane);
            }
            result
        }
        Aarch64IntrinsicOp::ShiftLeftLong {
            signed,
            upper,
            lane,
            amount,
        } => {
            let lane = u32::from(lane);
            let half = if upper { operand(0) >> 64 } else { operand(0) };
            let mut result = 0;
            for index in 0..64 / lane {
                let value = get(half, index, lane);
                let wide = if signed {
                    (sign_extend(value, lane) as u128) & mask(2 * lane)
                } else {
                    value
                };
                result |= put(wide << amount, index, 2 * lane);
            }
            result
        }
        Aarch64IntrinsicOp::ShiftRightNarrow {
            upper,
            lane,
            amount,
        } => {
            let lane = u32::from(lane);
            let source = operand(0);
            let mut narrow = 0;
            for index in 0..64 / lane {
                narrow |= put(get(source, index, 2 * lane) >> amount, index, lane);
            }
            if upper {
                (operand(1) & mask(64)) | (narrow << 64)
            } else {
                narrow
            }
        }
        Aarch64IntrinsicOp::ReverseLanes {
            bits,
            lane,
            container,
        } => {
            let (bits, lane, container) = (u32::from(bits), u32::from(lane), u32::from(container));
            let value = operand(0);
            let per = container / lane;
            let mut result = 0;
            for index in 0..bits / lane {
                let base = index / per * per;
                let source = base + (per - 1 - index % per);
                result |= put(get(value, source, lane), index, lane);
            }
            result
        }
        Aarch64IntrinsicOp::PairwiseAddLong {
            signed,
            accumulate,
            bits,
            lane,
        } => {
            let (bits, lane) = (u32::from(bits), u32::from(lane));
            let source = operand(0);
            let old = if accumulate { operand(1) } else { 0 };
            let mut result = 0;
            for index in 0..bits / lane / 2 {
                let (a, b) = (
                    get(source, 2 * index, lane),
                    get(source, 2 * index + 1, lane),
                );
                let sum = if signed {
                    (sign_extend(a, lane) + sign_extend(b, lane)) as u128
                } else {
                    a + b
                };
                let sum = sum.wrapping_add(get(old, index, 2 * lane));
                result |= put(sum, index, 2 * lane);
            }
            result
        }
        Aarch64IntrinsicOp::Permute {
            permute,
            bits,
            lane,
        } => {
            let (bits, lane) = (u32::from(bits), u32::from(lane));
            let (a, b) = (operand(0), operand(1));
            let count = bits / lane;
            let half = count / 2;
            let element = |index: u32| -> u128 {
                if index < count {
                    get(a, index, lane)
                } else {
                    get(b, index - count, lane)
                }
            };
            let mut result = 0;
            for index in 0..count {
                let pair = index / 2;
                let value = match permute {
                    Aarch64Permute::Zip1 | Aarch64Permute::Zip2 => {
                        let base = if permute == Aarch64Permute::Zip2 {
                            half
                        } else {
                            0
                        };
                        if index % 2 == 0 {
                            get(a, base + pair, lane)
                        } else {
                            get(b, base + pair, lane)
                        }
                    }
                    Aarch64Permute::Unzip1 => element(2 * index),
                    Aarch64Permute::Unzip2 => element(2 * index + 1),
                    Aarch64Permute::Transpose1 | Aarch64Permute::Transpose2 => {
                        let offset = u32::from(permute == Aarch64Permute::Transpose2);
                        if index % 2 == 0 {
                            get(a, 2 * pair + offset, lane)
                        } else {
                            get(b, 2 * pair + offset, lane)
                        }
                    }
                };
                result |= put(value, index, lane);
            }
            result
        }
        Aarch64IntrinsicOp::PolynomialMultiplyLong { upper, lane } => {
            let lane = u32::from(lane);
            let shift = if upper { 64 } else { 0 };
            let (a, b) = (operand(0) >> shift, operand(1) >> shift);
            let mut result = 0;
            for index in 0..64 / lane {
                let product = carryless(get(a, index, lane), get(b, index, lane), lane);
                result |= put(product, index, 2 * lane);
            }
            result
        }
        Aarch64IntrinsicOp::ShiftByRegister { signed, bits, lane } => {
            let (bits, lane) = (u32::from(bits), u32::from(lane));
            let (a, b) = (operand(0), operand(1));
            let mut result = 0;
            for index in 0..bits / lane {
                let value = get(a, index, lane);
                let shift = i32::from(get(b, index, lane) as u8 as i8);
                let shifted = if shift >= 0 {
                    if shift as u32 >= lane {
                        0
                    } else {
                        (value << shift) & mask(lane)
                    }
                } else {
                    let right = shift.unsigned_abs();
                    if signed {
                        ((sign_extend(value, lane) >> right.min(lane - 1)) as u128) & mask(lane)
                    } else if right >= lane {
                        0
                    } else {
                        value >> right
                    }
                };
                result |= put(shifted, index, lane);
            }
            result
        }
        Aarch64IntrinsicOp::AddWide {
            signed,
            upper,
            lane,
        } => {
            let lane = u32::from(lane);
            let wide = operand(0);
            let narrow = if upper { operand(1) >> 64 } else { operand(1) };
            let mut result = 0;
            for index in 0..64 / lane {
                let value = get(narrow, index, lane);
                let extended = if signed {
                    sign_extend(value, lane) as u128
                } else {
                    value
                };
                let sum = get(wide, index, 2 * lane).wrapping_add(extended);
                result |= put(sum, index, 2 * lane);
            }
            result
        }
        Aarch64IntrinsicOp::Negate { bits, lane }
        | Aarch64IntrinsicOp::LaneAbsolute { bits, lane } => {
            let (bits, lane) = (u32::from(bits), u32::from(lane));
            let value = operand(0);
            let negate = matches!(op, Aarch64IntrinsicOp::Negate { .. });
            let mut result = 0;
            for index in 0..bits / lane {
                let lane_value = get(value, index, lane);
                let signed = sign_extend(lane_value, lane);
                let out = if negate || signed < 0 {
                    (lane_value.wrapping_neg()) & mask(lane)
                } else {
                    lane_value
                };
                result |= put(out, index, lane);
            }
            result
        }
        Aarch64IntrinsicOp::PairwiseExtreme {
            maximum,
            signed,
            bits,
            lane,
        } => {
            let (bits, lane) = (u32::from(bits), u32::from(lane));
            let (a, b) = (operand(0), operand(1));
            let count = bits / lane;
            let half = count / 2;
            let mut result = 0;
            for i in 0..count {
                let (src, idx) = if i < half {
                    (a, i * 2)
                } else {
                    (b, (i - half) * 2)
                };
                let x = get(src, idx, lane);
                let y = get(src, idx + 1, lane);
                let x_gt = if signed {
                    sign_extend(x, lane) > sign_extend(y, lane)
                } else {
                    x > y
                };
                let chosen = if maximum == x_gt { x } else { y };
                result |= put(chosen, i, lane);
            }
            result
        }
        Aarch64IntrinsicOp::ExclusiveOr3 => operand(0) ^ operand(1) ^ operand(2),
        Aarch64IntrinsicOp::BitClearExclusiveOr => operand(0) ^ (operand(1) & !operand(2)),
        Aarch64IntrinsicOp::RotateExclusiveOr | Aarch64IntrinsicOp::ExclusiveOrRotate { .. } => {
            let (a, b) = (operand(0), operand(1));
            let mut result = 0;
            for index in 0..2 {
                let (x, y) = (get(a, index, 64) as u64, get(b, index, 64) as u64);
                let lane = match op {
                    Aarch64IntrinsicOp::ExclusiveOrRotate { amount } => {
                        (x ^ y).rotate_right(u32::from(amount))
                    }
                    _ => x ^ y.rotate_left(1),
                };
                result |= put(u128::from(lane), index, 64);
            }
            result
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_the_standard_check_values() {
        // CRC-32 and CRC-32C of "123456789", with the inversions the
        // instructions leave to software.
        let mut crc = !0u32;
        for byte in b"123456789" {
            crc = evaluate(
                Aarch64IntrinsicOp::Crc32 {
                    castagnoli: false,
                    data_bits: 8,
                },
                &[u128::from(crc), u128::from(*byte)],
            )
            .unwrap() as u32;
        }
        assert_eq!(!crc, 0xcbf4_3926);
        let mut crc = !0u32;
        for byte in b"123456789" {
            crc = evaluate(
                Aarch64IntrinsicOp::Crc32 {
                    castagnoli: true,
                    data_bits: 8,
                },
                &[u128::from(crc), u128::from(*byte)],
            )
            .unwrap() as u32;
        }
        assert_eq!(!crc, 0xe306_9283);
        // Eight bytes at once equal eight single bytes.
        let data = u64::from_le_bytes(*b"12345678");
        let wide = evaluate(
            Aarch64IntrinsicOp::Crc32 {
                castagnoli: true,
                data_bits: 64,
            },
            &[0xffff_ffff, u128::from(data)],
        )
        .unwrap();
        let mut narrow = 0xffff_ffffu128;
        for byte in b"12345678" {
            narrow = evaluate(
                Aarch64IntrinsicOp::Crc32 {
                    castagnoli: true,
                    data_bits: 8,
                },
                &[narrow, u128::from(*byte)],
            )
            .unwrap();
        }
        assert_eq!(wide, narrow);
    }

    #[test]
    fn lane_operations() {
        let op = |op| move |operands: &[u128]| evaluate(op, operands).unwrap();
        let cmhi = op(Aarch64IntrinsicOp::VectorCompare {
            condition: Aarch64VectorCompare::UnsignedHigher,
            bits: 64,
            lane: 8,
        });
        assert_eq!(
            cmhi(&[0x0102_0304_0506_0708, 0x0807_0605_0403_0201]),
            0xffff_ffff
        );
        let tbl = op(Aarch64IntrinsicOp::TableLookup {
            registers: 1,
            extend: false,
            bits: 128,
        });
        let table = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100u128;
        assert_eq!(tbl(&[table, 0x10_0f_01_00]), 0x00_0f_01_00);
        let ext = op(Aarch64IntrinsicOp::Extract { bits: 128, byte: 8 });
        assert_eq!(ext(&[1 | (2 << 64), 3 | (4 << 64)]), 2 | (3 << 64));
        let uaddlv = op(Aarch64IntrinsicOp::Reduce {
            reduction: Aarch64Reduction::UnsignedAddLong,
            bits: 64,
            lane: 8,
        });
        assert_eq!(uaddlv(&[0xffff_ffff_ffff_ffff]), 8 * 255);
        let sri = op(Aarch64IntrinsicOp::ShiftRight {
            signed: false,
            accumulate: false,
            insert: true,
            bits: 64,
            lane: 32,
            amount: 20,
        });
        assert_eq!(sri(&[0xffff_ffff, 0x1234_5678]), 0x1234_5fff);
        let zip1 = op(Aarch64IntrinsicOp::Permute {
            permute: Aarch64Permute::Zip1,
            bits: 64,
            lane: 8,
        });
        assert_eq!(zip1(&[0x0403_0201, 0x0807_0605]), 0x0804_0703_0602_0501);
        let pmull = op(Aarch64IntrinsicOp::PolynomialMultiplyLong {
            upper: false,
            lane: 64,
        });
        assert_eq!(pmull(&[0b11, 0b11]), 0b101);
        let rev32 = op(Aarch64IntrinsicOp::ReverseLanes {
            bits: 64,
            lane: 16,
            container: 32,
        });
        assert_eq!(rev32(&[0x0004_0003_0002_0001]), 0x0003_0004_0001_0002);
        let ushl = op(Aarch64IntrinsicOp::ShiftByRegister {
            signed: false,
            bits: 64,
            lane: 32,
        });
        assert_eq!(
            ushl(&[0x8000_0000_0000_0010, 0xff_0000_0002]),
            0x4000_0000_0000_0040
        );
        // Scalar 64-bit AdvSIMD NEG Dd, Dn and USHL Dd, Dn, Dm (1d arrangement).
        let neg_1d = op(Aarch64IntrinsicOp::Negate { bits: 64, lane: 64 });
        assert_eq!(neg_1d(&[0x0000_0000_0000_0005]), 0xffff_ffff_ffff_fffb);
        let ushl_1d = op(Aarch64IntrinsicOp::ShiftByRegister {
            signed: false,
            bits: 64,
            lane: 64,
        });
        assert_eq!(
            ushl_1d(&[0x8000_0000_0000_0000, 0xffff_ffff_ffff_fffc]),
            0x0800_0000_0000_0000
        );
        // Malformed shapes evaluate to nothing.
        assert!(evaluate(Aarch64IntrinsicOp::Extract { bits: 64, byte: 8 }, &[0, 0]).is_none());
        assert!(evaluate(Aarch64IntrinsicOp::CountOnes { bits: 64 }, &[]).is_none());
    }
}
