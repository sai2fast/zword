//! x86-64 SSE, SSSE3, SSE4, AVX, AVX2 and FMA3 vector lifting for IR schema 50.
//!
//! Vector operations without a direct C operator lift as [`Value::X86Intrinsic`]
//! expressions named after the Intel C intrinsics (`_mm_cmpeq_epi8`,
//! `_mm_movemask_epi8`, `_mm_shuffle_epi8`, ...). 256-bit YMM registers are
//! split into two 128-bit roots: `xmmN` (low half) and `ymmhN` (high half).
//! VEX.128 writes zero `ymmhN`; `vzeroupper` zeroes all 16 upper halves.
//! Because effects of one instruction read pre-instruction state simultaneously,
//! cross-lane 256-bit permutes need no scratch register, and 256-bit
//! floating-point instructions fold both halves' MXCSR flags into one write to
//! `mxcsr_status`.

use iced_x86::{Code, EncodingKind, Instruction, Mnemonic, OpKind, Register, RoundingControl};

use super::x86_intrinsic::{
    X86FloatArith, X86ImmediateShuffle, X86IntrinsicOp, X86LaneOp, X86ScalarConvertKind, X86Shift,
};
use super::{
    BinaryOp, Effect, EffectiveAddress, FlagRule, Location, RegisterSlice, Value, X86FloatOp,
    binary, effective_address_with_absolute, read, register_slice, zero_extends,
};

const XMM_ROOTS: [&str; 32] = [
    "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",
    "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19", "xmm20",
    "xmm21", "xmm22", "xmm23", "xmm24", "xmm25", "xmm26", "xmm27", "xmm28", "xmm29", "xmm30",
    "xmm31",
];

const YMMH_ROOTS: [&str; 32] = [
    "ymmh0", "ymmh1", "ymmh2", "ymmh3", "ymmh4", "ymmh5", "ymmh6", "ymmh7", "ymmh8", "ymmh9",
    "ymmh10", "ymmh11", "ymmh12", "ymmh13", "ymmh14", "ymmh15", "ymmh16", "ymmh17", "ymmh18",
    "ymmh19", "ymmh20", "ymmh21", "ymmh22", "ymmh23", "ymmh24", "ymmh25", "ymmh26", "ymmh27",
    "ymmh28", "ymmh29", "ymmh30", "ymmh31",
];

const ZMM2_ROOTS: [&str; 32] = [
    "zmm2_0", "zmm2_1", "zmm2_2", "zmm2_3", "zmm2_4", "zmm2_5", "zmm2_6", "zmm2_7", "zmm2_8",
    "zmm2_9", "zmm2_10", "zmm2_11", "zmm2_12", "zmm2_13", "zmm2_14", "zmm2_15", "zmm2_16",
    "zmm2_17", "zmm2_18", "zmm2_19", "zmm2_20", "zmm2_21", "zmm2_22", "zmm2_23", "zmm2_24",
    "zmm2_25", "zmm2_26", "zmm2_27", "zmm2_28", "zmm2_29", "zmm2_30", "zmm2_31",
];

const ZMM3_ROOTS: [&str; 32] = [
    "zmm3_0", "zmm3_1", "zmm3_2", "zmm3_3", "zmm3_4", "zmm3_5", "zmm3_6", "zmm3_7", "zmm3_8",
    "zmm3_9", "zmm3_10", "zmm3_11", "zmm3_12", "zmm3_13", "zmm3_14", "zmm3_15", "zmm3_16",
    "zmm3_17", "zmm3_18", "zmm3_19", "zmm3_20", "zmm3_21", "zmm3_22", "zmm3_23", "zmm3_24",
    "zmm3_25", "zmm3_26", "zmm3_27", "zmm3_28", "zmm3_29", "zmm3_30", "zmm3_31",
];

const K_ROOTS: [&str; 8] = ["k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7"];

/// Fast pre-filter over the hex bytes of an instruction record: every
/// instruction lifted here is VEX (`C4`/`C5`), EVEX (`62`), or has a `0F`
/// opcode escape within its first five bytes.
pub(super) fn candidate(bytes: &[u8]) -> bool {
    bytes.len() >= 3
        && (matches!(bytes[0], 0xc4 | 0xc5 | 0x62) || bytes.iter().take(6).any(|&b| b == 0x0f))
}

/// Lift one SSE/SSSE3/SSE4/AVX/AVX2/FMA3/AVX-512 instruction under IR schema 50,
/// or return `None` to fall through to earlier x86 lifters.
pub(super) fn lift(instruction: &Instruction) -> Option<Vec<Effect>> {
    lift_for_schema(instruction, crate::ir::X86_SIMD_IR_SCHEMA_VERSION)
}

/// Lift one SSE/AVX/AVX2/AVX-512 instruction under `schema_version`, keeping
/// schema `<= 50` bit-identical while enabling schema 51 EVEX integer families.
pub(super) fn lift_for_schema(
    instruction: &Instruction,
    schema_version: u32,
) -> Option<Vec<Effect>> {
    let vex = match instruction.encoding() {
        EncodingKind::Legacy => false,
        EncodingKind::VEX => {
            if let Some(effects) = lift_vex_opmask(instruction) {
                return Some(effects);
            }
            true
        }
        EncodingKind::EVEX => return lift_evex(instruction, schema_version),
        _ => return None,
    };
    // Reject MMX and high AVX-512 registers (16..31).
    for i in 0..instruction.op_count() {
        if instruction.op_kind(i) == OpKind::Register {
            let reg = instruction.op_register(i);
            if reg.is_mm() || (reg.is_vector_register() && (reg.is_zmm() || reg.number() >= 16)) {
                return None;
            }
        }
    }
    use Mnemonic::*;
    match instruction.mnemonic() {
        Vzeroupper if vex => Some(lift_vzeroupper()),
        Vzeroall if vex => Some(lift_vzeroall()),
        Stmxcsr | Vstmxcsr => lift_stmxcsr(instruction),
        Ldmxcsr | Vldmxcsr => lift_ldmxcsr(instruction),
        // Non-temporal and VEX full-vector / scalar / half / lane moves.
        Movntdq | Movntps | Movntpd | Movntdqa | Lddqu if !vex => {
            lift_vector_move(instruction, false)
        }
        Vmovups | Vmovupd | Vmovaps | Vmovapd | Vmovdqu | Vmovdqa | Vmovntdq | Vmovntps
        | Vmovntpd | Vmovntdqa | Vlddqu
            if vex =>
        {
            lift_vector_move(instruction, true)
        }
        Vpmaskmovd if vex => lift_vpmaskmov(instruction, 32),
        Vpmaskmovq if vex => lift_vpmaskmov(instruction, 64),
        Vmovd if vex => lift_vex_mov_dq(instruction, 32),
        Vmovq if vex => lift_vex_mov_dq(instruction, 64),
        Vmovss if vex => lift_vex_mov_scalar_fp(instruction, 32),
        Vmovsd if vex => lift_vex_mov_scalar_fp(instruction, 64),
        Vmovhlps | Vmovlhps | Vmovhps | Vmovhpd | Vmovlps | Vmovlpd if vex => {
            lift_vex_half_move(instruction)
        }
        Vinsertf128 | Vinserti128 if vex => lift_vinsert128(instruction),
        Vextractf128 | Vextracti128 if vex => lift_vextract128(instruction),
        Vperm2f128 | Vperm2i128 if vex => lift_vperm2x128(instruction),
        Vbroadcastf128 | Vbroadcasti128 if vex => lift_vbroadcast128(instruction),
        // VEX bitwise logic (legacy pxor/pand/por/xorps/... stay in x86_simd).
        Vpxor | Vxorps | Vxorpd if vex => lift_vex_logic(instruction, BinaryOp::Xor),
        Vpand | Vandps | Vandpd if vex => lift_vex_logic(instruction, BinaryOp::And),
        Vpor | Vorps | Vorpd if vex => lift_vex_logic(instruction, BinaryOp::Or),
        // Legacy + VEX AND-NOT as named intrinsic.
        Pandn | Vpandn => lift_binary_intrinsic(
            instruction,
            vex,
            X86IntrinsicOp::AndNot {
                float: false,
                lane: 128,
            },
        ),
        Andnps | Vandnps => lift_binary_intrinsic(
            instruction,
            vex,
            X86IntrinsicOp::AndNot {
                float: true,
                lane: 32,
            },
        ),
        Andnpd | Vandnpd => lift_binary_intrinsic(
            instruction,
            vex,
            X86IntrinsicOp::AndNot {
                float: true,
                lane: 64,
            },
        ),
        // VEX byte shifts (legacy stay in x86_simd_shuffle).
        Vpslldq if vex => lift_vex_byte_shift(instruction, BinaryOp::ShiftLeft),
        Vpsrldq if vex => lift_vex_byte_shift(instruction, BinaryOp::ShiftRight),
        // VEX extracts (legacy stay in x86_simd_shuffle).
        Vpextrb | Vpextrw | Vpextrd | Vpextrq | Vextractps if vex => lift_vex_pextr(instruction),
        // Vector tests and SSE4.2 string/CRC32.
        Ptest | Vptest => lift_ptest(instruction, vex, None),
        Pcmpistri | Vpcmpistri => lift_pcmpistri(instruction),
        Crc32 if !vex => lift_crc32(instruction),
        Vtestps if vex => lift_ptest(instruction, true, Some(32)),
        Vtestpd if vex => lift_ptest(instruction, true, Some(64)),
        // Move masks (128 and 256).
        Pmovmskb | Vpmovmskb => lift_movemask(instruction, 8),
        Movmskps | Vmovmskps => lift_movemask(instruction, 32),
        Movmskpd | Vmovmskpd => lift_movemask(instruction, 64),
        // Lane shifts (immediate, register/mem count, and AVX2 variable).
        Psllw | Vpsllw => lift_lane_shift(instruction, vex, X86Shift::Left, 16),
        Pslld | Vpslld => lift_lane_shift(instruction, vex, X86Shift::Left, 32),
        Psllq | Vpsllq => lift_lane_shift(instruction, vex, X86Shift::Left, 64),
        Psrlw | Vpsrlw => lift_lane_shift(instruction, vex, X86Shift::RightLogical, 16),
        Psrld | Vpsrld => lift_lane_shift(instruction, vex, X86Shift::RightLogical, 32),
        Psrlq | Vpsrlq => lift_lane_shift(instruction, vex, X86Shift::RightLogical, 64),
        Psraw | Vpsraw => lift_lane_shift(instruction, vex, X86Shift::RightArithmetic, 16),
        Psrad | Vpsrad => lift_lane_shift(instruction, vex, X86Shift::RightArithmetic, 32),
        Vpsllvd if vex => lift_binary_intrinsic(
            instruction,
            true,
            X86IntrinsicOp::ShiftVariable {
                shift: X86Shift::Left,
                lane: 32,
            },
        ),
        Vpsllvq if vex => lift_binary_intrinsic(
            instruction,
            true,
            X86IntrinsicOp::ShiftVariable {
                shift: X86Shift::Left,
                lane: 64,
            },
        ),
        Vpsrlvd if vex => lift_binary_intrinsic(
            instruction,
            true,
            X86IntrinsicOp::ShiftVariable {
                shift: X86Shift::RightLogical,
                lane: 32,
            },
        ),
        Vpsrlvq if vex => lift_binary_intrinsic(
            instruction,
            true,
            X86IntrinsicOp::ShiftVariable {
                shift: X86Shift::RightLogical,
                lane: 64,
            },
        ),
        Vpsravd if vex => lift_binary_intrinsic(
            instruction,
            true,
            X86IntrinsicOp::ShiftVariable {
                shift: X86Shift::RightArithmetic,
                lane: 32,
            },
        ),
        // Shuffles, unpacks, packs, align, blend, duplicate, abs, extend, broadcast, insert, clmul, permutes.
        Pshufb | Vpshufb => lift_binary_intrinsic(instruction, vex, X86IntrinsicOp::ShuffleBytes),
        Punpcklbw | Vpunpcklbw => lift_unpack(instruction, vex, false, 8, false),
        Punpcklwd | Vpunpcklwd => lift_unpack(instruction, vex, false, 16, false),
        Punpckldq | Vpunpckldq => lift_unpack(instruction, vex, false, 32, false),
        Punpcklqdq | Vpunpcklqdq => lift_unpack(instruction, vex, false, 64, false),
        Punpckhbw | Vpunpckhbw => lift_unpack(instruction, vex, true, 8, false),
        Punpckhwd | Vpunpckhwd => lift_unpack(instruction, vex, true, 16, false),
        Punpckhdq | Vpunpckhdq => lift_unpack(instruction, vex, true, 32, false),
        Punpckhqdq | Vpunpckhqdq => lift_unpack(instruction, vex, true, 64, false),
        Unpcklps | Vunpcklps => lift_unpack(instruction, vex, false, 32, true),
        Unpcklpd | Vunpcklpd => lift_unpack(instruction, vex, false, 64, true),
        Unpckhps | Vunpckhps => lift_unpack(instruction, vex, true, 32, true),
        Unpckhpd | Vunpckhpd => lift_unpack(instruction, vex, true, 64, true),
        Packsswb | Vpacksswb => lift_binary_intrinsic(
            instruction,
            vex,
            X86IntrinsicOp::Pack {
                unsigned: false,
                lane: 16,
            },
        ),
        Packssdw | Vpackssdw => lift_binary_intrinsic(
            instruction,
            vex,
            X86IntrinsicOp::Pack {
                unsigned: false,
                lane: 32,
            },
        ),
        Packuswb | Vpackuswb => lift_binary_intrinsic(
            instruction,
            vex,
            X86IntrinsicOp::Pack {
                unsigned: true,
                lane: 16,
            },
        ),
        Packusdw | Vpackusdw => lift_binary_intrinsic(
            instruction,
            vex,
            X86IntrinsicOp::Pack {
                unsigned: true,
                lane: 32,
            },
        ),
        Pshufd | Vpshufd => lift_imm_shuffle(instruction, vex, X86ImmediateShuffle::Dwords),
        Pshuflw | Vpshuflw => lift_imm_shuffle(instruction, vex, X86ImmediateShuffle::LowWords),
        Pshufhw | Vpshufhw => lift_imm_shuffle(instruction, vex, X86ImmediateShuffle::HighWords),
        Vpermilps
            if vex
                && instruction.op_count() == 3
                && instruction.op2_kind() == OpKind::Immediate8 =>
        {
            lift_imm_shuffle(instruction, true, X86ImmediateShuffle::Singles)
        }
        Vpermilpd
            if vex
                && instruction.op_count() == 3
                && instruction.op2_kind() == OpKind::Immediate8 =>
        {
            lift_imm_shuffle(instruction, true, X86ImmediateShuffle::Doubles)
        }
        Shufps | Vshufps => {
            lift_binary_imm_intrinsic(instruction, vex, X86IntrinsicOp::ShuffleFloat { lane: 32 })
        }
        Shufpd | Vshufpd => {
            lift_binary_imm_intrinsic(instruction, vex, X86IntrinsicOp::ShuffleFloat { lane: 64 })
        }
        Palignr | Vpalignr => {
            lift_binary_imm_intrinsic(instruction, vex, X86IntrinsicOp::AlignRight)
        }
        Pblendw | Vpblendw => lift_binary_imm_intrinsic(
            instruction,
            vex,
            X86IntrinsicOp::Blend {
                lane: 16,
                float: false,
            },
        ),
        Vpblendd if vex => lift_binary_imm_intrinsic(
            instruction,
            true,
            X86IntrinsicOp::Blend {
                lane: 32,
                float: false,
            },
        ),
        Blendps | Vblendps => lift_binary_imm_intrinsic(
            instruction,
            vex,
            X86IntrinsicOp::Blend {
                lane: 32,
                float: true,
            },
        ),
        Blendpd | Vblendpd => lift_binary_imm_intrinsic(
            instruction,
            vex,
            X86IntrinsicOp::Blend {
                lane: 64,
                float: true,
            },
        ),
        Pblendvb | Vpblendvb => lift_blendv(instruction, vex, 8, false),
        Blendvps | Vblendvps => lift_blendv(instruction, vex, 32, true),
        Blendvpd | Vblendvpd => lift_blendv(instruction, vex, 64, true),
        Pabsb | Vpabsb => {
            lift_unary_intrinsic(instruction, vex, X86IntrinsicOp::Absolute { lane: 8 })
        }
        Pabsw | Vpabsw => {
            lift_unary_intrinsic(instruction, vex, X86IntrinsicOp::Absolute { lane: 16 })
        }
        Pabsd | Vpabsd => {
            lift_unary_intrinsic(instruction, vex, X86IntrinsicOp::Absolute { lane: 32 })
        }
        Movshdup | Vmovshdup => {
            lift_unary_intrinsic(instruction, vex, X86IntrinsicOp::Duplicate { odd: true })
        }
        Movsldup | Vmovsldup => {
            lift_unary_intrinsic(instruction, vex, X86IntrinsicOp::Duplicate { odd: false })
        }
        Movddup | Vmovddup => lift_movddup(instruction, vex),
        Vpbroadcastb if vex => lift_broadcast(instruction, 8, false),
        Vpbroadcastw if vex => lift_broadcast(instruction, 16, false),
        Vpbroadcastd if vex => lift_broadcast(instruction, 32, false),
        Vpbroadcastq if vex => lift_broadcast(instruction, 64, false),
        Vbroadcastss if vex => lift_broadcast(instruction, 32, true),
        Vbroadcastsd if vex => lift_broadcast(instruction, 64, true),
        Pmovzxbw | Vpmovzxbw => lift_extend(instruction, vex, false, 8, 16),
        Pmovzxbd | Vpmovzxbd => lift_extend(instruction, vex, false, 8, 32),
        Pmovzxbq | Vpmovzxbq => lift_extend(instruction, vex, false, 8, 64),
        Pmovzxwd | Vpmovzxwd => lift_extend(instruction, vex, false, 16, 32),
        Pmovzxwq | Vpmovzxwq => lift_extend(instruction, vex, false, 16, 64),
        Pmovzxdq | Vpmovzxdq => lift_extend(instruction, vex, false, 32, 64),
        Pmovsxbw | Vpmovsxbw => lift_extend(instruction, vex, true, 8, 16),
        Pmovsxbd | Vpmovsxbd => lift_extend(instruction, vex, true, 8, 32),
        Pmovsxbq | Vpmovsxbq => lift_extend(instruction, vex, true, 8, 64),
        Pmovsxwd | Vpmovsxwd => lift_extend(instruction, vex, true, 16, 32),
        Pmovsxwq | Vpmovsxwq => lift_extend(instruction, vex, true, 16, 64),
        Pmovsxdq | Vpmovsxdq => lift_extend(instruction, vex, true, 32, 64),
        Pinsrb | Vpinsrb => lift_pinsr(instruction, vex, 8),
        Pinsrw | Vpinsrw => lift_pinsr(instruction, vex, 16),
        Pinsrd | Vpinsrd => lift_pinsr(instruction, vex, 32),
        Pinsrq | Vpinsrq => lift_pinsr(instruction, vex, 64),
        Insertps | Vinsertps => lift_insertps(instruction, vex),
        Pclmulqdq | Vpclmulqdq => {
            lift_binary_imm_intrinsic(instruction, vex, X86IntrinsicOp::CarrylessMultiply)
        }
        Vpermq if vex => lift_vperm4x64(instruction, false),
        Vpermpd if vex => lift_vperm4x64(instruction, true),
        Vpermd if vex => lift_vpermvar8x32(instruction, false),
        Vpermps if vex => lift_vpermvar8x32(instruction, true),
        // Floating-point comparisons and conversions (VEX).
        Vcomiss | Vcomisd | Vucomiss | Vucomisd if vex => lift_vex_comi(instruction),
        Vcvtss2si | Vcvtsd2si | Vcvttss2si | Vcvttsd2si | Vcvtdq2pd | Vcvtdq2ps | Vcvtps2pd
        | Vcvtpd2ps | Vcvtps2dq | Vcvtpd2dq | Vcvttps2dq | Vcvttpd2dq | Vcvtsi2ss | Vcvtsi2sd
        | Vcvtss2sd | Vcvtsd2ss
            if vex =>
        {
            lift_vex_convert(instruction, schema_version)
        }
        // Floating-point comparisons producing masks (CMPPS/PD/SS/SD and VEX).
        Cmpps | Vcmpps => lift_float_compare(instruction, vex, 32, false),
        Cmppd | Vcmppd => lift_float_compare(instruction, vex, 64, false),
        Cmpss | Vcmpss => lift_float_compare(instruction, vex, 32, true),
        Cmpsd | Vcmpsd => lift_float_compare(instruction, vex, 64, true),
        // FMA3.
        Vfmadd132ps | Vfmadd213ps | Vfmadd231ps | Vfmadd132pd | Vfmadd213pd | Vfmadd231pd
        | Vfmadd132ss | Vfmadd213ss | Vfmadd231ss | Vfmadd132sd | Vfmadd213sd | Vfmadd231sd
        | Vfmsub132ps | Vfmsub213ps | Vfmsub231ps | Vfmsub132pd | Vfmsub213pd | Vfmsub231pd
        | Vfmsub132ss | Vfmsub213ss | Vfmsub231ss | Vfmsub132sd | Vfmsub213sd | Vfmsub231sd
        | Vfnmadd132ps | Vfnmadd213ps | Vfnmadd231ps | Vfnmadd132pd | Vfnmadd213pd
        | Vfnmadd231pd | Vfnmadd132ss | Vfnmadd213ss | Vfnmadd231ss | Vfnmadd132sd
        | Vfnmadd213sd | Vfnmadd231sd | Vfnmsub132ps | Vfnmsub213ps | Vfnmsub231ps
        | Vfnmsub132pd | Vfnmsub213pd | Vfnmsub231pd | Vfnmsub132ss | Vfnmsub213ss
        | Vfnmsub231ss | Vfnmsub132sd | Vfnmsub213sd | Vfnmsub231sd
            if vex =>
        {
            lift_fma(instruction)
        }
        // Floating-point packed (legacy + VEX) and VEX/new scalar arithmetic.
        _ => {
            if let Some((lanes, lane)) = integer_lane_op(instruction.mnemonic()) {
                return lift_binary_intrinsic(
                    instruction,
                    vex,
                    X86IntrinsicOp::Lanes { lanes, lane },
                );
            }
            if let Some((arith, lane, scalar)) = float_arith_op(instruction.mnemonic(), vex) {
                return lift_float_arith(instruction, vex, arith, lane, scalar);
            }
            None
        }
    }
}

fn integer_lane_op(mnemonic: Mnemonic) -> Option<(X86LaneOp, u8)> {
    use Mnemonic::*;
    use X86LaneOp as L;
    Some(match mnemonic {
        Paddb | Vpaddb => (L::Add, 8),
        Paddw | Vpaddw => (L::Add, 16),
        Paddd | Vpaddd => (L::Add, 32),
        Paddq | Vpaddq => (L::Add, 64),
        Psubb | Vpsubb => (L::Subtract, 8),
        Psubw | Vpsubw => (L::Subtract, 16),
        Psubd | Vpsubd => (L::Subtract, 32),
        Psubq | Vpsubq => (L::Subtract, 64),
        Paddsb | Vpaddsb => (L::AddSaturate, 8),
        Paddsw | Vpaddsw => (L::AddSaturate, 16),
        Paddusb | Vpaddusb => (L::AddSaturateUnsigned, 8),
        Paddusw | Vpaddusw => (L::AddSaturateUnsigned, 16),
        Psubsb | Vpsubsb => (L::SubtractSaturate, 8),
        Psubsw | Vpsubsw => (L::SubtractSaturate, 16),
        Psubusb | Vpsubusb => (L::SubtractSaturateUnsigned, 8),
        Psubusw | Vpsubusw => (L::SubtractSaturateUnsigned, 16),
        Pcmpeqb | Vpcmpeqb => (L::CompareEqual, 8),
        Pcmpeqw | Vpcmpeqw => (L::CompareEqual, 16),
        Pcmpeqd | Vpcmpeqd => (L::CompareEqual, 32),
        Pcmpeqq | Vpcmpeqq => (L::CompareEqual, 64),
        Pcmpgtb | Vpcmpgtb => (L::CompareGreater, 8),
        Pcmpgtw | Vpcmpgtw => (L::CompareGreater, 16),
        Pcmpgtd | Vpcmpgtd => (L::CompareGreater, 32),
        Pcmpgtq | Vpcmpgtq => (L::CompareGreater, 64),
        Pminsb | Vpminsb => (L::Minimum, 8),
        Pminsw | Vpminsw => (L::Minimum, 16),
        Pminsd | Vpminsd => (L::Minimum, 32),
        Pminub | Vpminub => (L::MinimumUnsigned, 8),
        Pminuw | Vpminuw => (L::MinimumUnsigned, 16),
        Pminud | Vpminud => (L::MinimumUnsigned, 32),
        Pmaxsb | Vpmaxsb => (L::Maximum, 8),
        Pmaxsw | Vpmaxsw => (L::Maximum, 16),
        Pmaxsd | Vpmaxsd => (L::Maximum, 32),
        Pmaxub | Vpmaxub => (L::MaximumUnsigned, 8),
        Pmaxuw | Vpmaxuw => (L::MaximumUnsigned, 16),
        Pmaxud | Vpmaxud => (L::MaximumUnsigned, 32),
        Pavgb | Vpavgb => (L::AverageUnsigned, 8),
        Pavgw | Vpavgw => (L::AverageUnsigned, 16),
        Pmullw | Vpmullw => (L::MultiplyLow, 16),
        Pmulld | Vpmulld => (L::MultiplyLow, 32),
        Pmulhw | Vpmulhw => (L::MultiplyHigh, 16),
        Pmulhuw | Vpmulhuw => (L::MultiplyHighUnsigned, 16),
        Pmulhrsw | Vpmulhrsw => (L::MultiplyHighRound, 16),
        Pmuldq | Vpmuldq => (L::MultiplyEven, 32),
        Pmuludq | Vpmuludq => (L::MultiplyEvenUnsigned, 32),
        Pmaddwd | Vpmaddwd => (L::MultiplyAdd, 16),
        Pmaddubsw | Vpmaddubsw => (L::MultiplyAddUnsignedSigned, 8),
        Psadbw | Vpsadbw => (L::SumAbsoluteDifferences, 8),
        Psignb | Vpsignb => (L::Sign, 8),
        Psignw | Vpsignw => (L::Sign, 16),
        Psignd | Vpsignd => (L::Sign, 32),
        Phaddw | Vphaddw => (L::HorizontalAdd, 16),
        Phaddd | Vphaddd => (L::HorizontalAdd, 32),
        Phsubw | Vphsubw => (L::HorizontalSubtract, 16),
        Phsubd | Vphsubd => (L::HorizontalSubtract, 32),
        _ => return None,
    })
}

fn float_arith_op(mnemonic: Mnemonic, vex: bool) -> Option<(X86FloatArith, u8, bool)> {
    use Mnemonic::*;
    use X86FloatArith as F;
    Some(match mnemonic {
        // Packed (legacy + VEX).
        Addps | Vaddps => (F::Add, 32, false),
        Addpd | Vaddpd => (F::Add, 64, false),
        Subps | Vsubps => (F::Subtract, 32, false),
        Subpd | Vsubpd => (F::Subtract, 64, false),
        Mulps | Vmulps => (F::Multiply, 32, false),
        Mulpd | Vmulpd => (F::Multiply, 64, false),
        Divps | Vdivps => (F::Divide, 32, false),
        Divpd | Vdivpd => (F::Divide, 64, false),
        Minps | Vminps => (F::Minimum, 32, false),
        Minpd | Vminpd => (F::Minimum, 64, false),
        Maxps | Vmaxps => (F::Maximum, 32, false),
        Maxpd | Vmaxpd => (F::Maximum, 64, false),
        Sqrtps | Vsqrtps => (F::SquareRoot, 32, false),
        Sqrtpd | Vsqrtpd => (F::SquareRoot, 64, false),
        Addsubps | Vaddsubps => (F::AddSubtract, 32, false),
        Addsubpd | Vaddsubpd => (F::AddSubtract, 64, false),
        Haddps | Vhaddps => (F::HorizontalAdd, 32, false),
        Haddpd | Vhaddpd => (F::HorizontalAdd, 64, false),
        Hsubps | Vhsubps => (F::HorizontalSubtract, 32, false),
        Hsubpd | Vhsubpd => (F::HorizontalSubtract, 64, false),
        Rcpps | Vrcpps => (F::Reciprocal, 32, false),
        Rsqrtps | Vrsqrtps => (F::ReciprocalSquareRoot, 32, false),
        Roundps | Vroundps => (F::Round, 32, false),
        Roundpd | Vroundpd => (F::Round, 64, false),
        // Scalar: legacy rcp/rsqrt/round (not in x86_simd::lift_float) and all VEX scalar forms.
        Rcpss => (F::Reciprocal, 32, true),
        Rsqrtss => (F::ReciprocalSquareRoot, 32, true),
        Roundss => (F::Round, 32, true),
        Roundsd => (F::Round, 64, true),
        Vaddss if vex => (F::Add, 32, true),
        Vaddsd if vex => (F::Add, 64, true),
        Vsubss if vex => (F::Subtract, 32, true),
        Vsubsd if vex => (F::Subtract, 64, true),
        Vmulss if vex => (F::Multiply, 32, true),
        Vmulsd if vex => (F::Multiply, 64, true),
        Vdivss if vex => (F::Divide, 32, true),
        Vdivsd if vex => (F::Divide, 64, true),
        Vminss if vex => (F::Minimum, 32, true),
        Vminsd if vex => (F::Minimum, 64, true),
        Vmaxss if vex => (F::Maximum, 32, true),
        Vmaxsd if vex => (F::Maximum, 64, true),
        Vsqrtss if vex => (F::SquareRoot, 32, true),
        Vsqrtsd if vex => (F::SquareRoot, 64, true),
        Vrcpss if vex => (F::Reciprocal, 32, true),
        Vrsqrtss if vex => (F::ReciprocalSquareRoot, 32, true),
        Vroundss if vex => (F::Round, 32, true),
        Vroundsd if vex => (F::Round, 64, true),
        _ => return None,
    })
}

// --- Register, memory and value helpers ---

fn xmm_slice(index: usize, low_bit: u8, bits: u8) -> RegisterSlice {
    RegisterSlice {
        root: XMM_ROOTS[index].into(),
        low_bit,
        bits,
    }
}

fn ymmh_slice(index: usize) -> RegisterSlice {
    RegisterSlice {
        root: YMMH_ROOTS[index].into(),
        low_bit: 0,
        bits: 128,
    }
}

fn xmm_loc(index: usize) -> Location {
    Location::Register {
        slice: xmm_slice(index, 0, 128),
    }
}

fn ymmh_loc(index: usize) -> Location {
    Location::Register {
        slice: ymmh_slice(index),
    }
}

fn read_xmm(index: usize) -> Value {
    read(xmm_loc(index))
}

fn read_ymmh(index: usize) -> Value {
    read(ymmh_loc(index))
}

fn mxcsr_loc() -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: "mxcsr".into(),
            low_bit: 0,
            bits: 64,
        },
    }
}

fn mxcsr_status_loc() -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: "mxcsr_status".into(),
            low_bit: 0,
            bits: 64,
        },
    }
}

fn write_loc(destination: Location, value: Value, zero_extend_upper: bool) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper,
    }
}

fn write_xmm(index: usize, value: Value) -> Effect {
    write_loc(xmm_loc(index), value, false)
}

fn write_ymmh(index: usize, value: Value) -> Effect {
    write_loc(ymmh_loc(index), value, false)
}

fn zero_ymmh(index: usize) -> Effect {
    write_ymmh(
        index,
        Value::Constant {
            value: 0,
            bits: 128,
        },
    )
}

fn zext(value: Value, bits: u16) -> Value {
    Value::Extend {
        value: Box::new(value),
        bits,
        signed: false,
    }
}

fn const_u128(lo: u64, hi: u64) -> Value {
    if hi == 0 {
        Value::Constant {
            value: lo,
            bits: 128,
        }
    } else {
        let shifted = binary(
            BinaryOp::ShiftLeft,
            Value::Constant {
                value: hi,
                bits: 128,
            },
            Value::Constant {
                value: 64,
                bits: 128,
            },
            128,
        );
        if lo == 0 {
            shifted
        } else {
            binary(
                BinaryOp::Or,
                shifted,
                Value::Constant {
                    value: lo,
                    bits: 128,
                },
                128,
            )
        }
    }
}

fn intrinsic(op: X86IntrinsicOp, operands: Vec<Value>) -> Value {
    Value::X86Intrinsic { op, operands }
}

fn vec_reg(instruction: &Instruction, op_index: u32) -> Option<(usize, bool)> {
    if instruction.op_kind(op_index) != OpKind::Register {
        return None;
    }
    let reg = instruction.op_register(op_index);
    let wide = if reg.is_xmm() {
        false
    } else if reg.is_ymm() {
        true
    } else {
        return None;
    };
    let index = reg.number();
    (index < 16).then_some((index, wide))
}

fn offset_address(address: &EffectiveAddress, offset: i64) -> Option<EffectiveAddress> {
    let mut parts = address.clone().into_parts();
    if let Some(abs) = parts.absolute {
        parts.absolute = Some(abs.checked_add_signed(offset)?);
    } else {
        parts.displacement = parts.displacement.checked_add(offset)?;
    }
    Some(EffectiveAddress::from(parts))
}

fn mem_loc(instruction: &Instruction, bits: u16, offset: i64) -> Option<Location> {
    let base = effective_address_with_absolute(instruction, true)?;
    let address = if offset == 0 {
        base
    } else {
        offset_address(&base, offset)?
    };
    Some(Location::Memory { address, bits })
}

/// Read the low (and optionally high) 128-bit half of a vector register or
/// memory operand.
fn read_vec(
    instruction: &Instruction,
    op_index: u32,
    wide: bool,
) -> Option<(Value, Option<Value>)> {
    match instruction.op_kind(op_index) {
        OpKind::Register => {
            let (index, is_ymm) = vec_reg(instruction, op_index)?;
            if is_ymm != wide {
                return None;
            }
            Some((read_xmm(index), wide.then(|| read_ymmh(index))))
        }
        OpKind::Memory => {
            let lo = read(mem_loc(instruction, 128, 0)?);
            let hi = if wide {
                Some(read(mem_loc(instruction, 128, 16)?))
            } else {
                None
            };
            Some((lo, hi))
        }
        _ => None,
    }
}

/// Read a scalar/narrow operand (register slice or memory) of `bits` width.
fn read_narrow(instruction: &Instruction, op_index: u32, bits: u8) -> Option<Value> {
    match instruction.op_kind(op_index) {
        OpKind::Register => {
            let reg = instruction.op_register(op_index);
            if reg.is_xmm() && reg.number() < 32 {
                Some(read(Location::Register {
                    slice: xmm_slice(reg.number(), 0, bits),
                }))
            } else {
                let mut slice = register_slice(reg)?;
                if slice.low_bit != 0 || slice.bits < bits {
                    return None;
                }
                slice.bits = bits;
                Some(read(Location::Register { slice }))
            }
        }
        OpKind::Memory => Some(read(mem_loc(instruction, u16::from(bits), 0)?)),
        _ => None,
    }
}

/// Read a scalar floating-point source (XMM register or 32/64-bit memory
/// zero-extended to 128 bits).
fn read_scalar_fp_128(instruction: &Instruction, op_index: u32, lane: u8) -> Option<Value> {
    match instruction.op_kind(op_index) {
        OpKind::Register => {
            let (index, wide) = vec_reg(instruction, op_index)?;
            (!wide).then(|| read_xmm(index))
        }
        OpKind::Memory => Some(zext(read(mem_loc(instruction, u16::from(lane), 0)?), 128)),
        _ => None,
    }
}

fn imm8(instruction: &Instruction, op_index: u32) -> Option<u8> {
    (instruction.op_kind(op_index) == OpKind::Immediate8).then(|| instruction.immediate8())
}

fn imm8_val(imm: u8) -> Value {
    Value::Constant {
        value: u64::from(imm),
        bits: 8,
    }
}

/// Finish a vector write to destination `dst`: writes `xmm` and either `ymmh`
/// (256-bit) or zeroes `ymmh` (VEX.128), or leaves `ymmh` untouched (legacy).
/// On AVX-512 CPUs every VEX write to xmm/ymm0..15 also zeroes bits 256..511
/// (`zmm2_` and `zmm3_`).
fn finish_vec(dst: usize, vex: bool, lo: Value, hi: Option<Value>) -> Vec<Effect> {
    let mut effects = Vec::with_capacity(if vex { 4 } else { 2 });
    effects.push(write_xmm(dst, lo));
    if let Some(hi) = hi {
        effects.push(write_ymmh(dst, hi));
    } else if vex {
        effects.push(zero_ymmh(dst));
    }
    if vex {
        let zero = Value::Constant {
            value: 0,
            bits: 128,
        };
        effects.push(write_loc(zmm2_loc(dst), zero.clone(), false));
        effects.push(write_loc(zmm3_loc(dst), zero, false));
    }
    effects
}

// --- Instruction-family lifters ---

fn lift_vzeroupper() -> Vec<Effect> {
    let mut effects = Vec::with_capacity(48);
    let zero = Value::Constant {
        value: 0,
        bits: 128,
    };
    for i in 0..16 {
        effects.push(zero_ymmh(i));
        effects.push(write_loc(zmm2_loc(i), zero.clone(), false));
        effects.push(write_loc(zmm3_loc(i), zero.clone(), false));
    }
    effects
}

fn lift_vzeroall() -> Vec<Effect> {
    let mut effects = Vec::with_capacity(64);
    let zero = Value::Constant {
        value: 0,
        bits: 128,
    };
    for i in 0..16 {
        effects.push(write_xmm(i, zero.clone()));
        effects.push(zero_ymmh(i));
        effects.push(write_loc(zmm2_loc(i), zero.clone(), false));
        effects.push(write_loc(zmm3_loc(i), zero.clone(), false));
    }
    effects
}

fn lift_stmxcsr(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 1 || instruction.op0_kind() != OpKind::Memory {
        return None;
    }
    let ctrl = binary(
        BinaryOp::And,
        read(Location::Register {
            slice: RegisterSlice {
                root: "mxcsr".into(),
                low_bit: 0,
                bits: 32,
            },
        }),
        Value::Constant {
            value: 0xffff_ffc0,
            bits: 32,
        },
        32,
    );
    let flags = binary(
        BinaryOp::And,
        read(Location::Register {
            slice: RegisterSlice {
                root: "mxcsr_status".into(),
                low_bit: 0,
                bits: 32,
            },
        }),
        Value::Constant {
            value: 0x3f,
            bits: 32,
        },
        32,
    );
    let combined = binary(BinaryOp::Or, ctrl, flags, 32);
    Some(vec![write_loc(
        mem_loc(instruction, 32, 0)?,
        combined,
        false,
    )])
}

fn lift_ldmxcsr(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 1 || instruction.op0_kind() != OpKind::Memory {
        return None;
    }
    let loaded = zext(read(mem_loc(instruction, 32, 0)?), 64);
    let ctrl = binary(
        BinaryOp::And,
        loaded.clone(),
        Value::Constant {
            value: 0xffff_ffc0,
            bits: 64,
        },
        64,
    );
    let flags = binary(
        BinaryOp::And,
        loaded,
        Value::Constant {
            value: 0x3f,
            bits: 64,
        },
        64,
    );
    Some(vec![
        write_loc(mxcsr_loc(), ctrl, false),
        write_loc(mxcsr_status_loc(), flags, false),
    ])
}

fn lift_vector_move(instruction: &Instruction, vex: bool) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    match (instruction.op0_kind(), instruction.op1_kind()) {
        (OpKind::Register, OpKind::Register | OpKind::Memory) => {
            let (dst, wide) = vec_reg(instruction, 0)?;
            let (lo, hi) = read_vec(instruction, 1, wide)?;
            Some(finish_vec(dst, vex, lo, hi))
        }
        (OpKind::Memory, OpKind::Register) => {
            let (src, wide) = vec_reg(instruction, 1)?;
            if wide {
                let address = effective_address_with_absolute(instruction, true)?;
                if address.segment.is_some() {
                    return None;
                }
                return Some(vec![Effect::StorePair {
                    address,
                    element_bits: 128,
                    first: read_xmm(src),
                    second: Box::new(read_ymmh(src)),
                }]);
            }
            Some(vec![write_loc(
                mem_loc(instruction, 128, 0)?,
                read_xmm(src),
                false,
            )])
        }
        _ => None,
    }
}

fn lift_vex_mov_dq(instruction: &Instruction, bits: u8) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    match (instruction.op0_kind(), instruction.op1_kind()) {
        (OpKind::Register, OpKind::Register | OpKind::Memory) => {
            if let Some((dst, wide)) = vec_reg(instruction, 0) {
                if wide {
                    return None;
                }
                let src = read_narrow(instruction, 1, bits)?;
                return Some(finish_vec(dst, true, zext(src, 128), None));
            }
            let slice = register_slice(instruction.op0_register())
                .filter(|s| s.bits == bits && s.low_bit == 0)?;
            let (src, wide) = vec_reg(instruction, 1)?;
            if wide {
                return None;
            }
            let dest = Location::Register { slice };
            let zext_gpr = zero_extends(&dest);
            Some(vec![write_loc(
                dest,
                read(Location::Register {
                    slice: xmm_slice(src, 0, bits),
                }),
                zext_gpr,
            )])
        }
        (OpKind::Memory, OpKind::Register) => {
            let (src, wide) = vec_reg(instruction, 1)?;
            if wide {
                return None;
            }
            Some(vec![write_loc(
                mem_loc(instruction, u16::from(bits), 0)?,
                read(Location::Register {
                    slice: xmm_slice(src, 0, bits),
                }),
                false,
            )])
        }
        _ => None,
    }
}

fn lift_vex_mov_scalar_fp(instruction: &Instruction, bits: u8) -> Option<Vec<Effect>> {
    match instruction.op_count() {
        2 => match (instruction.op0_kind(), instruction.op1_kind()) {
            (OpKind::Register, OpKind::Memory) => {
                let (dst, wide) = vec_reg(instruction, 0)?;
                if wide {
                    return None;
                }
                let src = read(mem_loc(instruction, u16::from(bits), 0)?);
                Some(finish_vec(dst, true, zext(src, 128), None))
            }
            (OpKind::Memory, OpKind::Register) => {
                let (src, wide) = vec_reg(instruction, 1)?;
                if wide {
                    return None;
                }
                Some(vec![write_loc(
                    mem_loc(instruction, u16::from(bits), 0)?,
                    read(Location::Register {
                        slice: xmm_slice(src, 0, bits),
                    }),
                    false,
                )])
            }
            _ => None,
        },
        3 => {
            let (dst, wide0) = vec_reg(instruction, 0)?;
            let (s1, wide1) = vec_reg(instruction, 1)?;
            let (s2, wide2) = vec_reg(instruction, 2)?;
            if wide0 || wide1 || wide2 {
                return None;
            }
            let keep_mask = if bits == 32 {
                const_u128(!0u64 << 32, !0u64)
            } else {
                const_u128(0, !0u64)
            };
            let upper = binary(BinaryOp::And, read_xmm(s1), keep_mask, 128);
            let low = zext(
                read(Location::Register {
                    slice: xmm_slice(s2, 0, bits),
                }),
                128,
            );
            Some(finish_vec(
                dst,
                true,
                binary(BinaryOp::Or, upper, low, 128),
                None,
            ))
        }
        _ => None,
    }
}

fn lift_vex_half_move(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Mnemonic::*;
    match instruction.op_count() {
        2 => {
            if instruction.op0_kind() != OpKind::Memory {
                return None;
            }
            let (src, wide) = vec_reg(instruction, 1)?;
            if wide {
                return None;
            }
            let low_bit = if matches!(instruction.mnemonic(), Vmovhps | Vmovhpd) {
                64
            } else {
                0
            };
            Some(vec![write_loc(
                mem_loc(instruction, 64, 0)?,
                read(Location::Register {
                    slice: xmm_slice(src, low_bit, 64),
                }),
                false,
            )])
        }
        3 => {
            let (dst, wide0) = vec_reg(instruction, 0)?;
            let (s1, wide1) = vec_reg(instruction, 1)?;
            if wide0 || wide1 {
                return None;
            }
            let (lo64, hi64) = match instruction.mnemonic() {
                Vmovhlps => {
                    let (s2, wide2) = vec_reg(instruction, 2)?;
                    if wide2 {
                        return None;
                    }
                    (
                        read(Location::Register {
                            slice: xmm_slice(s2, 64, 64),
                        }),
                        read(Location::Register {
                            slice: xmm_slice(s1, 64, 64),
                        }),
                    )
                }
                Vmovlhps => {
                    let (s2, wide2) = vec_reg(instruction, 2)?;
                    if wide2 {
                        return None;
                    }
                    (
                        read(Location::Register {
                            slice: xmm_slice(s1, 0, 64),
                        }),
                        read(Location::Register {
                            slice: xmm_slice(s2, 0, 64),
                        }),
                    )
                }
                Vmovhps | Vmovhpd => (
                    read(Location::Register {
                        slice: xmm_slice(s1, 0, 64),
                    }),
                    read(mem_loc(instruction, 64, 0)?),
                ),
                Vmovlps | Vmovlpd => (
                    read(mem_loc(instruction, 64, 0)?),
                    read(Location::Register {
                        slice: xmm_slice(s1, 64, 64),
                    }),
                ),
                _ => return None,
            };
            let hi_shifted = binary(
                BinaryOp::ShiftLeft,
                zext(hi64, 128),
                Value::Constant {
                    value: 64,
                    bits: 128,
                },
                128,
            );
            let combined = binary(BinaryOp::Or, hi_shifted, zext(lo64, 128), 128);
            Some(finish_vec(dst, true, combined, None))
        }
        _ => None,
    }
}

fn lift_vinsert128(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 4 {
        return None;
    }
    let (dst, wide0) = vec_reg(instruction, 0)?;
    let (s1, wide1) = vec_reg(instruction, 1)?;
    if !wide0 || !wide1 {
        return None;
    }
    let (s2, _) = read_vec(instruction, 2, false)?;
    let imm = imm8(instruction, 3)?;
    let (lo, hi) = if imm & 1 == 0 {
        (s2, read_ymmh(s1))
    } else {
        (read_xmm(s1), s2)
    };
    Some(finish_vec(dst, true, lo, Some(hi)))
}

fn lift_vextract128(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (src, wide) = vec_reg(instruction, 1)?;
    if !wide {
        return None;
    }
    let imm = imm8(instruction, 2)?;
    let half = if imm & 1 == 0 {
        read_xmm(src)
    } else {
        read_ymmh(src)
    };
    match instruction.op0_kind() {
        OpKind::Register => {
            let (dst, wide_dst) = vec_reg(instruction, 0)?;
            if wide_dst {
                return None;
            }
            Some(finish_vec(dst, true, half, None))
        }
        OpKind::Memory => Some(vec![write_loc(mem_loc(instruction, 128, 0)?, half, false)]),
        _ => None,
    }
}

fn lift_vperm2x128(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 4 {
        return None;
    }
    let (dst, wide0) = vec_reg(instruction, 0)?;
    let (s1, wide1) = vec_reg(instruction, 1)?;
    if !wide0 || !wide1 {
        return None;
    }
    let (s2_lo, s2_hi) = read_vec(instruction, 2, true)?;
    let s2_hi = s2_hi?;
    let imm = imm8(instruction, 3)?;
    let pick = |ctrl: u8| -> Value {
        if ctrl & 8 != 0 {
            Value::Constant {
                value: 0,
                bits: 128,
            }
        } else {
            match ctrl & 3 {
                0 => read_xmm(s1),
                1 => read_ymmh(s1),
                2 => s2_lo.clone(),
                _ => s2_hi.clone(),
            }
        }
    };
    let lo = pick(imm & 0xf);
    let hi = pick((imm >> 4) & 0xf);
    Some(finish_vec(dst, true, lo, Some(hi)))
}

fn lift_vbroadcast128(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 || instruction.op1_kind() != OpKind::Memory {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    if !wide {
        return None;
    }
    let loaded = read(mem_loc(instruction, 128, 0)?);
    Some(finish_vec(dst, true, loaded.clone(), Some(loaded)))
}

fn lift_vex_logic(instruction: &Instruction, op: BinaryOp) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    let (a_lo, a_hi) = read_vec(instruction, 1, wide)?;
    let (b_lo, b_hi) = read_vec(instruction, 2, wide)?;
    let lo = binary(op, a_lo, b_lo, 128);
    let hi = match (a_hi, b_hi) {
        (Some(a), Some(b)) => Some(binary(op, a, b, 128)),
        _ => None,
    };
    Some(finish_vec(dst, true, lo, hi))
}

fn lift_vex_byte_shift(instruction: &Instruction, op: BinaryOp) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    let (s_lo, s_hi) = read_vec(instruction, 1, wide)?;
    let count = imm8(instruction, 2)?;
    let shift_half = |half: Value| -> Value {
        if count > 15 {
            Value::Constant {
                value: 0,
                bits: 128,
            }
        } else if count == 0 {
            half
        } else {
            binary(
                op,
                half,
                Value::Constant {
                    value: u64::from(count) * 8,
                    bits: 128,
                },
                128,
            )
        }
    };
    let lo = shift_half(s_lo);
    let hi = s_hi.map(shift_half);
    Some(finish_vec(dst, true, lo, hi))
}

fn lift_vex_pextr(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Mnemonic::*;
    if instruction.op_count() != 3 {
        return None;
    }
    let (src, wide) = vec_reg(instruction, 1)?;
    if wide {
        return None;
    }
    let lane_bits: u8 = match instruction.mnemonic() {
        Vpextrb => 8,
        Vpextrw => 16,
        Vpextrd | Vextractps => 32,
        Vpextrq => 64,
        _ => return None,
    };
    let count = 128 / lane_bits;
    let lane = imm8(instruction, 2)? % count;
    let extracted = read(Location::Register {
        slice: xmm_slice(src, lane * lane_bits, lane_bits),
    });
    match instruction.op0_kind() {
        OpKind::Register => {
            let slice = register_slice(instruction.op0_register())?;
            if slice.low_bit != 0 || slice.bits < lane_bits {
                return None;
            }
            let value = if slice.bits > lane_bits {
                zext(extracted, u16::from(slice.bits))
            } else {
                extracted
            };
            let dest = Location::Register { slice };
            let zext_gpr = zero_extends(&dest);
            Some(vec![write_loc(dest, value, zext_gpr)])
        }
        OpKind::Memory => Some(vec![write_loc(
            mem_loc(instruction, u16::from(lane_bits), 0)?,
            extracted,
            false,
        )]),
        _ => None,
    }
}

fn lift_ptest(instruction: &Instruction, vex: bool, sign_lane: Option<u8>) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let (s0, wide) = vec_reg(instruction, 0)?;
    if wide && !vex {
        return None;
    }
    let (a_lo, a_hi) = (read_xmm(s0), wide.then(|| read_ymmh(s0)));
    let (b_lo, b_hi) = read_vec(instruction, 1, wide)?;
    let andn_op = X86IntrinsicOp::AndNot {
        float: false,
        lane: 128,
    };
    let mut left = binary(BinaryOp::And, a_lo.clone(), b_lo.clone(), 128);
    let mut right = intrinsic(andn_op, vec![a_lo, b_lo]);
    if let (Some(ah), Some(bh)) = (a_hi, b_hi) {
        let hi_and = binary(BinaryOp::And, ah.clone(), bh.clone(), 128);
        let hi_andn = intrinsic(andn_op, vec![ah, bh]);
        left = binary(BinaryOp::Or, left, hi_and, 128);
        right = binary(BinaryOp::Or, right, hi_andn, 128);
    }
    if let Some(lane) = sign_lane {
        let sign_mask = if lane == 32 {
            const_u128(0x8000_0000_8000_0000, 0x8000_0000_8000_0000)
        } else {
            const_u128(0x8000_0000_0000_0000, 0x8000_0000_0000_0000)
        };
        left = binary(BinaryOp::And, left, sign_mask.clone(), 128);
        right = binary(BinaryOp::And, right, sign_mask, 128);
    }
    Some(vec![Effect::Flags {
        op: BinaryOp::And,
        rule: FlagRule::X86VectorTest,
        left,
        right,
        bits: 128,
    }])
}

fn lift_movemask(instruction: &Instruction, lane: u8) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let dst_slice = register_slice(instruction.op0_register())?;
    if dst_slice.low_bit != 0 || !matches!(dst_slice.bits, 32 | 64) {
        return None;
    }
    let (src, wide) = vec_reg(instruction, 1)?;
    let op = X86IntrinsicOp::MoveMask { lane };
    let lo = intrinsic(op, vec![read_xmm(src)]);
    let result32 = if wide {
        let hi = intrinsic(op, vec![read_ymmh(src)]);
        let shift = u64::from(128 / lane);
        binary(
            BinaryOp::Or,
            lo,
            binary(
                BinaryOp::ShiftLeft,
                hi,
                Value::Constant {
                    value: shift,
                    bits: 32,
                },
                32,
            ),
            32,
        )
    } else {
        lo
    };
    let value = if dst_slice.bits == 64 {
        zext(result32, 64)
    } else {
        result32
    };
    let dest = Location::Register { slice: dst_slice };
    let zext_gpr = zero_extends(&dest);
    Some(vec![write_loc(dest, value, zext_gpr)])
}

fn lift_lane_shift(
    instruction: &Instruction,
    vex: bool,
    shift: X86Shift,
    lane: u8,
) -> Option<Vec<Effect>> {
    let expected_ops = if vex { 3 } else { 2 };
    if instruction.op_count() != expected_ops {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    let (src_idx, count_idx) = if vex { (1, 2) } else { (0, 1) };
    let (a_lo, a_hi) = read_vec(instruction, src_idx, wide)?;
    if instruction.op_kind(count_idx) == OpKind::Immediate8 {
        let imm = imm8_val(imm8(instruction, count_idx)?);
        let op = X86IntrinsicOp::ShiftImmediate { shift, lane };
        let lo = intrinsic(op, vec![a_lo, imm.clone()]);
        let hi = a_hi.map(|a| intrinsic(op, vec![a, imm]));
        return Some(finish_vec(dst, vex, lo, hi));
    }
    // Count operand is always 128-bit XMM or m128, even for VEX.256.
    let (count, _) = read_vec(instruction, count_idx, false)?;
    let op = X86IntrinsicOp::ShiftByCount { shift, lane };
    let lo = intrinsic(op, vec![a_lo, count.clone()]);
    let hi = a_hi.map(|a| intrinsic(op, vec![a, count]));
    Some(finish_vec(dst, vex, lo, hi))
}

fn lift_unary_intrinsic(
    instruction: &Instruction,
    vex: bool,
    op: X86IntrinsicOp,
) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    let (s_lo, s_hi) = read_vec(instruction, 1, wide)?;
    let lo = intrinsic(op, vec![s_lo]);
    let hi = s_hi.map(|s| intrinsic(op, vec![s]));
    Some(finish_vec(dst, vex, lo, hi))
}

fn lift_binary_intrinsic(
    instruction: &Instruction,
    vex: bool,
    op: X86IntrinsicOp,
) -> Option<Vec<Effect>> {
    let expected_ops = if vex { 3 } else { 2 };
    if instruction.op_count() != expected_ops {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    let (a_idx, b_idx) = if vex { (1, 2) } else { (0, 1) };
    let (a_lo, a_hi) = read_vec(instruction, a_idx, wide)?;
    let (b_lo, b_hi) = read_vec(instruction, b_idx, wide)?;
    let lo = intrinsic(op, vec![a_lo, b_lo]);
    let hi = match (a_hi, b_hi) {
        (Some(a), Some(b)) => Some(intrinsic(op, vec![a, b])),
        _ => None,
    };
    Some(finish_vec(dst, vex, lo, hi))
}

fn lift_binary_imm_intrinsic(
    instruction: &Instruction,
    vex: bool,
    op: X86IntrinsicOp,
) -> Option<Vec<Effect>> {
    let expected_ops = if vex { 4 } else { 3 };
    if instruction.op_count() != expected_ops {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    let (a_idx, b_idx, imm_idx) = if vex { (1, 2, 3) } else { (0, 1, 2) };
    let (a_lo, a_hi) = read_vec(instruction, a_idx, wide)?;
    let (b_lo, b_hi) = read_vec(instruction, b_idx, wide)?;
    let imm = imm8_val(imm8(instruction, imm_idx)?);
    let lo = intrinsic(op, vec![a_lo, b_lo, imm.clone()]);
    let hi = match (a_hi, b_hi) {
        (Some(a), Some(b)) => Some(intrinsic(op, vec![a, b, imm])),
        _ => None,
    };
    Some(finish_vec(dst, vex, lo, hi))
}

fn lift_unpack(
    instruction: &Instruction,
    vex: bool,
    high: bool,
    lane: u8,
    float: bool,
) -> Option<Vec<Effect>> {
    lift_binary_intrinsic(
        instruction,
        vex,
        X86IntrinsicOp::Unpack { high, lane, float },
    )
}

fn lift_imm_shuffle(
    instruction: &Instruction,
    vex: bool,
    shuffle: X86ImmediateShuffle,
) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    let (s_lo, s_hi) = read_vec(instruction, 1, wide)?;
    let imm = imm8_val(imm8(instruction, 2)?);
    let op = X86IntrinsicOp::ShuffleImmediate { shuffle };
    let lo = intrinsic(op, vec![s_lo, imm.clone()]);
    let hi = s_hi.map(|s| intrinsic(op, vec![s, imm]));
    Some(finish_vec(dst, vex, lo, hi))
}

fn lift_blendv(instruction: &Instruction, vex: bool, lane: u8, float: bool) -> Option<Vec<Effect>> {
    let (dst, wide) = vec_reg(instruction, 0)?;
    let op = X86IntrinsicOp::BlendVariable { lane, float };
    if vex {
        if instruction.op_count() != 4 {
            return None;
        }
        let (a_lo, a_hi) = read_vec(instruction, 1, wide)?;
        let (b_lo, b_hi) = read_vec(instruction, 2, wide)?;
        let (m_lo, m_hi) = read_vec(instruction, 3, wide)?;
        let lo = intrinsic(op, vec![a_lo, b_lo, m_lo]);
        let hi = match (a_hi, b_hi, m_hi) {
            (Some(a), Some(b), Some(m)) => Some(intrinsic(op, vec![a, b, m])),
            _ => None,
        };
        return Some(finish_vec(dst, true, lo, hi));
    }
    if wide || !matches!(instruction.op_count(), 2 | 3) {
        return None;
    }
    let a = read_xmm(dst);
    let (b, _) = read_vec(instruction, 1, false)?;
    let mask = if instruction.op_count() == 3 {
        let (m, _) = read_vec(instruction, 2, false)?;
        m
    } else {
        read_xmm(0)
    };
    Some(finish_vec(
        dst,
        false,
        intrinsic(op, vec![a, b, mask]),
        None,
    ))
}

fn lift_movddup(instruction: &Instruction, vex: bool) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    let op = X86IntrinsicOp::Broadcast {
        lane: 64,
        float: true,
    };
    if !wide {
        let low = read_narrow(instruction, 1, 64)?;
        return Some(finish_vec(dst, vex, intrinsic(op, vec![low]), None));
    }
    // VEX.256 VMOVDDUP: lane 0 of each 128-bit half is duplicated across that half.
    let (s_lo, s_hi) = match instruction.op1_kind() {
        OpKind::Register => {
            let (src, src_wide) = vec_reg(instruction, 1)?;
            if !src_wide {
                return None;
            }
            (
                read(Location::Register {
                    slice: xmm_slice(src, 0, 64),
                }),
                read(Location::Register {
                    slice: RegisterSlice {
                        root: YMMH_ROOTS[src].into(),
                        low_bit: 0,
                        bits: 64,
                    },
                }),
            )
        }
        OpKind::Memory => (
            read(mem_loc(instruction, 64, 0)?),
            read(mem_loc(instruction, 64, 16)?),
        ),
        _ => return None,
    };
    Some(finish_vec(
        dst,
        true,
        intrinsic(op, vec![s_lo]),
        Some(intrinsic(op, vec![s_hi])),
    ))
}

fn lift_broadcast(instruction: &Instruction, lane: u8, float: bool) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    let scalar = read_narrow(instruction, 1, lane)?;
    let op = X86IntrinsicOp::Broadcast { lane, float };
    let val = intrinsic(op, vec![scalar]);
    Some(finish_vec(dst, true, val.clone(), wide.then_some(val)))
}

fn lift_extend(
    instruction: &Instruction,
    vex: bool,
    signed: bool,
    from: u8,
    to: u8,
) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    let half_bits: u8 = u8::try_from(u32::from(from) * 128 / u32::from(to)).ok()?;
    let half_bytes = i64::from(half_bits / 8);
    let op = X86IntrinsicOp::Extend { signed, from, to };
    let (lo_in, hi_in) = match instruction.op1_kind() {
        OpKind::Register => {
            let (src, src_wide) = vec_reg(instruction, 1)?;
            if src_wide {
                return None;
            }
            let lo = read(Location::Register {
                slice: xmm_slice(src, 0, half_bits),
            });
            let hi = wide.then(|| {
                read(Location::Register {
                    slice: xmm_slice(src, half_bits, half_bits),
                })
            });
            (lo, hi)
        }
        OpKind::Memory => {
            let lo = read(mem_loc(instruction, u16::from(half_bits), 0)?);
            let hi = if wide {
                Some(read(mem_loc(
                    instruction,
                    u16::from(half_bits),
                    half_bytes,
                )?))
            } else {
                None
            };
            (lo, hi)
        }
        _ => return None,
    };
    let lo = intrinsic(op, vec![lo_in]);
    let hi = hi_in.map(|h| intrinsic(op, vec![h]));
    Some(finish_vec(dst, vex, lo, hi))
}

fn lift_pinsr(instruction: &Instruction, vex: bool, lane: u8) -> Option<Vec<Effect>> {
    let expected_ops = if vex { 4 } else { 3 };
    if instruction.op_count() != expected_ops {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    if wide {
        return None;
    }
    let (a_idx, val_idx, imm_idx) = if vex { (1, 2, 3) } else { (0, 1, 2) };
    let (a_reg, a_wide) = vec_reg(instruction, a_idx)?;
    if a_wide {
        return None;
    }
    let val = read_narrow(instruction, val_idx, lane)?;
    let imm = imm8_val(imm8(instruction, imm_idx)?);
    let res = intrinsic(
        X86IntrinsicOp::Insert { lane },
        vec![read_xmm(a_reg), val, imm],
    );
    Some(finish_vec(dst, vex, res, None))
}

fn lift_insertps(instruction: &Instruction, vex: bool) -> Option<Vec<Effect>> {
    let expected_ops = if vex { 4 } else { 3 };
    if instruction.op_count() != expected_ops {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    if wide {
        return None;
    }
    let (a_idx, b_idx, imm_idx) = if vex { (1, 2, 3) } else { (0, 1, 2) };
    let (a_reg, a_wide) = vec_reg(instruction, a_idx)?;
    if a_wide {
        return None;
    }
    let from_mem = instruction.op_kind(b_idx) == OpKind::Memory;
    let b = read_scalar_fp_128(instruction, b_idx, 32)?;
    let mut imm = imm8(instruction, imm_idx)?;
    // Per SDM, when SRC is m32, Count_S (imm8[7:6]) is ignored and the loaded
    // float is used as lane 0.
    if from_mem {
        imm &= 0x3f;
    }
    let res = intrinsic(
        X86IntrinsicOp::InsertFloat,
        vec![read_xmm(a_reg), b, imm8_val(imm)],
    );
    Some(finish_vec(dst, vex, res, None))
}

fn lift_vperm4x64(instruction: &Instruction, float: bool) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    if !wide {
        return None;
    }
    let (s_lo, s_hi) = read_vec(instruction, 1, true)?;
    let s_hi = s_hi?;
    let imm = imm8_val(imm8(instruction, 2)?);
    let lo = intrinsic(
        X86IntrinsicOp::Permute4x64 { high: false, float },
        vec![s_lo.clone(), s_hi.clone(), imm.clone()],
    );
    let hi = intrinsic(
        X86IntrinsicOp::Permute4x64 { high: true, float },
        vec![s_lo, s_hi, imm],
    );
    Some(finish_vec(dst, true, lo, Some(hi)))
}

fn lift_vpermvar8x32(instruction: &Instruction, float: bool) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    if !wide {
        return None;
    }
    let (idx_lo, idx_hi) = read_vec(instruction, 1, true)?;
    let idx_hi = idx_hi?;
    let (s_lo, s_hi) = read_vec(instruction, 2, true)?;
    let s_hi = s_hi?;
    let lo = intrinsic(
        X86IntrinsicOp::PermuteVar8x32 { high: false, float },
        vec![idx_lo, s_lo.clone(), s_hi.clone()],
    );
    let hi = intrinsic(
        X86IntrinsicOp::PermuteVar8x32 { high: true, float },
        vec![idx_hi, s_lo, s_hi],
    );
    Some(finish_vec(dst, true, lo, Some(hi)))
}

fn lift_vex_comi(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Mnemonic::*;
    if instruction.op_count() != 2 {
        return None;
    }
    let (op, bits) = match instruction.mnemonic() {
        Vcomiss => (X86FloatOp::CompareOrdered, 32),
        Vcomisd => (X86FloatOp::CompareOrdered, 64),
        Vucomiss => (X86FloatOp::CompareUnordered, 32),
        Vucomisd => (X86FloatOp::CompareUnordered, 64),
        _ => return None,
    };
    let (dst, wide) = vec_reg(instruction, 0)?;
    if wide {
        return None;
    }
    let source = read_narrow(instruction, 1, bits as u8)?;
    Some(vec![Effect::X86Float {
        op,
        bits,
        integer_bits: None,
        register: xmm_slice(dst, 0, 128),
        source,
    }])
}

fn lift_vex_convert(instruction: &Instruction, schema_version: u32) -> Option<Vec<Effect>> {
    use Code::*;
    use X86FloatOp::*;
    let (op, bits, integer_bits) = match instruction.code() {
        VEX_Vcvtss2si_r32_xmmm32 => (ToSigned, 32, Some(32)),
        VEX_Vcvtss2si_r64_xmmm32 => (ToSigned, 32, Some(64)),
        VEX_Vcvtsd2si_r32_xmmm64 => (ToSigned, 64, Some(32)),
        VEX_Vcvtsd2si_r64_xmmm64 => (ToSigned, 64, Some(64)),
        VEX_Vcvttss2si_r32_xmmm32 => (ToSignedTruncate, 32, Some(32)),
        VEX_Vcvttss2si_r64_xmmm32 => (ToSignedTruncate, 32, Some(64)),
        VEX_Vcvttsd2si_r32_xmmm64 => (ToSignedTruncate, 64, Some(32)),
        VEX_Vcvttsd2si_r64_xmmm64 => (ToSignedTruncate, 64, Some(64)),
        VEX_Vcvtdq2pd_xmm_xmmm64 => (PackedFromSigned, 64, Some(32)),
        VEX_Vcvtdq2ps_xmm_xmmm128 => (PackedFromSigned, 32, Some(32)),
        VEX_Vcvtps2pd_xmm_xmmm64 => (PackedWiden, 64, None),
        VEX_Vcvtpd2ps_xmm_xmmm128 => (PackedNarrow, 32, None),
        VEX_Vcvtps2dq_xmm_xmmm128 => (PackedToSigned, 32, Some(32)),
        VEX_Vcvtpd2dq_xmm_xmmm128 => (PackedToSigned, 64, Some(32)),
        VEX_Vcvttps2dq_xmm_xmmm128 => (PackedToSignedTruncate, 32, Some(32)),
        VEX_Vcvttpd2dq_xmm_xmmm128 => (PackedToSignedTruncate, 64, Some(32)),
        VEX_Vcvtsi2ss_xmm_xmm_rm32 => (FromSigned, 32, Some(32)),
        VEX_Vcvtsi2ss_xmm_xmm_rm64 => (FromSigned, 32, Some(64)),
        VEX_Vcvtsi2sd_xmm_xmm_rm32 => (FromSigned, 64, Some(32)),
        VEX_Vcvtsi2sd_xmm_xmm_rm64 => (FromSigned, 64, Some(64)),
        VEX_Vcvtss2sd_xmm_xmm_xmmm32 => (Widen, 64, None),
        VEX_Vcvtsd2ss_xmm_xmm_xmmm64 => (Narrow, 32, None),
        _ => return None,
    };
    let source_bits = u8::try_from(op.source_bits(bits, integer_bits)?).ok()?;
    if op.to_integer() {
        if instruction.op_count() != 2 || instruction.op0_kind() != OpKind::Register {
            return None;
        }
        let width = u8::try_from(integer_bits?).ok()?;
        let register = register_slice(instruction.op0_register())
            .filter(|s| s.bits == width && s.low_bit == 0)?;
        let source = read_narrow(instruction, 1, source_bits)?;
        return Some(vec![Effect::X86Float {
            op,
            bits,
            integer_bits,
            register,
            source,
        }]);
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    if wide {
        return None;
    }
    let src_idx = if op.is_packed() {
        if instruction.op_count() != 2 {
            return None;
        }
        1
    } else {
        // 3-op scalar convert: Effect::X86Float preserves upper lanes of op0,
        // so when op0 == op1 keep Effect::X86Float for archived bit-identity;
        // when op0 != op1 under IR schema >= 51, lift via
        // `X86IntrinsicOp::ScalarConvert` merging upper lanes from op1.
        if instruction.op_count() != 3 {
            return None;
        }
        let (s1, wide1) = vec_reg(instruction, 1)?;
        if wide1 {
            return None;
        }
        if s1 != dst {
            if schema_version < crate::ir::X86_AVX512_X87_IR_SCHEMA_VERSION {
                return None;
            }
            let kind = match instruction.code() {
                VEX_Vcvtsi2ss_xmm_xmm_rm32 => X86ScalarConvertKind::I32ToF32,
                VEX_Vcvtsi2ss_xmm_xmm_rm64 => X86ScalarConvertKind::I64ToF32,
                VEX_Vcvtsi2sd_xmm_xmm_rm32 => X86ScalarConvertKind::I32ToF64,
                VEX_Vcvtsi2sd_xmm_xmm_rm64 => X86ScalarConvertKind::I64ToF64,
                VEX_Vcvtss2sd_xmm_xmm_xmmm32 => X86ScalarConvertKind::F32ToF64,
                VEX_Vcvtsd2ss_xmm_xmm_xmmm64 => X86ScalarConvertKind::F64ToF32,
                _ => return None,
            };
            let source = read_narrow(instruction, 2, source_bits)?;
            let op = X86IntrinsicOp::ScalarConvert {
                kind,
                status: false,
            };
            let status_op = op.status()?;
            let lo_args = vec![read(mxcsr_loc()), read_xmm(s1), source];
            let zero = Value::Constant {
                value: 0,
                bits: 128,
            };
            let mut effects = vec![
                write_loc(xmm_loc(dst), intrinsic(op, lo_args.clone()), false),
                zero_ymmh(dst),
                write_loc(zmm2_loc(dst), zero.clone(), false),
                write_loc(zmm3_loc(dst), zero, false),
            ];
            push_float_status(&mut effects, status_op, &lo_args, None);
            return Some(effects);
        }
        2
    };
    let source = read_narrow(instruction, src_idx, source_bits)?;
    let zero = Value::Constant {
        value: 0,
        bits: 128,
    };
    Some(vec![
        Effect::X86Float {
            op,
            bits,
            integer_bits,
            register: xmm_slice(dst, 0, 128),
            source,
        },
        zero_ymmh(dst),
        write_loc(zmm2_loc(dst), zero.clone(), false),
        write_loc(zmm3_loc(dst), zero, false),
    ])
}

/// Append a single `mxcsr_status` write covering one (128-bit) or two (256-bit)
/// floating-point intrinsic evaluations.
fn push_float_status(
    effects: &mut Vec<Effect>,
    status_op: X86IntrinsicOp,
    lo_args: &[Value],
    hi_args: Option<&[Value]>,
) {
    let mut s_lo = Vec::with_capacity(lo_args.len() + 1);
    s_lo.push(read(mxcsr_status_loc()));
    s_lo.extend(lo_args.iter().cloned());
    let mut status = intrinsic(status_op, s_lo);
    if let Some(hi_args) = hi_args {
        let mut s_hi = Vec::with_capacity(hi_args.len() + 1);
        s_hi.push(status);
        s_hi.extend(hi_args.iter().cloned());
        status = intrinsic(status_op, s_hi);
    }
    effects.push(write_loc(mxcsr_status_loc(), status, false));
}

fn lift_float_arith(
    instruction: &Instruction,
    vex: bool,
    arith: X86FloatArith,
    lane: u8,
    scalar: bool,
) -> Option<Vec<Effect>> {
    let (dst, wide) = vec_reg(instruction, 0)?;
    if scalar && wide {
        return None;
    }
    let op = X86IntrinsicOp::Float {
        arith,
        lane,
        scalar,
        status: false,
    };
    let status_op = op.status()?;
    let mxcsr = read(mxcsr_loc());
    let unary = matches!(
        arith,
        X86FloatArith::SquareRoot
            | X86FloatArith::Reciprocal
            | X86FloatArith::ReciprocalSquareRoot
            | X86FloatArith::Round
    );
    let round = arith == X86FloatArith::Round;

    let (lo_args, hi_args): (Vec<Value>, Option<Vec<Value>>) = if scalar {
        if unary {
            let (upper_idx, src_idx, imm_idx) = match (vex, round) {
                (false, false) if instruction.op_count() == 2 => (0, 1, None),
                (false, true) if instruction.op_count() == 3 => (0, 1, Some(2)),
                (true, false) if instruction.op_count() == 3 => (1, 2, None),
                (true, true) if instruction.op_count() == 4 => (1, 2, Some(3)),
                _ => return None,
            };
            let (upper_reg, upper_wide) = vec_reg(instruction, upper_idx)?;
            if upper_wide {
                return None;
            }
            let src = read_scalar_fp_128(instruction, src_idx, lane)?;
            let mut args = vec![mxcsr, read_xmm(upper_reg), src];
            if let Some(idx) = imm_idx {
                args.push(imm8_val(imm8(instruction, idx)?));
            }
            (args, None)
        } else {
            if !vex || instruction.op_count() != 3 {
                return None;
            }
            let (a_reg, a_wide) = vec_reg(instruction, 1)?;
            if a_wide {
                return None;
            }
            let b = read_scalar_fp_128(instruction, 2, lane)?;
            (vec![mxcsr, read_xmm(a_reg), b], None)
        }
    } else if unary {
        let expected = if round { 3 } else { 2 };
        if instruction.op_count() != expected {
            return None;
        }
        let (s_lo, s_hi) = read_vec(instruction, 1, wide)?;
        let imm = if round {
            Some(imm8_val(imm8(instruction, 2)?))
        } else {
            None
        };
        let mut lo = vec![mxcsr.clone(), s_lo];
        if let Some(i) = &imm {
            lo.push(i.clone());
        }
        let hi = s_hi.map(|s| {
            let mut v = vec![mxcsr, s];
            if let Some(i) = imm {
                v.push(i);
            }
            v
        });
        (lo, hi)
    } else {
        let expected = if vex { 3 } else { 2 };
        if instruction.op_count() != expected {
            return None;
        }
        let (a_idx, b_idx) = if vex { (1, 2) } else { (0, 1) };
        let (a_lo, a_hi) = read_vec(instruction, a_idx, wide)?;
        let (b_lo, b_hi) = read_vec(instruction, b_idx, wide)?;
        let lo = vec![mxcsr.clone(), a_lo, b_lo];
        let hi = match (a_hi, b_hi) {
            (Some(a), Some(b)) => Some(vec![mxcsr, a, b]),
            _ => None,
        };
        (lo, hi)
    };

    let lo_val = intrinsic(op, lo_args.clone());
    let hi_val = hi_args.as_ref().map(|args| intrinsic(op, args.clone()));
    let mut effects = finish_vec(dst, vex, lo_val, hi_val);
    push_float_status(&mut effects, status_op, &lo_args, hi_args.as_deref());
    Some(effects)
}

fn lift_float_compare(
    instruction: &Instruction,
    vex: bool,
    lane: u8,
    scalar: bool,
) -> Option<Vec<Effect>> {
    let expected = if vex { 4 } else { 3 };
    if instruction.op_count() != expected {
        return None;
    }
    let (dst, wide) = vec_reg(instruction, 0)?;
    if scalar && wide {
        return None;
    }
    let (a_idx, b_idx, imm_idx) = if vex { (1, 2, 3) } else { (0, 1, 2) };
    let imm = imm8(instruction, imm_idx)?;
    let predicate = if vex { imm & 31 } else { imm & 7 };
    let op = X86IntrinsicOp::FloatCompare {
        predicate,
        lane,
        scalar,
        status: false,
    };
    let status_op = op.status()?;
    let mxcsr = read(mxcsr_loc());

    let (lo_args, hi_args) = if scalar {
        let (a_reg, a_wide) = vec_reg(instruction, a_idx)?;
        if a_wide {
            return None;
        }
        let b = read_scalar_fp_128(instruction, b_idx, lane)?;
        (vec![mxcsr, read_xmm(a_reg), b], None)
    } else {
        let (a_lo, a_hi) = read_vec(instruction, a_idx, wide)?;
        let (b_lo, b_hi) = read_vec(instruction, b_idx, wide)?;
        let lo = vec![mxcsr.clone(), a_lo, b_lo];
        let hi = match (a_hi, b_hi) {
            (Some(a), Some(b)) => Some(vec![mxcsr, a, b]),
            _ => None,
        };
        (lo, hi)
    };
    let lo_val = intrinsic(op, lo_args.clone());
    let hi_val = hi_args.as_ref().map(|args| intrinsic(op, args.clone()));
    let mut effects = finish_vec(dst, vex, lo_val, hi_val);
    push_float_status(&mut effects, status_op, &lo_args, hi_args.as_deref());
    Some(effects)
}

#[derive(Clone, Copy)]
enum FmaOrder {
    /// op0 * op2 + op1
    O132,
    /// op1 * op0 + op2
    O213,
    /// op1 * op2 + op0
    O231,
}

fn lift_fma(instruction: &Instruction) -> Option<Vec<Effect>> {
    use FmaOrder::*;
    use Mnemonic::*;
    if instruction.op_count() != 3 {
        return None;
    }
    let (negate, subtract, order, lane, scalar) = match instruction.mnemonic() {
        Vfmadd132ps => (false, false, O132, 32, false),
        Vfmadd213ps => (false, false, O213, 32, false),
        Vfmadd231ps => (false, false, O231, 32, false),
        Vfmadd132pd => (false, false, O132, 64, false),
        Vfmadd213pd => (false, false, O213, 64, false),
        Vfmadd231pd => (false, false, O231, 64, false),
        Vfmadd132ss => (false, false, O132, 32, true),
        Vfmadd213ss => (false, false, O213, 32, true),
        Vfmadd231ss => (false, false, O231, 32, true),
        Vfmadd132sd => (false, false, O132, 64, true),
        Vfmadd213sd => (false, false, O213, 64, true),
        Vfmadd231sd => (false, false, O231, 64, true),
        Vfmsub132ps => (false, true, O132, 32, false),
        Vfmsub213ps => (false, true, O213, 32, false),
        Vfmsub231ps => (false, true, O231, 32, false),
        Vfmsub132pd => (false, true, O132, 64, false),
        Vfmsub213pd => (false, true, O213, 64, false),
        Vfmsub231pd => (false, true, O231, 64, false),
        Vfmsub132ss => (false, true, O132, 32, true),
        Vfmsub213ss => (false, true, O213, 32, true),
        Vfmsub231ss => (false, true, O231, 32, true),
        Vfmsub132sd => (false, true, O132, 64, true),
        Vfmsub213sd => (false, true, O213, 64, true),
        Vfmsub231sd => (false, true, O231, 64, true),
        Vfnmadd132ps => (true, false, O132, 32, false),
        Vfnmadd213ps => (true, false, O213, 32, false),
        Vfnmadd231ps => (true, false, O231, 32, false),
        Vfnmadd132pd => (true, false, O132, 64, false),
        Vfnmadd213pd => (true, false, O213, 64, false),
        Vfnmadd231pd => (true, false, O231, 64, false),
        Vfnmadd132ss => (true, false, O132, 32, true),
        Vfnmadd213ss => (true, false, O213, 32, true),
        Vfnmadd231ss => (true, false, O231, 32, true),
        Vfnmadd132sd => (true, false, O132, 64, true),
        Vfnmadd213sd => (true, false, O213, 64, true),
        Vfnmadd231sd => (true, false, O231, 64, true),
        Vfnmsub132ps => (true, true, O132, 32, false),
        Vfnmsub213ps => (true, true, O213, 32, false),
        Vfnmsub231ps => (true, true, O231, 32, false),
        Vfnmsub132pd => (true, true, O132, 64, false),
        Vfnmsub213pd => (true, true, O213, 64, false),
        Vfnmsub231pd => (true, true, O231, 64, false),
        Vfnmsub132ss => (true, true, O132, 32, true),
        Vfnmsub213ss => (true, true, O213, 32, true),
        Vfnmsub231ss => (true, true, O231, 32, true),
        Vfnmsub132sd => (true, true, O132, 64, true),
        Vfnmsub213sd => (true, true, O213, 64, true),
        Vfnmsub231sd => (true, true, O231, 64, true),
        _ => return None,
    };
    let (dst, wide) = vec_reg(instruction, 0)?;
    if scalar && wide {
        return None;
    }
    let op = X86IntrinsicOp::FusedMultiply {
        negate,
        subtract,
        lane,
        scalar,
        status: false,
    };
    let status_op = op.status()?;
    let mxcsr = read(mxcsr_loc());

    let arrange = |o0: Value, o1: Value, o2: Value| -> Vec<Value> {
        // Order operands as (a, b, c) for a*b + c. For 213 and 231, placing o1
        // first guarantees scalar upper-lane preservation matches the SDM.
        match order {
            O132 => vec![mxcsr.clone(), o0, o2, o1],
            O213 => vec![mxcsr.clone(), o1, o0, o2],
            O231 => vec![mxcsr.clone(), o1, o2, o0],
        }
    };

    if scalar {
        let (s1, wide1) = vec_reg(instruction, 1)?;
        if wide1 {
            return None;
        }
        let o0 = read_xmm(dst);
        let o1 = read_xmm(s1);
        let o2 = read_scalar_fp_128(instruction, 2, lane)?;
        let lo_args = arrange(o0, o1.clone(), o2);
        let raw = intrinsic(op, lo_args.clone());
        // For scalar 132 with dst != s1, the SDM preserves upper lanes from s1
        // (not dst).
        let lo_val = if matches!(order, O132) && dst != s1 {
            let (low_mask, high_mask) = if lane == 32 {
                (const_u128(0xffff_ffff, 0), const_u128(!0u64 << 32, !0u64))
            } else {
                (const_u128(!0u64, 0), const_u128(0, !0u64))
            };
            binary(
                BinaryOp::Or,
                binary(BinaryOp::And, o1, high_mask, 128),
                binary(BinaryOp::And, raw, low_mask, 128),
                128,
            )
        } else {
            raw
        };
        let mut effects = finish_vec(dst, true, lo_val, None);
        push_float_status(&mut effects, status_op, &lo_args, None);
        return Some(effects);
    }

    let (o0_lo, o0_hi) = (read_xmm(dst), wide.then(|| read_ymmh(dst)));
    let (o1_lo, o1_hi) = read_vec(instruction, 1, wide)?;
    let (o2_lo, o2_hi) = read_vec(instruction, 2, wide)?;
    let lo_args = arrange(o0_lo, o1_lo, o2_lo);
    let hi_args = match (o0_hi, o1_hi, o2_hi) {
        (Some(a), Some(b), Some(c)) => Some(arrange(a, b, c)),
        _ => None,
    };
    let lo_val = intrinsic(op, lo_args.clone());
    let hi_val = hi_args.as_ref().map(|args| intrinsic(op, args.clone()));
    let mut effects = finish_vec(dst, true, lo_val, hi_val);
    push_float_status(&mut effects, status_op, &lo_args, hi_args.as_deref());
    Some(effects)
}

fn lift_pcmpistri(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 || instruction.op2_kind() != OpKind::Immediate8 {
        return None;
    }
    let (left, left_hi) = read_vec(instruction, 0, false)?;
    let (right, right_hi) = read_vec(instruction, 1, false)?;
    if left_hi.is_some() || right_hi.is_some() {
        return None;
    }
    Some(vec![Effect::X86PackedStringIndex {
        left,
        right,
        immediate: instruction.immediate8(),
    }])
}

fn lift_crc32(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let dst_slice = register_slice(instruction.op0_register())?;
    if dst_slice.low_bit != 0 || !matches!(dst_slice.bits, 32 | 64) {
        return None;
    }
    let acc_slice = RegisterSlice {
        root: dst_slice.root.clone(),
        low_bit: 0,
        bits: 32,
    };
    let (data_bits, src) = match instruction.op1_kind() {
        OpKind::Register => {
            let src_slice = register_slice(instruction.op1_register())?;
            if !matches!(src_slice.bits, 8 | 16 | 32 | 64) {
                return None;
            }
            (
                src_slice.bits,
                read(Location::Register { slice: src_slice }),
            )
        }
        OpKind::Memory => {
            let bytes = instruction.memory_size().size();
            let bits = u8::try_from(bytes.checked_mul(8)?).ok()?;
            if !matches!(bits, 8 | 16 | 32 | 64) {
                return None;
            }
            (bits, read(mem_loc(instruction, u16::from(bits), 0)?))
        }
        _ => return None,
    };
    let value = intrinsic(
        X86IntrinsicOp::Crc32 { data_bits },
        vec![
            read(Location::Register {
                slice: acc_slice.clone(),
            }),
            src,
        ],
    );
    // Intel SDM: CRC32 writes the 32-bit result zero-extended to 64 bits even
    // when the destination operand is a 64-bit register (REX.W).
    Some(vec![write_loc(
        Location::Register { slice: acc_slice },
        value,
        true,
    )])
}

// --- AVX-512 EVEX vector and VEX opmask (k0..k7) lifting ---

fn zmm2_loc(index: usize) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: ZMM2_ROOTS[index].into(),
            low_bit: 0,
            bits: 128,
        },
    }
}

fn zmm3_loc(index: usize) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: ZMM3_ROOTS[index].into(),
            low_bit: 0,
            bits: 128,
        },
    }
}

fn k_loc(index: usize) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: K_ROOTS[index].into(),
            low_bit: 0,
            bits: 64,
        },
    }
}

fn read_k_masked(index: usize, bits: u8) -> Value {
    let raw = read(k_loc(index));
    if bits == 64 {
        raw
    } else {
        binary(
            BinaryOp::And,
            raw,
            Value::Constant {
                value: (1u64 << bits) - 1,
                bits: 64,
            },
            64,
        )
    }
}

fn k_reg(instruction: &Instruction, op_index: u32) -> Option<usize> {
    if instruction.op_kind(op_index) != OpKind::Register {
        return None;
    }
    let reg = instruction.op_register(op_index);
    (reg.is_k() && reg.number() < 8).then_some(reg.number())
}

fn evex_vec_reg(instruction: &Instruction, op_index: u32) -> Option<(usize, usize)> {
    if instruction.op_kind(op_index) != OpKind::Register {
        return None;
    }
    let reg = instruction.op_register(op_index);
    let lanes = if reg.is_xmm() {
        1
    } else if reg.is_ymm() {
        2
    } else if reg.is_zmm() {
        4
    } else {
        return None;
    };
    let index = reg.number();
    (index < 32).then_some((index, lanes))
}

fn read_evex_quarter(index: usize, quarter: usize) -> Value {
    match quarter {
        0 => read_xmm(index),
        1 => read_ymmh(index),
        2 => read(zmm2_loc(index)),
        _ => read(zmm3_loc(index)),
    }
}

fn write_evex_quarter(index: usize, quarter: usize, value: Value) -> Effect {
    match quarter {
        0 => write_xmm(index, value),
        1 => write_ymmh(index, value),
        2 => write_loc(zmm2_loc(index), value, false),
        _ => write_loc(zmm3_loc(index), value, false),
    }
}

fn read_evex_vec(instruction: &Instruction, op_index: u32, lanes: usize) -> Option<Vec<Value>> {
    match instruction.op_kind(op_index) {
        OpKind::Register => {
            let (index, reg_lanes) = evex_vec_reg(instruction, op_index)?;
            if reg_lanes != lanes {
                return None;
            }
            Some((0..lanes).map(|q| read_evex_quarter(index, q)).collect())
        }
        OpKind::Memory => {
            let mut out = Vec::with_capacity(lanes);
            for q in 0..lanes {
                out.push(read(mem_loc(instruction, 128, (q as i64) * 16)?));
            }
            Some(out)
        }
        _ => None,
    }
}

fn finish_evex_vec(dst: usize, vals: Vec<Value>) -> Vec<Effect> {
    let mut effects = Vec::with_capacity(4);
    for (q, val) in vals.into_iter().enumerate() {
        effects.push(write_evex_quarter(dst, q, val));
    }
    for q in effects.len()..4 {
        effects.push(write_evex_quarter(
            dst,
            q,
            Value::Constant {
                value: 0,
                bits: 128,
            },
        ));
    }
    effects
}

fn lift_vpmaskmov(instruction: &Instruction, lane: u8) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    match (
        instruction.op0_kind(),
        instruction.op1_kind(),
        instruction.op2_kind(),
    ) {
        (OpKind::Register, OpKind::Register, OpKind::Memory) => {
            let (dst, wide) = vec_reg(instruction, 0)?;
            let (mask_lo, mask_hi) = read_vec(instruction, 1, wide)?;
            let (mem_lo, mem_hi) = read_vec(instruction, 2, wide)?;
            let op = X86IntrinsicOp::MaskLoad { lane };
            let lo = intrinsic(op, vec![mask_lo, mem_lo]);
            let hi = mask_hi.zip(mem_hi).map(|(m, v)| intrinsic(op, vec![m, v]));
            Some(finish_vec(dst, true, lo, hi))
        }
        (OpKind::Memory, OpKind::Register, OpKind::Register) => {
            let (_, wide) = vec_reg(instruction, 1)?;
            let (mask_lo, mask_hi) = read_vec(instruction, 1, wide)?;
            let (src_lo, src_hi) = read_vec(instruction, 2, wide)?;
            let (old_lo, old_hi) = read_vec(instruction, 0, wide)?;
            let op = X86IntrinsicOp::MaskStore { lane };
            let lo = intrinsic(op, vec![old_lo, mask_lo, src_lo]);
            if !wide {
                return Some(vec![write_loc(mem_loc(instruction, 128, 0)?, lo, false)]);
            }
            let hi = intrinsic(op, vec![old_hi?, mask_hi?, src_hi?]);
            let address = effective_address_with_absolute(instruction, true)?;
            if address.segment.is_some() {
                return None;
            }
            Some(vec![Effect::StorePair {
                address,
                element_bits: 128,
                first: lo,
                second: Box::new(hi),
            }])
        }
        _ => None,
    }
}

fn lift_vex_opmask(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Mnemonic::*;
    let (mov_bits, not_bits, shift_op, bin_op) = match instruction.mnemonic() {
        Kmovb => (Some(8u8), None, None, None),
        Kmovw => (Some(16), None, None, None),
        Kmovd => (Some(32), None, None, None),
        Kmovq => (Some(64), None, None, None),
        Knotb => (None, Some(8u8), None, None),
        Knotw => (None, Some(16), None, None),
        Knotd => (None, Some(32), None, None),
        Knotq => (None, Some(64), None, None),
        Kshiftlb => (None, None, Some((8u8, true)), None),
        Kshiftlw => (None, None, Some((16, true)), None),
        Kshiftld => (None, None, Some((32, true)), None),
        Kshiftlq => (None, None, Some((64, true)), None),
        Kshiftrb => (None, None, Some((8, false)), None),
        Kshiftrw => (None, None, Some((16, false)), None),
        Kshiftrd => (None, None, Some((32, false)), None),
        Kshiftrq => (None, None, Some((64, false)), None),
        Kandb => (None, None, None, Some((8u8, BinaryOp::And))),
        Kandw => (None, None, None, Some((16, BinaryOp::And))),
        Kandd => (None, None, None, Some((32, BinaryOp::And))),
        Kandq => (None, None, None, Some((64, BinaryOp::And))),
        Korb => (None, None, None, Some((8, BinaryOp::Or))),
        Korw => (None, None, None, Some((16, BinaryOp::Or))),
        Kord => (None, None, None, Some((32, BinaryOp::Or))),
        Korq => (None, None, None, Some((64, BinaryOp::Or))),
        Kxorb => (None, None, None, Some((8, BinaryOp::Xor))),
        Kxorw => (None, None, None, Some((16, BinaryOp::Xor))),
        Kxord => (None, None, None, Some((32, BinaryOp::Xor))),
        Kxorq => (None, None, None, Some((64, BinaryOp::Xor))),
        _ => return None,
    };
    if let Some(bits) = not_bits {
        if instruction.op_count() != 2 {
            return None;
        }
        let dst_k = k_reg(instruction, 0)?;
        let src = read_k_masked(k_reg(instruction, 1)?, bits);
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        return Some(vec![write_loc(
            k_loc(dst_k),
            binary(
                BinaryOp::Xor,
                src,
                Value::Constant {
                    value: mask,
                    bits: 64,
                },
                64,
            ),
            false,
        )]);
    }
    if let Some((bits, left)) = shift_op {
        if instruction.op_count() != 3 {
            return None;
        }
        let dst_k = k_reg(instruction, 0)?;
        let src = read_k_masked(k_reg(instruction, 1)?, bits);
        let shift = imm8(instruction, 2)?;
        let val = if shift >= bits {
            Value::Constant { value: 0, bits: 64 }
        } else {
            let shifted = binary(
                if left {
                    BinaryOp::ShiftLeft
                } else {
                    BinaryOp::ShiftRight
                },
                src,
                Value::Constant {
                    value: u64::from(shift),
                    bits: 64,
                },
                64,
            );
            if left && bits < 64 {
                binary(
                    BinaryOp::And,
                    shifted,
                    Value::Constant {
                        value: (1u64 << bits) - 1,
                        bits: 64,
                    },
                    64,
                )
            } else {
                shifted
            }
        };
        return Some(vec![write_loc(k_loc(dst_k), val, false)]);
    }
    if let Some(bits) = mov_bits {
        if instruction.op_count() != 2 {
            return None;
        }
        let src_val = match instruction.op1_kind() {
            OpKind::Register => {
                if let Some(src_k) = k_reg(instruction, 1) {
                    read_k_masked(src_k, bits)
                } else {
                    let mut slice = register_slice(instruction.op1_register())?;
                    if slice.low_bit != 0 || slice.bits < bits {
                        return None;
                    }
                    slice.bits = bits;
                    let raw = read(Location::Register { slice });
                    if bits == 64 { raw } else { zext(raw, 64) }
                }
            }
            OpKind::Memory => {
                let raw = read(mem_loc(instruction, u16::from(bits), 0)?);
                if bits == 64 { raw } else { zext(raw, 64) }
            }
            _ => return None,
        };
        return match instruction.op0_kind() {
            OpKind::Register => {
                if let Some(dst_k) = k_reg(instruction, 0) {
                    Some(vec![write_loc(k_loc(dst_k), src_val, false)])
                } else {
                    let dst_slice = register_slice(instruction.op0_register())?;
                    if dst_slice.low_bit != 0 || !matches!(dst_slice.bits, 32 | 64) {
                        return None;
                    }
                    let val = if dst_slice.bits == 32 {
                        binary(
                            BinaryOp::Or,
                            src_val,
                            Value::Constant { value: 0, bits: 32 },
                            32,
                        )
                    } else {
                        src_val
                    };
                    let dest = Location::Register { slice: dst_slice };
                    let zext_gpr = zero_extends(&dest);
                    Some(vec![write_loc(dest, val, zext_gpr)])
                }
            }
            OpKind::Memory => {
                let val = if bits == 64 {
                    src_val
                } else {
                    binary(
                        BinaryOp::Or,
                        src_val,
                        Value::Constant {
                            value: 0,
                            bits: u16::from(bits),
                        },
                        u16::from(bits),
                    )
                };
                Some(vec![write_loc(
                    mem_loc(instruction, u16::from(bits), 0)?,
                    val,
                    false,
                )])
            }
            _ => None,
        };
    }
    if let Some((bits, op)) = bin_op {
        if instruction.op_count() != 3 {
            return None;
        }
        let dst_k = k_reg(instruction, 0)?;
        let a = read_k_masked(k_reg(instruction, 1)?, bits);
        let b = read_k_masked(k_reg(instruction, 2)?, bits);
        return Some(vec![write_loc(k_loc(dst_k), binary(op, a, b, 64), false)]);
    }
    None
}

fn lift_evex(instruction: &Instruction, schema_version: u32) -> Option<Vec<Effect>> {
    use Mnemonic::*;
    let avx512_ext = schema_version >= crate::ir::X86_AVX512_X87_IR_SCHEMA_VERSION;
    if instruction.rounding_control() != RoundingControl::None
        || instruction.suppress_all_exceptions()
    {
        return None;
    }
    if !avx512_ext && instruction.is_broadcast() {
        return None;
    }
    match instruction.mnemonic() {
        Vpcompressd if !instruction.is_broadcast() => return lift_evex_compress(instruction, 32),
        Vpcompressq if !instruction.is_broadcast() => return lift_evex_compress(instruction, 64),
        _ => {}
    }
    if avx512_ext {
        if let Some(effects) = lift_evex_schema51(instruction) {
            return Some(effects);
        }
    }
    if instruction.is_broadcast()
        || instruction.op_mask() != Register::None
        || instruction.zeroing_masking()
    {
        return None;
    }
    match instruction.mnemonic() {
        Vmovdqu8 | Vmovdqu16 | Vmovdqu32 | Vmovdqu64 | Vmovdqa32 | Vmovdqa64 | Vmovups
        | Vmovupd | Vmovaps | Vmovapd | Vmovntdq | Vmovntps | Vmovntpd | Vmovntdqa => {
            lift_evex_move(instruction)
        }
        Vpbroadcastb => lift_evex_broadcast(instruction, 8, false),
        Vpbroadcastw => lift_evex_broadcast(instruction, 16, false),
        Vpbroadcastd => lift_evex_broadcast(instruction, 32, false),
        Vpbroadcastq => lift_evex_broadcast(instruction, 64, false),
        Vbroadcastss => lift_evex_broadcast(instruction, 32, true),
        Vbroadcastsd => lift_evex_broadcast(instruction, 64, true),
        Vpandd | Vpandq | Vandps | Vandpd => lift_evex_logic(instruction, BinaryOp::And),
        Vpord | Vporq | Vorps | Vorpd => lift_evex_logic(instruction, BinaryOp::Or),
        Vpxord | Vpxorq | Vxorps | Vxorpd => lift_evex_logic(instruction, BinaryOp::Xor),
        Vpandnd | Vpandnq => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::AndNot {
                float: false,
                lane: 128,
            },
        ),
        Vpshufb => lift_evex_binary_intrinsic(instruction, X86IntrinsicOp::ShuffleBytes),
        Vpaddb => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Add,
                lane: 8,
            },
        ),
        Vpaddw => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Add,
                lane: 16,
            },
        ),
        Vpaddd => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Add,
                lane: 32,
            },
        ),
        Vpaddq => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Add,
                lane: 64,
            },
        ),
        Vpsubb => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Subtract,
                lane: 8,
            },
        ),
        Vpsubw => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Subtract,
                lane: 16,
            },
        ),
        Vpsubd => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Subtract,
                lane: 32,
            },
        ),
        Vpsubq => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Subtract,
                lane: 64,
            },
        ),
        Vpminub => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::MinimumUnsigned,
                lane: 8,
            },
        ),
        Vpmaxub => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::MaximumUnsigned,
                lane: 8,
            },
        ),
        Vpcmpeqb => lift_evex_cmp_mask(instruction, 8, false, Some(0)),
        Vpcmpgtb => lift_evex_cmp_mask(instruction, 8, true, Some(6)),
        Vpcmpeqd => lift_evex_cmp_mask(instruction, 32, false, Some(0)),
        Vpcmpgtd => lift_evex_cmp_mask(instruction, 32, true, Some(6)),
        Vpcmpeqq => lift_evex_cmp_mask(instruction, 64, false, Some(0)),
        Vpcmpgtq => lift_evex_cmp_mask(instruction, 64, true, Some(6)),
        Vpcmpb => lift_evex_cmp_mask(instruction, 8, true, None),
        Vpcmpub => lift_evex_cmp_mask(instruction, 8, false, None),
        Vpcmpd => lift_evex_cmp_mask(instruction, 32, true, None),
        Vpcmpud => lift_evex_cmp_mask(instruction, 32, false, None),
        Vpcmpq => lift_evex_cmp_mask(instruction, 64, true, None),
        Vpcmpuq => lift_evex_cmp_mask(instruction, 64, false, None),
        Vpsllw => lift_evex_lane_shift(instruction, X86Shift::Left, 16),
        Vpslld => lift_evex_lane_shift(instruction, X86Shift::Left, 32),
        Vpsllq => lift_evex_lane_shift(instruction, X86Shift::Left, 64),
        Vpsrlw => lift_evex_lane_shift(instruction, X86Shift::RightLogical, 16),
        Vpsrld => lift_evex_lane_shift(instruction, X86Shift::RightLogical, 32),
        Vpsrlq => lift_evex_lane_shift(instruction, X86Shift::RightLogical, 64),
        Vpsraw => lift_evex_lane_shift(instruction, X86Shift::RightArithmetic, 16),
        Vpsrad => lift_evex_lane_shift(instruction, X86Shift::RightArithmetic, 32),
        Vpsraq => lift_evex_lane_shift(instruction, X86Shift::RightArithmetic, 64),
        Vpsllvd => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::ShiftVariable {
                shift: X86Shift::Left,
                lane: 32,
            },
        ),
        Vpsllvq => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::ShiftVariable {
                shift: X86Shift::Left,
                lane: 64,
            },
        ),
        Vpsrlvd => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::ShiftVariable {
                shift: X86Shift::RightLogical,
                lane: 32,
            },
        ),
        Vpsrlvq => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::ShiftVariable {
                shift: X86Shift::RightLogical,
                lane: 64,
            },
        ),
        Vpsravd => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::ShiftVariable {
                shift: X86Shift::RightArithmetic,
                lane: 32,
            },
        ),
        Vpsravq => lift_evex_binary_intrinsic(
            instruction,
            X86IntrinsicOp::ShiftVariable {
                shift: X86Shift::RightArithmetic,
                lane: 64,
            },
        ),
        _ => None,
    }
}

fn lift_evex_lane_shift(
    instruction: &Instruction,
    shift: X86Shift,
    lane: u8,
) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (dst, lanes) = evex_vec_reg(instruction, 0)?;
    let src = read_evex_vec(instruction, 1, lanes)?;
    if instruction.op_kind(2) == OpKind::Immediate8 {
        let imm = imm8_val(imm8(instruction, 2)?);
        let op = X86IntrinsicOp::ShiftImmediate { shift, lane };
        let vals = src
            .into_iter()
            .map(|a| intrinsic(op, vec![a, imm.clone()]))
            .collect();
        return Some(finish_evex_vec(dst, vals));
    }
    let count = read_evex_vec(instruction, 2, 1)?.into_iter().next()?;
    let op = X86IntrinsicOp::ShiftByCount { shift, lane };
    let vals = src
        .into_iter()
        .map(|a| intrinsic(op, vec![a, count.clone()]))
        .collect();
    Some(finish_evex_vec(dst, vals))
}

fn lift_evex_compress(instruction: &Instruction, lane: u8) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let (src_idx, lanes) = evex_vec_reg(instruction, 1)?;
    let mask_val = match instruction.op_mask() {
        Register::None => Value::Constant {
            value: u64::MAX,
            bits: 64,
        },
        reg if reg.is_k() && reg.number() < 8 => {
            let total_lanes = (lanes * (128 / usize::from(lane))) as u8;
            read_k_masked(reg.number(), total_lanes)
        }
        _ => return None,
    };
    let src_quarters: Vec<Value> = (0..lanes).map(|q| read_evex_quarter(src_idx, q)).collect();
    let quarters = lanes as u8;
    match instruction.op0_kind() {
        OpKind::Register => {
            let (dst, dst_lanes) = evex_vec_reg(instruction, 0)?;
            if dst_lanes != lanes {
                return None;
            }
            let zeroing = instruction.zeroing_masking();
            let mut vals = Vec::with_capacity(lanes);
            for q in 0..lanes {
                let mut operands = Vec::with_capacity(lanes + usize::from(!zeroing) + 1);
                operands.push(mask_val.clone());
                if !zeroing {
                    operands.push(read_evex_quarter(dst, q));
                }
                operands.extend(src_quarters.iter().cloned());
                vals.push(intrinsic(
                    X86IntrinsicOp::Compress {
                        lane,
                        quarters,
                        quarter: q as u8,
                        zeroing,
                    },
                    operands,
                ));
            }
            Some(finish_evex_vec(dst, vals))
        }
        OpKind::Memory => {
            if instruction.zeroing_masking() {
                return None;
            }
            let mut vals = Vec::with_capacity(lanes);
            for q in 0..lanes {
                let old = read(mem_loc(instruction, 128, (q as i64) * 16)?);
                let mut operands = Vec::with_capacity(lanes + 2);
                operands.push(mask_val.clone());
                operands.push(old);
                operands.extend(src_quarters.iter().cloned());
                vals.push(intrinsic(
                    X86IntrinsicOp::Compress {
                        lane,
                        quarters,
                        quarter: q as u8,
                        zeroing: false,
                    },
                    operands,
                ));
            }
            if lanes == 1 {
                return Some(vec![write_loc(
                    mem_loc(instruction, 128, 0)?,
                    vals.into_iter().next()?,
                    false,
                )]);
            }
            let address = effective_address_with_absolute(instruction, true)?;
            if address.segment.is_some() {
                return None;
            }
            if lanes == 2 {
                let mut iter = vals.into_iter();
                return Some(vec![Effect::StorePair {
                    address,
                    element_bits: 128,
                    first: iter.next()?,
                    second: Box::new(iter.next()?),
                }]);
            }
            Some(vec![Effect::StoreMemoryLanes {
                address,
                register_bits: 128,
                lane_bits: 64,
                values: vals,
            }])
        }
        _ => None,
    }
}

fn lift_evex_move(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    match (instruction.op0_kind(), instruction.op1_kind()) {
        (OpKind::Register, OpKind::Register | OpKind::Memory) => {
            let (dst, lanes) = evex_vec_reg(instruction, 0)?;
            let vals = read_evex_vec(instruction, 1, lanes)?;
            Some(finish_evex_vec(dst, vals))
        }
        (OpKind::Memory, OpKind::Register) => {
            let (src, lanes) = evex_vec_reg(instruction, 1)?;
            if lanes == 1 {
                return Some(vec![write_loc(
                    mem_loc(instruction, 128, 0)?,
                    read_xmm(src),
                    false,
                )]);
            }
            let address = effective_address_with_absolute(instruction, true)?;
            if address.segment.is_some() {
                return None;
            }
            if lanes == 2 {
                return Some(vec![Effect::StorePair {
                    address,
                    element_bits: 128,
                    first: read_xmm(src),
                    second: Box::new(read_ymmh(src)),
                }]);
            }
            Some(vec![Effect::StoreMemoryLanes {
                address,
                register_bits: 128,
                lane_bits: 64,
                values: (0..lanes).map(|q| read_evex_quarter(src, q)).collect(),
            }])
        }
        _ => None,
    }
}

fn lift_evex_broadcast(instruction: &Instruction, lane: u8, float: bool) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let (dst, lanes) = evex_vec_reg(instruction, 0)?;
    let scalar = read_narrow(instruction, 1, lane)?;
    let val = intrinsic(X86IntrinsicOp::Broadcast { lane, float }, vec![scalar]);
    Some(finish_evex_vec(dst, vec![val; lanes]))
}

fn lift_evex_logic(instruction: &Instruction, op: BinaryOp) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (dst, lanes) = evex_vec_reg(instruction, 0)?;
    let a = read_evex_vec(instruction, 1, lanes)?;
    let b = read_evex_vec(instruction, 2, lanes)?;
    let vals = a
        .into_iter()
        .zip(b)
        .map(|(x, y)| binary(op, x, y, 128))
        .collect();
    Some(finish_evex_vec(dst, vals))
}

fn lift_evex_binary_intrinsic(
    instruction: &Instruction,
    op: X86IntrinsicOp,
) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (dst, lanes) = evex_vec_reg(instruction, 0)?;
    let a = read_evex_vec(instruction, 1, lanes)?;
    let b = read_evex_vec(instruction, 2, lanes)?;
    let vals = a
        .into_iter()
        .zip(b)
        .map(|(x, y)| intrinsic(op, vec![x, y]))
        .collect();
    Some(finish_evex_vec(dst, vals))
}

/// Lift EVEX `vpcmpeq*`, `vpcmpgt*`, and `vpcmp[u]{b,d,q}` comparisons into a
/// 64-bit opmask register `k0..k7` by combining per-128-bit lane compares and
/// `MoveMask` results.
fn lift_evex_cmp_mask(
    instruction: &Instruction,
    lane: u8,
    signed: bool,
    fixed_pred: Option<u8>,
) -> Option<Vec<Effect>> {
    let pred = match fixed_pred {
        Some(p) => {
            if instruction.op_count() != 3 {
                return None;
            }
            p
        }
        None => {
            if instruction.op_count() != 4 || instruction.op3_kind() != OpKind::Immediate8 {
                return None;
            }
            instruction.immediate8() & 7
        }
    };
    let dst_k = k_reg(instruction, 0)?;
    let (_, lanes) = evex_vec_reg(instruction, 1)?;
    let a = read_evex_vec(instruction, 1, lanes)?;
    let b = read_evex_vec(instruction, 2, lanes)?;
    let (lane_op, swap, invert) = match pred {
        0 => (X86LaneOp::CompareEqual, false, false),
        4 => (X86LaneOp::CompareEqual, false, true),
        1 if signed => (X86LaneOp::CompareGreater, true, false),
        2 if signed => (X86LaneOp::CompareGreater, false, true),
        5 if signed => (X86LaneOp::CompareGreater, true, true),
        6 if signed => (X86LaneOp::CompareGreater, false, false),
        _ => return None,
    };
    let cmp_op = X86IntrinsicOp::Lanes {
        lanes: lane_op,
        lane,
    };
    let mask_op = X86IntrinsicOp::MoveMask { lane };
    let bits_per_quarter = u64::from(128 / lane);
    let mut combined: Option<Value> = None;
    for (q, (av, bv)) in a.into_iter().zip(b).enumerate() {
        let (lhs, rhs) = if swap { (bv, av) } else { (av, bv) };
        let cmp = intrinsic(cmp_op, vec![lhs, rhs]);
        let part = zext(intrinsic(mask_op, vec![cmp]), 64);
        let shifted = if q == 0 {
            part
        } else {
            binary(
                BinaryOp::ShiftLeft,
                part,
                Value::Constant {
                    value: (q as u64) * bits_per_quarter,
                    bits: 64,
                },
                64,
            )
        };
        combined = Some(match combined {
            None => shifted,
            Some(acc) => binary(BinaryOp::Or, acc, shifted, 64),
        });
    }
    let mut result = combined?;
    if invert {
        let total_bits = (lanes as u64) * bits_per_quarter;
        let active_mask = if total_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << total_bits) - 1
        };
        result = binary(
            BinaryOp::Xor,
            result,
            Value::Constant {
                value: active_mask,
                bits: 64,
            },
            64,
        );
    }
    Some(vec![write_loc(k_loc(dst_k), result, false)])
}

/// Read an EVEX vector operand or a `{1toN}` broadcast memory operand.
fn read_evex_vec_or_broadcast(
    instruction: &Instruction,
    op_index: u32,
    lanes: usize,
    broadcast_lane: u8,
) -> Option<Vec<Value>> {
    if instruction.is_broadcast() && instruction.op_kind(op_index) == OpKind::Memory {
        let scalar = read(mem_loc(instruction, u16::from(broadcast_lane), 0)?);
        let bcast = intrinsic(
            X86IntrinsicOp::Broadcast {
                lane: broadcast_lane,
                float: false,
            },
            vec![scalar],
        );
        return Some(vec![bcast; lanes]);
    }
    if instruction.is_broadcast() {
        return None;
    }
    read_evex_vec(instruction, op_index, lanes)
}

/// Extract the opmask bits for quarter `q` of an EVEX operation with `lane`-bit
/// elements.
fn evex_quarter_mask(mask_val: &Value, q: usize, lane: u8) -> Value {
    let shift = (q * (128 / usize::from(lane))) as u64;
    if shift == 0 {
        mask_val.clone()
    } else {
        binary(
            BinaryOp::ShiftRight,
            mask_val.clone(),
            Value::Constant {
                value: shift,
                bits: 64,
            },
            64,
        )
    }
}

/// Apply optional `{k1..k7}` merging or `{k1..k7}{z}` zeroing masking to EVEX
/// quarter results.
fn apply_evex_mask(
    instruction: &Instruction,
    dst: usize,
    lane: u8,
    vals: Vec<Value>,
) -> Option<Vec<Value>> {
    let mask_reg = instruction.op_mask();
    if mask_reg == Register::None {
        if instruction.zeroing_masking() {
            return None;
        }
        return Some(vals);
    }
    if !mask_reg.is_k() || mask_reg.number() >= 8 {
        return None;
    }
    let lanes = vals.len();
    let total_bits = (lanes * (128 / usize::from(lane))) as u8;
    let mask_val = read_k_masked(mask_reg.number(), total_bits);
    let zeroing = instruction.zeroing_masking();
    let mut out = Vec::with_capacity(lanes);
    for (q, val) in vals.into_iter().enumerate() {
        let qmask = evex_quarter_mask(&mask_val, q, lane);
        let blended = if zeroing {
            intrinsic(
                X86IntrinsicOp::OpmaskBlend {
                    lane,
                    zeroing: true,
                },
                vec![qmask, val],
            )
        } else {
            intrinsic(
                X86IntrinsicOp::OpmaskBlend {
                    lane,
                    zeroing: false,
                },
                vec![qmask, read_evex_quarter(dst, q), val],
            )
        };
        out.push(blended);
    }
    Some(out)
}

/// Schema 51 EVEX integer families: masked/zero-masked `vmovdqu*`/`vmovdqa*`,
/// `vpminsd`/`vpminsq`/`vpmaxsd`/`vpmaxsq`/`vpminud`/`vpminuq`/`vpmaxud`/`vpmaxuq`,
/// `vpshufd`, `vpblendmb/w/d/q`, `vpmovsxdq`/`vpmovzxdq`, and masked/broadcast
/// `vpaddd/q`/`vpsubd/q`/`vpandd/q`/`vpord/q`/`vpxord/q`.
fn lift_evex_schema51(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Mnemonic::*;
    let has_mask = instruction.op_mask() != Register::None || instruction.zeroing_masking();
    let has_bcast = instruction.is_broadcast();
    match instruction.mnemonic() {
        Vmovdqu8 | Vmovdqu16 | Vmovdqu32 | Vmovdqu64 | Vmovdqa32 | Vmovdqa64
            if has_mask && !has_bcast =>
        {
            let lane = match instruction.mnemonic() {
                Vmovdqu8 => 8,
                Vmovdqu16 => 16,
                Vmovdqu32 | Vmovdqa32 => 32,
                _ => 64,
            };
            lift_evex_masked_move(instruction, lane)
        }
        Vpblendmb => lift_evex_blendm(instruction, 8),
        Vpblendmw => lift_evex_blendm(instruction, 16),
        Vpblendmd => lift_evex_blendm(instruction, 32),
        Vpblendmq => lift_evex_blendm(instruction, 64),
        Vpminsd => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Minimum,
                lane: 32,
            },
            32,
        ),
        Vpminsq => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Minimum,
                lane: 64,
            },
            64,
        ),
        Vpmaxsd => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Maximum,
                lane: 32,
            },
            32,
        ),
        Vpmaxsq => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Maximum,
                lane: 64,
            },
            64,
        ),
        Vpminud => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::MinimumUnsigned,
                lane: 32,
            },
            32,
        ),
        Vpminuq => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::MinimumUnsigned,
                lane: 64,
            },
            64,
        ),
        Vpmaxud => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::MaximumUnsigned,
                lane: 32,
            },
            32,
        ),
        Vpmaxuq => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::MaximumUnsigned,
                lane: 64,
            },
            64,
        ),
        Vpshufd => lift_evex_pshufd(instruction),
        Vpmovsxdq if !has_bcast => lift_evex_extend_dq(instruction, true),
        Vpmovzxdq if !has_bcast => lift_evex_extend_dq(instruction, false),
        Vpaddd if has_mask || has_bcast => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Add,
                lane: 32,
            },
            32,
        ),
        Vpaddq if has_mask || has_bcast => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Add,
                lane: 64,
            },
            64,
        ),
        Vpsubd if has_mask || has_bcast => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Subtract,
                lane: 32,
            },
            32,
        ),
        Vpsubq if has_mask || has_bcast => lift_evex_binary_ext(
            instruction,
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Subtract,
                lane: 64,
            },
            64,
        ),
        Vpandd if has_mask || has_bcast => lift_evex_logic_ext(instruction, BinaryOp::And, 32),
        Vpandq if has_mask || has_bcast => lift_evex_logic_ext(instruction, BinaryOp::And, 64),
        Vpord if has_mask || has_bcast => lift_evex_logic_ext(instruction, BinaryOp::Or, 32),
        Vporq if has_mask || has_bcast => lift_evex_logic_ext(instruction, BinaryOp::Or, 64),
        Vpxord if has_mask || has_bcast => lift_evex_logic_ext(instruction, BinaryOp::Xor, 32),
        Vpxorq if has_mask || has_bcast => lift_evex_logic_ext(instruction, BinaryOp::Xor, 64),
        _ => None,
    }
}

fn lift_evex_masked_move(instruction: &Instruction, lane: u8) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let mask_reg = instruction.op_mask();
    if !mask_reg.is_k() || mask_reg.number() >= 8 {
        return None;
    }
    match (instruction.op0_kind(), instruction.op1_kind()) {
        (OpKind::Register, OpKind::Register | OpKind::Memory) => {
            let (dst, lanes) = evex_vec_reg(instruction, 0)?;
            let vals = read_evex_vec(instruction, 1, lanes)?;
            let masked = apply_evex_mask(instruction, dst, lane, vals)?;
            Some(finish_evex_vec(dst, masked))
        }
        (OpKind::Memory, OpKind::Register) => {
            if instruction.zeroing_masking() {
                return None;
            }
            let (src, lanes) = evex_vec_reg(instruction, 1)?;
            let total_bits = (lanes * (128 / usize::from(lane))) as u8;
            let mask_val = read_k_masked(mask_reg.number(), total_bits);
            let mut vals = Vec::with_capacity(lanes);
            for q in 0..lanes {
                let old = read(mem_loc(instruction, 128, (q as i64) * 16)?);
                let qmask = evex_quarter_mask(&mask_val, q, lane);
                vals.push(intrinsic(
                    X86IntrinsicOp::OpmaskBlend {
                        lane,
                        zeroing: false,
                    },
                    vec![qmask, old, read_evex_quarter(src, q)],
                ));
            }
            if lanes == 1 {
                return Some(vec![write_loc(
                    mem_loc(instruction, 128, 0)?,
                    vals.into_iter().next()?,
                    false,
                )]);
            }
            let address = effective_address_with_absolute(instruction, true)?;
            if address.segment.is_some() {
                return None;
            }
            if lanes == 2 {
                let mut iter = vals.into_iter();
                return Some(vec![Effect::StorePair {
                    address,
                    element_bits: 128,
                    first: iter.next()?,
                    second: Box::new(iter.next()?),
                }]);
            }
            Some(vec![Effect::StoreMemoryLanes {
                address,
                register_bits: 128,
                lane_bits: 64,
                values: vals,
            }])
        }
        _ => None,
    }
}

fn lift_evex_blendm(instruction: &Instruction, lane: u8) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (dst, lanes) = evex_vec_reg(instruction, 0)?;
    let a = read_evex_vec(instruction, 1, lanes)?;
    let b = read_evex_vec_or_broadcast(instruction, 2, lanes, lane)?;
    let mask_reg = instruction.op_mask();
    if mask_reg == Register::None {
        if instruction.zeroing_masking() {
            return None;
        }
        return Some(finish_evex_vec(dst, b));
    }
    if !mask_reg.is_k() || mask_reg.number() >= 8 {
        return None;
    }
    let total_bits = (lanes * (128 / usize::from(lane))) as u8;
    let mask_val = read_k_masked(mask_reg.number(), total_bits);
    let zeroing = instruction.zeroing_masking();
    let mut vals = Vec::with_capacity(lanes);
    for (q, (av, bv)) in a.into_iter().zip(b).enumerate() {
        let qmask = evex_quarter_mask(&mask_val, q, lane);
        let blended = if zeroing {
            intrinsic(
                X86IntrinsicOp::OpmaskBlend {
                    lane,
                    zeroing: true,
                },
                vec![qmask, bv],
            )
        } else {
            intrinsic(
                X86IntrinsicOp::OpmaskBlend {
                    lane,
                    zeroing: false,
                },
                vec![qmask, av, bv],
            )
        };
        vals.push(blended);
    }
    Some(finish_evex_vec(dst, vals))
}

fn lift_evex_binary_ext(
    instruction: &Instruction,
    op: X86IntrinsicOp,
    lane: u8,
) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (dst, lanes) = evex_vec_reg(instruction, 0)?;
    let a = read_evex_vec(instruction, 1, lanes)?;
    let b = read_evex_vec_or_broadcast(instruction, 2, lanes, lane)?;
    let vals: Vec<Value> = a
        .into_iter()
        .zip(b)
        .map(|(x, y)| intrinsic(op, vec![x, y]))
        .collect();
    let masked = apply_evex_mask(instruction, dst, lane, vals)?;
    Some(finish_evex_vec(dst, masked))
}

fn lift_evex_logic_ext(instruction: &Instruction, op: BinaryOp, lane: u8) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 {
        return None;
    }
    let (dst, lanes) = evex_vec_reg(instruction, 0)?;
    let a = read_evex_vec(instruction, 1, lanes)?;
    let b = read_evex_vec_or_broadcast(instruction, 2, lanes, lane)?;
    let vals: Vec<Value> = a
        .into_iter()
        .zip(b)
        .map(|(x, y)| binary(op, x, y, 128))
        .collect();
    let masked = apply_evex_mask(instruction, dst, lane, vals)?;
    Some(finish_evex_vec(dst, masked))
}

fn lift_evex_pshufd(instruction: &Instruction) -> Option<Vec<Effect>> {
    if instruction.op_count() != 3 || instruction.op2_kind() != OpKind::Immediate8 {
        return None;
    }
    let (dst, lanes) = evex_vec_reg(instruction, 0)?;
    let src = read_evex_vec_or_broadcast(instruction, 1, lanes, 32)?;
    let imm = imm8_val(imm8(instruction, 2)?);
    let op = X86IntrinsicOp::ShuffleImmediate {
        shuffle: X86ImmediateShuffle::Dwords,
    };
    let vals: Vec<Value> = src
        .into_iter()
        .map(|a| intrinsic(op, vec![a, imm.clone()]))
        .collect();
    let masked = apply_evex_mask(instruction, dst, 32, vals)?;
    Some(finish_evex_vec(dst, masked))
}

fn lift_evex_extend_dq(instruction: &Instruction, signed: bool) -> Option<Vec<Effect>> {
    if instruction.op_count() != 2 {
        return None;
    }
    let (dst, lanes) = evex_vec_reg(instruction, 0)?;
    let op = X86IntrinsicOp::Extend {
        signed,
        from: 32,
        to: 64,
    };
    // Each 128-bit output quarter consumes one 64-bit input slice (two i32 -> two i64).
    let slices: Vec<Value> = match instruction.op1_kind() {
        OpKind::Register => {
            let (src, src_lanes) = evex_vec_reg(instruction, 1)?;
            let needed_src_lanes = match lanes {
                1 | 2 => 1,
                4 => 2,
                _ => return None,
            };
            if src_lanes != needed_src_lanes {
                return None;
            }
            let mut out = Vec::with_capacity(lanes);
            for q in 0..lanes {
                let src_q = q / 2;
                let low_bit = ((q % 2) * 64) as u8;
                let root = if src_q == 0 {
                    XMM_ROOTS[src].into()
                } else {
                    YMMH_ROOTS[src].into()
                };
                out.push(read(Location::Register {
                    slice: RegisterSlice {
                        root,
                        low_bit,
                        bits: 64,
                    },
                }));
            }
            out
        }
        OpKind::Memory => {
            let mut out = Vec::with_capacity(lanes);
            for q in 0..lanes {
                out.push(read(mem_loc(instruction, 64, (q as i64) * 8)?));
            }
            out
        }
        _ => return None,
    };
    let vals: Vec<Value> = slices.into_iter().map(|s| intrinsic(op, vec![s])).collect();
    let masked = apply_evex_mask(instruction, dst, 64, vals)?;
    Some(finish_evex_vec(dst, masked))
}

#[cfg(test)]
#[path = "x86_simd_vector_tests.rs"]
mod tests;
