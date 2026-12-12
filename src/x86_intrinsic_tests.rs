use super::*;

fn f32x4(lanes: [f32; 4]) -> u128 {
    lanes.iter().enumerate().fold(0u128, |acc, (i, &v)| {
        acc | (u128::from(v.to_bits()) << (32 * i))
    })
}

fn f64x2(lanes: [f64; 2]) -> u128 {
    lanes.iter().enumerate().fold(0u128, |acc, (i, &v)| {
        acc | (u128::from(v.to_bits()) << (64 * i))
    })
}

fn bytes(b: [u8; 16]) -> u128 {
    u128::from_le_bytes(b)
}

#[test]
fn integer_lane_operations_match_intel_sdm() {
    let a = bytes([
        0, 1, 127, 128, 255, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200,
    ]);
    let b = bytes([
        0, 2, 1, 128, 1, 15, 20, 10, 40, 250, 60, 71, 80, 89, 100, 100,
    ]);

    assert_eq!(
        evaluate(
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::CompareEqual,
                lane: 8
            },
            &[a, b]
        ),
        Some(bytes([
            0xff, 0, 0, 0xff, 0, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0
        ]))
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::MinimumUnsigned,
                lane: 8
            },
            &[a, b]
        ),
        Some(bytes([
            0, 1, 1, 128, 1, 10, 20, 10, 40, 50, 60, 70, 80, 89, 100, 100
        ]))
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::MaximumUnsigned,
                lane: 8
            },
            &[a, b]
        ),
        Some(bytes([
            0, 2, 127, 128, 255, 15, 20, 30, 40, 250, 60, 71, 80, 90, 100, 200
        ]))
    );
    // Signed greater-than on bytes: 127 > -128 (0x80), -1 (0xff) < 1.
    let gt = evaluate(
        X86IntrinsicOp::Lanes {
            lanes: X86LaneOp::CompareGreater,
            lane: 8,
        },
        &[
            bytes([127, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            bytes([0x80, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ],
    )
    .unwrap();
    assert_eq!(gt & 0xffff, 0x00ff);

    // Signed and unsigned saturating add/sub on bytes.
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::AddSaturate,
                lane: 8
            },
            &[0x80_7f, 0x80_01],
        ),
        Some(0x80_7f)
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::AddSaturateUnsigned,
                lane: 8
            },
            &[0xfe_10, 0x05_20],
        ),
        Some(0xff_30)
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::SubtractSaturateUnsigned,
                lane: 8
            },
            &[0x05_30, 0x10_10],
        ),
        Some(0x00_20)
    );

    // PMADDWD: (2*3 + (-4)*5) = -14 = 0xfffffff2 in lane 0.
    let madd = evaluate(
        X86IntrinsicOp::Lanes {
            lanes: X86LaneOp::MultiplyAdd,
            lane: 16,
        },
        &[0xfffc_0002, 0x0005_0003],
    )
    .unwrap();
    assert_eq!(madd as u32, (-14i32) as u32);

    // PSADBW: sum(|10-4| + |2-5|) = 9 in low qword.
    let sad = evaluate(
        X86IntrinsicOp::Lanes {
            lanes: X86LaneOp::SumAbsoluteDifferences,
            lane: 8,
        },
        &[0x020a, 0x0504],
    )
    .unwrap();
    assert_eq!(sad, 9);

    // PMULUDQ: even 32-bit lanes multiplied unsigned to 64 bits.
    let mulu = evaluate(
        X86IntrinsicOp::Lanes {
            lanes: X86LaneOp::MultiplyEvenUnsigned,
            lane: 32,
        },
        &[0xffff_ffff_u128, 2],
    )
    .unwrap();
    assert_eq!(mulu, 0x1_ffff_fffe);

    // PHADDD: [a0+a1, a2+a3, b0+b1, b2+b3].
    let hadd = evaluate(
        X86IntrinsicOp::Lanes {
            lanes: X86LaneOp::HorizontalAdd,
            lane: 32,
        },
        &[
            1u128 | (2 << 32) | (3 << 64) | (4 << 96),
            10u128 | (20 << 32) | (30 << 64) | (40 << 96),
        ],
    )
    .unwrap();
    assert_eq!(hadd, 3u128 | (7 << 32) | (30 << 64) | (70 << 96));
}

#[test]
fn shuffle_unpack_pack_blend_shift_and_masks() {
    // PSHUFB: index with bit 7 set clears the byte.
    let src = bytes([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    let idx = bytes([15, 0x80, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x81]);
    assert_eq!(
        evaluate(X86IntrinsicOp::ShuffleBytes, &[src, idx]),
        Some(bytes([15, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
    );

    // PMOVMSKB: collects bit 7 of each byte.
    let mask_in = bytes([0x80, 0, 0xff, 0x7f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x80]);
    assert_eq!(
        evaluate(X86IntrinsicOp::MoveMask { lane: 8 }, &[mask_in]),
        Some(0x8005)
    );

    // PUNPCKLBW: interleaves low 8 bytes.
    let a = bytes([0, 1, 2, 3, 4, 5, 6, 7, 9, 9, 9, 9, 9, 9, 9, 9]);
    let b = bytes([10, 11, 12, 13, 14, 15, 16, 17, 8, 8, 8, 8, 8, 8, 8, 8]);
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Unpack {
                high: false,
                lane: 8,
                float: false
            },
            &[a, b]
        ),
        Some(bytes([
            0, 10, 1, 11, 2, 12, 3, 13, 4, 14, 5, 15, 6, 16, 7, 17
        ]))
    );

    // PACKUSWB: saturates signed 16-bit to unsigned 8-bit.
    let lo_words = 0xffff_u128 | (0x0123u128 << 16) | (0x002au128 << 32);
    let packed = evaluate(
        X86IntrinsicOp::Pack {
            unsigned: true,
            lane: 16,
        },
        &[lo_words, 0],
    )
    .unwrap();
    assert_eq!(packed & 0xff_ffff, 0x2a_ff_00);

    // PALIGNR: bytes 1..17 of (a << 128) | b.
    let aligned = evaluate(
        X86IntrinsicOp::AlignRight,
        &[0xaa, 0x1122_3344_5566_7788_u128, 1],
    )
    .unwrap();
    assert_eq!(aligned & 0x00ff_ffff_ffff_ffff, 0x0011_2233_4455_6677);
    assert_eq!(aligned >> 120, 0xaa);

    // Shifts: arithmetic right saturates sign bit when count >= lane.
    assert_eq!(
        evaluate(
            X86IntrinsicOp::ShiftImmediate {
                shift: X86Shift::RightArithmetic,
                lane: 32
            },
            &[0x8000_0000_u128, 40],
        ),
        Some(0xffff_ffff)
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::ShiftImmediate {
                shift: X86Shift::RightLogical,
                lane: 32
            },
            &[0x8000_0000_u128, 32],
        ),
        Some(0)
    );

    // Broadcast and Extend.
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Broadcast {
                lane: 8,
                float: false
            },
            &[0x20]
        ),
        Some(u128::from_le_bytes([0x20; 16]))
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Extend {
                signed: true,
                from: 8,
                to: 32
            },
            &[0x00_00_01_ff]
        ),
        Some(0xffff_ffff_u128 | (1u128 << 32))
    );

    // PCLMULQDQ: 0b11 * 0b101 = 0b1111 in GF(2)[x].
    assert_eq!(
        evaluate(X86IntrinsicOp::CarrylessMultiply, &[0b11, 0b101, 0]),
        Some(0b1111)
    );

    // Permute4x64 high half selects from [low, high].
    let lo = 1u128 | (2u128 << 64);
    let hi = 3u128 | (4u128 << 64);
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Permute4x64 {
                high: true,
                float: false
            },
            &[lo, hi, 0b00_11_10_01]
        ),
        Some(4u128 | (1u128 << 64))
    );
}

#[test]
fn float_compare_round_and_fma_match_sdm() {
    let mxcsr = 0x1f80;
    let a = f32x4([1.5, -2.25, 3.0, 0.0]);
    let b = f32x4([2.5, 4.0, -3.0, 1.0]);
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Float {
                arith: X86FloatArith::Add,
                lane: 32,
                scalar: false,
                status: false,
            },
            &[mxcsr, a, b],
        ),
        Some(f32x4([4.0, 1.75, 0.0, 1.0]))
    );

    // Round with imm8 bit 2 set uses MXCSR rounding mode (nearest-even), even
    // when imm8[1:0] encodes floor (1); status agrees.
    let val = f64x2([1.6, 0.0]);
    let round_op = X86IntrinsicOp::Float {
        arith: X86FloatArith::Round,
        lane: 64,
        scalar: true,
        status: false,
    };
    assert_eq!(
        evaluate(round_op, &[mxcsr, 0, val, 0x05]),
        Some(f64x2([2.0, 0.0]))
    );
    assert_eq!(
        evaluate(round_op.status().unwrap(), &[0, mxcsr, 0, val, 0x05]),
        Some(32) // PE raised
    );
    // Bit 3 suppresses PE.
    assert_eq!(
        evaluate(round_op.status().unwrap(), &[0, mxcsr, 0, val, 0x0d]),
        Some(0)
    );

    // FloatCompare predicate 1 (LT_OS): 1.5 < 2.5 (true), -2.25 < 4.0 (true), 3.0 < -3.0 (false), 0.0 < 1.0 (true).
    assert_eq!(
        evaluate(
            X86IntrinsicOp::FloatCompare {
                predicate: 1,
                lane: 32,
                scalar: false,
                status: false,
            },
            &[mxcsr, a, b],
        ),
        Some(0xffff_ffff_u128 | (0xffff_ffff_u128 << 32) | (0xffff_ffff_u128 << 96))
    );
    assert_eq!(
        X86IntrinsicOp::FloatCompare {
            predicate: 1,
            lane: 32,
            scalar: false,
            status: false,
        }
        .name(),
        "_mm_cmplt_ps"
    );
    assert_eq!(
        X86IntrinsicOp::FloatCompare {
            predicate: 8,
            lane: 32,
            scalar: false,
            status: false,
        }
        .trailing_argument(),
        Some("_CMP_EQ_UQ")
    );

    // FMA scalar: 2.0 * 3.0 + 4.0 = 10.0, upper lane kept from `a`.
    let fma_a = f64x2([2.0, 99.0]);
    let fma_b = f64x2([3.0, 0.0]);
    let fma_c = f64x2([4.0, 0.0]);
    assert_eq!(
        evaluate(
            X86IntrinsicOp::FusedMultiply {
                negate: false,
                subtract: false,
                lane: 64,
                scalar: true,
                status: false,
            },
            &[mxcsr, fma_a, fma_b, fma_c],
        ),
        Some(f64x2([10.0, 99.0]))
    );

    // Non-default rounding mode in MXCSR is undetermined.
    assert!(
        evaluate(
            X86IntrinsicOp::Float {
                arith: X86FloatArith::Add,
                lane: 32,
                scalar: false,
                status: false,
            },
            &[0x3f80, a, b],
        )
        .is_none()
    );
    // Invalid lane width or wrong arity returns None.
    assert!(evaluate(X86IntrinsicOp::MoveMask { lane: 16 }, &[0]).is_none());
    assert!(evaluate(X86IntrinsicOp::ShuffleBytes, &[0]).is_none());
}
