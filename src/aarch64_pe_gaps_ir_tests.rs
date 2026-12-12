use super::*;

fn writes(effects: &[Effect]) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Write {
                destination: Location::Register { slice },
                ..
            } => Some(format!("{}:{}", slice.root, slice.bits)),
            _ => None,
        })
        .collect()
}

#[test]
fn structure_loads_write_every_register_whole_and_wrap_at_v31() {
    // ld2 {v0.8b, v1.8b}, [x0]; ld4 {v30.4s, v31.4s, v0.4s, v1.4s}, [x2], #64
    let (status, effects) = lift(0x0c40_8000).unwrap();
    assert_eq!(status, LiftStatus::Exact);
    assert_eq!(writes(&effects), ["v0:128", "v1:128"]);
    let (_, effects) = lift(0x4cdf_085e).unwrap();
    assert_eq!(
        writes(&effects),
        ["v30:128", "v31:128", "v0:128", "v1:128", "x2:64"]
    );
}

#[test]
fn structure_stores_are_one_memory_effect_of_whole_chunks() {
    // st2 {v0.8h, v1.8h}, [x1]: two chunks; st4 {v0.8b - v3.8b}, [x1]: two;
    // st4 {v4.16b - v7.16b}, [x1], x3: four, then the register post-index.
    for (word, chunks, post) in [
        (0x4c00_8420_u32, 2, false),
        (0x0c00_0020, 2, false),
        (0x0c00_8020, 1, false),
        (0x4c83_0024, 4, true),
    ] {
        let (_, effects) = lift(word).unwrap();
        let Effect::StoreMemoryLanes {
            register_bits,
            values,
            ..
        } = &effects[0]
        else {
            panic!("{word:08x}: {effects:?}");
        };
        assert_eq!((*register_bits, values.len()), (128, chunks), "{word:08x}");
        assert_eq!(effects.len(), 1 + usize::from(post), "{word:08x}");
    }
}

#[test]
fn reserved_single_lane_and_three_register_forms_stay_opaque() {
    for word in [
        0x0c40_8c00, // ld2 {v0.1d, v1.1d}: reserved
        0x0c40_4000, // ld3 {v0.8b - v2.8b}
        0x4c00_4000, // st3
        0x0d40_4400, // ld1 {v0.h}[..] with size<0> set: reserved
        0x0d00_c000, // a replicating store: reserved
        0x4c40_7000, // ld1 {v0.16b}: schema 28 lifts it, not this module
        0x0c41_8000, // a nonzero Rm in the no-offset class
    ] {
        assert!(lift(word).is_none(), "{word:08x}");
        assert!(!candidate(word), "{word:08x}");
    }
}

#[test]
fn signed_register_offset_loads_need_a_valid_extend_option() {
    // ldrsb x0, [x0, x1]; ldrsh w2, [x3, w4, sxtw #1]
    for word in [0x38a1_6800_u32, 0x78e4_d862] {
        let (status, effects) = lift(word).unwrap();
        assert_eq!(status, LiftStatus::Exact, "{word:08x}");
        assert_eq!(effects.len(), 1, "{word:08x}");
    }
    // option 000 (UXTB) is reserved for loads.
    let (status, _) = lift(0x38a1_0800).unwrap();
    assert_eq!(status, LiftStatus::Opaque);
}

#[test]
fn row_80_is_selected_only_for_graphs_with_a_schema_60_lift() {
    use crate::decompile::profile::{
        AARCH64_PE_GAPS_PROFILE, aarch64_pe_gaps, base_profile_id, current, for_graph,
        pe_catch_continuation,
    };
    let mut graph = crate::decompile::macho_cleanup::tests::fixture();
    graph.architecture = "aarch64".to_owned();
    graph.format = "pe".to_owned();
    graph.exception_cleanup = None;
    graph.call_targets.clear();
    graph.blocks.truncate(1);
    let instructions = &mut graph.blocks[0].instructions;
    instructions.truncate(1);
    instructions[0].size = 4;
    instructions[0].flow = "next".into();
    instructions[0].bytes = crate::analysis::RecordBytes::from_hex("0080400c").unwrap(); // ld2 {v0.8b, v1.8b}, [x0]
    let row = aarch64_pe_gaps();
    assert_eq!((row.id, row.ir_schema), (AARCH64_PE_GAPS_PROFILE, 60));
    assert_eq!(for_graph(row, &graph), row);
    assert_eq!(base_profile_id(for_graph(current(), &graph).id), 83);
    // The dispatcher before v121 keeps its selection.
    assert_ne!(
        base_profile_id(for_graph(pe_catch_continuation(), &graph).id),
        AARCH64_PE_GAPS_PROFILE
    );
    // Mach-O graphs and graphs without such an instruction keep row 73's.
    for (format, bytes) in [
        ("macho", "0080400c"),
        ("pe", "1f2003d5"),
        ("elf", "0040400c"),
    ] {
        graph.format = format.to_owned();
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex(bytes).unwrap();
        assert_eq!(
            for_graph(row, &graph),
            for_graph(pe_catch_continuation(), &graph),
            "{format} {bytes}"
        );
        assert_ne!(
            base_profile_id(for_graph(row, &graph).id),
            AARCH64_PE_GAPS_PROFILE
        );
    }
}

#[test]
fn lifts_pairwise_extrema_advsimd_fp_converts_and_extra_fmov() {
    use crate::ir::aarch64_intrinsic;

    // UMAXP / SMAXP / UMINP / SMINP: 0x6e22_a420 = umaxp v0.16b, v1.16b, v2.16b
    for (word, max, signed, bits, lane) in [
        (0x6e22_a420_u32, true, false, 128u8, 8u8),
        (0x2e22_a420, true, false, 64, 8),
        (0x4ea2_a420, true, true, 128, 32),
        (0x6e62_ac20, false, false, 128, 16),
        (0x0ea2_ac20, false, true, 64, 32),
    ] {
        assert!(candidate(word), "{word:08x}");
        let (status, effects) = lift(word).expect("pairwise extreme");
        assert_eq!(status, LiftStatus::Exact);
        assert!(matches!(
            effects.as_slice(),
            [Effect::Write {
                value: Value::Aarch64Intrinsic {
                    op: Aarch64IntrinsicOp::PairwiseExtreme {
                        maximum: m,
                        signed: s,
                        bits: b,
                        lane: l,
                    },
                    operands,
                },
                ..
            }] if (*m, *s, *b, *l, operands.len()) == (max, signed, bits, lane, 2)
        ));
    }
    // Reserved size=11 for UMAXP must stay opaque.
    assert!(lift(0x6ee2_a420).is_none());

    // Exact evaluation of UMAXP v.4s and SMINP v.2s.
    let a = (10u128) | (40u128 << 32) | (30u128 << 64) | (20u128 << 96);
    let b = (5u128) | (15u128 << 32) | (99u128 << 64) | (1u128 << 96);
    let got = aarch64_intrinsic::evaluate(
        Aarch64IntrinsicOp::PairwiseExtreme {
            maximum: true,
            signed: false,
            bits: 128,
            lane: 32,
        },
        &[a, b],
    )
    .expect("eval umaxp");
    assert_eq!(got, 40 | (30 << 32) | (15 << 64) | (99 << 96));

    // AdvSIMD scalar and vector SCVTF / UCVTF / FCVTZS / FCVTZU.
    for (word, expected_op, expected_bits, expected_lane) in [
        (
            0x5e61_d820_u32,
            Aarch64VectorFloatOp::ConvertFromSigned,
            64u16,
            64u16,
        ), // scvtf d0, d1
        (
            0x7e21_d820,
            Aarch64VectorFloatOp::ConvertFromUnsigned,
            32,
            32,
        ), // ucvtf s0, s1
        (
            0x4e61_d820,
            Aarch64VectorFloatOp::ConvertFromSigned,
            128,
            64,
        ), // scvtf v0.2d, v1.2d
        (0x0e21_d820, Aarch64VectorFloatOp::ConvertFromSigned, 64, 32), // scvtf v0.2s, v1.2s
        (
            0x5ee1_b820,
            Aarch64VectorFloatOp::ConvertToSignedTowardZero,
            64,
            64,
        ), // fcvtzs d0, d1
        (
            0x7ea1_b820,
            Aarch64VectorFloatOp::ConvertToUnsignedTowardZero,
            32,
            32,
        ), // fcvtzu s0, s1
        (
            0x4ee1_b820,
            Aarch64VectorFloatOp::ConvertToSignedTowardZero,
            128,
            64,
        ), // fcvtzs v0.2d, v1.2d
        (
            0x2ea1_b820,
            Aarch64VectorFloatOp::ConvertToUnsignedTowardZero,
            64,
            32,
        ), // fcvtzu v0.2s, v1.2s
    ] {
        assert!(candidate(word), "{word:08x}");
        let (status, effects) = lift(word).expect("advsimd fp convert");
        assert_eq!(status, LiftStatus::Exact);
        assert!(matches!(
            effects.as_slice(),
            [Effect::Aarch64VectorFloat {
                op,
                bits,
                lane_bits,
                ..
            }] if (*op, *bits, *lane_bits) == (expected_op, expected_bits, expected_lane)
        ));
    }
    // Undefined sz=1, Q=0 vector forms stay opaque.
    assert!(lift(0x0e61_d820).is_none());
    assert!(lift(0x0ee1_b820).is_none());

    // Extra FMOV: X0 <- V1.D[1], V0.D[1] <- X1, vector imm V0.4S / V0.2D / V0.2S.
    let (status, effects) = lift(0x9eae_0020).expect("fmov x0, v1.d[1]");
    assert_eq!(status, LiftStatus::Exact);
    assert!(matches!(
        effects.as_slice(),
        [Effect::Write {
            destination: Location::Register { slice },
            value: Value::Read { location },
            ..
        }] if slice.root == "x0" && slice.bits == 64
            && matches!(location.as_ref(), Location::Register { slice: s } if s.root == "v1" && s.low_bit == 64 && s.bits == 64)
    ));
    let (status, effects) = lift(0x9eaf_0020).expect("fmov v0.d[1], x1");
    assert_eq!(status, LiftStatus::Exact);
    assert!(matches!(
        effects.as_slice(),
        [Effect::Write {
            destination: Location::Register { slice },
            ..
        }] if slice.root == "v0" && slice.low_bit == 64 && slice.bits == 64
    ));
    // fmov v0.4s, #1.0 (Q=1, op=0, imm8=0x70 -> abc=011, defgh=10000 -> 0x4f03_f600)
    let (status, effects) = lift(0x4f03_f600).expect("fmov v0.4s, #1.0");
    assert_eq!(status, LiftStatus::Exact);
    assert!(matches!(
        effects.as_slice(),
        [Effect::Write {
            value: Value::RepeatLane {
                value,
                bits: 128,
                lane_bits: 32,
            },
            ..
        }] if matches!(value.as_ref(), Value::Constant { value: 0x3f80_0000, bits: 32 })
    ));
    // fmov v0.2d, #1.0 (Q=1, op=1, imm8=0x70 -> 0x6f03_f600)
    let (status, effects) = lift(0x6f03_f600).expect("fmov v0.2d, #1.0");
    assert_eq!(status, LiftStatus::Exact);
    assert!(matches!(
        effects.as_slice(),
        [Effect::Write {
            value: Value::RepeatLane {
                value,
                bits: 128,
                lane_bits: 64,
            },
            ..
        }] if matches!(value.as_ref(), Value::Constant { value: 0x3ff0_0000_0000_0000, bits: 64 })
    ));

    // Legacy schema < 60 keeps these instructions opaque (bit-identical backward compatibility).
    let mut graph = crate::decompile::macho_cleanup::tests::fixture();
    graph.architecture = "aarch64".to_owned();
    graph.format = "elf".to_owned();
    graph.blocks.truncate(1);
    graph.blocks[0].instructions.truncate(1);
    graph.blocks[0].instructions[0].size = 4;
    graph.blocks[0].instructions[0].flow = "next".into();
    for bytes in ["20a4226e", "20d8615e", "20b8e15e", "2000ae9e"] {
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex(bytes).unwrap();
        let rec = &graph.blocks[0].instructions[0];
        assert_eq!(
            crate::ir::lift_aarch64_record(
                &graph,
                rec,
                crate::ir::AARCH64_SYSTEM_IR_SCHEMA_VERSION
            )
            .status,
            LiftStatus::Opaque,
            "schema 47 must keep {bytes} opaque"
        );
        assert_eq!(
            crate::ir::lift_aarch64_record(
                &graph,
                rec,
                crate::ir::AARCH64_PE_GAPS_IR_SCHEMA_VERSION
            )
            .status,
            LiftStatus::Exact,
            "schema 60 must lift {bytes}"
        );
    }
}

#[test]
fn schema_61_bounds_pure_compute_and_models_fp_status_without_clobbering_sp() {
    use crate::analysis::{
        AnalysisStatus, Block, BoundaryConfidence, FunctionGraph, InstructionRecord, Limits,
    };
    use crate::decompile::{pipeline, profile};
    use crate::ir::{
        AARCH64_BOUNDED_OPAQUE_IR_SCHEMA_VERSION, AARCH64_PE_GAPS_IR_SCHEMA_VERSION,
        lift_aarch64_record, lift_function_for_schema,
    };

    let mk_graph = |words: &[(u32, &str)]| {
        let mut insns = Vec::with_capacity(words.len());
        let mut addr = 0x4000_u64;
        for (i, &(word, flow)) in words.iter().enumerate() {
            let successors = if flow == "return" || i + 1 == words.len() {
                Vec::new()
            } else {
                vec![addr + 4]
            };
            insns.push(InstructionRecord {
                address: addr,
                size: 4,
                bytes: crate::analysis::RecordBytes::new(&word.to_le_bytes()),
                text: String::new(),
                flow: flow.to_owned().into(),
                successors: successors.into(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            });
            addr += 4;
        }
        FunctionGraph {
            schema_version: crate::analysis::AARCH64_LITERAL_LOAD_SCHEMA,
            stage: "reachable_disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: 0x4000,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Verified,
            instruction_count: insns.len(),
            blocks: vec![Block {
                start: 0x4000,
                instructions: insns,
                successors: smallvec::SmallVec::new(),
            }],
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        }
    };

    // Pure unmodeled compute: frecpe v0.4s, v1.4s (0x4ea1_d820) and fjcvtzs w0, d1 (0x1e7e_0020).
    let g_frecpe = mk_graph(&[(0x4ea1_d820, "next")]);
    let rec = &g_frecpe.blocks[0].instructions[0];
    assert_eq!(
        lift_aarch64_record(&g_frecpe, rec, AARCH64_PE_GAPS_IR_SCHEMA_VERSION).status,
        LiftStatus::Opaque,
        "schema 60 must stay bit-identical (Opaque)"
    );
    let lifted_frecpe =
        lift_aarch64_record(&g_frecpe, rec, AARCH64_BOUNDED_OPAQUE_IR_SCHEMA_VERSION);
    assert_eq!(lifted_frecpe.status, LiftStatus::Partial);
    assert!(matches!(
        lifted_frecpe.effects.as_slice(),
        [Effect::BoundedOpaque {
            registers,
            flags: false,
            memory: false,
            ..
        }] if registers == &["v0".to_owned(), "fpsr".to_owned()]
    ));

    let g_fjcvtzs = mk_graph(&[(0x1e7e_0020, "next")]);
    let lifted_fjcvtzs = lift_aarch64_record(
        &g_fjcvtzs,
        &g_fjcvtzs.blocks[0].instructions[0],
        AARCH64_BOUNDED_OPAQUE_IR_SCHEMA_VERSION,
    );
    assert_eq!(lifted_fjcvtzs.status, LiftStatus::Partial);
    assert!(matches!(
        lifted_fjcvtzs.effects.as_slice(),
        [Effect::BoundedOpaque {
            registers,
            flags: true,
            memory: false,
            ..
        }] if registers == &["x0".to_owned(), "fpsr".to_owned()]
    ));

    // Memory / system / SP-writing instructions MUST stay Effect::Opaque even at schema 61.
    for (label, word) in [
        ("ld3 memory", 0x0c40_4000_u32),
        ("st3 memory", 0x4c00_4000),
        ("mrs svcr", 0xd53b_4240),
        ("msr spsel", 0xd518_4200),
        ("addg sp", 0x9180_03ff),
    ] {
        let g = mk_graph(&[(word, "next")]);
        let lifted = lift_aarch64_record(
            &g,
            &g.blocks[0].instructions[0],
            AARCH64_BOUNDED_OPAQUE_IR_SCHEMA_VERSION,
        );
        assert_eq!(
            lifted.status,
            LiftStatus::Opaque,
            "{label} must stay Opaque"
        );
        assert!(
            matches!(lifted.effects.as_slice(), [Effect::Opaque { .. }]),
            "{label}: {:?}",
            lifted.effects
        );
    }

    // End-to-end: frecpe v0.4s, v1.4s + mrs x2, fpcr + msr fpcr, x2 preserve sp and x10.
    let g_live = mk_graph(&[
        (0xd100_43ff, "next"),   // sub sp, sp, #0x10
        (0xd280_00ea, "next"),   // mov x10, #7
        (0xf900_03ea, "next"),   // str x10, [sp]
        (0x4ea1_d820, "next"),   // frecpe v0.4s, v1.4s (BoundedOpaque -> v0, fpsr only)
        (0xd53b_4402, "next"),   // mrs x2, fpcr
        (0xd51b_4402, "next"),   // msr fpcr, x2
        (0xf940_03eb, "next"),   // ldr x11, [sp]
        (0x8b0b_0140, "next"),   // add x0, x10, x11
        (0x8b02_0000, "next"),   // add x0, x0, x2
        (0x9100_43ff, "next"),   // add sp, sp, #0x10
        (0xd65f_03c0, "return"), // ret
    ]);
    assert_eq!(
        profile::base_profile_id(profile::for_graph(profile::current(), &g_live).id),
        profile::AARCH64_BOUNDED_OPAQUE_PROFILE
    );
    let out_live = pipeline::run(&g_live, &pipeline::Context::current());
    let text_live = out_live.decompilation.text();
    assert!(
        !text_live.contains("unknown_sp"),
        "sp must stay live:\n{text_live}"
    );
    assert!(
        !text_live.contains("unknown_x10"),
        "x10 must stay live:\n{text_live}"
    );
    assert!(
        text_live.contains("__mrs_fpcr"),
        "mrs fpcr must render:\n{text_live}"
    );
    assert!(
        text_live.contains("__msr_fpcr"),
        "msr fpcr must render:\n{text_live}"
    );

    // Reading the clobbered destination (v0) after frecpe must still produce an unknown.
    let g_clobber = mk_graph(&[
        (0x4ea1_d820, "next"),   // frecpe v0.4s, v1.4s
        (0x9e66_0000, "next"),   // fmov x0, d0
        (0xd65f_03c0, "return"), // ret
    ]);
    let ir_clobber = lift_function_for_schema(&g_clobber, AARCH64_BOUNDED_OPAQUE_IR_SCHEMA_VERSION);
    assert_eq!(
        ir_clobber.blocks[0].instructions[0].status,
        LiftStatus::Partial
    );
    let out_clobber = pipeline::run(&g_clobber, &pipeline::Context::current());
    let text_clobber = out_clobber.decompilation.text();
    assert!(
        text_clobber.contains("unknown_v0"),
        "clobbered destination v0 must be unknown:\n{text_clobber}"
    );
}
