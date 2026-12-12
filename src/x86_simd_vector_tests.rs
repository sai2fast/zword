use iced_x86::{Decoder, DecoderOptions};

use super::*;
use crate::analysis::{
    AnalysisStatus, Block, BoundaryConfidence, FunctionGraph, InstructionRecord, Limits,
};
use crate::decompile::{pipeline, profile};
use crate::ir::{
    LiftStatus, X86_SIMD_IR_SCHEMA_VERSION, graph_has_x86_simd, lift_function_for_schema,
    lift_record_for_schema,
};

fn decode(bytes: &[u8]) -> Instruction {
    let mut decoder = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::NONE);
    let instruction = decoder.decode();
    assert!(!instruction.is_invalid());
    assert_eq!(instruction.len(), bytes.len());
    instruction
}

fn record_at(address: u64, bytes: &[u8], flow: &str) -> InstructionRecord {
    InstructionRecord {
        address,
        size: bytes.len() as u32,
        bytes: crate::analysis::RecordBytes::new(bytes),
        text: String::new(),
        flow: flow.to_owned().into(),
        successors: if flow == "next" {
            smallvec::smallvec![address + bytes.len() as u64]
        } else {
            smallvec::SmallVec::new()
        },
        thumb_it: None,
        jump_table: None,
        go_call: None,
        pe_import: None,
        xbe_kernel_import: None,
    }
}

fn graph_from_insns(format: &str, insns: &[(&[u8], &str)]) -> FunctionGraph {
    let mut address = 0x140001000_u64;
    let mut records = Vec::with_capacity(insns.len());
    for &(bytes, flow) in insns {
        records.push(record_at(address, bytes, flow));
        address += bytes.len() as u64;
    }
    FunctionGraph {
        schema_version: 1,
        stage: "test".to_owned(),
        format: format.to_owned(),
        architecture: "x86_64".to_owned(),
        arm_mode: None,
        entry: 0x140001000,
        limits: Limits {
            max_instructions: 256,
            max_blocks: 64,
        },
        status: AnalysisStatus::Complete,
        boundary_confidence: BoundaryConfidence::Verified,
        instruction_count: records.len(),
        blocks: vec![Block {
            start: 0x140001000,
            instructions: records,
            successors: smallvec::SmallVec::new(),
        }],
        call_targets: Vec::new(),
        exception_cleanup: None,
        warnings: Vec::new(),
    }
}

#[test]
fn lifts_sse_avx_avx2_fma_and_ptest_to_exact_effects() {
    let cases: &[(&str, &[u8])] = &[
        ("pcmpeqb xmm0, xmm1", &[0x66, 0x0f, 0x74, 0xc1]),
        ("pminub xmm7, xmm1", &[0x66, 0x0f, 0xda, 0xf9]),
        ("pmaxub xmm5, xmm1", &[0x66, 0x0f, 0xde, 0xe9]),
        ("pandn xmm5, xmm2", &[0x66, 0x0f, 0xdf, 0xea]),
        ("pmovmskb eax, xmm0", &[0x66, 0x0f, 0xd7, 0xc0]),
        ("pshufb xmm0, xmm1", &[0x66, 0x0f, 0x38, 0x00, 0xc1]),
        ("pshufd xmm0, xmm1, 0x1b", &[0x66, 0x0f, 0x70, 0xc1, 0x1b]),
        ("punpcklbw xmm0, xmm1", &[0x66, 0x0f, 0x60, 0xc1]),
        ("ptest xmm0, xmm1", &[0x66, 0x0f, 0x38, 0x17, 0xc1]),
        ("addps xmm0, xmm1", &[0x0f, 0x58, 0xc1]),
        ("cmpltps xmm0, xmm1", &[0x0f, 0xc2, 0xc1, 0x01]),
        (
            "roundsd xmm0, xmm1, 9",
            &[0x66, 0x0f, 0x3a, 0x0b, 0xc1, 0x09],
        ),
        ("stmxcsr [rsp]", &[0x0f, 0xae, 0x1c, 0x24]),
        ("ldmxcsr [rsp]", &[0x0f, 0xae, 0x14, 0x24]),
        ("vzeroupper", &[0xc5, 0xf8, 0x77]),
        ("vmovdqu ymm0, [rcx]", &[0xc5, 0xfe, 0x6f, 0x01]),
        ("vmovntdq [rcx], ymm0", &[0xc5, 0xfd, 0xe7, 0x01]),
        ("vpcmpeqb ymm0, ymm1, ymm2", &[0xc5, 0xf5, 0x74, 0xc2]),
        ("vpmovmskb eax, ymm0", &[0xc5, 0xfd, 0xd7, 0xc0]),
        ("vpbroadcastb ymm0, xmm1", &[0xc4, 0xe2, 0x7d, 0x78, 0xc1]),
        ("vpbroadcastd ymm0, [rcx]", &[0xc4, 0xe2, 0x7d, 0x58, 0x01]),
        (
            "vpermq ymm0, ymm0, 0x4e",
            &[0xc4, 0xe3, 0xfd, 0x00, 0xc0, 0x4e],
        ),
        ("vpermd ymm0, ymm1, ymm0", &[0xc4, 0xe2, 0x75, 0x36, 0xc0]),
        (
            "vperm2i128 ymm0, ymm0, ymm1, 0x21",
            &[0xc4, 0xe3, 0x7d, 0x46, 0xc1, 0x21],
        ),
        (
            "vinsertf128 ymm0, ymm1, xmm2, 1",
            &[0xc4, 0xe3, 0x75, 0x18, 0xc2, 0x01],
        ),
        (
            "vextractf128 xmm0, ymm1, 1",
            &[0xc4, 0xe3, 0x7d, 0x19, 0xc8, 0x01],
        ),
        ("vaddps ymm0, ymm1, ymm2", &[0xc5, 0xf4, 0x58, 0xc2]),
        (
            "vfmadd213sd xmm0, xmm1, xmm2",
            &[0xc4, 0xe2, 0xf1, 0xa9, 0xc2],
        ),
        (
            "vfmadd132sd xmm0, xmm1, xmm2",
            &[0xc4, 0xe2, 0xf1, 0x99, 0xc2],
        ),
        ("vcomisd xmm0, xmm1", &[0xc5, 0xf9, 0x2f, 0xc1]),
        ("vcvtdq2pd xmm0, xmm1", &[0xc5, 0xfa, 0xe6, 0xc1]),
    ];
    for &(label, bytes) in cases {
        assert!(candidate(bytes), "candidate rejected {label}");
        let insn = decode(bytes);
        let effects = lift(&insn).unwrap_or_else(|| panic!("not lifted: {label}"));
        assert!(!effects.is_empty(), "empty effects for {label}");
        let record = record_at(0x1000, bytes, "next");
        let ir = lift_record_for_schema(&record, X86_SIMD_IR_SCHEMA_VERSION);
        assert_eq!(ir.status, LiftStatus::Exact, "non-exact IR for {label}");
    }
}

#[test]
fn vex_256_float_writes_mxcsr_status_once_and_vex_128_zeroes_ymmh() {
    // vaddps ymm0, ymm1, ymm2: writes xmm0, ymmh0, zeroes zmm2_0/zmm3_0, and one mxcsr_status.
    let effects = lift(&decode(&[0xc5, 0xf4, 0x58, 0xc2])).unwrap();
    assert_eq!(effects.len(), 5);
    let roots: Vec<&str> = effects
        .iter()
        .map(|e| match e {
            Effect::Write {
                destination: Location::Register { slice },
                ..
            } => slice.root.as_str(),
            other => panic!("unexpected effect: {other:?}"),
        })
        .collect();
    assert_eq!(
        roots,
        vec!["xmm0", "ymmh0", "zmm2_0", "zmm3_0", "mxcsr_status"]
    );

    // vpcmpeqb xmm0, xmm1, xmm2: writes xmm0 and zeroes ymmh0, zmm2_0, zmm3_0.
    let effects128 = lift(&decode(&[0xc5, 0xf1, 0x74, 0xc2])).unwrap();
    assert_eq!(effects128.len(), 4);
    for (idx, expected_root) in [(1, "ymmh0"), (2, "zmm2_0"), (3, "zmm3_0")] {
        assert!(matches!(
            &effects128[idx],
            Effect::Write {
                destination: Location::Register { slice },
                value: Value::Constant { value: 0, bits: 128 },
                ..
            } if slice.root == expected_root
        ));
    }

    // vzeroupper zeroes ymmh0..15, zmm2_0..15, and zmm3_0..15.
    let zu = lift(&decode(&[0xc5, 0xf8, 0x77])).unwrap();
    assert_eq!(zu.len(), 48);
    assert!(zu.iter().any(|e| matches!(
        e,
        Effect::Write {
            destination: Location::Register { slice },
            value: Value::Constant { value: 0, bits: 128 },
            ..
        } if slice.root == "zmm2_15"
    )));
    assert!(zu.iter().any(|e| matches!(
        e,
        Effect::Write {
            destination: Location::Register { slice },
            value: Value::Constant { value: 0, bits: 128 },
            ..
        } if slice.root == "zmm3_0"
    )));
}

#[test]
fn decompiles_simd_sequence_to_intel_intrinsics_on_pe_and_elf() {
    // Load two 16-byte vectors from [rcx] / [rdx], compare equality, extract
    // byte mask into eax, return.
    let insns: &[(&[u8], &str)] = &[
        (&[0xf3, 0x0f, 0x6f, 0x01], "next"), // movdqu xmm0, [rcx]
        (&[0xf3, 0x0f, 0x6f, 0x0a], "next"), // movdqu xmm1, [rdx]
        (&[0x66, 0x0f, 0xda, 0xc1], "next"), // pminub xmm0, xmm1
        (&[0x66, 0x0f, 0x74, 0xc1], "next"), // pcmpeqb xmm0, xmm1
        (&[0x66, 0x0f, 0xd7, 0xc0], "next"), // pmovmskb eax, xmm0
        (&[0xc3], "return"),                 // ret
    ];
    for format in ["pe", "elf"] {
        let graph = graph_from_insns(format, insns);
        assert!(graph_has_x86_simd(&graph), "{format}");
        let selected = profile::for_graph(profile::current(), &graph);
        assert_eq!(
            profile::base_profile_id(selected.id),
            profile::X86_SIMD_PROFILE,
            "{format}"
        );
        let ir = lift_function_for_schema(&graph, X86_SIMD_IR_SCHEMA_VERSION);
        assert!(
            ir.blocks[0]
                .instructions
                .iter()
                .all(|i| i.status == LiftStatus::Exact)
        );
        let output = pipeline::run(&graph, &pipeline::Context::current());
        let text = output.decompilation.text();
        assert!(!text.contains("__opaque"), "{format}:\n{text}");
        assert!(text.contains("_mm_min_epu8("), "{format}:\n{text}");
        assert!(text.contains("_mm_cmpeq_epi8("), "{format}:\n{text}");
        assert!(text.contains("_mm_movemask_epi8("), "{format}:\n{text}");
    }
}

#[test]
fn decompiles_avx2_search_and_ptest_without_opaque() {
    // vmovdqu ymm0, [rcx]; vpbroadcastb ymm1, xmm1; vpcmpeqb ymm0, ymm0, ymm1;
    // vpmovmskb eax, ymm0; vzeroupper; ret
    let insns: &[(&[u8], &str)] = &[
        (&[0xc5, 0xfe, 0x6f, 0x01], "next"),       // vmovdqu ymm0, [rcx]
        (&[0xc4, 0xe2, 0x7d, 0x78, 0xc9], "next"), // vpbroadcastb ymm1, xmm1
        (&[0xc5, 0xfd, 0x74, 0xc1], "next"),       // vpcmpeqb ymm0, ymm0, ymm1
        (&[0xc5, 0xfd, 0xd7, 0xc0], "next"),       // vpmovmskb eax, ymm0
        (&[0xc5, 0xf8, 0x77], "next"),             // vzeroupper
        (&[0xc3], "return"),                       // ret
    ];
    let graph = graph_from_insns("pe", insns);
    let output = pipeline::run(&graph, &pipeline::Context::current());
    let text = output.decompilation.text();
    assert!(!text.contains("__opaque"), "{text}");
    assert!(text.contains("_mm_set1_epi8("), "{text}");
    assert!(text.contains("_mm_cmpeq_epi8("), "{text}");
    assert!(text.contains("_mm_movemask_epi8("), "{text}");

    // ptest xmm0, xmm0; sete al; movzx eax, al; ret -> readable `== 0` check.
    let ptest_insns: &[(&[u8], &str)] = &[
        (&[0xf3, 0x0f, 0x6f, 0x01], "next"),       // movdqu xmm0, [rcx]
        (&[0x66, 0x0f, 0x38, 0x17, 0xc0], "next"), // ptest xmm0, xmm0
        (&[0x0f, 0x94, 0xc0], "next"),             // sete al
        (&[0x0f, 0xb6, 0xc0], "next"),             // movzx eax, al
        (&[0xc3], "return"),                       // ret
    ];
    let pgraph = graph_from_insns("elf", ptest_insns);
    let pout = pipeline::run(&pgraph, &pipeline::Context::current());
    let ptext = pout.decompilation.text();
    assert!(!ptext.contains("__opaque"), "{ptext}");
    assert!(ptext.contains("== 0"), "{ptext}");
}

#[test]
fn decompiles_avx2_fma_and_256bit_store_without_conflicting_writes() {
    // vmovups ymm0, [rcx]; vmovups ymm1, [rdx]; vmovups ymm2, [r8];
    // vfmadd213ps ymm0, ymm1, ymm2; vmovups [r9], ymm0; vzeroupper; ret
    let insns: &[(&[u8], &str)] = &[
        (&[0xc5, 0xfc, 0x10, 0x01], "next"),
        (&[0xc5, 0xfc, 0x10, 0x0a], "next"),
        (&[0xc4, 0xc1, 0x7c, 0x10, 0x10], "next"),
        (&[0xc4, 0xe2, 0x75, 0xa8, 0xc2], "next"),
        (&[0xc4, 0xc1, 0x7c, 0x11, 0x01], "next"),
        (&[0xc5, 0xf8, 0x77], "next"),
        (&[0xc3], "return"),
    ];
    let graph = graph_from_insns("pe", insns);
    let output = pipeline::run(&graph, &pipeline::Context::current());
    let text = output.decompilation.text();
    assert!(!text.contains("__opaque"), "{text}");
    assert!(text.contains("_mm_fmadd_ps("), "{text}");
    // The second 32-byte half: a byte offset, or the use-types layer's
    // element of a 128-bit pointer.
    assert!(text.contains("+ 0x10") || text.contains("[1]"), "{text}");
}

#[test]
fn decompiles_avx512_evex_parse_string_sequence_without_opaque() {
    // Exact AVX-512 sequence from simdjson icelake::stringparsing::parse_string:
    // vmovdqu64 zmm0, [rax]
    // vpbroadcastb zmm2, edi
    // vmovdqu64 [rdx], zmm0
    // vpcmpeqb k3, zmm0, zmm2  (vpcmpub k3, zmm0, zmm2, 0)
    // kmovq rdi, k3
    // vzeroupper; mov rax, rdi; ret
    let insns: &[(&[u8], &str)] = &[
        (&[0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x00], "next"),
        (&[0x62, 0xf2, 0x7d, 0x48, 0x7a, 0xd7], "next"),
        (&[0x62, 0xf1, 0xfe, 0x48, 0x7f, 0x02], "next"),
        (&[0x62, 0xf3, 0x7d, 0x48, 0x3f, 0xda, 0x00], "next"),
        (&[0xc4, 0xe1, 0xfb, 0x93, 0xfb], "next"),
        (&[0xc5, 0xf8, 0x77], "next"),
        (&[0x48, 0x89, 0xf8], "next"),
        (&[0xc3], "return"),
    ];
    let graph = graph_from_insns("elf", insns);
    let output = pipeline::run(&graph, &pipeline::Context::current());
    let text = output.decompilation.text();
    assert!(!text.contains("__opaque"), "{text}");
    assert!(text.contains("_mm_set1_epi8("), "{text}");
    assert!(text.contains("_mm_cmpeq_epi8("), "{text}");
    assert!(text.contains("_mm_movemask_epi8("), "{text}");
}

#[test]
fn lifts_vpmaskmov_vpcompress_knot_evex_shifts_and_schema50_mem_shift_cl() {
    use crate::ir::x86_intrinsic::{X86IntrinsicOp, evaluate};

    // VPMASKMOVQ / VPMASKMOVD load and store (128-bit and 256-bit), KNOTB/W/D/Q,
    // VPCOMPRESSQ/D (reg {k}{z}, reg {k}, mem {k}), EVEX VPSLLQ/VPSRAQ, and SHL [rax], cl.
    let insns: &[(&[u8], &str)] = &[
        (&[0xc4, 0xe2, 0xf5, 0x8c, 0x00], "next"), // vpmaskmovq ymm0, ymm1, [rax]
        (&[0xc4, 0xe2, 0xf5, 0x8e, 0x02], "next"), // vpmaskmovq [rdx], ymm1, ymm0
        (&[0xc4, 0xe2, 0x71, 0x8c, 0x00], "next"), // vpmaskmovd xmm0, xmm1, [rax]
        (&[0xc4, 0xe2, 0x71, 0x8e, 0x02], "next"), // vpmaskmovd [rdx], xmm1, xmm0
        (&[0xc5, 0xf9, 0x44, 0xc9], "next"),       // knotb k1, k1
        (&[0xc5, 0xf8, 0x44, 0xd1], "next"),       // knotw k2, k1
        (&[0x62, 0xf2, 0xfd, 0xca, 0x8b, 0xc8], "next"), // vpcompressq zmm0 {k2}{z}, zmm1
        (&[0x62, 0xf2, 0x7d, 0x29, 0x8b, 0x02], "next"), // vpcompressd [rdx] {k1}, ymm0
        (&[0x62, 0xf1, 0xf5, 0x48, 0x73, 0xf1, 0x03], "next"), // vpsllq zmm1, zmm1, 3
        (&[0x62, 0xf1, 0xf5, 0x48, 0x72, 0xe1, 0x02], "next"), // vpsraq zmm1, zmm1, 2
        (&[0x48, 0xd3, 0x20], "next"),             // shl qword ptr [rax], cl
        (&[0xc5, 0xf8, 0x77], "next"),             // vzeroupper
        (&[0xc3], "return"),
    ];
    let graph = graph_from_insns("elf", insns);
    assert!(graph_has_x86_simd(&graph));
    let ir = lift_function_for_schema(&graph, X86_SIMD_IR_SCHEMA_VERSION);
    for insn in &ir.blocks[0].instructions {
        assert_eq!(
            insn.status,
            LiftStatus::Exact,
            "instruction {} at 0x{:x} stayed {:?}",
            insn.bytes,
            insn.address,
            insn.status
        );
    }
    let output = pipeline::run(&graph, &pipeline::Context::current());
    let text = output.decompilation.text();
    assert!(!text.contains("__opaque"), "{text}");

    // Legacy schema < 50 must still leave `shl qword ptr [rax], cl` opaque.
    let shift_only = graph_from_insns("elf", &[(&[0x48, 0xd3, 0x20], "next"), (&[0xc3], "return")]);
    assert!(graph_has_x86_simd(&shift_only));
    let legacy = lift_function_for_schema(&shift_only, crate::ir::IR_SCHEMA_VERSION);
    assert_eq!(legacy.blocks[0].instructions[0].status, LiftStatus::Opaque);
    let current_ir = lift_function_for_schema(&shift_only, X86_SIMD_IR_SCHEMA_VERSION);
    assert_eq!(
        current_ir.blocks[0].instructions[0].status,
        LiftStatus::Exact
    );

    // I12: `graph_has_x86_simd` must select schema 50 for standalone
    // CMPXCHG16B, XGETBV, BT* [mem], reg, and SHL [mem], cl with 0x0f disp or 4 prefixes.
    for (label, insn_bytes) in [
        ("lock cmpxchg16b [rdi]", &[0xf0, 0x48, 0x0f, 0xc7, 0x0f][..]),
        ("xgetbv", &[0x0f, 0x01, 0xd0][..]),
        ("bt [rdi], rax", &[0x48, 0x0f, 0xa3, 0x07][..]),
        ("shl qword ptr [rax+0xf], cl", &[0x48, 0xd3, 0x60, 0x0f][..]),
        (
            "shl qword ptr fs:[eax], cl",
            &[0x64, 0x67, 0x48, 0xd3, 0x20][..],
        ),
    ] {
        let g = graph_from_insns("elf", &[(insn_bytes, "next"), (&[0xc3], "return")]);
        assert!(
            graph_has_x86_simd(&g),
            "graph_has_x86_simd must select schema 50 for {label}"
        );
    }

    // I14: VEX float conversions (`vcvtsi2sd xmm0, xmm0, eax` = c5 fb 2a c0)
    // must zero `zmm2_0` and `zmm3_0` in addition to `ymmh0`.
    let mut dec = Decoder::with_ip(64, &[0xc5, 0xfb, 0x2a, 0xc0], 0x1000, DecoderOptions::NONE);
    let cvt_insn = dec.decode();
    let cvt_effects = super::lift(&cvt_insn).expect("vcvtsi2sd lifts");
    assert!(
        cvt_effects.iter().any(|e| matches!(
            e,
            Effect::Write {
                destination: crate::ir::Location::Register { slice },
                value: crate::ir::Value::Constant { value: 0, bits: 128 },
                ..
            } if slice.root == "zmm2_0"
        )),
        "expected zmm2_0 zeroing in {cvt_effects:?}"
    );
    assert!(
        cvt_effects.iter().any(|e| matches!(
            e,
            Effect::Write {
                destination: crate::ir::Location::Register { slice },
                value: crate::ir::Value::Constant { value: 0, bits: 128 },
                ..
            } if slice.root == "zmm3_0"
        )),
        "expected zmm3_0 zeroing in {cvt_effects:?}"
    );

    // Exact evaluation of MaskLoad, MaskStore, and Compress (256-bit, zeroing & merging).
    let mask = (1u128 << 63) | 0u128; // lane 0 active, lane 1 inactive
    let mem = 0x1111_2222_3333_4444u128 | (0x5555_6666_7777_8888u128 << 64);
    assert_eq!(
        evaluate(X86IntrinsicOp::MaskLoad { lane: 64 }, &[mask, mem]),
        Some(0x1111_2222_3333_4444u128)
    );
    let src = 0xaaaa_bbbb_cccc_ddddu128 | (0xeeee_ffff_0000_1111u128 << 64);
    assert_eq!(
        evaluate(X86IntrinsicOp::MaskStore { lane: 64 }, &[mem, mask, src]),
        Some(0xaaaa_bbbb_cccc_ddddu128 | (0x5555_6666_7777_8888u128 << 64))
    );
    // Compress 4x64 across 2 quarters with mask 0b1010 (lanes 1 and 3 active):
    let q0 = 10u128 | (20u128 << 64);
    let q1 = 30u128 | (40u128 << 64);
    let old_q1 = 77u128 | (88u128 << 64);
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Compress {
                lane: 64,
                quarters: 2,
                quarter: 0,
                zeroing: true,
            },
            &[0b1010, q0, q1],
        ),
        Some(20u128 | (40u128 << 64))
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Compress {
                lane: 64,
                quarters: 2,
                quarter: 1,
                zeroing: false,
            },
            &[0b1010, old_q1, q0, q1],
        ),
        Some(old_q1)
    );
}

#[test]
fn evex_schema51_integer_families_and_x87_subset_lift_evaluate_and_gate() {
    use crate::decompile::{DecompilationStatus, calls::NoCallees, pipeline, profile};
    use crate::ir::x86_intrinsic::{X86IntrinsicOp, X86LaneOp, X87ArithOp, evaluate};
    use crate::ir::{
        LiftStatus, X86_AVX512_X87_IR_SCHEMA_VERSION, X86_SIMD_IR_SCHEMA_VERSION,
        graph_has_x86_avx512_or_x87, lift_function_for_schema,
    };

    let decode_one = |bytes: &[u8]| {
        let insn = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::NONE).decode();
        assert!(!insn.is_invalid(), "invalid encoding {bytes:02x?}");
        assert_eq!(insn.len(), bytes.len(), "length mismatch for {bytes:02x?}");
        insn
    };

    // 1. Six EVEX AVX-512 integer families: schema 50 returns None, schema 51 lifts Exact.
    let evex_cases: &[(&str, &[u8])] = &[
        // vmovdqu32 zmm0 {k1}{z}, [rdi]
        (
            "vmovdqu32_zmm_maskz_load",
            &[0x62, 0xf1, 0x7e, 0xc9, 0x6f, 0x07],
        ),
        // vmovdqu64 [rdi] {k1}, zmm0
        (
            "vmovdqu64_zmm_mask_store",
            &[0x62, 0xf1, 0xfe, 0x49, 0x7f, 0x07],
        ),
        // vpminsd zmm0, zmm1, zmm2
        ("vpminsd_zmm", &[0x62, 0xf2, 0x75, 0x48, 0x39, 0xc2]),
        // vpminsq zmm0, zmm1, zmm2
        ("vpminsq_zmm", &[0x62, 0xf2, 0xf5, 0x48, 0x39, 0xc2]),
        // vpmaxsd ymm0, ymm1, dword bcst [rdi]
        ("vpmaxsd_ymm_bcst", &[0x62, 0xf2, 0x75, 0x38, 0x3d, 0x07]),
        // vpmaxsq xmm0 {k1}, xmm1, xmm2
        ("vpmaxsq_xmm_mask", &[0x62, 0xf2, 0xf5, 0x09, 0x3d, 0xc2]),
        // vpshufd zmm0, zmm1, 0x1b
        ("vpshufd_zmm", &[0x62, 0xf1, 0x7d, 0x48, 0x70, 0xc1, 0x1b]),
        // vpblendmd zmm0 {k1}, zmm1, zmm2
        ("vpblendmd_zmm", &[0x62, 0xf2, 0x75, 0x49, 0x64, 0xc2]),
        // vpblendmq ymm0 {k1}{z}, ymm1, ymm2
        ("vpblendmq_ymm_z", &[0x62, 0xf2, 0xf5, 0xa9, 0x64, 0xc2]),
        // vpmovsxdq zmm0, ymm1
        ("vpmovsxdq_zmm", &[0x62, 0xf2, 0x7d, 0x48, 0x25, 0xc1]),
        // vpmovsxdq xmm0, qword ptr [rdi]
        ("vpmovsxdq_xmm_mem", &[0x62, 0xf2, 0x7d, 0x08, 0x25, 0x07]),
    ];
    for &(name, bytes) in evex_cases {
        let insn = decode_one(bytes);
        assert!(
            lift(&insn).is_none(),
            "{name}: archived schema 50 must remain unchanged"
        );
        let effects = lift_for_schema(&insn, X86_AVX512_X87_IR_SCHEMA_VERSION)
            .unwrap_or_else(|| panic!("{name}: expected schema 51 lift"));
        assert!(!effects.is_empty(), "{name}: empty effects");
    }

    // Verify 128/256-bit EVEX writes zero upper zmm2_/zmm3_ halves.
    let ymm_blend = decode_one(&[0x62, 0xf2, 0xf5, 0xa9, 0x64, 0xc2]);
    let ymm_effects = lift_for_schema(&ymm_blend, X86_AVX512_X87_IR_SCHEMA_VERSION).unwrap();
    assert_eq!(ymm_effects.len(), 4);
    assert!(matches!(
        &ymm_effects[2],
        Effect::Write {
            destination: Location::Register { slice },
            value: Value::Constant { value: 0, bits: 128 },
            ..
        } if slice.root == "zmm2_0"
    ));
    assert!(matches!(
        &ymm_effects[3],
        Effect::Write {
            destination: Location::Register { slice },
            value: Value::Constant { value: 0, bits: 128 },
            ..
        } if slice.root == "zmm3_0"
    ));

    // Evaluate 64-bit signed min/max and OpmaskBlend.
    let a = (-5_i64 as u64 as u128) | ((100_u64 as u128) << 64);
    let b = (3_u64 as u128) | ((-20_i64 as u64 as u128) << 64);
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Minimum,
                lane: 64,
            },
            &[a, b],
        ),
        Some((-5_i64 as u64 as u128) | ((-20_i64 as u64 as u128) << 64))
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::Lanes {
                lanes: X86LaneOp::Maximum,
                lane: 64,
            },
            &[a, b],
        ),
        Some((3_u64 as u128) | ((100_u64 as u128) << 64))
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::OpmaskBlend {
                lane: 64,
                zeroing: false,
            },
            &[0b10, a, b],
        ),
        Some((-5_i64 as u64 as u128) | ((-20_i64 as u64 as u128) << 64))
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::OpmaskBlend {
                lane: 64,
                zeroing: true,
            },
            &[0b10, b],
        ),
        Some((-20_i64 as u64 as u128) << 64)
    );

    // 2. x87 evaluator checks: 80-bit extended round-trip + arithmetic + int/f32 conversions.
    for sample in [
        0.0_f64,
        -0.0,
        1.0,
        -42.5,
        std::f64::consts::PI,
        1e100,
        -1e-100,
    ] {
        let bits = u128::from(sample.to_bits());
        let raw80 = evaluate(X86IntrinsicOp::X87Store80, &[bits]).unwrap();
        let back = evaluate(X86IntrinsicOp::X87Load80, &[raw80]).unwrap();
        assert_eq!(back, bits, "f80 round-trip failed for {sample}");
    }
    assert_eq!(
        evaluate(
            X86IntrinsicOp::X87Arith {
                arith: X87ArithOp::Add
            },
            &[
                u128::from(1.5_f64.to_bits()),
                u128::from(2.25_f64.to_bits())
            ],
        ),
        Some(u128::from(3.75_f64.to_bits()))
    );
    assert_eq!(
        evaluate(X86IntrinsicOp::X87FromInt, &[(-17_i64 as u64).into()]),
        Some(u128::from((-17.0_f64).to_bits()))
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::X87ToInt {
                truncate: true,
                bits: 64,
            },
            &[u128::from((-17.9_f64).to_bits())],
        ),
        Some((-17_i64 as u64).into())
    );
    // I3 + M2: FIST/FISTP/FISTTP width-specific indefinite value on overflow/NaN/Inf
    // and FCW.RC rounding mode selection.
    assert_eq!(
        evaluate(
            X86IntrinsicOp::X87ToInt {
                truncate: true,
                bits: 16,
            },
            &[u128::from(100_000.0_f64.to_bits())],
        ),
        Some(0x8000)
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::X87ToInt {
                truncate: true,
                bits: 32,
            },
            &[u128::from(f64::NAN.to_bits())],
        ),
        Some(0x8000_0000)
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::X87ToInt {
                truncate: false,
                bits: 16,
            },
            &[u128::from(1.25_f64.to_bits()), 0x0800], // RC=2 (round toward +inf)
        ),
        Some(2)
    );
    assert_eq!(
        evaluate(
            X86IntrinsicOp::X87ToInt {
                truncate: false,
                bits: 16,
            },
            &[u128::from(1.25_f64.to_bits()), 0x0400], // RC=1 (round toward -inf)
        ),
        Some(1)
    );
    // f80_to_f64_bits RNE rounding (exact midpoint rounds to even) and pseudo-infinity -> NaN.
    let one_plus_half_ulp: u128 =
        (u128::from(0x3fff_u16) << 64) | u128::from((1_u64 << 63) | 0x400);
    assert_eq!(
        evaluate(X86IntrinsicOp::X87Load80, &[one_plus_half_ulp]),
        Some(u128::from(1.0_f64.to_bits()))
    );
    let one_odd_plus_half_ulp: u128 =
        (u128::from(0x3fff_u16) << 64) | u128::from((1_u64 << 63) | 0x800 | 0x400);
    assert_eq!(
        evaluate(X86IntrinsicOp::X87Load80, &[one_odd_plus_half_ulp]),
        Some(u128::from(1.0_f64.to_bits() + 2))
    );
    let pseudo_inf: u128 = u128::from(0x7fff_u16) << 64; // exp=0x7fff, explicit bit 63 == 0
    let pseudo_out =
        f64::from_bits(evaluate(X86IntrinsicOp::X87Load80, &[pseudo_inf]).unwrap() as u64);
    assert!(
        pseudo_out.is_nan(),
        "pseudo-infinity must decode as NaN, not Inf"
    );
    // x87_cw root width is 16 bits.
    assert_eq!(crate::ir::register_root_bits("x87_cw"), 16);

    // 3. End-to-end x87 function (no SSE/AVX): schema 50 stays partial/opaque,
    //    schema 51 (selected automatically via `graph_has_x86_avx512_or_x87`)
    //    lifts Exact and decompiles Complete!
    //   fld tbyte ptr [rdi]   ; db 2f
    //   fabs                  ; d9 e1
    //   fldz                  ; d9 ee
    //   faddp st(1), st(0)    ; de c1
    //   fstp tbyte ptr [rsi]  ; db 3e
    //   ret                   ; c3
    let x87_fn: &[u8] = &[
        0xdb, 0x2f, 0xd9, 0xe1, 0xd9, 0xee, 0xde, 0xc1, 0xdb, 0x3e, 0xc3,
    ];
    let graph = crate::analysis::test_x64_graph(x87_fn, 0x401000, 0x401000);
    assert!(graph_has_x86_avx512_or_x87(&graph));
    let ir50 = lift_function_for_schema(&graph, X86_SIMD_IR_SCHEMA_VERSION);
    assert!(
        ir50.blocks[0]
            .instructions
            .iter()
            .take(5)
            .all(|i| i.status != LiftStatus::Exact),
        "schema 50 must not lift x87 instructions as Exact"
    );
    let ir51 = lift_function_for_schema(&graph, X86_AVX512_X87_IR_SCHEMA_VERSION);
    assert!(
        ir51.blocks[0]
            .instructions
            .iter()
            .all(|i| i.status == LiftStatus::Exact),
        "schema 51 must lift basic x87 sequence as Exact"
    );
    let selected = profile::for_graph(profile::current(), &graph);
    assert_eq!(selected.ir_schema, X86_AVX512_X87_IR_SCHEMA_VERSION);
    let out =
        pipeline::run_owned_with(graph, &pipeline::Context::for_profile(selected), &NoCallees);
    assert_eq!(
        out.decompilation.status,
        DecompilationStatus::Complete,
        "expected Complete x87 decompilation, got:\n{}",
        out.decompilation
            .lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );

    // 4. x87 fucomip comparison setting EFLAGS + sete al:
    //   fld qword ptr [rdi]  ; dd 07
    //   fld1                 ; d9 e8
    //   fucomip st(0), st(1) ; df e9
    //   fstp st(0)           ; dd d8
    //   seta al              ; 0f 97 c0
    //   movzx eax, al        ; 0f b6 c0
    //   ret                  ; c3
    let x87_cmp: &[u8] = &[
        0xdd, 0x07, 0xd9, 0xe8, 0xdf, 0xe9, 0xdd, 0xd8, 0x0f, 0x97, 0xc0, 0x0f, 0xb6, 0xc0, 0xc3,
    ];
    let cmp_graph = crate::analysis::test_x64_graph(x87_cmp, 0x402000, 0x402000);
    let cmp_selected = profile::for_graph(profile::current(), &cmp_graph);
    assert_eq!(cmp_selected.ir_schema, X86_AVX512_X87_IR_SCHEMA_VERSION);
    let cmp_out = pipeline::run_owned_with(
        cmp_graph,
        &pipeline::Context::for_profile(cmp_selected),
        &NoCallees,
    );
    assert_eq!(
        cmp_out.decompilation.status,
        DecompilationStatus::Complete,
        "expected Complete x87 fucomip decompilation"
    );
    // fucomip must not reference phantom mxcsr/mxcsr_status variables.
    assert!(
        cmp_out
            .decompilation
            .lines
            .iter()
            .all(|l| !l.text.contains("mxcsr")),
        "x87 fucomip should not touch mxcsr"
    );

    // 5. EVEX 512-bit RIP-relative memory operand must offset absolute addresses
    //    across quarters (+0, +16, +32, +48 for vpminsd; +0, +8, +16, +24 for vpmovsxdq).
    fn collect_mem_absolutes(value: &Value, out: &mut Vec<u64>) {
        match value {
            Value::Read { location } => {
                if let Location::Memory { address, .. } = location.as_ref()
                    && let Some(abs) = address.absolute
                {
                    out.push(abs);
                }
            }
            Value::X86Intrinsic { operands, .. } => {
                for op in operands {
                    collect_mem_absolutes(op, out);
                }
            }
            Value::Binary { left, right, .. } => {
                collect_mem_absolutes(left, out);
                collect_mem_absolutes(right, out);
            }
            _ => {}
        }
    }
    // vpminsd zmm0, zmm1, [rip + 0x100] at ip=0x401000 (len=10 -> base=0x40110a)
    let vpminsd_rip: &[u8] = &[0x62, 0xf2, 0x75, 0x48, 0x39, 0x05, 0x00, 0x01, 0x00, 0x00];
    let insn = Decoder::with_ip(64, vpminsd_rip, 0x401000, DecoderOptions::NONE).decode();
    let effects = lift_for_schema(&insn, X86_AVX512_X87_IR_SCHEMA_VERSION)
        .expect("vpminsd zmm [rip+disp32] must lift");
    let mut addrs = Vec::new();
    for eff in &effects {
        if let Effect::Write { value, .. } = eff {
            collect_mem_absolutes(value, &mut addrs);
        }
    }
    assert_eq!(addrs, vec![0x40110a, 0x40111a, 0x40112a, 0x40113a]);

    // vpmovsxdq zmm0, [rip + 0x100] at ip=0x401000 (len=10 -> base=0x40110a)
    let vpmovsxdq_rip: &[u8] = &[0x62, 0xf2, 0x7d, 0x48, 0x25, 0x05, 0x00, 0x01, 0x00, 0x00];
    let insn2 = Decoder::with_ip(64, vpmovsxdq_rip, 0x401000, DecoderOptions::NONE).decode();
    let effects2 = lift_for_schema(&insn2, X86_AVX512_X87_IR_SCHEMA_VERSION)
        .expect("vpmovsxdq zmm [rip+disp32] must lift");
    let mut addrs2 = Vec::new();
    for eff in &effects2 {
        if let Effect::Write { value, .. } = eff {
            collect_mem_absolutes(value, &mut addrs2);
        }
    }
    assert_eq!(addrs2, vec![0x40110a, 0x401112, 0x40111a, 0x401122]);

    // 6. segment-prefixed EVEX instruction detected by graph_has_x86_avx512_or_x87.
    // fs: vpminsd zmm0, zmm1, [rax] ; 64 62 f2 75 48 39 00 ; ret ; c3
    let seg_evex: &[u8] = &[0x64, 0x62, 0xf2, 0x75, 0x48, 0x39, 0x00, 0xc3];
    let seg_graph = crate::analysis::test_x64_graph(seg_evex, 0x403000, 0x403000);
    assert!(
        graph_has_x86_avx512_or_x87(&seg_graph),
        "segment-prefixed EVEX must select schema 51"
    );

    // 7. VEX 3-operand scalar convert with op0 != op1 (`vcvtsi2sd xmm0, xmm1, eax`):
    //    schema 50 leaves it None (archived bit-identity), schema 51 lifts via
    //    `X86IntrinsicOp::ScalarConvert` preserving upper 64 bits of xmm1.
    let vcvtsi2sd_diff: &[u8] = &[0xc5, 0xf3, 0x2a, 0xc0]; // vcvtsi2sd xmm0, xmm1, eax
    let cvt_insn = Decoder::with_ip(64, vcvtsi2sd_diff, 0x401000, DecoderOptions::NONE).decode();
    assert!(
        lift_for_schema(&cvt_insn, X86_SIMD_IR_SCHEMA_VERSION).is_none(),
        "schema 50 must keep op0 != op1 vcvtsi2sd unlifted for bit-identity"
    );
    let cvt_effects = lift_for_schema(&cvt_insn, X86_AVX512_X87_IR_SCHEMA_VERSION)
        .expect("schema 51 must lift op0 != op1 vcvtsi2sd");
    let has_scalar_convert = cvt_effects.iter().any(|e| {
        matches!(
            e,
            Effect::Write {
                value: Value::X86Intrinsic {
                    op: crate::ir::x86_intrinsic::X86IntrinsicOp::ScalarConvert {
                        kind: crate::ir::x86_intrinsic::X86ScalarConvertKind::I32ToF64,
                        status: false,
                    },
                    ..
                },
                ..
            }
        )
    });
    assert!(
        has_scalar_convert,
        "expected ScalarConvert::I32ToF64: {cvt_effects:?}"
    );
    let upper = 0x1122_3344_5566_7788_u128 << 64;
    let res = crate::ir::x86_intrinsic::evaluate(
        crate::ir::x86_intrinsic::X86IntrinsicOp::ScalarConvert {
            kind: crate::ir::x86_intrinsic::X86ScalarConvertKind::I32ToF64,
            status: false,
        },
        &[0x1f80, upper, (-42i32) as u32 as u128],
    )
    .expect("evaluates I32ToF64");
    assert_eq!(res >> 64, 0x1122_3344_5566_7788_u128);
    assert_eq!(f64::from_bits(res as u64), -42.0_f64);
}
