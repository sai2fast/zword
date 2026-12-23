//! Handwritten PE32 images. No CE SDK or vendor binaries required.
use std::{
    fs,
    io::Write,
    sync::atomic::{AtomicUsize, Ordering},
};
use zword::{
    analysis::{AnalysisStatus, FunctionGraph, Limits, analyze_function},
    decompile::pipeline,
    discovery,
    image::Image,
};

fn put(d: &mut [u8], off: usize, words: &[u32]) {
    for (bytes, w) in d[off..].chunks_exact_mut(4).zip(words) {
        bytes.copy_from_slice(&w.to_le_bytes());
    }
}

fn fixture(code: &[u32]) -> Vec<u8> {
    let mut d = vec![0; 0x600];
    d[..2].copy_from_slice(b"MZ");
    put(&mut d, 60, &[0x80]);
    put(&mut d, 0x80, &[0x4550, 0x20166, 0, 0, 0, 0x10200e0, 0x10b]);
    put(
        &mut d,
        0x98 + 16,
        &[0x1000, 0x1000, 0x2000, 0x10000, 0x1000, 512],
    );
    put(&mut d, 0x98 + 56, &[0x3000, 512, 0, 9]);
    put(&mut d, 0x98 + 92, &[16, 0, 0, 0x2040, 40, 0, 0, 0x2000, 20]);
    for (i, (name, flags)) in [(".text", 0x60000020), (".pdata", 0x40000040)]
        .iter()
        .enumerate()
    {
        let off = 0x178 + i * 40;
        d[off..off + name.len()].copy_from_slice(name.as_bytes());
        put(
            &mut d,
            off + 8,
            &[
                512,
                (i as u32 + 1) * 4096,
                512,
                (i as u32 + 1) * 512,
                0,
                0,
                0,
                *flags,
            ],
        );
    }
    put(&mut d, 0x200, &[0x03e00008, 0]);
    put(&mut d, 0x210, code);
    put(
        &mut d,
        0x400,
        &[0x11010, 0x11010 + code.len() as u32 * 4, 0, 0, 0x11010],
    );
    put(&mut d, 0x440, &[0x2080, 0, 0, 0x2090, 0x20c0]);
    put(&mut d, 0x480, &[0x20a0, 0]);
    put(&mut d, 0x4c0, &[0x20a0, 0]);
    d[0x490..0x49b].copy_from_slice(b"example.dll");
    d[0x4a2..0x4aa].copy_from_slice(b"ReadItem");
    d
}
fn with_image<T>(bytes: &[u8], inspect: impl FnOnce(&Image) -> T) -> T {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "zword-ce-{}-{}.exe",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::File::create_new(&path)
        .unwrap()
        .write_all(bytes)
        .unwrap();
    let result = inspect(&Image::open(&path).unwrap());
    fs::remove_file(path).unwrap();
    result
}
fn analyze(code: &[u32]) -> FunctionGraph {
    with_image(&fixture(code), |image| {
        analyze_function(
            image,
            0x11010,
            Limits {
                max_instructions: 1024,
                max_blocks: 256,
            },
        )
        .unwrap()
    })
}
fn render(g: FunctionGraph) -> String {
    pipeline::run_owned(g, &pipeline::Context::current())
        .decompilation
        .text()
}
const RET: u32 = 0x03e00008;

fn has_unwind_entry(bytes: &[u8], entry: u64) -> bool {
    with_image(bytes, |image| {
        discovery::discover(image, Default::default())
            .candidates
            .iter()
            .any(|c| {
                c.address == entry
                    && c.evidence
                        .iter()
                        .any(|e| matches!(e, discovery::CandidateEvidence::UnwindTable))
            })
    })
}

#[test]
fn detects_only_ce_and_discovers_exception_va() {
    let d = fixture(&[RET, 0x2402002a]);
    assert!(has_unwind_entry(&d, 0x11010));
    assert!(render(analyze(&[RET, 0x2402002a])).contains("0x2a"));
    for (offset, value) in [(0x98 + 68, 3), (0x84, 0x20169)] {
        let mut other = d.clone();
        put(&mut other, offset, &[value]);
        with_image(&other, |img| assert_ne!(img.info.architecture, "mips32le"));
        assert!(!has_unwind_entry(&other, 0x11010));
    }
}

#[test]
fn ignores_malformed_exception_rows() {
    let d = fixture(&[RET, 0]);
    for (offset, value) in [
        (0x404, 0x12004),
        (0x404, 0x11019),
        (0x404, 0x1100c),
        (0x410, 0x1101c),
        (0x98 + 124, 19),
    ] {
        let mut bad = d.clone();
        put(&mut bad, offset, &[value]);
        assert!(!has_unwind_entry(&bad, 0x11010));
    }
}

#[test]
fn an_exception_record_can_straddle_a_mapped_read_boundary() {
    let mut d = fixture(&[RET, 0]);
    d.resize(0x1600, 0);
    put(&mut d, 0x98 + 56, &[0x4000]);
    put(&mut d, 0x98 + 124, &[205 * 20]);
    put(&mut d, 0x178 + 40 + 8, &[0x1200, 0x2000, 0x1200]);
    put(&mut d, 0x400 + 204 * 20, &[0x11020, 0x11028, 0, 0, 0x11020]);
    assert!(has_unwind_entry(&d, 0x11020));
}

const JALR: u32 = 0x0100f809;
const LUI: u32 = 0x3c080001;
const LOAD: u32 = 0x8d0820c0;

#[test]
fn imported_pointer_is_read_before_delay_slot() {
    let g = analyze(&[LUI, LOAD, JALR, 0x24080000, RET, 0]);
    assert_eq!(g.status, AnalysisStatus::Complete);
    let transfer = g
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .find_map(|i| i.pe_import.as_ref())
        .unwrap();
    assert_eq!(transfer.use_site.slot_address, 0x120c0);
    assert_eq!(transfer.use_site.load_address, 0x11014);
    assert!(render(g).contains("ReadItem"));
}
#[test]
fn no_import_after_clobber_or_conflicting_edge() {
    for words in [
        vec![LUI, LOAD, 0x24080001, JALR, 0, RET, 0],
        vec![LUI, LOAD, 0x10800002, 0, 0x24080001, JALR, 0, RET, 0],
        vec![LUI, LOAD + 4, JALR, 0, RET, 0],
        vec![LUI, LOAD, 0x0c004408, 0, JALR, 0, RET, 0],
    ] {
        let g = analyze(&words);
        assert_eq!(g.status, AnalysisStatus::Partial);
        assert!(
            g.blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .all(|i| i.pe_import.is_none())
        );
    }
}
#[test]
fn preserved_base_survives_a_call() {
    // lui s0,1 / jal / nop / lw t0,0x20c0(s0)
    let g = analyze(&[0x3c100001, 0x0c004400, 0, 0x8e0820c0, JALR, 0, RET, 0]);
    assert_eq!(g.status, AnalysisStatus::Complete);
    assert!(render(g).contains("ReadItem"));
}
#[test]
fn guarded_switch_reads_signed_offsets() {
    // sltiu t0,a0,2 / beqz t0,default / nop / table VA 0x1103c.
    let mut words = [
        0x2c880002, 0x1100000e, 0, 0x3c090001, 0x2529103c, 0x00044040, 0x01094021, 0x85080000,
        0x01284821, 0x01200008, 0, 0x000c0004, RET, 0x24020001, RET, 0x24020002, RET, 0x24020003,
    ];
    let g = analyze(&words);
    assert_eq!(g.status, AnalysisStatus::Complete);
    let table = g
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .find_map(|i| i.jump_table.as_ref())
        .unwrap();
    assert_eq!(
        table
            .entries
            .iter()
            .map(|e| e.target_address)
            .collect::<Vec<_>>(),
        [0x11040, 0x11048]
    );
    let text = render(g);
    assert!(
        text.contains("switch (") && text.contains("case 0:") && text.contains("case 1:"),
        "{text}"
    );
    assert!(!text.contains("__jump_indirect"));
    words[11] = 0x000c0001;
    assert_eq!(analyze(&words).status, AnalysisStatus::Partial);
    words[11] = 0x000c0004;
    words[2] = 0x240400ff;
    assert_eq!(analyze(&words).status, AnalysisStatus::Partial);
}

#[test]
fn paired_unaligned_access_requires_the_same_word() {
    use zword::ir::lift_function;
    // lwl v0,3(a0) / lwr v0,0(a0) / swl v0,3(a1) / swr v0,0(a1)
    let pair = [0x88820003, 0x98820000, 0xa8a20003, 0xb8a20000, RET, 0];
    assert_eq!(lift_function(&analyze(&pair)).opaque_count, 0);
    for first in [0x88820004, 0x88830003, 0x88a20003] {
        assert!(lift_function(&analyze(&[first, pair[1], RET, 0])).opaque_count > 0);
    }
    assert!(lift_function(&analyze(&[0x88420003, 0x98420000, RET, 0])).opaque_count > 0);
}

#[test]
fn dynamic_dispatch_retains_target_uncertainty() {
    // lw t1,0(a0) / lw t0,0x24(t1) / jalr t0 / clear t0 in the slot
    let g = analyze(&[0x8c890000, 0x8d280024, JALR, 0x24080000, RET, 0]);
    assert!(
        g.warnings
            .iter()
            .any(|w| w.contains("slot 9 (+0x24)") && w.contains("0x11014"))
    );
    assert_eq!(g.status, AnalysisStatus::Partial);
    assert!(g.call_targets.is_empty());
    assert!(
        g.blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .all(|i| i.pe_import.is_none())
    );
    let text = render(g);
    assert!(text.contains("0x24") && text.contains("(*"), "{text}");
}

#[test]
fn incoming_callback_can_move_but_cannot_be_guessed_after_a_join() {
    let g = analyze(&[0x00a04025, JALR, 0, RET, 0]);
    assert!(
        g.warnings
            .iter()
            .any(|w| w.contains("entry argument register a1"))
    );
    let g = analyze(&[0x00a04025, 0x10800002, 0, 0x00c04025, JALR, 0, RET, 0]);
    assert_eq!(g.status, AnalysisStatus::Partial);
    assert!(
        g.warnings
            .iter()
            .all(|w| !w.contains("entry argument register"))
    );
}

#[test]
fn no_table_when_a_case_reenters_after_the_guard() {
    let words = [
        0x2c880002, 0x1100000e, 0, 0x3c090001, 0x2529103c, 0x00044040, 0x01094021, 0x85080000,
        0x01284821, 0x01200008, 0, 0x000c0004, 0x08004407, 0, RET, 0x24020002, RET, 0x24020003,
    ];
    let g = analyze(&words);
    assert_eq!(g.status, AnalysisStatus::Partial);
    assert!(
        g.blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .all(|i| i.jump_table.is_none())
    );
}

#[test]
fn guarded_byte_switch_with_folded_bias() {
    // Normalize by subtracting 1001 before testing the unsigned bound.
    let g = analyze(&[
        0x2484fc17, 0x2c880002, 0x1100000d, 0, 0x3c090001, 0x2529103c, 0x00894021, 0x81080000,
        0x01284821, 0x01200008, 0, 0x00000c04, RET, 0x24020001, RET, 0x24020002, RET, 0x24020003,
    ]);
    let text = render(g);
    assert!(
        text.contains("switch (") && text.contains("case 1:"),
        "{text}"
    );
    assert!(!text.contains("__jump_indirect"));
}

#[test]
fn division_needs_a_proven_safe_divisor() {
    use zword::ir::lift_function;
    let count = |words: &[u32]| lift_function(&analyze(words)).partial_count;
    let div = 0x0088001a;
    assert_eq!(count(&[0x2408000a, 0, div, RET, 0]), 0);
    assert_eq!(count(&[0x2408000a, 0x00a04025, div, RET, 0]), 1);
    assert_eq!(count(&[0x24080000, div, RET, 0]), 1);
    assert_eq!(count(&[0x2408ffff, div, RET, 0]), 1);
    assert_eq!(count(&[0x2408ffff, div | 1, RET, 0]), 0);
}

#[test]
fn negative_table_entry_can_share_an_earlier_default() {
    // Jump over the common return. The second row is -52 and lands there.
    let mut words = [
        0x08004408, 0, RET, 0x24020003, 0x2c880002, 0x1100fffc, 0, 0x3c090001, 0x2529104c,
        0x00044040, 0x01094021, 0x85080000, 0x01284821, 0x01200008, 0, 0xffcc0004, RET, 0x24020001,
    ];
    let g = analyze(&words);
    assert_eq!(g.status, AnalysisStatus::Complete);
    let text = render(g);
    assert!(text.contains("switch ("), "{text}");
    words[15] = 0xfffc0004; // reenter the dispatch slot
    assert_eq!(analyze(&words).status, AnalysisStatus::Partial);
    words[15] = 0xffc00004; // before this function
    assert_eq!(analyze(&words).status, AnalysisStatus::Partial);
}

#[test]
fn scheduled_setup_preserves_the_guard() {
    let mut words = [
        0x2c880002, 0x240a0001, 0x1100000f, 0, 0x240b0001, 0x3c090001, 0x25291044, 0x00044040,
        0x01094021, 0x85080000, 0x01284821, 0x01200008, 0, 0x000c0004, RET, 0x24020001, RET,
        0x24020002, RET, 0x24020003,
    ];
    assert_eq!(analyze(&words).status, AnalysisStatus::Complete);
    words[1] = 0x24080001;
    assert_eq!(analyze(&words).status, AnalysisStatus::Partial);
    words[1] = 0x240a0001;
    words[4] = 0x24040001;
    assert_eq!(analyze(&words).status, AnalysisStatus::Partial);
}

#[test]
fn same_load_with_conflicting_bases_is_only_a_pointer() {
    // One arm supplies the IAT page. The other supplies a different address.
    let g = analyze(&[LUI, 0x10800002, 0, LUI + 1, LOAD, JALR, 0, RET, 0]);
    assert_eq!(g.status, AnalysisStatus::Partial);
    assert!(
        g.warnings
            .iter()
            .any(|w| w.contains("function pointer loaded at 0x11020"))
    );
    assert!(
        g.blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .all(|i| i.pe_import.is_none())
    );
}

#[test]
fn interleaved_words_require_independent_operands() {
    use zword::ir::lift_function;
    let opaque = |words: &[u32]| lift_function(&analyze(words)).opaque_count;
    // Two independent reads and writes, with the right halves scheduled later.
    let pair = [
        0x88820003, 0x88830007, 0x98820000, 0x98830004, 0xa8a20003, 0xa8a30007, 0xb8a20000,
        0xb8a30004, RET, 0,
    ];
    assert_eq!(opaque(&pair), 0);
    // Reading the unfinished load, changing its base, and writing the result
    // register all prevent combining it.
    for middle in [0x00404025, 0x24040020, 0x24020001, 0xac820000] {
        assert!(opaque(&[0x88820003, middle, 0x98820000, RET, 0]) > 0);
    }
    // A read may observe the first half, even with a different base register.
    for middle in [0x8ca30000, 0x8c830000, 0xaca30000] {
        use zword::ir::{Effect, Location};
        let ir = lift_function(&analyze(&[0xa8a20003, middle, 0xb8a20000, RET, 0]));
        assert_eq!(ir.opaque_count, 0);
        for i in [0, 2] {
            assert!(matches!(
                ir.blocks[0].instructions[i].effects.as_slice(),
                [Effect::Write {
                    destination: Location::Memory { .. },
                    ..
                }]
            ));
        }
    }
    assert!(opaque(&[0xa8a20003, 0x24020001, 0xb8a20000, RET, 0]) > 0);
    // The alternate arm lands directly on LWR.
    assert!(opaque(&[0x10a00002, 0, 0x88820003, 0x98820000, RET, 0]) > 0);
}

#[test]
fn a_delay_slot_can_finish_a_word_only_when_always_executed() {
    use zword::ir::lift_function;
    let opaque = |words: &[u32]| lift_function(&analyze(words)).opaque_count;
    // A branch and its delay slot form a separate block in the graph.
    assert_eq!(opaque(&[0xa8a20003, 0x10800002, 0xb8a20000, 0, RET, 0]), 0);
    assert_eq!(opaque(&[0x88820003, 0x10000001, 0x98820000, RET, 0]), 0);
    assert_eq!(opaque(&[0xa8a20003, 0x0c004440, 0xb8a20000, RET, 0]), 0);
    // BEQ reads the unfinished register, BEQL annuls its slot on fallthrough,
    // and JAL overwrites the return address before its slot.
    assert!(opaque(&[0x88820003, 0x10400002, 0x98820000, 0, RET, 0]) > 0);
    assert!(opaque(&[0xa8a20003, 0x50800002, 0xb8a20000, 0, RET, 0]) > 0);
    assert!(opaque(&[0xa8bf0003, 0x0c004440, 0xb8bf0000, RET, 0]) > 0);
}

#[test]
fn division_requires_agreement_on_back_edges_and_at_joins() {
    use zword::ir::lift_function;
    let count = |words: &[u32]| lift_function(&analyze(words)).partial_count;
    let div = 0x0088001a;
    // BNE to the division, with a second definition on fallthrough.
    assert_eq!(
        count(&[0x24080003, 0x14a00002, 0, 0x34080003, div, RET, 0]),
        0
    );
    assert_eq!(
        count(&[0x24080003, 0x14a00002, 0, 0x34080000, div, RET, 0]),
        1
    );
    // The back edge either preserves the divisor or sets it to zero.
    assert_eq!(count(&[0x24080003, div, 0x14a0fffe, 0, RET, 0]), 0);
    assert_eq!(count(&[0x24080003, div, 0x14a0fffe, 0x24080000, RET, 0]), 1);
}

#[test]
fn division_observes_call_clobbers_after_the_slot() {
    use zword::ir::lift_function;
    let count = |words: &[u32]| lift_function(&analyze(words)).partial_count;
    // JAL is partial under the assumed O32 ABI. A caller-saved divisor
    // adds a second partial instruction, a preserved s0 does not.
    assert_eq!(count(&[0x0c004440, 0x24080003, 0x0088001a, RET, 0]), 2);
    assert_eq!(count(&[0x0c004440, 0x24100003, 0x0090001a, RET, 0]), 1);
}

#[test]
fn shared_import_needs_the_same_slot_on_both_arms() {
    // The first load is in a branch slot. The second is on the other arm.
    let mut words = [
        0x10800004, 0, LUI, 0x10000003, LOAD, LUI, LOAD, JALR, 0, RET, 0,
    ];
    let g = analyze(&words);
    let transfer = g
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .find_map(|r| r.pe_import.as_ref())
        .unwrap();
    assert_eq!(transfer.use_site.slot_address, 0x120c0);
    assert_eq!(transfer.use_site.setup_address, Some(0x11018));
    assert_eq!(transfer.use_site.load_address, 0x11020);
    assert_eq!(g.status, AnalysisStatus::Complete);
    assert!(render(g).contains("ReadItem"));
    for other in [LOAD + 4, 0x24080001, 0] {
        words[6] = other;
        let g = analyze(&words);
        assert!(
            g.blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .all(|r| r.pe_import.is_none())
        );
        assert_eq!(g.status, AnalysisStatus::Partial);
    }
}

#[test]
fn shared_table_offset_is_evidence_only() {
    let mut words = [
        0x10800004, 0, 0x8c890000, 0x10000003, 0x8d280020, 0x8caa0000, 0x8d480020, JALR, 0, RET, 0,
    ];
    let g = analyze(&words);
    assert!(
        g.warnings
            .iter()
            .any(|w| w.contains("slot 8 (+0x20) via loads 0x11018/0x11020 or 0x11024/0x11028"))
    );
    assert!(g.call_targets.is_empty());
    assert_eq!(g.status, AnalysisStatus::Partial);
    words[6] += 4;
    let g = analyze(&words);
    assert!(g.warnings.iter().all(|w| !w.contains("via loads")));
    assert_eq!(g.status, AnalysisStatus::Partial);
}

#[test]
fn partial_stores_keep_intervening_byte_updates_at_every_alignment() {
    use zword::{
        decompile::eval::{Event, run_ir},
        ir::lift_function,
    };
    for align in 0..4 {
        // a1=0x1000+align, v0=0x12345678, SWL, SB zero at +2, SWR
        let g = analyze(&[
            0x24051000 + align,
            0x3c021234,
            0x34425678,
            0xa8a20003,
            0xa0a00002,
            0xb8a20000,
            RET,
            0,
        ]);
        let trace = run_ir(&lift_function(&g), 5, 32).unwrap();
        let expected = if align <= 1 { 0x12345678 } else { 0x12005678 };
        assert!(
            matches!(trace.events.last(),Some(Event::Store{bits:32,value:Some(x),..}) if *x == expected),
            "{align} {:?}",
            trace.events
        );
    }
}

#[test]
fn division_with_post_checks_preserves_traps_and_results() {
    use zword::{
        decompile::eval::{Exit, run_ir},
        ir::lift_function,
    };
    // BNE a1,zero; DIV a0,a1 in its slot. The next checks catch MIN/-1.
    let mut body = [
        0x14a00002, 0x0085001a, 0x0007000d, 0x2408ffff, 0x14a80005, 0, 0x3c088000, 0x14880002, 0,
        0x0006000d, 0x00001012, RET, 0x00001810,
    ];
    let text = render(analyze(&body));
    assert!(
        text.contains("__trap") && text.contains(" / ") && !text.contains("__unmodeled"),
        "{text}"
    );
    for (a, b) in [
        (-17i32, 5i32),
        (17, -1),
        (i32::MIN, -1),
        (i32::MIN, 2),
        (12, 0),
        (0, 1),
        (29, -4),
    ] {
        let mut words = vec![
            0x3c040000 | ((a as u32) >> 16),
            0x34840000 | (a as u32 & 65535),
            0x24050000 | (b as u32 & 65535),
        ];
        words.extend(body);
        let ir = lift_function(&analyze(&words));
        assert_eq!(ir.partial_count, 0);
        let trace = run_ir(&ir, 7, 48).unwrap();
        if let Some(q) = a.checked_div(b) {
            assert!(matches!(trace.exit, Exit::Return { .. }));
            assert_eq!(trace.machine.register("mips32_r2"), Some(q as u32 as u128));
            assert_eq!(
                trace.machine.register("mips32_r3"),
                Some((a % b) as u32 as u128)
            );
        } else {
            assert_eq!(trace.exit, Exit::Trap);
        }
    }
    body[9] = 0;
    assert!(lift_function(&analyze(&body)).partial_count > 0);
    let mut unsigned = [0x14a00002, 0x0085001b, 0x0007000d, 0x00001012, RET, 0];
    assert_eq!(lift_function(&analyze(&unsigned)).partial_count, 0);
    unsigned[2] = 0;
    assert!(lift_function(&analyze(&unsigned)).partial_count > 0);
}

#[test]
fn a_delay_slot_can_save_an_argument_before_the_callee_runs() {
    // jal / or s6,a1,zero / jalr s6
    let g = analyze(&[0x0c004440, 0x00a0b025, 0x02c0f809, 0, RET, 0]);
    assert!(
        g.warnings
            .iter()
            .any(|w| w.contains("entry argument register a1"))
    );
    let g = analyze(&[0x0c004440, 0, 0x00a0b025, 0x02c0f809, 0, RET, 0]);
    assert!(
        g.warnings
            .iter()
            .all(|w| !w.contains("entry argument register"))
    );
}

#[test]
fn caller_indexed_table_preserves_the_unproved_bound() {
    let mut words = [
        0x27bdfff8, 0xafbf0000, 0x3c090001, 0x25291038, 0x00044040, 0x01094021, 0x85080000,
        0x01284821, 0x01200008, 0, 0x000c0004, RET, 0x24020001, RET, 0x24020002,
    ];
    let g = analyze(&words);
    assert_eq!(g.status, AnalysisStatus::Partial);
    assert!(
        g.warnings
            .iter()
            .any(|w| w.contains("caller must supply unsigned a0 < 2"))
    );
    let d = pipeline::run_owned(g, &pipeline::Context::current()).decompilation;
    assert!(d.text().contains("switch ("), "{}", d.text());
    assert!(
        d.unknowns
            .iter()
            .any(|u| u.reason.contains("inferred destinations"))
    );
    words[1] = 0x24040000;
    let g = analyze(&words);
    assert!(
        g.blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .all(|r| r.jump_table.is_none())
    );
    words[1] = 0xafbf0000;
    words[10] = 0x000c0002;
    let g = analyze(&words);
    assert!(
        g.blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .all(|r| r.jump_table.is_none())
    );
}

#[test]
fn post_checks_survive_narrowed_or_subtracted_divisors() {
    for prep in [[0x90c50000, 0], [0x94c50000, 0x24a5ffff], [0x00c72823, 0]] {
        let text = render(analyze(&[
            prep[0], prep[1], 0x14a00002, 0x0085001b, 0x0007000d, 0x00001012, RET, 0,
        ]));
        assert!(
            text.contains(" / ") && !text.contains("__unmodeled"),
            "{text}"
        );
    }
}

fn scoped_dispatch(caller: &[u32], sites: &[u64]) -> anyhow::Result<FunctionGraph> {
    let mut words = vec![
        0x27bdfff8, 0xafbf0000, 0x3c090001, 0x25291038, 0x00044040, 0x01094021, 0x85080000,
        0x01284821, 0x01200008, 0, 0x000c0004, RET, 0x24020001, RET, 0x24020002, 0,
    ];
    words.extend_from_slice(caller);
    with_image(&fixture(&words), |image| {
        let limits = Limits {
            max_instructions: 1024,
            max_blocks: 256,
        };
        let calls: Vec<_> = sites.iter().map(|&pc| (0x11050, pc)).collect();
        zword::analysis::analyze_wince_calls(image, 0x11010, limits, &calls)
    })
}
const CALL_DISPATCH: u32 = 0x0c004404;

#[test]
fn guarded_direct_call_proves_the_switch_only_in_its_context() {
    // sltiu v0,s2,2 / beqz v0,skip / sw / jal / or a0,s2,zero
    let mut words = [
        0x2e420002,
        0x10400005,
        0xafa40000,
        CALL_DISPATCH,
        0x02402025,
        RET,
        0,
        RET,
        0,
    ];
    let g = scoped_dispatch(&words, &[0x1105c]).unwrap();
    assert_eq!(g.status, AnalysisStatus::Complete);
    let d = pipeline::run_owned(g, &pipeline::Context::current()).decompilation;
    assert!(
        matches!(d.status, zword::decompile::DecompilationStatus::Complete),
        "{:?}",
        d.unknowns
    );
    assert!(d.text().contains("switch ("));
    for (i, bad) in [
        (0, 0x2e420003),
        (1, 0x14400005),
        (2, 0x24120003),
        (3, CALL_DISPATCH + 1),
        (4, 0x02602025),
        (4, 0),
    ] {
        let save = words[i];
        words[i] = bad;
        assert!(scoped_dispatch(&words, &[0x1105c]).is_err(), "word {i}");
        words[i] = save;
    }
}

#[test]
fn alternate_edge_to_jal_bypasses_the_guard() {
    let mut words = [
        0x14a00004,
        0,
        0x2c820002,
        0x10400005,
        0,
        CALL_DISPATCH,
        0,
        RET,
        0,
        RET,
        0,
    ];
    assert!(scoped_dispatch(&words, &[0x11064]).is_err());
    words[0] = 0;
    scoped_dispatch(&words, &[0x11064]).unwrap();
}

#[test]
fn literal_calls_must_cover_every_row_without_clobbering_the_argument() {
    let mut words = [
        0x24040000,
        CALL_DISPATCH,
        0,
        0x24040001,
        CALL_DISPATCH,
        0,
        RET,
        0,
    ];
    let sites = [0x11054, 0x11060];
    let g = scoped_dispatch(&words, &sites).unwrap();
    assert_eq!(g.status, AnalysisStatus::Complete);
    assert!(scoped_dispatch(&words, &sites[..1]).is_err());
    assert!(scoped_dispatch(&words, &[sites[0], sites[1], sites[0]]).is_err());
    words[2] = 0x24040003;
    assert!(scoped_dispatch(&words, &sites).is_err());
    words[2] = 0;
    words[3] = 0x2404ffff;
    assert!(scoped_dispatch(&words, &sites).is_err());
}
