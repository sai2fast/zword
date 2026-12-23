//! VMX (AltiVec) lifts evaluated by the emulator's evaluator, against values
//! worked out by hand from the Power ISA (Book II, chapter 6). Every
//! expected value below is derived from the instruction's definition, with
//! element 0 the most significant one.

use super::super::eval::{Exec, Machine, Writes, check_widths, commit};
use super::super::memory::{Loader, Memory, Region, RegionKind};
use crate::analysis::{Block, InstructionRecord, RecordBytes};
use crate::ir::{Effect, InstructionIr, LiftStatus};
use crate::power::Variant;

const DATA: u64 = 0x10000;

fn vx(t: u32, a: u32, b: u32, xo: u32) -> u32 {
    (4 << 26) | (t << 21) | (a << 16) | (b << 11) | xo
}

fn va(t: u32, a: u32, b: u32, c: u32, xo: u32) -> u32 {
    (4 << 26) | (t << 21) | (a << 16) | (b << 11) | (c << 6) | xo
}

fn x31(t: u32, a: u32, b: u32, xo: u32) -> u32 {
    (31 << 26) | (t << 21) | (a << 16) | (b << 11) | (xo << 1)
}

fn lift(words: &[u32]) -> Vec<InstructionIr> {
    let block = Block {
        start: 0x1000,
        instructions: words
            .iter()
            .enumerate()
            .map(|(index, word)| InstructionRecord {
                address: 0x1000 + 4 * index as u64,
                size: 4,
                bytes: RecordBytes::new(&word.to_be_bytes()),
                text: String::new(),
                flow: "next".to_owned().into(),
                successors: smallvec::SmallVec::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            })
            .collect(),
        successors: smallvec::SmallVec::new(),
    };
    crate::power_ir::lift_block(&block, Variant::CellPpu, 0x1000)
}

fn memory() -> Memory<'static> {
    let mut memory = Memory::new(Loader::new(None), 1 << 20, 1 << 24);
    memory
        .map(Region {
            start: DATA,
            end: DATA + 0x1000,
            writable: true,
            kind: RegionKind::Stack,
            freed: false,
        })
        .unwrap();
    memory
}

fn run(words: &[u32], machine: &mut Machine, memory: &mut Memory<'_>) -> Vec<InstructionIr> {
    let lifted = lift(words);
    let mut writes = Writes::default();
    for (index, instruction) in lifted.iter().enumerate() {
        let (_, checked) = check_widths(&instruction.effects);
        checked.unwrap_or_else(|error| panic!("{:#010x}: {error}", words[index]));
        let mut exec = Exec::new(
            &*machine,
            memory,
            instruction.address + 4,
            false,
            1000,
            std::mem::take(&mut writes),
        );
        exec.run(&instruction.effects)
            .unwrap_or_else(|stop| panic!("{:#010x}: {stop:?}", words[index]));
        let (_, _, _, finished) = exec.finish();
        writes = finished;
        commit(&mut writes, machine, memory, false).unwrap();
    }
    lifted
}

fn vr(machine: &Machine, n: u8) -> u128 {
    machine.register(&format!("ppc_v{n}"))
}

fn setv(machine: &mut Machine, n: u8, value: u128) {
    machine.set(&format!("ppc_v{n}"), value);
}

const A: u128 = 0x0001_0203_0405_0607_0809_0a0b_0c0d_0e0f;
const B: u128 = 0xf0f1_f2f3_f4f5_f6f7_f8f9_fafb_fcfd_feff;

fn two(word: u32) -> u128 {
    let mut machine = Machine::default();
    let mut memory = memory();
    setv(&mut machine, 1, A);
    setv(&mut machine, 2, B);
    run(&[word], &mut machine, &mut memory);
    vr(&machine, 3)
}

#[test]
fn lane_arithmetic_wraps_per_lane() {
    // vadduwm: words 0x00010203+0xf0f1f2f3, ... each modulo 2^32.
    let words = |x: u128| {
        [
            (x >> 96) as u32,
            (x >> 64) as u32,
            (x >> 32) as u32,
            x as u32,
        ]
    };
    let sum: Vec<u32> = words(A)
        .iter()
        .zip(words(B))
        .map(|(x, y)| x.wrapping_add(y))
        .collect();
    let got = words(two(vx(3, 1, 2, 128)));
    assert_eq!(got.to_vec(), sum);
    // vsububm: byte lanes subtract without a borrow between them.
    let bytes = |x: u128| x.to_be_bytes();
    let expected: Vec<u8> = bytes(A)
        .iter()
        .zip(bytes(B))
        .map(|(x, y)| x.wrapping_sub(y))
        .collect();
    assert_eq!(bytes(two(vx(3, 1, 2, 1024))).to_vec(), expected);
}

#[test]
fn logic_select_and_shift_octets() {
    assert_eq!(two(vx(3, 1, 2, 1220)), A ^ B);
    assert_eq!(two(vx(3, 1, 2, 1028)), A & B);
    assert_eq!(two(vx(3, 1, 2, 1156)), A | B);
    assert_eq!(two(vx(3, 1, 2, 1092)), A & !B);
    assert_eq!(two(vx(3, 1, 2, 1284)), !(A | B));
    // vxor v3,v1,v1 is the zero idiom.
    assert_eq!(two(vx(3, 1, 1, 1220)), 0);
    // vsel v3,v1,v2,v4: bits of v4 pick v2 (1) or v1 (0).
    let mut machine = Machine::default();
    let mut memory = memory();
    let mask = 0xff00_ff00_ff00_ff00_ff00_ff00_ff00_ff00_u128;
    setv(&mut machine, 1, A);
    setv(&mut machine, 2, B);
    setv(&mut machine, 4, mask);
    run(&[va(3, 1, 2, 4, 42)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 3), (A & !mask) | (B & mask));
    // vslo / vsro move by the octet count in bits 121:124 of B (here 3).
    let mut machine = Machine::default();
    setv(&mut machine, 1, A);
    setv(&mut machine, 2, 3 << 3);
    run(
        &[vx(3, 1, 2, 1036), vx(4, 1, 2, 1100)],
        &mut machine,
        &mut memory,
    );
    assert_eq!(vr(&machine, 3), A << 24);
    assert_eq!(vr(&machine, 4), A >> 24);
}

#[test]
fn shift_double_and_splat() {
    // vsldoi v3,v1,v2,5: bytes 5..20 of v1 || v2.
    assert_eq!(two(va(3, 1, 2, 5, 44)), (A << 40) | (B >> 88));
    // SHB 0 is a copy of the first operand.
    assert_eq!(two(va(3, 1, 2, 0, 44)), A);
    // vspltw v3,v2,1: word 1 of v2 in all four words.
    assert_eq!(
        two(vx(3, 1, 2, 652)),
        0xf4f5_f6f7_f4f5_f6f7_f4f5_f6f7_f4f5_f6f7
    );
    // vspltb with element 15 and vsplth with element 7 pick the last lane.
    assert_eq!(two(vx(3, 15, 2, 524)), u128::from_be_bytes([0xff; 16]));
    assert_eq!(
        two(vx(3, 7, 2, 588)),
        0xfeff_feff_feff_feff_feff_feff_feff_feff
    );
    // vspltisw v3,-2 / vspltish v3,5 / vspltisb v3,-1 (field 0x1f).
    assert_eq!(
        two(vx(3, 0x1e, 0, 908)),
        0xffff_fffe_ffff_fffe_ffff_fffe_ffff_fffe
    );
    assert_eq!(
        two(vx(3, 5, 0, 844)),
        0x0005_0005_0005_0005_0005_0005_0005_0005
    );
    assert_eq!(two(vx(3, 0x1f, 0, 780)), u128::MAX);
}

#[test]
fn merges_interleave_elements_in_big_endian_order() {
    // vmrghw: A0 B0 A1 B1.
    assert_eq!(
        two(vx(3, 1, 2, 140)),
        0x0001_0203_f0f1_f2f3_0405_0607_f4f5_f6f7
    );
    // vmrglb: bytes 8..15 of A and B interleaved.
    assert_eq!(
        two(vx(3, 1, 2, 268)),
        0x08f8_09f9_0afa_0bfb_0cfc_0dfd_0efe_0fff
    );
    // vmrghh: halfwords 0..3.
    assert_eq!(
        two(vx(3, 1, 2, 76)),
        0x0001_f0f1_0203_f2f3_0405_f4f5_0607_f6f7
    );
}

#[test]
fn per_lane_shifts_use_each_lanes_own_count() {
    let mut machine = Machine::default();
    let mut memory = memory();
    // Counts 1, 2, 33 (reads as 1), 31.
    setv(&mut machine, 2, 0x0000_0001_0000_0002_0000_0021_0000_001f);
    setv(&mut machine, 1, 0x8000_0001_8000_0004_8000_0003_8000_0001);
    run(
        &[
            vx(3, 1, 2, 388),
            vx(4, 1, 2, 644),
            vx(5, 1, 2, 900),
            vx(6, 1, 2, 132),
        ],
        &mut machine,
        &mut memory,
    );
    assert_eq!(vr(&machine, 3), 0x0000_0002_0000_0010_0000_0006_8000_0000);
    assert_eq!(vr(&machine, 4), 0x4000_0000_2000_0001_4000_0001_0000_0001);
    assert_eq!(vr(&machine, 5), 0xc000_0000_e000_0001_c000_0001_ffff_ffff);
    assert_eq!(vr(&machine, 6), 0x0000_0003_0000_0012_0000_0007_c000_0000);
}

#[test]
fn compares_set_all_ones_lanes_and_cr6() {
    let mut machine = Machine::default();
    let mut memory = memory();
    setv(&mut machine, 1, 0x0000_0001_ffff_ffff_0000_0005_8000_0000);
    setv(&mut machine, 2, 0x0000_0001_0000_0000_0000_0006_0000_0001);
    // vcmpequw, vcmpgtsw, vcmpgtuw.
    run(
        &[vx(3, 1, 2, 134), vx(4, 1, 2, 902), vx(5, 1, 2, 646)],
        &mut machine,
        &mut memory,
    );
    assert_eq!(vr(&machine, 3), 0xffff_ffff_0000_0000_0000_0000_0000_0000);
    // Signed: 1>1 no, -1>0 no, 5>6 no, 0x80000000>1 no.
    assert_eq!(vr(&machine, 4), 0);
    // Unsigned: 1>1 no, 0xffffffff>0 yes, 5>6 no, 0x80000000>1 yes.
    assert_eq!(vr(&machine, 5), 0x0000_0000_ffff_ffff_0000_0000_ffff_ffff);
    // The record form: all lanes equal sets CR6 LT; none equal sets CR6 EQ.
    let mut machine = Machine::default();
    setv(&mut machine, 1, A);
    setv(&mut machine, 2, A);
    run(&[vx(3, 1, 2, 134 | 1 << 10)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 3), u128::MAX);
    assert_eq!(machine.register("ppc_cr6_lt"), 1);
    assert_eq!(machine.register("ppc_cr6_eq"), 0);
    setv(&mut machine, 2, !A);
    run(&[vx(3, 1, 2, 134 | 1 << 10)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 3), 0);
    assert_eq!(machine.register("ppc_cr6_lt"), 0);
    assert_eq!(machine.register("ppc_cr6_eq"), 1);
}

#[test]
fn maximum_and_minimum_follow_signedness() {
    let mut machine = Machine::default();
    let mut memory = memory();
    setv(&mut machine, 1, 0x8000_0000_0000_0003_ffff_ffff_0000_0001);
    setv(&mut machine, 2, 0x0000_0001_0000_0002_0000_0000_ffff_ffff);
    // vmaxsw, vmaxuw, vminsw, vminuw.
    run(
        &[
            vx(3, 1, 2, 386),
            vx(4, 1, 2, 130),
            vx(5, 1, 2, 898),
            vx(6, 1, 2, 642),
        ],
        &mut machine,
        &mut memory,
    );
    assert_eq!(vr(&machine, 3), 0x0000_0001_0000_0003_0000_0000_0000_0001);
    assert_eq!(vr(&machine, 4), 0x8000_0000_0000_0003_ffff_ffff_ffff_ffff);
    assert_eq!(vr(&machine, 5), 0x8000_0000_0000_0002_ffff_ffff_ffff_ffff);
    assert_eq!(vr(&machine, 6), 0x0000_0001_0000_0002_0000_0000_0000_0001);
}

#[test]
fn quadword_memory_is_big_endian_and_partial() {
    let mut machine = Machine::default();
    let mut memory = memory();
    machine.set("ppc_r3", u128::from(DATA));
    machine.set("ppc_r4", 0x20);
    setv(&mut machine, 1, A);
    // stvx v1,r3,r4 ; lvx v2,r3,r4 ; lvx v5,0,r3 (zero is the base).
    let lifted = run(
        &[x31(1, 3, 4, 231), x31(2, 3, 4, 103), x31(5, 0, 3, 103)],
        &mut machine,
        &mut memory,
    );
    assert!(lifted.iter().all(|i| i.status == LiftStatus::Exact));
    assert_eq!(vr(&machine, 2), A);
    assert_eq!(vr(&machine, 5), 0);
    let first = memory.read_value(DATA + 0x20, 8).unwrap();
    assert_eq!(first, 0x00, "byte 0 of the quadword is element 0, the MSB");
    let last = memory.read_value(DATA + 0x2f, 8).unwrap();
    assert_eq!(last, 0x0f);

    // Unaligned lvx masks low 4 bits; lvlx shifts left by sh bytes; lvrx shifts
    // right by 16-sh bytes (or yields 0 when sh == 0).
    machine.set("ppc_r4", 0x23);
    let lifted = run(
        &[
            x31(6, 3, 4, 103), // lvx v6, r3, r4 (aligned to +0x20)
            x31(7, 3, 4, 519), // lvlx v7, r3, r4 (sh = 3)
            x31(8, 3, 4, 551), // lvrx v8, r3, r4 (sh = 3)
        ],
        &mut machine,
        &mut memory,
    );
    assert!(lifted.iter().all(|i| i.status == LiftStatus::Exact));
    assert_eq!(vr(&machine, 6), A);
    assert_eq!(vr(&machine, 7), A << 24);
    assert_eq!(vr(&machine, 8), A >> (13 * 8));

    // lvrx with sh == 0 yields 0.
    machine.set("ppc_r4", 0x20);
    run(&[x31(9, 3, 4, 551)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 9), 0);

    // stvewx at +0x35 (align_down 4 -> +0x34, element 1 = 0x04050607).
    machine.set("ppc_r4", 0x35);
    let lifted = run(&[x31(1, 3, 4, 199)], &mut machine, &mut memory);
    assert_eq!(lifted[0].status, LiftStatus::Exact);
    assert_eq!(memory.read_value(DATA + 0x34, 32).unwrap(), 0x0706_0504);
}

#[test]
fn permute_control_vectors() {
    let mut machine = Machine::default();
    let mut memory = memory();
    machine.set("ppc_r3", u128::from(DATA + 3));
    machine.set("ppc_r4", 0x10);
    // lvsl v1,r3,r4: sh = (DATA+3+0x10) & 15 = 3 -> bytes 3..18.
    // lvsr v2,0,r3: sh = 3 -> bytes 13..28.
    run(
        &[x31(1, 3, 4, 6), x31(2, 0, 3, 38)],
        &mut machine,
        &mut memory,
    );
    assert_eq!(vr(&machine, 1), 0x0304_0506_0708_090a_0b0c_0d0e_0f10_1112);
    assert_eq!(vr(&machine, 2), 0x0d0e_0f10_1112_1314_1516_1718_191a_1b1c);
}

#[test]
fn unmodelled_vector_instructions_bound_only_their_destination() {
    let cases: [(u32, &str); 1] = [(vx(3, 1, 2, 512), "vaddubs")];
    for (word, name) in cases {
        let lifted = lift(&[word]);
        assert_eq!(lifted[0].status, LiftStatus::Partial, "{name}");
        let [
            Effect::BoundedOpaque {
                registers,
                memory,
                flags,
                ..
            },
        ] = lifted[0].effects.as_slice()
        else {
            panic!("{name}: {:?}", lifted[0].effects);
        };
        assert_eq!(registers, &["ppc_v3"], "{name}");
        assert!(!memory && !flags, "{name}");
    }
    // Floating-point lane ops, vperm, vcfsx, vexptefp, vlogefp, and vcmpbfp. lift to Exact.
    for (word, name) in [
        (va(3, 1, 2, 4, 46), "vmaddfp"),
        (vx(3, 1, 2, 10), "vaddfp"),
        (va(3, 1, 2, 4, 43), "vperm"),
        (vx(3, 0, 2, 842), "vcfsx"),
        (vx(3, 0, 2, 394), "vexptefp"),
        (vx(3, 0, 2, 458), "vlogefp"),
        (vx(3, 1, 2, 966 | 1 << 10), "vcmpbfp."),
    ] {
        let lifted = lift(&[word]);
        assert_eq!(lifted[0].status, LiftStatus::Exact, "{name}");
    }
    // mfvscr bounds only its destination register.
    let lifted = lift(&[vx(3, 0, 0, 1540)]);
    let [Effect::BoundedOpaque { registers, .. }] = lifted[0].effects.as_slice() else {
        panic!("mfvscr");
    };
    assert_eq!(registers, &["ppc_v3"]);
}

#[test]
fn widening_multiply_sum_unpack_and_pack() {
    let mut machine = Machine::default();
    let mut memory = memory();
    // vmulouh
    setv(&mut machine, 1, 0x0002_0003_0004_0005_0006_0007_ffff_0002);
    setv(&mut machine, 2, 0x0001_0004_0001_0006_0001_0008_0001_0003);
    run(&[vx(3, 1, 2, 72)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 3), 0x0000_000c_0000_001e_0000_0038_0000_0006);
    // vmulosh (odd signed halfwords: -3*4, 5*-6, -7*-8, -32768*2)
    setv(&mut machine, 1, 0x0002_fffd_0004_0005_0006_fff9_0001_8000);
    setv(&mut machine, 2, 0x0001_0004_0001_fffa_0001_fff8_0001_0002);
    run(&[vx(4, 1, 2, 328)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 4), 0xffff_fff4_ffff_ffe2_0000_0038_ffff_0000);
    // vmsumuhm and vmsumshm
    setv(&mut machine, 1, 0x0002_0003_0004_0005_ffff_0001_0000_0000);
    setv(&mut machine, 2, 0x0004_0005_0006_0007_0002_0003_0000_0000);
    setv(&mut machine, 6, 0x0000_0001_0000_0002_0000_0003_0000_0004);
    run(
        &[va(5, 1, 2, 6, 38), va(7, 1, 2, 6, 40)],
        &mut machine,
        &mut memory,
    );
    assert_eq!(vr(&machine, 5), 0x0000_0018_0000_003d_0002_0004_0000_0004);
    assert_eq!(vr(&machine, 7), 0x0000_0018_0000_003d_0000_0004_0000_0004);
    // vupkhsh and vupklsh
    setv(&mut machine, 1, 0x0001_ffff_8000_7fff_0002_fffe_8001_7ffe);
    run(
        &[vx(3, 0, 1, 590), vx(4, 0, 1, 718)],
        &mut machine,
        &mut memory,
    );
    assert_eq!(vr(&machine, 3), 0x0000_0001_ffff_ffff_ffff_8000_0000_7fff);
    assert_eq!(vr(&machine, 4), 0x0000_0002_ffff_fffe_ffff_8001_0000_7ffe);
    // vpkuwus
    setv(&mut machine, 1, 0x0000_0001_0000_ffff_0001_0000_ffff_ffff);
    setv(&mut machine, 2, 0x0000_0000_0000_1234_8000_0000_0001_2345);
    run(&[vx(3, 1, 2, 206)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 3), 0x0001_ffff_ffff_ffff_0000_1234_ffff_ffff);
    // vpkuhus
    setv(&mut machine, 1, 0x0001_00ff_0100_ffff_0000_007f_0080_8000);
    setv(&mut machine, 2, 0x0002_00fe_0101_fffe_0003_0004_0005_0006);
    run(&[vx(4, 1, 2, 142)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 4), 0x01ff_ffff_007f_80ff_02fe_ffff_0304_0506);
    // vpkuhum
    setv(&mut machine, 1, 0x1201_3402_5603_7804_9a05_bc06_de07_f008);
    setv(&mut machine, 2, 0x1109_220a_330b_440c_550d_660e_770f_8810);
    run(&[vx(5, 1, 2, 14)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 5), 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10);
}

#[test]
fn element_load_and_stores_follow_big_endian_lane_order() {
    let mut machine = Machine::default();
    let mut memory = memory();
    machine.set("ppc_r3", u128::from(DATA));
    machine.set("ppc_r4", 0x20);
    setv(&mut machine, 1, A);
    run(&[x31(1, 3, 4, 231)], &mut machine, &mut memory);
    // lvewx v2, r3, r4 at +0x26 -> align_down 4 to +0x24, lane 1 = 0x04050607.
    machine.set("ppc_r4", 0x26);
    let lifted = run(&[x31(2, 3, 4, 71)], &mut machine, &mut memory);
    assert_eq!(lifted[0].status, LiftStatus::Partial);
    assert_eq!(vr(&machine, 2), 0x0000_0000_0405_0607_0000_0000_0000_0000);
    // stvebx v1, r3, r4 at +0x45 -> element 5 = 0x05.
    machine.set("ppc_r4", 0x45);
    let lifted = run(&[x31(1, 3, 4, 135)], &mut machine, &mut memory);
    assert_eq!(lifted[0].status, LiftStatus::Exact);
    assert_eq!(memory.read_value(DATA + 0x45, 8).unwrap(), 0x05);
    // stvehx v1, r3, r4 at +0x4a -> align_down 2, element 5 = 0x0a0b BE.
    machine.set("ppc_r4", 0x4a);
    let lifted = run(&[x31(1, 3, 4, 167)], &mut machine, &mut memory);
    assert_eq!(lifted[0].status, LiftStatus::Exact);
    assert_eq!(memory.read_value(DATA + 0x4a, 8).unwrap(), 0x0a);
    assert_eq!(memory.read_value(DATA + 0x4b, 8).unwrap(), 0x0b);
    // lvebx v3, r3, r4 at +0x25 -> element 5 = 0x05.
    machine.set("ppc_r4", 0x25);
    let lifted = run(&[x31(3, 3, 4, 7)], &mut machine, &mut memory);
    assert_eq!(lifted[0].status, LiftStatus::Partial);
    assert_eq!(vr(&machine, 3), 0x0000_0000_0005_0000_0000_0000_0000_0000);
    // lvehx v4, r3, r4 at +0x29 -> align_down 2 to +0x28, element 4 = 0x0809.
    machine.set("ppc_r4", 0x29);
    let lifted = run(&[x31(4, 3, 4, 39)], &mut machine, &mut memory);
    assert_eq!(lifted[0].status, LiftStatus::Partial);
    assert_eq!(vr(&machine, 4), 0x0000_0000_0000_0000_0809_0000_0000_0000);
}

#[test]
fn saturating_arith_pack_sum_bounds_and_unaligned_stores() {
    let mut machine = Machine::default();
    let mut memory = memory();
    // vadduws
    setv(&mut machine, 1, 0xffff_fffe_0000_0005_8000_0000_0000_0000);
    setv(&mut machine, 2, 0x0000_0005_0000_0006_8000_0000_0000_0001);
    run(&[vx(3, 1, 2, 640)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 3), 0xffff_ffff_0000_000b_ffff_ffff_0000_0001);
    // vsubuws
    run(&[vx(4, 1, 2, 1664)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 4), 0xffff_fff9_0000_0000_0000_0000_0000_0000);
    // vpkswss
    setv(&mut machine, 1, 0x0000_7fff_0000_8000_ffff_8000_ffff_7fff);
    setv(&mut machine, 2, 0x7fff_ffff_8000_0000_0000_0001_ffff_ffff);
    run(&[vx(5, 1, 2, 462)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 5), 0x7fff_7fff_8000_8000_7fff_8000_0001_ffff);
    // vsumsws: 0x7fff_0000 + 0x7fff_0000 + 0 + 0 + 0 -> saturates to i32::MAX.
    setv(&mut machine, 1, 0x7fff_0000_7fff_0000_0000_0000_0000_0000);
    setv(&mut machine, 2, 0);
    run(&[vx(6, 1, 2, 1928)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 6), 0x0000_0000_0000_0000_0000_0000_7fff_ffff);
    // vsumsws without saturation: 10 + (-3) + 5 + (-2) + 7 = 17.
    setv(&mut machine, 1, 0x0000_000a_ffff_fffd_0000_0005_ffff_fffe);
    setv(&mut machine, 2, 7);
    run(&[vx(7, 1, 2, 1928)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 7), 17);
    // vcmpbfp.: lane0 in bounds (1.0 vs 2.0), lane1 > b (3.0 vs 2.0 -> bit31),
    // lane2 < -b (-3.0 vs 2.0 -> bit30), lane3 both (0.0 vs -1.0 -> bit31|bit30).
    let f = |x: f32| u128::from(x.to_bits());
    setv(
        &mut machine,
        1,
        (f(1.0) << 96) | (f(3.0) << 64) | (f(-3.0) << 32) | f(0.0),
    );
    setv(
        &mut machine,
        2,
        (f(2.0) << 96) | (f(2.0) << 64) | (f(2.0) << 32) | f(-1.0),
    );
    run(&[vx(8, 1, 2, 966 | 1 << 10)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 8), 0x0000_0000_8000_0000_4000_0000_c000_0000);
    assert_eq!(machine.register("ppc_cr6_eq"), 0);
    // All in bounds sets CR6[EQ] = 1.
    setv(
        &mut machine,
        2,
        (f(2.0) << 96) | (f(4.0) << 64) | (f(4.0) << 32) | f(1.0),
    );
    run(&[vx(8, 1, 2, 966 | 1 << 10)], &mut machine, &mut memory);
    assert_eq!(vr(&machine, 8), 0);
    assert_eq!(machine.register("ppc_cr6_eq"), 1);
    assert_eq!(machine.register("ppc_cr6_lt"), 0);
    // Cell stvlx / stvrx round-trip at unaligned +0x63 and +0x73.
    machine.set("ppc_r3", u128::from(DATA));
    machine.set("ppc_r4", 0x60);
    setv(&mut machine, 9, u128::MAX);
    run(
        &[x31(9, 3, 4, 231), {
            // write sentinel FF..FF at +0x70 too via stvx r4=0x70 below
            x31(9, 3, 4, 231)
        }],
        &mut machine,
        &mut memory,
    );
    machine.set("ppc_r4", 0x70);
    run(&[x31(9, 3, 4, 231)], &mut machine, &mut memory);
    setv(&mut machine, 1, A);
    machine.set("ppc_r4", 0x63);
    let lifted = run(&[x31(1, 3, 4, 647)], &mut machine, &mut memory);
    assert_eq!(lifted[0].status, LiftStatus::Exact);
    machine.set("ppc_r4", 0x73);
    let lifted = run(&[x31(1, 3, 4, 679)], &mut machine, &mut memory);
    assert_eq!(lifted[0].status, LiftStatus::Exact);
    // Untouched prefix [0x60..0x63] stays 0xff; payload [0x63..0x73] is A; suffix [0x73..0x80] stays 0xff.
    for i in 0..3u64 {
        assert_eq!(memory.read_value(DATA + 0x60 + i, 8).unwrap(), 0xff);
    }
    let a_bytes = A.to_be_bytes();
    for (i, &expected) in a_bytes.iter().enumerate() {
        assert_eq!(
            memory.read_value(DATA + 0x63 + i as u64, 8).unwrap(),
            u128::from(expected)
        );
    }
    for i in 3..16u64 {
        assert_eq!(memory.read_value(DATA + 0x70 + i, 8).unwrap(), 0xff);
    }
    // stvrx with sh == 0 leaves memory unchanged; stvlx with sh == 0 writes all 16 bytes.
    machine.set("ppc_r4", 0x60);
    setv(&mut machine, 2, B);
    run(&[x31(2, 3, 4, 679)], &mut machine, &mut memory);
    assert_eq!(memory.read_value(DATA + 0x60, 8).unwrap(), 0xff);
    run(&[x31(2, 3, 4, 647)], &mut machine, &mut memory);
    assert_eq!(memory.read_value(DATA + 0x60, 8).unwrap(), 0xf0);
}

#[test]
fn vrsave_and_string_word_immediate_round_trip() {
    let mut machine = Machine::default();
    let mut memory = memory();
    // mtspr 256, r3 ; mfspr r4, 256
    machine.set("ppc_r3", 0xdead_beef_1234_5678);
    let lifted = run(&[0x7c60_43a6, 0x7c80_42a6], &mut machine, &mut memory);
    assert!(lifted.iter().all(|i| i.status == LiftStatus::Exact));
    assert_eq!(machine.register("ppc_r4"), 0x1234_5678);
    // stswi r5, r3, 16 ; lswi r8, r3, 7 ; stswi r5, r3, 7 (memory-bounded)
    machine.set("ppc_r3", u128::from(DATA + 0x90));
    machine.set("ppc_r5", 0x0102_0304);
    machine.set("ppc_r6", 0x0506_0708);
    machine.set("ppc_r7", 0x090a_0b0c);
    machine.set("ppc_r8", 0x0d0e_0f10);
    let lifted = run(&[0x7ca3_85aa, 0x7d03_3caa], &mut machine, &mut memory);
    assert!(lifted.iter().all(|i| i.status == LiftStatus::Exact));
    for (i, b) in (1u8..=16).enumerate() {
        assert_eq!(
            memory.read_value(DATA + 0x90 + i as u64, 8).unwrap(),
            u128::from(b)
        );
    }
    assert_eq!(machine.register("ppc_r8"), 0x0102_0304);
    assert_eq!(machine.register("ppc_r9"), 0x0506_0700);
    let bounded_stswi = lift(&[0x7ca3_3daa]);
    assert_eq!(bounded_stswi[0].status, LiftStatus::Partial);
    let [
        Effect::BoundedOpaque {
            registers, memory, ..
        },
    ] = bounded_stswi[0].effects.as_slice()
    else {
        panic!("expected bounded stswi for nb=7");
    };
    assert!(registers.is_empty() && *memory);
}
