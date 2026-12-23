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
    assert!(lifted.iter().all(|i| i.status == LiftStatus::Partial));
    assert_eq!(vr(&machine, 2), A);
    assert_eq!(vr(&machine, 5), 0);
    let first = memory.read_value(DATA + 0x20, 8).unwrap();
    assert_eq!(first, 0x00, "byte 0 of the quadword is element 0, the MSB");
    let last = memory.read_value(DATA + 0x2f, 8).unwrap();
    assert_eq!(last, 0x0f);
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
    // Floating-point lane ops, vperm, and vcfsx lift to Exact PowerVector values.
    for (word, name) in [
        (va(3, 1, 2, 4, 46), "vmaddfp"),
        (vx(3, 1, 2, 10), "vaddfp"),
        (va(3, 1, 2, 4, 43), "vperm"),
        (vx(3, 0, 2, 842), "vcfsx"),
    ] {
        let lifted = lift(&[word]);
        assert_eq!(lifted[0].status, LiftStatus::Exact, "{name}");
    }
    // A record-form float compare also bounds CR6; a Cell unaligned store
    // bounds memory and no register.
    let lifted = lift(&[vx(3, 1, 2, 966 | 1 << 10)]);
    let [Effect::BoundedOpaque { registers, .. }] = lifted[0].effects.as_slice() else {
        panic!("vcmpbfp.");
    };
    assert_eq!(registers.len(), 5);
    let lifted = lift(&[x31(3, 4, 5, 647)]);
    let [
        Effect::BoundedOpaque {
            registers, memory, ..
        },
    ] = lifted[0].effects.as_slice()
    else {
        panic!("stvlx");
    };
    assert!(registers.is_empty() && *memory);
}
