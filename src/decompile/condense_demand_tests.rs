use crate::decompile::emit::tests::{run_profile, side, text};
use crate::decompile::profile::{self, SemanticProfile};
use crate::decompile::ssa_build::tests::{
    based, branch, call, constant, function, instruction, load, read, read_bits, store, write,
};
use crate::ir::{
    BinaryOp, CallConvention, Effect, FlagRule, FunctionIr, IrBlock, LiftStatus, Location,
    RegisterSlice, SelectCondition, Value, X86IntrinsicOp, X86LaneOp,
};

/// A block of one instruction per effect at consecutive addresses; a call
/// is a partial instruction, as the lifter makes it.
fn block(start: u64, successors: &[u64], effects: Vec<Effect>) -> IrBlock {
    IrBlock {
        start,
        successors: successors.to_vec(),
        instructions: effects
            .into_iter()
            .enumerate()
            .map(|(offset, effect)| {
                let status = match effect {
                    Effect::AbiCall { .. } => LiftStatus::Partial,
                    _ => LiftStatus::Exact,
                };
                instruction(start + offset as u64, status, vec![effect])
            })
            .collect(),
    }
}

/// `mov <root's low bits>, value`: bits 0..bits written, the rest kept.
fn set_low_bits(root: &str, bits: u8, value: u64) -> Effect {
    Effect::Write {
        destination: Location::Register {
            slice: RegisterSlice {
                root: root.into(),
                low_bit: 0,
                bits,
            },
        },
        value: Value::Constant {
            value,
            bits: u16::from(bits),
        },
        zero_extend_upper: false,
    }
}

/// `mov <root's low byte>, value`: bits 0..8 written, the rest kept.
fn set_low_byte(root: &str, value: u64) -> Effect {
    set_low_bits(root, 8, value)
}

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

fn printed(ir: &FunctionIr, format: &str, profile: &'static SemanticProfile) -> String {
    text(&run_profile(ir, Some(side(format, "x86_64")), profile))
}

/// Under the layer, and before it.
fn both(ir: &FunctionIr, format: &str) -> (String, String) {
    (
        printed(ir, format, profile::current()),
        printed(ir, format, profile::before_unread_unknown_bits()),
    )
}

/// After a call, `dl` is written on both sides of a branch over what the
/// call left in RDX; the join is a call argument and is also read through
/// its low byte by a store. The argument register, written in its low
/// byte only, carries a byte; no bit of the unknown is read.
fn byte_argument_at_a_join(full_on_one_side: bool) -> FunctionIr {
    let other = if full_on_one_side {
        write("rdx", constant(7))
    } else {
        set_low_byte("rdx", 2)
    };
    function(vec![
        block(
            0,
            &[0x10, 0x20],
            vec![
                call(CallConvention::MicrosoftX64, None),
                write("rcx", constant(3)),
                crate::decompile::ssa_build::tests::compare(load(based("rsp", 8)), constant(0)),
                branch(0x20, Some("e")),
            ],
        ),
        block(
            0x10,
            &[0x30],
            vec![set_low_byte("rdx", 1), branch(0x30, None)],
        ),
        block(0x20, &[0x30], vec![other, branch(0x30, None)]),
        block(
            0x30,
            &[],
            vec![
                store(based("rsp", 0), read_bits("rdx", 8)),
                call(CallConvention::MicrosoftX64, None),
                ret(),
            ],
        ),
    ])
}

#[test]
fn a_byte_argument_joined_and_read_elsewhere_reads_no_unknown_bit() {
    let (now, before) = both(&byte_argument_at_a_join(false), "pe");
    assert!(!now.contains("unknown_rdx"), "{now}");
    assert!(before.contains("unknown_rdx"), "{before}");
}

#[test]
fn a_join_with_a_whole_write_keeps_what_the_machine_holds() {
    // One side writes all of RDX: that path's upper bits are the
    // function's, so the join is no narrow argument and the unknown stays.
    let (now, _) = both(&byte_argument_at_a_join(true), "pe");
    assert!(now.contains("unknown_rdx"), "{now}");
}

/// `call f; mov cl, 1; [mov [rsp], rcx;] mov eax, ecx; ret`: the System V
/// result in AL over what the call left in RCX, copied by a 32-bit move.
fn byte_result(stored: bool) -> FunctionIr {
    let copy = Effect::Write {
        destination: crate::decompile::ssa_build::tests::location("rax", 0, 32),
        value: read_bits("rcx", 32),
        zero_extend_upper: true,
    };
    let mut effects = vec![
        call(CallConvention::SysvAmd64, None),
        set_low_byte("rcx", 1),
    ];
    if stored {
        effects.push(store(based("rsp", 0), read("rcx")));
    }
    effects.extend([copy, ret()]);
    function(vec![block(0, &[], effects)])
}

#[test]
fn a_byte_result_over_what_a_call_left_reads_no_unknown_bit() {
    let (now, before) = both(&byte_result(false), "elf");
    assert!(!now.contains("unknown_rcx"), "{now}");
    assert!(before.contains("unknown_rcx"), "{before}");
}

#[test]
fn a_byte_result_also_stored_whole_keeps_the_unknown() {
    let (now, _) = both(&byte_result(true), "elf");
    assert!(now.contains("unknown_rcx"), "{now}");
}

/// `call f; inc rdi; set<cc> al; ret` with the flags the call left unknown.
fn increment_then(code: &str) -> FunctionIr {
    function(vec![block(
        0,
        &[],
        vec![
            call(CallConvention::SysvAmd64, None),
            write("rdi", load(based("rsp", 8))),
            Effect::Flags {
                op: BinaryOp::Add,
                rule: FlagRule::X86Increment,
                left: read("rdi"),
                right: constant(1),
                bits: 64,
            },
            Effect::Write {
                destination: crate::decompile::ssa_build::tests::location("rax", 0, 8),
                value: Value::Select {
                    condition: SelectCondition::X86 { code: code.into() },
                    when_true: Box::new(Value::Constant { value: 1, bits: 8 }),
                    when_false: Box::new(Value::Constant { value: 0, bits: 8 }),
                    bits: 8,
                },
                zero_extend_upper: false,
            },
            write("rax", read_bits("rax", 8)),
            ret(),
        ],
    )])
}

#[test]
fn increment_flags_under_a_condition_without_carry_read_no_earlier_flags() {
    let (now, before) = both(&increment_then("le"), "elf");
    assert!(!now.contains("unknown_flags"), "{now}");
    assert!(before.contains("unknown_flags"), "{before}");
}

#[test]
fn a_condition_on_the_carry_an_increment_keeps_reads_the_earlier_flags() {
    // `setb` reads CF, which `inc` keeps from what the call left.
    let (now, _) = both(&increment_then("b"), "elf");
    assert!(now.contains("unknown_flags"), "{now}");
}

/// `call f; pcmpeqd xmm2, <second>; movdqa [rsp], xmm2; ret`.
fn compare_equal(second: &str) -> FunctionIr {
    let xmm = |root: &str| read_bits(root, 128);
    function(vec![block(
        0,
        &[],
        vec![
            call(CallConvention::SysvAmd64, None),
            Effect::Write {
                destination: crate::decompile::ssa_build::tests::location("xmm2", 0, 128),
                value: Value::X86Intrinsic {
                    op: X86IntrinsicOp::Lanes {
                        lanes: X86LaneOp::CompareEqual,
                        lane: 32,
                    },
                    operands: vec![xmm("xmm2"), xmm(second)],
                },
                zero_extend_upper: false,
            },
            Effect::Write {
                destination: crate::decompile::ssa_build::tests::memory(based("rsp", 0), 128),
                value: xmm("xmm2"),
                zero_extend_upper: false,
            },
            ret(),
        ],
    )])
}

#[test]
fn compare_equal_of_a_register_with_itself_is_all_ones() {
    let (now, before) = both(&compare_equal("xmm2"), "elf");
    assert!(!now.contains("unknown_xmm2"), "{now}");
    assert!(before.contains("unknown_xmm2"), "{before}");
}

#[test]
fn compare_equal_of_two_registers_reads_both() {
    let (now, _) = both(&compare_equal("xmm3"), "elf");
    assert!(now.contains("unknown_xmm2"), "{now}");
}

/// The callee at 0x9000 takes one argument.
struct TakesOne;

impl crate::decompile::calls::CalleeSource for TakesOne {
    fn prototype(
        &self,
        callee: &crate::decompile::calls::Callee<'_>,
    ) -> Option<crate::decompile::calls::Prototype> {
        matches!(callee, crate::decompile::calls::Callee::Address(0x9000)).then_some(
            crate::decompile::calls::Prototype {
                parameters: 1,
                variadic: false,
                row: 7,
            },
        )
    }
}

/// After a call, `sil` is written over what the call left in RSI on one
/// side of a branch and all of ESI on the other; the join is stored by its
/// low byte and is a candidate argument of a call that takes one argument.
fn byte_past_the_shown_arguments() -> FunctionIr {
    function(vec![
        block(
            0,
            &[0x10, 0x20],
            vec![
                call(CallConvention::SysvAmd64, None),
                write("rdi", constant(5)),
                crate::decompile::ssa_build::tests::compare(load(based("rsp", 8)), constant(0)),
                branch(0x20, Some("e")),
            ],
        ),
        block(
            0x10,
            &[0x30],
            vec![set_low_byte("rsi", 1), branch(0x30, None)],
        ),
        block(
            0x20,
            &[0x30],
            vec![write("rsi", constant(7)), branch(0x30, None)],
        ),
        block(
            0x30,
            &[],
            vec![
                store(based("rsp", 0), read_bits("rsi", 8)),
                call(CallConvention::SysvAmd64, None),
                ret(),
            ],
        ),
    ])
}

#[test]
fn a_kept_upper_part_no_shown_argument_reads_leaves_the_text() {
    let print = |profile: &'static SemanticProfile| {
        text(&crate::decompile::pipeline::native(
            byte_past_the_shown_arguments(),
            Some(side("elf", "x86_64")),
            profile,
            &crate::decompile::ssa_build::BuildOptions {
                call_results: true,
                ..crate::decompile::ssa_build::BuildOptions::default()
            },
            &TakesOne,
        ))
    };
    let now = print(profile::current());
    let before = print(profile::before_unread_unknown_bits());
    assert!(!now.contains("unknown_rsi"), "{now}");
    assert!(now.contains("sub_9000(5);"), "{now}");
    assert!(before.contains("unknown_rsi"), "{before}");
}

#[test]
fn a_kept_upper_part_an_inferred_argument_shows_stays() {
    // Without the prototype the call shows RSI, written last before it,
    // whole: the unknown upper part is read.
    let output = run_profile(
        &byte_past_the_shown_arguments(),
        Some(side("elf", "x86_64")),
        profile::current(),
    );
    assert!(text(&output).contains("unknown_rsi"), "{}", text(&output));
}

#[test]
fn a_join_with_an_unwritten_call_left_path_keeps_the_unknown() {
    // One side writes `dl = 1` over what the call left in RDX; the other
    // side leaves RDX untouched. The join is not narrow on every path, so
    // the call argument still demands the whole register.
    let ir = function(vec![
        block(
            0,
            &[0x10, 0x20],
            vec![
                call(CallConvention::MicrosoftX64, None),
                write("rcx", constant(3)),
                crate::decompile::ssa_build::tests::compare(load(based("rsp", 8)), constant(0)),
                branch(0x20, Some("e")),
            ],
        ),
        block(
            0x10,
            &[0x30],
            vec![set_low_byte("rdx", 1), branch(0x30, None)],
        ),
        block(0x20, &[0x30], vec![branch(0x30, None)]),
        block(
            0x30,
            &[],
            vec![
                store(based("rsp", 0), read_bits("rdx", 8)),
                call(CallConvention::MicrosoftX64, None),
                ret(),
            ],
        ),
    ]);
    let (now, _) = both(&ir, "pe");
    assert!(now.contains("unknown_rdx"), "{now}");
}

#[test]
fn a_16_bit_result_over_what_a_call_left_reads_no_unknown_bit() {
    let make = |stored: bool| {
        let copy = Effect::Write {
            destination: crate::decompile::ssa_build::tests::location("rax", 0, 32),
            value: read_bits("rcx", 32),
            zero_extend_upper: true,
        };
        let mut effects = vec![
            call(CallConvention::SysvAmd64, None),
            set_low_bits("rcx", 16, 0x1234),
        ];
        if stored {
            effects.push(store(based("rsp", 0), read("rcx")));
        }
        effects.extend([copy, ret()]);
        function(vec![block(0, &[], effects)])
    };
    let (now, before) = both(&make(false), "elf");
    assert!(!now.contains("unknown_rcx"), "{now}");
    assert!(before.contains("unknown_rcx"), "{before}");
    let (stored_now, _) = both(&make(true), "elf");
    assert!(stored_now.contains("unknown_rcx"), "{stored_now}");
}

#[test]
fn a_byte_write_over_an_unmodeled_unknown_keeps_the_unknown() {
    // An unknown left by an unmodeled instruction (not a call) may hold
    // meaningful upper bits: writing its low byte before a return does not
    // make it narrow.
    let copy = Effect::Write {
        destination: crate::decompile::ssa_build::tests::location("rax", 0, 32),
        value: read_bits("rcx", 32),
        zero_extend_upper: true,
    };
    let ir = function(vec![IrBlock {
        start: 0,
        successors: Vec::new(),
        instructions: vec![
            instruction(
                0,
                LiftStatus::Partial,
                vec![Effect::Opaque {
                    reason: "test unmodeled".into(),
                }],
            ),
            instruction(1, LiftStatus::Exact, vec![set_low_byte("rcx", 1)]),
            instruction(2, LiftStatus::Exact, vec![copy]),
            instruction(3, LiftStatus::Exact, vec![ret()]),
        ],
    }]);
    let (now, _) = both(&ir, "elf");
    assert!(now.contains("unknown_rcx"), "{now}");
}

#[test]
fn decrement_flags_respect_carry_readers_and_ignore_non_carry_readers() {
    let make = |code: &str| {
        function(vec![block(
            0,
            &[],
            vec![
                call(CallConvention::SysvAmd64, None),
                write("rdi", load(based("rsp", 8))),
                Effect::Flags {
                    op: BinaryOp::Subtract,
                    rule: FlagRule::X86Decrement,
                    left: read("rdi"),
                    right: constant(1),
                    bits: 64,
                },
                Effect::Write {
                    destination: crate::decompile::ssa_build::tests::location("rax", 0, 8),
                    value: Value::Select {
                        condition: SelectCondition::X86 { code: code.into() },
                        when_true: Box::new(Value::Constant { value: 1, bits: 8 }),
                        when_false: Box::new(Value::Constant { value: 0, bits: 8 }),
                        bits: 8,
                    },
                    zero_extend_upper: false,
                },
                write("rax", read_bits("rax", 8)),
                ret(),
            ],
        )])
    };
    let (now_o, before_o) = both(&make("o"), "elf");
    assert!(!now_o.contains("unknown_flags"), "{now_o}");
    assert!(before_o.contains("unknown_flags"), "{before_o}");
    // `setbe` reads CF | ZF, so the carry kept from before the `dec` stays.
    let (now_be, _) = both(&make("be"), "elf");
    assert!(now_be.contains("unknown_flags"), "{now_be}");
}

#[test]
fn a_call_shown_as_question_mark_keeps_its_candidate_argument_unknowns() {
    // Call 2 has no prototype and no written argument register, so it shows
    // `(?)`. An unknown in RDI kept by a narrow write on one branch must not
    // be zeroed into turning `(?)` into inferred arguments.
    let ir = function(vec![
        block(
            0,
            &[0x10, 0x20],
            vec![
                call(CallConvention::SysvAmd64, None),
                crate::decompile::ssa_build::tests::compare(load(based("rsp", 8)), constant(0)),
                branch(0x20, Some("e")),
            ],
        ),
        block(
            0x10,
            &[0x30],
            vec![set_low_byte("rdi", 1), branch(0x30, None)],
        ),
        block(
            0x20,
            &[0x30],
            vec![write("rdi", constant(7)), branch(0x30, None)],
        ),
        block(
            0x30,
            &[],
            vec![
                store(based("rsp", 0), read_bits("rdi", 8)),
                call(CallConvention::SysvAmd64, None),
                ret(),
            ],
        ),
    ]);
    let (now, before) = both(&ir, "elf");
    assert_eq!(
        now.matches("(/* unknown arguments */)").count(),
        before.matches("(?)").count(),
        "now:\n{now}\nbefore:\n{before}"
    );
}

#[test]
fn bitwise_and_with_a_zero_extended_byte_demands_no_upper_unknown_bits() {
    // `eax = (uint32_t)(uint8_t)rdi` (bits 8..31 provably zero) `&`
    // `(uint32_t)((unknown_rdx & ~0xff) | 1)`: bits 8..63 of `unknown_rdx`
    // are masked to zero and never observed.
    let make = |narrow_left: bool| {
        let left_val = if narrow_left {
            Value::Extend {
                value: Box::new(read_bits("rdi", 8)),
                bits: 32,
                signed: false,
            }
        } else {
            read_bits("rdi", 32)
        };
        function(vec![block(
            0,
            &[],
            vec![
                call(CallConvention::MicrosoftX64, None),
                set_low_byte("rdx", 1),
                Effect::Write {
                    destination: crate::decompile::ssa_build::tests::location("rax", 0, 32),
                    value: Value::Binary {
                        op: BinaryOp::And,
                        left: Box::new(left_val),
                        right: Box::new(read_bits("rdx", 32)),
                        bits: 32,
                    },
                    zero_extend_upper: true,
                },
                ret(),
            ],
        )])
    };
    let (now, before) = both(&make(true), "pe");
    assert!(!now.contains("unknown_rdx"), "{now}");
    assert!(before.contains("unknown_rdx"), "{before}");
    // When the left operand can have nonzero upper bits, bits 8..31 of
    // `unknown_rdx` are observed and must stay unknown.
    let (wide_now, _) = both(&make(false), "pe");
    assert!(wide_now.contains("unknown_rdx"), "{wide_now}");
}

#[test]
fn chained_increments_without_carry_read_no_earlier_flags() {
    let make = |second_cc: &str| {
        function(vec![block(
            0,
            &[],
            vec![
                call(CallConvention::SysvAmd64, None),
                write("rdi", load(based("rsp", 8))),
                Effect::Flags {
                    op: BinaryOp::Add,
                    rule: FlagRule::X86Increment,
                    left: read("rdi"),
                    right: constant(1),
                    bits: 64,
                },
                Effect::Write {
                    destination: crate::decompile::ssa_build::tests::location("rsi", 0, 8),
                    value: Value::Select {
                        condition: SelectCondition::X86 { code: "le".into() },
                        when_true: Box::new(Value::Constant { value: 1, bits: 8 }),
                        when_false: Box::new(Value::Constant { value: 0, bits: 8 }),
                        bits: 8,
                    },
                    zero_extend_upper: false,
                },
                Effect::Flags {
                    op: BinaryOp::Add,
                    rule: FlagRule::X86Increment,
                    left: load(based("rsp", 16)),
                    right: constant(1),
                    bits: 64,
                },
                Effect::Write {
                    destination: crate::decompile::ssa_build::tests::location("rax", 0, 8),
                    value: Value::Select {
                        condition: SelectCondition::X86 {
                            code: second_cc.into(),
                        },
                        when_true: Box::new(Value::Constant { value: 1, bits: 8 }),
                        when_false: Box::new(Value::Constant { value: 0, bits: 8 }),
                        bits: 8,
                    },
                    zero_extend_upper: false,
                },
                store(based("rsp", 0), read_bits("rsi", 8)),
                write("rax", read_bits("rax", 8)),
                ret(),
            ],
        )])
    };
    let (now, before) = both(&make("le"), "elf");
    assert!(!now.contains("unknown_flags"), "{now}");
    assert!(before.contains("unknown_flags"), "{before}");
    // If the second `inc`'s condition reads CF, the carry passes through
    // both `inc` instructions from the call's unknown flags.
    let (carry_now, _) = both(&make("b"), "elf");
    assert!(carry_now.contains("unknown_flags"), "{carry_now}");
}

#[test]
fn byte_argument_joined_with_zero_extended_byte_load_reads_no_unknown_bit() {
    let make = |load_bits: u16| {
        let loaded = Value::Extend {
            value: Box::new(Value::Read {
                location: Box::new(crate::decompile::ssa_build::tests::memory(
                    based("rsp", 16),
                    load_bits,
                )),
            }),
            bits: 64,
            signed: false,
        };
        function(vec![
            block(
                0,
                &[0x10, 0x20],
                vec![
                    call(CallConvention::SysvAmd64, None),
                    write("rdi", constant(3)),
                    crate::decompile::ssa_build::tests::compare(load(based("rsp", 8)), constant(0)),
                    branch(0x20, Some("e")),
                ],
            ),
            block(
                0x10,
                &[0x30],
                vec![set_low_byte("rsi", 0xa), branch(0x30, None)],
            ),
            block(
                0x20,
                &[0x30],
                vec![write("rsi", loaded), branch(0x30, None)],
            ),
            block(
                0x30,
                &[],
                vec![
                    store(based("rsp", 0), read_bits("rsi", 8)),
                    call(CallConvention::SysvAmd64, None),
                    ret(),
                ],
            ),
        ])
    };
    let (now8, before8) = both(&make(8), "elf");
    assert!(!now8.contains("unknown_rsi"), "{now8}");
    assert!(before8.contains("unknown_rsi"), "{before8}");
    // Joining an 8-bit partial write with a 16-bit zero-extended load makes
    // the argument 16 bits wide, so bits 8..15 of `unknown_rsi` are demanded.
    let (now16, _) = both(&make(16), "elf");
    assert!(now16.contains("unknown_rsi"), "{now16}");
}

#[test]
fn go_setl_return_over_call_left_rdx() {
    let copy = Effect::Write {
        destination: crate::decompile::ssa_build::tests::location("rax", 0, 32),
        value: read_bits("rdx", 32),
        zero_extend_upper: true,
    };
    let ir = function(vec![block(
        0,
        &[],
        vec![
            call(CallConvention::GoInternalAmd64, None),
            Effect::Flags {
                op: BinaryOp::And,
                rule: FlagRule::X86Logic,
                left: read("rax"),
                right: read("rax"),
                bits: 64,
            },
            Effect::Write {
                destination: crate::decompile::ssa_build::tests::location("rdx", 0, 8),
                value: Value::Select {
                    condition: SelectCondition::X86 { code: "l".into() },
                    when_true: Box::new(Value::Constant { value: 1, bits: 8 }),
                    when_false: Box::new(Value::Constant { value: 0, bits: 8 }),
                    bits: 8,
                },
                zero_extend_upper: false,
            },
            copy,
            ret(),
        ],
    )]);
    let (now, before) = both(&ir, "elf");
    assert!(
        !now.contains("unknown_rdx"),
        "now:\n{now}\nbefore:\n{before}"
    );
    assert!(before.contains("unknown_rdx"), "{before}");
}
