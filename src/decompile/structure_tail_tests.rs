//! Indirect jumps that leave the function as tail calls.

use crate::decompile::emit::tests::{check_citations, check_traces, run, side, text};
use crate::decompile::ssa_build::tests::{
    absolute, add, block, call, constant, function, read, write,
};
use crate::ir::{CallConvention, ControlTarget, Effect, FunctionIr, Location, Value};

/// `jmp [address]`, a jump through a fixed slot.
fn jump_through(address: u64) -> Effect {
    Effect::Branch {
        target: ControlTarget::Indirect {
            value: Value::Read {
                location: Box::new(Location::Memory {
                    address: absolute(address),
                    bits: 64,
                }),
            },
        },
        condition: None,
    }
}

/// `jmp rax`.
fn jump_to(root: &str) -> Effect {
    Effect::Branch {
        target: ControlTarget::Indirect { value: read(root) },
        condition: None,
    }
}

/// `rdi = rsi; jmp [0x9000]`: a stub that forwards to a slot's function.
fn slot_stub() -> FunctionIr {
    function(vec![block(
        0,
        &[],
        vec![write("rdi", read("rsi")), jump_through(0x9000)],
    )])
}

#[test]
fn a_jump_through_a_fixed_slot_with_the_entry_stack_is_a_tail_call() {
    let ir = slot_stub();
    let output = run(&ir, Some(side("elf", "x86_64")));
    let text = text(&output);
    assert!(text.contains("/* tail call */"), "{text}");
    // Bracketed whole: `return ((*p)(args));`.
    assert!(text.contains("return ((*"), "{text}");
    assert!(!text.contains("__jump_indirect"), "{text}");
    // The jump's own state reaches the callee: rdi holds rsi.
    assert!(text.contains("(rsi"), "{text}");
    assert_eq!(check_traces("slot_stub", &ir, &output), 6);
    check_citations("slot_stub", &output);
}

#[test]
fn a_jump_to_what_a_call_returned_stays_an_indirect_jump() {
    // A delay-load thunk: the resolver's result is the function to run.
    let ir = function(vec![block(
        0,
        &[],
        vec![call(CallConvention::MicrosoftX64, Some(1)), jump_to("rax")],
    )]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    assert!(text.contains("__jump_indirect"), "{text}");
    assert!(!text.contains("tail call"), "{text}");
}
#[test]
fn a_jump_with_a_frame_of_its_own_stays_an_indirect_jump() {
    // rsp is 8 below its entry value at the jump: not a tail call.
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rsp", add(read("rsp"), constant(u64::MAX - 7))),
            jump_through(0x9000),
        ],
    )]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let text = text(&output);
    assert!(text.contains("__jump_indirect"), "{text}");
    assert!(!text.contains("tail call"), "{text}");
}

#[test]
fn a_jump_through_a_table_entry_stays_an_indirect_jump() {
    // `jmp [0x5000 + rcx * 8]`: maybe a switch whose table is unknown.
    let ir = function(vec![block(
        0,
        &[],
        vec![Effect::Branch {
            target: ControlTarget::Indirect {
                value: Value::Read {
                    location: Box::new(Location::Memory {
                        address: crate::ir::EffectiveAddress::from(
                            crate::ir::EffectiveAddressParts {
                                index: Some(crate::decompile::ssa_build::tests::slice(
                                    "rcx", 0, 64,
                                )),
                                scale: 8,
                                displacement: 0x5000,
                                absolute: None,
                                ..absolute(0).into_parts()
                            },
                        ),
                        bits: 64,
                    }),
                },
            },
            condition: None,
        }],
    )]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let text = text(&output);
    assert!(text.contains("__jump_indirect"), "{text}");
}

#[test]
fn an_aarch64_jump_with_the_link_register_set_to_a_constant_stays_an_indirect_jump() {
    // `ldr x0, [x1]; adr x30, 0x40; br x16`: the target returns to 0x40, inside this
    // function, not to the caller (Arm ARM: RET branches to X30). That is
    // a call, not a tail call.
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write(
                "x0",
                Value::Read {
                    location: Box::new(Location::Memory {
                        address: crate::decompile::ssa_build::tests::based("x1", 0),
                        bits: 64,
                    }),
                },
            ),
            write("x30", constant(0x40)),
            jump_to("x16"),
        ],
    )]);
    let output = run(&ir, Some(side("elf", "aarch64")));
    let text = text(&output);
    assert!(text.contains("__jump_indirect"), "{text}");
    assert!(!text.contains("tail call"), "{text}");
}

#[test]
fn an_aarch64_jump_with_the_entry_link_register_is_a_tail_call() {
    // `x0 = [x1]; br x16` leaves X30 and SP as they came: the target
    // returns straight to the caller.
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write(
                "x0",
                Value::Read {
                    location: Box::new(Location::Memory {
                        address: crate::decompile::ssa_build::tests::based("x1", 0),
                        bits: 64,
                    }),
                },
            ),
            jump_to("x16"),
        ],
    )]);
    let output = run(&ir, Some(side("elf", "aarch64")));
    let text = text(&output);
    assert!(text.contains("/* tail call */"), "{text}");
    assert!(!text.contains("__jump_indirect"), "{text}");
    assert_eq!(check_traces("aarch64 tail jump", &ir, &output), 6);
}

#[test]
fn a_jump_through_a_pointer_argument_is_a_tail_call() {
    // `rdi = [rdi]; jmp rsi` with the entry stack: a call of the function
    // rsi points to.
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write(
                "rdi",
                Value::Read {
                    location: Box::new(Location::Memory {
                        address: crate::decompile::ssa_build::tests::based("rdi", 0),
                        bits: 64,
                    }),
                },
            ),
            jump_to("rsi"),
        ],
    )]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let text = text(&output);
    assert!(text.contains("/* tail call */"), "{text}");
    assert_eq!(check_traces("pointer_argument", &ir, &output), 6);
}

/// `autia x16, x17`: authenticate X16 into itself.
fn authenticate_x16() -> Effect {
    use crate::decompile::ssa_build::tests::slice;
    Effect::Aarch64PointerAuth {
        op: crate::ir::Aarch64PacOp::Authenticate,
        key: crate::ir::Aarch64PacKey::Ia,
        pointer: read("x16"),
        modifier: Some(Box::new(read("x17"))),
        modifier2: None,
        destination: Some(slice("x16", 0, 64)),
    }
}

/// `ldr x16, [0x9000]`, then `autia x16, x17` `count` times, then `br x16`.
fn authenticated_jump(count: usize) -> FunctionIr {
    let mut effects = vec![write(
        "x16",
        Value::Read {
            location: Box::new(Location::Memory {
                address: absolute(0x9000),
                bits: 64,
            }),
        },
    )];
    effects.extend((0..count).map(|_| authenticate_x16()));
    effects.push(jump_to("x16"));
    function(vec![block(0, &[], effects)])
}

#[test]
fn a_chain_of_authentications_before_a_jump_is_followed_to_a_bounded_depth() {
    // Finding 2-P1: the judgement of the jump's target followed one
    // authentication per stack frame.
    const PROBE: &str = "structure_tail::tail_target";
    for count in [1_usize, 16, 17, 200, 5_000] {
        let ir = authenticated_jump(count);
        crate::recursion_probe::reset(PROBE);
        let output = run(&ir, Some(side("macho", "aarch64")));
        let depth = crate::recursion_probe::max(PROBE);
        let text = text(&output);
        assert_eq!(depth, 1, "{count} authentications: {depth} frames");
        if count <= 16 {
            assert!(text.contains("/* tail call */"), "{count}: {text}");
        } else {
            // Past the limit the jump is not judged: it stays an explicit
            // indirect jump.
            assert!(!text.contains("tail call"), "{count}");
            assert!(text.contains("__jump_indirect"), "{count}");
        }
    }
}

/// A Microsoft x64 resolver thunk: the argument registers spilled to the
/// home space, `rsp -= 0x28`, a call, the registers reloaded, `rsp +=
/// 0x28` and `jmp rax`. `between` stands after the call.
fn resolver_thunk(argument: Value, between: Vec<Effect>) -> FunctionIr {
    use crate::decompile::ssa_build::tests::{based, load, store};
    let arguments = ["rcx", "rdx", "r8", "r9"];
    let mut effects: Vec<Effect> = arguments
        .iter()
        .enumerate()
        .map(|(index, root)| store(based("rsp", 8 + 8 * index as i64), read(root)))
        .collect();
    effects.push(write("rsp", add(read("rsp"), constant(u64::MAX - 0x27))));
    effects.push(write("rcx", argument));
    effects.push(call(CallConvention::MicrosoftX64, Some(1)));
    effects.extend(between);
    effects.extend(
        arguments
            .iter()
            .enumerate()
            .map(|(index, root)| write(root, load(based("rsp", 0x30 + 8 * index as i64)))),
    );
    effects.push(write("rsp", add(read("rsp"), constant(0x28))));
    effects.push(jump_to("rax"));
    function(vec![block(0, &[], effects)])
}

#[test]
fn a_resolver_thunk_that_reloads_its_spilled_arguments_tail_calls_the_result() {
    let ir = resolver_thunk(constant(0x5000), Vec::new());
    let output = crate::decompile::emit::tests::run_profile(
        &ir,
        Some(side("pe", "x86_64")),
        crate::decompile::profile::current(),
    );
    let text = text(&output);
    // The entry values pass on untouched: the callee takes what the
    // caller passed, which the text does not know (valid-C layer: a
    // comment, and the target called through a function pointer).
    assert!(
        text.contains("((uint64_t (*)())v1)(/* unknown arguments */)); /* tail call */"),
        "{text}"
    );
    assert!(!text.contains("__jump_indirect"), "{text}");
    // The spills nothing printed reads are saves the header names.
    assert!(!text.contains("rsp + 8"), "{text}");
    assert!(
        text.contains("saves of rcx, rdx, r8, r9 not shown"),
        "{text}"
    );
    assert!(check_traces("resolver_thunk", &ir, &output) > 0);
    // Before the use-types layer the jump stays as it is.
    let before = crate::decompile::emit::tests::run_profile(
        &ir,
        Some(side("pe", "x86_64")),
        crate::decompile::profile::without_use_types(crate::decompile::profile::current()),
    );
    let before = crate::decompile::emit::tests::text(&before);
    assert!(before.contains("__jump_indirect"), "{before}");
}

#[test]
fn a_resolver_thunk_whose_slots_may_change_stays_an_indirect_jump() {
    use crate::decompile::ssa_build::tests::{based, store};
    let current = crate::decompile::profile::current();
    // The resolver is given an address of the frame: it may write the slots.
    let given = resolver_thunk(add(read("rsp"), constant(0x30)), Vec::new());
    // A store between the call and the reloads writes a slot.
    let written = resolver_thunk(
        constant(0x5000),
        vec![store(based("rsp", 0x38), constant(7))],
    );
    for ir in [given, written] {
        let output =
            crate::decompile::emit::tests::run_profile(&ir, Some(side("pe", "x86_64")), current);
        let text = text(&output);
        assert!(text.contains("__jump_indirect"), "{text}");
        assert!(!text.contains("tail call"), "{text}");
    }
}

/// `ldr x8, [x0, x1, lsl #3]; ldr x8, [x8, #0x30]; ldr x16, [x8, #0x18];
/// br x16`, or with `table` `ldr x16, [x0, x1, lsl #3]; br x16`.
fn object_slot_jump(table: bool) -> FunctionIr {
    use crate::decompile::ssa_build::tests::based;
    let indexed = |root: &str| {
        crate::ir::EffectiveAddress::from(crate::ir::EffectiveAddressParts {
            index: Some(crate::decompile::ssa_build::tests::slice("x1", 0, 64)),
            scale: 8,
            ..based(root, 0).into_parts()
        })
    };
    let load = |address| Value::Read {
        location: Box::new(Location::Memory { address, bits: 64 }),
    };
    let effects = if table {
        vec![write("x16", load(indexed("x0"))), jump_to("x16")]
    } else {
        vec![
            write("x8", load(indexed("x0"))),
            write("x8", load(based("x8", 0x30))),
            write("x16", load(based("x8", 0x18))),
            jump_to("x16"),
        ]
    };
    function(vec![block(0, &[], effects)])
}

/// Under semantic profile bit 70 a jump through an object's method slot,
/// the object an element of an array, is a tail call; before it the
/// array's index made it a jump through a table. A jump through an entry
/// of a table of code pointers stays an indirect jump under both.
#[test]
fn a_jump_through_a_method_slot_of_an_array_element_is_a_tail_call_under_bit_70() {
    use crate::decompile::emit::tests::run_profile;
    use crate::decompile::profile;
    let slot = object_slot_jump(false);
    let after = text(&run_profile(
        &slot,
        Some(side("macho", "aarch64")),
        profile::current(),
    ));
    let before = text(&run_profile(
        &slot,
        Some(side("macho", "aarch64")),
        profile::before_tail_pointers(),
    ));
    assert!(after.contains("/* tail call */"), "{after}");
    assert!(!after.contains("__jump_indirect"), "{after}");
    assert!(before.contains("__jump_indirect"), "{before}");
    let table = object_slot_jump(true);
    for semantic in [profile::current(), profile::before_tail_pointers()] {
        let text = text(&run_profile(
            &table,
            Some(side("macho", "aarch64")),
            semantic,
        ));
        assert!(text.contains("__jump_indirect"), "{text}");
    }
}

/// Bit 70's walk takes no index from a join that no loop steps through:
/// `x8` is the entry X0 or X1 + 0x10, as a branch chose, and the method
/// slot it points to is a tail call; before the bit any join of values
/// other than loads was taken for a loop's index. A join that a loop's
/// increment reaches (`x8 += 8` until the flags say stop) stays an index
/// under both.
#[test]
fn a_join_no_loop_steps_is_no_index_under_bit_70() {
    use crate::decompile::emit::tests::run_profile;
    use crate::decompile::profile;
    use crate::decompile::ssa_build::tests::{based, branch};
    let load = |address| Value::Read {
        location: Box::new(Location::Memory { address, bits: 64 }),
    };
    let jump_through_x8 = || vec![write("x16", load(based("x8", 0x18))), jump_to("x16")];
    let joined = function(vec![
        block(0, &[4, 8], vec![branch(8, Some("eq"))]),
        block(4, &[0xc], vec![write("x8", read("x0"))]),
        block(
            8,
            &[0xc],
            vec![write("x8", add(read("x1"), constant(0x10)))],
        ),
        block(0xc, &[], jump_through_x8()),
    ]);
    let stepped = function(vec![
        block(0, &[4], vec![write("x8", read("x0"))]),
        block(
            4,
            &[4, 8],
            vec![
                write("x8", add(read("x8"), constant(8))),
                branch(4, Some("ne")),
            ],
        ),
        block(8, &[], jump_through_x8()),
    ]);
    let run = |ir: &FunctionIr, semantic| {
        text(&run_profile(ir, Some(side("macho", "aarch64")), semantic))
    };
    let after = run(&joined, profile::current());
    assert!(after.contains("/* tail call */"), "{after}");
    assert!(!after.contains("__jump_indirect"), "{after}");
    let before = run(&joined, profile::before_tail_pointers());
    assert!(before.contains("__jump_indirect"), "{before}");
    for semantic in [profile::current(), profile::before_tail_pointers()] {
        let text = run(&stepped, semantic);
        assert!(text.contains("__jump_indirect"), "{text}");
    }
}

/// `count` diamonds after each other, each joining `values` (what the
/// block before them made of `values`) with their successors. Returns the
/// joins of the last one.
fn diamonds(
    sketch: &mut crate::decompile::rules::tests::Sketch,
    count: usize,
    mut values: Vec<crate::decompile::hir::ValueId>,
    round: impl Fn(&mut crate::decompile::rules::tests::Sketch, &mut Vec<u32>),
) -> Vec<crate::decompile::hir::ValueId> {
    use crate::decompile::hir::{Class, Op};
    let one = sketch.k(1, 64);
    for level in 0..count as u32 {
        round(sketch, &mut values);
        for value in &mut values {
            let stepped = sketch.bin(crate::ir::BinaryOp::Add, *value, one, 64);
            let var = sketch.var(
                crate::ssa::Variable::Register {
                    root: format!("j{level}"),
                },
                64,
                Class::Int,
            );
            *value = sketch.op(
                Op::Phi {
                    var,
                    inputs: Box::new([(0, *value), (1, stepped)]),
                },
                64,
            );
        }
    }
    values
}

#[test]
fn a_reading_follows_one_operand_of_an_addition() {
    use super::{MAX_FOLD_STEPS, ReadJoins, Reading, entry_offset_with};
    use crate::ir::BinaryOp;
    let mut sketch = crate::decompile::rules::tests::Sketch::new();
    let start = vec![sketch.int(64), sketch.int(64), sketch.int(64)];
    let sp = sketch.var(
        crate::ssa::Variable::Register { root: "rsp".into() },
        64,
        crate::decompile::hir::Class::Int,
    );
    // Four rounds of `t = a; a += b; b += c; c += t`, then the join.
    let ends = diamonds(&mut sketch, 4, start, |sketch, values| {
        for _ in 0..8 {
            let first = values[0];
            values[0] = sketch.bin(BinaryOp::Add, first, values[1], 64);
            values[1] = sketch.bin(BinaryOp::Add, values[1], values[2], 64);
            values[2] = sketch.bin(BinaryOp::Add, values[2], first, 64);
        }
    });
    for joins in [false, true] {
        for &end in &ends {
            let mut read = ReadJoins::new(true);
            let mut reading = Reading::new(joins.then_some(&mut read));
            let offset = entry_offset_with(&sketch.function, end, sp, 0, &mut reading);
            assert_eq!(offset, None);
            let steps = MAX_FOLD_STEPS - reading.steps;
            assert!(steps < 64, "{steps} steps, joins {joins}");
        }
    }
}

#[test]
fn a_reading_reads_a_join_without_an_offset_once() {
    use super::{MAX_STACK_JOINS, ReadJoins, Reading, entry_offset_with};
    let mut sketch = crate::decompile::rules::tests::Sketch::new();
    let start = vec![sketch.int(64)];
    let sp = sketch.var(
        crate::ssa::Variable::Register { root: "rsp".into() },
        64,
        crate::decompile::hir::Class::Int,
    );
    let end = diamonds(&mut sketch, 12, start, |_, _| {})[0];
    let mut read = ReadJoins::new(true);
    let mut reading = Reading::new(Some(&mut read));
    let offset = entry_offset_with(&sketch.function, end, sp, 0, &mut reading);
    assert_eq!(offset, None);
    let left = reading.joins.map(|joins| joins.budget);
    assert_eq!(left, Some(MAX_STACK_JOINS - 12));
}

#[test]
fn a_judgement_reads_on_from_the_joins_it_has_read() {
    use crate::decompile::hir::{Class, Op, RetLoc};
    use crate::decompile::rules::tests::Sketch;
    use crate::decompile::tail_entry::EntryState;
    use crate::ir::{BinaryOp, CallConvention};
    let mut sketch = Sketch::new();
    let mut register = |root: &str| {
        let variable = crate::ssa::Variable::Register { root: root.into() };
        sketch.var(variable, 64, Class::Int)
    };
    let (sp, rbx, joined) = (register("rsp"), register("rbx"), register("rcx"));
    let memory = sketch.var(crate::ssa::Variable::Memory, 0, Class::Mem);
    let entry = sketch.op(Op::LiveIn(sp), 64);
    let kept = sketch.op(Op::LiveIn(rbx), 64);
    let before = sketch.op(Op::LiveIn(memory), 0);
    let eight = sketch.k(8, 64);
    let slot = sketch.bin(BinaryOp::Subtract, entry, eight, 64);
    let saved = sketch.op(
        Op::Store {
            mem_in: before,
            addr: slot,
            v: kept,
        },
        0,
    );
    let reload = sketch.op(
        Op::Load {
            mem: saved,
            addr: slot,
        },
        64,
    );
    // The value reloaded once, saved again and reloaded from there.
    let sixteen = sketch.k(16, 64);
    let lower = sketch.bin(BinaryOp::Subtract, entry, sixteen, 64);
    let saved_again = sketch.op(
        Op::Store {
            mem_in: saved,
            addr: lower,
            v: reload,
        },
        0,
    );
    let reloaded_again = sketch.op(
        Op::Load {
            mem: saved_again,
            addr: lower,
        },
        64,
    );
    let holds = |sketch: &Sketch, value, pointer_tails: bool| {
        let convention = CallConvention::SysvAmd64;
        let joins = std::cell::RefCell::new(super::ReadJoins::new(pointer_tails));
        EntryState::new(&sketch.function, convention, usize::from(rbx) + 1, &joins)
            .preserved_kept(&[(RetLoc::Live(rbx), value)], convention)
    };
    let kept = |sketch: &Sketch, pointer_tails| holds(sketch, reload, pointer_tails);
    // Without the rule one save is followed, and no address through a join.
    assert!(kept(&sketch, false));
    assert!(holds(&sketch, reloaded_again, true));
    assert!(!holds(&sketch, reloaded_again, false));
    let join = |sketch: &mut Sketch, address| {
        let inputs = Box::new([(0, address), (1, address)]);
        let var = joined;
        sketch.op(Op::Phi { var, inputs }, 64)
    };
    let mut address = join(&mut sketch, slot);
    assert!(kept(&sketch, true));
    assert!(!kept(&sketch, false));
    // More joins of the slot's address after each other than one reading
    // may read.
    for _ in 0..100 {
        address = join(&mut sketch, address);
    }
    assert!(kept(&sketch, true));
    // Joined with another value, the address is out of sight.
    let other = sketch.int(64);
    let inputs = Box::new([(0, address), (1, other)]);
    let var = joined;
    sketch.op(Op::Phi { var, inputs }, 64);
    assert!(!kept(&sketch, true));
}

/// The stack pointer of a [`Sketch`] and its entry value.
fn stack(
    sketch: &mut crate::decompile::rules::tests::Sketch,
) -> (crate::decompile::hir::VarId, crate::decompile::hir::ValueId) {
    let variable = crate::ssa::Variable::Register { root: "rsp".into() };
    let sp = sketch.var(variable, 64, crate::decompile::hir::Class::Int);
    (sp, sketch.op(crate::decompile::hir::Op::LiveIn(sp), 64))
}

#[test]
fn a_constant_may_stand_on_either_side() {
    use super::entry_offset;
    use crate::ir::BinaryOp;
    let mut sketch = crate::decompile::rules::tests::Sketch::new();
    let (sp, entry) = stack(&mut sketch);
    let eight = sketch.k(8, 64);
    let right = sketch.bin(BinaryOp::Add, entry, eight, 64);
    let left = sketch.bin(BinaryOp::Add, eight, entry, 64);
    let neither = sketch.bin(BinaryOp::Add, entry, entry, 64);
    let read = |id| entry_offset(&sketch.function, id, sp, 0);
    assert_eq!(read(right), Some(8));
    assert_eq!(read(left), Some(8));
    assert_eq!(read(neither), None);
}

#[test]
fn every_value_visited_is_charged() {
    use super::{Reading, constant, entry_offset_with};
    use crate::ir::BinaryOp;
    let mut sketch = crate::decompile::rules::tests::Sketch::new();
    let (sp, entry) = stack(&mut sketch);
    // Each sum uses the one before it twice: 2^20 values to visit.
    let mut sum = sketch.k(1, 64);
    let mut sums = vec![sum];
    for _ in 0..20 {
        sum = sketch.bin(BinaryOp::Add, sum, sum, 64);
        sums.push(sum);
    }
    assert_eq!(constant(&sketch.function, sums[4], 0), Some(16));
    assert_eq!(constant(&sketch.function, sum, 0), None);
    // Three values: the sum, its constant and the entry value.
    let eight = sketch.k(8, 64);
    let slot = sketch.bin(BinaryOp::Add, entry, eight, 64);
    for (steps, offset) in [(2, None), (3, Some(8))] {
        let mut reading = Reading::new(None);
        reading.steps = steps;
        let read = entry_offset_with(&sketch.function, slot, sp, 0, &mut reading);
        assert_eq!(read, offset, "{steps} steps");
    }
}

#[test]
fn a_reading_that_ran_out_says_nothing_about_a_join() {
    use super::{ReadJoins, Reading, entry_offset_with};
    use crate::decompile::hir::Op;
    let mut sketch = crate::decompile::rules::tests::Sketch::new();
    let (sp, entry) = stack(&mut sketch);
    let mut join = |a, b| {
        let inputs = Box::new([(0, a), (1, b)]);
        sketch.op(Op::Phi { var: sp, inputs }, 64)
    };
    let first = join(entry, entry);
    let second = join(first, first);
    let function = &sketch.function;
    let mut read = ReadJoins::new(true);
    let mut reading = Reading::new(Some(&mut read));
    reading.steps = 2;
    let offset = entry_offset_with(function, second, sp, 0, &mut reading);
    assert_eq!(offset, None, "out of values");
    let mut reading = Reading::new(Some(&mut read));
    reading.joins.as_mut().expect("reads joins").budget = 1;
    let offset = entry_offset_with(function, second, sp, 0, &mut reading);
    assert_eq!(offset, None, "out of joins");
    assert_eq!(read.entry_offset(function, second, sp), Some(0));
}

#[test]
fn the_readings_of_one_function_share_their_steps() {
    use super::{MAX_SHARED_STEPS, ReadJoins};
    use crate::decompile::hir::Op;
    let mut sketch = crate::decompile::rules::tests::Sketch::new();
    let (sp, entry) = stack(&mut sketch);
    let var = sp;
    let inputs = Box::new([(0, entry), (1, entry)]);
    let first = sketch.op(Op::Phi { var, inputs }, 64);
    let inputs = Box::new([(0, first), (1, first)]);
    let second = sketch.op(Op::Phi { var, inputs }, 64);
    let function = &sketch.function;
    let mut read = ReadJoins::new(true);
    // The join and its two inputs, then the join as it is known.
    assert_eq!(read.entry_offset(function, first, sp), Some(0));
    assert_eq!(read.steps, MAX_SHARED_STEPS - 3);
    assert_eq!(read.entry_offset(function, first, sp), Some(0));
    assert_eq!(read.steps, MAX_SHARED_STEPS - 4);
    // With nothing left no reading is made.
    read.steps = 2;
    assert_eq!(read.entry_offset(function, second, sp), None);
    assert_eq!(read.steps, 0);
    assert_eq!(read.entry_offset(function, first, sp), None);
}

#[test]
fn the_readings_of_one_function_share_their_steps_without_pointer_tails() {
    use super::ReadJoins;
    use crate::decompile::hir::Op;
    let mut sketch = crate::decompile::rules::tests::Sketch::new();
    let (sp, entry) = stack(&mut sketch);
    let mut join = entry;
    for _ in 0..4 {
        let inputs = Box::new([(0, join), (1, join)]);
        join = sketch.op(Op::Phi { var: sp, inputs }, 64);
    }
    let function = &sketch.function;
    let mut read = ReadJoins::new(false);
    let all = read.steps;
    // Nothing is kept: each reading visits every path, 1 + 2 + 4 + 8 joins
    // and 16 times the entry value.
    for readings in 1..=3 {
        assert_eq!(read.entry_offset(function, join, sp), Some(0));
        assert_eq!(read.steps, all - 31 * readings);
    }
    // With too little left a reading gives nothing, and so do later ones.
    read.steps = 30;
    assert_eq!(read.entry_offset(function, join, sp), None);
    assert_eq!(read.steps, 0);
    assert_eq!(read.entry_offset(function, entry, sp), None);
}

#[test]
fn an_offset_read_with_another_join_assumed_is_not_kept() {
    use super::{ReadJoins, Reading, entry_offset_with};
    use crate::decompile::hir::Op;
    let mut sketch = crate::decompile::rules::tests::Sketch::new();
    let (sp, entry) = stack(&mut sketch);
    let var = sp;
    // Two joins that lead to each other.
    let inputs = Box::new([(0, entry), (1, entry)]);
    let outer = sketch.op(Op::Phi { var, inputs }, 64);
    let inputs = Box::new([(0, outer), (1, outer)]);
    let inner = sketch.op(Op::Phi { var, inputs }, 64);
    sketch.function.values[outer as usize].op = Op::Phi {
        var,
        inputs: Box::new([(0, entry), (1, inner)]),
    };
    let function = &sketch.function;
    let mut read = ReadJoins::new(true);
    let mut reading = Reading::new(Some(&mut read));
    let joins = reading.joins.as_mut().expect("reads joins");
    joins.assumed.push((outer, 8));
    // The offset is the assumption's, which another input of the outer join
    // may refute.
    let offset = entry_offset_with(function, inner, sp, 0, &mut reading);
    assert_eq!(offset, Some(8));
    assert!(read.known.is_empty());
    assert!(read.failed.is_empty());
    assert_eq!(read.entry_offset(function, inner, sp), None);
}
