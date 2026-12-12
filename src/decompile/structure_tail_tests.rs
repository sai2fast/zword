//! Indirect jumps that leave the function as tail calls.

use crate::decompile::emit::tests::{check_citations, check_traces, run, side, text};
use crate::decompile::ssa_build::tests::{
    absolute, add, block, branch, call, compare, constant, function, read, write,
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
fn a_jump_to_what_a_call_returned_with_entry_stack_is_a_tail_call() {
    // A resolver / interface dispatch thunk (`call RhpResolveInterfaceMethod;
    // jmp rax`) at entry stack tail-calls the returned function pointer.
    let ir = function(vec![block(
        0,
        &[],
        vec![call(CallConvention::MicrosoftX64, Some(1)), jump_to("rax")],
    )]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    assert!(text.contains("/* tail call */"), "{text}");
    assert!(!text.contains("__jump_indirect"), "{text}");
}

#[test]
fn a_jump_through_a_dynamic_vtable_slot_is_a_tail_call() {
    // `mov rax, [rdi]; jmp [rax + rcx * 8]`: dynamic vtable / method-table
    // dispatch (not a static switch table) tail-calls cleanly.
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write(
                "rax",
                Value::Read {
                    location: Box::new(Location::Memory {
                        address: crate::decompile::ssa_build::tests::based("rdi", 0),
                        bits: 64,
                    }),
                },
            ),
            Effect::Branch {
                target: ControlTarget::Indirect {
                    value: Value::Read {
                        location: Box::new(Location::Memory {
                            address: crate::ir::EffectiveAddress::from(
                                crate::ir::EffectiveAddressParts {
                                    base: Some(crate::decompile::ssa_build::tests::slice(
                                        "rax", 0, 64,
                                    )),
                                    index: Some(crate::decompile::ssa_build::tests::slice(
                                        "rcx", 0, 64,
                                    )),
                                    scale: 8,
                                    displacement: 0x18,
                                    absolute: None,
                                    ..absolute(0).into_parts()
                                },
                            ),
                            bits: 64,
                        }),
                    },
                },
                condition: None,
            },
        ],
    )]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let text = text(&output);
    assert!(text.contains("/* tail call */"), "{text}");
    assert!(!text.contains("__jump_indirect"), "{text}");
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
    // Both texts are exact; each is printed where it says the most. Under
    // the use-types layer the reloads are proved to hold the entry values
    // again (`resolver_arguments`): the target takes all the thunk was
    // given (the integer and vector argument registers and the stack
    // arguments), which `(?)` says without claiming an argument count, and
    // the spills are saves. Before the layer the callee-arity layers
    // already make the jump a tail call passing the four reloaded
    // home-space slots: the slots are the entry stack pointer's `rsp + 8`
    // to `rsp + 0x20`, the stores of rcx, rdx, r8 and r9 to them are
    // printed, and each argument is the load it is, whatever the call did
    // to the slots. That text reads as a call with four integer arguments
    // where the thunk forwards whatever it was given, so the layer prints
    // it only where the reloads are not proved
    // (`a_resolver_thunk_whose_slots_may_change_tail_calls_what_they_hold`);
    // archived profiles below the layer keep it.
    let before = crate::decompile::emit::tests::run_profile(
        &ir,
        Some(side("pe", "x86_64")),
        crate::decompile::profile::without_use_types(crate::decompile::profile::current()),
    );
    let before = crate::decompile::emit::tests::text(&before);
    assert!(!before.contains("__jump_indirect"), "{before}");
    for (offset, register) in [
        ("8", "rcx"),
        ("0x10", "rdx"),
        ("0x18", "r8"),
        ("0x20", "r9"),
    ] {
        assert!(
            before.contains(&format!("*(uint64_t*)(rsp + {offset}) = {register};")),
            "{before}"
        );
    }
    assert!(
        before.contains(
            "((uint64_t (*)())v1)(*(uint64_t*)(rsp + 8), *(uint64_t*)(rsp + 0x10), *(uint64_t*)(rsp + 0x18), *(uint64_t*)(rsp + 0x20))"
        ),
        "{before}"
    );
}

#[test]
fn a_resolver_thunk_whose_slots_may_change_tail_calls_what_they_hold() {
    use crate::decompile::ssa_build::tests::{based, store};
    let current = crate::decompile::profile::current();
    // The resolver is given an address of the frame: it may write the slots.
    let given = resolver_thunk(add(read("rsp"), constant(0x30)), Vec::new());
    // A store between the call and the reloads writes a slot.
    let written = resolver_thunk(
        constant(0x5000),
        vec![store(based("rsp", 0x38), constant(7))],
    );
    for (name, ir, arguments) in [
        // The home space is a frame object the resolver is given: the
        // target takes its four fields as the resolver left them.
        (
            "given",
            given,
            "((uint64_t (*)())v1)(local_res8.field_0, local_res8.field_8, local_res8.field_10, local_res8.field_18)",
        ),
        // Only the second slot is written after the call.
        (
            "written",
            written,
            "((uint64_t (*)())v1)(rcx, local_res10, r8, r9)",
        ),
    ] {
        let output =
            crate::decompile::emit::tests::run_profile(&ir, Some(side("pe", "x86_64")), current);
        let text = text(&output);
        // The reloads are not proved to hold the entry values, so they are
        // not passed as the caller's own; the jump to what the call
        // returned stays a tail call (the stack pointer is the caller's),
        // with the registers it jumps with.
        assert!(text.contains("/* tail call */"), "{name}: {text}");
        assert!(!text.contains("__jump_indirect"), "{name}: {text}");
        assert!(text.contains(arguments), "{name}: {text}");
    }
}

/// Run `ir` as an ELF x86-64 function under `profile` with `callees`.
fn run_under(
    ir: &FunctionIr,
    profile: &'static crate::decompile::profile::SemanticProfile,
    callees: &dyn crate::decompile::calls::CalleeSource,
) -> String {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..crate::decompile::ssa_build::BuildOptions::default()
    };
    let output = crate::decompile::pipeline::native(
        ir.clone(),
        Some(side("elf", "x86_64")),
        profile,
        &options,
        callees,
    );
    text(&output)
}

/// `jmp [rax + 8]` right after `rax = f(rcx << 3)`: the pointer read from
/// what a call returned is no entry of a table this function indexes, even
/// though the call was given a scaled index (profile bit 60).
#[test]
fn a_jump_through_what_a_call_returned_is_a_tail_call_whatever_the_call_was_given() {
    use crate::decompile::profile::{before_indirect_tail_targets, current};
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write(
                "rdi",
                Value::Binary {
                    op: crate::ir::BinaryOp::ShiftLeft,
                    left: Box::new(read("rcx")),
                    right: Box::new(constant(3)),
                    bits: 64,
                },
            ),
            call(CallConvention::SysvAmd64, Some(1)),
            Effect::Branch {
                target: ControlTarget::Indirect {
                    value: crate::decompile::ssa_build::tests::load(
                        crate::decompile::ssa_build::tests::based("rax", 8),
                    ),
                },
                condition: None,
            },
        ],
    )]);
    let callees = crate::decompile::calls::NoCallees;
    let now = run_under(&ir, current(), &callees);
    assert!(now.contains("/* tail call */"), "{now}");
    assert!(!now.contains("__jump_indirect"), "{now}");
    let before = run_under(&ir, before_indirect_tail_targets(), &callees);
    assert!(before.contains("__jump_indirect"), "{before}");
}

/// A dispatcher that picks one of two declared functions and jumps there
/// (`memchr`'s CPU feature detection) leaves the function: its target can
/// only be a start the tables declare (profile bit 60). A target that may
/// be an undeclared address stays the indirect jump it is.
#[test]
fn a_jump_to_one_of_several_declared_functions_is_a_tail_call() {
    use crate::decompile::calls::{CalleeSource, Start};
    use crate::decompile::profile::{before_indirect_tail_targets, current};
    struct Declared;
    impl CalleeSource for Declared {
        fn start(&self, address: u64) -> Option<Start> {
            matches!(address, 0x5000 | 0x6000).then_some(Start::Function)
        }
    }
    let dispatcher = |other: u64| {
        function(vec![
            block(
                0,
                &[2, 0x20],
                vec![compare(read("rdi"), constant(0)), branch(0x20, Some("e"))],
            ),
            block(
                2,
                &[0x30],
                vec![write("rax", constant(0x5000)), branch(0x30, None)],
            ),
            block(
                0x20,
                &[0x30],
                vec![write("rax", constant(other)), branch(0x30, None)],
            ),
            // The choice is kept in a static for the next call.
            block(
                0x30,
                &[],
                vec![
                    crate::decompile::ssa_build::tests::store(absolute(0x8000), read("rax")),
                    jump_to("rax"),
                ],
            ),
        ])
    };
    let now = run_under(&dispatcher(0x6000), current(), &Declared);
    assert!(now.contains("/* tail call */"), "{now}");
    assert!(!now.contains("__jump_indirect"), "{now}");
    let before = run_under(
        &dispatcher(0x6000),
        before_indirect_tail_targets(),
        &Declared,
    );
    assert!(before.contains("__jump_indirect"), "{before}");
    let undeclared = run_under(&dispatcher(0x7000), current(), &Declared);
    assert!(undeclared.contains("__jump_indirect"), "{undeclared}");
}

/// In a stripped image the only evidence of the two implementations is the
/// image's function table (`CalleeSource::declared_start`): the
/// static-jump-targets layer (profile bit 61) counts such starts, the
/// layer below does not.
#[test]
fn a_dispatcher_over_starts_only_the_function_table_declares_is_a_tail_call() {
    use crate::decompile::calls::CalleeSource;
    use crate::decompile::profile::{before_static_jump_targets, current};
    struct Unnamed;
    impl CalleeSource for Unnamed {
        fn declared_start(&self, address: u64) -> bool {
            matches!(address, 0x5000 | 0x6000)
        }
    }
    let ir = function(vec![
        block(
            0,
            &[2, 0x20],
            vec![compare(read("rdi"), constant(0)), branch(0x20, Some("e"))],
        ),
        block(
            2,
            &[0x30],
            vec![write("rax", constant(0x5000)), branch(0x30, None)],
        ),
        block(
            0x20,
            &[0x30],
            vec![write("rax", constant(0x6000)), branch(0x30, None)],
        ),
        block(
            0x30,
            &[],
            vec![
                crate::decompile::ssa_build::tests::store(absolute(0x8000), read("rax")),
                jump_to("rax"),
            ],
        ),
    ]);
    let now = run_under(&ir, current(), &Unnamed);
    assert!(now.contains("/* tail call */"), "{now}");
    let before = run_under(&ir, before_static_jump_targets(), &Unnamed);
    assert!(before.contains("__jump_indirect"), "{before}");
}
