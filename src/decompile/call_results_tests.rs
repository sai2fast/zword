use crate::decompile::emit::tests::{check_traces, run, side, text};
use crate::decompile::ssa_build::tests::{
    absolute, call, constant, instruction, read, store, straight_line, write,
};
use crate::ir::{CallConvention, Effect, FunctionIr, LiftStatus};

fn program(effects: Vec<Effect>) -> FunctionIr {
    straight_line(
        effects
            .into_iter()
            .enumerate()
            .map(|(index, effect)| {
                let status = match effect {
                    Effect::AbiCall { .. } => LiftStatus::Partial,
                    _ => LiftStatus::Exact,
                };
                instruction(0x1000 + index as u64, status, vec![effect])
            })
            .collect(),
    )
}

fn after_call(convention: CallConvention, link: Option<u64>, register: &str) -> FunctionIr {
    // call f; mov [0x5000], <register>; ret.
    let ret = match convention {
        CallConvention::Aapcs64 => Effect::RegisterReturn {
            target: read("x30"),
        },
        _ => Effect::Return { stack_pop_bytes: 0 },
    };
    program(vec![
        call(convention, link),
        store(absolute(0x5000), read(register)),
        ret,
    ])
}

#[test]
fn rdx_after_a_system_v_call_is_its_second_result() {
    // System V AMD64 returns an INTEGER pair in RAX, then RDX.
    let ir = after_call(CallConvention::SysvAmd64, None, "rdx");
    let output = run(&ir, Some(side("elf", "x86_64")));
    let printed = text(&output);
    assert!(printed.contains("__result_rdx()"), "{printed}");
    assert!(!printed.contains("unknown"), "{printed}");
    assert!(check_traces("rdx result", &ir, &output) > 0);
}

#[test]
fn rdx_after_a_microsoft_x64_call_stays_unknown() {
    // Microsoft x64 returns integers in RAX alone.
    let ir = after_call(CallConvention::MicrosoftX64, None, "rdx");
    let printed = text(&run(&ir, Some(side("pe", "x86_64"))));
    assert!(printed.contains("unknown_rdx"), "{printed}");
    assert!(!printed.contains("__result_"), "{printed}");
}

#[test]
fn aapcs64_names_x1_to_x3_and_nothing_further() {
    // AAPCS64 returns a 16-byte composite in X0 and X1; Swift's convention
    // up to four words in X0 to X3. X4 is no result register.
    let ir = after_call(CallConvention::Aapcs64, Some(0x1001), "x1");
    let printed = text(&run(&ir, Some(side("elf", "aarch64"))));
    assert!(printed.contains("__result_x1()"), "{printed}");
    let ir = after_call(CallConvention::Aapcs64, Some(0x1001), "x4");
    let printed = text(&run(&ir, Some(side("elf", "aarch64"))));
    assert!(printed.contains("unknown_x4"), "{printed}");
}

#[test]
fn a_register_a_leaf_callee_writes_is_its_output() {
    // X8 is no result register, but the graph says the callee (at 0x9000,
    // calling nothing) leaves a value of its own in it.
    let ir = after_call(CallConvention::Aapcs64, Some(0x1001), "x8");
    let mut outputs = side("elf", "aarch64");
    outputs.callee_outputs = vec![(0x9000, vec!["x8".to_owned()])];
    let output = run(&ir, Some(outputs));
    let printed = text(&output);
    assert!(printed.contains("__result_x8()"), "{printed}");
    assert!(!printed.contains("unknown"), "{printed}");
    // Another callee's list does not apply.
    let mut other = side("elf", "aarch64");
    other.callee_outputs = vec![(0x9004, vec!["x8".to_owned()])];
    let printed = text(&run(&ir, Some(other)));
    assert!(printed.contains("unknown_x8"), "{printed}");
}

#[test]
fn the_first_result_stays_the_value_of_the_call() {
    // call f; mov [0x5000], rax; mov [0x5008], rdx; ret (System V).
    let ir = program(vec![
        call(CallConvention::SysvAmd64, None),
        store(absolute(0x5000), read("rax")),
        store(absolute(0x5008), read("rdx")),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let printed = text(&run(&ir, Some(side("elf", "x86_64"))));
    let call_line = printed
        .lines()
        .position(|line| line.contains("sub_9000("))
        .expect("the call is printed");
    let lines: Vec<&str> = printed.lines().collect();
    assert!(
        lines[call_line].contains(" = sub_9000("),
        "the call's value is its RAX result: {printed}"
    );
    assert!(
        lines[call_line + 1].contains("= __result_rdx();"),
        "RDX right after the call: {printed}"
    );
}

#[test]
fn a_register_only_a_later_call_could_take_is_not_a_result() {
    // bl f; mov x0, #1; bl g; ret. X1 after f is a candidate argument of g
    // and nothing else: no code reads it, so it is not named, and g's
    // argument list ends before it.
    let ir = program(vec![
        call(CallConvention::Aapcs64, Some(0x1001)),
        write("x0", constant(1)),
        call(CallConvention::Aapcs64, Some(0x1003)),
        Effect::RegisterReturn {
            target: read("x30"),
        },
    ]);
    let printed = text(&run(&ir, Some(side("elf", "aarch64"))));
    assert!(!printed.contains("__result_"), "{printed}");
    assert!(!printed.contains("unknown"), "{printed}");
    assert!(printed.contains("sub_9000(1);"), "{printed}");
}

#[test]
fn sysv_two_register_return_forwarded_to_next_call_resolves_without_unknown() {
    use crate::decompile::DecompilationStatus;
    use crate::ir::ControlTarget;

    // Rust/SysV 16-byte return (&str / Result / Option) in (RAX, RDX) moved
    // into (RDI, RSI) and forwarded directly to a second call:
    //   call 0x9000; mov rdi, rax; mov rsi, rdx; call 0x9100; ret
    let ir = program(vec![
        Effect::AbiCall {
            target: ControlTarget::Direct { address: 0x9000 },
            convention: CallConvention::SysvAmd64,
            link_address: None,
            go_evidence: None,
        },
        write("rdi", read("rax")),
        write("rsi", read("rdx")),
        Effect::AbiCall {
            target: ControlTarget::Direct { address: 0x9100 },
            convention: CallConvention::SysvAmd64,
            link_address: None,
            go_evidence: None,
        },
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..crate::decompile::ssa_build::BuildOptions::default()
    };
    let output = crate::decompile::pipeline::native(
        ir,
        Some(side("elf", "x86_64")),
        crate::decompile::profile::current(),
        &options,
        &crate::decompile::calls::NoCallees,
    );
    let printed = text(&output);
    assert_eq!(
        output.decompilation.status,
        DecompilationStatus::Complete,
        "expected forwarded SysV RAX+RDX return to be complete, unknowns={:?}\n{printed}",
        output.decompilation.unknowns
    );
    assert!(
        printed.contains("__result_rdx()") || printed.contains("&rdx="),
        "{printed}"
    );
    assert!(!printed.contains("unknown_rdx"), "{printed}");
    assert!(
        printed.contains("sub_9100(v1, v2)"),
        "expected exactly 2 forwarded arguments on sub_9100, got:\n{printed}"
    );
}

#[test]
fn aapcs64_two_register_return_forwarded_to_known_arity_callee_resolves_without_unknown() {
    use crate::decompile::DecompilationStatus;
    use crate::decompile::callee_reads::CalleeArity;
    use crate::decompile::calls::CalleeSource;
    use crate::ir::ControlTarget;

    struct TwoArgCallee;
    impl CalleeSource for TwoArgCallee {
        fn callee_arity(&self, address: u64, _convention: CallConvention) -> Option<CalleeArity> {
            (address == 0x9100).then_some(CalleeArity {
                reads: 0b11,
                exact: true,
                exact_extended: true,
            })
        }
    }

    // AArch64 16-byte return in (X0, X1) passed directly to a 2-arg callee
    // without copying X1 into another register:
    //   bl 0x9000; bl 0x9100; ret
    let ir = program(vec![
        Effect::AbiCall {
            target: ControlTarget::Direct { address: 0x9000 },
            convention: CallConvention::Aapcs64,
            link_address: Some(0x1001),
            go_evidence: None,
        },
        Effect::AbiCall {
            target: ControlTarget::Direct { address: 0x9100 },
            convention: CallConvention::Aapcs64,
            link_address: Some(0x1002),
            go_evidence: None,
        },
        Effect::RegisterReturn {
            target: read("x30"),
        },
    ]);
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..crate::decompile::ssa_build::BuildOptions::default()
    };
    let output = crate::decompile::pipeline::native(
        ir,
        Some(side("elf", "aarch64")),
        crate::decompile::profile::current(),
        &options,
        &TwoArgCallee,
    );
    let printed = text(&output);
    assert_eq!(
        output.decompilation.status,
        DecompilationStatus::Complete,
        "expected forwarded AArch64 X0+X1 return to be complete, unknowns={:?}\n{printed}",
        output.decompilation.unknowns
    );
    assert!(
        printed.contains("__result_x1()") || printed.contains("&x1="),
        "{printed}"
    );
    assert!(!printed.contains("unknown_x1"), "{printed}");
    assert!(
        printed.contains("sub_9100(v1, v2)"),
        "expected exactly 2 forwarded arguments on sub_9100, got:\n{printed}"
    );
}
