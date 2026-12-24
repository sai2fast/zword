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
fn a_delphi_call_leaves_its_flags_as_a_result() {
    // Delphi's run-time helpers answer in the flags. A cdecl call on
    // 32-bit x86, then the flags stored; the same code outside Delphi
    // names nothing.
    let convention = CallConvention::I386(crate::x86_32_abi::I386Call {
        keeps: 0,
        narrow: 0,
        x87: None,
        x87_base: 0,
        floats: 0,
        kind: crate::x86_32_abi::I386Kind::Cdecl,
        callee_pops: 0,
        stack_words: None,
        basis: crate::x86_32_abi::I386Basis::CallerCleanup,
    });
    let mut ir = after_call(convention, None, "flags");
    ir.delphi = Some(0);
    let printed = text(&run(&ir, Some(side("pe", "i386"))));
    let call_line = printed
        .lines()
        .position(|line| line.contains("sub_9000("))
        .expect("the call is printed");
    let lines: Vec<&str> = printed.lines().collect();
    assert!(
        lines[call_line + 1].contains("= __result_flags();"),
        "flags right after the call: {printed}"
    );

    let plain = after_call(convention, None, "flags");
    let printed = text(&run(&plain, Some(side("pe", "i386"))));
    assert!(!printed.contains("__result_flags"), "{printed}");
    assert!(printed.contains("unknown_flags"), "{printed}");
}
