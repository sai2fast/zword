//! Tests of call-site recovery and the local function summary.
//!
//! Expected argument lists, parameter places and return registers are
//! those of the conventions themselves: the Microsoft x64 convention
//! (RCX, RDX, R8, R9, then the stack above 32 bytes of home space; the
//! callee sees its fifth parameter at entry RSP + 0x28), the System V
//! AMD64 convention (RDI, RSI, RDX, RCX, R8, R9, then the stack) and
//! AAPCS64 (X0 to X7, then the stack; result in X0).

use super::*;
use crate::decompile::emit::tests::{check_citations, check_traces, run, side, text};
use crate::decompile::ssa_build::tests::{
    absolute, add, based, bounded_opaque, call, constant, instruction, load, location, memory,
    read, read_bits, store, straight_line, write,
};
use crate::decompile::summary::{ParamPlace, Returns};
use crate::ir::{ControlTarget, Effect, FunctionIr, InstructionIr, LiftStatus, Value};
use crate::pe_import_calls::{PeImportTransfer, PeImportUse};
use crate::pe_metadata::{PeImportTable, PeString};

/// One instruction per effect at consecutive addresses; a call is marked
/// partial, as the lifter marks it.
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

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

fn register_return() -> Effect {
    Effect::RegisterReturn {
        target: read("x30"),
    }
}

fn set(root: &str, value: u64) -> Effect {
    write(root, constant(value))
}

fn adjust(root: &str, by: i64) -> Effect {
    write(root, add(read(root), constant(by as u64)))
}

fn import(slot: u64, library: &str, name: Option<&str>, ordinal: Option<u16>) -> PeImportTransfer {
    PeImportTransfer {
        use_site: PeImportUse {
            slot_address: slot,
            load_address: 0,
            setup_address: None,
        },
        target: PeImportTarget {
            slot_address: slot,
            iat_file_offset: 0x800,
            descriptor_file_offset: 0x700,
            lookup_file_offset: 0x780,
            library: PeString {
                text: library.to_owned(),
                file_offset: 0x900,
            },
            name: name.map(|name| PeString {
                text: name.to_owned(),
                file_offset: 0x910,
            }),
            ordinal,
            table: PeImportTable::Ordinary,
        },
    }
}

fn through_slot(mut instruction: InstructionIr, transfer: PeImportTransfer) -> InstructionIr {
    instruction.pe_import = Some(Box::new(transfer));
    instruction
}

fn places(function: &Function, call: &RecoveredCall) -> Vec<String> {
    call.args
        .iter()
        .map(|arg| match arg.place {
            ArgPlace::Register(var) => function.var_name(var),
            ArgPlace::Stack { offset } => format!("stack+{offset:#x}"),
        })
        .collect()
}

#[test]
fn microsoft_x64_call_takes_four_registers_then_the_stack_above_the_home_space() {
    let ir = program(vec![
        adjust("rsp", -0x38),
        // Inside the 32 bytes of home space: not an argument.
        store(based("rsp", 0x18), constant(99)),
        // The fifth and sixth arguments, above the home space.
        store(based("rsp", 0x20), constant(5)),
        store(based("rsp", 0x28), constant(6)),
        set("r9", 4),
        set("r8", 3),
        set("rdx", 2),
        set("rcx", 1),
        call(CallConvention::MicrosoftX64, None),
        adjust("rsp", 0x38),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let emitted = output.emitted.as_ref().expect("emitted");
    let function = output.ssa.hir().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(
        places(function, call),
        ["rcx", "rdx", "r8", "r9", "stack+0x20", "stack+0x28"]
    );
    assert_eq!(
        call.args
            .iter()
            .map(|arg| arg.confidence)
            .collect::<Vec<_>>(),
        [
            Confidence::Medium,
            Confidence::Medium,
            Confidence::Medium,
            Confidence::Medium,
            Confidence::Low,
            Confidence::Low
        ]
    );
    assert_eq!(call.arity, Source::Heuristic);
    assert_eq!(call.kind, CalleeKind::Address);
    assert_eq!(call.convention, Some(CallConvention::MicrosoftX64));
    let text = text(&output);
    // The result in RAX is the value that the function returns. The
    // stores that pass the two stack arguments are shown as arguments.
    assert!(
        text.contains("return sub_9000(1, 2, 3, 4, /*?*/ 5, /*?*/ 6);"),
        "{text}"
    );
    assert!(
        header(&text)
            .contains("2 stores of stack arguments shown only as the arguments of their calls"),
        "{text}"
    );
    assert!(!text.contains("99)"), "{text}");
    assert_eq!(emitted.summary.returns, Returns::Value);
    assert_eq!(emitted.summary.return_register.as_deref(), Some("rax"));
    assert_eq!(check_traces("win64 call", &ir, &output), 6);
    check_citations("win64 call", &output);
}

#[test]
fn mips_o32_call_recovers_word_slots_after_the_home_area() {
    use crate::ir::{
        EffectiveAddress, EffectiveAddressParts, Location, MIPS_O32_IR_SCHEMA_VERSION,
    };
    use crate::mips_ir::{constant32, read_gpr, write_gpr};

    let adjust = |by: i32| {
        write_gpr(
            29,
            Value::Binary {
                op: BinaryOp::Add,
                left: Box::new(read_gpr(29)),
                right: Box::new(constant32(by as u32)),
                bits: 32,
            },
        )
        .unwrap()
    };
    let store = |offset: i64, bits: u16, value: u64| Effect::Write {
        destination: Location::Memory {
            address: EffectiveAddress::from(EffectiveAddressParts {
                segment: None,
                linear_bits: None,
                base: Some(crate::decompile::ssa_build::tests::slice("mips_r29", 0, 32)),
                index: None,
                index_signed: false,
                scale: 1,
                displacement: offset,
                address_bits: 32,
                absolute: None,
            }),
            bits,
        },
        value: Value::Constant { value, bits },
        zero_extend_upper: false,
    };
    let registers = ["mips_r4", "mips_r5", "mips_r6", "mips_r7"];
    for overwrite in [false, true] {
        let mut effects = vec![
            adjust(-0x30),
            store(0xc, 32, 99),
            store(0x10, 32, 5),
            store(0x14, 32, 6),
        ];
        if overwrite {
            effects.push(store(0x11, 8, 0xff));
        }
        effects.extend((4..=6).map(|reg| write_gpr(reg, constant32(u32::from(reg - 3))).unwrap()));
        effects.push(write_gpr(7, constant32(88)).unwrap());
        let addr = 0x1000 + effects.len() as u64 * 4;
        effects.push(write_gpr(31, constant32((addr + 8) as u32)).unwrap());
        let mut records: Vec<_> = effects
            .into_iter()
            .enumerate()
            .map(|(index, effect)| {
                let mut item =
                    instruction(0x1000 + index as u64 * 4, LiftStatus::Exact, vec![effect]);
                item.size = 4;
                item.bytes = "00000000".into();
                item
            })
            .collect();
        let mut call_slot = instruction(
            addr + 4,
            LiftStatus::Exact,
            vec![
                Effect::MipsDelaySlot {
                    transfer_address: addr,
                },
                write_gpr(7, constant32(4)).unwrap(),
                Effect::AbiCall {
                    target: ControlTarget::Direct { address: 0x9000 },
                    convention: CallConvention::MipsO32,
                    link_address: Some(addr + 8),
                    go_evidence: None,
                },
            ],
        );
        call_slot.size = 4;
        call_slot.bytes = "04000724".into();
        records.push(call_slot);
        records.push(instruction(addr + 8, LiftStatus::Exact, vec![adjust(0x30)]));
        records.push(instruction(
            addr + 9,
            LiftStatus::Exact,
            vec![Effect::MipsReturn {
                target: read_gpr(31),
            }],
        ));
        let mut ir = straight_line(records);
        ir.schema_version = MIPS_O32_IR_SCHEMA_VERSION;
        let output = run(&ir, Some(side("ps-x-exe", "mipsel")));
        let emitted = output.emitted.as_ref().expect("emitted");
        let function = output.ssa.hir().unwrap();
        let [call] = emitted.calls.calls.as_slice() else {
            panic!("one call expected");
        };
        let actual = places(function, call);
        assert_eq!(call.convention, Some(CallConvention::MipsO32));
        assert_eq!(&actual[..4], &registers);
        assert!(
            text(&output).contains("sub_9000(1, 2, 3, 4"),
            "{}",
            text(&output)
        );
        if overwrite {
            assert_eq!(actual.len(), 4);
        } else {
            assert_eq!(&actual[4..], &["stack+0x10", "stack+0x14"]);
        }
    }
}

#[test]
fn a_register_holding_its_entry_value_past_the_last_set_one_is_not_an_argument() {
    // RDX is set; RCX passes through; R8 and R9 are untouched.
    let ir = program(vec![
        set("rdx", 7),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    assert!(text.contains("sub_9000(rcx, 7);"), "{text}");
    // Nothing is set: no argument is claimed.
    let ir = program(vec![call(CallConvention::MicrosoftX64, None), ret()]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    assert!(
        text_of(&output).contains("sub_9000();"),
        "{}",
        text_of(&output)
    );
}

fn text_of(output: &crate::decompile::pipeline::Output) -> String {
    text(output)
}

#[test]
fn an_argument_register_a_previous_call_left_unknown_ends_the_list() {
    // After the first call RCX is unknown. Setting RDX alone does not make
    // RCX an argument, and no unknown value is printed.
    let ir = program(vec![
        set("rcx", 1),
        call(CallConvention::MicrosoftX64, None),
        set("rdx", 2),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let emitted = output.emitted.as_ref().unwrap();
    assert_eq!(emitted.calls.calls[0].args.len(), 1);
    assert_eq!(emitted.calls.calls[1].args.len(), 0);
    assert!(!text(&output).contains("unknown_"), "{}", text(&output));
    assert_eq!(emitted.stats.live_unknowns, 0);
}

#[test]
fn a_narrow_argument_is_its_low_bits_only_over_what_a_call_clobbered() {
    // call f; mov rcx, 5; mov dl, 7; call g. The Microsoft x64 convention
    // makes RDX volatile, so after f its upper 56 bits are undefined and a
    // caller that sets only DL passes g an 8-bit argument: g(5, 7).
    let narrow = Effect::Write {
        destination: location("rdx", 0, 8),
        value: Value::Constant { value: 7, bits: 8 },
        zero_extend_upper: false,
    };
    let ir = program(vec![
        call(CallConvention::MicrosoftX64, None),
        set("rcx", 5),
        narrow.clone(),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let printed = text(&output);
    assert!(printed.contains("sub_9000(5, 7);"), "{printed}");
    assert!(!printed.contains("unknown_rdx"), "{printed}");
    // The same write over what an unmodeled instruction left in RDX: the
    // instruction may have set the upper bits the callee reads, so the
    // argument is the whole register, unknown upper part included.
    let ir = straight_line(vec![
        instruction(
            0x1000,
            LiftStatus::Partial,
            vec![bounded_opaque(&["rdx"], false, false)],
        ),
        instruction(0x1001, LiftStatus::Exact, vec![set("rcx", 5)]),
        instruction(0x1002, LiftStatus::Exact, vec![narrow]),
        instruction(
            0x1003,
            LiftStatus::Partial,
            vec![call(CallConvention::MicrosoftX64, None)],
        ),
        instruction(0x1004, LiftStatus::Exact, vec![ret()]),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let printed = text(&output);
    assert!(!printed.contains("sub_9000(5, 7);"), "{printed}");
    assert!(printed.contains("unknown_rdx"), "{printed}");
}

#[test]
fn sysv_call_takes_six_registers_then_the_stack() {
    let ir = program(vec![
        adjust("rsp", -0x18),
        store(based("rsp", 0), constant(7)),
        set("r9", 6),
        set("r8", 5),
        set("rcx", 4),
        set("rdx", 3),
        set("rsi", 2),
        set("rdi", 1),
        call(CallConvention::SysvAmd64, None),
        adjust("rsp", 0x18),
        ret(),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let emitted = output.emitted.as_ref().expect("emitted");
    let function = output.ssa.hir().unwrap();
    let [recovered] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(
        places(function, recovered),
        ["rdi", "rsi", "rdx", "rcx", "r8", "r9", "stack+0x0"]
    );
    let text = text(&output);
    assert!(
        text.contains("sub_9000(1, 2, 3, 4, 5, 6, /*?*/ 7);"),
        "{text}"
    );
    assert_eq!(check_traces("sysv call", &ir, &output), 6);
    check_citations("sysv call", &output);

    // Two registers set: two arguments, in the convention's order.
    let ir = program(vec![
        set("rsi", 2),
        set("rdi", 1),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    assert!(text_of(&output).contains("sub_9000(1, 2);"));
}

#[test]
fn aapcs64_call_takes_eight_registers_and_returns_in_x0() {
    let mut effects: Vec<Effect> = (0..8)
        .rev()
        .map(|index| set(&format!("x{index}"), 10 + index))
        .collect();
    effects.push(call(CallConvention::Aapcs64, Some(0x1009)));
    effects.push(register_return());
    let ir = program(effects);
    let output = run(&ir, Some(side("elf", "aarch64")));
    let emitted = output.emitted.as_ref().expect("emitted");
    let function = output.ssa.hir().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(
        places(function, call),
        ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"]
    );
    let text = text(&output);
    assert!(
        text.contains("return sub_9000(0xa, 0xb, 0xc, 0xd, 0xe, 0xf, 0x10, 0x11);"),
        "{text}"
    );
    assert_eq!(emitted.summary.return_register.as_deref(), Some("x0"));
    assert_eq!(check_traces("aapcs64 call", &ir, &output), 6);
    check_citations("aapcs64 call", &output);
}

#[test]
fn summary_lists_used_parameter_places_of_each_convention() {
    // Microsoft x64: the body uses R8 and its fifth parameter, which the
    // callee finds above the return address and the home space.
    let ir = program(vec![
        store(based("rsp", 8), read("rcx")),
        write("rax", add(read("r8"), load(based("rsp", 0x28)))),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let summary = &output.emitted.as_ref().unwrap().summary;
    assert_eq!(summary.convention, Some(CallConvention::MicrosoftX64));
    let names: Vec<&str> = summary
        .params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(names, ["rcx", "rdx", "r8", "r9", "stack_28"]);
    assert_eq!(
        summary.params.last().unwrap().place,
        ParamPlace::Stack { offset: 0x28 }
    );
    // RDX is listed only because R8 is used; R9 because a stack
    // parameter follows the registers.
    assert_eq!(summary.params[0].confidence, Confidence::Medium);
    assert_eq!(summary.params[1].confidence, Confidence::Low);
    assert_eq!(summary.params[2].confidence, Confidence::Medium);
    assert_eq!(summary.params[3].confidence, Confidence::Low);
    assert_eq!(summary.params[4].confidence, Confidence::Low);
    assert_eq!(summary.returns, Returns::Value);
    let text = text(&output);
    assert!(
        text.contains("uint64_t sub_0(uint64_t rcx, uint64_t rdx, uint64_t r8, uint64_t r9, uint64_t stack_28) {"),
        "{text}"
    );

    // Microsoft x64: an incoming stack parameter loaded in the entry block
    // before a later spill back to that same slot is still a stack parameter.
    let ir = program(vec![
        write("rax", add(read("rcx"), load(based("rsp", 0x38)))),
        store(based("rsp", 0x38), read("rax")),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let summary = &output.emitted.as_ref().unwrap().summary;
    let names: Vec<&str> = summary
        .params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(
        names,
        ["rcx", "rdx", "r8", "r9", "stack_28", "stack_30", "stack_38"]
    );

    // System V: the seventh parameter is at entry RSP + 8.
    let ir = program(vec![
        write("rax", add(read("rsi"), load(based("rsp", 8)))),
        ret(),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let summary = &output.emitted.as_ref().unwrap().summary;
    let names: Vec<&str> = summary
        .params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(names, ["rdi", "rsi", "rdx", "rcx", "r8", "r9", "stack_8"]);

    // AAPCS64: X0 to X2 used; the result is X0.
    let ir = program(vec![
        write("x0", add(read("x0"), read("x2"))),
        register_return(),
    ]);
    let output = run(&ir, Some(side("elf", "aarch64")));
    let summary = &output.emitted.as_ref().unwrap().summary;
    let names: Vec<&str> = summary
        .params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(names, ["x0", "x1", "x2"]);
    assert_eq!(summary.returns, Returns::Value);
    assert_eq!(summary.return_register.as_deref(), Some("x0"));
}

#[test]
fn summary_tells_a_returned_value_from_an_untouched_register() {
    // RAX is never written: nothing is returned. RBX is read and never
    // written: it is preserved.
    let ir = program(vec![
        store(absolute(0x2000), add(read("rcx"), read("rbx"))),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let summary = &output.emitted.as_ref().unwrap().summary;
    assert_eq!(summary.returns, Returns::Nothing);
    assert!(summary.preserved.iter().any(|name| name == "rbx"));
    assert!(text(&output).contains("void sub_0(uint64_t rcx) {"));
    // The last `return;` of a `void` function is its closing brace.
    assert!(text(&output).ends_with(";\n}"));
    assert!(!text(&output).contains("return"));
    // A preserved register the function overwrites is not preserved.
    let ir = program(vec![
        store(absolute(0x2000), read("rsi")),
        set("rbx", 1),
        set("rax", 2),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let summary = &output.emitted.as_ref().unwrap().summary;
    assert_eq!(summary.returns, Returns::Value);
    assert!(!summary.preserved.iter().any(|name| name == "rbx"));
    assert!(summary.preserved.iter().any(|name| name == "rsi"));
}

#[test]
fn a_call_through_an_import_slot_is_named_and_a_jump_through_one_is_a_tail_call() {
    let slot = 0x0001_4000_3000;
    let named = |effect: Effect, address: u64| {
        let status = match effect {
            Effect::AbiCall { .. } => LiftStatus::Partial,
            _ => LiftStatus::Exact,
        };
        through_slot(
            instruction(address, status, vec![effect]),
            import(slot, "KERNEL32.dll", Some("CreateFileW"), None),
        )
    };
    let ir = straight_line(vec![
        instruction(0x1000, LiftStatus::Exact, vec![set("rcx", 0x10)]),
        named(
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(slot)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            0x1001,
        ),
        instruction(0x1002, LiftStatus::Exact, vec![set("rdx", 5)]),
        instruction(0x1003, LiftStatus::Exact, vec![write("rcx", read("rax"))]),
        through_slot(
            instruction(
                0x1004,
                LiftStatus::Exact,
                vec![Effect::Branch {
                    target: ControlTarget::Indirect {
                        value: load(absolute(slot + 8)),
                    },
                    condition: None,
                }],
            ),
            import(slot + 8, "KERNEL32.dll", Some("CloseHandle"), None),
        ),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let emitted = output.emitted.as_ref().expect("emitted");
    let text = text(&output);
    // The handle is read once, by the tail call: the call prints there.
    assert!(
        text.contains("return CloseHandle(CreateFileW(0x10), 5); /* tail call */"),
        "{text}"
    );
    assert!(!text.contains("__jump_indirect"), "{text}");
    let kinds: Vec<(CalleeKind, bool)> = emitted
        .calls
        .calls
        .iter()
        .map(|call| (call.kind, call.tail))
        .collect();
    assert_eq!(
        kinds,
        [(CalleeKind::Import, false), (CalleeKind::Import, true)]
    );
    // Both transfers are assumed calls; nothing else stands in the way of
    // a complete result.
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete
    );
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(confidence.abi_assumed_calls, 2);
    assert_eq!(confidence.heuristic_arity_calls, 2);
    assert_eq!(confidence.live_unknown_values, 0);
    assert_eq!(confidence.min, Confidence::Medium);
    // The stored rows keep the slot and the library the name came from.
    let provenance = output.provenance.as_ref().unwrap();
    assert_eq!(provenance.calls.len(), 2);
    assert_eq!(provenance.calls[0].import_slot, Some(slot));
    assert_eq!(provenance.calls[0].library.as_deref(), Some("KERNEL32.dll"));
    assert_eq!(provenance.calls[0].import_slot_file_offset, Some(0x800));
    assert_eq!(provenance.calls[1].name.as_deref(), Some("CloseHandle"));
    assert!(provenance.calls[1].tail);
    assert_eq!(check_traces("import calls", &ir, &output), 6);
    check_citations("import calls", &output);

    let profile =
        crate::decompile::profile::with_call_site_evidence(crate::decompile::profile::native());
    let annotated =
        crate::decompile::emit::tests::run_profile(&ir, Some(side("pe", "x86_64")), profile);
    assert_eq!(annotated.decompilation.text(), output.decompilation.text());
    let call_line = |lines: &[crate::decompile::SourceLine]| {
        lines
            .iter()
            .position(|line| line.text.contains("CloseHandle(CreateFileW"))
            .unwrap()
    };
    let original = &output.decompilation.lines[call_line(&output.decompilation.lines)];
    let current = &annotated.decompilation.lines[call_line(&annotated.decompilation.lines)];
    assert_eq!(current.source, original.source);
    assert!(original.call_sites.is_empty());
    assert_eq!(
        current
            .call_sites
            .iter()
            .map(|site| (site.source.address, site.indirect, site.tail))
            .collect::<Vec<_>>(),
        [(0x1004, true, true), (0x1001, true, false)]
    );
}

/// `mov rcx, 7; sub rsp, 0x28; [add rsp, 0x28;] jmp 0x9000` where the graph
/// did not follow the jump to 0x9000 (another function's declared start).
fn direct_tail_jump(restore: bool, named: bool) -> crate::decompile::pipeline::Output {
    use crate::decompile::ssa_build::tests::{block, branch, function};
    let mut effects = vec![set("rcx", 7), adjust("rsp", -0x28)];
    if restore {
        effects.push(adjust("rsp", 0x28));
    }
    effects.push(branch(0x9000, None));
    let jump = effects.len() as u64 - 1;
    let ir = function(vec![block(0, &[0x9000], effects)]);
    let mut side = side("pe", "x86_64");
    if named {
        side.tail_jumps = vec![jump];
    }
    run(&ir, Some(side))
}

#[test]
fn a_jump_to_another_function_with_the_entry_stack_is_a_tail_call() {
    let output = direct_tail_jump(true, true);
    let printed = text(&output);
    assert!(
        printed.contains("return sub_9000(7); /* tail call */"),
        "{printed}"
    );
    assert!(!printed.contains("__jump_unrecovered"), "{printed}");
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete
    );
    let emitted = output.emitted.as_ref().expect("emitted");
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert!(call.tail);
    assert_eq!(call.target, Some(0x9000));
    // With 0x28 bytes of this function's frame still allocated, the jump
    // does not return to this function's caller: it stays unrecovered.
    let unrestored = text(&direct_tail_jump(false, true));
    assert!(
        unrestored.contains("__jump_unrecovered(0x9000)"),
        "{unrestored}"
    );
    // Without the graph's evidence that 0x9000 starts a function, nothing
    // changes either.
    let output = direct_tail_jump(true, false);
    assert!(text(&output).contains("__jump_unrecovered(0x9000)"));
    assert_ne!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete
    );
}

#[test]
fn a_tail_call_to_an_unknown_callee_forwards_the_function_own_parameters() {
    use crate::decompile::ssa_build::tests::{block, branch, function};
    // The function's documented signature says it takes two parameters; the
    // tail jump to 0x9000, a callee with no code in the image, hands them on
    // as they arrived. Before the fix the call printed `sub_9000(?)` under
    // the current profile.
    struct Own;
    impl CalleeSource for Own {
        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            matches!(callee, Callee::Address(0)).then_some(Prototype {
                parameters: 2,
                variadic: false,
                row: 4,
            })
        }
    }
    let ir = function(vec![block(0, &[0x9000], vec![branch(0x9000, None)])]);
    let mut side = side("elf", "x86_64");
    side.tail_jumps = vec![0];
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let output = crate::decompile::pipeline::native(
        ir,
        Some(side),
        crate::decompile::profile::current(),
        &options,
        &Own,
    );
    let printed = text(&output);
    assert!(
        printed.contains("sub_9000(/*?*/ rdi, /*?*/ rsi)"),
        "{printed}"
    );
    assert!(!printed.contains("sub_9000(?)"), "{printed}");
}

#[test]
fn a_join_of_entry_and_a_possible_second_result_does_not_add_tail_arguments() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    // Either jump straight to the exit or call a helper first. Nothing
    // sets RDX for the tail jump unless the caller explicitly moves RSI.
    let recover = |moved: bool, source: &dyn CalleeSource| {
        let mut exit = vec![set("rdi", 7), set("rsi", 9)];
        if moved {
            exit.push(write("rdx", read("rsi")));
        }
        let mut info = side("elf", "x86_64");
        info.tail_jumps = vec![0x20 + exit.len() as u64];
        exit.push(branch(0xa000, None));
        let ir = function(vec![
            block(
                0,
                &[2, 0x20],
                vec![compare(read("rdi"), constant(0)), branch(0x20, Some("e"))],
            ),
            block(2, &[0x20], vec![call(CallConvention::SysvAmd64, None)]),
            block(0x20, &[0xa000], exit),
        ]);
        let output = crate::decompile::pipeline::native(
            ir,
            Some(info),
            crate::decompile::profile::current(),
            &crate::decompile::ssa_build::BuildOptions {
                call_results: true,
                ..Default::default()
            },
            source,
        );
        let tail = output
            .emitted
            .as_ref()
            .unwrap()
            .calls
            .calls
            .iter()
            .find(|c| c.tail)
            .unwrap();
        (tail.args.len(), tail.arity, text(&output))
    };
    let (n, arity, printed) = recover(false, &NoCallees);
    assert_eq!((n, arity), (2, Source::Heuristic), "{printed}");
    assert_eq!(recover(true, &NoCallees).0, 3);
}

#[test]
fn indirect_tail_summary_and_rendering_agree_on_branch_writes() {
    use crate::decompile::ssa_build::{
        self,
        tests::{block, branch, compare, function},
    };
    let abi = CallConvention::SysvAmd64;
    let options = ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    for (arm, expected) in [(set("rdx", 5), 3), (call(abi, None), 2)] {
        // RDX reaches the exit intact on the taken edge. The other
        // edge either defines it or leaves a possible second result.
        let ir = function(vec![
            block(
                0,
                &[2, 0x20],
                vec![compare(read("rdx"), constant(0)), branch(0x20, Some("e"))],
            ),
            block(2, &[0x20], vec![arm]),
            block(
                0x20,
                &[],
                vec![
                    set("rdi", 7),
                    set("rsi", 9),
                    Effect::Branch {
                        target: ControlTarget::Indirect {
                            value: load(absolute(0x6000)),
                        },
                        condition: None,
                    },
                ],
            ),
        ]);
        let mut built = ssa_build::build(&ir, &options).unwrap();
        let summary = |f: &Function| {
            let Terminator::IndirectJump { target, values, .. } = &f.blocks.last().unwrap().term
            else {
                panic!("expected an indirect jump");
            };
            shown_tail_arguments(
                f,
                *target,
                values,
                abi,
                &call_instructions(f),
                TailInputs::BranchWrites,
            )
            .unwrap()
        };
        let raw = summary(&built.function);
        crate::decompile::call_results::name_extra_results(&mut built.function, None);
        let (shown, beyond) = summary(&built.function);
        assert_eq!(raw.0.len(), shown.len());
        assert_eq!(raw.1.first_unshown, beyond.first_unshown);
        let output = crate::decompile::pipeline::native(
            ir,
            Some(side("elf", "x86_64")),
            crate::decompile::profile::current(),
            &options,
            &NoCallees,
        );
        let tail = output
            .emitted
            .as_ref()
            .unwrap()
            .calls
            .calls
            .iter()
            .find(|call| call.tail)
            .unwrap();
        assert_eq!(tail.args.len(), expected, "{}", text(&output));
        assert_eq!(shown.len(), expected, "{}", text(&output));
        assert_eq!(beyond.first_unshown, expected);
        if expected == 2 {
            assert!(beyond.held);
        }
    }
}

#[test]
fn elf_exception_helpers_take_the_arguments_of_their_declarations() {
    struct Runtime(bool);
    impl CalleeSource for Runtime {
        fn name(&self, _: u64) -> Option<String> {
            Some("_ZSt17__throw_bad_allocv".to_owned())
        }
        fn is_import_stub(&self, _: u64) -> bool {
            true
        }
        fn name_evidence(&self, _: u64) -> Option<String> {
            self.0.then(|| "elf_import".to_owned())
        }
    }
    let recover = |exact| {
        crate::decompile::pipeline::native(
            program(vec![
                set("rdi", 9),
                call(CallConvention::SysvAmd64, None),
                ret(),
            ]),
            Some(side("elf", "x86_64")),
            crate::decompile::profile::current(),
            &crate::decompile::ssa_build::BuildOptions {
                call_results: true,
                ..Default::default()
            },
            &Runtime(exact),
        )
    };
    let output = recover(true);
    let call = &output.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(
        (call.args.len(), call.arity),
        (0, Source::Prototype),
        "{}",
        text(&output)
    );
    assert_eq!(
        call.signature_evidence,
        Some(SignatureEvidence::DocumentedDeclaration)
    );
    let lookalike = recover(false);
    let call = &lookalike.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!((call.args.len(), call.arity), (1, Source::Heuristic));
}

#[test]
fn a_tail_jump_after_a_join_passes_the_joined_arguments() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    // python3.12 0x6f9400: `test rsi, rsi; je cold; L: mov edx, 9;
    // jmp strncpy` with `cold: mov esi, K; jmp L`.
    let ir = function(vec![
        block(
            0,
            &[2, 0x30],
            vec![compare(read("rsi"), constant(0)), branch(0x30, Some("e"))],
        ),
        block(2, &[0x9000], vec![set("rdx", 9), branch(0x9000, None)]),
        block(0x30, &[2], vec![set("rsi", 0x70ae96), branch(2, None)]),
    ]);
    let mut side = side("elf", "x86_64");
    side.tail_jumps = vec![3];
    let printed = text(&run(&ir, Some(side)));
    // rdi, never named, is passed as it arrived; rsi is the join.
    assert!(
        printed.contains("return sub_9000(rdi, ") && printed.contains(", 9); /* tail call */"),
        "{printed}"
    );
}

#[test]
fn an_indirect_jump_through_a_code_pointer_in_tail_position_is_a_tail_call() {
    use crate::decompile::ssa_build::tests::{block, function};
    // jmp [rcx + 0x10]: a method slot of the object in rcx.
    let jump = |target: Value| Effect::Branch {
        target: ControlTarget::Indirect { value: target },
        condition: None,
    };
    let ir = function(vec![block(0, &[], vec![jump(load(based("rcx", 0x10)))])]);
    let printed = text(&run(&ir, Some(side("elf", "x86_64"))));
    assert!(printed.contains("/* tail call */"), "{printed}");
    assert!(!printed.contains("__jump_indirect"), "{printed}");
    // jmp [0x5000 + rdi*8]: a destination computed from an index (a
    // dispatch table) is no code pointer as such and stays unresolved.
    let indexed = crate::ir::EffectiveAddress::from(crate::ir::EffectiveAddressParts {
        index: Some(crate::decompile::ssa_build::tests::slice("rdi", 0, 64)),
        scale: 8,
        displacement: 0x5000,
        absolute: None,
        ..absolute(0).into_parts()
    });
    let ir = function(vec![block(0, &[], vec![jump(load(indexed))])]);
    let printed = text(&run(&ir, Some(side("elf", "x86_64"))));
    assert!(printed.contains("__jump_indirect"), "{printed}");
}

#[test]
fn a_tail_jump_keeps_the_note_of_a_table_row_outside_the_blocks() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    use crate::jump_table::{JumpTableEntry, JumpTableEvidence};
    // 0: test rdi; je 0x30. 2: jmp 0x9000 (a tail jump).
    // 0x30: jmp [0x5000 + rdi*8] with rows 0x40 and 0x99; only 0x40 was
    // recovered, so an edge still leaves the blocks after the tail jump
    // is converted.
    let indexed = crate::ir::EffectiveAddress::from(crate::ir::EffectiveAddressParts {
        index: Some(crate::decompile::ssa_build::tests::slice("rdi", 0, 64)),
        scale: 8,
        displacement: 0x5000,
        absolute: None,
        ..absolute(0).into_parts()
    });
    let dispatch = Effect::Branch {
        target: ControlTarget::Indirect {
            value: load(indexed),
        },
        condition: None,
    };
    let ir = function(vec![
        block(
            0,
            &[2, 0x30],
            vec![compare(read("rdi"), constant(0)), branch(0x30, Some("e"))],
        ),
        block(2, &[0x9000], vec![branch(0x9000, None)]),
        block(0x30, &[0x40, 0x99], vec![dispatch]),
        block(0x40, &[], vec![ret()]),
    ]);
    let row = |index: u32, target_address: u64| JumpTableEntry {
        index,
        entry_address: 0x5000 + u64::from(index) * 8,
        file_offset: 0,
        bytes: String::new(),
        target_address,
    };
    let table = JumpTableEvidence {
        encoding: "absolute64".to_owned(),
        selector: "rdi".to_owned(),
        guard_address: 0,
        alternate_guard_address: None,
        extra_guard_addresses: Vec::new(),
        index_remap: None,
        selector_proof: None,
        reentry_guards: Vec::new(),
        default_address: Some(0),
        table_address: 0x5000,
        table_file_offset: 0,
        target_base: None,
        entries: vec![row(0, 0x40), row(1, 0x99)],
        assumptions: Vec::new(),
    };
    let build = |rows: Vec<JumpTableEntry>| {
        let mut ir = ir.clone();
        ir.blocks[2].successors = rows.iter().map(|row| row.target_address).collect();
        let mut function = crate::decompile::ssa_build::build(&ir, &Default::default())
            .expect("build")
            .function;
        // The tail jump's target is outside the blocks either way.
        assert!(function.has_issue(IssueKind::MissingSuccessor));
        let mut side = side("elf", "x86_64");
        side.tail_jumps = vec![2];
        side.jump_tables = vec![(
            0x30,
            JumpTableEvidence {
                entries: rows,
                ..table.clone()
            },
        )];
        assert_eq!(prepare(&mut function, Some(&side), 0), 1);
        function.has_issue(IssueKind::MissingSuccessor)
    };
    assert!(build(table.entries.clone()));
    // With every row a block, only the converted jump left the blocks.
    assert!(!build(vec![row(0, 0x40)]));
}

#[test]
fn a_jump_left_as_it_is_adds_nothing_to_the_function() {
    use crate::decompile::ssa_build::tests::{block, function};
    // jmp rcx in a function that touches no memory: with no memory state
    // the jump stays unresolved, and the argument registers the function
    // never names (rdx, r8, r9) are not added to it.
    let jump = Effect::Branch {
        target: ControlTarget::Indirect { value: read("rcx") },
        condition: None,
    };
    let ir = function(vec![block(0, &[], vec![jump])]);
    let mut function = crate::decompile::ssa_build::build(&ir, &Default::default())
        .expect("build")
        .function;
    let (vars, values) = (function.vars.len(), function.values.len());
    assert_eq!(prepare(&mut function, Some(&side("pe", "x86_64")), 0), 0);
    assert_eq!((function.vars.len(), function.values.len()), (vars, values));
}

#[test]
fn import_names_from_the_image_cannot_break_out_of_an_identifier() {
    let target = |name: Option<&str>, ordinal| import(0x3000, "evil*/.dll", name, ordinal).target;
    assert_eq!(
        import_name(&target(Some("CreateFileW"), None)),
        "CreateFileW"
    );
    assert_eq!(import_name(&target(Some("?f@@YAXXZ"), None)), "?f@@YAXXZ");
    // Comment terminators, quotes, brackets, spaces and newlines are
    // replaced; a leading digit is prefixed.
    assert_eq!(
        import_name(&target(Some("a*/b\n(c) \"d\""), None)),
        "a__b__c___d_"
    );
    assert_eq!(import_name(&target(Some("9lives"), None)), "_9lives");
    assert_eq!(import_name(&target(None, Some(17))), "evil___ordinal_17");
    assert_eq!(import_name(&target(None, None)), "import_3000");
    assert_eq!(import_name(&target(Some(""), Some(3))), "evil___ordinal_3");
    let long = "x".repeat(4_000);
    assert_eq!(import_name(&target(Some(&long), None)).len(), 160);
}

#[test]
fn an_ordinal_import_of_a_dotted_library_is_one_identifier() {
    // shell32 imports ordinal 850 of `Windows.Storage.dll`. C has no `.` in
    // an identifier, so the name is the library stem with its dot spelled
    // `_`, then `_ordinal_850`.
    let target = import(0x3000, "Windows.Storage.dll", None, Some(850)).target;
    assert_eq!(import_name(&target), "Windows_Storage_ordinal_850");
    assert_eq!(import_display_name(&target), "Windows_Storage_ordinal_850");
}

/// A name source as a table of the image would answer it: one function
/// name at 0x9000 and at the entry, one import bound to the slot 0x5000.
struct Tables;

impl CalleeSource for Tables {
    fn name(&self, address: u64) -> Option<String> {
        match address {
            0x9000 => Some("ns::Helper".to_owned()),
            0 => Some("entry_point".to_owned()),
            _ => None,
        }
    }

    fn slot_name(&self, slot: u64) -> Option<String> {
        (slot == 0x5000).then(|| "free".to_owned())
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        // free(void *): one parameter.
        matches!(callee, Callee::Slot(0x5000)).then_some(Prototype {
            parameters: 1,
            variadic: false,
            row: 7,
        })
    }
}

fn native_with(
    ir: FunctionIr,
    format: &str,
    source: &dyn CalleeSource,
) -> crate::decompile::pipeline::Output {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    crate::decompile::pipeline::native(
        ir,
        Some(side(format, "x86_64")),
        crate::decompile::profile::native(),
        &options,
        source,
    )
}

#[test]
fn a_call_through_a_named_slot_takes_the_imported_name() {
    // mov rdi, 1; call [0x5000]: the target is read from a slot that a
    // relocation binds to `free`.
    let ir = program(vec![
        set("rdi", 1),
        Effect::AbiCall {
            target: ControlTarget::Indirect {
                value: load(absolute(0x5000)),
            },
            convention: CallConvention::SysvAmd64,
            link_address: None,
            go_evidence: None,
        },
        ret(),
    ]);
    let output = native_with(ir, "elf", &Tables);
    let emitted = output.emitted.as_ref().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(call.kind, CalleeKind::Symbol);
    assert_eq!(call.name.as_deref(), Some("free"));
    assert_eq!(call.slot, Some(0x5000));
    assert_eq!(call.target, None);
    assert_eq!(call.arity, Source::Prototype);
    assert!(text(&output).contains("free(1);"), "{}", text(&output));
    // The slot is kept as the call's evidence.
    let provenance = output.provenance.as_ref().unwrap();
    assert_eq!(provenance.calls[0].import_slot, Some(0x5000));
    // Without a name for the slot the call stays indirect.
    let ir = program(vec![
        Effect::AbiCall {
            target: ControlTarget::Indirect {
                value: load(absolute(0x6000)),
            },
            convention: CallConvention::SysvAmd64,
            link_address: None,
            go_evidence: None,
        },
        ret(),
    ]);
    let output = native_with(ir, "elf", &Tables);
    let emitted = output.emitted.as_ref().unwrap();
    assert_eq!(emitted.calls.calls[0].kind, CalleeKind::Indirect);
    assert_eq!(emitted.calls.calls[0].slot, None);
}

/// A PE image's tables: the load configuration names the CFG dispatch slot
/// 0x7000, the import table binds the slot 0x5000 to `CoTaskMemFree`, and
/// an export names 0x9000 `DllMain`.
struct Guarded;

impl CalleeSource for Guarded {
    fn name(&self, address: u64) -> Option<String> {
        (address == 0x9000).then(|| "DllMain".to_owned())
    }

    fn slot_name(&self, slot: u64) -> Option<String> {
        match slot {
            0x7000 => Some("_guard_dispatch_icall".to_owned()),
            0x5000 => Some("CoTaskMemFree".to_owned()),
            _ => None,
        }
    }
}

#[test]
fn a_cfg_dispatch_whose_target_register_is_known_takes_the_target_name() {
    // `mov rax, [0x5000]; mov rcx, 7; call [0x7000]`: the dispatcher jumps to
    // RAX with the arguments in place, so the call is a call of the import
    // bound to 0x5000 (what `__guard_dispatch_icall_fptr` does in winnt.h's
    // description of CFG: it validates and jumps to RAX).
    let guarded = |rax: Value| {
        program(vec![
            adjust("rsp", -0x28),
            write("rax", rax),
            set("rcx", 7),
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(0x7000)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            adjust("rsp", 0x28),
            ret(),
        ])
    };
    let output = native_with(guarded(load(absolute(0x5000))), "pe", &Guarded);
    let printed = text(&output);
    let emitted = output.emitted.as_ref().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected: {printed}");
    };
    assert_eq!(call.name.as_deref(), Some("CoTaskMemFree"), "{printed}");
    assert_eq!(call.slot, Some(0x5000));
    assert_eq!(call.via.as_deref(), Some("_guard_dispatch_icall"));
    assert!(
        printed.contains("/* via _guard_dispatch_icall */"),
        "{printed}"
    );
    assert!(!printed.contains("_guard_dispatch_icall("), "{printed}");

    // A constant code address an export names.
    let output = native_with(guarded(constant(0x9000)), "pe", &Guarded);
    let call = &output.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(call.name.as_deref(), Some("DllMain"), "{}", text(&output));
    assert_eq!(call.target, Some(0x9000));

    // A target read from an object (a vtable slot): no name, the call keeps
    // the dispatcher's and nothing claims otherwise.
    let output = native_with(guarded(load(based("rdx", 0x18))), "pe", &Guarded);
    let call = &output.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(
        call.name.as_deref(),
        Some("_guard_dispatch_icall"),
        "{}",
        text(&output)
    );
    assert_eq!(call.via, None);
    // A constant nothing names keeps the dispatcher's name too.
    let output = native_with(guarded(constant(0x8000)), "pe", &Guarded);
    let call = &output.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(
        call.name.as_deref(),
        Some("_guard_dispatch_icall"),
        "{}",
        text(&output)
    );
}

/// shell32 `0x180236a94` (and `0x1802785e4`): an object a call returned is
/// set up with stores and calls and then released through its vtable,
/// `mov rax, [rbx]; mov rcx, rbx; mov rax, [rax+8]; call
/// __guard_dispatch_icall`. The dispatcher jumps to RAX.
fn dispatch_after_history(stores: u64) -> FunctionIr {
    let mut effects = vec![
        adjust("rsp", -0x28),
        call(CallConvention::MicrosoftX64, None),
        write("rbx", read("rax")),
    ];
    for index in 0..stores {
        effects.push(store(
            based("rbx", 0x10 + 8 * index as i64),
            add(read("rdx"), constant(index + 1)),
        ));
    }
    effects.extend([
        write("rax", load(based("rbx", 0))),
        write("rcx", read("rbx")),
        write("rax", load(based("rax", 8))),
        Effect::AbiCall {
            target: ControlTarget::Indirect {
                value: load(absolute(0x7000)),
            },
            convention: CallConvention::MicrosoftX64,
            link_address: None,
            go_evidence: None,
        },
        adjust("rsp", 0x28),
        ret(),
    ]);
    program(effects)
}

#[test]
fn a_cfg_dispatch_shows_its_target_however_long_the_history_of_the_object() {
    // The dispatcher's contract hands it the target in RAX. Whether the
    // register was computed "for the call alone" is not in question, and
    // the size of the expression behind the object must not decide whether
    // the target is printed: without it the text is a call of the
    // dispatcher with no target at all.
    let row_75 = crate::decompile::profile::x86_carried_load();
    for stores in [1, 80] {
        let options = crate::decompile::ssa_build::BuildOptions {
            call_results: true,
            ..Default::default()
        };
        let output = crate::decompile::pipeline::native(
            dispatch_after_history(stores),
            Some(side("pe", "x86_64")),
            row_75,
            &options,
            &Guarded,
        );
        let printed = text(&output);
        let emitted = output.emitted.as_ref().unwrap();
        let call = emitted
            .calls
            .calls
            .iter()
            .find(|call| call.name.as_deref() == Some("_guard_dispatch_icall"))
            .unwrap_or_else(|| panic!("a dispatch call expected: {printed}"));
        assert!(
            call.carried.is_some(),
            "{stores} stores: no target register\n{printed}"
        );
        assert!(
            printed.contains("_guard_dispatch_icall(")
                && printed.contains(", rax=*(uint64_t*)(*(uint64_t*)"),
            "{stores} stores:\n{printed}"
        );
    }
    // Rows before 75 keep their saved bytes: there the long history still
    // hides the target, and the short one shows it.
    for (stores, shown) in [(1, true), (80, false)] {
        let output = native_with(dispatch_after_history(stores), "pe", &Guarded);
        let carried = output
            .emitted
            .as_ref()
            .unwrap()
            .calls
            .calls
            .iter()
            .find(|call| call.name.as_deref() == Some("_guard_dispatch_icall"))
            .map(|call| call.carried.is_some());
        assert_eq!(carried, Some(shown), "{stores} stores, the native row");
    }
}

fn row_81(ir: FunctionIr, source: &dyn CalleeSource) -> crate::decompile::pipeline::Output {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let row = crate::decompile::profile::with_readable(
        crate::decompile::profile::with_explicit_call_arguments(
            crate::decompile::profile::x86_guard_dispatch(),
        ),
    );
    assert!(row.dispatches_guard_targets());
    crate::decompile::pipeline::native(ir, Some(side("pe", "x86_64")), row, &options, source)
}

/// Windows queue #8: from row 81 a dispatch whose target no table names
/// is a call through the target, with the call's own arguments (rcx here,
/// as at the dispatch), and the dispatcher in a note; row 75 keeps
/// `_guard_dispatch_icall(..., rax=...)`.
#[test]
fn a_cfg_dispatch_is_a_call_through_its_target_from_row_81() {
    let output = row_81(dispatch_after_history(80), &Guarded);
    let printed = text(&output);
    let emitted = output.emitted.as_ref().unwrap();
    let call = emitted
        .calls
        .calls
        .iter()
        .find(|call| call.cfg_dispatch)
        .unwrap_or_else(|| panic!("a dispatch call expected: {printed}"));
    assert_eq!(call.name.as_deref(), Some("_guard_dispatch_icall"));
    assert!(call.carried.is_some());
    assert!(
        printed.contains("(**(uint64_t*)(*(uint64_t*)")
            && printed.contains("/* via _guard_dispatch_icall, the Control Flow Guard dispatch */"),
        "{printed}"
    );
    assert!(
        !printed.contains("_guard_dispatch_icall(") && !printed.contains("rax="),
        "{printed}"
    );
    // The arguments are the call's (rcx, the object), not the target.
    assert!(
        call.args
            .iter()
            .all(|arg| arg.value != call.carried.unwrap().value),
        "{printed}"
    );
    // A target a table names keeps its name, as before.
    let named = row_81(
        program(vec![
            adjust("rsp", -0x28),
            write("rax", load(absolute(0x5000))),
            set("rcx", 7),
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(0x7000)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            adjust("rsp", 0x28),
            ret(),
        ]),
        &Guarded,
    );
    let call = &named.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(call.name.as_deref(), Some("CoTaskMemFree"));
    assert!(!call.cfg_dispatch);
}

/// An image without a load configuration (bootmgfw.efi): a direct call to
/// a `jmp [slot]` thunk whose slot holds the address of `jmp rax`.
struct UnnamedGuard;

impl CalleeSource for UnnamedGuard {
    fn guard_dispatch_start(&self, address: u64) -> bool {
        address == 0x6000
    }

    fn guard_dispatch_slot(&self, slot: u64) -> bool {
        slot == 0x7010
    }
}

/// `call [slot]` straight through the dispatch slot of such an image.
#[test]
fn a_call_through_an_unnamed_dispatch_slot_shows_its_target() {
    let output = row_81(
        program(vec![
            adjust("rsp", -0x28),
            write("rax", load(based("rcx", 0x10))),
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(0x7010)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            adjust("rsp", 0x28),
            ret(),
        ]),
        &UnnamedGuard,
    );
    let printed = text(&output);
    assert!(
        printed.contains("(**(uint64_t*)(rcx + 0x10))(")
            && printed.contains("/* via _guard_dispatch_icall, the Control Flow Guard dispatch */")
            && !printed.contains("0x7010"),
        "{printed}"
    );
}

#[test]
fn a_dispatch_the_load_configuration_does_not_name_is_found_by_its_routine() {
    let ir = || {
        program(vec![
            adjust("rsp", -0x28),
            write("rax", load(based("rcx", 8))),
            Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x6000 },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            adjust("rsp", 0x28),
            ret(),
        ])
    };
    let output = row_81(ir(), &UnnamedGuard);
    let printed = text(&output);
    assert!(
        printed.contains("(**(uint64_t*)(rcx + 8))(")
            && printed.contains("/* via sub_6000, the Control Flow Guard dispatch */"),
        "{printed}"
    );
    // Row 75 does not ask: the thunk is an ordinary callee there.
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let old = crate::decompile::pipeline::native(
        ir(),
        Some(side("pe", "x86_64")),
        crate::decompile::profile::x86_carried_load(),
        &options,
        &UnnamedGuard,
    );
    assert!(text(&old).contains("sub_6000("), "{}", text(&old));
}

/// `_guard_check_icall` takes the target in rcx and returns: one argument.
struct CheckSlot;

impl CalleeSource for CheckSlot {
    fn slot_name(&self, slot: u64) -> Option<String> {
        (slot == 0x7008).then(|| "_guard_check_icall".to_owned())
    }
}

#[test]
fn a_cfg_check_shows_the_target_it_checks() {
    let output = row_81(
        program(vec![
            adjust("rsp", -0x28),
            write("rcx", load(based("rdx", 0x10))),
            set("r8", 3),
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(0x7008)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            },
            adjust("rsp", 0x28),
            ret(),
        ]),
        &CheckSlot,
    );
    let call = &output.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(call.name.as_deref(), Some("_guard_check_icall"));
    assert_eq!(call.args.len(), 1, "{}", text(&output));
}

/// A source that knows the function at 0x9000 only from a vtable slot.
struct VtableSlot;

impl CalleeSource for VtableSlot {
    fn inferred_name(&self, address: u64) -> Option<String> {
        (address == 0x9000).then(|| "vtable_5000::vfunc_1".to_owned())
    }
}

#[test]
fn a_callee_named_by_a_vtable_slot_is_printed_under_that_name_and_stays_an_address() {
    let ir = program(vec![
        set("rdi", 2),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let output = native_with(ir, "elf", &VtableSlot);
    let printed = text(&output);
    assert!(printed.contains("vtable_5000::vfunc_1(2);"), "{printed}");
    let emitted = output.emitted.as_ref().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    // The name is inferred, not read from a table: the callee is still an
    // address, and the printed name's token is derived, not observed.
    assert_eq!(call.kind, CalleeKind::Address);
    assert_eq!(call.target, Some(0x9000));
    assert_eq!(VtableSlot.start(0x9000), None);
}

#[test]
fn a_named_entry_and_callee_are_printed_under_their_names() {
    let ir = program(vec![
        set("rdi", 2),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let output = native_with(ir, "elf", &Tables);
    let printed = text(&output);
    // A qualified name keeps its scope separator.
    assert!(printed.contains("ns::Helper(2);"), "{printed}");
    // The program's entry is address 0, which the source names: the name is
    // recorded in the summary. The definition line keeps the address name,
    // which the emitter owns (and the gate's C parser counts the definition
    // line as a call, so a name there would score as a named call).
    let summary = &output.emitted.as_ref().unwrap().summary;
    assert_eq!(summary.name.as_deref(), Some("entry_point"));
    assert!(printed.contains(" sub_0("), "{printed}");
    // Without a source the summary has no name.
    let ir = program(vec![
        set("rdi", 2),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let output = native_with(ir, "elf", &NoCallees);
    assert_eq!(output.emitted.as_ref().unwrap().summary.name, None);
    assert!(text(&output).contains(" sub_0("), "{}", text(&output));
}

#[test]
fn go_register_abi_calls_show_their_integer_arguments() {
    // Go's ABIInternal on amd64 passes integer arguments in RAX, RBX, RCX,
    // RDI, RSI, R8, R9, R10, R11 (Go internal ABI specification).
    assert_eq!(
        argument_registers(CallConvention::GoInternalAmd64),
        ["rax", "rbx", "rcx", "rdi", "rsi", "r8", "r9", "r10", "r11"]
    );
    // On arm64 it is R0 through R15.
    assert_eq!(
        argument_registers(CallConvention::GoInternalArm64).len(),
        16
    );
    assert_eq!(
        argument_registers(CallConvention::GoInternalArm64)[15],
        "x15"
    );
    let ir = program(vec![
        set("rbx", 2),
        set("rax", 1),
        call(CallConvention::GoInternalAmd64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let emitted = output.emitted.as_ref().unwrap();
    let function = output.ssa.hir().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(places(function, call), ["rax", "rbx"]);
}

#[test]
fn decorated_imports_are_printed_qualified() {
    let target = |name: &str| import(0x3000, "SHLWAPI.dll", Some(name), None).target;
    assert_eq!(
        import_display_name(&target("?Release@CFoo@@UEAAKXZ")),
        "CFoo::Release"
    );
    // A plain name and an undecodable decoration fall back to the raw name.
    assert_eq!(import_display_name(&target("CreateFileW")), "CreateFileW");
    assert_eq!(
        import_display_name(&target("??$Make@H@@YAXXZ")),
        import_name(&target("??$Make@H@@YAXXZ"))
    );
}

#[test]
fn a_prototype_source_fixes_the_argument_count() {
    struct Declared;
    impl CalleeSource for Declared {
        fn name(&self, address: u64) -> Option<String> {
            (address == 0x9000).then(|| "checked_add".to_owned())
        }

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            matches!(callee, Callee::Address(0x9000)).then_some(Prototype {
                parameters: 2,
                variadic: false,
                row: 4,
            })
        }
    }
    // Three registers are set, but the declared callee takes two.
    let ir = program(vec![
        set("r8", 3),
        set("rdx", 2),
        set("rcx", 1),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let output = crate::decompile::pipeline::native(
        ir,
        Some(side("pe", "x86_64")),
        crate::decompile::profile::native(),
        &options,
        &Declared,
    );
    let emitted = output.emitted.as_ref().unwrap();
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(call.kind, CalleeKind::Symbol);
    assert_eq!(call.arity, Source::Prototype);
    assert_eq!(call.args.len(), 2);
    assert!(
        call.args
            .iter()
            .all(|arg| arg.confidence == Confidence::High)
    );
    assert!(
        text(&output).contains("checked_add(1, 2);"),
        "{}",
        text(&output)
    );
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(confidence.prototype_calls, 1);
    assert_eq!(confidence.heuristic_arity_calls, 0);
}

fn xor(left: Value, right: Value) -> Value {
    Value::Binary {
        op: BinaryOp::Xor,
        left: Box::new(left),
        right: Box::new(right),
        bits: 64,
    }
}

fn header(text: &str) -> &str {
    text.lines().next().unwrap_or_default()
}

#[test]
fn a_return_register_set_for_a_call_alone_is_shown_with_the_call() {
    // The Microsoft x64 convention passes nothing in RAX. `mov rax, [rcx];
    // mov rax, [rax+8]; call helper` therefore hands the helper a value
    // outside the convention, as code built with an indirect-call guard
    // hands the guard its target. Nothing else reads the value: without
    // showing it the real subject of the call would be dropped as dead.
    let ir = program(vec![
        adjust("rsp", -0x28),
        write("rax", load(based("rcx", 0))),
        write("rax", load(based("rax", 8))),
        call(CallConvention::MicrosoftX64, None),
        adjust("rsp", 0x28),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    assert!(
        text.contains("sub_9000(rax=*(uint64_t*)(*(uint64_t*)rcx + 8));"),
        "{text}"
    );
    assert!(
        header(&text).contains("rax is set for 1 call, which the convention does not pass"),
        "{text}"
    );
    let emitted = output.emitted.as_ref().unwrap();
    let function = output.ssa.hir().unwrap();
    let carried = emitted.calls.calls[0].carried.expect("a carried register");
    assert!(
        matches!(carried.place, ArgPlace::Register(var) if function.var_name(var) == "rax"),
        "{carried:?}"
    );
    // It is no argument of the convention, and it lowers the confidence.
    assert!(emitted.calls.calls[0].args.is_empty());
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(confidence.min, Confidence::Low);
    // RCX is read through it, so RCX is a parameter.
    assert_eq!(emitted.summary.params.len(), 1, "{text}");
    assert_eq!(check_traces("carried", &ir, &output), 6);
    check_citations("carried", &output);
    let provenance = output.provenance.as_ref().unwrap();
    assert_eq!(
        provenance.calls[0].carried_register.as_deref(),
        Some("rax"),
        "{text}"
    );
}

#[test]
fn a_return_register_something_else_reads_is_a_leftover_and_not_shown() {
    // The value is stored before the call: RAX merely still holds it.
    let ir = program(vec![
        write("rax", load(based("rcx", 0))),
        store(based("rdx", 0), read("rax")),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    assert!(!text.contains("rax="), "{text}");
    assert!(
        output.emitted.as_ref().unwrap().calls.calls[0]
            .carried
            .is_none()
    );
    assert_eq!(check_traces("leftover", &ir, &output), 6);

    // `mov eax, [rcx]; mov [rdx], eax; call`: the store read the 32 bits
    // the load produced; RAX still holds their zero extension, which only
    // the call could read. The result of the instruction was used
    // elsewhere, so this is a leftover too.
    let ir = program(vec![
        Effect::Write {
            destination: location("rax", 0, 32),
            value: Value::Read {
                location: Box::new(memory(based("rcx", 0), 32)),
            },
            zero_extend_upper: true,
        },
        Effect::Write {
            destination: memory(based("rdx", 0), 32),
            value: read_bits("rax", 32),
            zero_extend_upper: false,
        },
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text_of(&output);
    assert!(!text.contains("rax="), "{text}");
    assert_eq!(check_traces("narrow leftover", &ir, &output), 6);

    // The result of an earlier call that is still in RAX is no evidence
    // either: most calls leave a result nobody reads.
    let ir = program(vec![
        set("rcx", 1),
        call(CallConvention::MicrosoftX64, None),
        set("rcx", 2),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text_of(&output);
    assert!(!text.contains("rax="), "{text}");
    assert!(!header(&text).contains("rax is set"), "{text}");

    // System V passes the count of vector registers of a variadic call in
    // AL: RAX set before a call is within that convention.
    let ir = program(vec![
        set("rax", 0),
        set("rdi", 1),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("elf", "x86_64")));
    let text = text_of(&output);
    assert!(text.contains("sub_9000(1);"), "{text}");
    assert!(!header(&text).contains("rax is set"), "{text}");
}

/// A function protected by a stack cookie, as MSVC emits it: the cookie
/// is stored scrambled with RSP, the return value is computed, and the
/// check is called with the unscrambled cookie in the first argument
/// register just before the return.
fn cookie_protected(convention: CallConvention, first: &str) -> FunctionIr {
    program(vec![
        adjust("rsp", -0x38),
        store(based("rsp", 0x28), xor(load(absolute(0x5000)), read("rsp"))),
        write("rax", load(based("rdx", 0))),
        write(first, xor(load(based("rsp", 0x28)), read("rsp"))),
        call(convention, None),
        adjust("rsp", 0x38),
        ret(),
    ])
}

#[test]
fn a_stack_cookie_check_keeps_the_return_value_under_the_microsoft_convention() {
    // The return value is in RAX before the check is called, and the
    // function returns it: the checking routine changes no register its
    // caller reads. Returning the "result" of the check would name the
    // wrong value in every protected function.
    let ir = cookie_protected(CallConvention::MicrosoftX64, "rcx");
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    // The check passes while the cookie is intact, which the header
    // states: it runs but is not printed, and neither is the store of the
    // cookie that only it reads. The value loaded before it is returned.
    assert!(text.contains("return *(uint64_t*)rdx;"), "{text}");
    assert!(!text.contains("__security_check_cookie("), "{text}");
    assert!(
        header(&text).contains("the stack cookie is intact: 1 check and its store not shown"),
        "{text}"
    );
    // The callee is named after MSVC's check routine: the name follows from
    // the shape of the call, and the target address stays the call's own.
    assert_eq!(
        output.emitted.as_ref().unwrap().calls.calls[0]
            .name
            .as_deref(),
        Some("__security_check_cookie")
    );
    assert!(!text.contains("sub_9000"), "{text}");
    let call = &output.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!(
        (call.kind, call.target),
        (CalleeKind::Address, Some(0x9000))
    );
    // It is an assumption about this callee, and it is listed as one.
    assert!(
        header(&text).contains("1 stack-cookie check taken to keep rax"),
        "{text}"
    );
    let emitted = output.emitted.as_ref().unwrap();
    assert!(emitted.calls.calls[0].keeps_result);
    assert!(emitted.calls.calls[0].carried.is_none());
    assert_eq!(emitted.summary.returns, Returns::Value);
    let confidence = output.decompilation.confidence.as_ref().unwrap();
    assert_eq!(confidence.min, Confidence::Low);
    assert_eq!(confidence.abi_assumed_calls, 1);
    assert!(output.provenance.as_ref().unwrap().calls[0].keeps_result);
    assert_eq!(check_traces("cookie", &ir, &output), 6);
    check_citations("cookie", &output);
}

#[test]
fn only_a_loaded_value_scrambled_with_the_stack_pointer_marks_a_stack_cookie_check() {
    // The same code with an argument that is a loaded value combined with
    // something other than a stack address: an ordinary call, whose
    // result is returned.
    let ir = program(vec![
        adjust("rsp", -0x38),
        write("rax", load(based("rdx", 0))),
        write("rcx", xor(load(based("r8", 0)), read("r9"))),
        call(CallConvention::MicrosoftX64, None),
        adjust("rsp", 0x38),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text(&output);
    assert!(text.contains("return sub_9000("), "{text}");
    assert!(!header(&text).contains("stack-cookie"), "{text}");
    assert!(!output.emitted.as_ref().unwrap().calls.calls[0].keeps_result);
    assert_eq!(check_traces("not a cookie", &ir, &output), 6);

    // A fragment that starts inside a protected function reads the cookie
    // through a frame register it did not set up, and scrambles it with
    // the stack pointer it was entered with: still the check.
    let ir = program(vec![
        write("rax", load(based("rdx", 0))),
        write("rcx", xor(load(based("rbp", -9)), read("rsp"))),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let output = run(&ir, Some(side("pe", "x86_64")));
    let text = text_of(&output);
    // Its reload is not of this frame: the check is left out, the load
    // through the frame register stays with nothing to show it.
    assert!(!text.contains("__security_check_cookie("), "{text}");
    assert!(text.contains("return *(uint64_t*)rdx;"), "{text}");
    assert!(header(&text).contains("stack-cookie"), "{text}");
    assert!(
        header(&text).contains("the stack cookie is intact: 1 check not shown"),
        "{text}"
    );
    assert_eq!(check_traces("fragment cookie", &ir, &output), 6);

    // Under System V RAX is an input of the convention and the check is
    // reached only on failure; the result of the call stays its own.
    let ir = cookie_protected(CallConvention::SysvAmd64, "rdi");
    let output = run(&ir, Some(side("elf", "x86_64")));
    let text = text_of(&output);
    assert!(!header(&text).contains("stack-cookie"), "{text}");
    assert!(!output.emitted.as_ref().unwrap().calls.calls[0].keeps_result);
    // Nor is it named after the MSVC routine.
    assert!(!text.contains("__security_check_cookie"), "{text}");
    assert_eq!(check_traces("sysv cookie", &ir, &output), 6);
}

#[test]
fn random_programs_keep_their_trace_as_a_microsoft_x64_image() {
    use crate::decompile::dom::tests::Rng;
    use crate::decompile::ssa_build::tests::Generator;

    let mut generator = Generator {
        rng: Rng(0x5eed_ca11),
    };
    let mut compared = 0;
    for round in 0..200 {
        let ir = generator.function();
        let name = format!("random program {round}");
        let output = run(&ir, Some(side("pe", "x86_64")));
        compared += check_traces(&name, &ir, &output);
        check_citations(&name, &output);
    }
    assert!(compared >= 1_000, "{compared}");
}

/// `bl 0x9000` from Go code whose callee the runtime tables do not prove:
/// the lifter's `GoUnresolved`, with the caller's table evidence.
fn unproven_go_call(next: u64) -> Effect {
    Effect::AbiCall {
        target: ControlTarget::Direct { address: 0x9000 },
        convention: CallConvention::GoUnresolved,
        link_address: Some(next),
        go_evidence: Some(Box::new(crate::analysis::GoCallEvidence {
            layout: crate::go_pclntab::GoPclnLayout::Go120,
            caller_entry: 0,
            caller_table_entry_file_offset: 0x100,
            callee: None,
            stack_callee: None,
            abi: None,
        })),
    }
}

#[test]
fn go_indirect_call_can_consume_a_pointer_after_an_argument_gap() {
    use crate::decompile::{pipeline, profile, ssa_build::BuildOptions};
    use crate::go_pclntab::GoFrame;
    struct Method;
    impl CalleeSource for Method {
        fn go_frame(&self, _: u64) -> Option<GoFrame> {
            Some(GoFrame::Stack(80))
        }
    }
    let render = |overwrite, damage, layer| {
        // The builder consumes a separate program for each alias scenario.
        let mut effects = vec![
            write("r12", load(based("rax", 16))),
            write("rcx", add(read("rsp"), constant(8))),
        ];
        for i in (0..80).step_by(16) {
            effects.push(Effect::Write {
                destination: location("xmm0", 0, 128),
                // IR owns the address of the source vector.
                value: Value::Read {
                    location: Box::new(memory(based("rsp", 8 + i), 128)),
                },
                zero_extend_upper: false,
            });
            for dest in [88 + i, -96 + i] {
                effects.push(Effect::Write {
                    destination: memory(based("rsp", dest), 128),
                    value: read_bits("xmm0", 128),
                    zero_extend_upper: false,
                });
            }
        }
        if damage {
            effects.push(store(based("rsp", -64), constant(3)));
        }
        if overwrite {
            effects.push(set("rcx", 0));
        }
        let Effect::AbiCall { go_evidence, .. } = unproven_go_call(12) else {
            unreachable!()
        };
        effects.extend([
            write("rax", add(read("rsp"), constant((-96i64) as u64))),
            Effect::AbiCall {
                target: ControlTarget::Indirect { value: read("r12") },
                convention: CallConvention::GoInternalAmd64,
                link_address: None,
                go_evidence,
            },
            set("rax", 9),
            ret(),
        ]);
        text(&pipeline::native(
            program(effects),
            Some(side("elf", "x86_64")),
            layer,
            &BuildOptions::default(),
            &Method,
        ))
    };
    let previous = profile::profile(0xffff_ffff_ffff_b43d).unwrap();
    let old = render(false, false, previous);
    assert!(old.contains("return stack_58;"), "{old}");
    for damage in [false, true] {
        let body = render(false, damage, profile::current());
        assert!(body.contains("go_stack_80_t stack_8)"), "{body}");
        assert!(
            body.contains("return *(go_stack_80_t*)(entry_rsp + 0x58);"),
            "{body}"
        );
        assert!(!body.contains("stack_8.bytes"), "{body}");
    }
    let clean = render(true, false, profile::current());
    assert!(clean.contains("return stack_58;"), "{clean}");
}

#[test]
fn go_frame_returns_the_written_stack_value() {
    use crate::decompile::{
        pipeline, profile,
        ssa_build::{
            BuildOptions,
            tests::{block, function},
        },
    };
    use crate::go_pclntab::GoFrame;
    struct Method;
    impl CalleeSource for Method {
        fn go_frame(&self, _: u64) -> Option<GoFrame> {
            Some(GoFrame::Stack(80))
        }
    }
    let render = |count, profile, extra: Vec<Effect>| {
        // The builder owns one straight-line program per alias scenario.
        let mut effects = vec![write("rax", load(based("rax", 16)))];
        for offset in (8..=count).step_by(8) {
            effects.push(store(based("rsp", 80 + offset), load(based("rsp", offset))));
        }
        effects.extend(extra);
        effects.push(unproven_go_call(12));
        effects.push(write("rax", constant(9)));
        effects.push(Effect::Return { stack_pop_bytes: 0 });
        text(&pipeline::native(
            function(vec![block(0, &[], effects)]),
            Some(side("elf", "x86_64")),
            profile,
            &BuildOptions::default(),
            &Method,
        ))
    };
    let body = render(80, profile::current(), Vec::new());
    assert!(
        body.contains("go_stack_80_t sub_0(") && body.contains("go_stack_80_t stack_8)"),
        "{body}"
    );
    assert!(body.contains("return stack_58;"), "{body}");
    for fallback in [
        render(72, profile::current(), Vec::new()),
        render(
            80,
            profile::profile(0xffff_ffff_ffff_b249).unwrap(),
            Vec::new(),
        ),
    ] {
        assert!(
            fallback.contains("return ") && !fallback.contains("go_stack_80_t"),
            "{fallback}"
        );
    }

    // Both versions consume a fresh sequence. Reloading a saved pointer
    // hides the address of a store straddling the input and result.
    let escape = || {
        vec![
            write("r10", add(read("rsp"), constant(84))),
            store(absolute(0x7000), read("r10")),
            write("r10", load(absolute(0x7000))),
            store(based("r10", 0), constant(3)),
        ]
    };
    let previous = profile::profile(0xffff_ffff_ffff_b3d9).unwrap();
    assert!(render(80, previous, escape()).contains("return stack_58;"));
    let escaped = render(
        80,
        profile::profile(0xffff_ffff_ffff_b43d).unwrap(),
        escape(),
    );
    assert!(escaped.contains("return 9;"), "{escaped}");
    let current = render(80, profile::current(), escape());
    assert!(
        current.contains("return *(go_stack_80_t*)(entry_rsp + 0x58);"),
        "{current}"
    );
    // The address escapes only on a side path outside the exit dominators.
    use crate::decompile::ssa_build::tests::{branch, compare};
    let mut exit = vec![write("rax", load(based("rax", 16)))];
    for offset in (8..=80).step_by(8) {
        exit.push(store(based("rsp", 80 + offset), load(based("rsp", offset))));
    }
    exit.extend([unproven_go_call(44), set("rax", 9), ret()]);
    // Each block owns the effects consumed by the SSA builder.
    let ir = function(vec![
        block(
            0,
            &[2, 32],
            vec![compare(read("rax"), constant(0)), branch(32, Some("e"))],
        ),
        block(
            2,
            &[32],
            vec![
                store(absolute(0x7000), add(read("rsp"), constant(84))),
                branch(32, None),
            ],
        ),
        block(32, &[], exit),
    ]);
    let body = text(&pipeline::native(
        ir,
        Some(side("elf", "x86_64")),
        profile::current(),
        &BuildOptions::default(),
        &Method,
    ));
    assert!(
        body.contains("return *(go_stack_80_t*)(entry_rsp + 0x58);"),
        "{body}"
    );
}

#[test]
fn go_restart_and_trace_identify_inputs_without_a_go_call() {
    use crate::decompile::{pipeline, profile, ssa_build::BuildOptions};
    use crate::go_pclntab::{GoFrame, GoGroups};
    struct Evidence(u8);
    impl CalleeSource for Evidence {
        fn go_frame(&self, _: u64) -> Option<GoFrame> {
            Some(GoFrame::Spills(self.0))
        }
        fn go_input_groups(&self, _: u64) -> Option<GoGroups> {
            GoGroups::from_mask(0b110)
        }
    }
    let render = |count, p| {
        // Each rendering consumes its IR. All three words are read independently.
        text(&pipeline::native(
            program(vec![
                store(based("rcx", 0), read("rax")),
                store(based("rcx", 8), read("rbx")),
                Effect::Return { stack_pop_bytes: 0 },
            ]),
            Some(side("elf", "x86_64")),
            p,
            &BuildOptions::default(),
            &Evidence(count),
        ))
    };
    let grouped = render(3, profile::current());
    assert!(
        grouped.contains("go_arg1.rax") && grouped.contains("go_arg1.rbx"),
        "{grouped}"
    );
    for fallback in [
        render(2, profile::current()),
        render(3, profile::profile(0xffff_ffff_ffff_b3d9).unwrap()),
    ] {
        assert!(
            fallback.contains("rdi, ") && fallback.contains("rsi, "),
            "{fallback}"
        );
    }
}

fn arm64(ir: FunctionIr, source: &dyn CalleeSource) -> crate::decompile::pipeline::Output {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    crate::decompile::pipeline::native(
        ir,
        Some(side("elf", "aarch64")),
        crate::decompile::profile::native(),
        &options,
        source,
    )
}

#[test]
fn an_unproven_go_call_is_assumed_to_follow_the_register_abi() {
    // mov x0, #5; mov x1, #6; bl f; add x2, x0, #1; str x2, [0x5000]; ret.
    // Go's ABIInternal on arm64 passes and returns integers in R0 to R15 and
    // keeps RSP, R28 (g) and R29: f is shown with its two arguments, its
    // first result is what X0 holds after the call, and the stack pointer
    // survives the call.
    let ir = program(vec![
        set("x0", 5),
        set("x1", 6),
        unproven_go_call(0x1003),
        write("x2", add(read("x0"), constant(1))),
        store(absolute(0x5000), read("x2")),
        store(absolute(0x5008), read("x28")),
        register_return(),
    ]);
    let output = arm64(ir.clone(), &NoCallees);
    let printed = text(&output);
    assert!(printed.contains("v1 = sub_9000(5, 6);"), "{printed}");
    assert!(
        printed.contains("*(uint64_t*)0x5000 = v1 + 1;"),
        "{printed}"
    );
    assert!(printed.contains("*(uint64_t*)0x5008 = x28;"), "{printed}");
    assert!(!printed.contains("unknown"), "{printed}");
    // The stored IR is the one the HIR was built from: the call keeps its
    // Go evidence, which still proves no callee, under the assumed
    // convention.
    let calls: Vec<&Effect> = output
        .ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .flat_map(|instruction| &instruction.effects)
        .filter(|effect| matches!(effect, Effect::AbiCall { .. }))
        .collect();
    assert!(matches!(
        calls.as_slice(),
        [Effect::AbiCall {
            convention: CallConvention::GoInternalArm64,
            go_evidence: Some(evidence),
            ..
        }] if evidence.callee.is_none()
    ));
    let function = output.ssa.hir().unwrap();
    assert!(!function.has_issue(IssueKind::UnresolvedCallAbi));
    assert!(function.assumptions.iter().any(|assumption| assumption.kind
        == AssumptionKind::CallAbi {
            convention: CallConvention::GoInternalArm64
        }));
    let emitted = output.emitted.as_ref().unwrap();
    assert_eq!(
        emitted.summary.convention,
        Some(CallConvention::GoInternalArm64)
    );
    assert!(check_traces("go call", &output.ir, &output) > 0);
    check_citations("go call", &output);
    // As the lifter left it, the call preserved nothing.
    let mut unresolved = ir;
    assert_eq!(assume_go_register_abi(&mut unresolved, None), 0);
}

#[test]
fn a_go_call_names_its_further_integer_results() {
    // mov x0, #5; mov x1, #6; mov x2, #7; bl f; str x1, [0x5000];
    // str x3, [0x5008]; str x16, [0x5010]; ret. Go's ABIInternal on arm64
    // returns integer results in R0 to R15 in order: what X1 and X3 hold
    // after the call are its second and fourth results, written after the
    // arguments as `&x1=` and `&x3=`. X16 is no result register and stays
    // unknown; the first result is the call's value, which the function
    // returns. The convention passes arguments in the same registers and no
    // signature bounds them, so X3, up to the last result read, is shown as
    // an argument the callee may not take, with its entry value.
    let ir = program(vec![
        set("x0", 5),
        set("x1", 6),
        set("x2", 7),
        unproven_go_call(0x1003),
        store(absolute(0x5000), read("x1")),
        store(absolute(0x5008), read("x3")),
        store(absolute(0x5010), read("x16")),
        register_return(),
    ]);
    let output = arm64(ir, &NoCallees);
    let printed = text(&output);
    let call = printed
        .lines()
        .find(|line| line.contains("sub_9000("))
        .unwrap_or_else(|| panic!("{printed}"));
    let call = call.trim();
    assert!(
        call.contains("= sub_9000(5, 6, 7, /*?*/ x3, &x1=v"),
        "{printed}"
    );
    assert!(call.contains(", &x3=v"), "{printed}");
    // The variables written through `&x1=` and `&x3=` are what is stored.
    let written = |register: &str| {
        let rest = &call[call.find(&format!("&{register}=")).unwrap() + register.len() + 2..];
        rest[..rest.find([',', ')']).unwrap()].to_owned()
    };
    let (second, fourth) = (written("x1"), written("x3"));
    assert!(
        printed.contains(&format!("*(uint64_t*)0x5000 = {second};")),
        "{printed}"
    );
    assert!(
        printed.contains(&format!("*(uint64_t*)0x5008 = {fourth};")),
        "{printed}"
    );
    assert!(printed.contains("unknown_x16"), "{printed}");
    assert!(check_traces("go results", &output.ir, &output) > 0);
    check_citations("go results", &output);
}

#[test]
fn a_further_go_result_is_no_evidence_of_an_argument() {
    // mov x0, #1; bl f; mov x0, #2; mov x1, #3; bl g; ret. After f, X2 to
    // X15 hold whatever f returned there; g is shown with the two
    // arguments the function set, not with f's further results.
    let ir = program(vec![
        set("x0", 1),
        unproven_go_call(0x1003),
        set("x0", 2),
        set("x1", 3),
        unproven_go_call(0x1003),
        register_return(),
    ]);
    let output = arm64(ir, &NoCallees);
    let printed = text(&output);
    let calls: Vec<&str> = printed
        .lines()
        .map(str::trim)
        .filter(|line| line.contains("sub_9000("))
        .collect();
    assert_eq!(calls.len(), 2, "{printed}");
    assert!(calls[0].starts_with("sub_9000(1)"), "{printed}");
    assert!(calls[1].contains("sub_9000(2, 3)"), "{printed}");
    assert!(!printed.contains("&x"), "{printed}");
}

/// `runtime.spillArgs` as the Mach-O symbol table spells it, with Go's
/// `.abi0` suffix, printed as an identifier.
struct SpillArgs;

impl CalleeSource for SpillArgs {
    fn name(&self, address: u64) -> Option<String> {
        (address == 0x9000)
            .then(|| crate::decompile::callees::go_identifier("runtime.spillArgs.abi0"))
    }

    fn start(&self, address: u64) -> Option<Start> {
        (address == 0x9000).then_some(Start::Go)
    }
}

#[test]
fn go_spill_args_keeps_every_register() {
    // mov x26, #7; mov x3, #9; bl runtime.spillArgs; str x26, [0x5000];
    // str x3, [0x5008]; ret. runtime.spillArgs (asm_arm64.s) only stores
    // registers to the buffer R20 points to: X26, the closure context, and
    // X3 hold after the call what they held before.
    let ir = program(vec![
        set("x26", 7),
        set("x3", 9),
        unproven_go_call(0x1003),
        store(absolute(0x5000), read("x26")),
        store(absolute(0x5008), read("x3")),
        register_return(),
    ]);
    let printed = text(&arm64(ir.clone(), &SpillArgs));
    assert!(printed.contains("*(uint64_t*)0x5000 = 7;"), "{printed}");
    assert!(printed.contains("*(uint64_t*)0x5008 = 9;"), "{printed}");
    assert!(!printed.contains("unknown"), "{printed}");
    // Any other Go callee leaves X26 unknown and returns a result in X3.
    let printed = text(&arm64(ir, &NoCallees));
    assert!(printed.contains("unknown_x26"), "{printed}");
    assert!(printed.contains("&x3="), "{printed}");
}

#[test]
fn a_further_result_of_one_go_call_may_be_an_argument_of_the_next() {
    // mov x0, #1; mov x1, #2; bl f; bl g; str x1, [0x5000]; ret. After f,
    // X1 holds f's second result; g's own second result is read, so g may
    // take X1: it is shown as the variable f's `&x1=` wrote, marked as an
    // argument g may not take.
    let ir = program(vec![
        set("x0", 1),
        set("x1", 2),
        unproven_go_call(0x1003),
        unproven_go_call(0x1004),
        store(absolute(0x5000), read("x1")),
        register_return(),
    ]);
    let output = arm64(ir, &NoCallees);
    let printed = text(&output);
    let calls: Vec<&str> = printed
        .lines()
        .map(str::trim)
        .filter(|line| line.contains("sub_9000("))
        .collect();
    assert_eq!(calls.len(), 2, "{printed}");
    let first = calls[0];
    let written = &first[first.find("&x1=").unwrap_or_else(|| panic!("{printed}")) + 4..];
    let written = &written[..written.find(')').unwrap()];
    assert!(
        calls[1].contains(&format!("/*?*/ {written}, &x1=")),
        "{printed}"
    );
    assert!(check_traces("go result into argument", &output.ir, &output) > 0);
}

struct WriteBarrier;

/// The routine as the image's name table answers for it: Go's table spells
/// it `runtime.gcWriteBarrier2`, and the name source prints it as a C
/// identifier.
impl CalleeSource for WriteBarrier {
    fn name(&self, address: u64) -> Option<String> {
        (address == 0x9000)
            .then(|| crate::decompile::callees::display_name("runtime.gcWriteBarrier2", "elf"))
    }

    fn start(&self, address: u64) -> Option<Start> {
        (address == 0x9000).then_some(Start::Go)
    }
}

/// The same name from a table other than Go's: a C symbol.
struct NotGoWriteBarrier;

impl CalleeSource for NotGoWriteBarrier {
    fn name(&self, address: u64) -> Option<String> {
        WriteBarrier.name(address)
    }
}

#[test]
fn the_write_barrier_contract_reads_the_printed_name_from_gos_table() {
    // Regression: the contract compared the table's dotted spelling with
    // the printed name, which never has a dot, so it never applied.
    assert_eq!(
        crate::decompile::callees::display_name("runtime.gcWriteBarrier2", "elf"),
        "runtime_gcWriteBarrier2"
    );
    let ir = program(vec![
        set("x3", 7),
        unproven_go_call(0x1003),
        store(based("x25", 0), read("x3")),
        register_return(),
    ]);
    let printed = text(&arm64(ir.clone(), &WriteBarrier));
    // x25 after the barrier is its result, the address the store uses.
    assert!(
        printed.contains("*(uint64_t*)runtime_gcWriteBarrier2() = 7;"),
        "{printed}"
    );
    // A routine of that name outside Go's table has no runtime contract:
    // under the register convention X3 after the call is its fourth
    // integer result ("Go internal ABI specification", arm64 R0-R15), not
    // the 7 from before the call.
    let printed = text(&arm64(ir, &NotGoWriteBarrier));
    assert!(printed.contains("&x3="), "{printed}");
    assert!(!printed.contains("= 7;"), "{printed}");
}

#[test]
fn a_go_write_barrier_keeps_the_registers_it_does_not_use() {
    // mov x3, #7; mov x5, #9; bl runtime.gcWriteBarrier2;
    // str x3, [x25]; str x5, [x25, #8]; ret. The runtime's own contract:
    // the routine returns a buffer pointer in R25 and clobbers no other
    // general-purpose register but R27 (and LR through the call).
    let ir = program(vec![
        set("x3", 7),
        set("x5", 9),
        unproven_go_call(0x1003),
        store(based("x25", 0), read("x3")),
        store(based("x25", 8), read("x5")),
        register_return(),
    ]);
    let output = arm64(ir.clone(), &WriteBarrier);
    let printed = text(&output);
    assert!(
        printed.contains("v1 = runtime_gcWriteBarrier2("),
        "{printed}"
    );
    assert!(printed.contains("*(uint64_t*)v1 = 7;"), "{printed}");
    assert!(printed.contains("*(uint64_t*)(v1 + 8) = 9;"), "{printed}");
    assert!(!printed.contains("unknown"), "{printed}");
    assert!(check_traces("write barrier", &output.ir, &output) > 0);
    check_citations("write barrier", &output);
    // Any other callee returns its fourth and sixth integer results in X3
    // and X5 under the register convention: results of the call, not the
    // values from before it.
    let output = arm64(ir, &NoCallees);
    let printed = text(&output);
    assert!(printed.contains("&x3="), "{printed}");
    assert!(printed.contains("&x5="), "{printed}");
    assert!(
        !printed.contains("= 7;") && !printed.contains("= 9;"),
        "{printed}"
    );
}

#[test]
fn a_go_stack_growth_call_stays_unresolved_for_the_restart_rule() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    // 0: cmp sp, x16; b.ls 0x10; 8: ret
    // 0x10: bl runtime.morestack (unproven); b 0 (restart at the entry).
    // The call returns no result and keeps no register: assuming Go's
    // register convention for it would name a result the restart never
    // delivers, so it stays unresolved for the builder's restart rule.
    let ir = function(vec![
        block(
            0,
            &[0x10, 8],
            vec![compare(read("sp"), read("x16")), branch(0x10, Some("ls"))],
        ),
        block(8, &[], vec![register_return()]),
        block(0x10, &[0], vec![unproven_go_call(0x14), branch(0, None)]),
    ]);
    let mut assumed = ir.clone();
    assert_eq!(
        assume_go_register_abi(&mut assumed, Some(&side("elf", "aarch64"))),
        0
    );
    // The same call followed by anything else is assumed to follow it.
    let ir = function(vec![
        block(0, &[0x10], vec![branch(0x10, None)]),
        block(0x10, &[], vec![unproven_go_call(0x14), register_return()]),
    ]);
    let mut assumed = ir.clone();
    assert_eq!(
        assume_go_register_abi(&mut assumed, Some(&side("elf", "aarch64"))),
        1
    );
}

/// A source that answers which argument registers the function at 0x9000
/// reads, and counts how often it is asked.
struct Reads {
    mask: u32,
    asked: std::cell::Cell<u32>,
}

impl Reads {
    fn new(mask: u32) -> Self {
        Self {
            mask,
            asked: std::cell::Cell::new(0),
        }
    }
}

impl CalleeSource for Reads {
    fn argument_reads(&self, address: u64, _convention: CallConvention) -> Option<u32> {
        self.asked.set(self.asked.get() + 1);
        (address == 0x9000).then_some(self.mask)
    }
}

fn pe_tail_jump_alone() -> FunctionIr {
    use crate::decompile::ssa_build::tests::{block, branch, function};
    // jmp 0x9000, a function start: the wrapper sets nothing.
    function(vec![block(0, &[0x9000], vec![branch(0x9000, None)])])
}

fn pe_native(ir: FunctionIr, source: &dyn CalleeSource) -> crate::decompile::pipeline::Output {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let mut side = side("pe", "x86_64");
    side.tail_jumps = vec![0];
    crate::decompile::pipeline::native(
        ir,
        Some(side),
        crate::decompile::profile::native(),
        &options,
        source,
    )
}

#[test]
fn a_tail_jump_forwards_what_the_callee_reads() {
    // The callee reads RCX and R8 (the first and third Microsoft x64
    // argument registers); RDX comes between them, so it is passed too,
    // marked uncertain because the callee does not read it.
    let source = Reads::new(0b0101);
    let output = pe_native(pe_tail_jump_alone(), &source);
    let printed = text(&output);
    assert!(
        printed.contains("return sub_9000(rcx, /*?*/ rdx, r8); /* tail call */"),
        "{printed}"
    );
    let emitted = output.emitted.as_ref().expect("emitted");
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert_eq!(call.arity, Source::Summary);
    let function = output.ssa.hir().unwrap();
    assert_eq!(places(function, call), ["rcx", "rdx", "r8"]);
    assert_eq!(
        call.args
            .iter()
            .map(|arg| arg.confidence)
            .collect::<Vec<_>>(),
        [Confidence::Medium, Confidence::Low, Confidence::Medium]
    );
    // The wrapper's own parameters are what it hands on.
    let names: Vec<&str> = emitted
        .summary
        .params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    assert_eq!(names, ["rcx", "rdx", "r8"]);
    // A callee that reads only RCX is handed RCX; one that reads nothing,
    // or a source without an answer, shows nothing forwarded.
    let printed = text(&pe_native(pe_tail_jump_alone(), &Reads::new(0b1)));
    assert!(printed.contains("return sub_9000(rcx);"), "{printed}");
    let printed = text(&pe_native(pe_tail_jump_alone(), &Reads::new(0)));
    assert!(printed.contains("sub_9000(/* forwarded */)"), "{printed}");
    let printed = text(&pe_native(pe_tail_jump_alone(), &NoCallees));
    assert!(printed.contains("sub_9000(/* forwarded */)"), "{printed}");
}

#[test]
fn a_call_with_no_argument_of_its_own_shows_what_the_callee_reads() {
    // call 0x9000; ret under System V: the callee reads RDI, which still
    // holds the caller's entry value.
    let ir = program(vec![call(CallConvention::SysvAmd64, None), ret()]);
    let source = Reads::new(0b1);
    let printed = text(&native_with(ir, "elf", &source));
    assert!(printed.contains("sub_9000(rdi);"), "{printed}");
    assert_eq!(source.asked.get(), 1);
    // A second call finds RDI unknown (the first call may have changed
    // it): nothing can be shown for it, whatever the callee reads.
    let ir = program(vec![
        call(CallConvention::SysvAmd64, None),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let printed = text(&native_with(ir, "elf", &Reads::new(0b1)));
    assert!(
        printed.contains("sub_9000(rdi);") && printed.contains("sub_9000();"),
        "{printed}"
    );
    // A caller that sets an argument register shows its own arguments; the
    // callee's reads are not asked for.
    let ir = program(vec![
        set("rsi", 5),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let source = Reads::new(0b111);
    let printed = text(&native_with(ir, "elf", &source));
    assert!(printed.contains("sub_9000(rdi, 5);"), "{printed}");
    assert_eq!(source.asked.get(), 0);
}

#[test]
fn a_tail_jump_through_a_slot_places_the_registers_the_function_never_names() {
    // A message-send stub: mov x1, #0x41; ldr x16, [0x5000]; br x16. X0 is
    // never named: the receiver reaches the callee as it came, so the
    // selector register after it can be shown.
    let ir = program(vec![
        set("x1", 0x41),
        write("x16", load(absolute(0x5000))),
        Effect::Branch {
            target: ControlTarget::Indirect { value: read("x16") },
            condition: None,
        },
    ]);
    struct Send;
    impl CalleeSource for Send {
        fn slot_name(&self, slot: u64) -> Option<String> {
            (slot == 0x5000).then(|| "objc_msgSend".to_owned())
        }
    }
    let printed = text(&arm64(ir, &Send));
    assert!(
        printed.contains("return objc_msgSend(x0, 0x41); /* tail call */"),
        "{printed}"
    );
}

/// `bl runtime.morestack_noctxt` as the lifter marks it from Go's tables.
fn morestack_call(next: u64) -> Effect {
    Effect::AbiCall {
        target: ControlTarget::Direct { address: 0x9000 },
        convention: CallConvention::GoMorestackArm64,
        link_address: Some(next),
        go_evidence: None,
    }
}

#[test]
fn go_stack_growth_shows_the_link_copy_it_reads() {
    // mov x3, x30; bl runtime.morestack_noctxt; ret. The runtime's
    // assembly reads the prologue's copy of LR in R3.
    let ir = program(vec![
        write("x3", read("x30")),
        morestack_call(0x1002),
        register_return(),
    ]);
    let output = arm64(ir, &NoCallees);
    let printed = text(&output);
    assert!(printed.contains("sub_9000(x3=x30);"), "{printed}");
    let emitted = output.emitted.as_ref().expect("emitted");
    let [call] = emitted.calls.calls.as_slice() else {
        panic!("one call expected");
    };
    assert!(call.args.is_empty());
    assert_eq!(
        call.carried.map(|carried| carried.confidence),
        Some(Confidence::Medium)
    );
    // An R3 the function did not set is not shown.
    let ir = program(vec![morestack_call(0x1001), register_return()]);
    let printed = text(&arm64(ir, &NoCallees));
    assert!(printed.contains("sub_9000();"), "{printed}");
}

/// Go's table names the write barrier's common body `gcWriteBarrier`.
struct BarrierBody;

impl CalleeSource for BarrierBody {
    fn name(&self, address: u64) -> Option<String> {
        (address == 0x9000).then(|| "gcWriteBarrier".to_owned())
    }

    fn start(&self, address: u64) -> Option<Start> {
        (address == 0x9000).then_some(Start::Go)
    }
}

#[test]
fn a_jump_to_the_write_barrier_body_shows_the_byte_count_it_reads() {
    use crate::decompile::ssa_build::tests::{block, branch, function};
    // runtime.gcWriteBarrier1: mov x25, #8; b gcWriteBarrier. The body
    // "accepts the number of bytes of buffer needed in R25".
    let ir = function(vec![block(
        0,
        &[0x9000],
        vec![set("x25", 8), branch(0x9000, None)],
    )]);
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let mut arm = side("elf", "aarch64");
    arm.tail_jumps = vec![1];
    let run = |source: &dyn CalleeSource| {
        text(&crate::decompile::pipeline::native(
            ir.clone(),
            Some(arm.clone()),
            crate::decompile::profile::native(),
            &options,
            source,
        ))
    };
    let printed = run(&BarrierBody);
    assert!(
        printed.contains("return gcWriteBarrier(x25=8); /* tail call */"),
        "{printed}"
    );
    // A C function of that name reads no such register.
    let printed = run(&Tables);
    assert!(!printed.contains("x25="), "{printed}");
}

#[test]
fn a_register_an_unmodeled_instruction_may_change_is_not_handed_to_a_tail_jump() {
    use crate::decompile::ssa_build::tests::{block, branch, function};
    // An unmodeled instruction, then jmp 0x9000 under Microsoft x64. The
    // function never names RCX, but the instruction may have changed any
    // register: at the jump RCX is not known to hold the entry value, so
    // nothing can be shown as handed on, whatever the callee reads.
    let jump = |first: Vec<Effect>| {
        let mut effects = first;
        effects.push(branch(0x9000, None));
        let jump = effects.len() as u64 - 1;
        let ir = function(vec![block(0, &[0x9000], effects)]);
        let options = crate::decompile::ssa_build::BuildOptions {
            call_results: true,
            ..Default::default()
        };
        let mut side = side("pe", "x86_64");
        side.tail_jumps = vec![jump];
        crate::decompile::pipeline::native(
            ir,
            Some(side),
            crate::decompile::profile::native(),
            &options,
            &Reads::new(0b1),
        )
    };
    let output = jump(vec![Effect::Opaque {
        reason: "not modeled".to_owned(),
    }]);
    let printed = text(&output);
    assert!(
        printed.contains("return sub_9000(/* forwarded */); /* tail call */"),
        "{printed}"
    );
    // Nor is RCX a parameter of the function.
    let emitted = output.emitted.as_ref().expect("emitted");
    assert!(emitted.summary.params.is_empty(), "{printed}");
    // Without the instruction RCX reaches the jump as it came.
    let printed = text(&jump(Vec::new()));
    assert!(printed.contains("return sub_9000(rcx);"), "{printed}");
}

#[test]
fn explicit_call_arguments_distinguish_unknown_inferred_and_declared() {
    use crate::decompile::{pipeline, profile, ssa_build::BuildOptions};

    struct PrototypeTakesOne;
    impl CalleeSource for PrototypeTakesOne {
        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            matches!(callee, Callee::Address(0x9000)).then_some(Prototype {
                parameters: 1,
                variadic: false,
                row: 7,
            })
        }
    }

    let print = |ir: FunctionIr, source: &dyn CalleeSource| {
        text(&pipeline::native(
            ir,
            Some(side("elf", "x86_64")),
            profile::with_explicit_call_arguments(profile::native()),
            &BuildOptions {
                call_results: true,
                ..BuildOptions::default()
            },
            source,
        ))
    };
    let caller = program(vec![
        set("rdi", 5),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let inferred = print(caller.clone(), &NoCallees);
    assert!(
        inferred.contains("sub_9000(5) /* arguments inferred */"),
        "{inferred}"
    );
    let declared = print(caller, &PrototypeTakesOne);
    assert!(declared.contains("sub_9000(5);"), "{declared}");
    assert!(!declared.contains("arguments inferred"), "{declared}");

    let missing = program(vec![
        bounded_opaque(&["rdi"], false, false),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    for source in [&NoCallees as &dyn CalleeSource, &PrototypeTakesOne] {
        let unknown = print(missing.clone(), source);
        assert!(unknown.contains("sub_9000(?)"), "{unknown}");
        assert!(!unknown.contains("sub_9000()"), "{unknown}");
    }
}

/// The valid-C layer: a call's count comes from the callee's closed body,
/// up or down from the caller's writes, or from earlier calls clobbering
/// every argument register; where nothing gives it, the list is a comment.
#[test]
fn valid_c_calls_print_their_count_or_say_it_is_unknown() {
    use crate::decompile::{pipeline, profile, ssa_build::BuildOptions};

    struct Closed(Option<u32>);
    impl CalleeSource for Closed {
        fn closed_argument_reads(&self, address: u64, _convention: CallConvention) -> Option<u32> {
            self.0.filter(|_| address == 0x9000)
        }
    }

    let print = |ir: FunctionIr, source: &dyn CalleeSource, valid_c: bool| {
        let explicit = profile::with_explicit_call_arguments(profile::native());
        text(&pipeline::native(
            ir,
            Some(side("elf", "x86_64")),
            if valid_c {
                profile::with_valid_c(explicit)
            } else {
                explicit
            },
            &BuildOptions {
                call_results: true,
                ..BuildOptions::default()
            },
            source,
        ))
    };
    // The caller's writes give the count where they show one: a callee
    // that reads fewer, or nothing, does not take away what the caller set.
    let three = program(vec![
        set("rdi", 5),
        set("rsi", 6),
        set("rdx", 7),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    for reads in [Some(0b11), Some(0), None] {
        let kept = print(three.clone(), &Closed(reads), true);
        assert!(
            kept.contains("sub_9000(5, 6, 7) /* arguments inferred */"),
            "{kept}"
        );
    }
    // Where the caller set nothing, a closed callee that reads RDI and RSI
    // takes the caller's entry values in them.
    let entry = program(vec![call(CallConvention::SysvAmd64, None), ret()]);
    let forwarded = print(entry, &Closed(Some(0b11)), true);
    assert!(
        forwarded.contains("sub_9000(rdi, rsi) /* arguments inferred */"),
        "{forwarded}"
    );
    // A callee whose closed body reads nothing takes nothing.
    let none = program(vec![call(CallConvention::SysvAmd64, None), ret()]);
    let empty = print(none.clone(), &Closed(Some(0)), true);
    assert!(empty.contains("sub_9000();"), "{empty}");
    // Without an answer the count is unknown, and the text says so in a
    // comment; earlier profiles print `?`.
    let unknown = print(none.clone(), &Closed(None), true);
    assert!(
        unknown.contains("sub_9000(/* unknown arguments */)"),
        "{unknown}"
    );
    assert!(!unknown.contains('?'), "{unknown}");
    let old = print(none, &Closed(None), false);
    assert!(old.contains("sub_9000(?)"), "{old}");
    // Every argument register clobbered by an earlier call: none is passed.
    let after_call = program(vec![
        call(CallConvention::SysvAmd64, None),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let clobbered = print(after_call, &Closed(None), true);
    // The first call finds the entry values, which may be arguments; the
    // second finds what the first clobbered.
    assert!(
        clobbered.contains("sub_9000(/* unknown arguments */);"),
        "{clobbered}"
    );
    assert!(clobbered.contains("return sub_9000();"), "{clobbered}");
}

#[test]
fn format_strings_count_the_arguments_their_conversions_take() {
    use super::{FormatFamily, format_conversions, format_family};
    assert_eq!(format_family("fprintf"), Some(FormatFamily::Printf));
    assert_eq!(format_family("__fprintf_chk"), Some(FormatFamily::Printf));
    assert_eq!(format_family("__isoc99_sscanf"), Some(FormatFamily::Scanf));
    assert_eq!(format_family("syslog"), Some(FormatFamily::Printf));
    assert_eq!(format_family("printf_like_helper"), None);
    let printf = |text| format_conversions(text, FormatFamily::Printf);
    let scanf = |text| format_conversions(text, FormatFamily::Scanf);
    assert_eq!(printf("no conversion %%\n"), Some((0, 0)));
    assert_eq!(printf("%d %s %-08lx %p"), Some((4, 0)));
    assert_eq!(printf("%*d %.*s"), Some((4, 0)));
    assert_eq!(printf("%5.2f and %Lg, %d"), Some((1, 2)));
    assert_eq!(printf("%m: %s"), Some((1, 0)));
    assert_eq!(printf("%1$d"), None);
    assert_eq!(printf("%y"), None);
    assert_eq!(scanf("%d %*s %[^,] %lf"), Some((3, 0)));
    assert_eq!(scanf("%[]x]%n"), Some((2, 0)));
}

#[test]
fn explicit_call_arguments_show_only_the_objc_stub_receiver() {
    use crate::decompile::{pipeline, profile, ssa_build::BuildOptions};

    struct Stubs;
    impl CalleeSource for Stubs {
        fn name(&self, address: u64) -> Option<String> {
            (address == 0x9000).then(|| "objc_msgSend$pathAsText".to_owned())
        }
    }

    let ir = program(vec![
        write("x21", read("x3")),
        write("x0", read("x2")),
        call(CallConvention::Aapcs64, Some(0x1003)),
        write("x19", read("x0")),
        write("x0", read("x21")),
        call(CallConvention::Aapcs64, Some(0x1006)),
        write("x0", add(read("x19"), read("x0"))),
        register_return(),
    ]);
    let render = |ir: &FunctionIr, profile| {
        pipeline::native(
            ir.clone(),
            Some(side("macho", "aarch64")),
            profile,
            &BuildOptions {
                call_results: true,
                ..BuildOptions::default()
            },
            &Stubs,
        )
    };
    let run = |profile| render(&ir, profile);
    let historical = run(profile::native());
    let historical_text = text(&historical);
    assert_eq!(
        historical_text.matches("objc_msgSend_pathAsText(").count(),
        2,
        "{historical_text}"
    );
    assert!(
        !historical_text.contains("objc_msgSend_pathAsText(?)"),
        "{historical_text}"
    );
    let result = run(profile::with_explicit_call_arguments(profile::native()));
    let listing = text(&result);
    let historical_emitted = historical.emitted.as_ref().unwrap();
    let current_emitted = result.emitted.as_ref().unwrap();
    assert_eq!(current_emitted.summary, historical_emitted.summary);
    assert!(!current_emitted.summary.params.is_empty());
    for (current, historical) in current_emitted
        .calls
        .calls
        .iter()
        .zip(&historical_emitted.calls.calls)
    {
        assert_eq!(current.args, historical.args);
        assert!(!current.args.is_empty());
    }
    assert_eq!(
        listing.matches("objc_msgSend_pathAsText(x2 /* inferred receiver */, ... /* argument count unknown */)").count(),
        1,
        "{listing}"
    );
    assert_eq!(
        listing.matches("objc_msgSend_pathAsText(x3 /* inferred receiver */, ... /* argument count unknown */)").count(),
        1,
        "{listing}"
    );
    assert!(listing.contains("return"), "{listing}");
    assert_eq!(check_traces("Objective-C selector calls", &ir, &result), 6);
    check_citations("Objective-C selector calls", &result);
    assert_eq!(
        result
            .emitted
            .as_ref()
            .unwrap()
            .calls
            .calls
            .iter()
            .map(|row| row.instruction)
            .collect::<Vec<_>>(),
        [2, 5]
    );

    let loaded_input = program(vec![
        write("x0", load(based("x2", 8))),
        call(CallConvention::Aapcs64, Some(0x1002)),
        register_return(),
    ]);
    let loaded = render(
        &loaded_input,
        profile::with_explicit_call_arguments(profile::native()),
    );
    let listing = text(&loaded);
    assert!(
        listing.lines().any(|line| line.contains("*(uint64_t*)")
            && line.contains("x2")
            && line.trim_end().ends_with(';')),
        "{listing}"
    );
    assert!(listing.contains("objc_msgSend_pathAsText("), "{listing}");
    assert!(
        listing.contains("/* inferred receiver */, ... /* argument count unknown */"),
        "{listing}"
    );
}

#[test]
fn callee_arity_layer_resolves_zero_arg_and_trims_spurious_writes() {
    use crate::decompile::callee_reads::CalleeArity;
    use crate::decompile::ssa_build::tests::{call, constant, write};
    use crate::ir::Effect;

    struct AritySource(CalleeArity);
    impl CalleeSource for AritySource {
        fn callee_arity(&self, address: u64, _convention: CallConvention) -> Option<CalleeArity> {
            (address == 0x9000).then_some(self.0)
        }
    }

    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };

    // 1. Zero-argument exact callee: prints `sub_9000()` without `(?)`.
    let zero_ir = program(vec![
        call(CallConvention::SysvAmd64, None),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let zero_src = AritySource(CalleeArity {
        reads: 0,
        exact: true,
        exact_extended: true,
    });
    let after = crate::decompile::pipeline::native(
        zero_ir,
        Some(side("elf", "x86_64")),
        crate::decompile::profile::current(),
        &options,
        &zero_src,
    );
    let printed = text(&after);
    assert!(printed.contains("sub_9000()"), "{printed}");
    assert!(!printed.contains("sub_9000(?)"), "{printed}");

    // 2. Caller sets rdi and rsi, but callee's closed body only reads rdi:
    // under current(), trims to 1 argument with Source::Summary; archived
    // profile before_callee_arity() keeps the 2-argument heuristic.
    let two_writes_ir = program(vec![
        write("rdi", constant(1)),
        write("rsi", constant(2)),
        call(CallConvention::SysvAmd64, None),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let one_src = AritySource(CalleeArity {
        reads: 0b1,
        exact: true,
        exact_extended: true,
    });
    let before = crate::decompile::pipeline::native(
        two_writes_ir.clone(),
        Some(side("elf", "x86_64")),
        crate::decompile::profile::before_callee_arity(),
        &options,
        &one_src,
    );
    assert!(
        text(&before).contains("sub_9000(1, 2)"),
        "{}",
        text(&before)
    );
    let after = crate::decompile::pipeline::native(
        two_writes_ir,
        Some(side("elf", "x86_64")),
        crate::decompile::profile::current(),
        &options,
        &one_src,
    );
    let printed = text(&after);
    assert!(printed.contains("sub_9000(1)"), "{printed}");
    assert!(!printed.contains("sub_9000(1, 2)"), "{printed}");
    assert_eq!(
        after.emitted.as_ref().unwrap().calls.calls[0].arity,
        Source::Summary
    );
}

#[test]
fn unrelated_plt_export_keeps_the_local_call_arguments() {
    use crate::decompile::callee_reads::CalleeArity;
    use crate::decompile::elf_plt_exports::{ElfPltExports, tests::listed_export};
    use crate::decompile::profile;

    struct Local;
    impl CalleeSource for Local {
        fn strict_shown_arity(&self, address: u64, _: CallConvention) -> Option<CalleeArity> {
            (address == 0x9000).then_some(CalleeArity {
                reads: 1,
                exact: true,
                exact_extended: true,
            })
        }
    }
    let recover = |source: &dyn CalleeSource| {
        // The pipeline consumes the four instructions each time.
        let ir = program(vec![
            set("rdi", 1),
            set("rsi", 2),
            call(CallConvention::SysvAmd64, None),
            ret(),
        ]);
        let out = crate::decompile::pipeline::native(
            ir,
            Some(side("elf", "x86_64")),
            profile::current(),
            &Default::default(),
            source,
        );
        let call = &out.emitted.as_ref().unwrap().calls.calls[0];
        (call.args.len(), call.arity)
    };
    let plain = recover(&Local);
    assert_eq!(plain, (1, Source::Summary));
    let wrapped = ElfPltExports::for_graph(&listed_export(), &Local).unwrap();
    assert_eq!(recover(&wrapped), plain);
}

#[test]
fn go_spilled_inputs_consume_a_result_only_when_every_path_supplies_it() {
    use crate::decompile::ssa_build::{
        BuildOptions,
        tests::{block, branch, compare, function},
    };
    struct TwoWords;
    impl CalleeSource for TwoWords {
        fn start(&self, address: u64) -> Option<Start> {
            (address == 0x9000).then_some(Start::Go)
        }
        fn go_spilled_inputs(&self, address: u64) -> Option<u8> {
            (address == 0x9000).then_some(2)
        }
    }
    let invoke = || call(CallConvention::GoInternalAmd64, None);
    let recover = |ir| {
        crate::decompile::pipeline::native(
            ir,
            Some(side("elf", "x86_64")),
            crate::decompile::profile::current(),
            &BuildOptions {
                call_results: true,
                ..Default::default()
            },
            &TwoWords,
        )
    };
    // Two calls to the same entry. Only the second takes a result in BX.
    let out = recover(program(vec![
        set("rax", 7),
        set("rbx", 9),
        invoke(),
        invoke(),
        ret(),
    ]));
    let calls = &out.emitted.as_ref().unwrap().calls.calls;
    let printed = text(&out);
    assert_eq!(calls[1].arity, Source::Summary, "{printed}");
    assert_eq!(calls[1].args.len(), 2);
    assert_ne!(calls[0].args[1].value, calls[1].args[1].value);
    assert!(printed.contains("&rbx="), "{printed}");

    // Each run consumes a fresh diamond. An opaque clobber on one edge
    // makes the value at the join unsuitable for a full argument list.
    for (effect, known) in [
        (set("rbx", 17), true),
        (bounded_opaque(&["rbx"], false, false), false),
    ] {
        let out = recover(function(vec![
            block(
                0,
                &[0x10, 3],
                vec![
                    invoke(),
                    compare(read("rax"), constant(5)),
                    branch(0x10, Some("b")),
                ],
            ),
            block(3, &[0x20], vec![effect, branch(0x20, None)]),
            block(0x10, &[0x20], vec![branch(0x20, None)]),
            block(0x20, &[], vec![invoke(), ret()]),
        ]));
        let calls = &out.emitted.as_ref().unwrap().calls.calls;
        assert_eq!(calls.len(), 2, "{}", text(&out));
        let call = &calls[1];
        assert_eq!(call.target, Some(0x9000));
        assert_eq!(call.arity == Source::Summary, known, "{}", text(&out));
    }

    // The loop carries either the previous word or a new constant. The
    // back edge supplies no new value and cannot hide the entry edge.
    let out = recover(function(vec![
        block(0, &[0x10], vec![invoke(), branch(0x10, None)]),
        block(
            0x10,
            &[0x20, 0x12],
            vec![compare(read("rax"), constant(5)), branch(0x20, Some("b"))],
        ),
        block(0x12, &[0x20], vec![set("rbx", 17), branch(0x20, None)]),
        block(
            0x20,
            &[0x10, 0x22],
            vec![compare(read("rcx"), constant(3)), branch(0x10, Some("b"))],
        ),
        block(0x22, &[], vec![invoke(), ret()]),
    ]));
    let call = &out.emitted.as_ref().unwrap().calls.calls[1];
    assert_eq!(call.arity, Source::Summary, "{}", text(&out));
}

#[test]
fn go_input_proof_survives_a_large_join_of_ordinary_writes() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};
    struct OneWord;
    impl CalleeSource for OneWord {
        fn go_spilled_inputs(&self, _: u64) -> Option<u8> {
            Some(1)
        }
    }
    // A chain of conditional assignments, followed by a scratch write.
    // Build the CFG once. Each join has a constant and the previous join.
    let mut blocks = Vec::with_capacity(70);
    blocks.push(block(0, &[4], vec![set("rax", 7), branch(4, None)]));
    for i in 1..=34 {
        let at = i * 4;
        blocks.push(block(
            at,
            &[at + 4, at + 2],
            vec![compare(read("rcx"), constant(i)), branch(at + 4, Some("e"))],
        ));
        blocks.push(block(
            at + 2,
            &[at + 4],
            vec![set("rax", at), branch(at + 4, None)],
        ));
    }
    blocks.push(block(
        140,
        &[],
        vec![
            set("rbx", 19),
            call(CallConvention::GoInternalAmd64, None),
            ret(),
        ],
    ));
    let out = crate::decompile::pipeline::native(
        function(blocks),
        Some(side("elf", "x86_64")),
        crate::decompile::profile::current(),
        &Default::default(),
        &OneWord,
    );
    let call = &out.emitted.as_ref().unwrap().calls.calls[0];
    assert_eq!((call.arity, call.args.len()), (Source::Summary, 1));
}

#[test]
fn go_spilled_inputs_bound_scratch_writes_and_keep_forwarded_values() {
    struct GoTable(u8);
    impl CalleeSource for GoTable {
        fn start(&self, _: u64) -> Option<Start> {
            Some(Start::Go)
        }
        fn go_spilled_inputs(&self, _: u64) -> Option<u8> {
            Some(self.0)
        }
    }
    let recover = |count, scratch| {
        // The pipeline consumes the synthetic instructions on each run.
        let mut effects = Vec::with_capacity(4);
        if scratch {
            effects.extend([set("rax", 7), set("rbx", 19)]);
        }
        effects.extend([call(CallConvention::GoInternalAmd64, None), ret()]);
        let out = crate::decompile::pipeline::native(
            program(effects),
            Some(side("elf", "x86_64")),
            crate::decompile::profile::current(),
            &Default::default(),
            &GoTable(count),
        );
        let c = &out.emitted.as_ref().unwrap().calls.calls[0];
        (c.args.len(), c.arity)
    };
    assert_eq!(recover(1, true), (1, Source::Summary));
    assert_eq!(recover(2, false), (2, Source::Summary));
    assert_eq!(recover(0, true), (2, Source::Heuristic));
    assert_eq!(recover(10, true), (2, Source::Heuristic));
}

#[test]
fn go_empty_input_area_disambiguates_unknown_and_scratch_arguments() {
    use crate::decompile::callee_reads::CalleeArity;
    struct GoTable(bool);
    impl CalleeSource for GoTable {
        fn start(&self, _: u64) -> Option<Start> {
            Some(Start::Go)
        }
        fn strict_shown_arity(&self, _: u64, abi: CallConvention) -> Option<CalleeArity> {
            (self.0 && is_go_register_convention(abi)).then_some(CalleeArity {
                reads: 0,
                exact: true,
                exact_extended: true,
            })
        }
    }
    for (abi, arch, reg) in [
        (CallConvention::GoInternalAmd64, "x86_64", "rax"),
        (CallConvention::GoInternalArm64, "aarch64", "x0"),
    ] {
        let recover = |proof, scratch| {
            // Each run consumes its own instruction sequence.
            let mut effects = Vec::with_capacity(3);
            if scratch {
                effects.push(set(reg, 17));
            }
            effects.extend([call(abi, None), ret()]);
            let out = crate::decompile::pipeline::native(
                program(effects),
                Some(side("elf", arch)),
                crate::decompile::profile::current(),
                &Default::default(),
                &GoTable(proof),
            );
            let c = &out.emitted.as_ref().unwrap().calls.calls[0];
            (c.args.len(), c.arity)
        };
        assert_eq!(recover(false, true), (1, Source::Heuristic));
        assert_eq!(recover(true, true), (0, Source::Summary));
        assert_eq!(recover(true, false), (0, Source::Summary));
    }
}

#[test]
fn an_indirect_target_can_itself_be_a_callback_argument() {
    struct Callback(u8);
    impl CalleeSource for Callback {
        fn slot_name(&self, slot: u64) -> Option<String> {
            // The test source returns an owned import name.
            (slot == 0x4000).then(|| "callback".to_owned())
        }

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            matches!(callee, Callee::Slot(0x4000)).then_some(Prototype {
                parameters: self.0,
                variadic: false,
                row: 0,
            })
        }
    }
    let recover = |source: &dyn CalleeSource| {
        // The same instructions implement f(x) and f(x, f).
        let out = crate::decompile::pipeline::native(
            program(vec![
                set("rdi", 3),
                write("rsi", load(absolute(0x4000))),
                Effect::AbiCall {
                    target: ControlTarget::Indirect { value: read("rsi") },
                    convention: CallConvention::SysvAmd64,
                    link_address: None,
                    go_evidence: None,
                },
                ret(),
            ]),
            Some(side("elf", "x86_64")),
            crate::decompile::profile::current(),
            &Default::default(),
            source,
        );
        let c = &out.emitted.as_ref().unwrap().calls.calls[0];
        (c.args.len(), c.arity)
    };
    assert_eq!(recover(&Callback(1)), (1, Source::Prototype));
    assert_eq!(recover(&Callback(2)), (2, Source::Prototype));
    assert_eq!(recover(&NoCallees), (2, Source::Heuristic));
}

#[test]
fn extended_abi_arity_recovers_go_floats_runtime_stubs_and_noreturn_callees() {
    use crate::decompile::callee_reads::CalleeArity;
    use crate::decompile::ssa_build::tests::{add, call, constant, read};
    use crate::ir::{ControlTarget, Effect};

    struct GoRuntimeStubs;
    impl CalleeSource for GoRuntimeStubs {
        fn name(&self, address: u64) -> Option<String> {
            match address {
                0x9001 => Some("runtime.morestack_noctxt".to_owned()),
                0x9002 => Some("runtime.gcWriteBarrier1".to_owned()),
                _ => None,
            }
        }
        fn start(&self, address: u64) -> Option<Start> {
            matches!(address, 0x9001 | 0x9002).then_some(Start::Go)
        }
    }

    let go_evidence = Some(Box::new(crate::analysis::GoCallEvidence {
        layout: crate::go_pclntab::GoPclnLayout::Go120,
        caller_entry: 0,
        caller_table_entry_file_offset: 0x100,
        callee: None,
        stack_callee: None,
        abi: None,
    }));
    let go_ir = program(vec![
        store(based("rsp", 8), add(read("xmm0"), read("xmm1"))),
        Effect::AbiCall {
            target: ControlTarget::Direct { address: 0x9001 },
            convention: CallConvention::GoMorestackAmd64,
            link_address: Some(0x1002),
            go_evidence: go_evidence.clone(),
        },
        Effect::AbiCall {
            target: ControlTarget::Direct { address: 0x9002 },
            convention: CallConvention::GoWriteBarrierAmd64,
            link_address: Some(0x1003),
            go_evidence: go_evidence.clone(),
        },
        Effect::AbiCall {
            target: ControlTarget::Direct { address: 0x9003 },
            convention: CallConvention::GoInternalAmd64,
            link_address: Some(0x1004),
            go_evidence,
        },
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let before = crate::decompile::pipeline::native(
        go_ir.clone(),
        Some(side("elf", "x86_64")),
        crate::decompile::profile::before_extended_abi_arity(),
        &options,
        &GoRuntimeStubs,
    );
    let before_text = text(&before);
    assert!(
        before_text.contains("runtime_morestack_noctxt(?)"),
        "{before_text}"
    );
    assert!(
        before_text.contains("runtime_gcWriteBarrier1(?)"),
        "{before_text}"
    );
    assert!(before.emitted.as_ref().unwrap().summary.params.is_empty());

    let after = crate::decompile::pipeline::native(
        go_ir,
        Some(side("elf", "x86_64")),
        crate::decompile::profile::current(),
        &options,
        &GoRuntimeStubs,
    );
    let after_text = text(&after);
    assert!(
        after_text.contains("runtime_morestack_noctxt()"),
        "{after_text}"
    );
    assert!(
        after_text.contains("runtime_gcWriteBarrier1()"),
        "{after_text}"
    );
    let param_names: Vec<&str> = after
        .emitted
        .as_ref()
        .unwrap()
        .summary
        .params
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert_eq!(param_names, vec!["xmm0", "xmm1"]);

    // NoReturn callee with `exact = false, exact_extended = true` drops `(?)`
    // under current() while keeping archived output unchanged.
    struct NoreturnCallee;
    impl CalleeSource for NoreturnCallee {
        fn argument_reads(&self, address: u64, _convention: CallConvention) -> Option<u32> {
            // Simulate legacy false-positive read from `xor esi, esi`.
            (address == 0x9000).then_some(0b10)
        }
        fn callee_arity(&self, address: u64, _convention: CallConvention) -> Option<CalleeArity> {
            (address == 0x9000).then_some(CalleeArity {
                reads: 0,
                exact: false,
                exact_extended: true,
            })
        }
    }
    let nr_ir = program(vec![
        call(CallConvention::SysvAmd64, None),
        Effect::Return { stack_pop_bytes: 0 },
    ]);
    let nr_after = crate::decompile::pipeline::native(
        nr_ir,
        Some(side("elf", "x86_64")),
        crate::decompile::profile::current(),
        &options,
        &NoreturnCallee,
    );
    let nr_text = text(&nr_after);
    assert!(nr_text.contains("sub_9000()"), "{nr_text}");
    assert!(!nr_text.contains("sub_9000(?)"), "{nr_text}");
    let _ = constant(0);
}

#[test]
fn relro_got_slot_resolves_indirect_call_target_and_arity() {
    use crate::decompile::callee_reads::CalleeArity;

    struct RelroGotCallees;
    impl CalleeSource for RelroGotCallees {
        fn slot_local_target(&self, slot: u64) -> Option<u64> {
            (slot == 0x227_4438).then_some(0xb6_fc90)
        }

        fn callee_arity(&self, address: u64, _convention: CallConvention) -> Option<CalleeArity> {
            (address == 0xb6_fc90).then_some(CalleeArity {
                reads: 0b01,
                exact: true,
                exact_extended: true,
            })
        }
    }

    let ir = program(vec![
        set("rdi", 0x42),
        Effect::AbiCall {
            target: ControlTarget::Indirect {
                value: load(absolute(0x227_4438)),
            },
            convention: CallConvention::SysvAmd64,
            link_address: None,
            go_evidence: None,
        },
        ret(),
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
        &RelroGotCallees,
    );
    let rendered = text(&output);
    assert!(
        rendered.contains("sub_b6fc90(0x42)"),
        "expected RELRO GOT slot to resolve to sub_b6fc90(0x42), got:\n{rendered}"
    );
    assert!(
        !rendered.contains("(?)"),
        "expected no (?) after RELRO GOT resolution, got:\n{rendered}"
    );
}

#[test]
fn go_internal_amd64_preserves_r14_xmm15_df_and_models_multi_returns() {
    use crate::decompile::DecompilationStatus;
    use crate::decompile::ssa_build::tests::{add, based, memory, read, read_bits, store, write};

    let store_xmm = |base: &str, disp: i64, reg: &str| Effect::Write {
        destination: memory(based(base, disp), 128),
        value: read_bits(reg, 128),
        zero_extend_upper: false,
    };
    let go_call = |convention: CallConvention, target: u64| Effect::AbiCall {
        target: ControlTarget::Direct { address: target },
        convention,
        link_address: None,
        go_evidence: None,
    };

    // Go amd64 ABIInternal function:
    // 1. Calls runtime.morestack_noctxt (GoMorestackAmd64)
    // 2. Calls a Go function returning (RAX, RBX) (string / (val, err))
    // 3. Calls a Go function returning (RAX, RBX, RCX) (slice)
    // 4. Reads R14 (goroutine g), XMM15 (zero reg), and multi-return results
    //    (RAX, RBX, RCX) after the calls -> must be Complete with 0 unknowns.
    let ir = program(vec![
        go_call(CallConvention::GoMorestackAmd64, 0x2000),
        store_xmm("rsp", 0x10, "xmm15"),
        go_call(CallConvention::GoInternalAmd64, 0x2100),
        store(based("r14", 0x10), read("rbx")),
        go_call(CallConvention::GoInternalAmd64, 0x2200),
        store_xmm("rsp", 0x20, "xmm15"),
        write("rax", add(add(read("rax"), read("rbx")), read("rcx"))),
        ret(),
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
    let rendered = text(&output);
    assert_eq!(
        output.decompilation.status,
        DecompilationStatus::Complete,
        "expected Go ABIInternal function with r14/xmm15 and multi-returns to be complete, unknowns={:?}\n{rendered}",
        output.decompilation.unknowns
    );
    assert!(
        !rendered.contains("unknown_"),
        "expected zero unknown_* in Go ABIInternal output, got:\n{rendered}"
    );
    assert!(
        rendered.contains("&rbx=") && rendered.contains("&rcx="),
        "expected explicit Go multi-return results, got:\n{rendered}"
    );

    // Non-regression: reading a register that Go ABIInternal does NOT preserve
    // or return in (r12) after a Go call must still produce an unknown read.
    let clobbered_ir = program(vec![
        go_call(CallConvention::GoInternalAmd64, 0x2100),
        store(absolute(0x5000), read("r12")),
        ret(),
    ]);
    let clobbered = crate::decompile::pipeline::native(
        clobbered_ir,
        Some(side("elf", "x86_64")),
        crate::decompile::profile::current(),
        &options,
        &crate::decompile::calls::NoCallees,
    );
    assert_eq!(clobbered.decompilation.status, DecompilationStatus::Partial);
    assert!(
        text(&clobbered).contains("unknown_r12"),
        "expected clobbered r12 after Go call to stay unknown, got:\n{}",
        text(&clobbered)
    );
}

#[test]
fn go_indirect_tail_jump_uses_go_internal_convention() {
    use crate::decompile::ssa_build::tests::{based, constant, load, read, write};

    // Case 1 (calls::prepare path): Go amd64 ABIInternal function with an
    // indirect tail jump through a preserved entry code pointer (`load(r14+0x10)`).
    // Case 2 (structure_tail::indirect_tail_calls path): indirect tail jump
    // through a register clobbered by the preceding Go call (`r13`).
    // Both must inherit GoInternalAmd64 (passing rax=11, rbx=22), NOT SysvAmd64.
    for target in [load(based("r14", 0x10)), read("r13")] {
        let ir = program(vec![
            Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x2100 },
                convention: CallConvention::GoInternalAmd64,
                link_address: None,
                go_evidence: None,
            },
            write("rax", constant(11)),
            write("rbx", constant(22)),
            Effect::Branch {
                target: ControlTarget::Indirect { value: target },
                condition: None,
            },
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
        let rendered = text(&output);
        let emitted = output.emitted.as_ref().expect("emitted output");
        let tail_call = emitted
            .calls
            .calls
            .iter()
            .find(|call| call.tail)
            .unwrap_or_else(|| panic!("expected promoted indirect tail call in:\n{rendered}"));
        assert_eq!(
            tail_call.convention,
            Some(CallConvention::GoInternalAmd64),
            "indirect tail jump in Go function must inherit GoInternalAmd64:\n{rendered}"
        );
        assert!(
            rendered.contains("(11, 22)") || rendered.contains("(0xb, 0x16)"),
            "Go indirect tail jump should pass Go register args rax=11, rbx=22:\n{rendered}"
        );
    }
}

#[test]
fn multi_arm_leaf_switch_promotes_all_indirect_tail_jumps() {
    use crate::decompile::ssa_build::tests::{block, branch, compare, function};

    // A leaf function that never touches `rsp` branches between two arms,
    // both ending in indirect tail jumps through fixed GOT slots (one
    // passing a constant in `rsi`, the other a different constant).
    // Synthesizing `rsp` for the first converted arm must not leave the
    // second arm missing `rsp` in its live `values` and stuck as
    // `__jump_indirect`.
    let mut ir = function(vec![
        block(
            0x1000,
            &[0x1010, 0x1002],
            vec![compare(read("rdi"), constant(0)), branch(0x1010, Some("e"))],
        ),
        block(
            0x1002,
            &[],
            vec![
                write("rsi", constant(2)),
                Effect::Branch {
                    target: ControlTarget::Indirect {
                        value: load(absolute(0x3008)),
                    },
                    condition: None,
                },
            ],
        ),
        block(
            0x1010,
            &[],
            vec![
                write("rsi", constant(1)),
                Effect::Branch {
                    target: ControlTarget::Indirect {
                        value: load(absolute(0x3000)),
                    },
                    condition: None,
                },
            ],
        ),
    ]);
    ir.entry = 0x1000;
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
    let rendered = text(&output);
    let emitted = output.emitted.as_ref().expect("emitted output");
    let tail_count = emitted.calls.calls.iter().filter(|call| call.tail).count();
    assert_eq!(
        tail_count, 2,
        "every arm of a leaf switch must promote to a tail call (no __jump_indirect):\n{rendered}"
    );
    assert!(
        !rendered.contains("__jump_indirect"),
        "leaf switch must not leave __jump_indirect:\n{rendered}"
    );
}

#[test]
fn sp_entry_offset_rejects_nested_phi_loop_drift_and_accepts_zero_drift() {
    use crate::decompile::hir::{Class, Const128, Op, Value};
    use crate::decompile::origin::Basis;
    use crate::ir::BinaryOp;

    let mut f = crate::decompile::ssa_build::build(
        &program(vec![adjust("rsp", -8), ret()]),
        &Default::default(),
    )
    .expect("build base function")
    .function;
    let sp = register(&f, "rsp").expect("rsp var");
    let push_val = |f: &mut Function, op: Op| -> u32 {
        let id = f.values.len() as u32;
        f.values.push(Value {
            op,
            bits: 64,
            class: Class::Int,
            origin: 0,
            basis: Basis::Observed,
            uses: 0,
            tainted: false,
            rule: None,
        });
        id
    };
    let c16 = push_val(&mut f, Op::Const(Const128::new(16)));
    let v1 = push_val(&mut f, Op::LiveIn(sp));
    let v1_m16 = push_val(&mut f, Op::Bin(BinaryOp::Subtract, v1, c16));
    // Drifting nested loop: v2 = Phi([v1, v3]), v5 = Phi([v2, v1_m16]), v3 = v5 + 16.
    // The cycle v2 -> v5 -> v3 -> v2 adds +16 per iteration and must return None.
    let v2 = push_val(
        &mut f,
        Op::Phi {
            var: sp,
            inputs: Box::new([]),
        },
    );
    let v5 = push_val(
        &mut f,
        Op::Phi {
            var: sp,
            inputs: Box::new([(0, v2), (1, v1_m16)]),
        },
    );
    let v3 = push_val(&mut f, Op::Bin(BinaryOp::Add, v5, c16));
    f.values[v2 as usize].op = Op::Phi {
        var: sp,
        inputs: Box::new([(0, v1), (1, v3)]),
    };
    assert_eq!(
        sp_entry_offset(&f, v2, sp),
        None,
        "nested Phi cycle with +16 net stack drift must be rejected"
    );

    // Zero-drift loop at non-zero frame offset (-16):
    // z_phi = Phi([v1_m16, z_back]), z_sub = z_phi - 16, z_back = z_sub + 16.
    let z_phi = push_val(
        &mut f,
        Op::Phi {
            var: sp,
            inputs: Box::new([]),
        },
    );
    let z_sub = push_val(&mut f, Op::Bin(BinaryOp::Subtract, z_phi, c16));
    let z_back = push_val(&mut f, Op::Bin(BinaryOp::Add, z_sub, c16));
    f.values[z_phi as usize].op = Op::Phi {
        var: sp,
        inputs: Box::new([(0, v1_m16), (1, z_back)]),
    };
    assert_eq!(
        sp_entry_offset(&f, z_phi, sp),
        Some(-16),
        "zero-drift loop at frame offset -16 must resolve to Some(-16)"
    );
}

#[test]
fn prototype_abi_banks_and_sysv_float_interleaving_respect_abi_rules() {
    use crate::decompile::protos::{self, Family};

    let proto_of = |name: &str| -> Prototype {
        let lookup = protos::lookup(Family::Posix, None, name).expect("posix row exists");
        Prototype {
            parameters: lookup.prototype.param_count() as u8,
            variadic: lookup.prototype.is_variadic(),
            row: lookup.prototype.row_id().0,
        }
    };

    // 1. `ldexp(double, int)`: independent banks on SysV/AAPCS64, positional on
    //    Microsoft x64, rejected on non-independent float ABIs (PPC64/MIPS).
    let ldexp = proto_of("ldexp");
    assert_eq!(
        prototype_param_banks(ldexp, CallConvention::SysvAmd64),
        Some((1, 1))
    );
    assert_eq!(
        prototype_integer_arg_mask(ldexp, CallConvention::SysvAmd64),
        Some(0b01)
    );
    assert_eq!(
        prototype_integer_arg_mask(ldexp, CallConvention::Aapcs64),
        Some(0b01)
    );
    assert_eq!(
        prototype_integer_arg_mask(ldexp, CallConvention::MicrosoftX64),
        Some(0b10)
    );
    assert_eq!(
        prototype_integer_arg_mask(ldexp, CallConvention::Ppc64ElfV2),
        None
    );
    assert_eq!(
        prototype_integer_arg_mask(ldexp, CallConvention::MipsO32),
        None
    );

    // 2. `long double` (`ldexpl`) passes on the stack on SysV AMD64 and must
    //    return None (never misclassified as an XMM float parameter).
    let ldexpl = proto_of("ldexpl");
    assert_eq!(
        prototype_param_banks(ldexpl, CallConvention::SysvAmd64),
        None
    );
    assert_eq!(
        prototype_integer_arg_mask(ldexpl, CallConvention::SysvAmd64),
        None
    );

    // 3. Composite return type (`div` returns `struct div_t`, potential hidden
    //    `sret` register) must return None.
    let div_proto = proto_of("div");
    assert_eq!(
        prototype_param_banks(div_proto, CallConvention::SysvAmd64),
        None
    );
    assert_eq!(
        prototype_integer_arg_mask(div_proto, CallConvention::SysvAmd64),
        None
    );

    // 4. 64-bit `long long` (`llabs`) fits in 1 register on 64-bit SysV AMD64
    //    but requires 2 registers on 32-bit MIPS O32.
    let llabs = proto_of("llabs");
    assert_eq!(
        prototype_param_banks(llabs, CallConvention::SysvAmd64),
        Some((1, 0))
    );
    assert_eq!(prototype_param_banks(llabs, CallConvention::MipsO32), None);

    // 5. `append_sysv_float_arguments` interleaves `ldexp(double x, int exp)`
    //    in declared prototype parameter order `(xmm0, rdi)` rather than `(rdi, xmm0)`.
    let ir = program(vec![
        write("rdi", constant(5)),
        Effect::Write {
            destination: crate::ir::Location::Register {
                slice: crate::ir::RegisterSlice {
                    root: "xmm0".into(),
                    low_bit: 0,
                    bits: 128,
                },
            },
            value: crate::ir::Value::Extend {
                value: Box::new(load(based("rsp", 8))),
                bits: 128,
                signed: false,
            },
            zero_extend_upper: false,
        },
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let sites = crate::decompile::xmm_results::sites(
        &ir,
        crate::decompile::xmm_results::FloatConvention::SysVAmd64,
    );
    let built = crate::decompile::ssa_build::build_with_float_sites(
        &ir,
        &options,
        &std::collections::BTreeMap::new(),
        &std::collections::BTreeMap::new(),
        false,
        &[],
        &sites,
    )
    .expect("build");
    let site = built
        .function
        .values
        .iter()
        .find_map(|v| match &v.op {
            crate::decompile::hir::Op::Call(site) => Some(site),
            _ => None,
        })
        .expect("call site");
    let (args, source) = arguments(
        &built.function,
        site,
        None,
        Some(ldexp),
        &NoCallees,
        false,
        0,
        &BTreeSet::new(),
        true,
        true,
        None,
        ShownArity::Off,
        false,
    );
    assert_eq!(source, Source::Prototype);
    assert_eq!(args.len(), 2, "expected (xmm0, rdi) for ldexp");
    assert!(
        args[0].float.is_some(),
        "param 0 of ldexp must be float (xmm0)"
    );
    assert!(
        args[1].float.is_none(),
        "param 1 of ldexp must be integer (rdi)"
    );

    // 5b. `ldexpl(long double, int)` with `xmm0` live must NOT append a spurious
    //     `xmm0` argument via heuristic fallback.
    let (ldexpl_args, ldexpl_source) = arguments(
        &built.function,
        site,
        None,
        Some(ldexpl),
        &NoCallees,
        false,
        0,
        &BTreeSet::new(),
        true,
        true,
        None,
        ShownArity::Off,
        false,
    );
    assert_eq!(ldexpl_source, Source::Prototype);
    assert!(
        ldexpl_args.iter().all(|arg| arg.float.is_none()),
        "ldexpl must not append heuristic xmm0: {:?}",
        ldexpl_args
    );
}

#[test]
fn a_prototype_wider_than_the_written_bits_keeps_the_whole_register_under_strict_arity() {
    // `mov dil, 1; call llabs`: only RDI's low byte written over its entry
    // value, for a `long long` parameter.
    let ir = program(vec![
        Effect::Write {
            destination: crate::decompile::ssa_build::tests::location("rdi", 0, 8),
            value: crate::ir::Value::Constant { value: 1, bits: 8 },
            zero_extend_upper: false,
        },
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let built = crate::decompile::ssa_build::build_with_float_sites(
        &ir,
        &crate::decompile::ssa_build::BuildOptions {
            call_results: true,
            ..Default::default()
        },
        &std::collections::BTreeMap::new(),
        &std::collections::BTreeMap::new(),
        false,
        &[],
        &crate::decompile::xmm_results::sites(
            &ir,
            crate::decompile::xmm_results::FloatConvention::SysVAmd64,
        ),
    )
    .expect("build");
    let site = built
        .function
        .values
        .iter()
        .find_map(|v| match &v.op {
            crate::decompile::hir::Op::Call(site) => Some(site),
            _ => None,
        })
        .expect("call site");
    let first_bits = |prototype: Option<Prototype>, shown: ShownArity| {
        let (args, _) = arguments(
            &built.function,
            site,
            None,
            prototype,
            &NoCallees,
            false,
            0,
            &BTreeSet::new(),
            true,
            true,
            None,
            shown,
            false,
        );
        built.function.value(args[0].value).bits
    };
    let llabs =
        crate::decompile::protos::lookup(crate::decompile::protos::Family::Posix, None, "llabs")
            .map(|lookup| Prototype {
                parameters: lookup.prototype.param_count() as u8,
                variadic: lookup.prototype.is_variadic(),
                row: lookup.prototype.row_id().0,
            });
    assert!(llabs.is_some());
    // The earlier arity proof narrowed the argument to the byte.
    assert_eq!(first_bits(llabs, ShownArity::On), 8);
    // The strict rules keep the 64-bit parameter whole.
    assert_eq!(first_bits(llabs, ShownArity::Strict), 64);
    // Without a prototype the written byte is the argument.
    assert_eq!(first_bits(None, ShownArity::Strict), 8);
}

/// An ARM32 graph of a verified mode has AAPCS32 from IR schema 61, so its
/// tail calls are converted under it too; earlier schemas, and a graph
/// without a mode, name no convention.
#[test]
fn arm32_tail_calls_take_aapcs32_from_schema_61_only() {
    use crate::ir::ARM32_INDIRECT_IR_SCHEMA_VERSION as SCHEMA;
    let mut arm = side("elf", "arm");
    assert_eq!(image_convention(SCHEMA, &arm), None);
    arm.arm_mode = Some(crate::arm32::ArmMode::Thumb);
    assert_eq!(
        image_convention(SCHEMA, &arm),
        Some(CallConvention::Aapcs32)
    );
    assert_eq!(image_convention(SCHEMA - 1, &arm), None);
    assert_eq!(
        image_convention(SCHEMA, &side("elf", "x86_64")),
        Some(CallConvention::SysvAmd64)
    );
}
