//! Calls, prototypes and returns under the use-types layer
//! (`PassSet::USE_TYPES`, profile bit 37): each case is an x86-64 function
//! given by its instruction bytes, printed under the dispatcher before the
//! layer and under `current()`. The expected text is worked out from the
//! listing beside the case.

use super::calls::{Callee, CalleeSource, Prototype};
use super::pipeline::{GraphSideInfo, Output, native};
use super::profile::{self, SemanticProfile};
use super::protos;
use super::ssa_build::BuildOptions;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph};
use crate::ir::lift_function_for_schema;

const ENTRY: u64 = 0x1000;
const RET: &[u8] = &[0xc3];
const CALLEE: u64 = 0x9000;

/// One callee at `CALLEE`, named `name`. `export`: the image's own export
/// directory names it (a DLL's own function), as ntdll's are; otherwise it
/// is an import stub. `format` is the image's.
struct One {
    name: &'static str,
    export: bool,
    format: &'static str,
}

impl CalleeSource for One {
    fn name(&self, address: u64) -> Option<String> {
        (address == CALLEE).then(|| self.name.to_owned())
    }

    fn defined_name(&self, address: u64) -> Option<String> {
        (address == CALLEE && self.export).then(|| self.name.to_owned())
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        let Callee::Address(CALLEE) = *callee else {
            return None;
        };
        let family = protos::Family::for_format(self.format)?;
        let found = protos::lookup(family, None, self.name)?;
        super::callees::convert(found.prototype, self.format, "x86_64")
    }
}

/// `call rel32` at `address` to `target`.
fn call(address: u64, target: u64) -> Vec<u8> {
    let rel = (target as i64 - (address as i64 + 5)) as i32;
    let mut bytes = vec![0xe8];
    bytes.extend_from_slice(&rel.to_le_bytes());
    bytes
}

/// One block of instruction bytes from `ENTRY`, `before` ahead of a call to
/// `CALLEE` and `after` behind it.
fn block(format: &str, before: &[&[u8]], after: &[&[u8]]) -> FunctionGraph {
    graph_of(format, before, true, after)
}

/// The instruction bytes `before`, a call to `CALLEE` when `calls`, and
/// `after`, as one block from `ENTRY`.
fn graph_of(format: &str, before: &[&[u8]], calls: bool, after: &[&[u8]]) -> FunctionGraph {
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.architecture = "x86_64".to_owned();
    graph.format = format.to_owned();
    graph.exception_cleanup = None;
    graph.status = AnalysisStatus::Complete;
    graph.entry = ENTRY;
    graph.warnings.clear();
    graph.call_targets = if calls { vec![CALLEE] } else { Vec::new() };
    let template = graph.blocks[0].instructions[0].clone();
    let mut records = Vec::new();
    let mut address = ENTRY;
    let mut push = |bytes: &[u8], calls: bool, address: &mut u64| {
        let mut record = template.clone();
        record.address = *address;
        record.size = bytes.len() as u32;
        record.bytes = crate::analysis::RecordBytes::new(&bytes);
        record.flow = if calls { "call" } else { "next" }.into();
        record.text = String::new();
        record.successors.clear();
        *address += bytes.len() as u64;
        records.push(record);
    };
    for bytes in before {
        push(bytes, false, &mut address);
    }
    if calls {
        let site = call(address, CALLEE);
        push(&site, true, &mut address);
    }
    for bytes in after {
        push(bytes, false, &mut address);
    }
    graph.instruction_count = records.len();
    graph.blocks = vec![Block {
        start: ENTRY,
        instructions: records,
        successors: smallvec::SmallVec::new(),
    }];
    graph.limits.max_instructions = 4096;
    graph.limits.max_blocks = 256;
    graph
}

fn run_with(
    graph: &FunctionGraph,
    dispatcher: &'static SemanticProfile,
    callees: &dyn CalleeSource,
) -> Output {
    let selected = profile::for_graph(dispatcher, graph);
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let ir = lift_function_for_schema(graph, selected.ir_schema);
    let side = GraphSideInfo::for_semantics(graph, selected, callees);
    native(ir, side, selected, &options, callees)
}

/// The text before the layer and with it.
fn texts(graph: &FunctionGraph, callees: &dyn CalleeSource) -> (String, String) {
    let before = run_with(graph, profile::before_use_types_alone(), callees);
    let after = run_with(graph, profile::current_alone(), callees);
    assert!(after.profile.has_use_types());
    assert!(!before.profile.has_use_types());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    let (before, after) = (before.decompilation.text(), after.decompilation.text());
    println!("{before}\n----\n{after}");
    (before, after)
}

fn has(text: &str, line: &str) {
    assert!(
        text.lines().any(|candidate| candidate.trim() == line),
        "missing `{line}` in:\n{text}"
    );
}

const MOV_ECX_6: &[u8] = &[0xb9, 0x06, 0x00, 0x00, 0x00];
const MOV_EDX_7: &[u8] = &[0xba, 0x07, 0x00, 0x00, 0x00];
const XOR_EAX: &[u8] = &[0x31, 0xc0];

#[test]
fn an_ntdll_export_takes_its_documented_argument_count() {
    // mov ecx, 6; mov edx, 7; call RtlRestoreLastWin32Error; xor eax, eax;
    // ret. The function is `VOID RtlRestoreLastWin32Error(LONG)`: edx is
    // no argument, so the call shows one.
    let graph = block("pe", &[MOV_ECX_6, MOV_EDX_7], &[XOR_EAX, RET]);
    let callees = One {
        name: "RtlRestoreLastWin32Error",
        export: true,
        format: "pe",
    };
    let (before, after) = texts(&graph, &callees);
    has(
        &before,
        "RtlRestoreLastWin32Error(6, 7) /* arguments inferred */;",
    );
    has(&after, "RtlRestoreLastWin32Error(6);");
}

#[test]
fn an_ntdll_name_another_image_defines_keeps_inferred_arguments() {
    // The same code where the callee is an import stub of no known
    // library: nothing binds the name to ntdll.
    let graph = block("pe", &[MOV_ECX_6, MOV_EDX_7], &[XOR_EAX, RET]);
    let callees = One {
        name: "RtlRestoreLastWin32Error",
        export: false,
        format: "pe",
    };
    let (before, after) = texts(&graph, &callees);
    assert_eq!(before, after);
}

#[test]
fn an_ntdll_result_takes_its_documented_type() {
    // call RtlTlsSetValue; mov [rip+0x100], eax; xor eax, eax; ret.
    // Nothing the function writes is an argument, so before the layer the
    // call shows none known; `NTSTATUS RtlTlsSetValue(ULONG, PVOID)` takes
    // rcx and rdx, the second a pointer.
    let graph = block(
        "pe",
        &[],
        &[&[0x89, 0x05, 0x00, 0x01, 0x00, 0x00], XOR_EAX, RET],
    );
    let callees = One {
        name: "RtlTlsSetValue",
        export: true,
        format: "pe",
    };
    let (before, after) = texts(&graph, &callees);
    has(&before, "g_110b = RtlTlsSetValue(?);");
    has(&after, "g_110b = RtlTlsSetValue(rcx, rdx);");
    assert!(after.contains("PVOID rdx"), "{after}");
}

/// Core Foundation's `CFArrayGetValueAtIndex(CFArrayRef, CFIndex)` on
/// x86-64 Mach-O: `mov esi, 3; mov edx, 8; call; ret`. The declaration
/// gives two arguments, so edx is none, and types the array.
#[test]
fn a_core_foundation_import_takes_its_documented_arguments_and_types() {
    let graph = block(
        "macho",
        &[
            &[0xbe, 0x03, 0x00, 0x00, 0x00],
            &[0xba, 0x08, 0x00, 0x00, 0x00],
        ],
        &[RET],
    );
    let callees = One {
        name: "CFArrayGetValueAtIndex",
        export: false,
        format: "macho",
    };
    let (before, after) = texts(&graph, &callees);
    assert!(before.contains("3, 8)"), "{before}");
    assert!(!before.contains("CFArrayRef"), "{before}");
    assert!(after.contains("CFArrayGetValueAtIndex(rdi, 3)"), "{after}");
    assert!(after.contains("CFArrayRef rdi"), "{after}");
    assert!(!after.contains("arguments inferred"), "{after}");
}

/// IOKit's `IOPMAssertionRelease(IOPMAssertionID)` takes one argument: esi,
/// which the caller also set, is none.
#[test]
fn an_iokit_import_takes_its_documented_argument_count() {
    let graph = block("macho", &[&[0xbe, 0x07, 0x00, 0x00, 0x00]], &[RET]);
    let callees = One {
        name: "IOPMAssertionRelease",
        export: false,
        format: "macho",
    };
    let (before, after) = texts(&graph, &callees);
    assert!(before.contains(", 7)"), "{before}");
    assert!(after.contains("IOPMAssertionRelease(rdi)"), "{after}");
}

/// A function the Mach-O image itself defines under a documented name is
/// no import of the framework: the declaration is not applied.
#[test]
fn a_function_the_image_defines_takes_no_framework_declaration() {
    let graph = block(
        "macho",
        &[
            &[0xbe, 0x03, 0x00, 0x00, 0x00],
            &[0xba, 0x08, 0x00, 0x00, 0x00],
        ],
        &[RET],
    );
    let callees = One {
        name: "CFArrayGetValueAtIndex",
        export: true,
        format: "macho",
    };
    let (_, after) = texts(&graph, &callees);
    assert!(after.contains("3, 8)"), "{after}");
    assert!(!after.contains("CFArrayRef"), "{after}");
}

#[test]
fn an_apple_import_takes_its_documented_argument_count() {
    // os_log_create(const char *, const char *) on x86-64 Mach-O:
    // mov edi, 6; mov esi, 7; mov edx, 8; call os_log_create; ret. edx is
    // no argument.
    let graph = block(
        "macho",
        &[
            &[0xbf, 0x06, 0x00, 0x00, 0x00],
            &[0xbe, 0x07, 0x00, 0x00, 0x00],
            &[0xba, 0x08, 0x00, 0x00, 0x00],
        ],
        &[RET],
    );
    let callees = One {
        name: "os_log_create",
        export: false,
        format: "macho",
    };
    let (before, after) = texts(&graph, &callees);
    assert!(before.contains("os_log_create(6, 7, 8)"), "{before}");
    assert!(after.contains("os_log_create(6, 7)"), "{after}");
    assert!(!after.contains("os_log_create(6, 7, 8)"), "{after}");
}

#[test]
fn openat_takes_one_optional_argument_at_most() {
    // mov edi, 6; mov esi, 7; mov edx, 8; mov ecx, 9; mov r8d, 10;
    // mov r9d, 11; call openat; ret. `int openat(int, const char *, int,
    // ...)` reads one mode argument at most: r8 and r9 are no arguments.
    let graph = block(
        "elf",
        &[
            &[0xbf, 0x06, 0x00, 0x00, 0x00],
            &[0xbe, 0x07, 0x00, 0x00, 0x00],
            &[0xba, 0x08, 0x00, 0x00, 0x00],
            &[0xb9, 0x09, 0x00, 0x00, 0x00],
            &[0x41, 0xb8, 0x0a, 0x00, 0x00, 0x00],
            &[0x41, 0xb9, 0x0b, 0x00, 0x00, 0x00],
        ],
        &[RET],
    );
    let callees = One {
        name: "openat",
        export: false,
        format: "elf",
    };
    let (before, after) = texts(&graph, &callees);
    has(
        &before,
        "return openat(6, 7, 8, 9, 0xa, 0xb) /* arguments inferred */;",
    );
    has(
        &after,
        "return openat(6, 7, 8, 9) /* arguments inferred */;",
    );
}

#[test]
fn int_2c_prints_as_the_assertion_trap_intrinsic() {
    // test ecx, ecx; int 0x2c: the trap ends the recovered code, as before;
    // the text names it.
    let graph = graph_of("pe", &[&[0x85, 0xc9], &[0xcd, 0x2c]], false, &[]);
    let callees = One {
        name: "unused",
        export: false,
        format: "pe",
    };
    let (before, after) = texts(&graph, &callees);
    assert!(before.contains("__unknown_continuation()"), "{before}");
    assert!(after.contains("__int2c();"), "{after}");
    assert!(!after.contains("__unknown_continuation"), "{after}");
}

#[test]
fn a_returned_dword_result_makes_a_dword_function() {
    // call GetCurrentThreadId; ret. The function returns what the call
    // returns, a DWORD whose upper register half the convention leaves
    // undefined: the function's result is that DWORD.
    let graph = block("pe", &[], &[RET]);
    let callees = One {
        name: "GetCurrentThreadId",
        export: false,
        format: "pe",
    };
    let (before, after) = texts(&graph, &callees);
    has(&before, "uint64_t sub_1000() {");
    has(&after, "DWORD sub_1000() {");
    has(&after, "return GetCurrentThreadId();");
}

#[test]
fn a_dword_result_variable_is_a_dword() {
    // call GetCurrentThreadId; mov [rip+0x100], eax; mov [rip+0x200], eax;
    // xor eax, eax; ret. The result is read twice at 32 bits.
    let graph = block(
        "pe",
        &[],
        &[
            &[0x89, 0x05, 0x00, 0x01, 0x00, 0x00],
            &[0x89, 0x05, 0x00, 0x02, 0x00, 0x00],
            XOR_EAX,
            RET,
        ],
    );
    let callees = One {
        name: "GetCurrentThreadId",
        export: false,
        format: "pe",
    };
    let (_, after) = texts(&graph, &callees);
    assert!(
        after.contains("DWORD v1 = GetCurrentThreadId();"),
        "{after}"
    );
}

#[test]
fn a_result_also_read_whole_keeps_its_width() {
    // call GetCurrentThreadId; mov [rip+0x100], eax; mov [rip+0x200], rax;
    // xor eax, eax; ret. The second store reads the whole register, so no
    // 32-bit variable holds what the text reads.
    let graph = block(
        "pe",
        &[],
        &[
            &[0x89, 0x05, 0x00, 0x01, 0x00, 0x00],
            &[0x48, 0x89, 0x05, 0x00, 0x02, 0x00, 0x00],
            XOR_EAX,
            RET,
        ],
    );
    let callees = One {
        name: "GetCurrentThreadId",
        export: false,
        format: "pe",
    };
    let (before, after) = texts(&graph, &callees);
    assert_eq!(before, after);
}

#[test]
fn a_returned_result_beside_a_wide_constant_keeps_the_register_type() {
    // test ecx, ecx; je L; call GetCurrentThreadId; ret;
    // L: mov rax, 0x100000000; ret. A constant the DWORD cannot hold is
    // returned on one path: the function's result is the whole register.
    let mut graph = block("pe", &[&[0x85, 0xc9], &[0x74, 0x06]], &[RET]);
    let template = graph.blocks[0].instructions[0].clone();
    let split = 2;
    let mut tail = graph.blocks[0].instructions.split_off(split);
    graph.blocks[0].instructions[1].flow = "conditional_branch".into();
    let call_start = tail[0].address;
    let wide_at = tail.last().map(|record| record.address + 1).unwrap_or(0);
    let mut records = Vec::new();
    for (bytes, address) in [
        (&[0x48, 0xb8, 0, 0, 0, 0, 1, 0, 0, 0][..], wide_at),
        (RET, wide_at + 10),
    ] {
        let mut record = template.clone();
        record.address = address;
        record.size = bytes.len() as u32;
        record.bytes = crate::analysis::RecordBytes::new(&bytes);
        record.flow = "next".into();
        record.text = String::new();
        record.successors.clear();
        records.push(record);
    }
    tail.iter_mut().for_each(|record| record.successors.clear());
    graph.blocks[0].successors = smallvec::smallvec![call_start, wide_at];
    graph.blocks.push(Block {
        start: call_start,
        instructions: tail,
        successors: smallvec::SmallVec::new(),
    });
    graph.blocks.push(Block {
        start: wide_at,
        instructions: records,
        successors: smallvec::SmallVec::new(),
    });
    graph.instruction_count = graph.blocks.iter().map(|b| b.instructions.len()).sum();
    let callees = One {
        name: "GetCurrentThreadId",
        export: false,
        format: "pe",
    };
    let (_, after) = texts(&graph, &callees);
    assert!(!after.contains("DWORD sub_1000"), "{after}");
}

#[test]
fn a_returned_structure_pointer_types_the_function() {
    // mov edi, 0x20; call malloc; mov qword [rax], 0; mov dword [rax+8], 1;
    // mov byte [rax+0xc], 2; ret. The function returns the pointer the
    // struct-types layer declares a pointer to the structure.
    let graph = block(
        "elf",
        &[&[0xbf, 0x20, 0x00, 0x00, 0x00]],
        &[
            &[0x48, 0xc7, 0x00, 0x00, 0x00, 0x00, 0x00],
            &[0xc7, 0x40, 0x08, 0x01, 0x00, 0x00, 0x00],
            &[0xc6, 0x40, 0x0c, 0x02],
            RET,
        ],
    );
    let callees = One {
        name: "malloc",
        export: false,
        format: "elf",
    };
    let (before, after) = texts(&graph, &callees);
    assert!(before.contains("uint64_t sub_1000("), "{before}");
    assert!(after.contains("struct s_1000_1 *sub_1000("), "{after}");
    assert!(!after.contains("return (uint64_t)"), "{after}");
}

#[test]
fn a_dword_result_variable_reads_as_its_uint32() {
    // call GetCurrentThreadId; mov [rip+0x100], eax; mov ecx, eax;
    // mov [rip+0x200], rcx; xor eax, eax; ret. The second store is the
    // zero extension of the 32-bit result: the variable's reads print as
    // they do for a `uint32_t` variable, with no cut of their own.
    let graph = block(
        "pe",
        &[],
        &[
            &[0x89, 0x05, 0x00, 0x01, 0x00, 0x00],
            &[0x89, 0xc1],
            &[0x48, 0x89, 0x0d, 0x00, 0x02, 0x00, 0x00],
            XOR_EAX,
            RET,
        ],
    );
    let callees = One {
        name: "GetCurrentThreadId",
        export: false,
        format: "pe",
    };
    let (before, after) = texts(&graph, &callees);
    assert!(
        after.contains("DWORD v1 = GetCurrentThreadId();"),
        "{after}"
    );
    assert_eq!(
        before.replace("uint32_t v1 = ", "DWORD v1 = "),
        after,
        "only the declaration changes"
    );
}

#[test]
fn a_dword_result_kept_across_a_call_is_a_dword() {
    // call GetLastError; mov ebx, eax; call GetLastError;
    // mov [rip+0x100], ebx; xor eax, eax; ret. The second call's site
    // lists the first result in rax, which the Microsoft convention passes
    // nothing in: the result is still read only at 32 bits.
    let second = call(ENTRY + 7, CALLEE);
    let graph = block(
        "pe",
        &[],
        &[
            &[0x89, 0xc3],
            &second,
            &[0x89, 0x1d, 0x00, 0x01, 0x00, 0x00],
            XOR_EAX,
            RET,
        ],
    );
    let callees = One {
        name: "GetLastError",
        export: false,
        format: "pe",
    };
    let (_, after) = texts(&graph, &callees);
    assert!(after.contains("DWORD v1 = GetLastError();"), "{after}");
}

#[test]
fn a_result_returned_whole_keeps_its_width() {
    // call GetCurrentThreadId; mov [rip+0x100], eax; ret. The return hands
    // the caller the whole register.
    let graph = block("pe", &[], &[&[0x89, 0x05, 0x00, 0x01, 0x00, 0x00], RET]);
    let callees = One {
        name: "GetCurrentThreadId",
        export: false,
        format: "pe",
    };
    let (_, after) = texts(&graph, &callees);
    assert!(!after.contains("DWORD v"), "{after}");
}
