//! Tests of loads folded past stores of other bytes. Each fixture runs
//! through the native pipeline; the tree is run against the IR's trace and
//! the printed text by the mechanised check, which evaluates a moved load
//! where the text reads it and fails if a store in between wrote its bytes.

use crate::decompile::emit::tests::{check_citations, check_traces, run, side, text};
use crate::decompile::pipeline::Output;
use crate::decompile::ssa_build::tests::{
    absolute, add, based, block, constant, function, load, read, store, write,
};
use crate::decompile::structure_check::{self, TextCheck};
use crate::ir::{Effect, FunctionIr};

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

fn checked(name: &str, ir: &FunctionIr) -> (Output, String) {
    let output = run(ir, Some(side("pe", "x86_64")));
    check_citations(name, &output);
    assert!(
        check_traces(name, ir, &output) > 0,
        "{name}: no trace compared"
    );
    match structure_check::check(ir, &output, 1..9) {
        TextCheck::Passed { compared } => assert!(compared > 0, "{name}: nothing compared"),
        other => panic!("{name}: {other:?}\n{}", text(&output)),
    }
    let printed = text(&output);
    (output, printed)
}

fn body(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|line| !line.starts_with("//"))
        .skip(1)
        .map(str::trim)
        .collect()
}

/// `rax = *(rcx + 8); <store>; return rax;`
fn load_store_return(stored: Effect) -> FunctionIr {
    function(vec![block(
        0,
        &[],
        vec![write("rax", load(based("rcx", 8))), stored, ret()],
    )])
}

#[test]
fn a_load_is_folded_past_a_store_to_other_bytes_of_the_same_base() {
    // The load reads bytes 8..16 of rcx, the store writes 16..24: the
    // return reads what the load read.
    let ir = load_store_return(store(based("rcx", 0x10), constant(5)));
    let (_, printed) = checked("past a disjoint store", &ir);
    assert_eq!(
        body(&printed),
        [
            "*(uint64_t*)(rcx + 0x10) = 5;",
            "return *(uint64_t*)(rcx + 8);",
            "}"
        ],
        "{printed}"
    );

    // Bytes 0..8 end where the load starts: still disjoint.
    let ir = load_store_return(store(based("rcx", 0), constant(5)));
    let (_, printed) = checked("adjacent below", &ir);
    assert!(
        printed.contains("return *(uint64_t*)(rcx + 8);"),
        "{printed}"
    );
}

#[test]
fn a_store_that_may_write_the_loaded_bytes_keeps_the_load_before_it() {
    // Overlap: a store of 8 bytes at rcx + 4 writes bytes 8..12 of the load.
    let ir = load_store_return(store(based("rcx", 4), constant(5)));
    let (_, printed) = checked("overlapping store", &ir);
    assert!(
        printed.contains("uint64_t v1 = *(uint64_t*)(rcx + 8);"),
        "{printed}"
    );
    // Another pointer: rdx may equal rcx + 8.
    let ir = load_store_return(store(based("rdx", 0), constant(5)));
    let (_, printed) = checked("other base", &ir);
    assert!(
        printed.contains("uint64_t v1 = *(uint64_t*)(rcx + 8);"),
        "{printed}"
    );
    // A constant address against a pointer: unknown.
    let ir = load_store_return(store(absolute(0x2000), constant(5)));
    let (_, printed) = checked("absolute store", &ir);
    assert!(
        printed.contains("uint64_t v1 = *(uint64_t*)(rcx + 8);"),
        "{printed}"
    );
}

#[test]
fn constant_addresses_are_compared_by_their_bytes() {
    // Load 8 bytes at 0x2000, store at 0x2008 (disjoint) and at 0x2004
    // (overlapping bytes 0x2004..0x2008).
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rax", load(absolute(0x2000))),
            store(absolute(0x2008), constant(1)),
            ret(),
        ],
    )]);
    let (_, printed) = checked("absolute disjoint", &ir);
    assert!(printed.contains("return *(uint64_t*)0x2000;"), "{printed}");
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rax", load(absolute(0x2000))),
            store(absolute(0x2004), constant(1)),
            ret(),
        ],
    )]);
    let (_, printed) = checked("absolute overlapping", &ir);
    assert!(
        printed.contains("uint64_t v1 = *(uint64_t*)0x2000;"),
        "{printed}"
    );
}

#[test]
fn a_store_through_a_reassigned_register_is_another_base() {
    // `rax = *(rcx + 8); rcx = rcx + 0x10; *(rcx - 8) = 1; return rax;`
    // The store writes rcx_entry + 8: exactly the loaded bytes. The two
    // addresses are chains of constants on the same entry value.
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rax", load(based("rcx", 8))),
            write("rcx", add(read("rcx"), constant(0x10))),
            store(based("rcx", -8), constant(1)),
            ret(),
        ],
    )]);
    let (_, printed) = checked("same bytes through a moved base", &ir);
    assert!(
        printed.contains("uint64_t v1 = *(uint64_t*)(rcx + 8);"),
        "{printed}"
    );
}

#[test]
fn a_store_into_the_own_frame_misses_loads_through_pointers() {
    // `rsp -= 0x38; rax = *(rcx + 8); *(rsp + 0x20) = 1; rsp += 0x38;
    // return rax;` The store writes entry offsets -0x18..-0x10, below the
    // entry stack pointer, and no frame address is used as a value: rcx
    // cannot point there.
    let frame = |escape: bool| {
        let mut effects = vec![
            write("rsp", add(read("rsp"), constant((-0x38i64) as u64))),
            write("rax", load(based("rcx", 8))),
            store(based("rsp", 0x20), constant(1)),
        ];
        if escape {
            // The address of the slot is stored to a global: anything may
            // write through it later, and nothing proves rcx is not it.
            effects.insert(1, store(absolute(0x2000), add(read("rsp"), constant(0x20))));
        }
        effects.push(write("rsp", add(read("rsp"), constant(0x38))));
        effects.push(ret());
        function(vec![block(0, &[], effects)])
    };
    let (_, printed) = checked("private frame store", &frame(false));
    assert!(
        printed.contains("return *(uint64_t*)(rcx + 8);"),
        "{printed}"
    );
    let (_, printed) = checked("escaped frame store", &frame(true));
    assert!(
        printed.contains("uint64_t v1 = *(uint64_t*)(rcx + 8);"),
        "{printed}"
    );
}

/// `rax = *(rcx + 8); *(rsp + offset) = 1; return rax;` with no frame
/// allocated: `offset` is relative to the entry stack pointer.
fn above_entry(offset: i64) -> FunctionIr {
    function(vec![block(
        0,
        &[],
        vec![
            write("rax", load(based("rcx", 8))),
            store(based("rsp", offset), constant(1)),
            ret(),
        ],
    )])
}

#[test]
fn the_microsoft_x64_home_space_is_the_function_own() {
    // Entry offsets 8..0x28 are the 32 bytes of home space the caller
    // reserves for the callee: offsets 8 and 0x20 (bytes 0x20..0x28) are
    // in it.
    for offset in [8, 0x20] {
        let (_, printed) = checked("home space store", &above_entry(offset));
        assert!(
            printed.contains("return *(uint64_t*)(rcx + 8);"),
            "{offset:#x}: {printed}"
        );
    }
}

fn binary(
    op: crate::ir::BinaryOp,
    left: crate::ir::Value,
    right: crate::ir::Value,
) -> crate::ir::Value {
    crate::ir::Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits: 64,
    }
}

#[test]
fn a_store_through_a_realigned_stack_pointer_may_write_a_frame_slot() {
    // `rbp = rsp; rsp &= -16; rsp -= 0x20; rax = *(rbp - 0x10);
    // *(rsp + 0x18) = 1; rsp = rbp; return rax;` At entry rsp is 8 modulo
    // 16 (the call pushed the return address onto a 16-byte aligned
    // stack), so `rsp & -16` is entry - 8 and the store writes entry -
    // 0x10: the very bytes loaded. The store's address is the realigned
    // stack pointer plus a constant, not the entry value plus one, and must
    // not count as unrelated to the frame.
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rbp", read("rsp")),
            write(
                "rsp",
                binary(
                    crate::ir::BinaryOp::And,
                    read("rsp"),
                    constant((-16i64) as u64),
                ),
            ),
            write("rsp", add(read("rsp"), constant((-0x20i64) as u64))),
            write("rax", load(based("rbp", -0x10))),
            store(based("rsp", 0x18), constant(1)),
            write("rsp", read("rbp")),
            ret(),
        ],
    )]);
    let (_, printed) = checked("realigned frame store", &ir);
    assert!(
        !printed.contains("return *(uint64_t*)"),
        "the load must be read before the store: {printed}"
    );
    // A variable amount taken off the stack pointer (`alloca`) likewise.
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rax", load(based("rsp", -0x20))),
            write(
                "rsp",
                binary(crate::ir::BinaryOp::Subtract, read("rsp"), read("rdx")),
            ),
            store(based("rsp", 0), constant(1)),
            ret(),
        ],
    )]);
    let (_, printed) = checked("alloca frame store", &ir);
    assert!(
        !printed.contains("return *(uint64_t*)"),
        "the load must be read before the store: {printed}"
    );
}

#[test]
fn the_home_space_is_not_private_once_the_entry_stack_pointer_escapes() {
    // `*(0x2000) = rsp; rdx = *(0x2000); rax = *(rdx + 8); *(rsp + 8) = 1;
    // return rax;` rdx is the entry stack pointer, read back from memory:
    // the load reads the home slot the store writes.
    let ir = function(vec![block(
        0,
        &[],
        vec![
            store(absolute(0x2000), read("rsp")),
            write("rdx", load(absolute(0x2000))),
            write("rax", load(based("rdx", 8))),
            store(based("rsp", 8), constant(1)),
            ret(),
        ],
    )]);
    let (_, printed) = checked("escaped entry stack pointer", &ir);
    assert!(
        !printed.contains("return *(uint64_t*)"),
        "the load must be read before the store: {printed}"
    );
}

#[test]
fn a_store_above_the_home_space_is_not_private() {
    // Entry offset 0x28 is the caller's fifth argument slot, offset 0 the
    // return address: neither is given to the callee as scratch.
    for offset in [0, 0x28, 0x30] {
        let (_, printed) = checked("caller side store", &above_entry(offset));
        assert!(
            printed.contains("uint64_t v1 = *(uint64_t*)(rcx + 8);"),
            "{offset:#x}: {printed}"
        );
    }
}

// Machine code: a frame address plus an index.

use crate::decompile::calls::NoCallees;
use crate::decompile::pipeline::{GraphSideInfo, native};
use crate::decompile::profile::{self, SemanticProfile};
use crate::decompile::ssa_build::BuildOptions;
use crate::ir::lift_function_for_schema;

/// One block of x86-64 instructions of a System V ELF function, lifted
/// and decompiled under the profile `requested` selects for it: the IR,
/// the output and the mechanised check of the text.
fn machine(
    instructions: &[&[u8]],
    requested: &'static SemanticProfile,
) -> (FunctionIr, Output, TextCheck) {
    let graph = crate::decompile::system_float_values_tests::graph(
        "elf",
        "x86_64",
        0x40_1000,
        &[(instructions, &[])],
    );
    let selected = profile::for_graph(requested, &graph);
    let ir = lift_function_for_schema(&graph, selected.ir_schema);
    let side = GraphSideInfo::for_semantics(&graph, selected, &NoCallees);
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let output = native(ir.clone(), side, selected, &options, &NoCallees);
    let check = structure_check::check(&ir, &output, 1..9);
    (ir, output, check)
}

/// The statements of the text and its status, under `requested`. The
/// mechanised check must pass: it runs the text on random register values,
/// under which an index is never the one value that makes two addresses
/// equal, so it passes for the texts of both profiles.
fn statements(
    name: &str,
    instructions: &[&[u8]],
    requested: &'static SemanticProfile,
) -> Vec<String> {
    let (_, output, check) = machine(instructions, requested);
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete,
        "{name}"
    );
    assert!(
        matches!(check, TextCheck::Passed { .. }),
        "{name}: {check:?}"
    );
    check_citations(name, &output);
    text(&output)
        .lines()
        .filter(|line| line.starts_with("    "))
        .map(|line| line.trim().to_owned())
        .collect()
}

const PUSH_RBP: &[u8] = &[0x55];
const MOV_RBP_RSP: &[u8] = &[0x48, 0x89, 0xe5];
/// `movsxd rcx, edi`: the index.
const INDEX: &[u8] = &[0x48, 0x63, 0xcf];
const MOVZX_EAX_AL: &[u8] = &[0x0f, 0xb6, 0xc0];
const POP_RBP: &[u8] = &[0x5d];
const RET: &[u8] = &[0xc3];

#[test]
fn a_load_at_a_frame_address_plus_an_index_is_read_before_a_store_below_that_address() {
    // push rbp; mov rbp, rsp; movsxd rcx, edi
    // movzx eax, byte [rbp+rcx-0x20]    x = buf[i]
    // mov byte [rbp-0x20], 0x41         buf[0] = 'A'
    // movzx eax, al; pop rbp; ret       return x
    // `rbp` is the entry stack pointer less 8, so the address of the load
    // is (rsp - 8 + i) - 0x20: the index is added to the frame address
    // `rsp - 8`, the constant after it. With i = 0 the store writes the
    // byte the load read, and the machine returns the byte from before
    // the store.
    let code: &[&[u8]] = &[
        PUSH_RBP,
        MOV_RBP_RSP,
        INDEX,
        &[0x0f, 0xb6, 0x44, 0x0d, 0xe0],
        &[0xc6, 0x45, 0xe0, 0x41],
        MOVZX_EAX_AL,
        POP_RBP,
        RET,
    ];
    // Plans made before bit 90 keep their text: the load is read at the
    // return, after the store.
    assert_eq!(
        statements(
            "buf[i] then buf[0]",
            code,
            profile::before_frame_index_aliases()
        ),
        [
            "*(uint64_t*)(rsp - 8) = rbp;",
            "*(uint8_t*)(rsp - 0x28) = 0x41;",
            "return *(uint8_t*)(rsp - 8 + (uint64_t)(int32_t)rdi - 0x20);",
        ]
    );
    assert_eq!(
        statements("buf[i] then buf[0]", code, profile::current()),
        [
            "*(uint64_t*)(rsp - 8) = rbp;",
            "uint64_t v1 = *(uint8_t*)(rsp - 8 + (uint64_t)(int32_t)rdi - 0x20);",
            "*(uint8_t*)(rsp - 0x28) = 0x41;",
            "return v1;",
        ]
    );
}

#[test]
fn a_frame_load_is_read_before_a_store_at_a_frame_address_plus_an_index() {
    // The reverse: x = buf[0]; buf[i] = 'A'; return x.
    // movzx eax, byte [rbp-0x20]; mov byte [rbp+rcx-0x20], 0x41
    let code: &[&[u8]] = &[
        PUSH_RBP,
        MOV_RBP_RSP,
        INDEX,
        &[0x0f, 0xb6, 0x45, 0xe0],
        &[0xc6, 0x44, 0x0d, 0xe0, 0x41],
        MOVZX_EAX_AL,
        POP_RBP,
        RET,
    ];
    assert_eq!(
        statements(
            "buf[0] then buf[i]",
            code,
            profile::before_frame_index_aliases()
        ),
        [
            "*(uint64_t*)(rsp - 8) = rbp;",
            "*(uint8_t*)(rsp - 8 + (uint64_t)(int32_t)rdi - 0x20) = 0x41;",
            "return *(uint8_t*)(rsp - 0x28);",
        ]
    );
    assert_eq!(
        statements("buf[0] then buf[i]", code, profile::current()),
        [
            "*(uint64_t*)(rsp - 8) = rbp;",
            "uint64_t v1 = *(uint8_t*)(rsp - 0x28);",
            "*(uint8_t*)(rsp - 8 + (uint64_t)(int32_t)rdi - 0x20) = 0x41;",
            "return v1;",
        ]
    );
}

#[test]
fn an_index_from_the_entry_stack_pointer_reaches_the_red_zone() {
    // A leaf function with its buffer in the red zone, no frame pointer:
    // movsxd rcx, edi; movzx eax, byte [rsp+rcx-0x20];
    // mov byte [rsp-0x20], 0x41; movzx eax, al; ret
    let code: &[&[u8]] = &[
        INDEX,
        &[0x0f, 0xb6, 0x44, 0x0c, 0xe0],
        &[0xc6, 0x44, 0x24, 0xe0, 0x41],
        MOVZX_EAX_AL,
        RET,
    ];
    assert_eq!(
        statements("red zone", code, profile::before_frame_index_aliases()),
        [
            "*(uint8_t*)(rsp - 0x20) = 0x41;",
            "return *(uint8_t*)(rsp + (uint64_t)(int32_t)rdi - 0x20);",
        ]
    );
    assert_eq!(
        statements("red zone", code, profile::current()),
        [
            "uint64_t v1 = *(uint8_t*)(rsp + (uint64_t)(int32_t)rdi - 0x20);",
            "*(uint8_t*)(rsp - 0x20) = 0x41;",
            "return v1;",
        ]
    );
}

#[test]
fn a_pointer_into_a_frame_object_indexed_downward_reaches_the_slots_below_it() {
    // p = &buf[8]; x = p[i - 2]; buf[6] = 'A'; return x.
    // lea rdx, [rbp-0x18]; movzx eax, byte [rdx+rcx-2];
    // mov byte [rbp-0x1a], 0x41
    let code: &[&[u8]] = &[
        PUSH_RBP,
        MOV_RBP_RSP,
        INDEX,
        &[0x48, 0x8d, 0x55, 0xe8],
        &[0x0f, 0xb6, 0x44, 0x0a, 0xfe],
        &[0xc6, 0x45, 0xe6, 0x41],
        MOVZX_EAX_AL,
        POP_RBP,
        RET,
    ];
    let old = statements(
        "interior pointer",
        code,
        profile::before_frame_index_aliases(),
    );
    assert_eq!(
        old,
        [
            "*(uint8_t*)(rsp - 0x22) = 0x41;",
            "return *(uint8_t*)(rsp - 0x20 + (uint64_t)(int32_t)rdi - 2);",
        ]
    );
    let new = statements("interior pointer", code, profile::current());
    assert_eq!(
        new,
        [
            "uint64_t v1 = *(uint8_t*)(rsp - 0x20 + (uint64_t)(int32_t)rdi - 2);",
            "*(uint8_t*)(rsp - 0x22) = 0x41;",
            "return v1;",
        ]
    );
    // An index with no constant after it may be negative as well: a
    // pointer to the end of an array is indexed from -n up to 0.
    // lea rdx, [rbp-0x18]; movzx eax, byte [rdx+rcx];
    // mov byte [rbp-0x1a], 0x41
    let code: &[&[u8]] = &[
        PUSH_RBP,
        MOV_RBP_RSP,
        INDEX,
        &[0x48, 0x8d, 0x55, 0xe8],
        &[0x0f, 0xb6, 0x04, 0x0a],
        &[0xc6, 0x45, 0xe6, 0x41],
        MOVZX_EAX_AL,
        POP_RBP,
        RET,
    ];
    let old = statements("end pointer", code, profile::before_frame_index_aliases());
    assert!(
        old.iter()
            .any(|line| line.starts_with("return *(uint8_t*)")),
        "{old:?}"
    );
    let new = statements("end pointer", code, profile::current());
    assert_eq!(
        new.last().map(String::as_str),
        Some("return v1;"),
        "{new:?}"
    );
    assert!(new[0].starts_with("uint64_t v1 = *(uint8_t*)"), "{new:?}");
}

#[test]
fn an_indexed_frame_address_that_leaves_the_function_leaves_no_slot_private() {
    // p = &buf[i], stored to a global and read back through it:
    // lea rdx, [rbp+rcx-0x20]; mov [rip+0x2000], rdx; mov rsi, [rip+0x2000]
    // movzx eax, byte [rsi]; mov byte [rbp-0x20], 0x41; movzx eax, al
    // With i = 0 the pointer read back is the address the store writes.
    let code: &[&[u8]] = &[
        PUSH_RBP,
        MOV_RBP_RSP,
        INDEX,
        &[0x48, 0x8d, 0x54, 0x0d, 0xe0],
        &[0x48, 0x89, 0x15, 0x00, 0x20, 0x00, 0x00],
        &[0x48, 0x8b, 0x35, 0xf9, 0x1f, 0x00, 0x00],
        &[0x0f, 0xb6, 0x06],
        &[0xc6, 0x45, 0xe0, 0x41],
        MOVZX_EAX_AL,
        POP_RBP,
        RET,
    ];
    let old = statements(
        "stored pointer",
        code,
        profile::before_frame_index_aliases(),
    );
    let store = |lines: &[String]| {
        lines
            .iter()
            .position(|line| line == "*(uint8_t*)(rsp - 0x28) = 0x41;")
            .expect("the store")
    };
    // Before bit 90 the load through the pointer was read at the return.
    assert_eq!(store(&old) + 2, old.len(), "{old:?}");
    assert!(
        old[store(&old) + 1].starts_with("return *(uint8_t*)"),
        "{old:?}"
    );
    let new = statements("stored pointer", code, profile::current());
    assert_eq!(store(&new) + 2, new.len(), "{new:?}");
    assert!(
        new[store(&new) - 1].starts_with("uint64_t v")
            && new[store(&new) - 1].contains("= *(uint8_t*)"),
        "{new:?}"
    );
    assert!(new[store(&new) + 1].starts_with("return v"), "{new:?}");
}

#[test]
fn frame_slots_at_constant_offsets_still_fold_past_each_other_and_other_pointers() {
    // No index anywhere: the folds of the earlier profiles stay.
    // push rbp; mov rbp, rsp; mov rax, [rdi+8]; mov qword [rbp-0x10], 1;
    // pop rbp; ret
    let code: &[&[u8]] = &[
        PUSH_RBP,
        MOV_RBP_RSP,
        &[0x48, 0x8b, 0x47, 0x08],
        &[0x48, 0xc7, 0x45, 0xf0, 0x01, 0x00, 0x00, 0x00],
        POP_RBP,
        RET,
    ];
    let old = statements("no index", code, profile::before_frame_index_aliases());
    assert_eq!(
        old.last().map(String::as_str),
        Some("return *(uint64_t*)(rdi + 8);")
    );
    assert_eq!(
        statements("no index", code, profile::before_source_forms()),
        old
    );
}
