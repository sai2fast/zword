//! Tests of a jump through a register in a function no instruction of
//! which reads or writes memory, from the instruction bytes of compiled
//! functions: clang's `int dispatch(cb f, int x) { return f ? f(x) : -1; }`
//! for AArch64 and x86-64, and the parts of it.

use super::tail_paths_tests::{Code, graph_of};
use crate::analysis::FunctionGraph;
use crate::decompile::DecompilationStatus;
use crate::decompile::calls::NoCallees;
use crate::decompile::hir::{Target, Terminator};
use crate::decompile::pipeline::{self, Context};
use crate::decompile::profile;

fn run(graph: &FunctionGraph, profile: &'static profile::SemanticProfile) -> pipeline::Output {
    pipeline::run_with(graph, &Context::for_profile(profile), &NoCallees)
}

/// How many indirect tail calls the stored function has.
fn tail_calls(output: &pipeline::Output) -> usize {
    let function = output.ssa.hir().expect("a native profile keeps its HIR");
    function
        .blocks
        .iter()
        .filter(|block| {
            matches!(&block.term, Terminator::TailCall { site, .. }
                if matches!(site.target, Target::Indirect { .. }))
        })
        .count()
}

/// The jump was an indirect jump of a partial function before bit 101 and
/// is a tail call of a complete one under it. Returns the text under it.
fn now_a_tail_call(name: &str, graph: &FunctionGraph) -> String {
    let old = run(graph, profile::before_mixed_tail_jumps());
    assert!(!old.profile.has_mixed_tail_jumps());
    let old_text = old.decompilation.text();
    assert_eq!(tail_calls(&old), 0, "{name}: {old_text}");
    assert!(old_text.contains("__jump_indirect("), "{name}: {old_text}");
    assert_eq!(
        old.decompilation.status,
        DecompilationStatus::Partial,
        "{name}"
    );
    let new = run(graph, profile::current());
    assert!(new.profile.has_mixed_tail_jumps());
    let text = new.decompilation.text();
    println!("{name}\n{old_text}----\n{text}");
    assert_eq!(tail_calls(&new), 1, "{name}: {text}");
    assert!(!text.contains("__jump_indirect"), "{name}: {text}");
    assert_eq!(text.matches("/* tail call */").count(), 1, "{name}: {text}");
    assert_eq!(
        new.decompilation.status,
        DecompilationStatus::Complete,
        "{name}: {text}"
    );
    text
}

/// The jump stays an indirect jump and the function partial, under the
/// bit as before it.
fn stays_a_jump(name: &str, graph: &FunctionGraph) {
    for profile in [profile::before_mixed_tail_jumps(), profile::current()] {
        let output = run(graph, profile);
        let text = output.decompilation.text();
        assert_eq!(tail_calls(&output), 0, "{name}: {text}");
        assert!(text.contains("__jump_indirect("), "{name}: {text}");
        assert_eq!(
            output.decompilation.status,
            DecompilationStatus::Partial,
            "{name}: {text}"
        );
    }
}

/// The tail call of `mov x2, x0; mov w0, w1; br x2`: `f(x)` in the source.
/// X2 holds the target and is no argument; X1 in front of it was not
/// touched, so it is marked.
const A64_CALL: &str = "return (((uint64_t (*)())x0)((uint32_t)x1, /*?*/ x1) \
                        /* arguments inferred */); /* tail call */";
/// The tail call of `mov rax, rdi; mov edi, esi; jmp rax`.
const X64_CALL: &str =
    "return (((uint64_t (*)())rdi)(rsi) /* arguments inferred */); /* tail call */";

/// `mov x2, x0`, `mov w0, w1` and `br x2`.
const MOV_X2_X0: &str = "e20300aa";
const MOV_W0_W1: &str = "e003012a";
const BR_X2: &str = "40001fd6";

/// `cbz x0, L; <body>; br x2; L: mov w0, #-1; ret`. With `mov x2, x0;
/// mov w0, w1` as the body this is the whole of clang's `dispatch`.
fn dispatch_a64(format: &str, body: &[&'static str]) -> FunctionGraph {
    let mut jump: Vec<Code<'static>> = body
        .iter()
        .map(|&bytes| -> Code<'static> { (bytes, "next", &[]) })
        .collect();
    jump.push((BR_X2, "indirect_branch", &[]));
    let last = 0x102f8 + 4 * jump.len() as u64;
    // `cbz x0, last`.
    let offset = (last - 0x102f4) / 4;
    let cbz = 0xb400_0000u32 | ((offset as u32) << 5);
    let cbz: &'static str = Box::leak(
        cbz.to_le_bytes()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
            .into_boxed_str(),
    );
    let targets: &'static [u64] = Box::leak(Box::new([last, 0x102f8]));
    graph_of(
        format,
        "aarch64",
        &[
            (0x102f4, &[(cbz, "conditional_branch", targets)]),
            (0x102f8, &jump),
            (
                last,
                &[
                    ("00008012", "next", &[]),   // mov w0, #-1
                    ("c0035fd6", "return", &[]), // ret
                ],
            ),
        ],
    )
}

/// A function of one block: `body`, then `br x2`.
fn lone_a64(body: &[&'static str]) -> FunctionGraph {
    let mut code: Vec<Code<'static>> = body
        .iter()
        .map(|&bytes| -> Code<'static> { (bytes, "next", &[]) })
        .collect();
    code.push((BR_X2, "indirect_branch", &[]));
    graph_of("elf", "aarch64", &[(0x102f4, &code)])
}

/// A function of one block of x86-64 code: `body`, then `jmp rax`.
fn lone_x64(body: &[&'static str]) -> FunctionGraph {
    let mut code: Vec<Code<'static>> = body
        .iter()
        .map(|&bytes| -> Code<'static> { (bytes, "next", &[]) })
        .collect();
    code.push(("ffe0", "indirect_branch", &[]));
    graph_of("elf", "x86_64", &[(0x1005, &code)])
}

#[test]
fn a_jump_through_an_argument_register_beside_a_return_is_a_tail_call() {
    for format in ["elf", "macho"] {
        let text = now_a_tail_call(format, &dispatch_a64(format, &[MOV_X2_X0, MOV_W0_W1]));
        // The second parameter is in the signature: the call passes W1 on,
        // in X0.
        assert!(text.contains("(uint64_t x0, uint64_t x1) {"), "{text}");
        assert!(text.contains("if (x0 == 0) return 0xffffffff;"), "{text}");
        assert!(text.contains(A64_CALL), "{format}: {text}");
    }
}

#[test]
fn a_lone_jump_through_an_argument_register_is_a_tail_call() {
    // `mov x2, x0; mov w0, w1; br x2`.
    let text = now_a_tail_call("aarch64", &lone_a64(&[MOV_X2_X0, MOV_W0_W1]));
    assert!(text.contains(A64_CALL), "{text}");
    // `br x2` alone writes no register: a thunk through the caller's X2.
    // The two registers before it may be arguments it hands on, and are
    // marked; the note says that nothing changes on the way.
    let graph = lone_a64(&[]);
    let old = run(&graph, profile::before_mixed_tail_jumps());
    assert!(old.decompilation.text().contains("__jump_indirect(x2);"));
    assert_eq!(old.decompilation.status, DecompilationStatus::Partial);
    let new = run(&graph, profile::current());
    let text = new.decompilation.text();
    assert!(
        text.contains(
            "return (((uint64_t (*)())x2)(/*?*/ x0, /*?*/ x1) /* arguments inferred */); \
             /* tail call: thunk; every register, floating-point included, passes through \
             unchanged */"
        ),
        "{text}"
    );
    assert!(
        text.contains("(uint64_t x0, uint64_t x1, uint64_t x2) {"),
        "{text}"
    );
    assert_eq!(new.decompilation.status, DecompilationStatus::Complete);
    // `br x0` alone: no register stands before the pointer, and nothing says
    // whether one behind it is an argument.
    let graph = graph_of(
        "elf",
        "aarch64",
        &[(0x102f4, &[("00001fd6", "indirect_branch", &[])])],
    );
    let new = run(&graph, profile::current());
    let text = new.decompilation.text();
    assert!(
        text.contains(
            "return (((uint64_t (*)())x0)(/* unknown arguments */)); /* tail call: thunk; \
             every register, floating-point included, passes through unchanged */"
        ),
        "{text}"
    );
    assert_eq!(new.decompilation.status, DecompilationStatus::Complete);
    // `mov rax, rdi; mov edi, esi; jmp rax`.
    let text = now_a_tail_call("x86_64", &lone_x64(&["4889f8", "89f7"]));
    assert!(text.contains(X64_CALL), "{text}");
}

/// `test rdi, rdi; je L; mov rax, rdi; mov edi, esi; jmp rax; L: mov eax,
/// -1; ret`: clang's `dispatch` for x86-64.
fn dispatch_x64() -> FunctionGraph {
    graph_of(
        "elf",
        "x86_64",
        &[
            (
                0x1000,
                &[
                    ("4885ff", "next", &[]),
                    ("7407", "conditional_branch", &[0x100c, 0x1005]),
                ],
            ),
            (
                0x1005,
                &[
                    ("4889f8", "next", &[]),
                    ("89f7", "next", &[]),
                    ("ffe0", "indirect_branch", &[]),
                ],
            ),
            (
                0x100c,
                &[("b8ffffffff", "next", &[]), ("c3", "return", &[])],
            ),
        ],
    )
}

#[test]
fn the_x86_64_function_has_the_same_gap() {
    let text = now_a_tail_call("x86_64 dispatch", &dispatch_x64());
    assert!(text.contains("(uint64_t rdi, uint32_t rsi) {"), "{text}");
    assert!(text.contains("if (rdi == 0) return 0xffffffff;"), "{text}");
    assert!(text.contains(X64_CALL), "{text}");
}

#[test]
fn a_register_jump_that_keeps_no_return_state_stays_a_jump() {
    for (name, body) in [
        // `mov x30, x4`: the target returns to X4, not to the caller.
        ("link", ["fe0304aa", MOV_X2_X0, MOV_W0_W1]),
        // `adr x30, .`: the target returns into the function.
        ("link constant", ["1e000010", MOV_X2_X0, MOV_W0_W1]),
        // `mov x19, x1`: X19, which AAPCS64 preserves, is not restored.
        ("x19", ["f30301aa", MOV_X2_X0, MOV_W0_W1]),
        // `fmov d8, x1`: so is the low half of V8.
        ("d8", ["2800679e", MOV_X2_X0, MOV_W0_W1]),
        // `sub sp, sp, #0x10`: the stack pointer is not as at entry.
        ("frame", ["ff4300d1", MOV_X2_X0, MOV_W0_W1]),
        // `add x2, x2, x1, lsl #3`: the target is computed by scaling an
        // index.
        ("scaled", [MOV_X2_X0, "420c018b", MOV_W0_W1]),
        // `ldr x2, [x2, x1, lsl #3]`: the target is read from a table row.
        ("table", [MOV_X2_X0, "427861f8", MOV_W0_W1]),
    ] {
        for format in ["elf", "macho"] {
            stays_a_jump(name, &dispatch_a64(format, &body));
        }
        stays_a_jump(name, &lone_a64(&body));
    }
    // `mov rbx, rdi; mov rax, rdi; jmp rax`: RBX is not restored.
    stays_a_jump("rbx", &lone_x64(&["4889fb", "4889f8"]));
    // `lea rax, [rdi + rsi*8]; jmp rax`: a scaled index.
    stays_a_jump("x86_64 scaled", &lone_x64(&["488d04f7"]));
}

#[test]
fn a_scratch_register_changed_before_the_jump_is_still_a_tail_call() {
    // `mov x9, x1`: X9 is a scratch register.
    now_a_tail_call(
        "x9",
        &dispatch_a64("elf", &["e90301aa", MOV_X2_X0, MOV_W0_W1]),
    );
    // `add x2, x2, x1`: a target computed without scaling an index is
    // accepted, as in a function that reads memory.
    now_a_tail_call(
        "unscaled",
        &dispatch_a64("elf", &[MOV_X2_X0, "4200018b", MOV_W0_W1]),
    );
}

/// The lone jump was a tail call of a complete function before bit 101
/// and is an indirect jump of a partial one under it.
fn no_longer_a_tail_call(name: &str, graph: &FunctionGraph) {
    let old = run(graph, profile::before_mixed_tail_jumps());
    let old_text = old.decompilation.text();
    assert_eq!(tail_calls(&old), 1, "{name}: {old_text}");
    assert_eq!(
        old.decompilation.status,
        DecompilationStatus::Complete,
        "{name}: {old_text}"
    );
    let new = run(graph, profile::current());
    let text = new.decompilation.text();
    assert_eq!(tail_calls(&new), 0, "{name}: {text}");
    assert!(text.contains("__jump_indirect("), "{name}: {text}");
    assert_eq!(
        new.decompilation.status,
        DecompilationStatus::Partial,
        "{name}: {text}"
    );
}

/// `br x9` and `br x16`.
const BR_X9: &str = "20011fd6";
const BR_X16: &str = "00021fd6";

/// A function of one block: `body`, then `jump`.
fn lone(architecture: &str, body: &[&'static str], jump: &'static str) -> FunctionGraph {
    let mut code: Vec<Code<'static>> = body
        .iter()
        .map(|&bytes| -> Code<'static> { (bytes, "next", &[]) })
        .collect();
    code.push((jump, "indirect_branch", &[]));
    graph_of("elf", architecture, &[(0x102f4, &code)])
}

#[test]
fn a_jump_through_what_a_register_outside_the_parameters_held_stays_a_jump() {
    // In a function that names no memory: a jump under the bit as before.
    // `mov rsi, rdx; jmp rax` (python3.12 0x44a289): RAX as it arrived.
    stays_a_jump("rax", &lone("x86_64", &["4889d6"], "ffe0"));
    // `mov r11, r10; jmp r11`: R10 as it arrived, through a copy.
    stays_a_jump("r10", &lone("x86_64", &["4d89d3"], "41ffe3"));
    // `mov w0, w1; br x9` and `mov w0, w1; br x16`: a scratch register and
    // a veneer register no instruction loaded.
    stays_a_jump("x9", &lone("aarch64", &[MOV_W0_W1], BR_X9));
    stays_a_jump("x16", &lone("aarch64", &[MOV_W0_W1], BR_X16));
    // In a function that reads memory, where such a jump was a tail call
    // of a complete function before the bit.
    // `mov rsi, [rdx]; jmp rax`.
    no_longer_a_tail_call("rax, memory", &lone("x86_64", &["488b32"], "ffe0"));
    // `ldr x0, [x0]; br x9` and `ldr x0, [x0]; br x16`.
    no_longer_a_tail_call("x9, memory", &lone("aarch64", &["000040f9"], BR_X9));
    no_longer_a_tail_call("x16, memory", &lone("aarch64", &["000040f9"], BR_X16));
}

#[test]
fn a_jump_through_an_argument_register_or_a_loaded_pointer_is_still_a_tail_call() {
    for profile in [profile::before_mixed_tail_jumps(), profile::current()] {
        for (name, graph) in [
            // `mov rsi, [rdx]; mov rax, rdi; jmp rax`: the first argument.
            ("rdi", lone("x86_64", &["488b32", "4889f8"], "ffe0")),
            // `mov rax, [rdi + 8]; jmp rax`: RAX loaded by the function.
            ("loaded rax", lone("x86_64", &["488b4708"], "ffe0")),
            // `ldr x0, [x0]; br x2`: the third argument.
            ("x2", lone("aarch64", &["000040f9"], BR_X2)),
            // `ldr x16, [x0, #8]; br x16`: X16 loaded by the function.
            ("loaded x16", lone("aarch64", &["100440f9"], BR_X16)),
            // `ldr x9, [x0, #8]; br x9`.
            ("loaded x9", lone("aarch64", &["090440f9"], BR_X9)),
        ] {
            let output = run(&graph, profile);
            let text = output.decompilation.text();
            assert_eq!(tail_calls(&output), 1, "{name}: {text}");
            assert_eq!(
                output.decompilation.status,
                DecompilationStatus::Complete,
                "{name}: {text}"
            );
        }
    }
}

/// `mov eax, <target>; test rax, rax; je L; mov edi, 1; jmp rax; L: ret`.
fn guarded_constant_jump(mov_eax: &'static str) -> FunctionGraph {
    graph_of(
        "elf",
        "x86_64",
        &[
            (
                0x1000,
                &[
                    (mov_eax, "next", &[]),
                    ("4885c0", "next", &[]),
                    ("7407", "conditional_branch", &[0x1011, 0x100a]),
                ],
            ),
            (
                0x100a,
                &[
                    ("bf01000000", "next", &[]),
                    ("ffe0", "indirect_branch", &[]),
                ],
            ),
            (0x1011, &[("c3", "return", &[])]),
        ],
    )
}

#[test]
fn a_jump_that_cannot_run_leaves_the_function_complete() {
    // `mov eax, 0`: the branch tests a constant and always skips the jump.
    let graph = guarded_constant_jump("b800000000");
    let old = run(&graph, profile::before_mixed_tail_jumps());
    let old_text = old.decompilation.text();
    // Before the bit the removed jump kept its unresolved continuation.
    assert_eq!(old.decompilation.status, DecompilationStatus::Partial);
    let new = run(&graph, profile::current());
    let text = new.decompilation.text();
    println!("{old_text}----\n{text}");
    // The same text: no jump and no call through address 0.
    assert_eq!(text, old_text);
    assert_eq!(tail_calls(&new), 0, "{text}");
    assert!(!text.contains("tail call"), "{text}");
    assert!(!text.contains("__jump_indirect"), "{text}");
    assert_eq!(new.decompilation.status, DecompilationStatus::Complete);
    let function = new.ssa.hir().unwrap();
    assert!(function.issues.is_empty(), "{:?}", function.issues);
}

#[test]
fn a_jump_to_a_constant_is_no_call_through_a_register() {
    for (name, graph) in [
        // `mov eax, 0x401000; jmp rax`.
        ("lone", lone("x86_64", &["b800104000"], "ffe0")),
        // `mov eax, 0x401000; test rax, rax; je L; mov edi, 1; jmp rax`:
        // the branch is never taken, and the jump runs.
        ("guarded", guarded_constant_jump("b800104000")),
        // `mov w2, #0x1000; mov w0, w1; br x2`.
        ("aarch64", lone("aarch64", &["02008252", MOV_W0_W1], BR_X2)),
    ] {
        for profile in [profile::before_mixed_tail_jumps(), profile::current()] {
            let output = run(&graph, profile);
            let text = output.decompilation.text();
            println!("{name}\n{text}");
            assert_eq!(tail_calls(&output), 0, "{name}: {text}");
            assert!(!text.contains("tail call"), "{name}: {text}");
            assert!(text.contains("__jump_indirect(0x"), "{name}: {text}");
            assert_eq!(
                output.decompilation.status,
                DecompilationStatus::Partial,
                "{name}: {text}"
            );
        }
    }
}

struct Starts(&'static [(u64, &'static str)]);

impl crate::decompile::calls::CalleeSource for Starts {
    fn name(&self, address: u64) -> Option<String> {
        self.0
            .iter()
            .find(|(start, _)| *start == address)
            .map(|(_, name)| (*name).to_owned())
    }
}

fn run_named(
    graph: &FunctionGraph,
    profile: &'static profile::SemanticProfile,
    starts: &'static [(u64, &'static str)],
) -> pipeline::Output {
    pipeline::run_with(graph, &Context::for_profile(profile), &Starts(starts))
}

/// How many direct tail calls the stored function has.
fn direct_tail_calls(output: &pipeline::Output) -> usize {
    let function = output.ssa.hir().expect("a native profile keeps its HIR");
    function
        .blocks
        .iter()
        .filter(|block| {
            matches!(&block.term, Terminator::TailCall { site, .. }
                if matches!(site.target, Target::Direct { .. }))
        })
        .count()
}

#[test]
fn a_register_jump_to_a_declared_start_is_a_direct_tail_call() {
    // `mov eax, 0x401000; jmp rax`; `mov edi, esi; mov eax, 0x401000; jmp
    // rax`; `adrp x16, 0x10000; add x16, x16, #0x700; mov w0, w1; br x16`
    // (the exits of Go's `runtime.reflectcall` have this form with X27).
    for (name, graph, target, call) in [
        (
            "x86_64",
            lone("x86_64", &["b800104000"], "ffe0"),
            0x401000,
            "return callee(",
        ),
        (
            "x86_64 argument",
            lone("x86_64", &["89f7", "b800104000"], "ffe0"),
            0x401000,
            "return callee(rsi",
        ),
        (
            "aarch64",
            lone("aarch64", &["10000090", "10021c91", MOV_W0_W1], BR_X16),
            0x10700,
            "return callee(",
        ),
    ] {
        let starts: &'static [(u64, &'static str)] = Box::leak(Box::new([(target, "callee")]));
        // Before the bit: an indirect jump, or a call through the bare
        // address; never the named callee.
        let old = run_named(&graph, profile::before_mixed_tail_jumps(), starts);
        let old_text = old.decompilation.text();
        assert_eq!(direct_tail_calls(&old), 0, "{name}: {old_text}");
        assert!(!old_text.contains("callee("), "{name}: {old_text}");
        let new = run_named(&graph, profile::current(), starts);
        let text = new.decompilation.text();
        println!("{name}\n{old_text}----\n{text}");
        assert_eq!(direct_tail_calls(&new), 1, "{name}: {text}");
        assert_eq!(tail_calls(&new), 0, "{name}: {text}");
        assert!(text.contains(call), "{name}: {text}");
        assert!(text.contains("/* tail call */"), "{name}: {text}");
        assert!(!text.contains("__jump_"), "{name}: {text}");
        assert_eq!(
            new.decompilation.status,
            DecompilationStatus::Complete,
            "{name}: {text}"
        );
        // The same code with no start declared at the constant stays the
        // jump.
        let bare = run(&graph, profile::current());
        let bare_text = bare.decompilation.text();
        assert_eq!(
            direct_tail_calls(&bare) + tail_calls(&bare),
            0,
            "{bare_text}"
        );
        assert!(
            bare_text.contains("__jump_indirect(0x"),
            "{name}: {bare_text}"
        );
        assert_eq!(bare.decompilation.status, DecompilationStatus::Partial);
    }
}

#[test]
fn a_register_jump_to_a_declared_start_not_in_tail_position_stays_a_jump() {
    let starts: &'static [(u64, &'static str)] = &[(0x401000, "callee"), (0x10700, "callee")];
    for (name, graph) in [
        // `mov rbx, rdi; mov eax, 0x401000; jmp rax`: RBX is not restored.
        ("rbx", lone("x86_64", &["4889fb", "b800104000"], "ffe0")),
        // `push rax; mov eax, 0x401000; jmp rax`: the stack pointer is not
        // as at entry.
        ("frame", lone("x86_64", &["50", "b800104000"], "ffe0")),
        // `mov x30, x4; adrp x16; add x16; br x16`: another return address.
        (
            "link",
            lone("aarch64", &["fe0304aa", "10000090", "10021c91"], BR_X16),
        ),
        // `mov x19, x1; adrp x16; add x16; br x16`.
        (
            "x19",
            lone("aarch64", &["f30301aa", "10000090", "10021c91"], BR_X16),
        ),
        // `adrp x27; add x27; br x27` in a function without a frame: X27,
        // which AAPCS64 preserves, holds the target.
        (
            "x27",
            lone("aarch64", &["1b000090", "7b031c91"], "60031fd6"),
        ),
    ] {
        let output = run_named(&graph, profile::current(), starts);
        let text = output.decompilation.text();
        assert_eq!(
            direct_tail_calls(&output) + tail_calls(&output),
            0,
            "{name}: {text}"
        );
        assert!(text.contains("__jump_indirect(0x"), "{name}: {text}");
        assert!(!text.contains("callee("), "{name}: {text}");
        assert_eq!(
            output.decompilation.status,
            DecompilationStatus::Partial,
            "{name}: {text}"
        );
    }
    // A constant that is an instruction of the function itself: `mov eax,
    // 0x102f4; jmp rax` jumps to the function's own entry.
    let own: &'static [(u64, &'static str)] = &[(0x102f4, "self")];
    let graph = lone("x86_64", &["b8f4020100"], "ffe0");
    let output = run_named(&graph, profile::current(), own);
    let text = output.decompilation.text();
    assert_eq!(
        direct_tail_calls(&output) + tail_calls(&output),
        0,
        "{text}"
    );
    assert_eq!(output.decompilation.status, DecompilationStatus::Partial);
}

#[test]
fn an_unmodeled_instruction_before_a_memory_less_jump_leaves_the_jump() {
    // `pcmpeqd xmm0, xmm0` and `crc32 eax, esi`, which the lifter does not
    // model, then `mov rax, rdi; jmp rax`. The function names no memory,
    // and what the unmodeled instruction did to it is not known: the jump
    // is not given the entry memory.
    for (name, bytes) in [("pcmpeqd", "660f76c0"), ("crc32", "f20f38f1c6")] {
        let graph = lone("x86_64", &[bytes, "4889f8"], "ffe0");
        for profile in [profile::before_mixed_tail_jumps(), profile::current()] {
            let output = run(&graph, profile);
            let text = output.decompilation.text();
            assert!(
                text.contains("__opaque(\"instruction semantics are not implemented\");"),
                "{name}: {text}"
            );
            assert_eq!(tail_calls(&output), 0, "{name}: {text}");
            assert!(text.contains("__jump_indirect(rdi);"), "{name}: {text}");
            assert_eq!(
                output.decompilation.status,
                DecompilationStatus::Partial,
                "{name}: {text}"
            );
        }
    }
}

/// x86-64: two paths that load `rax` and meet at `jmp rax`. The first load has
/// four bytes.
fn joined_x64(first: &str, second: &str) -> FunctionGraph {
    let second_size = second.len() / 2;
    let jump = 0x100a + second_size as u64;
    let past_second = format!("eb{second_size:02x}");
    graph_of(
        "elf",
        "x86_64",
        &[
            (
                0x1000,
                &[
                    ("85d2", "next", &[]), // test edx, edx
                    ("7406", "conditional_branch", &[0x100a, 0x1004]),
                ],
            ),
            (
                0x1004,
                &[(first, "next", &[]), (&past_second, "branch", &[jump])],
            ),
            (0x100a, &[(second, "next", &[])]),
            (jump, &[("ffe0", "indirect_branch", &[])]), // jmp rax
        ],
    )
}

/// x86-64: a pointer read from an indexed object, and the pointers of two
/// paths that meet at one jump, as rustc and LLVM merge the tail calls of a
/// `match` through a method table.
#[test]
fn a_jump_through_a_pointer_of_an_indexed_or_joined_object_is_a_tail_call() {
    let indexed = graph_of(
        "elf",
        "x86_64",
        &[(
            0x1000,
            &[
                ("488b44f710", "next", &[]),      // mov rax, [rdi + rsi*8 + 0x10]
                ("ffe0", "indirect_branch", &[]), // jmp rax
            ],
        )],
    );
    now_a_tail_call("indexed", &indexed);
    // mov rax, [rdi + 8]; mov rax, [rsi + rdx*8 + 0x18]
    let joined = joined_x64("488b4708", "488b44d618");
    // One jump, which the text shows on each path.
    let old = run(&joined, profile::before_mixed_tail_jumps());
    let old_text = old.decompilation.text();
    assert_eq!(tail_calls(&old), 0, "{old_text}");
    assert!(old_text.contains("__jump_indirect("), "{old_text}");
    let new = run(&joined, profile::current());
    let text = new.decompilation.text();
    assert_eq!(tail_calls(&new), 1, "{text}");
    assert_eq!(text.matches("/* tail call */").count(), 2, "{text}");
    assert!(!text.contains("__jump_indirect"), "{text}");
    assert_eq!(new.decompilation.status, DecompilationStatus::Complete);
}

/// x86-64: a row of a table at a fixed address stays a jump, also when a
/// register is added to the table's address, and also where the row joins a
/// pointer read from an object.
#[test]
fn a_jump_through_a_row_of_a_fixed_table_stays_a_jump() {
    for (name, load) in [
        ("scaled", "488b04fd00204000"),  // mov rax, [rdi*8 + 0x402000]
        ("indexed", "488b84f700204000"), // mov rax, [rdi + rsi*8 + 0x402000]
    ] {
        let lone = graph_of(
            "elf",
            "x86_64",
            &[(
                0x1000,
                &[(load, "next", &[]), ("ffe0", "indirect_branch", &[])],
            )],
        );
        stays_a_jump(name, &lone);
        let joined = joined_x64("488b4608", load); // mov rax, [rsi + 8]
        let output = run(&joined, profile::current());
        let text = output.decompilation.text();
        println!("{name}\n{text}");
        assert!(text.contains("__jump_indirect("), "{name}: {text}");
        assert_eq!(output.decompilation.status, DecompilationStatus::Partial);
    }
}

/// x86-64: the tables of a small position-independent program lie at
/// addresses as low as the offset of a field. A row of one stays a jump where
/// some path has nothing but the table's address to add the index to; an
/// offset added to a pointer stays a field.
#[test]
fn a_row_of_a_table_at_a_low_address_stays_a_jump() {
    // test edx, edx; je; `one`; jmp; `other`; then `tail` and jmp rax.
    let chosen = |one: &[&'static str], other: &'static str, tail: &[&'static str]| {
        let next = |bytes: &'static str| -> Code<'static> { (bytes, "next", &[]) };
        let length = |code: &[&str]| code.iter().map(|bytes| bytes.len() as u64 / 2).sum::<u64>();
        assert_eq!((length(one), length(&[other])), (7, 7));
        let mut last: Vec<Code<'static>> = tail.iter().map(|&bytes| next(bytes)).collect();
        last.push(("ffe0", "indirect_branch", &[]));
        let mut first: Vec<Code<'static>> = one.iter().map(|&bytes| next(bytes)).collect();
        first.push(("eb07", "branch", &[0x1014]));
        graph_of(
            "elf",
            "x86_64",
            &[
                (
                    0x1000,
                    &[
                        ("85d2", "next", &[]),
                        ("7409", "conditional_branch", &[0x100d, 0x1004]),
                    ],
                ),
                (0x1004, &first),
                (0x100d, &[next(other)]),
                (0x1014, &last),
            ],
        )
    };
    let row = "488b04f0"; // mov rax, [rax + rsi*8]
    let table = "488d05452d0000"; // lea rax, [rip + 0x2d45], 0x3d50 at 0x1004
    let second = "488d055c2d0000"; // lea rax, [rip + 0x2d5c], 0x3d70 at 0x100d
    let null = "48c7c000000000"; // mov rax, 0
    let low = "48c7c008000000"; // mov rax, 8
    let object = "488b8708010000"; // mov rax, [rdi + 0x108]
    let field = "488b4018"; // mov rax, [rax + 0x18]
    for (name, graph) in [
        ("two tables", chosen(&[table], second, &[row])),
        ("table or object", chosen(&[table], object, &[row])),
        // mov edx, esi; mov rax, [rax + rdx]: the index is scaled already.
        (
            "byte index",
            chosen(&[table], second, &["89f2", "488b0410"]),
        ),
    ] {
        stays_a_jump(name, &graph);
    }
    for (name, graph) in [
        ("two objects", chosen(&["488b8700010000"], object, &[row])),
        ("null or object", chosen(&[null], object, &[field])),
        // mov rax, [rdi + rax]
        (
            "field by path",
            chosen(&[low], "48c7c010000000", &["488b0407"]),
        ),
    ] {
        let output = run(&graph, profile::current());
        let text = output.decompilation.text();
        assert!(text.contains("/* tail call */"), "{name}: {text}");
        assert!(!text.contains("__jump_indirect("), "{name}: {text}");
    }
    // cmp edx, 1; cmove rax, rcx after both addresses; and the frame torn
    // down in front of a row.
    let straight = |body: &[&'static str]| {
        let mut code: Vec<Code<'static>> = body
            .iter()
            .map(|&bytes| -> Code<'static> { (bytes, "next", &[]) })
            .collect();
        code.push(("ffe0", "indirect_branch", &[]));
        graph_of("elf", "x86_64", &[(0x1000, &code)])
    };
    stays_a_jump(
        "selected",
        &straight(&[
            table,
            "488d0d5c2d0000", // lea rcx, [rip + 0x2d5c]
            "83fa01",
            "480f44c1",
            row,
        ]),
    );
    stays_a_jump(
        "teardown",
        &straight(&["4883ec08", "488b04fd503d0000", "4883c408"]),
    );
    stays_a_jump(
        "teardown, selected",
        &straight(&[
            "4883ec08",
            table,
            "488d0d5c2d0000",
            "83fa01",
            "480f44c1",
            row,
            "4883c408",
        ]),
    );
    // The object of a tagged pointer: and rax, -8.
    let tagged = straight(&["4883ec08", "4889f8", "4883e0f8", field, "4883c408"]);
    let output = run(&tagged, profile::current());
    let text = output.decompilation.text();
    assert!(text.contains("/* tail call */"), "tagged: {text}");
}

/// x86-64: what the outputs of 0.2.7 make a tail call is an unresolved jump
/// under the profiles before them, also when the graph carries the warning they
/// read.
#[test]
fn the_tail_calls_through_pointers_are_jumps_under_earlier_profiles() {
    let lone = |body: &[&'static str]| {
        let mut code: Vec<Code<'static>> = body
            .iter()
            .map(|&bytes| -> Code<'static> { (bytes, "next", &[]) })
            .collect();
        code.push(("ffe0", "indirect_branch", &[])); // jmp rax
        graph_of("elf", "x86_64", &[(0x1000, &code)])
    };
    let indexed = lone(&["488b44f710"]); // mov rax, [rdi + rsi*8 + 0x10]
    let fixed = lone(&["488d0500001000"]); // lea rax, [rip + 0x100000]
    let mut teardown = lone(&[
        "4883ec08",         // sub rsp, 8
        "488b04fd00204000", // mov rax, [rdi*8 + 0x402000]
        "4883c408",         // add rsp, 8
    ]);
    teardown
        .warnings
        .push(crate::stored_code::NO_STORED_CASE_WARNING_PREFIX.to_owned());
    for (name, graph) in [
        ("indexed", &indexed),
        ("fixed", &fixed),
        ("teardown", &teardown),
    ] {
        let jumps = |profile| {
            let output = run(graph, profile);
            let text = output.decompilation.text();
            assert!(!text.is_empty(), "{name}");
            (
                text.contains("__jump_indirect("),
                text.contains("/* tail call */"),
            )
        };
        let before = profile::before_outputs_027();
        assert!(before.has_mixed_tail_jumps(), "{name}");
        assert_eq!(jumps(before), (true, false), "{name}");
        assert_eq!(jumps(profile::current()), (false, true), "{name}");
    }
}

/// x86-64: a stack pointer that reaches a jump through more joins, one behind
/// the other, than a reading of the earlier profiles follows.
#[test]
fn a_stack_pointer_behind_many_joins_is_read_under_the_current_profile() {
    const JOINS: u64 = 40;
    let targets: Vec<[u64; 2]> = (0..JOINS)
        .map(|join| [0x1010 + join * 16, 0x1004 + join * 16])
        .collect();
    let mut blocks: Vec<(u64, Vec<Code<'_>>)> = Vec::new();
    for (join, targets) in (0..).zip(&targets) {
        let start = 0x1000 + join * 16;
        // test edi, edi; je past the push and pop
        let guard = vec![
            ("85ff", "next", &[][..]),
            ("740c", "conditional_branch", &targets[..]),
        ];
        // sub rsp, 8; add rsp, 8; nop dword [rax]
        let paired = vec![
            ("4883ec08", "next", &[][..]),
            ("4883c408", "next", &[][..]),
            ("0f1f4000", "next", &[][..]),
        ];
        blocks.extend([(start, guard), (start + 4, paired)]);
    }
    // jmp [rdi + 8]
    blocks.push((
        0x1000 + JOINS * 16,
        vec![("ff6708", "indirect_branch", &[][..])],
    ));
    let blocks: Vec<(u64, &[Code<'_>])> = blocks
        .iter()
        .map(|(start, code)| (*start, code.as_slice()))
        .collect();
    let graph = graph_of("elf", "x86_64", &blocks);
    let before = run(&graph, profile::before_outputs_027());
    let text = before.decompilation.text();
    assert!(text.contains("__jump_indirect("), "{text}");
    assert_eq!(tail_calls(&before), 0, "{text}");
    let current = run(&graph, profile::current());
    let text = current.decompilation.text();
    assert!(text.contains("/* tail call */"), "{text}");
    assert_eq!(tail_calls(&current), 1, "{text}");
}
