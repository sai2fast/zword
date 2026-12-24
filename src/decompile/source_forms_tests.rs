//! Profile bit 60 (PassSet bit 80): loops, results and widths in the form
//! source code has them, on whole functions.

use super::calls::CalleeSource;
use super::pipeline::{Context, Output, run_owned_with};
use super::profile;
use super::structure_check::{TextCheck, check};
use super::system_float_values_tests::graph;

const ENTRY: u64 = 0x1000;

/// `for (i = 0; i < n; i++) sum += p[i]; return sum;` of 32-bit numbers.
const SUM: &str = "
    85f6 test esi, esi
    7e15 jle none
    4863f6 movsxd rsi, esi
    488d0cb7 lea rcx, [rdi + 4*rsi]
    31c0 xor eax, eax
    0307 next: add eax, dword [rdi]
    4883c704 add rdi, 0x4
    4839cf cmp rdi, rcx
    75f5 jne next
    c3 ret
    31c0 none: xor eax, eax
    c3 ret
";

/// The same of bytes, by index.
const COUNT: &str = "
    85f6 test esi, esi
    7414 je none
    31c0 xor eax, eax
    31d2 xor edx, edx
    89d1 next: mov ecx, edx
    0fb60c0f movzx ecx, byte [rdi + rcx]
    01c8 add eax, ecx
    83c201 add edx, 0x1
    39f2 cmp edx, esi
    72f1 jb next
    c3 ret
    31c0 none: xor eax, eax
    c3 ret
";

/// `for (i = 0; i < 64; i++) to[i] = from[i];` of bytes.
const BYTES: &str = "
    31c0 xor eax, eax
    0fb60c06 next: movzx ecx, byte [rsi + rax]
    880c07 mov byte [rdi + rax], cl
    4883c001 add rax, 0x1
    4883f840 cmp rax, 0x40
    75ef jne next
    c3 ret
";

/// A byte at the sum of two parameters: either may be the pointer.
const EITHER: &str = "
    0fb60437 movzx eax, byte [rdi + rsi]
    c3 ret
";

/// `for (end = p + 16; p != end; p++) sum += *p;` of 32-bit numbers.
const END: &str = "
    31c0 xor eax, eax
    488d4f40 lea rcx, [rdi + 0x40]
    0307 next: add eax, dword [rdi]
    4883c704 add rdi, 0x4
    4839cf cmp rdi, rcx
    75f5 jne next
    c3 ret
";

/// `while (p != end) { if (*p) return 0; p++; } return 1;`.
const FIND: &str = "
    4839f7 cmp rdi, rsi
    740e je none
    803f00 next: cmp byte [rdi], 0x0
    750f jne found
    4883c701 add rdi, 0x1
    4839f7 cmp rdi, rsi
    75f2 jne next
    b801000000 none: mov eax, 0x1
    c3 ret
    31c0 found: xor eax, eax
    c3 ret
";

/// `while ((*to++ = *from++));`.
const COPY: &str = "
    4889f8 mov rax, rdi
    0fb616 next: movzx edx, byte [rsi]
    4889c1 mov rcx, rax
    4883c001 add rax, 0x1
    4883c601 add rsi, 0x1
    8811 mov byte [rcx], dl
    84d2 test dl, dl
    75ec jne next
    4889f8 mov rax, rdi
    c3 ret
";

/// `*p = value;` built without optimization: `nop`, then the epilogue.
const SET: &str = "
    55 push rbp
    4889e5 mov rbp, rsp
    48897df8 mov qword [rbp - 0x8], rdi
    8975f4 mov dword [rbp - 0xc], esi
    488b45f8 mov rax, qword [rbp - 0x8]
    8b55f4 mov edx, dword [rbp - 0xc]
    8910 mov dword [rax], edx
    90 nop
    5d pop rbp
    c3 ret
";

/// `return *p;` built without optimization.
const GET: &str = "
    55 push rbp
    4889e5 mov rbp, rsp
    48897df8 mov qword [rbp - 0x8], rdi
    488b45f8 mov rax, qword [rbp - 0x8]
    8b00 mov eax, dword [rax]
    5d pop rbp
    c3 ret
";

/// `if (!p) return -2; return p[0];`, the last with a `nop` for its place.
const CHECK: &str = "
    55 push rbp
    4889e5 mov rbp, rsp
    48897df8 mov qword [rbp - 0x8], rdi
    48837df800 cmp qword [rbp - 0x8], 0x0
    7507 jne rest
    b8feffffff mov eax, 0xfffffffe
    eb07 jmp out
    488b45f8 rest: mov rax, qword [rbp - 0x8]
    8b00 mov eax, dword [rax]
    90 nop
    5d out: pop rbp
    c3 ret
";

/// `if (!p) return 0; return last = *p;` built without optimization.
const ASSIGNED: &str = "
    55 push rbp
    4889e5 mov rbp, rsp
    48897df8 mov qword [rbp - 0x8], rdi
    48837df800 cmp qword [rbp - 0x8], 0x0
    7507 jne rest
    b800000000 mov eax, 0x0
    eb0c jmp out
    488b45f8 rest: mov rax, qword [rbp - 0x8]
    8b00 mov eax, dword [rax]
    890500100000 mov dword [rip + 0x1000], eax
    5d out: pop rbp
    c3 ret
";

/// `return count++;` built without optimization.
const COUNTED: &str = "
    55 push rbp
    4889e5 mov rbp, rsp
    8b0500100000 mov eax, dword [rip + 0x1000]
    8d5001 lea edx, [rax + 0x1]
    8915f70f0000 mov dword [rip + 0xff7], edx
    5d pop rbp
    c3 ret
";

/// `if (*p) return *p; return 7;` as `*p ? *p : 7`, without optimization.
const DEFAULT: &str = "
    55 push rbp
    4889e5 mov rbp, rsp
    48897df8 mov qword [rbp - 0x8], rdi
    488b45f8 mov rax, qword [rbp - 0x8]
    8b00 mov eax, dword [rax]
    85c0 test eax, eax
    7505 jne out
    b807000000 mov eax, 0x7
    5d out: pop rbp
    c3 ret
";

/// `if (*p) *p = 2; else p[1] = 3; return 1;` built without optimization.
const SHARED: &str = "
    55 push rbp
    4889e5 mov rbp, rsp
    48897df8 mov qword [rbp - 0x8], rdi
    488b45f8 mov rax, qword [rbp - 0x8]
    8b00 mov eax, dword [rax]
    85c0 test eax, eax
    740c je other
    488b45f8 mov rax, qword [rbp - 0x8]
    c70002000000 mov dword [rax], 0x2
    eb0b jmp end
    488b45f8 other: mov rax, qword [rbp - 0x8]
    c7400403000000 mov dword [rax + 0x4], 0x3
    b801000000 end: mov eax, 0x1
    5d pop rbp
    c3 ret
";

/// `*p = value;` built with `-fzero-call-used-regs=used-gpr`.
const CLEARED: &str = "
    8937 mov dword [rdi], esi
    31c0 xor eax, eax
    31f6 xor esi, esi
    31ff xor edi, edi
    c3 ret
";

/// `*p = value; return 0;`.
const ZERO: &str = "
    8937 mov dword [rdi], esi
    31c0 xor eax, eax
    c3 ret
";

/// `while (*p) p++; return p;`, the step ahead of the test.
const SKIP: &str = "
    4889f8 mov rax, rdi
    4889c2 next: mov rdx, rax
    4883c004 add rax, 0x4
    833a00 cmp dword [rdx], 0x0
    75f4 jne next
    4889d0 mov rax, rdx
    c3 ret
";

/// A loop with two ways out, each with a store of its own.
const LEAVE: &str = "
    31c0 xor eax, eax
    803c0700 next: cmp byte [rdi + rax], 0x0
    740d je out
    4883c001 add rax, 0x1
    4839f0 cmp rax, rsi
    75f1 jne next
    c60701 mov byte [rdi], 0x1
    c3 ret
    c60702 out: mov byte [rdi], 0x2
    c3 ret
";

/// `do { r |= x & 1; x >>= 1; r <<= 1; } while (--n > 0); return r >> 1;`.
const REVERSE: &str = "
    31d2 xor edx, edx
    89f8 next: mov eax, edi
    83ee01 sub esi, 0x1
    d1ef shr edi, 0x1
    83e001 and eax, 0x1
    09d0 or eax, edx
    8d1400 lea edx, [rax + rax]
    85f6 test esi, esi
    7fed jg next
    25ffffff7f and eax, 0x7fffffff
    c3 ret
";

/// `while (*p) { if (*p == 10 || *p == 13) return p; p++; } return 0;`.
const LINE: &str = "
    0fb617 movzx edx, byte [rdi]
    84d2 test dl, dl
    7416 je none
    80fa0a next: cmp dl, 0xa
    7414 je found
    80fa0d cmp dl, 0xd
    740f je found
    0fb65701 movzx edx, byte [rdi + 0x1]
    4883c701 add rdi, 0x1
    84d2 test dl, dl
    75ea jne next
    31c0 none: xor eax, eax
    c3 ret
    4889f8 found: mov rax, rdi
    c3 ret
";

struct Nothing;

impl CalleeSource for Nothing {}

fn run(listing: &str, chosen: &'static profile::SemanticProfile) -> Output {
    let bytes: Vec<u8> = listing
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .flat_map(|hex| (0..hex.len()).step_by(2).map(|at| &hex[at..at + 2]))
        .map(|byte| u8::from_str_radix(byte, 16).unwrap())
        .collect();
    let mut graph = crate::analysis::test_x64_graph(&bytes, ENTRY, ENTRY);
    graph.format = "elf".to_owned();
    run_owned_with(graph, &Context::for_profile(chosen), &Nothing)
}

/// The text of the current profile, which must do what the code does.
fn text(listing: &str) -> String {
    let output = run(listing, profile::current());
    let text = output.decompilation.text();
    match check(&output.ir, &output, 1..9) {
        TextCheck::Passed { compared } => assert!(compared > 0),
        other => panic!("{other:?}\n{text}"),
    }
    text
}

fn text_before(listing: &str) -> String {
    run(listing, profile::before_source_forms())
        .decompilation
        .text()
}

/// `text` holds the lines `body` and nothing else after its first line.
fn assert_body(text: &str, body: &str) {
    let lines = |text: &str| -> Vec<String> {
        let lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
        lines.map(str::to_owned).collect()
    };
    let start = text.find("{\n").unwrap() + 2;
    assert_eq!(lines(&text[start..]), lines(body), "{text}");
}

#[test]
fn a_sum_is_one_narrow_variable_widened_where_it_is_returned() {
    let before = text_before(SUM);
    assert!(before.contains("v2 = (uint32_t)v2 + "), "{before}");
    let text = text(SUM);
    assert!(text.contains("uint32_t v2 = 0;"), "{text}");
    assert!(text.contains("v2 = v2 + *v1;"), "{text}");
    assert!(text.contains("return v2;"), "{text}");
    assert!(!text.contains("v3"), "{text}");
}

#[test]
fn the_guard_of_a_rotated_loop_becomes_its_first_test() {
    let before = text_before(COUNT);
    assert!(before.contains("if (rsi == 0) return 0;"), "{before}");
    assert!(before.contains("} while ("), "{before}");
    assert_body(
        &text(COUNT),
        "uint32_t v1 = 0;
        uint32_t i = 0;
        while (i < rsi) {
            v1 = v1 + rdi[(uint64_t)i];
            i = i + 1;
        }
        return v1;
        }",
    );
    assert_body(
        &text(FIND),
        "uint8_t *v1 = rdi;
        while (v1 != rsi) {
            if (*v1 != 0) return 0;
            v1 = v1 + 1;
        }
        return 1;
        }",
    );
}

#[test]
fn a_step_made_early_goes_to_the_end_of_the_pass() {
    let copy = text(COPY);
    assert!(copy.contains("} while (v3 != 0);"), "{copy}");
    assert!(copy.contains("*v1 = v3;"), "{copy}");
    assert_body(
        &text(SKIP),
        "uint64_t v1 = rdi;
        while (*(uint32_t*)v1 != 0) {
            v1 = v1 + 4;
        }
        return v1;
        }",
    );
}

#[test]
fn the_test_of_the_counter_is_the_loops_own() {
    assert_body(
        &text(LEAVE),
        "uint64_t i = 0;
        do {
            if (rdi[i] == 0) {
                *rdi = 2;
                return i;
            }
            i = i + 1;
        } while (i != rsi);
        *rdi = 1;
        return i;
        }",
    );
}

#[test]
fn a_step_after_the_last_test_is_part_of_the_pass() {
    assert_body(
        &text(REVERSE),
        "uint32_t v4;
        uint32_t v1 = rdi;
        uint32_t v2 = rsi;
        uint32_t v3 = 0;
        do {
        v2 = v2 - 1;
        v4 = (v1 & 1) | v3;
        v3 = v4 + v4;
        v1 = v1 >> 1;
        } while ((int32_t)v2 > 0);
        return v4 & 0x7fffffff;
        }",
    );
}

#[test]
fn a_character_is_one_variable() {
    let text = text(LINE);
    assert!(text.contains("uint8_t v1 = *rdi;"), "{text}");
    assert!(!text.contains("uint32_t"), "{text}");
}

#[test]
fn what_is_indexed_by_a_counter_is_a_pointer() {
    let before = text_before(BYTES);
    assert!(before.contains("(uint64_t rdi, uint64_t rsi)"), "{before}");
    let bytes = text(BYTES);
    assert!(bytes.contains("(uint8_t *rdi, uint8_t *rsi)"), "{bytes}");
    assert!(bytes.contains("] = rsi["), "{bytes}");
    let either = text(EITHER);
    assert!(either.contains("(uint64_t rdi, uint64_t rsi)"), "{either}");
}

#[test]
fn pointers_to_one_type_are_compared_as_they_are() {
    let text = text(END);
    assert!(text.contains(" != rdi + 0x10 "), "{text}");
    assert!(!text.contains("(uint64_t)"), "{text}");
}

/// The text of two Thumb instructions, the second a return.
fn arm(first: &[u8], chosen: &'static profile::SemanticProfile) -> String {
    let bytes: [&[u8]; 2] = [first, &[0x70, 0x47]];
    let mut graph = graph("elf", "arm", ENTRY, &[(&bytes, &[])]);
    graph.arm_mode = Some(crate::arm32::ArmMode::Thumb);
    let records = &mut graph.blocks[0].instructions;
    records[0].successors = vec![ENTRY + 2].into();
    records[1].flow = "return".into();
    run_owned_with(graph, &Context::for_profile(chosen), &Nothing)
        .decompilation
        .text()
}

#[test]
fn an_arm32_argument_can_be_a_pointer() {
    let store = &[0x01, 0x60]; // str r1, [r0]
    let before = arm(store, profile::before_source_forms());
    assert!(before.contains("(uint32_t arm_r0"), "{before}");
    let text = arm(store, profile::current());
    assert!(text.contains("(uint32_t *arm_r0"), "{text}");
    assert!(text.contains("*arm_r0 = arm_r1;"), "{text}");
    let sum = &[0x40, 0x5c]; // ldrb r0, [r0, r1]
    let either = arm(sum, profile::current());
    assert!(
        either.contains("(uint32_t arm_r0, uint32_t arm_r1)"),
        "{either}"
    );
}

#[test]
fn a_function_that_sets_no_result_is_void() {
    for listing in [SET, CLEARED] {
        let before = text_before(listing);
        assert!(before.contains("uint64_t sub_1000("), "{before}");
        let text = text(listing);
        assert!(text.contains("void sub_1000("), "{text}");
        assert!(!text.contains("return"), "{text}");
    }
    let get = text(GET);
    assert!(get.contains("return *rdi;"), "{get}");
    let zero = text(ZERO);
    assert!(zero.contains("return 0;"), "{zero}");
    let check = text(CHECK);
    assert!(check.contains("return 0xfffffffe;"), "{check}");
    let assigned = run(ASSIGNED, profile::current()).decompilation.text();
    assert!(assigned.contains("return 0;"), "{assigned}");
    let counted = run(COUNTED, profile::current()).decompilation.text();
    assert!(!counted.contains("void sub_"), "{counted}");
    let default = text(DEFAULT);
    assert!(default.contains("return 7;"), "{default}");
}

#[test]
fn a_return_that_paths_meet_at_is_printed_once() {
    let text = text(SHARED);
    assert_eq!(text.matches("return 1;").count(), 1, "{text}");
    assert!(text.contains("} else {"), "{text}");
    // The arms stand in the order of the code.
    assert!(text.find("= 2;") < text.find("= 3;"), "{text}");
}
