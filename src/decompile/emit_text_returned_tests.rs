//! A constant printed in place of a returned variable
//! (`emit_text::Printer::reads_narrower`): each case is the code of a function
//! with its listing, the lines with a `return` as the profile before the outputs
//! of 0.2.7 prints them, and as the current one does. Where C computes another value than the code from the
//! first, or overflows a signed type, the constant stands under a cast in the
//! second. It may stand under one where C computes the right value without it,
//! and nothing else of the text changes.

use super::calls::NoCallees;
use super::pipeline::{Context, run_with};
use super::profile::{self, SemanticProfile};
use super::tail_paths_tests::graph_of;
use crate::analysis::{FunctionGraph, Limits, analyze_function};

/// The code in hexadecimal, the lines before, and the lines after, none where
/// they are the same.
type Case = (
    &'static str,
    &'static [&'static str],
    &'static [&'static str],
);

const X86_64: u64 = 62;
const AARCH64: u64 = 183;

fn graph(code: &str, machine: u64) -> FunctionGraph {
    let code = crate::analysis::RecordBytes::from_hex(code).unwrap();
    let code = code.as_slice();
    let size = code.len() as u64;
    let image = super::float_look::tests::program(code, machine, &[(0x1000, size)]);
    let limits = Limits {
        max_instructions: 256,
        max_blocks: 64,
    };
    analyze_function(&image, 0x1000, limits).unwrap()
}

/// The lines with a `return`.
fn returns(graph: &FunctionGraph, dispatcher: &'static SemanticProfile) -> Vec<String> {
    let output = run_with(graph, &Context::for_profile(dispatcher), &NoCallees);
    let text = output.decompilation.text();
    let lines = text.lines().map(str::trim);
    lines
        .filter(|line| line.contains("return"))
        .map(str::to_owned)
        .collect()
}

/// Whether `line` is `before` with a cast to 64 bits put in at one place.
fn casts_one_value(before: &str, line: &str) -> bool {
    const CAST: &str = "(uint64_t)";
    line.match_indices(CAST)
        .any(|(at, _)| [&line[..at], &line[at + CAST.len()..]].concat() == before)
}

fn check(cases: &[Case], machine: u64) {
    for &(code, before, after) in cases {
        let graph = graph(code, machine);
        let released = returns(&graph, profile::before_outputs_027());
        assert_eq!(released, before, "{code}");
        let fresh = returns(&graph, profile::current());
        if after.is_empty() {
            assert_eq!(fresh, released, "{code}");
        } else {
            assert_eq!(fresh, after, "{code}");
            for (before, line) in released.iter().zip(&fresh) {
                assert!(before == line || casts_one_value(before, line), "{line}");
            }
        }
    }
}

/// Every operation and operand that makes C compute another value.
#[test]
fn a_constant_in_place_of_a_variable_has_its_width() {
    check(CORRECTED, X86_64);
}

/// The same shapes where C computes the value of the code already: a cast to
/// the width of the variable keeps that value, and a text without one stays.
#[test]
fn a_constant_keeps_its_value_where_c_computes_it_already() {
    check(RIGHT_BEFORE, X86_64);
}

/// The product of one constant in 32 bits and in 64: imul eax,ecx,0x10003 and
/// imul rax,rcx,0x10003 behind the two ways. A cast to 32 bits that the text
/// has already gives the literal its type, so no second one stands under it.
/// The product of 64 bits does not fit the `int` of the literals and needs one.
#[test]
fn a_constant_under_a_cast_to_32_bits_has_no_second_one() {
    let ways = "4883ff057707b98de40100eb05b971e40100";
    for (product, first, second) in [
        (
            "69c103000100c3",
            "(uint64_t)((uint32_t)0x1e471 * 0x10003)",
            "(uint64_t)((uint32_t)0x1e48d * 0x10003)",
        ),
        (
            "4869c103000100c3",
            "(uint64_t)0x1e471 * 0x10003",
            "(uint64_t)0x1e48d * 0x10003",
        ),
    ] {
        assert_eq!(
            returns(
                &graph(&[ways, product].concat(), X86_64),
                profile::current()
            ),
            [
                format!("if (rdi > 5) return {first};"),
                format!("return {second};"),
            ]
        );
    }
}

/// Three ways, a sum of three operands, a shift by more than an `int` has, a
/// flag, a loop, a zero made by `xor` and a byte written into the constant.
#[test]
fn a_constant_on_other_ways_to_a_return_has_its_width() {
    check(WAYS, X86_64);
}

#[test]
fn a_constant_in_aarch64_code_has_its_width() {
    check(A64, AARCH64);
}

/// In code of 32 bits an `int` is as wide as the register, and a product or a
/// shift can only overflow it. A sum too small to overflow it has the cast too.
#[test]
fn a_constant_in_i386_code_overflows_no_int() {
    for (tail, before, after) in [
        // mov eax,ecx; shl eax,0x14
        (
            &["89c8", "c1e014"][..],
            "0x1e471 << 0x14",
            "(uint32_t)0x1e471 << 0x14",
        ),
        // imul eax,ecx,0x10003
        (
            &["69c103000100"],
            "0x1e471 * 0x10003",
            "(uint32_t)0x1e471 * 0x10003",
        ),
        // mov eax,ecx; add eax,0x5
        (&["89c8", "83c005"], "0x1e471 + 5", "(uint32_t)0x1e471 + 5"),
    ] {
        let mut end: Vec<_> = tail.iter().map(|&code| (code, "next", &[][..])).collect();
        end.push(("c3", "return", &[]));
        let graph = graph_of(
            "elf",
            "i386",
            &[
                // cmp dword ptr [esp+0x8],0x5; ja 1012
                (
                    0x1000,
                    &[
                        ("837c240805", "next", &[]),
                        ("7707", "conditional_branch", &[0x100e, 0x1007]),
                    ],
                ),
                // mov ecx,0x1e48d; jmp 1013
                (
                    0x1007,
                    &[("b98de40100", "next", &[]), ("eb05", "branch", &[0x1013])],
                ),
                // mov ecx,0x1e471
                (0x100e, &[("b971e40100", "next", &[])]),
                (0x1013, &end),
            ],
        );
        let released = returns(&graph, profile::before_outputs_027());
        let fresh = returns(&graph, profile::current());
        assert!(
            released[0].ends_with(&format!(" return {before};")),
            "{released:?}"
        );
        assert!(
            fresh[0].ends_with(&format!(" return {after};")),
            "{fresh:?}"
        );
    }
}

/// The rows of a switch each set the register: cmp edi,0x3; ja; mov edi,edi;
/// lea rcx,[table]; movsxd rax,[rcx+rdi*4]; add rax,rcx; jmp rax; five times
/// mov ecx,K; jmp end; then mov eax,[rdx]; add rax,rcx; ret, and the table.
#[test]
fn a_constant_of_a_switch_row_has_its_width() {
    let code = [
        "83ff03772e89ff488d0d32000000486304b94801c8ffe0b98de40100eb1ab971e40100eb13b955e4",
        "0100eb0cb939e40100eb05b91de401008b024801c8c36690d7ffffffdeffffffe5ffffffecffffff",
    ]
    .concat();
    let graph = graph(&code, X86_64);
    let rows = |cast: &str| {
        ["8d", "71", "55", "39", "1d"]
            .map(|low| format!("return *(uint32_t*)rdx + {cast}0x1e4{low};"))
    };
    for (dispatcher, cast) in [
        (profile::before_outputs_027(), ""),
        (profile::current(), "(uint64_t)"),
    ] {
        assert_eq!(returns(&graph, dispatcher), rows(cast));
    }
}

/// A switch with a row where its guard sends the other values, and the constant
/// of each row under a `not` or a `bswap`. Both are printed with their width.
/// cmp edi,0x3; ja 23; mov edi,edi; jmp [rdi*8+0x1040]; three times mov
/// eax,K; jmp 28; 23: mov eax,0x1e471; 28: not rax (bswap rax); ret, and the
/// table.
#[test]
fn a_constant_under_an_operation_has_its_width_beside_a_default_row() {
    let code = "83ff03771e89ffff24fd40100000b88de40100eb13b855e40100eb0cb8cde40100eb05b871e40100";
    let pad = "c3".to_owned() + &"90".repeat(20);
    let rows = "0e1000000000000015100000000000001c10000000000000";
    let lines = |before: &str, cast: &str, after: &str| {
        ["8d", "55", "cd", "71"].map(|low| format!("return {before}{cast}0x1e4{low}{after};"))
    };
    for (operation, before, after) in [
        ("48f7d0", "", " ^ 0xffffffffffffffff"),
        ("480fc8", "__byte_swap_lane_bits64_64(", ")"),
    ] {
        let with_row = |first: &str| graph(&[code, operation, &pad, first, rows].concat(), X86_64);
        let plain = lines(before, "", after);
        let cast = lines(before, "(uint64_t)", after);
        let at_default = with_row("2310000000000000");
        let elsewhere = with_row("0e10000000000000");
        for graph in [&at_default, &elsewhere] {
            assert_eq!(returns(graph, profile::before_outputs_027()), plain);
            assert_eq!(returns(graph, profile::current()), cast);
        }
    }
}

/// A function that cannot print such a constant keeps its text: one block, a
/// constant all ways share, a plain constant, two variables, a branch between
/// the constants and the `return`.
#[test]
fn a_function_without_such_a_constant_keeps_its_text() {
    for code in NONE {
        let graph = graph(code, X86_64);
        let before = returns(&graph, profile::before_outputs_027());
        let after = returns(&graph, profile::current());
        assert_eq!(before, after, "{code}");
    }
}

/// Arithmetic in front of a `return` that the function stores and does not
/// return keeps its text. cmp
/// $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
/// (%rdx),%eax; add %rcx,%rax; mov %rax,(%rsi); mov %rdi,%rax; ret
#[test]
fn arithmetic_the_function_does_not_return_keeps_its_text() {
    let graph = graph(
        "4883ff057707b98de40100eb05b971e401008b024801c84889064889f8c3",
        X86_64,
    );
    let text = |dispatcher| {
        let output = run_with(&graph, &Context::for_profile(dispatcher), &NoCallees);
        output.decompilation.text()
    };
    assert_eq!(
        text(profile::before_outputs_027()),
        text(profile::current())
    );
}

const CORRECTED: &[Case] = &[
    // two.s.ld32.add: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024801c8c3",
        &[
            "if (rdi > 5) return *rdx + 0x1e471;",
            "return *rdx + 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx + (uint64_t)0x1e471;",
            "return *rdx + (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.ld32.addr: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; add %rax,%rcx; mov %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024801c14889c8c3",
        &[
            "if (rdi > 5) return 0x1e471 + *rdx;",
            "return 0x1e48d + *rdx;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 + *rdx;",
            "return (uint64_t)0x1e48d + *rdx;",
        ],
    ),
    // two.s.ld32.sub: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; sub %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024829c8c3",
        &[
            "if (rdi > 5) return *rdx - 0x1e471;",
            "return *rdx - 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx - (uint64_t)0x1e471;",
            "return *rdx - (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.ld32.rsub: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; sub %rax,%rcx; mov %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024829c14889c8c3",
        &[
            "if (rdi > 5) return 0x1e471 - *rdx;",
            "return 0x1e48d - *rdx;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 - *rdx;",
            "return (uint64_t)0x1e48d - *rdx;",
        ],
    ),
    // two.s.ld32.mul: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; imul %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b02480fafc1c3",
        &[
            "if (rdi > 5) return *rdx * 0x1e471;",
            "return *rdx * 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx * (uint64_t)0x1e471;",
            "return *rdx * (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.reg32.add: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %esi,%eax; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e4010089f04801c8c3",
        &[
            "if (rdi > 5) return rsi + 0x1e471;",
            "return rsi + 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return rsi + (uint64_t)0x1e471;",
            "return rsi + (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.reg32.sub: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %esi,%eax; sub %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e4010089f04829c8c3",
        &[
            "if (rdi > 5) return rsi - 0x1e471;",
            "return rsi - 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return rsi - (uint64_t)0x1e471;",
            "return rsi - (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.ld16.mul: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // movzwl (%rdx),%eax; imul %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401000fb702480fafc1c3",
        &[
            "if (rdi > 5) return *rdx * 0x1e471;",
            "return *rdx * 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx * (uint64_t)0x1e471;",
            "return *rdx * (uint64_t)0x1e48d;",
        ],
    ),
    // two.u.set.sub: cmp $0x5,%rdi; ja d; mov $0xf001e48d,%ecx; jmp 12; mov $0x8001e471,%ecx;
    // xor %eax,%eax; test %rsi,%rsi; sete %al; sub %rcx,%rax; ret
    (
        "4883ff057707b98de401f0eb05b971e4018031c04885f60f94c04829c8c3",
        &[
            "if (rdi > 5) return (uint8_t)(rsi == 0) - 0x8001e471;",
            "return (uint8_t)(rsi == 0) - 0xf001e48d;",
        ],
        &[
            "if (rdi > 5) return (uint8_t)(rsi == 0) - (uint64_t)0x8001e471;",
            "return (uint8_t)(rsi == 0) - (uint64_t)0xf001e48d;",
        ],
    ),
    // two.s.sum32.add: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; add %esi,%eax; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b0201f04801c8c3",
        &[
            "if (rdi > 5) return *rdx + rsi + 0x1e471;",
            "return *rdx + rsi + 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx + rsi + (uint64_t)0x1e471;",
            "return *rdx + rsi + (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.ld32.addc: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; lea 0x7f000005(%rcx,%rax,1),%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b02488d84010500007fc3",
        &[
            "if (rdi > 5) return 0x1e471 + *rdx + 0x7f000005;",
            "return 0x1e48d + *rdx + 0x7f000005;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 + *rdx + 0x7f000005;",
            "return (uint64_t)0x1e48d + *rdx + 0x7f000005;",
        ],
    ),
    // two.s.ld32.addadd: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // mov (%rdx),%eax; add %rcx,%rax; add %rdi,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024801c84801f8c3",
        &[
            "if (rdi > 5) return *rdx + 0x1e471 + rdi;",
            "return *rdx + 0x1e48d + rdi;",
        ],
        &[
            "if (rdi > 5) return *rdx + (uint64_t)0x1e471 + rdi;",
            "return *rdx + (uint64_t)0x1e48d + rdi;",
        ],
    ),
    // two.s.ld32.add_xor: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // mov (%rdx),%eax; add %rcx,%rax; xor $0x55,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024801c84883f055c3",
        &[
            "if (rdi > 5) return (*rdx + 0x1e471) ^ 0x55;",
            "return (*rdx + 0x1e48d) ^ 0x55;",
        ],
        &[
            "if (rdi > 5) return (*rdx + (uint64_t)0x1e471) ^ 0x55;",
            "return (*rdx + (uint64_t)0x1e48d) ^ 0x55;",
        ],
    ),
    // two.s.ld32.add_shr: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // mov (%rdx),%eax; add %rcx,%rax; shr $0x4,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024801c848c1e804c3",
        &[
            "if (rdi > 5) return (*rdx + 0x1e471) >> 4;",
            "return (*rdx + 0x1e48d) >> 4;",
        ],
        &[
            "if (rdi > 5) return (*rdx + (uint64_t)0x1e471) >> 4;",
            "return (*rdx + (uint64_t)0x1e48d) >> 4;",
        ],
    ),
    // two.s.ld32.mulc: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; imul $0x10003,%rcx,%rcx; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024869c9030001004801c8c3",
        &[
            "if (rdi > 5) return *rdx + 0x1e471 * 0x10003;",
            "return *rdx + 0x1e48d * 0x10003;",
        ],
        &[
            "if (rdi > 5) return *rdx + (uint64_t)0x1e471 * 0x10003;",
            "return *rdx + (uint64_t)0x1e48d * 0x10003;",
        ],
    ),
    // two.s.ld32.add_shl: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // mov (%rdx),%eax; shl $0xc,%rcx; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b0248c1e10c4801c8c3",
        &[
            "if (rdi > 5) return *rdx + (0x1e471 << 0xc);",
            "return *rdx + (0x1e48d << 0xc);",
        ],
        &[
            "if (rdi > 5) return *rdx + ((uint64_t)0x1e471 << 0xc);",
            "return *rdx + ((uint64_t)0x1e48d << 0xc);",
        ],
    ),
    // two.s.ld32.add_neg: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // mov (%rdx),%eax; neg %rcx; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b0248f7d94801c8c3",
        &[
            "if (rdi > 5) return *rdx + (0 - 0x1e471);",
            "return *rdx + (0 - 0x1e48d);",
        ],
        &[
            "if (rdi > 5) return *rdx + (0 - (uint64_t)0x1e471);",
            "return *rdx + (0 - (uint64_t)0x1e48d);",
        ],
    ),
    // two.s.memadd: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; add %rax,%rcx; mov %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024801c14889c8c3",
        &[
            "if (rdi > 5) return 0x1e471 + *rdx;",
            "return 0x1e48d + *rdx;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 + *rdx;",
            "return (uint64_t)0x1e48d + *rdx;",
        ],
    ),
    // two.s.solo.shl20: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %rcx,%rax; shl $0x14,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004889c848c1e014c3",
        &[
            "if (rdi > 5) return 0x1e471 << 0x14;",
            "return 0x1e48d << 0x14;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 << 0x14;",
            "return (uint64_t)0x1e48d << 0x14;",
        ],
    ),
    // two.s.solo.shl33: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %rcx,%rax; shl $0x21,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004889c848c1e021c3",
        &[
            "if (rdi > 5) return 0x1e471 << 0x21;",
            "return 0x1e48d << 0x21;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 << 0x21;",
            "return (uint64_t)0x1e48d << 0x21;",
        ],
    ),
    // two.s.solo.mulk: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; imul
    // $0x10003,%rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004869c103000100c3",
        &[
            "if (rdi > 5) return 0x1e471 * 0x10003;",
            "return 0x1e48d * 0x10003;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 * 0x10003;",
            "return (uint64_t)0x1e48d * 0x10003;",
        ],
    ),
    // two.u.solo.addk: cmp $0x5,%rdi; ja d; mov $0xf001e48d,%ecx; jmp 12; mov
    // $0x8001e471,%ecx; lea 0x7f000005(%rcx),%rax; ret
    (
        "4883ff057707b98de401f0eb05b971e40180488d810500007fc3",
        &[
            "if (rdi > 5) return 0x8001e471 + 0x7f000005;",
            "return 0xf001e48d + 0x7f000005;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x8001e471 + 0x7f000005;",
            "return (uint64_t)0xf001e48d + 0x7f000005;",
        ],
    ),
    // two.u.solo.neg: cmp $0x5,%rdi; ja d; mov $0xf001e48d,%ecx; jmp 12; mov $0x8001e471,%ecx;
    // mov %rcx,%rax; neg %rax; ret
    (
        "4883ff057707b98de401f0eb05b971e401804889c848f7d8c3",
        &[
            "if (rdi > 5) return 0 - 0x8001e471;",
            "return 0 - 0xf001e48d;",
        ],
        &[
            "if (rdi > 5) return 0 - (uint64_t)0x8001e471;",
            "return 0 - (uint64_t)0xf001e48d;",
        ],
    ),
    // two.s.solo.subk_lt: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // sub $0x20000,%rcx; cmp $0xa,%rcx; setb %al; movzbl %al,%eax; ret
    (
        "4883ff057707b98de40100eb05b971e401004881e9000002004883f90a0f92c00fb6c0c3",
        &[
            "if (rdi > 5) return (uint64_t)(0x1e471 - 0x20000 < 0xa);",
            "return (uint64_t)(0x1e48d - 0x20000 < 0xa);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)((uint64_t)0x1e471 - 0x20000 < 0xa);",
            "return (uint64_t)((uint64_t)0x1e48d - 0x20000 < 0xa);",
        ],
    ),
    // two.w.solo.add32k: cmp $0x5,%rdi; ja d; mov $0x11e48d00,%ecx; jmp 17; movabs
    // $0x7ff0011e471,%rcx; lea 0x7f000005(%rcx),%eax; ret
    (
        "4883ff057707b9008de411eb0a48b971e41100ff0700008d810500007fc3",
        &[
            "if (rdi > 5) return (uint64_t)(uint32_t)(0x7ff0011e471 + 0x7f000005);",
            "return (uint64_t)(uint32_t)(0x11e48d00 + 0x7f000005);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(uint32_t)((uint64_t)0x7ff0011e471 + 0x7f000005);",
            "return (uint64_t)(uint32_t)((uint64_t)0x11e48d00 + 0x7f000005);",
        ],
    ),
    // two.w.ld32.add: cmp $0x5,%rdi; ja d; mov $0x11e48d00,%ecx; jmp 17; movabs
    // $0x7ff0011e471,%rcx; mov (%rdx),%eax; add %rcx,%rax; ret
    (
        "4883ff057707b9008de411eb0a48b971e41100ff0700008b024801c8c3",
        &[
            "if (rdi > 5) return *rdx + 0x7ff0011e471;",
            "return *rdx + 0x11e48d00;",
        ],
        &[
            "if (rdi > 5) return *rdx + (uint64_t)0x7ff0011e471;",
            "return *rdx + (uint64_t)0x11e48d00;",
        ],
    ),
    // const_reg.add: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 10; mov %rsi,%rcx; mov
    // (%rdx),%eax; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb034889f18b024801c8c3",
        &["if (rdi > 5) return *rdx + rsi;", "return *rdx + 0x1e48d;"],
        &[
            "if (rdi > 5) return *rdx + rsi;",
            "return *rdx + (uint64_t)0x1e48d;",
        ],
    ),
    // const_reg.shl20: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 10; mov %rsi,%rcx; mov
    // %rcx,%rax; shl $0x14,%rax; ret
    (
        "4883ff057707b98de40100eb034889f14889c848c1e014c3",
        &[
            "if (rdi > 5) return rsi << 0x14;",
            "return 0x1e48d << 0x14;",
        ],
        &[
            "if (rdi > 5) return rsi << 0x14;",
            "return (uint64_t)0x1e48d << 0x14;",
        ],
    ),
    // sel_const.add: cmp $0x5,%rdi; ja 1a; mov $0x99,%ecx; mov $0x1e471,%r9d; test %rsi,%rsi;
    // cmovne %r9,%rcx; jmp 1f; mov $0x1e48d,%ecx; mov (%rdx),%eax; add %rcx,%rax; ret
    (
        "4883ff057714b99900000041b971e401004885f6490f45c9eb05b98de401008b024801c8c3",
        &[
            "if (rdi > 5) return *rdx + 0x1e48d;",
            "return *rdx + ((uint64_t)(rsi != 0 ? 0x1e471 : 0x99));",
        ],
        &[
            "if (rdi > 5) return *rdx + (uint64_t)0x1e48d;",
            "return *rdx + ((uint64_t)(rsi != 0 ? 0x1e471 : 0x99));",
        ],
    ),
    // const_neg.add: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 14; mov
    // $0xffffffffffffffb3,%rcx; mov (%rdx),%eax; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb0748c7c1b3ffffff8b024801c8c3",
        &[
            "if (rdi > 5) return *rdx + 0xffffffffffffffb3;",
            "return *rdx + 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx + 0xffffffffffffffb3;",
            "return *rdx + (uint64_t)0x1e48d;",
        ],
    ),
    // const_sum.subkshr: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; lea
    // 0x7(%rsi,%rsi,2),%rcx; lea -0x20000(%rcx),%rax; shr $0x4,%rax; ret
    (
        "4883ff057707b98de40100eb05488d4c7607488d810000feff48c1e804c3",
        &[
            "if (rdi > 5) return ((rsi + rsi * 2 + 7) - 0x20000) >> 4;",
            "return (0x1e48d - 0x20000) >> 4;",
        ],
        &[
            "if (rdi > 5) return ((rsi + rsi * 2 + 7) - 0x20000) >> 4;",
            "return ((uint64_t)0x1e48d - 0x20000) >> 4;",
        ],
    ),
    // const_reg.subkshr: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 10; mov %rsi,%rcx; lea
    // -0x20000(%rcx),%rax; shr $0x4,%rax; ret
    (
        "4883ff057707b98de40100eb034889f1488d810000feff48c1e804c3",
        &[
            "if (rdi > 5) return (rsi - 0x20000) >> 4;",
            "return (0x1e48d - 0x20000) >> 4;",
        ],
        &[
            "if (rdi > 5) return (rsi - 0x20000) >> 4;",
            "return ((uint64_t)0x1e48d - 0x20000) >> 4;",
        ],
    ),
];

const RIGHT_BEFORE: &[Case] = &[
    // two.u.ld16.add: cmp $0x5,%rdi; ja d; mov $0xf001e48d,%ecx; jmp 12; mov $0x8001e471,%ecx;
    // movzwl (%rdx),%eax; add %rcx,%rax; ret
    (
        "4883ff057707b98de401f0eb05b971e401800fb7024801c8c3",
        &[
            "if (rdi > 5) return *rdx + 0x8001e471;",
            "return *rdx + 0xf001e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx + (uint64_t)0x8001e471;",
            "return *rdx + (uint64_t)0xf001e48d;",
        ],
    ),
    // two.u.ld8.add: cmp $0x5,%rdi; ja d; mov $0xf001e48d,%ecx; jmp 12; mov $0x8001e471,%ecx;
    // movzbl (%rdx),%eax; add %rcx,%rax; ret
    (
        "4883ff057707b98de401f0eb05b971e401800fb6024801c8c3",
        &[
            "if (rdi > 5) return *rdx + 0x8001e471;",
            "return *rdx + 0xf001e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx + (uint64_t)0x8001e471;",
            "return *rdx + (uint64_t)0xf001e48d;",
        ],
    ),
    // two.u.ld8.addr: cmp $0x5,%rdi; ja d; mov $0xf001e48d,%ecx; jmp 12; mov $0x8001e471,%ecx;
    // movzbl (%rdx),%eax; add %rax,%rcx; mov %rcx,%rax; ret
    (
        "4883ff057707b98de401f0eb05b971e401800fb6024801c14889c8c3",
        &[
            "if (rdi > 5) return 0x8001e471 + *rdx;",
            "return 0xf001e48d + *rdx;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x8001e471 + *rdx;",
            "return (uint64_t)0xf001e48d + *rdx;",
        ],
    ),
    // two.s.set.sub: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; xor
    // %eax,%eax; test %rsi,%rsi; sete %al; sub %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e4010031c04885f60f94c04829c8c3",
        &[
            "if (rdi > 5) return (uint8_t)(rsi == 0) - 0x1e471;",
            "return (uint8_t)(rsi == 0) - 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return (uint8_t)(rsi == 0) - (uint64_t)0x1e471;",
            "return (uint8_t)(rsi == 0) - (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.ld32.add_not: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // mov (%rdx),%eax; not %rcx; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b0248f7d14801c8c3",
        &[
            "if (rdi > 5) return *rdx + (0x1e471 ^ 0xffffffffffffffff);",
            "return *rdx + (0x1e48d ^ 0xffffffffffffffff);",
        ],
        &[
            "if (rdi > 5) return *rdx + ((uint64_t)0x1e471 ^ 0xffffffffffffffff);",
            "return *rdx + ((uint64_t)0x1e48d ^ 0xffffffffffffffff);",
        ],
    ),
    // two.s.solo.cmovk: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // $0x99,%eax; test %rsi,%rsi; cmovne %rcx,%rax; mov (%rdx),%r8d; add %r8,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e40100b8990000004885f6480f45c1448b024c01c0c3",
        &[
            "if (rdi > 5) return (rsi != 0 ? 0x1e471 : 0x99) + (uint64_t)*rdx;",
            "return (rsi != 0 ? 0x1e48d : 0x99) + (uint64_t)*rdx;",
        ],
        &[
            "if (rdi > 5) return (rsi != 0 ? (uint64_t)0x1e471 : 0x99) + (uint64_t)*rdx;",
            "return (rsi != 0 ? (uint64_t)0x1e48d : 0x99) + (uint64_t)*rdx;",
        ],
    ),
    // two.s.solo.shl12: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %rcx,%rax; shl $0xc,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004889c848c1e00cc3",
        &[
            "if (rdi > 5) return 0x1e471 << 0xc;",
            "return 0x1e48d << 0xc;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 << 0xc;",
            "return (uint64_t)0x1e48d << 0xc;",
        ],
    ),
    // two.s.solo.addk: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; lea
    // 0x7f000005(%rcx),%rax; ret
    (
        "4883ff057707b98de40100eb05b971e40100488d810500007fc3",
        &[
            "if (rdi > 5) return 0x1e471 + 0x7f000005;",
            "return 0x1e48d + 0x7f000005;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 + 0x7f000005;",
            "return (uint64_t)0x1e48d + 0x7f000005;",
        ],
    ),
    // two.s.solo.mulself: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // mov %rcx,%rax; imul %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004889c8480fafc1c3",
        &["return v1 * v1;", "return v1 * v1;"],
        &[],
    ),
    // two.s.ld32.and: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; and %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024821c8c3",
        &[
            "if (rdi > 5) return *rdx & 0x1e471;",
            "return *rdx & 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx & (uint64_t)0x1e471;",
            "return *rdx & (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.ld32.or: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; or %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024809c8c3",
        &[
            "if (rdi > 5) return *rdx | 0x1e471;",
            "return *rdx | 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx | (uint64_t)0x1e471;",
            "return *rdx | (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.ld32.xor: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; xor %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024831c8c3",
        &[
            "if (rdi > 5) return *rdx ^ 0x1e471;",
            "return *rdx ^ 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx ^ (uint64_t)0x1e471;",
            "return *rdx ^ (uint64_t)0x1e48d;",
        ],
    ),
    // two.u.ld32.or: cmp $0x5,%rdi; ja d; mov $0xf001e48d,%ecx; jmp 12; mov $0x8001e471,%ecx;
    // mov (%rdx),%eax; or %rcx,%rax; ret
    (
        "4883ff057707b98de401f0eb05b971e401808b024809c8c3",
        &[
            "if (rdi > 5) return *rdx | 0x8001e471;",
            "return *rdx | 0xf001e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx | (uint64_t)0x8001e471;",
            "return *rdx | (uint64_t)0xf001e48d;",
        ],
    ),
    // two.s.ld8.add: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; movzbl
    // (%rdx),%eax; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401000fb6024801c8c3",
        &[
            "if (rdi > 5) return *rdx + 0x1e471;",
            "return *rdx + 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx + (uint64_t)0x1e471;",
            "return *rdx + (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.ld16.add: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // movzwl (%rdx),%eax; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401000fb7024801c8c3",
        &[
            "if (rdi > 5) return *rdx + 0x1e471;",
            "return *rdx + 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx + (uint64_t)0x1e471;",
            "return *rdx + (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.ld16.sub: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // movzwl (%rdx),%eax; sub %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401000fb7024829c8c3",
        &[
            "if (rdi > 5) return *rdx - 0x1e471;",
            "return *rdx - 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx - (uint64_t)0x1e471;",
            "return *rdx - (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.ld64.add: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%rax; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e40100488b024801c8c3",
        &[
            "if (rdi > 5) return *rdx + 0x1e471;",
            "return *rdx + 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx + (uint64_t)0x1e471;",
            "return *rdx + (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.reg64.mul: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %rsi,%rax; imul %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004889f0480fafc1c3",
        &[
            "if (rdi > 5) return rsi * 0x1e471;",
            "return rsi * 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return rsi * (uint64_t)0x1e471;",
            "return rsi * (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.sx32.add: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // movslq (%rdx),%rax; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004863024801c8c3",
        &[
            "if (rdi > 5) return (uint64_t)(int32_t)*rdx + 0x1e471;",
            "return (uint64_t)(int32_t)*rdx + 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(int32_t)*rdx + (uint64_t)0x1e471;",
            "return (uint64_t)(int32_t)*rdx + (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.sx16.mul: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // movswq (%rdx),%rax; imul %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e40100480fbf02480fafc1c3",
        &[
            "if (rdi > 5) return (uint64_t)(int16_t)*rdx * 0x1e471;",
            "return (uint64_t)(int16_t)*rdx * 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(int16_t)*rdx * (uint64_t)0x1e471;",
            "return (uint64_t)(int16_t)*rdx * (uint64_t)0x1e48d;",
        ],
    ),
    // two.s.sx8.sub: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; movsbq
    // (%rdx),%rax; sub %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e40100480fbe024829c8c3",
        &[
            "if (rdi > 5) return (uint64_t)(int8_t)*rdx - 0x1e471;",
            "return (uint64_t)(int8_t)*rdx - 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(int8_t)*rdx - (uint64_t)0x1e471;",
            "return (uint64_t)(int8_t)*rdx - (uint64_t)0x1e48d;",
        ],
    ),
    // two.n.ld32.add: cmp $0x5,%rdi; ja 12; movabs $0xffffffffffffff01,%rcx; jmp 1c; movabs
    // $0xfffffffff0000002,%rcx; mov (%rdx),%eax; add %rcx,%rax; ret
    (
        "4883ff05770c48b901ffffffffffffffeb0a48b9020000f0ffffffff8b024801c8c3",
        &[
            "if (rdi > 5) return *rdx + 0xfffffffff0000002;",
            "return *rdx + 0xffffffffffffff01;",
        ],
        &[],
    ),
    // two.s.set.mul: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; xor
    // %eax,%eax; test %rsi,%rsi; sete %al; imul %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e4010031c04885f60f94c0480fafc1c3",
        &[
            "if (rdi > 5) return (uint8_t)(rsi == 0) * 0x1e471;",
            "return (uint8_t)(rsi == 0) * 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return (uint8_t)(rsi == 0) * (uint64_t)0x1e471;",
            "return (uint8_t)(rsi == 0) * (uint64_t)0x1e48d;",
        ],
    ),
    // two.u.set.mul: cmp $0x5,%rdi; ja d; mov $0xf001e48d,%ecx; jmp 12; mov $0x8001e471,%ecx;
    // xor %eax,%eax; test %rsi,%rsi; sete %al; imul %rcx,%rax; ret
    (
        "4883ff057707b98de401f0eb05b971e4018031c04885f60f94c0480fafc1c3",
        &[
            "if (rdi > 5) return (uint8_t)(rsi == 0) * 0x8001e471;",
            "return (uint8_t)(rsi == 0) * 0xf001e48d;",
        ],
        &[
            "if (rdi > 5) return (uint8_t)(rsi == 0) * (uint64_t)0x8001e471;",
            "return (uint8_t)(rsi == 0) * (uint64_t)0xf001e48d;",
        ],
    ),
    // two.s.ld32.cmpb: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; cmp %rcx,%rax; setb %al; movzbl %al,%eax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024839c80f92c00fb6c0c3",
        &[
            "if (rdi > 5) return (uint64_t)(*rdx < 0x1e471);",
            "return (uint64_t)(*rdx < 0x1e48d);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(*rdx < (uint64_t)0x1e471);",
            "return (uint64_t)(*rdx < (uint64_t)0x1e48d);",
        ],
    ),
    // two.s.ld32.cmpl: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; cmp %rcx,%rax; setl %al; movzbl %al,%eax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024839c80f9cc00fb6c0c3",
        &[
            "if (rdi > 5) return (uint64_t)((int64_t)*rdx < (int64_t)0x1e471);",
            "return (uint64_t)((int64_t)*rdx < (int64_t)0x1e48d);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)((int64_t)*rdx < (int64_t)(uint64_t)0x1e471);",
            "return (uint64_t)((int64_t)*rdx < (int64_t)(uint64_t)0x1e48d);",
        ],
    ),
    // two.s.ld32.cmpe: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; cmp %rcx,%rax; sete %al; movzbl %al,%eax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024839c80f94c00fb6c0c3",
        &[
            "if (rdi > 5) return (uint64_t)(*rdx == 0x1e471);",
            "return (uint64_t)(*rdx == 0x1e48d);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(*rdx == (uint64_t)0x1e471);",
            "return (uint64_t)(*rdx == (uint64_t)0x1e48d);",
        ],
    ),
    // two.s.ld32.cmpa: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; cmp %rax,%rcx; setb %al; movzbl %al,%eax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024839c10f92c00fb6c0c3",
        &[
            "if (rdi > 5) return (uint64_t)(0x1e471 < *rdx);",
            "return (uint64_t)(0x1e48d < *rdx);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)((uint64_t)0x1e471 < *rdx);",
            "return (uint64_t)((uint64_t)0x1e48d < *rdx);",
        ],
    ),
    // two.s.solo.shln: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %rcx,%rax; mov %esi,%ecx; shl %cl,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004889c889f148d3e0c3",
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 << (rsi & 0x3f);",
            "return (uint64_t)0x1e48d << (rsi & 0x3f);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(uint64_t)0x1e471 << (rsi & 0x3f);",
            "return (uint64_t)(uint64_t)0x1e48d << (rsi & 0x3f);",
        ],
    ),
    // two.s.solo.shrn: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %rcx,%rax; mov %esi,%ecx; shr %cl,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004889c889f148d3e8c3",
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 >> (rsi & 0x3f);",
            "return (uint64_t)0x1e48d >> (rsi & 0x3f);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(uint64_t)0x1e471 >> (rsi & 0x3f);",
            "return (uint64_t)(uint64_t)0x1e48d >> (rsi & 0x3f);",
        ],
    ),
    // two.s.solo.sar3: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %rcx,%rax; sar $0x3,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004889c848c1f803c3",
        &[
            "if (rdi > 5) return (uint64_t)((int64_t)0x1e471 >> 3);",
            "return (uint64_t)((int64_t)0x1e48d >> 3);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)((int64_t)(uint64_t)0x1e471 >> 3);",
            "return (uint64_t)((int64_t)(uint64_t)0x1e48d >> 3);",
        ],
    ),
    // two.s.solo.shr3: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %rcx,%rax; shr $0x3,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004889c848c1e803c3",
        &["if (rdi > 5) return 0x1e471 >> 3;", "return 0x1e48d >> 3;"],
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 >> 3;",
            "return (uint64_t)0x1e48d >> 3;",
        ],
    ),
    // two.s.solo.not: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %rcx,%rax; not %rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004889c848f7d0c3",
        &[
            "if (rdi > 5) return 0x1e471 ^ 0xffffffffffffffff;",
            "return 0x1e48d ^ 0xffffffffffffffff;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x1e471 ^ 0xffffffffffffffff;",
            "return (uint64_t)0x1e48d ^ 0xffffffffffffffff;",
        ],
    ),
    // two.s.solo.neg: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %rcx,%rax; neg %rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004889c848f7d8c3",
        &["if (rdi > 5) return 0 - 0x1e471;", "return 0 - 0x1e48d;"],
        &[
            "if (rdi > 5) return 0 - (uint64_t)0x1e471;",
            "return 0 - (uint64_t)0x1e48d;",
        ],
    ),
    // two.u.solo.not: cmp $0x5,%rdi; ja d; mov $0xf001e48d,%ecx; jmp 12; mov $0x8001e471,%ecx;
    // mov %rcx,%rax; not %rax; ret
    (
        "4883ff057707b98de401f0eb05b971e401804889c848f7d0c3",
        &[
            "if (rdi > 5) return 0x8001e471 ^ 0xffffffffffffffff;",
            "return 0xf001e48d ^ 0xffffffffffffffff;",
        ],
        &[
            "if (rdi > 5) return (uint64_t)0x8001e471 ^ 0xffffffffffffffff;",
            "return (uint64_t)0xf001e48d ^ 0xffffffffffffffff;",
        ],
    ),
    // two.s.solo.subk_lts: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // sub $0x20000,%rcx; cmp $0xa,%rcx; setl %al; movzbl %al,%eax; ret
    (
        "4883ff057707b98de40100eb05b971e401004881e9000002004883f90a0f9cc00fb6c0c3",
        &[
            "if (rdi > 5) return (uint64_t)((int64_t)(0x1e471 - 0x20000) < 0xa);",
            "return (uint64_t)((int64_t)(0x1e48d - 0x20000) < 0xa);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)((int64_t)((uint64_t)0x1e471 - 0x20000) < 0xa);",
            "return (uint64_t)((int64_t)((uint64_t)0x1e48d - 0x20000) < 0xa);",
        ],
    ),
    // two.s.solo.mul32k: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // imul $0x10003,%ecx,%eax; ret
    (
        "4883ff057707b98de40100eb05b971e4010069c103000100c3",
        &[
            "if (rdi > 5) return (uint64_t)((uint32_t)0x1e471 * 0x10003);",
            "return (uint64_t)((uint32_t)0x1e48d * 0x10003);",
        ],
        &[],
    ),
    // two.u.solo.add32k: cmp $0x5,%rdi; ja d; mov $0xf001e48d,%ecx; jmp 12; mov
    // $0x8001e471,%ecx; lea 0x7f000005(%rcx),%eax; ret
    (
        "4883ff057707b98de401f0eb05b971e401808d810500007fc3",
        &[
            "if (rdi > 5) return (uint64_t)(uint32_t)(0x8001e471 + 0x7f000005);",
            "return (uint64_t)(uint32_t)(0xf001e48d + 0x7f000005);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(uint32_t)((uint64_t)0x8001e471 + 0x7f000005);",
            "return (uint64_t)(uint32_t)((uint64_t)0xf001e48d + 0x7f000005);",
        ],
    ),
    // two.s.solo.neg32: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // %ecx,%eax; neg %eax; ret
    (
        "4883ff057707b98de40100eb05b971e4010089c8f7d8c3",
        &[
            "if (rdi > 5) return (uint64_t)(0 - (uint32_t)0x1e471);",
            "return (uint64_t)(0 - (uint32_t)0x1e48d);",
        ],
        &[],
    ),
    // two.s.solo.zx8: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx;
    // movzbl %cl,%eax; ret
    (
        "4883ff057707b98de40100eb05b971e401000fb6c1c3",
        &["if (rdi > 5) return 0x71;", "return 0x8d;"],
        &[],
    ),
    // two.s.solo.cmov: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; test
    // %rsi,%rsi; mov %rsi,%rax; cmovne %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401004885f64889f0480f45c1c3",
        &[
            "if (rdi > 5) return rsi != 0 ? 0x1e471 : rsi;",
            "return rsi != 0 ? 0x1e48d : rsi;",
        ],
        &[
            "if (rdi > 5) return rsi != 0 ? (uint64_t)0x1e471 : rsi;",
            "return rsi != 0 ? (uint64_t)0x1e48d : rsi;",
        ],
    ),
    // two.s.ld32.add32: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; add %ecx,%eax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b0201c8c3",
        &[
            "if (rdi > 5) return (uint64_t)(*rdx + (uint32_t)0x1e471);",
            "return (uint64_t)(*rdx + (uint32_t)0x1e48d);",
        ],
        &[],
    ),
    // two.s.ld32.mul32: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; imul %ecx,%eax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b020fafc1c3",
        &[
            "if (rdi > 5) return (uint64_t)(*rdx * (uint32_t)0x1e471);",
            "return (uint64_t)(*rdx * (uint32_t)0x1e48d);",
        ],
        &[],
    ),
    // zero_neg.subk: cmp $0x5,%rdi; ja a; xor %ecx,%ecx; jmp 11; mov $0xffffffffffffffff,%rcx;
    // lea -0x20000(%rcx),%rax; ret
    (
        "4883ff05770431c9eb0748c7c1ffffffff488d810000feffc3",
        &[
            "if (rdi > 5) return 0xffffffffffffffff - 0x20000;",
            "return 0 - 0x20000;",
        ],
        &[
            "if (rdi > 5) return 0xffffffffffffffff - 0x20000;",
            "return (uint64_t)0 - 0x20000;",
        ],
    ),
    // zero_one.shl20: cmp $0x5,%rdi; ja a; xor %ecx,%ecx; jmp f; mov $0x1,%ecx; mov %rcx,%rax;
    // shl $0x14,%rax; ret
    (
        "4883ff05770431c9eb05b9010000004889c848c1e014c3",
        &["if (rdi > 5) return 1 << 0x14;", "return 0 << 0x14;"],
        &[
            "if (rdi > 5) return (uint64_t)1 << 0x14;",
            "return (uint64_t)0 << 0x14;",
        ],
    ),
    // const_reg.subksar: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 10; mov %rsi,%rcx; lea
    // -0x20000(%rcx),%rax; sar $0x4,%rax; ret
    (
        "4883ff057707b98de40100eb034889f1488d810000feff48c1f804c3",
        &[
            "if (rdi > 5) return (uint64_t)((int64_t)(rsi - 0x20000) >> 4);",
            "return (uint64_t)((int64_t)(0x1e48d - 0x20000) >> 4);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)((int64_t)(rsi - 0x20000) >> 4);",
            "return (uint64_t)((int64_t)((uint64_t)0x1e48d - 0x20000) >> 4);",
        ],
    ),
    // const_reg.subkcmp: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 10; mov %rsi,%rcx; lea
    // -0x20000(%rcx),%rax; cmp %rsi,%rax; setb %al; movzbl %al,%eax; ret
    (
        "4883ff057707b98de40100eb034889f1488d810000feff4839f00f92c00fb6c0c3",
        &[
            "if (rdi > 5) return (uint64_t)(rsi - 0x20000 < rsi);",
            "return (uint64_t)(0x1e48d - 0x20000 < rsi);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(rsi - 0x20000 < rsi);",
            "return (uint64_t)((uint64_t)0x1e48d - 0x20000 < rsi);",
        ],
    ),
    // const_reg.subk: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 10; mov %rsi,%rcx; lea
    // -0x20000(%rcx),%rax; ret
    (
        "4883ff057707b98de40100eb034889f1488d810000feffc3",
        &[
            "if (rdi > 5) return rsi - 0x20000;",
            "return 0x1e48d - 0x20000;",
        ],
        &[
            "if (rdi > 5) return rsi - 0x20000;",
            "return (uint64_t)0x1e48d - 0x20000;",
        ],
    ),
    // const_reg.8b: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 10; mov %rsi,%rcx; movzbl
    // (%rdx),%eax; sub %cl,%al; movzbl %al,%eax; ret
    (
        "4883ff057707b98de40100eb034889f10fb60228c80fb6c0c3",
        &[
            "if (rdi > 5) return (uint64_t)(uint8_t)(*rdx - rsi);",
            "return (uint64_t)(uint8_t)(*rdx - 0x1e48d);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(uint8_t)(*rdx - rsi);",
            "return (uint64_t)(uint8_t)(*rdx - (uint64_t)0x1e48d);",
        ],
    ),
    // const_reg.16w: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 10; mov %rsi,%rcx; movzwl
    // (%rdx),%eax; add %cx,%ax; movzwl %ax,%eax; ret
    (
        "4883ff057707b98de40100eb034889f10fb7026601c80fb7c0c3",
        &[
            "if (rdi > 5) return (uint64_t)(uint16_t)(*rdx + rsi);",
            "return (uint64_t)(uint16_t)(*rdx + 0x1e48d);",
        ],
        &[
            "if (rdi > 5) return (uint64_t)(uint16_t)(*rdx + rsi);",
            "return (uint64_t)(uint16_t)(*rdx + (uint64_t)0x1e48d);",
        ],
    ),
    // selq.add: mov $0x99,%rcx; mov $0x1e471,%r9; test %rsi,%rsi; cmovne %r9,%rcx; mov
    // (%rdx),%eax; add %rcx,%rax; ret
    (
        "48c7c19900000049c7c171e401004885f6490f45c98b024801c8c3",
        &["return (uint64_t)*rdx + (uint64_t)(rsi != 0 ? 0x1e471 : 0x99);"],
        &[],
    ),
    // set1.shl20: xor %ecx,%ecx; test %rsi,%rsi; sete %cl; mov %rcx,%rax; shl $0x14,%rax; ret
    (
        "31c94885f60f94c14889c848c1e014c3",
        &["return (uint64_t)(uint8_t)(rsi == 0) << 0x14;"],
        &[],
    ),
];

const WAYS: &[Case] = &[
    // byte: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov $0x7,%cl;
    // mov (%rdx),%eax; lea (%rcx,%rax,4),%rax; ret
    (
        "4883ff057707b98de40100eb05b971e40100b1078b02488d0481c3",
        &[
            "if (rdi > 5) return ((0x1e471 & 0xffffffffffffff00) | 7) + (uint64_t)*rdx * 4;",
            "return ((0x1e48d & 0xffffffffffffff00) | 7) + (uint64_t)*rdx * 4;",
        ],
        &[
            "if (rdi > 5) return (((uint64_t)0x1e471 & 0xffffffffffffff00) | 7) + (uint64_t)*rdx * 4;",
            "return (((uint64_t)0x1e48d & 0xffffffffffffff00) | 7) + (uint64_t)*rdx * 4;",
        ],
    ),
    // three: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 1f; cmp $0x9,%rdi; ja 1a; mov
    // $0x1e471,%ecx; jmp 1f; mov $0x1e455,%ecx; mov (%rdx),%eax; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb124883ff097707b971e40100eb05b955e401008b024801c8c3",
        &[
            "if (rdi <= 5) return *rdx + 0x1e48d;",
            "if (rdi > 9) return *rdx + 0x1e455;",
            "return *rdx + 0x1e471;",
        ],
        &[
            "if (rdi <= 5) return *rdx + (uint64_t)0x1e48d;",
            "if (rdi > 9) return *rdx + (uint64_t)0x1e455;",
            "return *rdx + (uint64_t)0x1e471;",
        ],
    ),
    // shr40: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 10; mov %rsi,%rcx; mov %rcx,%rax; shr
    // $0x28,%rax; ret
    (
        "4883ff057707b98de40100eb034889f14889c848c1e828c3",
        &[
            "if (rdi > 5) return rsi >> 0x28;",
            "return 0x1e48d >> 0x28;",
        ],
        &[
            "if (rdi > 5) return rsi >> 0x28;",
            "return (uint64_t)0x1e48d >> 0x28;",
        ],
    ),
    // longsum: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; mov 0x4(%rdx),%esi; add %rcx,%rax; add %rsi,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b028b72044801c84801f0c3",
        &[
            "if (rdi > 5) return rdx->field_0 + 0x1e471 + rdx->field_4;",
            "return rdx->field_0 + 0x1e48d + rdx->field_4;",
        ],
        &[
            "if (rdi > 5) return rdx->field_0 + (uint64_t)0x1e471 + rdx->field_4;",
            "return rdx->field_0 + (uint64_t)0x1e48d + rdx->field_4;",
        ],
    ),
    // longsum64: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; mov
    // (%rdx),%eax; add %rsi,%rax; add %rcx,%rax; ret
    (
        "4883ff057707b98de40100eb05b971e401008b024801f04801c8c3",
        &[
            "if (rdi > 5) return *rdx + rsi + 0x1e471;",
            "return *rdx + rsi + 0x1e48d;",
        ],
        &[
            "if (rdi > 5) return *rdx + rsi + (uint64_t)0x1e471;",
            "return *rdx + rsi + (uint64_t)0x1e48d;",
        ],
    ),
    // flag: cmp $0x5,%rdi; ja 10; xor %ecx,%ecx; test %rsi,%rsi; sete %cl; jmp 13; mov
    // %rsi,%rcx; mov (%rdx),%eax; sub %rcx,%rax; ret
    (
        "4883ff05770a31c94885f60f94c1eb034889f18b024829c8c3",
        &[
            "if (rdi > 5) return *rdx - rsi;",
            "return *rdx - ((uint64_t)(uint8_t)(rsi == 0));",
        ],
        &[],
    ),
    // flagshl: cmp $0x5,%rdi; ja 10; xor %ecx,%ecx; test %rsi,%rsi; sete %cl; jmp 13; mov
    // %rsi,%rcx; mov %rcx,%rax; shl $0x28,%rax; ret
    (
        "4883ff05770a31c94885f60f94c1eb034889f14889c848c1e028c3",
        &[
            "if (rdi > 5) return rsi << 0x28;",
            "return ((uint64_t)(uint8_t)(rsi == 0)) << 0x28;",
        ],
        &[],
    ),
    // loop: mov $0x1e48d,%ecx; test %rsi,%rsi; je 12; mov %rsi,%rcx; dec %rsi; jne a; mov
    // (%rdx),%eax; add %rcx,%rax; ret
    (
        "b98de401004885f674084889f148ffce75f88b024801c8c3",
        &["if (rsi == 0) return *rdx + 0x1e48d;", "return *rdx + v1;"],
        &[
            "if (rsi == 0) return *rdx + (uint64_t)0x1e48d;",
            "return *rdx + v1;",
        ],
    ),
    // zeroed: xor %ecx,%ecx; cmp $0x5,%rdi; ja b; mov %rsi,%rcx; mov (%rdx),%eax; shl
    // $0x20,%rcx; add %rcx,%rax; ret
    (
        "31c94883ff0577034889f18b0248c1e1204801c8c3",
        &[
            "if (rdi > 5) return *rdx + (0 << 0x20);",
            "return *rdx + (rsi << 0x20);",
        ],
        &[
            "if (rdi > 5) return *rdx + ((uint64_t)0 << 0x20);",
            "return *rdx + (rsi << 0x20);",
        ],
    ),
    // own_zero: cmp $0x5,%rdi; ja c; mov %esi,%ecx; xor %esi,%ecx; jmp f; mov %rsi,%rcx; mov
    // (%rdx),%eax; sub %rax,%rcx; mov %rcx,%rax; ret
    (
        "4883ff05770689f131f1eb034889f18b024829c14889c8c3",
        &["if (rdi > 5) return rsi - *rdx;", "return 0 - *rdx;"],
        &[
            "if (rdi > 5) return rsi - *rdx;",
            "return (uint64_t)0 - *rdx;",
        ],
    ),
];

const A64: &[Case] = &[
    // a_add: cmp x0,; b.hi 10; mov w3,; b 14; mov w3,; ldr w0, [x2]; add x0, x0, x3; ret
    (
        "1f1400f16800005403c9835202000014e3c88352400040b90000038bc0035fd6",
        &["if (x0 > 5) return *x2 + 0x1e47;", "return *x2 + 0x1e48;"],
        &[
            "if (x0 > 5) return *x2 + (uint64_t)0x1e47;",
            "return *x2 + (uint64_t)0x1e48;",
        ],
    ),
    // a_shl: cmp x0,; b.hi 10; mov w3,; b 14; mov x3, x1; lsl x0, x3,; ret
    (
        "1f1400f16800005403c9835202000014e30301aa60ac6cd3c0035fd6",
        &["if (x0 > 5) return x1 << 0x14;", "return 0x1e48 << 0x14;"],
        &[
            "if (x0 > 5) return x1 << 0x14;",
            "return (uint64_t)0x1e48 << 0x14;",
        ],
    ),
    // a_addshl: cmp x0,; b.hi 10; mov w3,; b 14; mov x3, x1; ldr w0, [x2]; add x0, x0, x3,
    // lsl; ret
    (
        "1f1400f16800005403c9835202000014e30301aa400040b90050038bc0035fd6",
        &[
            "if (x0 > 5) return *x2 + (x1 << 0x14);",
            "return *x2 + (0x1e48 << 0x14);",
        ],
        &[
            "if (x0 > 5) return *x2 + (x1 << 0x14);",
            "return *x2 + ((uint64_t)0x1e48 << 0x14);",
        ],
    ),
    // a_madd: cmp x0,; b.hi 10; mov w3,; b 14; mov w3,; ldr w0, [x2]; mul x0, x0, x3; ret
    (
        "1f1400f16800005403c9835202000014e3c88352400040b9007c039bc0035fd6",
        &["if (x0 > 5) return *x2 * 0x1e47;", "return *x2 * 0x1e48;"],
        &[
            "if (x0 > 5) return *x2 * (uint64_t)0x1e47;",
            "return *x2 * (uint64_t)0x1e48;",
        ],
    ),
    // a_add32: cmp x0,; b.hi 10; mov w3,; b 14; mov w3,; ldr w0, [x2]; add w0, w0, w3; ret
    (
        "1f1400f16800005403c9835202000014e3c88352400040b90000030bc0035fd6",
        &[
            "if (x0 > 5) return (uint64_t)(*x2 + (uint32_t)0x1e47);",
            "return (uint64_t)(*x2 + (uint32_t)0x1e48);",
        ],
        &[],
    ),
    // a_ldrh: cmp x0,; b.hi 10; mov w3,; b 14; mov w3,; ldrh w0, [x2]; add x0, x0, x3; ret
    (
        "1f1400f16800005403c9835202000014e3c88352400040790000038bc0035fd6",
        &["if (x0 > 5) return *x2 + 0x1e47;", "return *x2 + 0x1e48;"],
        &[
            "if (x0 > 5) return *x2 + (uint64_t)0x1e47;",
            "return *x2 + (uint64_t)0x1e48;",
        ],
    ),
    // a_lslv: cmp x0,; b.hi 10; mov w1,; b 14; mov w1,; lsl x0, x1, x2; ret. The
    // text gives a shift by a count of the full width to a helper.
    (
        "1f1400f16800005401c9835202000014e1c883522020c29ac0035fd6",
        &[
            "if (x0 > 5) return __shift_left64(0x1e47, x2 & 0x3f);",
            "return __shift_left64(0x1e48, x2 & 0x3f);",
        ],
        &[
            "if (x0 > 5) return __shift_left64((uint64_t)0x1e47, x2 & 0x3f);",
            "return __shift_left64((uint64_t)0x1e48, x2 & 0x3f);",
        ],
    ),
];

const NONE: &[&str] = &[
    // one_block: mov $0x1e48d,%ecx; mov (%rdx),%eax; add %rcx,%rax; ret
    "b98de401008b024801c8c3",
    // same_ways: mov $0x1e48d,%ecx; cmp $0x5,%rdi; ja e; mov %rdi,(%rsi); mov (%rdx),%eax; add
    // %rcx,%rax; ret
    "b98de401004883ff05770348893e8b024801c8c3",
    // plain: cmp $0x5,%rdi; ja d; mov $0x1e48d,%eax; jmp 12; mov $0x1e471,%eax; ret
    "4883ff057707b88de40100eb05b871e40100c3",
    // both_vary: cmp $0x5,%rdi; ja b; mov %rsi,%rcx; jmp e; mov %rdi,%rcx; mov (%rdx),%eax;
    // add %rcx,%rax; ret
    "4883ff0577054889f1eb034889f98b024801c8c3",
    // branched: cmp $0x5,%rdi; ja d; mov $0x1e48d,%ecx; jmp 12; mov $0x1e471,%ecx; test
    // %rsi,%rsi; je 1d; mov (%rdx),%eax; add %rcx,%rax; ret; xor %eax,%eax; ret
    "4883ff057707b98de40100eb05b971e401004885f674068b024801c8c331c0c3",
];
