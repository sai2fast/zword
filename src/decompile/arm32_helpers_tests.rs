//! Calls of the run-time helpers of 32-bit ARM code (`arm32_helpers`). The
//! expected lists are those of the Arm run-time ABI (IHI 0043).

use super::arm32_helpers::named;
use super::entry_registers_tests::Piece::{self, Call, Code, Jump};
use super::entry_registers_tests::{ARM, Program};
use super::profile::{self, SemanticProfile};
use super::{Decompilation, DecompilationStatus};

const PUSH: Piece = Code(&[0x10, 0x40, 0x2d, 0xe9]); // push {r4, lr}
const POP: Piece = Code(&[0x10, 0x80, 0xbd, 0xe8]); // pop {r4, pc}
const RETURN: Piece = Code(&[0x1e, 0xff, 0x2f, 0xe1]); // bx lr

/// A callee that writes R0 to R3 and reads R0 alone, so that its code does not
/// show the list its name gives.
const CALLEE: &[Piece] = &[
    Code(&[0x01, 0x10, 0x80, 0xe2]), // add r1, r0, #1
    Code(&[0x02, 0x20, 0x80, 0xe2]), // add r2, r0, #2
    Code(&[0x03, 0x30, 0x80, 0xe2]), // add r3, r0, #3
    RETURN,
];

/// f0 with the code `caller`, and the functions it calls by these names.
fn answer(caller: &[Piece], callees: &[&str], profile: &'static SemanticProfile) -> Decompilation {
    let mut functions = vec![caller];
    functions.resize(1 + callees.len(), CALLEE);
    let name = |number| match number {
        0 => "f0".to_owned(),
        _ => callees[number as usize - 1].to_owned(),
    };
    Program::named(ARM, &functions, name).answer(0, profile)
}

fn text(caller: &[Piece], callees: &[&str]) -> String {
    let answer = answer(caller, callees, profile::current());
    let text = answer.text();
    let status = answer.status;
    assert_eq!(status, DecompilationStatus::Complete, "{text}");
    text
}

fn shows(text: &str, parts: &[&str]) {
    for part in parts {
        assert!(text.contains(part), "{part}: {text}");
    }
}

/// `(a % b) * c`, 64 bits wide: the remainder goes from R2 and R3 to R0 and R1.
const REMAINDER_MOVED: &[Piece] = &[
    PUSH,
    Call(1),
    Code(&[0x02, 0x00, 0xa0, 0xe1]), // mov r0, r2
    Code(&[0x03, 0x10, 0xa0, 0xe1]), // mov r1, r3
    Code(&[0x05, 0x20, 0xa0, 0xe3]), // mov r2, #5
    Code(&[0x00, 0x30, 0xa0, 0xe3]), // mov r3, #0
    Call(2),
    POP,
];

#[test]
fn a_64_bit_remainder_is_a_result_and_an_argument() {
    let text = text(REMAINDER_MOVED, &["__aeabi_uldivmod", "__aeabi_lmul"]);
    let division = "__aeabi_uldivmod(arm_r0, arm_r1, arm_r2, arm_r3);";
    shows(&text, &[division, "__result_arm_r2()", "__result_arm_r3()"]);
    shows(&text, &["__aeabi_lmul(v", ", 5, 0)"]);
}

/// `a % b`, 64 bits wide: the function itself moves R3 to R1, so that is not what
/// the call left there.
#[test]
fn a_64_bit_remainder_handed_on_has_two_halves() {
    let remainder = [&REMAINDER_MOVED[..4], &[POP]].concat();
    let whole = answer(&remainder, &["__aeabi_uldivmod"], profile::current());
    let text = whole.text();
    assert_eq!(whole.status, DecompilationStatus::Partial, "{text}");
    let half = "/* arm_r1 = v2: may be the second half of the result */";
    shows(&text, &["v2 = __result_arm_r3();", half]);

    let before = answer(
        &remainder,
        &["__aeabi_uldivmod"],
        profile::arm32_outputs_027(),
    );
    assert!(!before.text().contains("arm_r1 ="), "{}", before.text());
}

/// A caller that uses R1 says that both halves are the result.
#[test]
fn a_64_bit_remainder_that_a_caller_reads_is_a_pair() {
    let remainder = [&REMAINDER_MOVED[..4], &[POP]].concat();
    let caller = [
        PUSH,
        Call(0),
        Code(&[0x01, 0x00, 0xa0, 0xe1]), // mov r0, r1
        POP,
    ];
    let name = |number| ["f0", "__aeabi_uldivmod", "f2"][number as usize].to_owned();
    let functions: [&[Piece]; 3] = [&remainder, CALLEE, &caller];
    let text = Program::named(ARM, &functions, name).text(0);
    shows(&text, &["uint64_t f0(", "(uint64_t)v2 << 32"]);
}

/// `r = a % b; if (*p) { *p = r; r = a % b; } return r;`: each path has the
/// remainder of its own division in R1.
#[test]
fn the_remainders_of_two_divisions_meet_at_the_return() {
    const MOVED: Piece = Code(&[0x01, 0x00, 0xa0, 0xe1]); // mov r0, r1
    let caller = [
        Code(&[0x70, 0x40, 0x2d, 0xe9]), // push {r4, r5, r6, lr}
        Code(&[0x02, 0x40, 0xa0, 0xe1]), // mov r4, r2
        Code(&[0x01, 0x50, 0xa0, 0xe1]), // mov r5, r1
        Call(1),
        Code(&[0x00, 0x30, 0x94, 0xe5]), // ldr r3, [r4]
        MOVED,
        Code(&[0x00, 0x00, 0x53, 0xe3]), // cmp r3, #0
        Code(&[0x02, 0x00, 0x00, 0x0a]), // beq the return
        Code(&[0x00, 0x10, 0x84, 0xe5]), // str r1, [r4]
        Call(1),
        MOVED,
        Code(&[0x70, 0x80, 0xbd, 0xe8]), // pop {r4, r5, r6, pc}
    ];
    let shown = text(&caller, &["__aeabi_uidivmod"]);
    shows(&shown, &["uint32_t f0("]);
    assert_eq!(shown.matches("= __result_arm_r1();").count(), 2, "{shown}");

    // Before the copy, which both ways then take.
    let to_copy = Code(&[0x01, 0x00, 0x00, 0x0a]);
    let joined = [&caller[..5], &[caller[6], to_copy], &caller[8..]].concat();
    let shown = text(&joined, &["__aeabi_uidivmod"]);
    assert_eq!(shown.matches("= __result_arm_r1();").count(), 2, "{shown}");

    // One way returns the quotient, and may hand on both.
    let quotient = [&caller[..5], &caller[6..]].concat();
    let whole = answer(&quotient, &["__aeabi_uidivmod"], profile::current());
    let shown = whole.text();
    assert_eq!(whole.status, DecompilationStatus::Partial, "{shown}");
}

/// The remainder stays in R1, where the next division has its divisor.
#[test]
fn a_result_left_in_place_is_an_argument() {
    let caller = [
        PUSH,
        Call(1),
        Code(&[0x07, 0x00, 0xa0, 0xe3]), // mov r0, #7
        Call(2),
        POP,
    ];
    let text = text(&caller, &["__aeabi_uidivmod", "__aeabi_uidiv"]);
    shows(&text, &["__aeabi_uidivmod(arm_r0, arm_r1);"]);
    shows(&text, &["= __result_arm_r1();", "__aeabi_uidiv(7, v"]);
}

/// A compiler that knows `f1` keeps its own divisor in R1 over the call.
#[test]
fn a_value_kept_over_a_call_is_the_argument() {
    let caller = [PUSH, Call(1), Call(2), POP];
    let keeps = [Code(&[0x01, 0x00, 0x80, 0xe2]), RETURN]; // add r0, r0, #1
    let name = |number| ["f0", "f1", "__aeabi_idiv"][number as usize].to_owned();
    let text = Program::named(ARM, &[&caller, &keeps, CALLEE], name).text(0);
    shows(&text, &["= f1(arm_r0)", "__aeabi_idiv(v1, arm_r1)"]);
    assert!(!text.contains("__result_arm_r1()"), "{text}");
}

/// What the function has in R2 and R3 is no argument of a helper of two words.
#[test]
fn a_helper_takes_no_more_than_its_words() {
    let caller = [
        PUSH,
        Code(&[0x00, 0x20, 0xa0, 0xe1]), // mov r2, r0
        Code(&[0x01, 0x30, 0xa0, 0xe1]), // mov r3, r1
        Call(1),
        POP,
    ];
    let text = text(&caller, &["__aeabi_fadd"]);
    shows(&text, &["__aeabi_fadd(arm_r0, arm_r1)"]);
}

/// libgcc has both names at one address, and the text shows the first one.
#[test]
fn a_helper_with_another_name_beside_its_own_is_one() {
    let caller = [
        PUSH,
        Code(&[0x00, 0x20, 0xa0, 0xe3]), // mov r2, #0
        Code(&[0x01, 0x31, 0xa0, 0xe3]), // mov r3, #0x40000000
        Call(1),
        POP,
    ];
    let call = "__adddf3(arm_r0, arm_r1, 0, 0x40000000)";
    shows(&text(&caller, &["__adddf3=__aeabi_dadd"]), &[call]);
    let alone = answer(&caller, &["__adddf3"], profile::current()).text();
    assert!(!alone.contains(call), "{alone}");
}

#[test]
fn a_jump_to_a_helper_hands_on_a_remainder() {
    let caller = [
        PUSH,
        Call(1),
        Code(&[0x02, 0x00, 0xa0, 0xe1]), // mov r0, r2
        Code(&[0x03, 0x10, 0xa0, 0xe1]), // mov r1, r3
        Code(&[0x10, 0x40, 0xbd, 0xe8]), // pop {r4, lr}
        Jump(2),
    ];
    let text = text(&caller, &["__aeabi_uldivmod", "__aeabi_ul2d"]);
    shows(&text, &["__result_arm_r2()", "__result_arm_r3()"]);
    assert!(!text.contains("unknown"), "{text}");
}

/// The convention gives R2 up at the first call, and nothing sets it again.
#[test]
fn a_list_with_a_register_that_is_lost_is_not_whole() {
    let caller = [
        PUSH,
        Call(1),
        Code(&[0x00, 0x10, 0xa0, 0xe3]), // mov r1, #0
        Call(2),
        POP,
    ];
    let names = ["__aeabi_idiv", "__aeabi_lmul"];
    let answer = answer(&caller, &names, profile::current());
    let text = answer.text();
    assert_eq!(answer.status, DecompilationStatus::Partial, "{text}");
    shows(&text, &["/* , more arguments unknown */"]);
}

#[test]
fn without_the_name_or_the_profile_nothing_is_named() {
    let helpers = ["__aeabi_uldivmod", "__aeabi_lmul"];
    let before = profile::arm32_outputs_027();
    for (names, profile) in [
        (helpers, before),
        (["divide", "multiply"], before),
        (["divide", "multiply"], profile::current()),
    ] {
        let text = answer(REMAINDER_MOVED, &names, profile).text();
        assert!(!text.contains("__result_arm_r3()"), "{names:?}: {text}");
    }
}

#[test]
fn only_the_names_of_the_run_time_abi_count() {
    let words = |name| named(name).map(|helper| (helper.parameters, helper.further().len()));
    assert_eq!(words("__aeabi_ldivmod"), Some((4, 3)));
    assert_eq!(words("__aeabi_llsl"), Some((3, 1)));
    assert_eq!(words("__aeabi_uidiv"), Some((2, 0)));
    assert_eq!(words("__aeabi_i2d"), Some((1, 1)));
    for name in [
        "uldivmod",
        "__aeabi_idiv0",
        "__aeabi_cdcmple",
        "__aeabi_uldivmod_veneer",
    ] {
        assert_eq!(words(name), None, "{name}");
    }
}
