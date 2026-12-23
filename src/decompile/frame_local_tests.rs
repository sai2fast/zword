//! x86-64 frame locals (bits 125 and 126), from instruction bytes.

use super::frame_stack_tests::{Named, block, has, run_with};
use super::profile::{self, SemanticProfile};

const PUSH_RBP: &[u8] = &[0x55];
const SET_RBP: &[u8] = &[0x48, 0x89, 0xe5]; // mov rbp, rsp
const POP_RBP: &[u8] = &[0x5d];
const RET: &[u8] = &[0xc3];

fn text(instructions: &[&[u8]], dispatcher: &'static SemanticProfile) -> String {
    let graph = block("elf", instructions);
    let source = Named {
        format: "elf",
        names: &[],
    };
    let output = run_with(&graph, dispatcher, &source);
    output.decompilation.text()
}

/// The text before bit 126 and with it; the status is the same.
fn texts(instructions: &[&[u8]]) -> (String, String) {
    named_texts(&[], instructions)
}

/// `texts`, with the names of the callees `[0xe8, k]` stands for.
fn named_texts(names: &'static [&'static str], instructions: &[&[u8]]) -> (String, String) {
    let graph = block("elf", instructions);
    let source = Named {
        format: "elf",
        names,
    };
    let before = run_with(&graph, profile::before_frame_effect_operands(), &source);
    let after = run_with(&graph, profile::current(), &source);
    assert!(!before.profile.has_frame_effect_operands());
    assert!(after.profile.has_frame_effect_operands());
    assert_eq!(before.decompilation.status, after.decompilation.status);
    (before.decompilation.text(), after.decompilation.text())
}

#[test]
fn a_divisor_read_from_the_frame_is_the_named_slot() {
    let (before, after) = texts(&[
        PUSH_RBP,
        SET_RBP,
        &[0x48, 0x89, 0x7d, 0xe8],                // mov [rbp-0x18], rdi
        &[0x48, 0xc7, 0x45, 0xf0, 0x03, 0, 0, 0], // mov qword [rbp-0x10], 3
        &[0x48, 0x8b, 0x45, 0xe8],                // mov rax, [rbp-0x18]
        &[0xba, 0, 0, 0, 0],                      // mov edx, 0
        &[0x48, 0xf7, 0x75, 0xf0],                // div qword [rbp-0x10]
        &[0x48, 0x89, 0xd0],                      // mov rax, rdx
        POP_RBP,
        RET,
    ]);
    // Before, the divide's operand keeps the whole frame as memory.
    assert!(before.contains("(rsp - 8 - 0x10)"), "{before}");
    has(&after, "uint64_t var_10;");
    has(&after, "var_10 = 3;");
    has(
        &after,
        "return (uint64_t)((uint64_t)rdi % (uint64_t)(var_10));",
    );
    assert!(!after.contains("rsp"), "{after}");
    // The names of bit 125 change nothing here.
    assert_eq!(
        text(
            &[
                PUSH_RBP,
                SET_RBP,
                &[0x48, 0x89, 0x7d, 0xe8],
                &[0x48, 0xc7, 0x45, 0xf0, 0x03, 0, 0, 0],
                &[0x48, 0x8b, 0x45, 0xe8],
                &[0xba, 0, 0, 0, 0],
                &[0x48, 0xf7, 0x75, 0xf0],
                &[0x48, 0x89, 0xd0],
                POP_RBP,
                RET,
            ],
            profile::before_frame_local_names(),
        ),
        before
    );
}

#[test]
fn a_frame_operand_read_before_any_store_keeps_the_frame_as_memory() {
    // The divisor's slot is never stored: C would read an uninitialised
    // variable, so the frame is decided as before the bit.
    let (before, after) = texts(&[
        PUSH_RBP,
        SET_RBP,
        &[0x48, 0x89, 0x7d, 0xe8], // mov [rbp-0x18], rdi
        &[0x48, 0x8b, 0x45, 0xe8], // mov rax, [rbp-0x18]
        &[0xba, 0, 0, 0, 0],       // mov edx, 0
        &[0x48, 0xf7, 0x75, 0xf0], // div qword [rbp-0x10]
        &[0x48, 0x89, 0xd0],       // mov rax, rdx
        POP_RBP,
        RET,
    ]);
    assert_eq!(before, after);
    assert!(after.contains("(rsp - 8 - 0x10)"), "{after}");
}

#[test]
fn a_frame_operand_of_another_width_keeps_the_frame_as_memory() {
    // The slot is stored at 64 bits and divided by at 32: no one slot of
    // the operand's width holds what the divide reads.
    let (before, after) = texts(&[
        PUSH_RBP,
        SET_RBP,
        &[0x89, 0x7d, 0xec],                      // mov [rbp-0x14], edi
        &[0x48, 0xc7, 0x45, 0xf0, 0x03, 0, 0, 0], // mov qword [rbp-0x10], 3
        &[0x8b, 0x45, 0xec],                      // mov eax, [rbp-0x14]
        &[0xba, 0, 0, 0, 0],                      // mov edx, 0
        &[0xf7, 0x75, 0xf0],                      // div dword [rbp-0x10]
        &[0x89, 0xd0],                            // mov eax, edx
        POP_RBP,
        RET,
    ]);
    assert_eq!(before, after);
}

#[test]
fn an_integer_converted_from_the_frame_is_the_named_slot() {
    let (before, after) = texts(&[
        PUSH_RBP,
        SET_RBP,
        &[0x48, 0x89, 0x7d, 0xf8],             // mov [rbp-8], rdi
        &[0xf2, 0x48, 0x0f, 0x2a, 0x45, 0xf8], // cvtsi2sd xmm0, qword [rbp-8]
        POP_RBP,
        RET,
    ]);
    assert!(before.contains("(rsp - 8 - 8)"), "{before}");
    assert!(after.contains("src=var_8"), "{after}");
    assert!(!after.contains("rsp"), "{after}");
}

#[test]
fn an_integer_a_prototype_points_to_is_declared_though_never_read() {
    // `int status; waitpid(-1, &status, 0);` with status never read: the
    // prototype's `int *` sizes the object at the frame address.
    let (before, after) = named_texts(
        &["waitpid"],
        &[
            PUSH_RBP,
            SET_RBP,
            &[0x48, 0x83, 0xec, 0x10],       // sub rsp, 0x10
            &[0x48, 0x8d, 0x45, 0xfc],       // lea rax, [rbp-4]
            &[0x48, 0x89, 0xc6],             // mov rsi, rax
            &[0xbf, 0xff, 0xff, 0xff, 0xff], // mov edi, -1
            &[0xba, 0, 0, 0, 0],             // mov edx, 0
            &[0xe8, 0],                      // call waitpid
            &[0xc9],                         // leave
            RET,
        ],
    );
    assert!(before.contains("rsp - 0xc"), "{before}");
    has(&after, "uint32_t var_4;");
    assert!(after.contains("waitpid(0xffffffff, &var_4, 0)"), "{after}");
}

#[test]
fn an_integer_pointer_that_may_start_an_array_declares_nothing() {
    // `int fds[2]; pipe(fds); return fds[1];`: the prototype points to an
    // `int`, and nothing else starts where one `int` would end.
    let (before, after) = named_texts(
        &["pipe"],
        &[
            PUSH_RBP,
            SET_RBP,
            &[0x48, 0x83, 0xec, 0x10], // sub rsp, 0x10
            &[0x48, 0x8d, 0x45, 0xf8], // lea rax, [rbp-8]
            &[0x48, 0x89, 0xc7],       // mov rdi, rax
            &[0xe8, 0],                // call pipe
            &[0x8b, 0x45, 0xfc],       // mov eax, [rbp-4]
            &[0xc9],                   // leave
            RET,
        ],
    );
    assert_eq!(before, after);
    assert!(after.contains("pipe(rsp - 0x10)"), "{after}");
}

#[test]
fn a_reused_slot_with_one_width_in_memory_names_no_width() {
    // GCC -Os reads a 16-bit spill back at 32 bits, together with the two
    // bytes of the next slot. The 32-bit width overlaps that slot, so it
    // stays memory; the 16-bit store it reads must then stay memory too,
    // not become a `local_4` the load never sees.
    let text = text(
        &[
            &[0x66, 0x89, 0x7c, 0x24, 0xfc], // mov word [rsp-4], di
            &[0x66, 0x89, 0x74, 0x24, 0xfe], // mov word [rsp-2], si
            &[0x66, 0x8b, 0x54, 0x24, 0xfe], // mov dx, word [rsp-2]
            &[0x8b, 0x44, 0x24, 0xfc],       // mov eax, dword [rsp-4]
            &[0x01, 0xd0],                   // add eax, edx
            RET,
        ],
        profile::current(),
    );
    has(&text, "*(uint16_t*)(rsp - 4) = rdi;");
    assert!(text.contains("return *(uint32_t*)(rsp - 4) + "), "{text}");
    assert!(!text.contains("local_4"), "{text}");
}

#[test]
fn a_reused_slot_whose_widths_all_stand_alone_keeps_its_names() {
    // The widths hold separate values and overlap no other slot.
    let text = text(
        &[
            &[0x66, 0x89, 0x7c, 0x24, 0xf8], // mov word [rsp-8], di
            &[0x0f, 0xb7, 0x44, 0x24, 0xf8], // movzx eax, word [rsp-8]
            &[0x89, 0x74, 0x24, 0xf8],       // mov dword [rsp-8], esi
            &[0x03, 0x44, 0x24, 0xf8],       // add eax, dword [rsp-8]
            RET,
        ],
        profile::current(),
    );
    has(&text, "local_8_16 = rdi;");
    has(&text, "local_8_32 = rsi;");
    assert!(!text.contains("rsp"), "{text}");
}
