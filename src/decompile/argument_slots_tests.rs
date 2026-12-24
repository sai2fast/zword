//! Semantic bit 114: the stack arguments of PE i386 and ARM32 functions.
//! Each case is a function given by its instruction bytes, printed under
//! the dispatcher before the bit and under the one with it.

use super::calls::NoCallees;
use super::pipeline::{self, Context, Output};
use super::{DecompilationStatus, profile};
use crate::arm32::ArmMode;
use crate::x86_32_abi::tests::{block, graph};

const ENTRY: u64 = 0x401000;

/// The text before and with the bit, of the blocks `(start, code,
/// successors)`.
fn versions(blocks: &[(u64, &[u8], &[u64])]) -> (String, Output) {
    let graph = graph(
        blocks
            .iter()
            .map(|&(start, code, successors)| block(start, code, successors))
            .collect(),
    );
    let run = |dispatcher| {
        pipeline::run_owned_with(graph.clone(), &Context::for_profile(dispatcher), &NoCallees)
    };
    let old = run(profile::before_argument_slots());
    let new = run(profile::with_argument_slots(
        profile::before_argument_slots(),
    ));
    assert_eq!(old.profile.id ^ new.profile.id, 1 << 114);
    assert_eq!(old.decompilation.status, new.decompilation.status);
    assert!(old.fallback.is_none() && new.fallback.is_none());
    (old.decompilation.text(), new)
}

fn one(code: &[u8]) -> (String, String) {
    let (old, new) = versions(&[(ENTRY, code, &[])]);
    (old, new.decompilation.text())
}

fn parameters(text: &str) -> &str {
    let line = text
        .lines()
        .find(|line| line.contains("sub_401000("))
        .unwrap_or_else(|| panic!("no definition in:\n{text}"));
    let start = line.find('(').unwrap() + 1;
    &line[start..line.rfind(')').unwrap()]
}

/// `while (n-- != 0) *p++ = 0;`
const LOOP: [(u64, &[u8], &[u64]); 3] = [
    (
        ENTRY,
        &[
            0x8b, 0x44, 0x24, 0x08, // mov eax, [esp+8]
            0x8d, 0x48, 0xff, // lea ecx, [eax-1]
            0x89, 0x4c, 0x24, 0x08, // mov [esp+8], ecx
            0x85, 0xc0, // test eax, eax
            0x74, 0x0e, // je 0x40101d
        ],
        &[0x40101d, 0x40100f],
    ),
    (
        0x40100f,
        &[
            0x8b, 0x54, 0x24, 0x04, // mov edx, [esp+4]
            0xc6, 0x02, 0x00, // mov byte ptr [edx], 0
            0x42, // inc edx
            0x89, 0x54, 0x24, 0x04, // mov [esp+4], edx
            0xeb, 0xe3, // jmp 0x401000
        ],
        &[ENTRY],
    ),
    (0x40101d, &[0xc3], &[]),
];

#[test]
fn arguments_the_body_changes_are_declared_and_read_by_name() {
    let (old, new) = versions(&LOOP);
    assert_eq!(parameters(&old), "", "{old}");
    assert!(old.contains("*(uint32_t*)(esp + 8)"), "{old}");
    let text = new.decompilation.text();
    assert_eq!(
        parameters(&text),
        "uint8_t *stack_4, uint32_t stack_8",
        "{text}"
    );
    assert!(!text.contains("esp"), "{text}");
    assert!(text.contains("stack_4 = v2 + 1;"), "{text}");
    assert_eq!(new.decompilation.status, DecompilationStatus::Complete);
    let report = new.decompilation.library_types.as_ref().unwrap();
    let row = report
        .inferred
        .iter()
        .find(|row| row.name == "stack_4")
        .unwrap();
    assert_eq!(
        (row.kind.as_str(), row.ty.as_str(), row.source.as_str()),
        ("parameter", "uint8_t *", "inferred_from_use")
    );
}

#[test]
fn a_slot_is_one_word_and_takes_the_part_its_uses_read() {
    // mov eax, [esp+4]; add eax, [esp+8]; ret
    let (old, text) = one(&[0x8b, 0x44, 0x24, 0x04, 0x03, 0x44, 0x24, 0x08, 0xc3]);
    assert_eq!(parameters(&old), "uint64_t stack_4, uint64_t stack_8");
    assert_eq!(parameters(&text), "uint32_t stack_4, uint32_t stack_8");
    assert!(text.contains("uint32_t sub_401000("), "{text}");
    assert!(text.contains("return stack_4 + stack_8;"), "{text}");
    for code in [
        // movsx eax, byte ptr [esp+4]; ret
        &[0x0f, 0xbe, 0x44, 0x24, 0x04, 0xc3][..],
        // mov eax, [esp+4]; movsx eax, al; ret
        &[0x8b, 0x44, 0x24, 0x04, 0x0f, 0xbe, 0xc0, 0xc3],
    ] {
        let (_, text) = one(code);
        assert_eq!(parameters(&text), "uint8_t stack_4", "{text}");
        assert!(text.contains("(int8_t)stack_4"), "{text}");
    }
    // movsx ecx, byte ptr [esp+4]; mov eax, [esp+4]; add eax, ecx; ret: the
    // whole word is read too.
    let (_, text) = one(&[
        0x0f, 0xbe, 0x4c, 0x24, 0x04, 0x8b, 0x44, 0x24, 0x04, 0x01, 0xc8, 0xc3,
    ]);
    assert_eq!(parameters(&text), "uint32_t stack_4", "{text}");
    assert!(text.contains("(int8_t)(uint8_t)stack_4"), "{text}");
}

#[test]
fn the_bytes_a_return_removes_are_arguments() {
    // mov eax, [esp+4]; ret 0xc
    let (old, text) = one(&[0x8b, 0x44, 0x24, 0x04, 0xc2, 0x0c, 0x00]);
    assert_eq!(parameters(&old), "uint64_t stack_4", "{old}");
    assert_eq!(
        parameters(&text),
        "uint32_t stack_4, uint32_t stack_8, uint32_t stack_c",
        "{text}"
    );
    // mov al, [ecx]; ret 4: ecx comes first.
    let (_, text) = one(&[0x8a, 0x01, 0xc2, 0x04, 0x00]);
    assert_eq!(
        parameters(&text),
        "uint8_t *ecx, uint32_t stack_4",
        "{text}"
    );
}

#[test]
fn a_slot_stored_before_it_is_read_is_no_argument() {
    // mov dword ptr [esp+4], 5; mov eax, [esp+4]; ret
    let (_, text) = one(&[
        0xc7, 0x44, 0x24, 0x04, 0x05, 0x00, 0x00, 0x00, 0x8b, 0x44, 0x24, 0x04, 0xc3,
    ]);
    assert_eq!(parameters(&text), "", "{text}");
    // mov byte ptr [esp+4], 5 leaves three bytes of the caller's.
    let (_, text) = one(&[0xc6, 0x44, 0x24, 0x04, 0x05, 0x8b, 0x44, 0x24, 0x04, 0xc3]);
    assert_eq!(parameters(&text), "uint32_t stack_4", "{text}");
    assert!(text.contains("*(uint8_t*)(esp + 4) = 5"), "{text}");
    assert!(text.contains("return *(uint32_t*)(esp + 4)"), "{text}");
}

#[test]
fn elements_give_the_pointer_and_fields_do_not() {
    // mov eax, [esp+4]; mov ecx, [esp+8]; mov eax, [eax+ecx*4]; ret
    let (_, text) = one(&[
        0x8b, 0x44, 0x24, 0x04, 0x8b, 0x4c, 0x24, 0x08, 0x8b, 0x04, 0x88, 0xc3,
    ]);
    assert_eq!(parameters(&text), "uint32_t *stack_4, uint32_t stack_8");
    assert!(text.contains("stack_4[stack_8]"), "{text}");
    // The same with a byte element and no other use of the base: either
    // operand could be the address.
    let (_, text) = one(&[
        0x8b, 0x44, 0x24, 0x04, 0x8b, 0x4c, 0x24, 0x08, 0x8a, 0x04, 0x08, 0xc3,
    ]);
    assert_eq!(parameters(&text), "uint32_t stack_4, uint32_t stack_8");
    // mov eax, [esp+4]; mov eax, [eax+8]; ret
    let (_, text) = one(&[0x8b, 0x44, 0x24, 0x04, 0x8b, 0x40, 0x08, 0xc3]);
    assert_eq!(parameters(&text), "uint32_t stack_4");
    assert!(text.contains("*(uint32_t*)(stack_4 + 8)"), "{text}");
}

#[test]
fn conflicting_uses_keep_the_word() {
    for (code, what) in [
        // mov eax, [esp+4]; movzx ecx, byte ptr [eax]; mov [eax], ecx; ret
        (
            &[0x8b, 0x44, 0x24, 0x04, 0x0f, 0xb6, 0x08, 0x89, 0x08, 0xc3][..],
            "two widths",
        ),
        // mov eax, [esp+4]; movzx ecx, byte ptr [eax]; imul eax, eax, 3;
        // add eax, ecx; ret
        (
            &[
                0x8b, 0x44, 0x24, 0x04, 0x0f, 0xb6, 0x08, 0x6b, 0xc0, 0x03, 0x01, 0xc8, 0xc3,
            ],
            "a product",
        ),
        // mov eax, [esp+4]; movzx ecx, byte ptr [eax]; and eax, 3;
        // add eax, ecx; ret
        (
            &[
                0x8b, 0x44, 0x24, 0x04, 0x0f, 0xb6, 0x08, 0x83, 0xe0, 0x03, 0x01, 0xc8, 0xc3,
            ],
            "a mask",
        ),
        // mov eax, [esp+4]; movzx edx, byte ptr [eax];
        // mov ecx, [0x403000]; mov [esp+4], ecx; mov ecx, [esp+4];
        // movzx eax, byte ptr [ecx]; add eax, edx; ret
        (
            &[
                0x8b, 0x44, 0x24, 0x04, 0x0f, 0xb6, 0x10, 0x8b, 0x0d, 0x00, 0x30, 0x40, 0x00, 0x89,
                0x4c, 0x24, 0x04, 0x8b, 0x4c, 0x24, 0x04, 0x0f, 0xb6, 0x01, 0x01, 0xd0, 0xc3,
            ],
            "a slot reused for another value",
        ),
    ] {
        let (_, text) = one(code);
        assert_eq!(parameters(&text), "uint32_t stack_4", "{what}: {text}");
    }
}

#[test]
fn a_slot_something_else_may_reach_stays_memory() {
    // lea eax, [esp+8]; mov [0x403000], eax; mov eax, [esp+8];
    // add eax, [esp+4]; ret: the address of the second one is kept.
    let (_, text) = one(&[
        0x8d, 0x44, 0x24, 0x08, 0xa3, 0x00, 0x30, 0x40, 0x00, 0x8b, 0x44, 0x24, 0x08, 0x03, 0x44,
        0x24, 0x04, 0xc3,
    ]);
    assert_eq!(parameters(&text), "uint32_t stack_4, uint32_t stack_8");
    assert!(text.contains("*(uint32_t*)(esp + 8)"), "{text}");
    assert!(text.contains("stack_4"), "{text}");
    assert!(!text.contains("(esp + 4)"), "{text}");
    // mov ecx, [esp+4]; mov eax, [esp+ecx*4+8]; add eax, ecx; ret: an index
    // into the arguments reaches any of them.
    let (_, text) = one(&[
        0x8b, 0x4c, 0x24, 0x04, 0x8b, 0x44, 0x8c, 0x08, 0x01, 0xc8, 0xc3,
    ]);
    assert_eq!(parameters(&text), "uint32_t stack_4", "{text}");
    assert!(text.contains("*(uint32_t*)(esp + 4)"), "{text}");
    // mov eax, [esp+4]; movzx ecx, word ptr [esp+6]; add eax, ecx; ret: the
    // two reads overlap.
    let (_, text) = one(&[
        0x8b, 0x44, 0x24, 0x04, 0x0f, 0xb7, 0x4c, 0x24, 0x06, 0x01, 0xc8, 0xc3,
    ]);
    assert_eq!(parameters(&text), "uint32_t stack_4", "{text}");
    assert!(text.contains("*(uint32_t*)(esp + 4)"), "{text}");
    assert!(text.contains("*(uint16_t*)(esp + 6)"), "{text}");
}

/// A Thumb function before and with the bit.
fn thumb(bytes: &[&[u8]]) -> (String, String) {
    let mut graph = super::system_float_values_tests::graph("elf", "arm", 0x8000, &[(bytes, &[])]);
    graph.arm_mode = Some(ArmMode::Thumb);
    let (last, body) = graph.blocks[0].instructions.split_last_mut().unwrap();
    last.flow = "return".into();
    for instruction in body {
        instruction.successors = vec![instruction.address + u64::from(instruction.size)].into();
    }
    let run = |dispatcher| {
        let selected = profile::for_graph(dispatcher, &graph);
        let ir = crate::ir::lift_function_for_profile(&graph, selected);
        let side = pipeline::GraphSideInfo::for_semantics(&graph, selected, &NoCallees);
        let options = pipeline::build_options(selected);
        pipeline::native(ir, side, selected, &options, &NoCallees)
    };
    let old = run(profile::before_argument_slots());
    let new = run(profile::with_argument_slots(
        profile::before_argument_slots(),
    ));
    assert_eq!(old.profile.id ^ new.profile.id, 1 << 114);
    (old.decompilation.text(), new.decompilation.text())
}

#[test]
fn arm32_stack_arguments_follow_the_same_rules() {
    // ldr r3, [sp]; adds r3, #1; str r3, [sp]; ldr r0, [sp]; bx lr
    let (old, text) = thumb(&[
        &[0x00, 0x9b],
        &[0x01, 0x33],
        &[0x00, 0x93],
        &[0x00, 0x98],
        &[0x70, 0x47],
    ]);
    assert!(!old.contains("stack_0"), "{old}");
    assert!(
        text.contains("uint32_t arm_r3, uint32_t stack_0) {"),
        "{text}"
    );
    assert!(text.contains("stack_0 = stack_0 + 1;"), "{text}");
    assert!(!text.contains("arm_r13"), "{text}");
    // ldr r0, [sp, #4]; bx lr: read and never stored, which earlier layers
    // declare.
    let (old, text) = thumb(&[&[0x01, 0x98], &[0x70, 0x47]]);
    assert!(
        old.contains("uint32_t stack_0, uint32_t stack_4) {"),
        "{old}"
    );
    assert_eq!(old, text);
}

/// The text of `code` as a function of a Delphi image.
fn delphi(code: &[u8]) -> String {
    super::x87_values::tests::text(code, true)
}

/// lea eax, [esp+8]; mov [0x402000], eax; mov eax, [esp+8];
/// add eax, [esp+4]; ret 8: Delphi code gives the address of an argument
/// away and goes on reading it, and both print by its name.
#[test]
fn a_delphi_argument_whose_address_is_given_away_keeps_its_name() {
    let code = [
        0x8d, 0x44, 0x24, 0x08, 0xa3, 0x00, 0x20, 0x40, 0x00, 0x8b, 0x44, 0x24, 0x08, 0x03, 0x44,
        0x24, 0x04, 0xc2, 0x08, 0x00,
    ];
    let shown = delphi(&code);
    assert!(shown.contains("(uint32_t)&stack_8"), "{shown}");
    assert!(shown.contains("return stack_8 + stack_4;"), "{shown}");
    assert!(!shown.contains("(esp + "), "{shown}");
    assert!(
        shown.contains("a callee given a frame address touches only the object there"),
        "{shown}"
    );
    let other = super::x87_values::tests::text(&code, false);
    assert!(other.contains("*(uint32_t*)(esp + 8)"), "{other}");
    assert!(!other.contains("&stack_"), "{other}");
}

/// What a name would misstate stays memory in Delphi code too.
#[test]
fn a_delphi_argument_read_in_other_ways_stays_memory() {
    // mov ecx, [esp+4]; mov eax, [esp+ecx*4+8]; add eax, ecx; ret 4: an
    // index into the arguments reaches any of them.
    let shown = delphi(&[
        0x8b, 0x4c, 0x24, 0x04, 0x8b, 0x44, 0x8c, 0x08, 0x01, 0xc8, 0xc2, 0x04, 0x00,
    ]);
    assert!(shown.contains("*(uint32_t*)(esp + 4)"), "{shown}");
    // sub esp, 8; mov ecx, [esp+0xc]; mov eax, [esp+ecx*4+0x10];
    // add eax, ecx; add esp, 8; ret 4: so does one that starts from the
    // address of a local.
    let shown = delphi(&[
        0x83, 0xec, 0x08, 0x8b, 0x4c, 0x24, 0x0c, 0x8b, 0x44, 0x8c, 0x10, 0x01, 0xc8, 0x83, 0xc4,
        0x08, 0xc2, 0x04, 0x00,
    ]);
    assert!(shown.contains("*(uint32_t*)(esp + 4)"), "{shown}");
    // lea eax, [esp+4]; L: add eax, 4; cmp dword ptr [eax], 0; jne L;
    // mov eax, [esp+4]; ret 8: a pointer that walks the arguments.
    let shown = delphi(&[
        0x8d, 0x44, 0x24, 0x04, 0x83, 0xc0, 0x04, 0x83, 0x38, 0x00, 0x75, 0xf8, 0x8b, 0x44, 0x24,
        0x04, 0xc2, 0x08, 0x00,
    ]);
    assert!(shown.contains("*(uint32_t*)(esp + 4)"), "{shown}");
    // lea eax, [esp+4]; mov [0x402000], eax; mov byte ptr [esp+4], 1;
    // mov eax, [0x402000]; mov byte ptr [eax], 2; mov al, [esp+4]; ret 4:
    // the address given away is of a word only its low byte is known of.
    let shown = delphi(&[
        0x8d, 0x44, 0x24, 0x04, 0xa3, 0x00, 0x20, 0x40, 0x00, 0xc6, 0x44, 0x24, 0x04, 0x01, 0xa1,
        0x00, 0x20, 0x40, 0x00, 0xc6, 0x00, 0x02, 0x8a, 0x44, 0x24, 0x04, 0xc2, 0x04, 0x00,
    ]);
    assert!(!shown.contains("&stack_4"), "{shown}");
    assert!(shown.contains("*(uint8_t*)(esp + 4)"), "{shown}");
}

/// sub esp, 8; mov eax, esp; L: mov byte ptr [eax], 0; add eax, 1;
/// cmp eax, edx; jne L; mov eax, [esp+0xc]; add esp, 8; ret 4: a pointer
/// that walks a local leaves the arguments alone, and the header says so.
#[test]
fn a_pointer_that_walks_a_local_leaves_a_delphi_argument_its_name() {
    let code = [
        0x83, 0xec, 0x08, 0x89, 0xe0, 0xc6, 0x00, 0x00, 0x83, 0xc0, 0x01, 0x39, 0xd0, 0x75, 0xf6,
        0x8b, 0x44, 0x24, 0x0c, 0x83, 0xc4, 0x08, 0xc2, 0x04, 0x00,
    ];
    let shown = delphi(&code);
    assert!(shown.contains("return stack_4;"), "{shown}");
    assert!(
        shown.contains("an indexed frame address stays in the object there"),
        "{shown}"
    );
    let other = super::x87_values::tests::text(&code, false);
    assert!(other.contains("*(uint32_t*)(esp + 4)"), "{other}");
}

/// mov eax, [esp+0x38]; ret 0x38: fourteen words of arguments.
#[test]
fn a_delphi_function_lists_all_its_stack_words() {
    let code = [0x8b, 0x44, 0x24, 0x38, 0xc2, 0x38, 0x00];
    let shown = delphi(&code);
    assert!(shown.contains("return stack_38;"), "{shown}");
    assert!(parameters(&shown).contains("stack_4"), "{shown}");
}
