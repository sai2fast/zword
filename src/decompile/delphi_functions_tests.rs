//! Whole Delphi functions, from the bytes to the text: results that callers
//! read, and constructors.

use super::x87_values::tests::text;

/// `code` at each offset, with `nop` between.
fn image(parts: &[(usize, &[u8])]) -> Vec<u8> {
    let mut bytes = vec![0x90; 0x120];
    for (at, code) in parts {
        bytes[*at..*at + code.len()].copy_from_slice(code);
    }
    bytes
}

/// `call` from the instruction at `from` to `to`.
fn call(from: usize, to: usize) -> [u8; 5] {
    let distance = (to as i32 - from as i32 - 5).to_le_bytes();
    [0xe8, distance[0], distance[1], distance[2], distance[3]]
}

/// test eax, eax; je L; mov eax, [eax-4]; L: ret.
const LENGTH: &[u8] = &[0x85, 0xc0, 0x74, 0x03, 0x8b, 0x40, 0xfc, 0xc3];

/// EAX brings the first argument and takes the result back: whether the
/// function has one is for its callers to say.
#[test]
fn a_result_some_caller_reads_is_returned_also_as_it_came() {
    let caller = |after: &[u8]| {
        let first = call(0x40, 0);
        image(&[(0, LENGTH), (0x40, &first), (0x45, after)])
    };
    // mov [0x402000], eax; ret.
    let read: &[u8] = &[0xa3, 0x00, 0x20, 0x40, 0x00, 0xc3];
    let shown = text(&caller(read), true);
    assert!(shown.contains("uint32_t sub_401000("), "{shown}");
    assert!(shown.contains("return eax;"), "{shown}");
    assert!(shown.contains("(eax - 4)"), "{shown}");
    // Two bytes written first, and then the whole register read.
    let shown = text(&caller(&[0x66, 0xb8, 1, 0, 0x50, 0x59, 0xc3]), true);
    assert!(shown.contains("return eax;"), "{shown}");
    // xor eax, eax; ret, and a caller that reads only the byte it wrote
    // (mov al, 1; mov [0x402000], al; ret): nobody takes a result.
    for unread in [
        &[0x31u8, 0xc0, 0xc3] as &[u8],
        &[0xb0, 0x01, 0xa2, 0x00, 0x20, 0x40, 0x00, 0xc3],
    ] {
        let shown = text(&caller(unread), true);
        assert!(shown.contains("void sub_401000("), "{shown}");
    }
    let shown = text(&caller(read), false);
    assert!(shown.contains("void sub_401000("), "{shown}");
}

/// The caller hands the result to the next call, whose callee takes EAX.
#[test]
fn a_result_passed_straight_to_the_next_call_is_read() {
    let build = |callee: &[u8]| {
        let (first, second) = (call(0x40, 0), call(0x45, 0x60));
        image(&[
            (0, LENGTH),
            (0x40, &first),
            (0x45, &second),
            (0x4a, &[0xc3]),
            (0x60, callee),
        ])
    };
    // mov [0x402000], eax; ret and mov eax, 1; ret.
    let shown = text(&build(&[0xa3, 0x00, 0x20, 0x40, 0x00, 0xc3]), true);
    assert!(shown.contains("return eax;"), "{shown}");
    let shown = text(&build(&[0xb8, 1, 0, 0, 0, 0xc3]), true);
    assert!(shown.contains("void sub_401000("), "{shown}");
}

/// The exception frame a constructor makes only when DL is set:
///
/// ```text
/// push ebx; push esi; test dl, dl; je L; add esp, -reserved; call create
/// L: mov ebx, edx; mov esi, eax; mov [esi+4], ecx; mov eax, esi
/// test bl, bl; je M; call after; pop fs:[0]; add esp, 12
/// M: mov edx, [esp+12]; mov [esi+8], edx; mov eax, esi; pop esi; pop ebx; ret 4
/// ```
fn constructor(reserved: u8, create: &[u8]) -> Vec<u8> {
    let mut code = vec![0x53, 0x56, 0x84, 0xd2, 0x74, 0x08];
    code.extend([0x83, 0xc4, reserved.wrapping_neg()]);
    code.extend(call(code.len(), 0x80));
    code.extend([0x8b, 0xda, 0x8b, 0xf0, 0x89, 0x4e, 0x04, 0x8b, 0xc6]);
    code.extend([0x84, 0xdb, 0x74, 0x0f]);
    code.extend(call(code.len(), 0x60));
    code.extend([0x64, 0x8f, 0x05, 0, 0, 0, 0, 0x83, 0xc4, 0x0c]);
    code.extend([0x8b, 0x54, 0x24, 0x0c, 0x89, 0x56, 0x08]);
    code.extend([0x8b, 0xc6, 0x5e, 0x5b, 0xc2, 0x04, 0x00]);
    // A caller that keeps the object, and `after`: mov [0x402000], eax; ret.
    let from = call(0x100, 0);
    image(&[
        (0, &code),
        (0x60, &[0xa3, 0x00, 0x20, 0x40, 0x00, 0xc3]),
        (0x80, create),
        (0x100, &from),
        (0x105, &[0xa3, 0x00, 0x20, 0x40, 0x00, 0xc3]),
    ])
}

/// push edx; push ecx; push ebx; test dl, dl; jl N; call [eax-12];
/// N: xor edx, edx; lea ecx, [esp+16]; mov ebx, fs:[edx]; mov [ecx], ebx;
/// mov [ecx+8], ebp; mov [ecx+4], handler; mov [ecx+12], eax;
/// mov fs:[edx], ecx; pop ebx; pop ecx; pop edx; ret.
const CREATE: &[u8] = &[
    0x52, 0x51, 0x53, 0x84, 0xd2, 0x7c, 0x03, 0xff, 0x50, 0xf4, 0x31, 0xd2, 0x8d, 0x4c, 0x24, 0x10,
    0x64, 0x8b, 0x1a, 0x89, 0x19, 0x89, 0x69, 0x08, 0xc7, 0x41, 0x04, 0x00, 0x10, 0x40, 0x00, 0x89,
    0x41, 0x0c, 0x64, 0x89, 0x0a, 0x5b, 0x59, 0x5a, 0xc3,
];

#[test]
fn a_constructor_keeps_its_stack_and_returns_the_object() {
    let shown = text(&constructor(16, CREATE), true);
    assert!(shown.contains("sub_401080(eax, edx)"), "{shown}");
    // ECX and EDX are what they were before the call.
    assert!(shown.contains("+ 4) = ecx;"), "{shown}");
    assert!(shown.contains("sub_401060("), "{shown}");
    assert!(shown.contains("return v"), "{shown}");
    assert!(shown.contains("+ 8) = stack_4;"), "{shown}");
    // The saved registers come back from where they were pushed, and the
    // record is one place below them.
    assert!(shown.contains("saves of ebx, esi not shown"), "{shown}");
    assert!(shown.contains("fs_base) = local_18;"), "{shown}");
    for lost in ["unknown", "opaque", "__result", "esp"] {
        assert!(!shown.contains(lost), "{lost}: {shown}");
    }
    // Another size is not that frame, and another callee not that routine.
    let shown = text(&constructor(20, CREATE), true);
    assert!(shown.contains("unknown arguments"), "{shown}");
    let mut other = CREATE.to_vec();
    other[23] = 0x04;
    let shown = text(&constructor(16, &other), true);
    assert!(shown.contains("unknown_ecx"), "{shown}");
}

/// push ebx; mov ebx, eax; push [ebx+4]; mov eax, ebx; mov ecx, [eax];
/// call [ecx+16]; pop edx; mov eax, ebx; mov ecx, [eax]; call [ecx+20];
/// pop ebx; ret: the word waits below the first call for the `pop`.
#[test]
fn a_word_a_later_pop_takes_is_no_argument_of_the_call_between() {
    let code = [
        0x53, 0x8b, 0xd8, 0xff, 0x73, 0x04, 0x8b, 0xc3, 0x8b, 0x08, 0xff, 0x51, 0x10, 0x5a, 0x8b,
        0xc3, 0x8b, 0x08, 0xff, 0x51, 0x14, 0x5b, 0xc3,
    ];
    let shown = text(&image(&[(0, &code)]), true);
    assert!(shown.contains("+ 0x10))(/*?*/ eax)"), "{shown}");
    assert!(shown.contains("+ 0x14))(/*?*/ eax, /*?*/ "), "{shown}");
    assert!(!shown.contains("unknown"), "{shown}");
}

/// push ebx; mov ebx, eax; push 1; call [p]; push 2; push 3; call [p];
/// push 4; call [p]; pop edx; mov eax, ebx; mov ecx, [eax]; call [ecx+20];
/// pop ebx; ret: the second call leaves the 2, as the first took one word.
#[test]
fn calls_through_one_pointer_take_the_same_words() {
    let slot = [0xff, 0x15, 0x00, 0x20, 0x40, 0x00];
    let mut code = vec![0x53, 0x8b, 0xd8, 0x6a, 0x01];
    code.extend(slot);
    code.extend([0x6a, 0x02, 0x6a, 0x03]);
    code.extend(slot);
    code.extend([0x6a, 0x04]);
    code.extend(slot);
    code.extend([0x5a, 0x8b, 0xc3, 0x8b, 0x08, 0xff, 0x51, 0x14, 0x5b, 0xc3]);
    let shown = text(&image(&[(0, &code)]), true);
    for argument in [
        "(/*?*/ 1)",
        "local_8 = 2;",
        "(/*?*/ 3)",
        "(/*?*/ 4)",
        "eax, /*?*/ local_8)",
    ] {
        assert!(shown.contains(argument), "{argument}: {shown}");
    }
}

/// push 5; push 6; call [p]; call [q]; ret, where `others` more functions
/// push one word for `[p]`.
fn through_a_pointer(others: usize) -> Vec<u8> {
    let code = [
        0x6a, 0x05, 0x6a, 0x06, 0xff, 0x15, 0x00, 0x20, 0x40, 0x00, 0xff, 0x15, 0x04, 0x20, 0x40,
        0x00, 0xc3,
    ];
    let other = [0x6a, 0x09, 0xff, 0x15, 0x00, 0x20, 0x40, 0x00, 0xc3];
    let mut bytes = image(&[(0, &code)]);
    for (index, at) in [0usize, 0x40, 0x60]
        .into_iter()
        .take(others + 1)
        .enumerate()
    {
        if at != 0 {
            bytes[at..at + other.len()].copy_from_slice(&other);
        }
        let from = 0x100 + 5 * index;
        bytes[from..from + 5].copy_from_slice(&call(from, at));
    }
    bytes
}

#[test]
fn other_calls_through_a_pointer_say_how_many_words_it_takes() {
    let shown = text(&through_a_pointer(2), true);
    assert!(shown.contains("(/*?*/ 6)"), "{shown}");
    assert!(shown.contains("(/*?*/ 5)"), "{shown}");
    // One other call against this one is no majority.
    let shown = text(&through_a_pointer(1), true);
    assert!(shown.contains("(/*?*/ 6, /*?*/ 5)"), "{shown}");
}

/// push edx; call f; pop edx; call [p]; ret, with f: mov eax, [eax]; ret.
#[test]
fn the_result_of_the_call_before_is_the_first_argument() {
    let build = |restored: &[u8]| {
        let first = call(1, 0x60);
        image(&[
            (0, &[0x52]),
            (1, &first),
            (6, restored),
            (8, &[0xff, 0x15, 0x00, 0x20, 0x40, 0x00, 0xc3]),
            (0x60, &[0x8b, 0x00, 0xc3]),
        ])
    };
    let shown = text(&build(&[0x5a, 0x90]), true);
    assert!(shown.contains("sub_401060(eax)"), "{shown}");
    assert!(shown.contains(", /*?*/ edx)"), "{shown}");
    // pop ecx: with EDX not set up there is no second argument, and nothing
    // says that EAX is the first.
    let shown = text(&build(&[0x59, 0x90]), true);
    assert!(!shown.contains(", /*?*/ "), "{shown}");
}

/// A routine that joins as many strings as EDX says, reading them in a loop:
/// push ebx; push edx; mov ebx, edx; L: mov ecx, [esp+edx*4+8]; dec edx;
/// jne L; pop edx; pop ebx; pop ecx; lea esp, [esp+edx*4]; jmp ecx.
#[test]
fn words_counted_by_edx_are_found_when_a_loop_reads_them() {
    let join = [
        0x53, 0x52, 0x8b, 0xda, 0x8b, 0x4c, 0x94, 0x08, 0x4a, 0x75, 0xf9, 0x5a, 0x5b, 0x59, 0x8d,
        0x24, 0x94, 0xff, 0xe1,
    ];
    // push 5; push 6; push 7; mov edx, 2; call join; call [q]; ret.
    let mut code = vec![0x6a, 0x05, 0x6a, 0x06, 0x6a, 0x07, 0xba, 2, 0, 0, 0];
    code.extend(call(code.len(), 0x60));
    code.extend([0xff, 0x15, 0x04, 0x20, 0x40, 0x00, 0xc3]);
    let shown = text(&image(&[(0, &code), (0x60, &join)]), true);
    assert!(shown.contains(", 2, 6, 7)"), "{shown}");
    assert!(shown.contains("(/*?*/ 5)"), "{shown}");
}

/// push ebx; call [p]; pop ecx; test eax, eax; je N; mov [ecx], eax; N: ret:
/// the pop brings back the address the caller pushed. With `after` instead
/// of the last move the word was an argument, and the pop drops it.
#[test]
fn a_pop_whose_value_is_used_is_no_cleanup() {
    let build = |after: &[u8]| {
        let mut code = vec![0x51, 0xff, 0x15, 0x00, 0x20, 0x40, 0x00, 0x59];
        code.extend([0x85, 0xc0, 0x74, after.len() as u8]);
        code.extend(after);
        code.push(0xc3);
        image(&[(0, &code)])
    };
    let shown = text(&build(&[0x89, 0x01]), true);
    assert!(
        shown.contains("*ecx = ") || shown.contains("(ecx) = "),
        "{shown}"
    );
    assert!(!shown.contains("cleanup"), "{shown}");
    // mov ecx, eax; mov [ecx], ecx.
    let shown = text(&build(&[0x89, 0xc1, 0x89, 0x09]), true);
    assert!(shown.contains("caller cleanup"), "{shown}");
}

/// push ebx; mov ebx, eax; push 1; call [p]; push 2; push 5; push 3;
/// call [p]; pop edx; mov eax, ebx; mov ecx, [eax]; call [ecx+20]; pop ebx;
/// ret: what the second call must leave goes to the last one.
#[test]
fn the_last_call_takes_the_words_the_others_leave() {
    let slot = [0xff, 0x15, 0x00, 0x20, 0x40, 0x00];
    let mut code = vec![0x53, 0x8b, 0xd8, 0x6a, 0x01];
    code.extend(slot);
    code.extend([0x6a, 0x02, 0x6a, 0x05, 0x6a, 0x03]);
    code.extend(slot);
    code.extend([0x5a, 0x8b, 0xc3, 0x8b, 0x08, 0xff, 0x51, 0x14, 0x5b, 0xc3]);
    let shown = text(&image(&[(0, &code)]), true);
    assert!(shown.contains("(/*?*/ 3)"), "{shown}");
    assert!(shown.contains("+ 0x14))(/*?*/ eax, /*?*/ "), "{shown}");
    assert!(shown.contains(", /*?*/ 2)"), "{shown}");
}
