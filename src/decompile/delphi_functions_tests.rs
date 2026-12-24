//! Whole Delphi functions, from the bytes to the text: results that callers
//! read, and constructors.

use super::x87_values::tests::{delphi_image, text, text_at, text_importing};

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

/// `call [0x402000]`.
const THROUGH: [u8; 6] = [0xff, 0x15, 0x00, 0x20, 0x40, 0x00];

/// `head`, then `call 0x401060`, then `tail`, with `callee` there.
fn calling(head: &[u8], tail: &[u8], callee: &[u8]) -> String {
    let mut code = head.to_vec();
    code.extend(call(code.len(), 0x60));
    code.extend(tail);
    text(&image(&[(0, &code), (0x60, callee)]), true)
}

/// A `finally` block whose body is one call: the address the block goes on
/// at is pushed right after the frame is taken off, and no argument.
#[test]
fn where_a_finally_continues_is_no_argument() {
    // push ebp; mov ebp, esp; xor eax, eax; push ebp; push handler;
    // push fs:[eax]; mov fs:[eax], esp; xor eax, eax; pop edx; pop ecx;
    // pop ecx; mov fs:[eax], edx; push L; call [p]; ret; jmp; jmp;
    // L: pop ebp; ret.
    let mut code = vec![
        0x55, 0x8b, 0xec, 0x33, 0xc0, 0x55, 0x68, 0x24, 0x10, 0x40, 0,
    ];
    code.extend([0x64, 0xff, 0x30, 0x64, 0x89, 0x20]);
    code.extend([0x33, 0xc0, 0x5a, 0x59, 0x59, 0x64, 0x89, 0x10]);
    code.extend([0x68, 0x2b, 0x10, 0x40, 0]);
    code.extend(THROUGH);
    assert_eq!(code.len(), 0x24);
    code.extend([0xc3, 0xe9, 0x40, 0, 0, 0, 0xeb]);
    code.extend([0xf2, 0x5d, 0xc3]);
    // The jump table of the handler starts after the `ret`.
    code[0x1a..0x1e].copy_from_slice(&0x40_102cu32.to_le_bytes());
    let shown = text(&image(&[(0, &code)]), true);
    assert!(!shown.contains("/*?*/"), "{shown}");
    assert!(shown.contains("return (("), "{shown}");
}

/// fld qword [0x402010]; add esp, -12; fstp tbyte [esp]; call [p]; ret.
#[test]
fn a_float_stored_into_new_room_is_an_argument() {
    let build = |room: u8| {
        let mut code = vec![0xdd, 0x05, 0x10, 0x20, 0x40, 0x00];
        code.extend([0x83, 0xc4, room.wrapping_neg(), 0xdb, 0x3c, 0x24]);
        code.extend(THROUGH);
        code.push(0xc3);
        text(&image(&[(0, &code)]), true)
    };
    let shown = build(12);
    assert!(!shown.contains("opaque"), "{shown}");
    assert!(shown.contains("local_c = g_402010;"), "{shown}");
    // More room than the number takes holds something else too.
    let shown = build(16);
    assert!(shown.contains("opaque"), "{shown}");
}

/// push ebx; push ecx; mov [esp], edx; call [p]; mov eax, [esp]; pop edx;
/// pop ebx; ret: the pushed ECX makes room for a local.
#[test]
fn a_push_a_store_fills_at_once_is_room() {
    let build = |store: &[u8]| {
        let mut code = vec![0x53, 0x51];
        code.extend(store);
        code.extend(THROUGH);
        code.extend([0x8b, 0x04, 0x24, 0x5a, 0x5b, 0xc3]);
        text(&image(&[(0, &code)]), true)
    };
    let shown = build(&[0x89, 0x14, 0x24]);
    assert!(!shown.contains("unknown"), "{shown}");
    assert!(shown.contains("= edx;"), "{shown}");
}

/// f: push ecx; push esp; call g; pop ecx; ret, with g: ret 4.
#[test]
fn a_pushed_stack_pointer_is_a_word_like_another() {
    let mut inner = vec![0x51, 0x54];
    inner.extend(call(0x62, 0x80));
    inner.extend([0x59, 0xc3]);
    // push ebx; mov ebx, eax; call f; mov eax, ebx; pop ebx; ret.
    let mut code = vec![0x53, 0x8b, 0xd8];
    code.extend(call(3, 0x60));
    code.extend([0x8b, 0xc3, 0x5b, 0xc3]);
    let shown = text(
        &image(&[(0, &code), (0x60, &inner), (0x80, &[0xc2, 0x04, 0x00])]),
        true,
    );
    assert!(shown.contains("sub_401060()"), "{shown}");
    assert!(!shown.contains("unknown"), "{shown}");
}

/// Hand-written helpers move a pointer in ESI and do not put it back.
#[test]
fn a_register_a_helper_moves_is_not_the_callers_after_it() {
    // push esi; mov esi, eax; call g; mov [0x402000], esi; pop esi; ret.
    let shown = |callee: &[u8]| {
        calling(
            &[0x56, 0x8b, 0xf0],
            &[0x89, 0x35, 0x00, 0x20, 0x40, 0x00, 0x5e, 0xc3],
            callee,
        )
    };
    // lodsb; ret.
    let moved = shown(&[0xac, 0xc3]);
    assert!(moved.contains("unknown_esi"), "{moved}");
    // mov ecx, esi; inc esi; ret: its code says what is there.
    let moved = shown(&[0x8b, 0xce, 0x46, 0xc3]);
    assert!(moved.contains("= eax + 1;"), "{moved}");
    // Saved, only read, and kept in EDX meanwhile.
    for keeps in [
        &[0x56u8, 0xac, 0x5e, 0xc3] as &[u8],
        &[0x8a, 0x06, 0xc3],
        &[0x8b, 0xd6, 0x8b, 0xf0, 0xc6, 0x06, 0x01, 0x8b, 0xf2, 0xc3],
    ] {
        let shown = shown(keeps);
        assert!(!shown.contains("unknown_esi"), "{shown}");
    }
}

/// mov edx, edi; mov edi, eax; mov byte [edi], 1; mov edi, edx; ret: EDI is
/// kept in EDX and is no argument.
#[test]
fn a_register_kept_in_another_is_not_read() {
    let shown = calling(
        &[],
        &[0xc3],
        &[0x8b, 0xd7, 0x8b, 0xf8, 0xc6, 0x07, 0x01, 0x8b, 0xfa, 0xc3],
    );
    assert!(shown.contains("sub_401060(eax)"), "{shown}");
    // Without the way back it is one.
    let shown = calling(
        &[],
        &[0xc3],
        &[0x8b, 0xd7, 0x8b, 0xf8, 0xc6, 0x07, 0x01, 0xc3],
    );
    assert!(!shown.contains("sub_401060(eax)"), "{shown}");
}

#[test]
fn a_register_the_body_sets_first_is_no_argument() {
    for callee in [
        // mov dl, 1; mov eax, edx; ret.
        &[0xb2u8, 0x01, 0x8b, 0xc2, 0xc3] as &[u8],
        // or eax, -1; ret, and and eax, 0; ret.
        &[0x83, 0xc8, 0xff, 0xc3],
        &[0x83, 0xe0, 0x00, 0xc3],
        // push ebp; mov ebp, esp; push eax; mov eax, 1; L: add esp, -4092;
        // push eax; dec eax; jne L; mov eax, [ebp-4]; xor eax, eax;
        // mov esp, ebp; pop ebp; ret.
        &[
            0x55, 0x8b, 0xec, 0x50, 0xb8, 1, 0, 0, 0, 0x81, 0xc4, 0x04, 0xf0, 0xff, 0xff, 0x50,
            0x48, 0x75, 0xf6, 0x8b, 0x45, 0xfc, 0x33, 0xc0, 0x8b, 0xe5, 0x5d, 0xc3,
        ],
    ] {
        let shown = calling(&[], &[0xc3], callee);
        assert!(shown.contains("sub_401060()"), "{shown}");
    }
    for callee in [
        // or eax, 1; ret.
        &[0x83u8, 0xc8, 0x01, 0xc3] as &[u8],
        // The large frame with mov [0x402000], eax after the load.
        &[
            0x55, 0x8b, 0xec, 0x50, 0xb8, 1, 0, 0, 0, 0x81, 0xc4, 0x04, 0xf0, 0xff, 0xff, 0x50,
            0x48, 0x75, 0xf6, 0x8b, 0x45, 0xfc, 0xa3, 0x00, 0x20, 0x40, 0x00, 0x8b, 0xe5, 0x5d,
            0xc3,
        ],
    ] {
        let shown = calling(&[], &[0xc3], callee);
        assert!(shown.contains("sub_401060(eax)"), "{shown}");
    }
}

/// A caller that sets EAX to -1 after the call reads no result.
#[test]
fn a_constant_written_with_or_reads_no_result() {
    let first = call(0x40, 0);
    let build = |after: &[u8]| text(&image(&[(0, LENGTH), (0x40, &first), (0x45, after)]), true);
    let shown = build(&[0x83, 0xc8, 0xff, 0xc3]);
    assert!(shown.contains("void sub_401000("), "{shown}");
    let shown = build(&[0x83, 0xc8, 0x01, 0xc3]);
    assert!(shown.contains("uint32_t sub_401000("), "{shown}");
}

/// push 1; call [p]; pop ecx; mov edx, [0x402004]; mov eax, [0x402008];
/// call [q]; ret: ECX holds what was pushed for the first call.
#[test]
fn a_cleaned_up_register_is_no_third_argument() {
    let mut code = vec![0x6a, 0x01];
    code.extend(THROUGH);
    code.extend([0x59, 0x8b, 0x15, 0x04, 0x20, 0x40, 0]);
    code.extend([0xa1, 0x08, 0x20, 0x40, 0]);
    code.extend([0xff, 0x15, 0x0c, 0x20, 0x40, 0, 0xc3]);
    let shown = text(&image(&[(0, &code)]), true);
    let last = shown
        .lines()
        .rfind(|line| line.contains("g_402004") && !line.contains("extern"))
        .unwrap_or_else(|| panic!("{shown}"));
    assert_eq!(last.matches("/*?*/").count(), 2, "{shown}");
}

/// push esi; mov esi, eax; mov eax, [0x402004]; push eax; call esi; pop esi;
/// ret: EAX brought the callee's address, which is no argument.
#[test]
fn the_address_of_the_callee_is_no_argument() {
    let code = [
        0x56, 0x8b, 0xf0, 0xa1, 0x04, 0x20, 0x40, 0, 0x50, 0xff, 0xd6, 0x5e, 0xc3,
    ];
    let shown = text(&image(&[(0, &code)]), true);
    assert!(shown.contains("(/*?*/ g_402004)"), "{shown}");
}

/// push 1; call [p]; push 2; push 3; call [p]; call [q]; ret: both ways of
/// sharing the words balance, and in one `p` takes one word each time.
#[test]
fn calls_through_one_pointer_agree_when_they_can() {
    let mut code = vec![0x6a, 0x01];
    code.extend(THROUGH);
    code.extend([0x6a, 0x02, 0x6a, 0x03]);
    code.extend(THROUGH);
    code.extend([0xff, 0x15, 0x04, 0x20, 0x40, 0, 0xc3]);
    let shown = text(&image(&[(0, &code)]), true);
    assert!(shown.contains("(/*?*/ 3)"), "{shown}");
    assert!(shown.contains("(/*?*/ 2)"), "{shown}");
}

/// A failed range check: four calls down, `call` of the import stub at
/// 0x401020 ends the program. push ecx; cmp eax, 5; jbe L; call check;
/// L: pop ecx; mov [ecx], eax; ret.
fn range_check(first: &[u8]) -> Vec<u8> {
    let mut code = vec![0x83, 0xf8, 0x05, 0x76, 0x05];
    code.extend(call(5, 0x30));
    code.extend([0x89, 0x01, 0xc3]);
    let mut parts = vec![(0, code), (0x20, vec![0xff, 0x25, 0x60, 0x21, 0x40, 0])];
    for level in 0..4usize {
        let at = 0x30 + 0x10 * level;
        let to = if level == 3 { 0x20 } else { at + 0x10 };
        let mut step = if level == 0 { first.to_vec() } else { vec![] };
        step.extend(call(at + step.len(), to));
        step.push(0xc3);
        parts.push((at, step));
    }
    let parts: Vec<(usize, &[u8])> = parts.iter().map(|(at, code)| (*at, &**code)).collect();
    image(&parts)
}

#[test]
fn a_call_that_ends_the_program_changes_no_register() {
    let shown = text_importing("ExitProcess", &range_check(&[]), true);
    assert!(!shown.contains("unknown"), "{shown}");
    let shown = text_importing("Sleep", &range_check(&[]), true);
    assert!(shown.contains("unknown_ecx"), "{shown}");
    // mov fs:[0], esp: what the callee raises may be caught there.
    let caught = [0x64, 0x89, 0x25, 0, 0, 0, 0];
    let shown = text_importing("ExitProcess", &range_check(&caught), true);
    assert!(shown.contains("unknown_ecx"), "{shown}");
}

/// A class at 0x4010b0 whose only method, at 0x401020, calls itself through
/// the table (`mov edx, 7; mov ecx, [eax]; call [ecx]; ret`), and one derived
/// from it at 0x401118 that overrides the method with `second`, at 0x401040.
fn overridden(second: &[u8]) -> Vec<u8> {
    let table = |class: u32, parent: u32, method: u32| {
        let mut table = vec![0; 76 + 8];
        for (at, word) in [
            (0, class),
            (76 - 44, class + 4),
            (76 - 40, 8),
            (76 - 36, parent),
            (76, method),
        ] {
            table[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        table[80..].copy_from_slice(b"\x03TIt");
        table
    };
    let mut start = call(0, 0x20).to_vec();
    start.push(0xc3);
    image(&[
        (0, &start),
        (0x10, &0x40_10b0u32.to_le_bytes()),
        (0x20, &[0xba, 7, 0, 0, 0, 0x8b, 0x08, 0xff, 0x11, 0xc3]),
        (0x40, second),
        (0x64, &table(0x40_10b0, 0, 0x40_1020)),
        (0xcc, &table(0x40_1118, 0x40_1010, 0x40_1040)),
    ])
}

#[test]
fn a_method_call_takes_what_the_methods_of_the_class_take() {
    // The override reads EDX, so the call passes it: mov [eax+4], edx; ret.
    let shown = text_at(&overridden(&[0x89, 0x50, 4, 0xc3]), true, 0x40_1020);
    assert!(shown.contains("methods of the object's class 1"), "{shown}");
    assert!(!shown.contains("/*?*/"), "{shown}");
    assert!(shown.contains("(eax, 7)"), "{shown}");
    // None of them reads EDX: it is no argument.
    let shown = text_at(&overridden(&[0x89, 0x40, 4, 0xc3]), true, 0x40_1020);
    assert!(shown.contains("(eax)"), "{shown}");
}

#[test]
fn methods_that_remove_different_words_say_nothing() {
    // The method returns with `ret`, its override with `ret 4`.
    let code = overridden(&[0x89, 0x50, 4, 0xc2, 4, 0]);
    let shown = text_at(&code, true, 0x40_1020);
    assert!(!shown.contains("methods of the object's class"), "{shown}");
    assert!(shown.contains("/*?*/"), "{shown}");
}

#[test]
fn a_method_only_the_class_table_names_is_a_function() {
    let image = delphi_image(&overridden(&[0x89, 0x50, 4, 0xc3]));
    let found = crate::discovery::discover(&image, Default::default());
    let method = found
        .candidates
        .iter()
        .find(|candidate| candidate.address == 0x40_1040);
    assert_eq!(
        method.unwrap().evidence,
        [crate::discovery::CandidateEvidence::DataPointer { slot: 0x40_1118 }]
    );
}

/// The body of @RaiseExcept as the run-time library has it: pop edx; push
/// the registers; push 7 and 1 and the handler; push edx; jmp [0x402000].
const RAISE: &[u8] = &[
    0x5a, 0x54, 0x55, 0x57, 0x56, 0x53, 0x50, 0x52, 0x54, 0x6a, 0x07, 0x6a, 0x01, 0x68, 0xde, 0xfa,
    0xed, 0x0e, 0x52, 0xff, 0x25, 0x00, 0x20, 0x40, 0x00,
];

/// mov eax, 1; call @RaiseExcept; mov eax, 2; ret: the code after the call
/// is dead, so the result is 1 and no return of 2 is shown.
fn raising(body: &[u8]) -> Vec<u8> {
    let mut code = vec![0xb8, 0x01, 0x00, 0x00, 0x00];
    code.extend(call(code.len(), 0x80));
    code.extend([0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3]);
    image(&[(0, &code), (0x80, body)])
}

#[test]
fn a_call_to_raise_does_not_return() {
    let shown = text(&raising(RAISE), true);
    assert!(!shown.contains("return 2"), "{shown}");
    // A routine that returns: its code after the call runs.
    let shown = text(&raising(&[0x90, 0xc3]), true);
    assert!(shown.contains("return 2"), "{shown}");
}

/// A numbered call from the function at 0x401020 (`mov si, 0xb012; call
/// @CallDynaInst; ret`) whose object is no known class: the parent's method
/// at 0x401060 (`ret`) and the child's at 0x401080 (`second`) both have the
/// number 0xb012, in the dynamic tables of the parent at 0x4011a0 and of the
/// child at 0x4011b0.
fn numbered(second: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0x90; 0x200];
    let mut put = |at: usize, code: &[u8]| bytes[at..at + code.len()].copy_from_slice(code);
    put(0, &call(0, 0x20));
    put(5, &[0xc3]);
    put(0x20, &[0x66, 0xbe, 0x12, 0xb0]);
    put(0x24, &call(0x24, 0x40));
    put(0x29, &[0xc3]);
    // @CallDynaInst: push eax; push ecx; mov eax, [eax]; call the lookup;
    // pop ecx; pop eax; je; jmp esi; ret.
    put(0x40, &[0x50, 0x51, 0x8b, 0x00]);
    put(0x44, &call(0x44, 0x50));
    put(0x49, &[0x59, 0x58, 0x74, 2, 0xff, 0xe6, 0xc3]);
    put(0x50, &[0xc3]);
    put(0x60, &[0xc3]);
    put(0x80, second);
    let table = |class: u32, parent: u32, method: u32, dynamics: u32| {
        let mut table = vec![0; 76 + 8];
        for (at, word) in [
            (0, class),
            (76 - 48, dynamics),
            (76 - 44, class + 4),
            (76 - 40, 8),
            (76 - 36, parent),
            (76, method),
        ] {
            table[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        table[80..].copy_from_slice(b"\x03TIt");
        table
    };
    let mut dynamics = |at: usize, method: u32| {
        bytes[at..at + 4].copy_from_slice(&[1, 0, 0x12, 0xb0]);
        bytes[at + 4..at + 8].copy_from_slice(&method.to_le_bytes());
    };
    dynamics(0x1a0, 0x40_1060);
    dynamics(0x1b0, 0x40_1080);
    let parent = table(0x40_1100, 0, 0x40_1060, 0x40_11a0);
    bytes[0xb4..0xb4 + parent.len()].copy_from_slice(&parent);
    let child = table(0x40_1180, 0x40_1100, 0x40_1080, 0x40_11b0);
    bytes[0x134..0x134 + child.len()].copy_from_slice(&child);
    bytes
}

#[test]
fn a_numbered_call_whose_methods_take_the_same_words_is_no_mark() {
    let shown = text_at(&numbered(&[0xc3]), true, 0x40_1020);
    assert!(shown.contains("every method with the number"), "{shown}");
    assert!(!shown.contains("/*?*/"), "{shown}");
}

#[test]
fn a_numbered_call_whose_methods_take_different_words_keeps_its_mark() {
    // The child's method returns with `ret 4`.
    let shown = text_at(&numbered(&[0xc2, 4, 0]), true, 0x40_1020);
    assert!(shown.contains("/*?*/"), "{shown}");
}

/// The class table of the class at 0x401100, shared by the fixtures: its
/// self pointer, size, parent, the methods table at 0x100 (one method at
/// 0x401060), its name at 0x104, and `info` as the type info word at 0xc4.
fn class_table(bytes: &mut [u8], info: u32) {
    let class = 0x40_1100u32;
    // The slots from -72 to -48 hold no table: zeros, not the fill.
    let words = [
        (0xb4, class),
        (0xb8, 0),
        (0xbc, 0),
        (0xc0, 0),
        (0xc4, info),
        (0xc8, 0),
        (0xcc, 0),
        (0xd0, 0),
        (0xd4, class + 4),
        (0xd8, 0x10),
        (0xdc, 0),
        (0x100, 0x40_1060),
    ];
    for (at, word) in words {
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    bytes[0x104..0x108].copy_from_slice(b"\x03TIt");
}

/// A function at 0x401020 that calls `setup` (code ending in the call and
/// `ret`) on an object in EBX of no known class. The class at 0x401100 has
/// no parent, a size of 0x10, one method at 0x401060 and one event at offset
/// 8, whose handler at 0x401150 takes Self and one integer.
fn unknown_event(setup: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0x90; 0x200];
    // The class: its type info at 0x401110, its name at 0x401104.
    class_table(&mut bytes, 0x40_1110);
    let mut put = |at: usize, code: &[u8]| bytes[at..at + code.len()].copy_from_slice(code);
    put(0, &call(0, 0x20));
    put(5, &[0xc3]);
    put(0x20, setup);
    put(0x60, &[0xc3]);
    // The type info: the class's name, its unit, one property: its type (a
    // cell at 0x401144 holding the handler at 0x401150), its getter a field
    // at 8, its name.
    put(0x110, &[7, 6]);
    put(0x112, b"TChild");
    put(0x122, &[1, b'U']);
    put(0x124, &[1, 0]);
    put(0x126, &0x40_1144u32.to_le_bytes());
    put(0x12a, &0xff00_0008u32.to_le_bytes());
    put(0x140, &[1, b'E']);
    put(0x144, &0x40_1150u32.to_le_bytes());
    // The handler: a procedure of Self and one integer parameter.
    put(0x150, &[8, 7]);
    put(0x152, b"TNotify");
    put(0x159, &[0, 1]);
    put(0x15b, &[0, 6]);
    put(0x15d, b"Sender");
    put(0x163, &[7]);
    put(0x164, b"Integer");
    bytes
}

#[test]
fn an_event_whose_setup_is_the_handlers_is_no_mark() {
    // `mov edx, ebx; mov eax, [ebx+0xc]; call [ebx+8]; ret`
    let shown = text_at(
        &unknown_event(&[0x89, 0xda, 0x8b, 0x43, 0x0c, 0xff, 0x53, 0x08, 0xc3]),
        true,
        0x40_1020,
    );
    assert!(shown.contains("type of every event"), "{shown}");
    assert!(!shown.contains("/*?*/"), "{shown}");
}

#[test]
fn an_event_without_the_edx_of_its_handler_keeps_its_mark() {
    // `mov eax, [ebx+0xc]; call [ebx+8]; ret`
    let shown = text_at(
        &unknown_event(&[0x8b, 0x43, 0x0c, 0xff, 0x53, 0x08, 0xc3]),
        true,
        0x40_1020,
    );
    assert!(shown.contains("/*?*/"), "{shown}");
    assert!(!shown.contains("type of every event"), "{shown}");
}

#[test]
fn an_event_with_a_push_its_handler_does_not_take_keeps_its_mark() {
    // `push ecx; mov edx, ebx; mov eax, [ebx+0xc]; call [ebx+8]; pop ecx; ret`:
    // the stack balances, so only the setup (one push short) refuses it.
    let balanced = [
        0x51, 0x89, 0xda, 0x8b, 0x43, 0x0c, 0xff, 0x53, 0x08, 0x59, 0xc3,
    ];
    let shown = text_at(&unknown_event(&balanced), true, 0x40_1020);
    assert!(shown.contains("opaque memory"), "{shown}");
    assert!(!shown.contains("type of every event"), "{shown}");
    // `mov edx, ebx; mov eax, [ebx+0xc]; push eax; call [ebx+8]; ret`:
    // the stack balance itself refuses this one, not the setup filter.
    let unbalanced = [0x89, 0xda, 0x8b, 0x43, 0x0c, 0x50, 0xff, 0x53, 0x08, 0xc3];
    let shown = text_at(&unknown_event(&unbalanced), true, 0x40_1020);
    assert!(shown.contains("/*?*/"), "{shown}");
    assert!(!shown.contains("type of every event"), "{shown}");
}

/// sar eax, 1; jns +3; adc eax, 0; ret: Delphi's signed halving.
#[test]
fn a_signed_divide_by_a_positive_constant_prints_the_plain_constant() {
    let halving = [0xd1, 0xf8, 0x79, 0x03, 0x83, 0xd0, 0x00, 0xc3];
    let shown = text(&image(&[(0, &halving)]), true);
    assert!(shown.contains("(int32_t)eax / 2"), "{shown}");
    assert!(!shown.contains("(int32_t)2"), "{shown}");
}

/// rep movsd, then `lea eax, [esi+edi]; ret`: the advanced ESI and EDI are
/// read, so the helper names both.
#[test]
fn a_rep_movsd_whose_advanced_registers_are_read_is_a_copy_helper() {
    let code = [0xf3, 0xa5, 0x8d, 0x04, 0x3e, 0xc3];
    let shown = text(&image(&[(0, &code)]), true);
    assert!(shown.contains("__copy32__esi__edi("), "{shown}");
    assert!(!shown.contains("__x86_string"), "{shown}");
}

/// rep movsd and `ret`: nothing it leaves is read, so the helper takes only
/// its inputs.
#[test]
fn a_rep_movsd_whose_advanced_registers_are_unused_is_a_plain_copy_helper() {
    let code = [0xf3, 0xa5, 0xc3];
    let shown = text(&image(&[(0, &code)]), true);
    assert!(shown.contains("__copy32("), "{shown}");
    assert!(!shown.contains("__x86_string"), "{shown}");
}

/// rep stosd, then `mov eax, edi; ret`: EDI is read after the fill.
#[test]
fn a_rep_stosd_whose_edi_is_read_is_a_fill_helper() {
    let code = [0xf3, 0xab, 0x89, 0xf8, 0xc3];
    let shown = text(&image(&[(0, &code)]), true);
    assert!(shown.contains("__fill32__edi("), "{shown}");
    assert!(!shown.contains("__x86_string"), "{shown}");
}

/// The same rep movsd in a program that is not Delphi stays opaque, as it
/// was before: no helper name is printed for it.
#[test]
fn a_rep_movsd_outside_delphi_stays_opaque_without_a_helper() {
    let code = [
        0xb9, 0x76, 0x00, 0x00, 0x00, 0xf3, 0xa5, 0x8d, 0x04, 0x3e, 0xc3,
    ];
    let shown = text(&image(&[(0, &code)]), false);
    assert!(
        shown.contains("__opaque(\"atomic or repeat prefix"),
        "{shown}"
    );
    assert!(
        !shown.contains("__copy32") && !shown.contains("__fill"),
        "{shown}"
    );
}

/// The routine at 0x401020 calls a method of an IDirectDraw7 that the entry
/// at 0x401000 made with the factory at 0x401050 (a `ret`): the entry passes
/// the global at 0x403000 and the IID at 0x401160 to it, then calls the
/// routine. The routine calls CreateClipper (slot 0x10, 4 words) through the
/// global. The class table at 0x401100 has no type info.
fn directx_object(iid: [u8; 16]) -> Vec<u8> {
    let mut bytes = vec![0x90; 0x200];
    class_table(&mut bytes, 0);
    bytes[0x160..0x170].copy_from_slice(&iid);
    let mut put = |at: usize, code: &[u8]| bytes[at..at + code.len()].copy_from_slice(code);
    // `push &G; push &IID; call factory; call routine; ret`
    let mut entry = vec![0x68];
    entry.extend_from_slice(&0x40_3000u32.to_le_bytes());
    entry.push(0x68);
    entry.extend_from_slice(&0x40_1160u32.to_le_bytes());
    entry.extend_from_slice(&call(0x0a, 0x50));
    entry.extend_from_slice(&call(0x0f, 0x20));
    entry.push(0xc3);
    put(0, &entry);
    // `push 0; push 0; push 0; mov eax,[G]; push eax; mov eax,[eax];
    //  call [eax+0x10]; ret`
    let mut user = vec![0x6a, 0, 0x6a, 0, 0x6a, 0, 0xa1];
    user.extend_from_slice(&0x40_3000u32.to_le_bytes());
    user.extend_from_slice(&[0x50, 0x8b, 0x00, 0xff, 0x50, 0x10, 0xc3]);
    put(0x20, &user);
    put(0x50, &[0xc3]);
    put(0x60, &[0xc3]);
    bytes
}

#[test]
fn a_call_through_a_directx_interface_takes_its_declared_words() {
    let iid = crate::directx7::INTERFACES
        .iter()
        .find(|found| found.name == "IDirectDraw7")
        .expect("interface")
        .iid;
    let shown = text_at(&directx_object(iid), true, 0x40_1020);
    assert!(shown.contains("the interface's declaration"), "{shown}");
    assert!(!shown.contains("/*?*/"), "{shown}");
    assert!(shown.contains("(g_403000, 0, 0, 0)"), "{shown}");
}

#[test]
fn a_call_through_a_directx_interface_without_its_iid_says_no_declaration() {
    let shown = text_at(&directx_object([0; 16]), true, 0x40_1020);
    assert!(!shown.contains("the interface's declaration"), "{shown}");
}

/// The function at 0x401020 (`mov edx, [eax+5]; call [edx+4]; ret`), whose
/// object is no known class, and two object types with the table pointer 5
/// (in the cells at 0x401100 and 0x401120): their methods at slot 4 are
/// `first` (at 0x401060) and `second` (at 0x401080).
fn object_call(first: &[u8], second: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0x90; 0x200];
    let mut put = |at: usize, code: &[u8]| bytes[at..at + code.len()].copy_from_slice(code);
    put(0x20, &[0x8b, 0x50, 0x05, 0xff, 0x52, 0x04, 0xc3]);
    put(0x60, first);
    put(0x80, second);
    put(0x40, &[0xc3]);
    // Two object types: size 16, table pointer 5, then the methods: the
    // first at slot 0, the one called at slot 4.
    let cell = |bytes: &mut [u8], at: usize, methods: &[u32]| {
        let base = 0x40_1000 + at as u32;
        let mut words = vec![base + 12, 16, 5];
        words.extend(methods);
        words.push(0);
        for (index, word) in words.iter().enumerate() {
            bytes[at + 4 * index..at + 4 * index + 4].copy_from_slice(&word.to_le_bytes());
        }
    };
    cell(&mut bytes, 0x100, &[0x40_1040, 0x40_1060]);
    cell(&mut bytes, 0x120, &[0x40_1040, 0x40_1080]);
    bytes
}

#[test]
fn an_object_call_whose_methods_take_only_eax_is_no_mark() {
    let shown = text_at(
        &object_call(&[0x85, 0xc0, 0xc3], &[0x85, 0xc0, 0xc3]),
        true,
        0x40_1020,
    );
    assert!(
        shown.contains("every object type whose table is there"),
        "{shown}"
    );
    assert!(!shown.contains("/*?*/"), "{shown}");
}

#[test]
fn an_object_call_whose_methods_take_edx_too_keeps_its_mark() {
    let both = [0x85, 0xc0, 0x85, 0xd2, 0xc3];
    let shown = text_at(&object_call(&both, &both), true, 0x40_1020);
    assert!(shown.contains("/*?*/"), "{shown}");
}

#[test]
fn an_object_call_whose_methods_pop_different_words_keeps_its_mark() {
    let shown = text_at(
        &object_call(&[0x85, 0xc0, 0xc3], &[0x85, 0xc0, 0xc2, 4, 0]),
        true,
        0x40_1020,
    );
    assert!(shown.contains("/*?*/"), "{shown}");
}

/// mov ecx, 2; push 0; push 0; dec ecx; jnz loop; push ecx; mov eax, ecx;
/// pop ecx; ret: the loop that clears two words leaves ECX at 0.
#[test]
fn the_prologue_loop_that_clears_the_locals_leaves_ecx_zero() {
    let code = [
        0xb9, 0x02, 0x00, 0x00, 0x00, 0x6a, 0x00, 0x6a, 0x00, 0x49, 0x75, 0xf9, 0x51, 0x8b, 0xc1,
        0x59, 0xc3,
    ];
    let shown = text(&code, true);
    assert!(!shown.contains("unknown_ecx"), "{shown}");
    assert!(shown.contains("sets the locals to 0"), "{shown}");
    // The pushed ECX and the `mov eax, ecx` after the loop are both 0.
    assert!(shown.contains("local_14 = 0;"), "{shown}");
    assert!(shown.contains("return 0;"), "{shown}");
}

/// `body` and a jump over `xor eax, eax; ret` to `mov eax, 1; ret`.
fn chooses(body: &[u8], jump: u8) -> Vec<u8> {
    let mut code = body.to_vec();
    code.extend([jump, 0x03, 0x33, 0xc0, 0xc3, 0xb8, 1, 0, 0, 0, 0xc3]);
    code
}

/// `bt [eax], edx`, `bt [eax], 5`, `bt eax, edx`, `bt ds:[401000h], edx`
/// and `bts [eax], edx`, each with `jb` and `jae`.
#[test]
fn a_bit_test_and_its_jump_are_one_plain_condition() {
    for body in [
        &[0x0f, 0xa3, 0x10][..],
        &[0x0f, 0xba, 0x20, 0x05],
        &[0x0f, 0xa3, 0xd0],
        &[0x0f, 0xa3, 0x15, 0x00, 0x10, 0x40, 0x00],
        &[0x0f, 0xab, 0x10],
    ] {
        for jump in [0x72, 0x73] {
            let shown = text(&chooses(body, jump), true);
            for mark in [
                "__opaque",
                "unknown",
                "__x86",
                "flags",
                "__sext",
                "__extract",
            ] {
                assert!(!shown.contains(mark), "{mark}: {shown}");
            }
        }
    }
    let shown = text(&chooses(&[0x0f, 0xba, 0x20, 0x05], 0x72), true);
    assert!(
        shown.contains("if ((*eax & 0x20) != 0) return 1;"),
        "{shown}"
    );
    let shown = text(&chooses(&[0x0f, 0xba, 0x20, 0x05], 0x73), true);
    assert!(
        shown.contains("if ((*eax & 0x20) == 0) return 1;"),
        "{shown}"
    );
}

/// `bts [eax], edx` stores the byte with the bit set, and a bit test leaves
/// ZF as `cmp ecx, 7` before it set it.
#[test]
fn a_bit_test_stores_its_byte_and_keeps_the_zero_flag() {
    let shown = text(&chooses(&[0x0f, 0xab, 0x10], 0x72), true);
    assert!(shown.contains(" | "), "{shown}");
    let shown = text(&chooses(&[0x83, 0xf9, 0x07, 0x0f, 0xa3, 0x10], 0x74), true);
    assert!(shown.contains("ecx == 7"), "{shown}");
}

/// `lock dec [eax]` with `jne`: a decrement and a comparison.
#[test]
fn a_locked_counter_is_a_plain_one() {
    let shown = text(&chooses(&[0xf0, 0xff, 0x08], 0x75), true);
    assert!(shown.contains("*eax = v1 - 1;"), "{shown}");
    assert!(shown.contains("if (v1 != 1) return 1;"), "{shown}");
}

#[test]
fn outside_delphi_a_bit_test_stays_opaque() {
    for body in [&[0x0f, 0xa3, 0x10][..], &[0xf0, 0xff, 0x08]] {
        let shown = text(&chooses(body, 0x72), false);
        assert!(shown.contains("__opaque"), "{shown}");
    }
}
