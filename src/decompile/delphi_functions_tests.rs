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
