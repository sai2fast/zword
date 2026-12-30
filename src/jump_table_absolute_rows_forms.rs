//! Machine code of dispatches through a table of addresses with a call
//! between the guard and the jump. GNU as made the bytes, and the comments are
//! objdump's. The table is at 0x402000, and the callee is one `ret` behind the
//! function.

use super::super::forms::Form;

#[rustfmt::skip]
pub(super) const KEPT_OVER_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x0c,                                     // 0x401006 jae 401014
        0xe8, 0x27, 0x00, 0x00, 0x00,                   // 0x401008 call 401034
        0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00,       // 0x40100d jmp [rbx*8+0x402000]
        0x31, 0xc0,                                     // 0x401014 xor eax,eax
        0x5b,                                           // 0x401016 pop rbx
        0xc3,                                           // 0x401017 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401018 mov eax,0x0
        0x5b,                                           // 0x40101d pop rbx
        0xc3,                                           // 0x40101e ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x40101f mov eax,0x1
        0x5b,                                           // 0x401024 pop rbx
        0xc3,                                           // 0x401025 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401026 mov eax,0x2
        0x5b,                                           // 0x40102b pop rbx
        0xc3,                                           // 0x40102c ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x40102d mov eax,0x3
        0x5b,                                           // 0x401032 pop rbx
        0xc3,                                           // 0x401033 ret
        0xc3,                                           // 0x401034 ret
    ],
    size: 0x34,
    jump: 0x40100d,
    cases: &[0x401018, 0x40101f, 0x401026, 0x40102d],
};

#[rustfmt::skip]
pub(super) const COPIED_BEHIND_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x03,                               // 0x401003 cmp ebx,0x3
        0x77, 0x0e,                                     // 0x401006 ja 401016
        0xe8, 0x29, 0x00, 0x00, 0x00,                   // 0x401008 call 401036
        0x89, 0xd8,                                     // 0x40100d mov eax,ebx
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x40100f jmp [rax*8+0x402000]
        0x31, 0xc0,                                     // 0x401016 xor eax,eax
        0x5b,                                           // 0x401018 pop rbx
        0xc3,                                           // 0x401019 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101a mov eax,0x0
        0x5b,                                           // 0x40101f pop rbx
        0xc3,                                           // 0x401020 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401021 mov eax,0x1
        0x5b,                                           // 0x401026 pop rbx
        0xc3,                                           // 0x401027 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401028 mov eax,0x2
        0x5b,                                           // 0x40102d pop rbx
        0xc3,                                           // 0x40102e ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x40102f mov eax,0x3
        0x5b,                                           // 0x401034 pop rbx
        0xc3,                                           // 0x401035 ret
        0xc3,                                           // 0x401036 ret
    ],
    size: 0x36,
    jump: 0x40100f,
    cases: &[0x40101a, 0x401021, 0x401028, 0x40102f],
};

#[rustfmt::skip]
pub(super) const COPIED_BEFORE_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x83, 0xff, 0x04,                               // 0x401001 cmp edi,0x4
        0x73, 0x0e,                                     // 0x401004 jae 401014
        0x89, 0xfb,                                     // 0x401006 mov ebx,edi
        0xe8, 0x27, 0x00, 0x00, 0x00,                   // 0x401008 call 401034
        0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00,       // 0x40100d jmp [rbx*8+0x402000]
        0x31, 0xc0,                                     // 0x401014 xor eax,eax
        0x5b,                                           // 0x401016 pop rbx
        0xc3,                                           // 0x401017 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401018 mov eax,0x0
        0x5b,                                           // 0x40101d pop rbx
        0xc3,                                           // 0x40101e ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x40101f mov eax,0x1
        0x5b,                                           // 0x401024 pop rbx
        0xc3,                                           // 0x401025 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401026 mov eax,0x2
        0x5b,                                           // 0x40102b pop rbx
        0xc3,                                           // 0x40102c ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x40102d mov eax,0x3
        0x5b,                                           // 0x401032 pop rbx
        0xc3,                                           // 0x401033 ret
        0xc3,                                           // 0x401034 ret
    ],
    size: 0x34,
    jump: 0x40100d,
    cases: &[0x401018, 0x40101f, 0x401026, 0x40102d],
};

#[rustfmt::skip]
pub(super) const ROW_LOADED_FIRST: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x12,                                     // 0x401006 jae 40101a
        0xe8, 0x2d, 0x00, 0x00, 0x00,                   // 0x401008 call 40103a
        0x48, 0x8b, 0x04, 0xdd, 0x00, 0x20, 0x40, 0x00, // 0x40100d mov rax,[rbx*8+0x402000]
        0x48, 0x89, 0xc7,                               // 0x401015 mov rdi,rax
        0xff, 0xe0,                                     // 0x401018 jmp rax
        0x31, 0xc0,                                     // 0x40101a xor eax,eax
        0x5b,                                           // 0x40101c pop rbx
        0xc3,                                           // 0x40101d ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101e mov eax,0x0
        0x5b,                                           // 0x401023 pop rbx
        0xc3,                                           // 0x401024 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401025 mov eax,0x1
        0x5b,                                           // 0x40102a pop rbx
        0xc3,                                           // 0x40102b ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40102c mov eax,0x2
        0x5b,                                           // 0x401031 pop rbx
        0xc3,                                           // 0x401032 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401033 mov eax,0x3
        0x5b,                                           // 0x401038 pop rbx
        0xc3,                                           // 0x401039 ret
        0xc3,                                           // 0x40103a ret
    ],
    size: 0x3a,
    jump: 0x401018,
    cases: &[0x40101e, 0x401025, 0x40102c, 0x401033],
};

#[rustfmt::skip]
pub(super) const TWO_GUARDS: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x85, 0xf6,                                     // 0x401003 test esi,esi
        0x74, 0x0c,                                     // 0x401005 je 401013
        0x83, 0xfb, 0x02,                               // 0x401007 cmp ebx,0x2
        0x73, 0x0c,                                     // 0x40100a jae 401018
        0xe8, 0x30, 0x00, 0x00, 0x00,                   // 0x40100c call 401041
        0xeb, 0x09,                                     // 0x401011 jmp 40101c
        0x83, 0xfb, 0x03,                               // 0x401013 cmp ebx,0x3
        0x76, 0x04,                                     // 0x401016 jbe 40101c
        0x31, 0xc0,                                     // 0x401018 xor eax,eax
        0x5b,                                           // 0x40101a pop rbx
        0xc3,                                           // 0x40101b ret
        0x89, 0xd8,                                     // 0x40101c mov eax,ebx
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x40101e jmp [rax*8+0x402000]
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401025 mov eax,0x0
        0x5b,                                           // 0x40102a pop rbx
        0xc3,                                           // 0x40102b ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x40102c mov eax,0x1
        0x5b,                                           // 0x401031 pop rbx
        0xc3,                                           // 0x401032 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401033 mov eax,0x2
        0x5b,                                           // 0x401038 pop rbx
        0xc3,                                           // 0x401039 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x40103a mov eax,0x3
        0x5b,                                           // 0x40103f pop rbx
        0xc3,                                           // 0x401040 ret
        0xc3,                                           // 0x401041 ret
    ],
    size: 0x41,
    jump: 0x40101e,
    cases: &[0x401025, 0x40102c, 0x401033, 0x40103a],
};

#[rustfmt::skip]
pub(super) const ONE_WAY_UNGUARDED: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x85, 0xf6,                                     // 0x401003 test esi,esi
        0x74, 0x0a,                                     // 0x401005 je 401011
        0x83, 0xfb, 0x04,                               // 0x401007 cmp ebx,0x4
        0x73, 0x0e,                                     // 0x40100a jae 40101a
        0xe8, 0x29, 0x00, 0x00, 0x00,                   // 0x40100c call 40103a
        0x89, 0xd8,                                     // 0x401011 mov eax,ebx
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x401013 jmp [rax*8+0x402000]
        0x31, 0xc0,                                     // 0x40101a xor eax,eax
        0x5b,                                           // 0x40101c pop rbx
        0xc3,                                           // 0x40101d ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101e mov eax,0x0
        0x5b,                                           // 0x401023 pop rbx
        0xc3,                                           // 0x401024 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401025 mov eax,0x1
        0x5b,                                           // 0x40102a pop rbx
        0xc3,                                           // 0x40102b ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40102c mov eax,0x2
        0x5b,                                           // 0x401031 pop rbx
        0xc3,                                           // 0x401032 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401033 mov eax,0x3
        0x5b,                                           // 0x401038 pop rbx
        0xc3,                                           // 0x401039 ret
        0xc3,                                           // 0x40103a ret
    ],
    size: 0x3a,
    jump: 0x401013,
    cases: &[0x40101e, 0x401025, 0x40102c, 0x401033],
};

#[rustfmt::skip]
pub(super) const WHOLE_INDEX_OVER_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x0f,                                     // 0x401006 jae 401017
        0xe8, 0x2a, 0x00, 0x00, 0x00,                   // 0x401008 call 401037
        0x48, 0x89, 0xd8,                               // 0x40100d mov rax,rbx
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x401010 jmp [rax*8+0x402000]
        0x31, 0xc0,                                     // 0x401017 xor eax,eax
        0x5b,                                           // 0x401019 pop rbx
        0xc3,                                           // 0x40101a ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101b mov eax,0x0
        0x5b,                                           // 0x401020 pop rbx
        0xc3,                                           // 0x401021 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401022 mov eax,0x1
        0x5b,                                           // 0x401027 pop rbx
        0xc3,                                           // 0x401028 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401029 mov eax,0x2
        0x5b,                                           // 0x40102e pop rbx
        0xc3,                                           // 0x40102f ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401030 mov eax,0x3
        0x5b,                                           // 0x401035 pop rbx
        0xc3,                                           // 0x401036 ret
        0xc3,                                           // 0x401037 ret
    ],
    size: 0x37,
    jump: 0x401010,
    cases: &[0x40101b, 0x401022, 0x401029, 0x401030],
};

#[rustfmt::skip]
pub(super) const SPILLED_OVER_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x48, 0x83, 0xec, 0x20,                         // 0x401001 sub rsp,0x20
        0x83, 0xff, 0x04,                               // 0x401005 cmp edi,0x4
        0x73, 0x1c,                                     // 0x401008 jae 401026
        0x89, 0xff,                                     // 0x40100a mov edi,edi
        0x48, 0x89, 0x7c, 0x24, 0x18,                   // 0x40100c mov [rsp+0x18],rdi
        0xe8, 0x34, 0x00, 0x00, 0x00,                   // 0x401011 call 40104a
        0x48, 0x8b, 0x44, 0x24, 0x18,                   // 0x401016 mov rax,[rsp+0x18]
        0x48, 0x83, 0xc4, 0x20,                         // 0x40101b add rsp,0x20
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x40101f jmp [rax*8+0x402000]
        0x48, 0x83, 0xc4, 0x20,                         // 0x401026 add rsp,0x20
        0x31, 0xc0,                                     // 0x40102a xor eax,eax
        0x5b,                                           // 0x40102c pop rbx
        0xc3,                                           // 0x40102d ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40102e mov eax,0x0
        0x5b,                                           // 0x401033 pop rbx
        0xc3,                                           // 0x401034 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401035 mov eax,0x1
        0x5b,                                           // 0x40103a pop rbx
        0xc3,                                           // 0x40103b ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40103c mov eax,0x2
        0x5b,                                           // 0x401041 pop rbx
        0xc3,                                           // 0x401042 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401043 mov eax,0x3
        0x5b,                                           // 0x401048 pop rbx
        0xc3,                                           // 0x401049 ret
        0xc3,                                           // 0x40104a ret
    ],
    size: 0x4a,
    jump: 0x40101f,
    cases: &[0x40102e, 0x401035, 0x40103c, 0x401043],
};

#[rustfmt::skip]
pub(super) const ENTERED_BEHIND_GUARD: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x0e,                                     // 0x401006 jae 401016
        0xe8, 0x26, 0x00, 0x00, 0x00,                   // 0x401008 call 401033
        0x89, 0xd8,                                     // 0x40100d mov eax,ebx
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x40100f jmp [rax*8+0x402000]
        0x31, 0xc0,                                     // 0x401016 xor eax,eax
        0x5b,                                           // 0x401018 pop rbx
        0xc3,                                           // 0x401019 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101a mov eax,0x0
        0x5b,                                           // 0x40101f pop rbx
        0xc3,                                           // 0x401020 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401021 mov eax,0x1
        0x5b,                                           // 0x401026 pop rbx
        0xc3,                                           // 0x401027 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401028 mov eax,0x2
        0x5b,                                           // 0x40102d pop rbx
        0xc3,                                           // 0x40102e ret
        0x89, 0xf3,                                     // 0x40102f mov ebx,esi
        0xeb, 0xd5,                                     // 0x401031 jmp 401008
        0xc3,                                           // 0x401033 ret
    ],
    size: 0x33,
    jump: 0x40100f,
    cases: &[0x40101a, 0x401021, 0x401028, 0x40102f],
};

#[rustfmt::skip]
pub(super) const LOOP_TO_GUARD: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x0e,                                     // 0x401006 jae 401016
        0xe8, 0x26, 0x00, 0x00, 0x00,                   // 0x401008 call 401033
        0x89, 0xd8,                                     // 0x40100d mov eax,ebx
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x40100f jmp [rax*8+0x402000]
        0x31, 0xc0,                                     // 0x401016 xor eax,eax
        0x5b,                                           // 0x401018 pop rbx
        0xc3,                                           // 0x401019 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101a mov eax,0x0
        0x5b,                                           // 0x40101f pop rbx
        0xc3,                                           // 0x401020 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401021 mov eax,0x1
        0x5b,                                           // 0x401026 pop rbx
        0xc3,                                           // 0x401027 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401028 mov eax,0x2
        0x5b,                                           // 0x40102d pop rbx
        0xc3,                                           // 0x40102e ret
        0x89, 0xf3,                                     // 0x40102f mov ebx,esi
        0xeb, 0xd0,                                     // 0x401031 jmp 401003
        0xc3,                                           // 0x401033 ret
    ],
    size: 0x33,
    jump: 0x40100f,
    cases: &[0x40101a, 0x401021, 0x401028, 0x40102f],
};

#[rustfmt::skip]
pub(super) const INDEX_IN_CALLER_SAVED: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xf9,                                     // 0x401001 mov ecx,edi
        0x83, 0xf9, 0x04,                               // 0x401003 cmp ecx,0x4
        0x73, 0x0e,                                     // 0x401006 jae 401016
        0xe8, 0x29, 0x00, 0x00, 0x00,                   // 0x401008 call 401036
        0x89, 0xc8,                                     // 0x40100d mov eax,ecx
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x40100f jmp [rax*8+0x402000]
        0x31, 0xc0,                                     // 0x401016 xor eax,eax
        0x5b,                                           // 0x401018 pop rbx
        0xc3,                                           // 0x401019 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101a mov eax,0x0
        0x5b,                                           // 0x40101f pop rbx
        0xc3,                                           // 0x401020 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401021 mov eax,0x1
        0x5b,                                           // 0x401026 pop rbx
        0xc3,                                           // 0x401027 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401028 mov eax,0x2
        0x5b,                                           // 0x40102d pop rbx
        0xc3,                                           // 0x40102e ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x40102f mov eax,0x3
        0x5b,                                           // 0x401034 pop rbx
        0xc3,                                           // 0x401035 ret
        0xc3,                                           // 0x401036 ret
    ],
    size: 0x36,
    jump: 0x40100f,
    cases: &[0x40101a, 0x401021, 0x401028, 0x40102f],
};

#[rustfmt::skip]
pub(super) const WRITTEN_BEHIND_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x0e,                                     // 0x401006 jae 401016
        0xe8, 0x29, 0x00, 0x00, 0x00,                   // 0x401008 call 401036
        0x89, 0xc3,                                     // 0x40100d mov ebx,eax
        0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00,       // 0x40100f jmp [rbx*8+0x402000]
        0x31, 0xc0,                                     // 0x401016 xor eax,eax
        0x5b,                                           // 0x401018 pop rbx
        0xc3,                                           // 0x401019 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101a mov eax,0x0
        0x5b,                                           // 0x40101f pop rbx
        0xc3,                                           // 0x401020 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401021 mov eax,0x1
        0x5b,                                           // 0x401026 pop rbx
        0xc3,                                           // 0x401027 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401028 mov eax,0x2
        0x5b,                                           // 0x40102d pop rbx
        0xc3,                                           // 0x40102e ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x40102f mov eax,0x3
        0x5b,                                           // 0x401034 pop rbx
        0xc3,                                           // 0x401035 ret
        0xc3,                                           // 0x401036 ret
    ],
    size: 0x36,
    jump: 0x40100f,
    cases: &[0x40101a, 0x401021, 0x401028, 0x40102f],
};

#[rustfmt::skip]
pub(super) const WRITTEN_ON_ONE_PATH: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x12,                                     // 0x401006 jae 40101a
        0x85, 0xf6,                                     // 0x401008 test esi,esi
        0x74, 0x02,                                     // 0x40100a je 40100e
        0x89, 0xf3,                                     // 0x40100c mov ebx,esi
        0xe8, 0x27, 0x00, 0x00, 0x00,                   // 0x40100e call 40103a
        0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00,       // 0x401013 jmp [rbx*8+0x402000]
        0x31, 0xc0,                                     // 0x40101a xor eax,eax
        0x5b,                                           // 0x40101c pop rbx
        0xc3,                                           // 0x40101d ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101e mov eax,0x0
        0x5b,                                           // 0x401023 pop rbx
        0xc3,                                           // 0x401024 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401025 mov eax,0x1
        0x5b,                                           // 0x40102a pop rbx
        0xc3,                                           // 0x40102b ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40102c mov eax,0x2
        0x5b,                                           // 0x401031 pop rbx
        0xc3,                                           // 0x401032 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401033 mov eax,0x3
        0x5b,                                           // 0x401038 pop rbx
        0xc3,                                           // 0x401039 ret
        0xc3,                                           // 0x40103a ret
    ],
    size: 0x3a,
    jump: 0x401013,
    cases: &[0x40101e, 0x401025, 0x40102c, 0x401033],
};

#[rustfmt::skip]
pub(super) const ADDRESS_TAKEN: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x48, 0x83, 0xec, 0x20,                         // 0x401001 sub rsp,0x20
        0x83, 0xff, 0x04,                               // 0x401005 cmp edi,0x4
        0x73, 0x21,                                     // 0x401008 jae 40102b
        0x89, 0xff,                                     // 0x40100a mov edi,edi
        0x48, 0x89, 0x7c, 0x24, 0x18,                   // 0x40100c mov [rsp+0x18],rdi
        0x48, 0x8d, 0x7c, 0x24, 0x18,                   // 0x401011 lea rdi,[rsp+0x18]
        0xe8, 0x34, 0x00, 0x00, 0x00,                   // 0x401016 call 40104f
        0x48, 0x8b, 0x44, 0x24, 0x18,                   // 0x40101b mov rax,[rsp+0x18]
        0x48, 0x83, 0xc4, 0x20,                         // 0x401020 add rsp,0x20
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x401024 jmp [rax*8+0x402000]
        0x48, 0x83, 0xc4, 0x20,                         // 0x40102b add rsp,0x20
        0x31, 0xc0,                                     // 0x40102f xor eax,eax
        0x5b,                                           // 0x401031 pop rbx
        0xc3,                                           // 0x401032 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401033 mov eax,0x0
        0x5b,                                           // 0x401038 pop rbx
        0xc3,                                           // 0x401039 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x40103a mov eax,0x1
        0x5b,                                           // 0x40103f pop rbx
        0xc3,                                           // 0x401040 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401041 mov eax,0x2
        0x5b,                                           // 0x401046 pop rbx
        0xc3,                                           // 0x401047 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401048 mov eax,0x3
        0x5b,                                           // 0x40104d pop rbx
        0xc3,                                           // 0x40104e ret
        0xc3,                                           // 0x40104f ret
    ],
    size: 0x4f,
    jump: 0x401024,
    cases: &[0x401033, 0x40103a, 0x401041, 0x401048],
};

#[rustfmt::skip]
pub(super) const FRAME_SLOT_OVER_CALL: Form = Form {
    code: &[
        0x55,                                           // 0x401000 push rbp
        0x48, 0x89, 0xe5,                               // 0x401001 mov rbp,rsp
        0x48, 0x83, 0xec, 0x20,                         // 0x401004 sub rsp,0x20
        0x83, 0xff, 0x04,                               // 0x401008 cmp edi,0x4
        0x73, 0x16,                                     // 0x40100b jae 401023
        0x89, 0xff,                                     // 0x40100d mov edi,edi
        0x48, 0x89, 0x7d, 0xf8,                         // 0x40100f mov [rbp-0x8],rdi
        0xe8, 0x2b, 0x00, 0x00, 0x00,                   // 0x401013 call 401043
        0x48, 0x8b, 0x45, 0xf8,                         // 0x401018 mov rax,[rbp-0x8]
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x40101c jmp [rax*8+0x402000]
        0x31, 0xc0,                                     // 0x401023 xor eax,eax
        0xc9,                                           // 0x401025 leave
        0xc3,                                           // 0x401026 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401027 mov eax,0x0
        0xc9,                                           // 0x40102c leave
        0xc3,                                           // 0x40102d ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x40102e mov eax,0x1
        0xc9,                                           // 0x401033 leave
        0xc3,                                           // 0x401034 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401035 mov eax,0x2
        0xc9,                                           // 0x40103a leave
        0xc3,                                           // 0x40103b ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x40103c mov eax,0x3
        0xc9,                                           // 0x401041 leave
        0xc3,                                           // 0x401042 ret
        0xc3,                                           // 0x401043 ret
    ],
    size: 0x43,
    jump: 0x40101c,
    cases: &[0x401027, 0x40102e, 0x401035, 0x40103c],
};

#[rustfmt::skip]
pub(super) const MEMORY_OVER_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x48, 0x89, 0xfb,                               // 0x401001 mov rbx,rdi
        0x83, 0x3b, 0x04,                               // 0x401004 cmp [rbx],0x4
        0x73, 0x0e,                                     // 0x401007 jae 401017
        0xe8, 0x29, 0x00, 0x00, 0x00,                   // 0x401009 call 401037
        0x8b, 0x03,                                     // 0x40100e mov eax,[rbx]
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x401010 jmp [rax*8+0x402000]
        0x31, 0xc0,                                     // 0x401017 xor eax,eax
        0x5b,                                           // 0x401019 pop rbx
        0xc3,                                           // 0x40101a ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101b mov eax,0x0
        0x5b,                                           // 0x401020 pop rbx
        0xc3,                                           // 0x401021 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401022 mov eax,0x1
        0x5b,                                           // 0x401027 pop rbx
        0xc3,                                           // 0x401028 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401029 mov eax,0x2
        0x5b,                                           // 0x40102e pop rbx
        0xc3,                                           // 0x40102f ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401030 mov eax,0x3
        0x5b,                                           // 0x401035 pop rbx
        0xc3,                                           // 0x401036 ret
        0xc3,                                           // 0x401037 ret
    ],
    size: 0x37,
    jump: 0x401010,
    cases: &[0x40101b, 0x401022, 0x401029, 0x401030],
};

#[rustfmt::skip]
pub(super) const CALL_BEHIND_ROW_LOAD: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x0f,                                     // 0x401006 jae 401017
        0x48, 0x8b, 0x04, 0xdd, 0x00, 0x20, 0x40, 0x00, // 0x401008 mov rax,[rbx*8+0x402000]
        0xe8, 0x22, 0x00, 0x00, 0x00,                   // 0x401010 call 401037
        0xff, 0xe0,                                     // 0x401015 jmp rax
        0x31, 0xc0,                                     // 0x401017 xor eax,eax
        0x5b,                                           // 0x401019 pop rbx
        0xc3,                                           // 0x40101a ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101b mov eax,0x0
        0x5b,                                           // 0x401020 pop rbx
        0xc3,                                           // 0x401021 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401022 mov eax,0x1
        0x5b,                                           // 0x401027 pop rbx
        0xc3,                                           // 0x401028 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401029 mov eax,0x2
        0x5b,                                           // 0x40102e pop rbx
        0xc3,                                           // 0x40102f ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401030 mov eax,0x3
        0x5b,                                           // 0x401035 pop rbx
        0xc3,                                           // 0x401036 ret
        0xc3,                                           // 0x401037 ret
    ],
    size: 0x37,
    jump: 0x401015,
    cases: &[0x40101b, 0x401022, 0x401029, 0x401030],
};

#[rustfmt::skip]
pub(super) const NOTRACK: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x0d,                                     // 0x401006 jae 401015
        0xe8, 0x28, 0x00, 0x00, 0x00,                   // 0x401008 call 401035
        0x3e, 0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00, // 0x40100d notrack jmp [rbx*8+0x402000]
        0x31, 0xc0,                                     // 0x401015 xor eax,eax
        0x5b,                                           // 0x401017 pop rbx
        0xc3,                                           // 0x401018 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401019 mov eax,0x0
        0x5b,                                           // 0x40101e pop rbx
        0xc3,                                           // 0x40101f ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401020 mov eax,0x1
        0x5b,                                           // 0x401025 pop rbx
        0xc3,                                           // 0x401026 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401027 mov eax,0x2
        0x5b,                                           // 0x40102c pop rbx
        0xc3,                                           // 0x40102d ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x40102e mov eax,0x3
        0x5b,                                           // 0x401033 pop rbx
        0xc3,                                           // 0x401034 ret
        0xc3,                                           // 0x401035 ret
    ],
    size: 0x35,
    jump: 0x40100d,
    cases: &[0x401019, 0x401020, 0x401027, 0x40102e],
};

#[rustfmt::skip]
pub(super) const MASKED_OVER_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xe3, 0x03,                               // 0x401003 and ebx,0x3
        0xe8, 0x27, 0x00, 0x00, 0x00,                   // 0x401006 call 401032
        0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00,       // 0x40100b jmp [rbx*8+0x402000]
        0x31, 0xc0,                                     // 0x401012 xor eax,eax
        0x5b,                                           // 0x401014 pop rbx
        0xc3,                                           // 0x401015 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401016 mov eax,0x0
        0x5b,                                           // 0x40101b pop rbx
        0xc3,                                           // 0x40101c ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x40101d mov eax,0x1
        0x5b,                                           // 0x401022 pop rbx
        0xc3,                                           // 0x401023 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401024 mov eax,0x2
        0x5b,                                           // 0x401029 pop rbx
        0xc3,                                           // 0x40102a ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x40102b mov eax,0x3
        0x5b,                                           // 0x401030 pop rbx
        0xc3,                                           // 0x401031 ret
        0xc3,                                           // 0x401032 ret
    ],
    size: 0x32,
    jump: 0x40100b,
    cases: &[0x401016, 0x40101d, 0x401024, 0x40102b],
};

#[rustfmt::skip]
pub(super) const COMPUTED_BEHIND_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0xfc,                               // 0x401003 cmp ebx,0xfffffffc
        0x72, 0x12,                                     // 0x401006 jb 40101a
        0x41, 0x89, 0xf4,                               // 0x401008 mov r12d,esi
        0xe8, 0x2a, 0x00, 0x00, 0x00,                   // 0x40100b call 40103a
        0x83, 0xc3, 0x04,                               // 0x401010 add ebx,0x4
        0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00,       // 0x401013 jmp [rbx*8+0x402000]
        0x31, 0xc0,                                     // 0x40101a xor eax,eax
        0x5b,                                           // 0x40101c pop rbx
        0xc3,                                           // 0x40101d ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101e mov eax,0x0
        0x5b,                                           // 0x401023 pop rbx
        0xc3,                                           // 0x401024 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401025 mov eax,0x1
        0x5b,                                           // 0x40102a pop rbx
        0xc3,                                           // 0x40102b ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40102c mov eax,0x2
        0x5b,                                           // 0x401031 pop rbx
        0xc3,                                           // 0x401032 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401033 mov eax,0x3
        0x5b,                                           // 0x401038 pop rbx
        0xc3,                                           // 0x401039 ret
        0xc3,                                           // 0x40103a ret
    ],
    size: 0x3a,
    jump: 0x401013,
    cases: &[0x40101e, 0x401025, 0x40102c, 0x401033],
};

#[rustfmt::skip]
pub(super) const COMPUTED_BEFORE_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x83, 0xff, 0xfc,                               // 0x401001 cmp edi,0xfffffffc
        0x72, 0x12,                                     // 0x401004 jb 401018
        0x8d, 0x5f, 0x04,                               // 0x401006 lea ebx,[rdi+0x4]
        0x41, 0x89, 0xf4,                               // 0x401009 mov r12d,esi
        0xe8, 0x27, 0x00, 0x00, 0x00,                   // 0x40100c call 401038
        0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00,       // 0x401011 jmp [rbx*8+0x402000]
        0x31, 0xc0,                                     // 0x401018 xor eax,eax
        0x5b,                                           // 0x40101a pop rbx
        0xc3,                                           // 0x40101b ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x40101c mov eax,0x0
        0x5b,                                           // 0x401021 pop rbx
        0xc3,                                           // 0x401022 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401023 mov eax,0x1
        0x5b,                                           // 0x401028 pop rbx
        0xc3,                                           // 0x401029 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40102a mov eax,0x2
        0x5b,                                           // 0x40102f pop rbx
        0xc3,                                           // 0x401030 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401031 mov eax,0x3
        0x5b,                                           // 0x401036 pop rbx
        0xc3,                                           // 0x401037 ret
        0xc3,                                           // 0x401038 ret
    ],
    size: 0x38,
    jump: 0x401011,
    cases: &[0x40101c, 0x401023, 0x40102a, 0x401031],
};
