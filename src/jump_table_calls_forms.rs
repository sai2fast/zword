//! Code of `jump_table_calls_tests`: a call between the guard and the dispatch
//! through a table of distances.
//!
//! As in `jump_table_checked_rows_forms`, the bytes are at 0x401000 and the
//! table is at 0x402000.

use super::forms::Form;

/// The guard, a call and the dispatch, with the index in `rbx`.
#[rustfmt::skip]
pub(super) const INDEX_KEPT: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x15,                                     // 0x401006 jae 40101d
        0xe8, 0x30, 0x00, 0x00, 0x00,                   // 0x401008 call 40103d
        0x48, 0x8d, 0x0d, 0xec, 0x0f, 0x00, 0x00,       // 0x40100d lea rcx,[rip+0xfec] # 402000
        0x48, 0x63, 0x14, 0x99,                         // 0x401014 movsxd rdx,[rcx+rbx*4]
        0x48, 0x01, 0xca,                               // 0x401018 add rdx,rcx
        0xff, 0xe2,                                     // 0x40101b jmp rdx
        0x31, 0xc0,                                     // 0x40101d xor eax,eax
        0x5b,                                           // 0x40101f pop rbx
        0xc3,                                           // 0x401020 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401021 mov eax,0x0
        0x5b,                                           // 0x401026 pop rbx
        0xc3,                                           // 0x401027 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401028 mov eax,0x1
        0x5b,                                           // 0x40102d pop rbx
        0xc3,                                           // 0x40102e ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40102f mov eax,0x2
        0x5b,                                           // 0x401034 pop rbx
        0xc3,                                           // 0x401035 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401036 mov eax,0x3
        0x5b,                                           // 0x40103b pop rbx
        0xc3,                                           // 0x40103c ret
        0xc3,                                           // 0x40103d ret
    ],
    size: 0x3d,
    jump: 0x40101b,
    cases: &[0x401021, 0x401028, 0x40102f, 0x401036],
};

/// The index in `esi`, which a call may change.
#[rustfmt::skip]
pub(super) const CHANGED_BY_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfe,                                     // 0x401001 mov esi,edi
        0x83, 0xfe, 0x04,                               // 0x401003 cmp esi,0x4
        0x73, 0x15,                                     // 0x401006 jae 40101d
        0xe8, 0x30, 0x00, 0x00, 0x00,                   // 0x401008 call 40103d
        0x48, 0x8d, 0x0d, 0xec, 0x0f, 0x00, 0x00,       // 0x40100d lea rcx,[rip+0xfec] # 402000
        0x48, 0x63, 0x14, 0xb1,                         // 0x401014 movsxd rdx,[rcx+rsi*4]
        0x48, 0x01, 0xca,                               // 0x401018 add rdx,rcx
        0xff, 0xe2,                                     // 0x40101b jmp rdx
        0x31, 0xc0,                                     // 0x40101d xor eax,eax
        0x5b,                                           // 0x40101f pop rbx
        0xc3,                                           // 0x401020 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401021 mov eax,0x0
        0x5b,                                           // 0x401026 pop rbx
        0xc3,                                           // 0x401027 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401028 mov eax,0x1
        0x5b,                                           // 0x40102d pop rbx
        0xc3,                                           // 0x40102e ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40102f mov eax,0x2
        0x5b,                                           // 0x401034 pop rbx
        0xc3,                                           // 0x401035 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401036 mov eax,0x3
        0x5b,                                           // 0x40103b pop rbx
        0xc3,                                           // 0x40103c ret
        0xc3,                                           // 0x40103d ret
    ],
    size: 0x3d,
    jump: 0x40101b,
    cases: &[0x401021, 0x401028, 0x40102f, 0x401036],
};

/// `mov ebx, eax` behind the call: another index in the register the guard
/// compared.
#[rustfmt::skip]
pub(super) const CHANGED_AFTER_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x17,                                     // 0x401006 jae 40101f
        0xe8, 0x32, 0x00, 0x00, 0x00,                   // 0x401008 call 40103f
        0x89, 0xc3,                                     // 0x40100d mov ebx,eax
        0x48, 0x8d, 0x0d, 0xea, 0x0f, 0x00, 0x00,       // 0x40100f lea rcx,[rip+0xfea] # 402000
        0x48, 0x63, 0x14, 0x99,                         // 0x401016 movsxd rdx,[rcx+rbx*4]
        0x48, 0x01, 0xca,                               // 0x40101a add rdx,rcx
        0xff, 0xe2,                                     // 0x40101d jmp rdx
        0x31, 0xc0,                                     // 0x40101f xor eax,eax
        0x5b,                                           // 0x401021 pop rbx
        0xc3,                                           // 0x401022 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401023 mov eax,0x0
        0x5b,                                           // 0x401028 pop rbx
        0xc3,                                           // 0x401029 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x40102a mov eax,0x1
        0x5b,                                           // 0x40102f pop rbx
        0xc3,                                           // 0x401030 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401031 mov eax,0x2
        0x5b,                                           // 0x401036 pop rbx
        0xc3,                                           // 0x401037 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401038 mov eax,0x3
        0x5b,                                           // 0x40103d pop rbx
        0xc3,                                           // 0x40103e ret
        0xc3,                                           // 0x40103f ret
    ],
    size: 0x3f,
    jump: 0x40101d,
    cases: &[0x401023, 0x40102a, 0x401031, 0x401038],
};

/// The index in a stack slot while the call runs.
#[rustfmt::skip]
pub(super) const SPILLED_OVER_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x48, 0x83, 0xec, 0x20,                         // 0x401001 sub rsp,0x20
        0x83, 0xff, 0x04,                               // 0x401005 cmp edi,0x4
        0x73, 0x25,                                     // 0x401008 jae 40102f
        0x89, 0xff,                                     // 0x40100a mov edi,edi
        0x48, 0x89, 0x7c, 0x24, 0x18,                   // 0x40100c mov [rsp+0x18],rdi
        0xe8, 0x3d, 0x00, 0x00, 0x00,                   // 0x401011 call 401053
        0x48, 0x8b, 0x44, 0x24, 0x18,                   // 0x401016 mov rax,[rsp+0x18]
        0x48, 0x83, 0xc4, 0x20,                         // 0x40101b add rsp,0x20
        0x48, 0x8d, 0x0d, 0xda, 0x0f, 0x00, 0x00,       // 0x40101f lea rcx,[rip+0xfda] # 402000
        0x48, 0x63, 0x14, 0x81,                         // 0x401026 movsxd rdx,[rcx+rax*4]
        0x48, 0x01, 0xca,                               // 0x40102a add rdx,rcx
        0xff, 0xe2,                                     // 0x40102d jmp rdx
        0x48, 0x83, 0xc4, 0x20,                         // 0x40102f add rsp,0x20
        0x31, 0xc0,                                     // 0x401033 xor eax,eax
        0x5b,                                           // 0x401035 pop rbx
        0xc3,                                           // 0x401036 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401037 mov eax,0x0
        0x5b,                                           // 0x40103c pop rbx
        0xc3,                                           // 0x40103d ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x40103e mov eax,0x1
        0x5b,                                           // 0x401043 pop rbx
        0xc3,                                           // 0x401044 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401045 mov eax,0x2
        0x5b,                                           // 0x40104a pop rbx
        0xc3,                                           // 0x40104b ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x40104c mov eax,0x3
        0x5b,                                           // 0x401051 pop rbx
        0xc3,                                           // 0x401052 ret
        0xc3,                                           // 0x401053 ret
    ],
    size: 0x53,
    jump: 0x40102d,
    cases: &[0x401037, 0x40103e, 0x401045, 0x40104c],
};

/// The last case comes back behind the call with an index of its own.
#[rustfmt::skip]
pub(super) const BACK_BEHIND_CALL: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x401003 cmp ebx,0x4
        0x73, 0x15,                                     // 0x401006 jae 40101d
        0xe8, 0x2d, 0x00, 0x00, 0x00,                   // 0x401008 call 40103a
        0x48, 0x8d, 0x0d, 0xec, 0x0f, 0x00, 0x00,       // 0x40100d lea rcx,[rip+0xfec] # 402000
        0x48, 0x63, 0x14, 0x99,                         // 0x401014 movsxd rdx,[rcx+rbx*4]
        0x48, 0x01, 0xca,                               // 0x401018 add rdx,rcx
        0xff, 0xe2,                                     // 0x40101b jmp rdx
        0x31, 0xc0,                                     // 0x40101d xor eax,eax
        0x5b,                                           // 0x40101f pop rbx
        0xc3,                                           // 0x401020 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401021 mov eax,0x0
        0x5b,                                           // 0x401026 pop rbx
        0xc3,                                           // 0x401027 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401028 mov eax,0x1
        0x5b,                                           // 0x40102d pop rbx
        0xc3,                                           // 0x40102e ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40102f mov eax,0x2
        0x5b,                                           // 0x401034 pop rbx
        0xc3,                                           // 0x401035 ret
        0x89, 0xf3,                                     // 0x401036 mov ebx,esi
        0xeb, 0xd3,                                     // 0x401038 jmp 40100d
        0xc3,                                           // 0x40103a ret
    ],
    size: 0x3a,
    jump: 0x40101b,
    cases: &[0x401021, 0x401028, 0x40102f, 0x401036],
};

/// The same from a case of a second table at 0x402020, with a fifth row that only
/// that way needs.
#[rustfmt::skip]
pub(super) const BACK_FROM_ANOTHER_TABLE: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x85, 0xf6,                                     // 0x401003 test esi,esi
        0x78, 0x1a,                                     // 0x401005 js 401021
        0x83, 0xfb, 0x04,                               // 0x401007 cmp ebx,0x4
        0x73, 0x30,                                     // 0x40100a jae 40103c
        0xe8, 0x52, 0x00, 0x00, 0x00,                   // 0x40100c call 401063
        0x48, 0x8d, 0x0d, 0xe8, 0x0f, 0x00, 0x00,       // 0x401011 lea rcx,[rip+0xfe8] # 402000
        0x48, 0x63, 0x14, 0x99,                         // 0x401018 movsxd rdx,[rcx+rbx*4]
        0x48, 0x01, 0xca,                               // 0x40101c add rdx,rcx
        0xff, 0xe2,                                     // 0x40101f jmp rdx
        0x83, 0xff, 0x01,                               // 0x401021 cmp edi,0x1
        0x77, 0x16,                                     // 0x401024 ja 40103c
        0x89, 0xf8,                                     // 0x401026 mov eax,edi
        0x48, 0x8d, 0x0d, 0xf1, 0x0f, 0x00, 0x00,       // 0x401028 lea rcx,[rip+0xff1] # 402020
        0x48, 0x63, 0x14, 0x81,                         // 0x40102f movsxd rdx,[rcx+rax*4]
        0x48, 0x01, 0xca,                               // 0x401033 add rdx,rcx
        0xff, 0xe2,                                     // 0x401036 jmp rdx
        0x8b, 0x1e,                                     // 0x401038 mov ebx,[rsi]
        0xeb, 0xd5,                                     // 0x40103a jmp 401011
        0x31, 0xc0,                                     // 0x40103c xor eax,eax
        0x5b,                                           // 0x40103e pop rbx
        0xc3,                                           // 0x40103f ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401040 mov eax,0x0
        0x5b,                                           // 0x401045 pop rbx
        0xc3,                                           // 0x401046 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401047 mov eax,0x1
        0x5b,                                           // 0x40104c pop rbx
        0xc3,                                           // 0x40104d ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40104e mov eax,0x2
        0x5b,                                           // 0x401053 pop rbx
        0xc3,                                           // 0x401054 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401055 mov eax,0x3
        0x5b,                                           // 0x40105a pop rbx
        0xc3,                                           // 0x40105b ret
        0xb8, 0x04, 0x00, 0x00, 0x00,                   // 0x40105c mov eax,0x4
        0x5b,                                           // 0x401061 pop rbx
        0xc3,                                           // 0x401062 ret
        0xc3,                                           // 0x401063 ret
    ],
    size: 0x63,
    jump: 0x40101f,
    cases: &[0x401040, 0x401047, 0x40104e, 0x401055, 0x40105c],
};

/// The address of the table in `r12` over the call as well.
#[rustfmt::skip]
pub(super) const BASE_AND_INDEX_KEPT: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x41, 0x54,                                     // 0x401001 push r12
        0x4c, 0x8d, 0x25, 0xf6, 0x0f, 0x00, 0x00,       // 0x401003 lea r12,[rip+0xff6] # 402000
        0x89, 0xfb,                                     // 0x40100a mov ebx,edi
        0x83, 0xfb, 0x04,                               // 0x40100c cmp ebx,0x4
        0x73, 0x0e,                                     // 0x40100f jae 40101f
        0xe8, 0x33, 0x00, 0x00, 0x00,                   // 0x401011 call 401049
        0x49, 0x63, 0x04, 0x9c,                         // 0x401016 movsxd rax,[r12+rbx*4]
        0x4c, 0x01, 0xe0,                               // 0x40101a add rax,r12
        0xff, 0xe0,                                     // 0x40101d jmp rax
        0x31, 0xc0,                                     // 0x40101f xor eax,eax
        0x41, 0x5c,                                     // 0x401021 pop r12
        0x5b,                                           // 0x401023 pop rbx
        0xc3,                                           // 0x401024 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401025 mov eax,0x0
        0x41, 0x5c,                                     // 0x40102a pop r12
        0x5b,                                           // 0x40102c pop rbx
        0xc3,                                           // 0x40102d ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x40102e mov eax,0x1
        0x41, 0x5c,                                     // 0x401033 pop r12
        0x5b,                                           // 0x401035 pop rbx
        0xc3,                                           // 0x401036 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x401037 mov eax,0x2
        0x41, 0x5c,                                     // 0x40103c pop r12
        0x5b,                                           // 0x40103e pop rbx
        0xc3,                                           // 0x40103f ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401040 mov eax,0x3
        0x41, 0x5c,                                     // 0x401045 pop r12
        0x5b,                                           // 0x401047 pop rbx
        0xc3,                                           // 0x401048 ret
        0xc3,                                           // 0x401049 ret
    ],
    size: 0x49,
    jump: 0x40101d,
    cases: &[0x401025, 0x40102e, 0x401037, 0x401040],
};

/// The same, and the fifth row leads to a third table at 0x402030.
#[rustfmt::skip]
pub(super) const SWITCH_IN_THE_LATER_ROW: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x85, 0xf6,                                     // 0x401003 test esi,esi
        0x78, 0x1a,                                     // 0x401005 js 401021
        0x83, 0xfb, 0x04,                               // 0x401007 cmp ebx,0x4
        0x73, 0x30,                                     // 0x40100a jae 40103c
        0xe8, 0x6e, 0x00, 0x00, 0x00,                   // 0x40100c call 40107f
        0x48, 0x8d, 0x0d, 0xe8, 0x0f, 0x00, 0x00,       // 0x401011 lea rcx,[rip+0xfe8] # 402000
        0x48, 0x63, 0x14, 0x99,                         // 0x401018 movsxd rdx,[rcx+rbx*4]
        0x48, 0x01, 0xca,                               // 0x40101c add rdx,rcx
        0xff, 0xe2,                                     // 0x40101f jmp rdx
        0x83, 0xff, 0x01,                               // 0x401021 cmp edi,0x1
        0x77, 0x16,                                     // 0x401024 ja 40103c
        0x89, 0xf8,                                     // 0x401026 mov eax,edi
        0x48, 0x8d, 0x0d, 0xf1, 0x0f, 0x00, 0x00,       // 0x401028 lea rcx,[rip+0xff1] # 402020
        0x48, 0x63, 0x14, 0x81,                         // 0x40102f movsxd rdx,[rcx+rax*4]
        0x48, 0x01, 0xca,                               // 0x401033 add rdx,rcx
        0xff, 0xe2,                                     // 0x401036 jmp rdx
        0x8b, 0x1e,                                     // 0x401038 mov ebx,[rsi]
        0xeb, 0xd5,                                     // 0x40103a jmp 401011
        0x31, 0xc0,                                     // 0x40103c xor eax,eax
        0x5b,                                           // 0x40103e pop rbx
        0xc3,                                           // 0x40103f ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401040 mov eax,0x0
        0x5b,                                           // 0x401045 pop rbx
        0xc3,                                           // 0x401046 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401047 mov eax,0x1
        0x5b,                                           // 0x40104c pop rbx
        0xc3,                                           // 0x40104d ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40104e mov eax,0x2
        0x5b,                                           // 0x401053 pop rbx
        0xc3,                                           // 0x401054 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401055 mov eax,0x3
        0x5b,                                           // 0x40105a pop rbx
        0xc3,                                           // 0x40105b ret
        0x89, 0xd0,                                     // 0x40105c mov eax,edx
        0x83, 0xe0, 0x01,                               // 0x40105e and eax,0x1
        0x48, 0x8d, 0x0d, 0xc8, 0x0f, 0x00, 0x00,       // 0x401061 lea rcx,[rip+0xfc8] # 402030
        0x48, 0x63, 0x14, 0x81,                         // 0x401068 movsxd rdx,[rcx+rax*4]
        0x48, 0x01, 0xca,                               // 0x40106c add rdx,rcx
        0xff, 0xe2,                                     // 0x40106f jmp rdx
        0xb8, 0x05, 0x00, 0x00, 0x00,                   // 0x401071 mov eax,0x5
        0x5b,                                           // 0x401076 pop rbx
        0xc3,                                           // 0x401077 ret
        0xb8, 0x06, 0x00, 0x00, 0x00,                   // 0x401078 mov eax,0x6
        0x5b,                                           // 0x40107d pop rbx
        0xc3,                                           // 0x40107e ret
        0xc3,                                           // 0x40107f ret
    ],
    size: 0x7f,
    jump: 0x40101f,
    cases: &[0x401040, 0x401047, 0x40104e, 0x401055, 0x40105c],
};
