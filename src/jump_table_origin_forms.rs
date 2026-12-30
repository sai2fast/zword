//! Code of dispatches whose jump or table base takes a value made elsewhere,
//! made as the forms of `forms` are.

use super::forms::Form;

/// A case goes back to the jump, behind a call, with the address it saved in
/// a stack slot. The selector's register changes on the way.
#[rustfmt::skip]
pub(super) const ENTERED_AGAIN: Form = Form {
    code: &[
        0x90,                                       // 0x401000 nop
        0x90,                                       // 0x401001 nop
        0x90,                                       // 0x401002 nop
        0x90,                                       // 0x401003 nop
        0x90,                                       // 0x401004 nop
        0x90,                                       // 0x401005 nop
        0x90,                                       // 0x401006 nop
        0x90,                                       // 0x401007 nop
        0x55,                                       // 0x401008 push rbp
        0x48, 0x89, 0xe5,                           // 0x401009 mov rbp,rsp
        0x53,                                       // 0x40100c push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x40100d sub rsp,0x58
        0x89, 0xfb,                                 // 0x401011 mov ebx,edi
        0x83, 0xe3, 0x03,                           // 0x401013 and ebx,0x3
        0x48, 0x8d, 0x05, 0xe3, 0x0f, 0x00, 0x00,   // 0x401016 lea rax,[rip+0xfe3] # 402000
        0x48, 0x63, 0x14, 0x98,                     // 0x40101d movsxd rdx,[rax+rbx*4]
        0x48, 0x8d, 0x34, 0x02,                     // 0x401021 lea rsi,[rdx+rax*1]
        0xff, 0xe6,                                 // 0x401025 jmp rsi
        0x31, 0xc0,                                 // 0x401027 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401029 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40102d leave
        0xc3,                                       // 0x40102e ret
        0x48, 0x89, 0x75, 0xb8,                     // 0x40102f mov [rbp-0x48],rsi
        0x90,                                       // 0x401033 nop
        0x90,                                       // 0x401034 nop
        0x90,                                       // 0x401035 nop
        0x90,                                       // 0x401036 nop
        0x90,                                       // 0x401037 nop
        0x90,                                       // 0x401038 nop
        0x90,                                       // 0x401039 nop
        0x90,                                       // 0x40103a nop
        0xe8, 0x2d, 0x00, 0x00, 0x00,               // 0x40103b call 40106d
        0x48, 0x8b, 0x75, 0xb8,                     // 0x401040 mov rsi,[rbp-0x48]
        0x90,                                       // 0x401044 nop
        0x90,                                       // 0x401045 nop
        0x90,                                       // 0x401046 nop
        0x90,                                       // 0x401047 nop
        0x90,                                       // 0x401048 nop
        0x90,                                       // 0x401049 nop
        0x90,                                       // 0x40104a nop
        0x90,                                       // 0x40104b nop
        0xff, 0xc3,                                 // 0x40104c inc ebx
        0xeb, 0xd5,                                 // 0x40104e jmp 401025
        0x90,                                       // 0x401050 nop
        0x90,                                       // 0x401051 nop
        0x90,                                       // 0x401052 nop
        0x90,                                       // 0x401053 nop
        0x90,                                       // 0x401054 nop
        0x90,                                       // 0x401055 nop
        0x90,                                       // 0x401056 nop
        0x90,                                       // 0x401057 nop
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401058 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40105d mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401061 leave
        0xc3,                                       // 0x401062 ret
        0x90,                                       // 0x401063 nop
        0x90,                                       // 0x401064 nop
        0x90,                                       // 0x401065 nop
        0x90,                                       // 0x401066 nop
        0x90,                                       // 0x401067 nop
        0x90,                                       // 0x401068 nop
        0x90,                                       // 0x401069 nop
        0x90,                                       // 0x40106a nop
        0xeb, 0xba,                                 // 0x40106b jmp 401027
        0xc3,                                       // 0x40106d ret
    ],
    size: 0x6d,
    jump: 0x401025,
    cases: &[0x401027, 0x40102f, 0x401050, 0x401063],
};

/// [`ENTERED_AGAIN`] in a program with branch tracking.
#[rustfmt::skip]
pub(super) const ENTERED_AGAIN_NOTRACK: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xfb,                                 // 0x401009 mov ebx,edi
        0x83, 0xe3, 0x03,                           // 0x40100b and ebx,0x3
        0x48, 0x8d, 0x05, 0xeb, 0x0f, 0x00, 0x00,   // 0x40100e lea rax,[rip+0xfeb] # 402000
        0x48, 0x63, 0x14, 0x98,                     // 0x401015 movsxd rdx,[rax+rbx*4]
        0x48, 0x8d, 0x34, 0x02,                     // 0x401019 lea rsi,[rdx+rax*1]
        0x90,                                       // 0x40101d nop
        0x90,                                       // 0x40101e nop
        0x90,                                       // 0x40101f nop
        0x3e, 0xff, 0xe6,                           // 0x401020 notrack jmp rsi
        0x31, 0xc0,                                 // 0x401023 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401025 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401029 leave
        0xc3,                                       // 0x40102a ret
        0x48, 0x89, 0x75, 0xb8,                     // 0x40102b mov [rbp-0x48],rsi
        0x90,                                       // 0x40102f nop
        0x90,                                       // 0x401030 nop
        0x90,                                       // 0x401031 nop
        0x90,                                       // 0x401032 nop
        0x90,                                       // 0x401033 nop
        0x90,                                       // 0x401034 nop
        0x90,                                       // 0x401035 nop
        0x90,                                       // 0x401036 nop
        0xe8, 0x26, 0x00, 0x00, 0x00,               // 0x401037 call 401062
        0x48, 0x8b, 0x75, 0xb8,                     // 0x40103c mov rsi,[rbp-0x48]
        0x90,                                       // 0x401040 nop
        0x90,                                       // 0x401041 nop
        0x90,                                       // 0x401042 nop
        0x90,                                       // 0x401043 nop
        0x90,                                       // 0x401044 nop
        0x90,                                       // 0x401045 nop
        0x90,                                       // 0x401046 nop
        0x90,                                       // 0x401047 nop
        0xff, 0xc3,                                 // 0x401048 inc ebx
        0xeb, 0xd4,                                 // 0x40104a jmp 401020
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x40104c mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401051 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401055 leave
        0xc3,                                       // 0x401056 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401057 mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40105c mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401060 leave
        0xc3,                                       // 0x401061 ret
        0xc3,                                       // 0x401062 ret
    ],
    size: 0x62,
    jump: 0x401020,
    cases: &[0x401023, 0x40102b, 0x40104c, 0x401057],
};

/// The address stays in a register that calls keep.
#[rustfmt::skip]
pub(super) const ENTERED_AGAIN_KEPT: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xfb,                                 // 0x401009 mov ebx,edi
        0x83, 0xe3, 0x03,                           // 0x40100b and ebx,0x3
        0x48, 0x8d, 0x05, 0xeb, 0x0f, 0x00, 0x00,   // 0x40100e lea rax,[rip+0xfeb] # 402000
        0x4c, 0x63, 0x24, 0x98,                     // 0x401015 movsxd r12,[rax+rbx*4]
        0x49, 0x01, 0xc4,                           // 0x401019 add r12,rax
        0x41, 0xff, 0xe4,                           // 0x40101c jmp r12
        0x31, 0xc0,                                 // 0x40101f xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401021 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401025 leave
        0xc3,                                       // 0x401026 ret
        0xe8, 0x1a, 0x00, 0x00, 0x00,               // 0x401027 call 401046
        0xff, 0xc3,                                 // 0x40102c inc ebx
        0xeb, 0xec,                                 // 0x40102e jmp 40101c
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401030 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401035 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401039 leave
        0xc3,                                       // 0x40103a ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x40103b mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401040 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401044 leave
        0xc3,                                       // 0x401045 ret
        0xc3,                                       // 0x401046 ret
    ],
    size: 0x46,
    jump: 0x40101c,
    cases: &[0x40101f, 0x401027, 0x401030, 0x40103b],
};

/// No call is in the way, and the sum is copied once.
#[rustfmt::skip]
pub(super) const ENTERED_AGAIN_UNCHANGED: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xfb,                                 // 0x401009 mov ebx,edi
        0x83, 0xe3, 0x03,                           // 0x40100b and ebx,0x3
        0x48, 0x8d, 0x05, 0xeb, 0x0f, 0x00, 0x00,   // 0x40100e lea rax,[rip+0xfeb] # 402000
        0x48, 0x63, 0x14, 0x98,                     // 0x401015 movsxd rdx,[rax+rbx*4]
        0x48, 0x01, 0xc2,                           // 0x401019 add rdx,rax
        0x48, 0x89, 0xd6,                           // 0x40101c mov rsi,rdx
        0xff, 0xe6,                                 // 0x40101f jmp rsi
        0x31, 0xc0,                                 // 0x401021 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401023 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401027 leave
        0xc3,                                       // 0x401028 ret
        0xff, 0xc3,                                 // 0x401029 inc ebx
        0x31, 0xd2,                                 // 0x40102b xor edx,edx
        0x90,                                       // 0x40102d nop
        0x90,                                       // 0x40102e nop
        0x90,                                       // 0x40102f nop
        0x90,                                       // 0x401030 nop
        0x90,                                       // 0x401031 nop
        0x90,                                       // 0x401032 nop
        0x90,                                       // 0x401033 nop
        0x90,                                       // 0x401034 nop
        0xeb, 0xe8,                                 // 0x401035 jmp 40101f
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401037 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40103c mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401040 leave
        0xc3,                                       // 0x401041 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401042 mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401047 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40104b leave
        0xc3,                                       // 0x40104c ret
        0xc3,                                       // 0x40104d ret
    ],
    size: 0x4d,
    jump: 0x40101f,
    cases: &[0x401021, 0x401029, 0x401037, 0x401042],
};

/// The sum is made in front of a loop, and the loop jumps to where a stack
/// slot says. The load of the row takes the selector's register.
#[rustfmt::skip]
pub(super) const IN_SLOT: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xf3,                                 // 0x401009 mov ebx,esi
        0x83, 0xe7, 0x03,                           // 0x40100b and edi,0x3
        0x48, 0x89, 0x7d, 0xe8,                     // 0x40100e mov [rbp-0x18],rdi
        0x48, 0x8d, 0x05, 0xe7, 0x0f, 0x00, 0x00,   // 0x401012 lea rax,[rip+0xfe7] # 402000
        0x48, 0x8b, 0x4d, 0xe8,                     // 0x401019 mov rcx,[rbp-0x18]
        0x48, 0x63, 0x0c, 0x88,                     // 0x40101d movsxd rcx,[rax+rcx*4]
        0x48, 0x01, 0xc1,                           // 0x401021 add rcx,rax
        0x48, 0x89, 0x4d, 0xe0,                     // 0x401024 mov [rbp-0x20],rcx
        0xeb, 0x09,                                 // 0x401028 jmp 401033
        0xe8, 0x37, 0x00, 0x00, 0x00,               // 0x40102a call 401066
        0xff, 0xcb,                                 // 0x40102f dec ebx
        0x74, 0x10,                                 // 0x401031 je 401043
        0xb9, 0x01, 0x00, 0x00, 0x00,               // 0x401033 mov ecx,0x1
        0x90,                                       // 0x401038 nop
        0x90,                                       // 0x401039 nop
        0x90,                                       // 0x40103a nop
        0x90,                                       // 0x40103b nop
        0x90,                                       // 0x40103c nop
        0x90,                                       // 0x40103d nop
        0x90,                                       // 0x40103e nop
        0x90,                                       // 0x40103f nop
        0xff, 0x65, 0xe0,                           // 0x401040 jmp [rbp-0x20]
        0x31, 0xc0,                                 // 0x401043 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401045 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401049 leave
        0xc3,                                       // 0x40104a ret
        0x49, 0x89, 0x08,                           // 0x40104b mov [r8],rcx
        0xeb, 0xda,                                 // 0x40104e jmp 40102a
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401050 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401055 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401059 leave
        0xc3,                                       // 0x40105a ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x40105b mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401060 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401064 leave
        0xc3,                                       // 0x401065 ret
        0xc3,                                       // 0x401066 ret
    ],
    size: 0x66,
    jump: 0x401040,
    cases: &[0x401043, 0x40104b, 0x401050, 0x40105b],
};

/// [`IN_SLOT`] in a program with branch tracking.
#[rustfmt::skip]
pub(super) const IN_SLOT_NOTRACK: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xf3,                                 // 0x401009 mov ebx,esi
        0x83, 0xe7, 0x03,                           // 0x40100b and edi,0x3
        0x48, 0x89, 0x7d, 0xe8,                     // 0x40100e mov [rbp-0x18],rdi
        0x48, 0x8d, 0x05, 0xe7, 0x0f, 0x00, 0x00,   // 0x401012 lea rax,[rip+0xfe7] # 402000
        0x48, 0x8b, 0x4d, 0xe8,                     // 0x401019 mov rcx,[rbp-0x18]
        0x48, 0x63, 0x0c, 0x88,                     // 0x40101d movsxd rcx,[rax+rcx*4]
        0x48, 0x01, 0xc1,                           // 0x401021 add rcx,rax
        0x48, 0x89, 0x4d, 0xe0,                     // 0x401024 mov [rbp-0x20],rcx
        0xeb, 0x09,                                 // 0x401028 jmp 401033
        0xe8, 0x38, 0x00, 0x00, 0x00,               // 0x40102a call 401067
        0xff, 0xcb,                                 // 0x40102f dec ebx
        0x74, 0x11,                                 // 0x401031 je 401044
        0xb9, 0x01, 0x00, 0x00, 0x00,               // 0x401033 mov ecx,0x1
        0x90,                                       // 0x401038 nop
        0x90,                                       // 0x401039 nop
        0x90,                                       // 0x40103a nop
        0x90,                                       // 0x40103b nop
        0x90,                                       // 0x40103c nop
        0x90,                                       // 0x40103d nop
        0x90,                                       // 0x40103e nop
        0x90,                                       // 0x40103f nop
        0x3e, 0xff, 0x65, 0xe0,                     // 0x401040 notrack jmp [rbp-0x20]
        0x31, 0xc0,                                 // 0x401044 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401046 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40104a leave
        0xc3,                                       // 0x40104b ret
        0x49, 0x89, 0x08,                           // 0x40104c mov [r8],rcx
        0xeb, 0xd9,                                 // 0x40104f jmp 40102a
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401051 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401056 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40105a leave
        0xc3,                                       // 0x40105b ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x40105c mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401061 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401065 leave
        0xc3,                                       // 0x401066 ret
        0xc3,                                       // 0x401067 ret
    ],
    size: 0x67,
    jump: 0x401040,
    cases: &[0x401044, 0x40104c, 0x401051, 0x40105c],
};

/// [`IN_SLOT`], and the block makes another sum of a row of the table.
#[rustfmt::skip]
pub(super) const IN_SLOT_BESIDE_ANOTHER: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xf3,                                 // 0x401009 mov ebx,esi
        0x83, 0xe7, 0x03,                           // 0x40100b and edi,0x3
        0x48, 0x89, 0x7d, 0xe8,                     // 0x40100e mov [rbp-0x18],rdi
        0x48, 0x8d, 0x05, 0xe7, 0x0f, 0x00, 0x00,   // 0x401012 lea rax,[rip+0xfe7] # 402000
        0x48, 0x8b, 0x4d, 0xe8,                     // 0x401019 mov rcx,[rbp-0x18]
        0x48, 0x63, 0x0c, 0x88,                     // 0x40101d movsxd rcx,[rax+rcx*4]
        0x48, 0x01, 0xc1,                           // 0x401021 add rcx,rax
        0x48, 0x89, 0x4d, 0xe0,                     // 0x401024 mov [rbp-0x20],rcx
        0x4c, 0x63, 0x0c, 0x90,                     // 0x401028 movsxd r9,[rax+rdx*4]
        0x49, 0x01, 0xc1,                           // 0x40102c add r9,rax
        0x4d, 0x89, 0x48, 0x08,                     // 0x40102f mov [r8+0x8],r9
        0xeb, 0x09,                                 // 0x401033 jmp 40103e
        0xe8, 0x37, 0x00, 0x00, 0x00,               // 0x401035 call 401071
        0xff, 0xcb,                                 // 0x40103a dec ebx
        0x74, 0x10,                                 // 0x40103c je 40104e
        0xb9, 0x01, 0x00, 0x00, 0x00,               // 0x40103e mov ecx,0x1
        0x90,                                       // 0x401043 nop
        0x90,                                       // 0x401044 nop
        0x90,                                       // 0x401045 nop
        0x90,                                       // 0x401046 nop
        0x90,                                       // 0x401047 nop
        0x90,                                       // 0x401048 nop
        0x90,                                       // 0x401049 nop
        0x90,                                       // 0x40104a nop
        0xff, 0x65, 0xe0,                           // 0x40104b jmp [rbp-0x20]
        0x31, 0xc0,                                 // 0x40104e xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401050 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401054 leave
        0xc3,                                       // 0x401055 ret
        0x49, 0x89, 0x08,                           // 0x401056 mov [r8],rcx
        0xeb, 0xda,                                 // 0x401059 jmp 401035
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x40105b mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401060 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401064 leave
        0xc3,                                       // 0x401065 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401066 mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40106b mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40106f leave
        0xc3,                                       // 0x401070 ret
        0xc3,                                       // 0x401071 ret
    ],
    size: 0x71,
    jump: 0x40104b,
    cases: &[0x40104e, 0x401056, 0x40105b, 0x401066],
};

/// [`IN_SLOT`] with the same slot named from the stack pointer.
#[rustfmt::skip]
pub(super) const IN_STACK_SLOT: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xf3,                                 // 0x401009 mov ebx,esi
        0x83, 0xe7, 0x03,                           // 0x40100b and edi,0x3
        0x48, 0x89, 0x7d, 0xe8,                     // 0x40100e mov [rbp-0x18],rdi
        0x48, 0x8d, 0x05, 0xe7, 0x0f, 0x00, 0x00,   // 0x401012 lea rax,[rip+0xfe7] # 402000
        0x48, 0x8b, 0x4d, 0xe8,                     // 0x401019 mov rcx,[rbp-0x18]
        0x48, 0x63, 0x0c, 0x88,                     // 0x40101d movsxd rcx,[rax+rcx*4]
        0x48, 0x01, 0xc1,                           // 0x401021 add rcx,rax
        0x48, 0x89, 0x4c, 0x24, 0x40,               // 0x401024 mov [rsp+0x40],rcx
        0xeb, 0x09,                                 // 0x401029 jmp 401034
        0xe8, 0x38, 0x00, 0x00, 0x00,               // 0x40102b call 401068
        0xff, 0xcb,                                 // 0x401030 dec ebx
        0x74, 0x11,                                 // 0x401032 je 401045
        0xb9, 0x01, 0x00, 0x00, 0x00,               // 0x401034 mov ecx,0x1
        0x90,                                       // 0x401039 nop
        0x90,                                       // 0x40103a nop
        0x90,                                       // 0x40103b nop
        0x90,                                       // 0x40103c nop
        0x90,                                       // 0x40103d nop
        0x90,                                       // 0x40103e nop
        0x90,                                       // 0x40103f nop
        0x90,                                       // 0x401040 nop
        0xff, 0x64, 0x24, 0x40,                     // 0x401041 jmp [rsp+0x40]
        0x31, 0xc0,                                 // 0x401045 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401047 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40104b leave
        0xc3,                                       // 0x40104c ret
        0x49, 0x89, 0x08,                           // 0x40104d mov [r8],rcx
        0xeb, 0xd9,                                 // 0x401050 jmp 40102b
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401052 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401057 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40105b leave
        0xc3,                                       // 0x40105c ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x40105d mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401062 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401066 leave
        0xc3,                                       // 0x401067 ret
        0xc3,                                       // 0x401068 ret
    ],
    size: 0x68,
    jump: 0x401041,
    cases: &[0x401045, 0x40104d, 0x401052, 0x40105d],
};

/// One path to the jump makes no sum.
#[rustfmt::skip]
pub(super) const SUM_ON_ONE_PATH: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xfb,                                 // 0x401009 mov ebx,edi
        0x83, 0xe3, 0x03,                           // 0x40100b and ebx,0x3
        0x85, 0xf6,                                 // 0x40100e test esi,esi
        0x74, 0x0f,                                 // 0x401010 je 401021
        0x48, 0x8d, 0x05, 0xe7, 0x0f, 0x00, 0x00,   // 0x401012 lea rax,[rip+0xfe7] # 402000
        0x48, 0x63, 0x14, 0x98,                     // 0x401019 movsxd rdx,[rax+rbx*4]
        0x48, 0x8d, 0x34, 0x02,                     // 0x40101d lea rsi,[rdx+rax*1]
        0xff, 0xe6,                                 // 0x401021 jmp rsi
        0x31, 0xc0,                                 // 0x401023 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401025 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401029 leave
        0xc3,                                       // 0x40102a ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x40102b mov eax,0x1
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401030 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401034 leave
        0xc3,                                       // 0x401035 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401036 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40103b mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40103f leave
        0xc3,                                       // 0x401040 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401041 mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401046 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40104a leave
        0xc3,                                       // 0x40104b ret
        0xc3,                                       // 0x40104c ret
    ],
    size: 0x4c,
    jump: 0x401021,
    cases: &[0x401023, 0x40102b, 0x401036, 0x401041],
};

/// A case makes a sum of its own.
#[rustfmt::skip]
pub(super) const TWO_SUMS: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xfb,                                 // 0x401009 mov ebx,edi
        0x83, 0xe3, 0x03,                           // 0x40100b and ebx,0x3
        0x48, 0x8d, 0x05, 0xeb, 0x0f, 0x00, 0x00,   // 0x40100e lea rax,[rip+0xfeb] # 402000
        0x48, 0x63, 0x14, 0x98,                     // 0x401015 movsxd rdx,[rax+rbx*4]
        0x48, 0x8d, 0x34, 0x02,                     // 0x401019 lea rsi,[rdx+rax*1]
        0xff, 0xe6,                                 // 0x40101d jmp rsi
        0x31, 0xc0,                                 // 0x40101f xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401021 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401025 leave
        0xc3,                                       // 0x401026 ret
        0x48, 0x8d, 0x05, 0xd2, 0x0f, 0x00, 0x00,   // 0x401027 lea rax,[rip+0xfd2] # 402000
        0xbb, 0x02, 0x00, 0x00, 0x00,               // 0x40102e mov ebx,0x2
        0x48, 0x63, 0x14, 0x98,                     // 0x401033 movsxd rdx,[rax+rbx*4]
        0x48, 0x8d, 0x34, 0x02,                     // 0x401037 lea rsi,[rdx+rax*1]
        0xeb, 0xe0,                                 // 0x40103b jmp 40101d
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x40103d mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401042 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401046 leave
        0xc3,                                       // 0x401047 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401048 mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40104d mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401051 leave
        0xc3,                                       // 0x401052 ret
        0xc3,                                       // 0x401053 ret
    ],
    size: 0x53,
    jump: 0x40101d,
    cases: &[0x40101f, 0x401027, 0x40103d, 0x401048],
};

/// A case calls the way back to the jump.
#[rustfmt::skip]
pub(super) const ENTERED_BY_CALL: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xfb,                                 // 0x401009 mov ebx,edi
        0x83, 0xe3, 0x03,                           // 0x40100b and ebx,0x3
        0x48, 0x8d, 0x05, 0xeb, 0x0f, 0x00, 0x00,   // 0x40100e lea rax,[rip+0xfeb] # 402000
        0x48, 0x63, 0x14, 0x98,                     // 0x401015 movsxd rdx,[rax+rbx*4]
        0x48, 0x8d, 0x34, 0x02,                     // 0x401019 lea rsi,[rdx+rax*1]
        0xff, 0xe6,                                 // 0x40101d jmp rsi
        0x31, 0xc0,                                 // 0x40101f xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401021 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401025 leave
        0xc3,                                       // 0x401026 ret
        0xff, 0xc3,                                 // 0x401027 inc ebx
        0x90,                                       // 0x401029 nop
        0xeb, 0xf1,                                 // 0x40102a jmp 40101d
        0xe8, 0xf8, 0xff, 0xff, 0xff,               // 0x40102c call 401029
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401031 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401035 leave
        0xc3,                                       // 0x401036 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401037 mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40103c mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401040 leave
        0xc3,                                       // 0x401041 ret
        0xc3,                                       // 0x401042 ret
    ],
    size: 0x42,
    jump: 0x40101d,
    cases: &[0x40101f, 0x401027, 0x40102c, 0x401037],
};

/// A case calls the instructions between the sum and the jump.
#[rustfmt::skip]
pub(super) const CALLED_BEHIND_SUM: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xfb,                                 // 0x401009 mov ebx,edi
        0x83, 0xe3, 0x03,                           // 0x40100b and ebx,0x3
        0x48, 0x8d, 0x05, 0xeb, 0x0f, 0x00, 0x00,   // 0x40100e lea rax,[rip+0xfeb] # 402000
        0x48, 0x63, 0x14, 0x98,                     // 0x401015 movsxd rdx,[rax+rbx*4]
        0x48, 0x8d, 0x34, 0x02,                     // 0x401019 lea rsi,[rdx+rax*1]
        0x90,                                       // 0x40101d nop
        0x90,                                       // 0x40101e nop
        0xff, 0xe6,                                 // 0x40101f jmp rsi
        0x31, 0xc0,                                 // 0x401021 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401023 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401027 leave
        0xc3,                                       // 0x401028 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x401029 mov eax,0x1
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40102e mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401032 leave
        0xc3,                                       // 0x401033 ret
        0xe8, 0xe5, 0xff, 0xff, 0xff,               // 0x401034 call 40101e
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401039 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40103d leave
        0xc3,                                       // 0x40103e ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x40103f mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401044 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401048 leave
        0xc3,                                       // 0x401049 ret
        0xc3,                                       // 0x40104a ret
    ],
    size: 0x4a,
    jump: 0x40101f,
    cases: &[0x401021, 0x401029, 0x401034, 0x40103f],
};

/// The block of the jump reads the table's address from a stack slot, which
/// two paths set.
#[rustfmt::skip]
pub(super) const BASE_FROM_SLOT: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x90,                                       // 0x401009 nop
        0x90,                                       // 0x40100a nop
        0x90,                                       // 0x40100b nop
        0x90,                                       // 0x40100c nop
        0x90,                                       // 0x40100d nop
        0x90,                                       // 0x40100e nop
        0x90,                                       // 0x40100f nop
        0x90,                                       // 0x401010 nop
        0x48, 0x8d, 0x05, 0xe8, 0x0f, 0x00, 0x00,   // 0x401011 lea rax,[rip+0xfe8] # 402000
        0x48, 0x89, 0x45, 0xe0,                     // 0x401018 mov [rbp-0x20],rax
        0x85, 0xf6,                                 // 0x40101c test esi,esi
        0x74, 0x0b,                                 // 0x40101e je 40102b
        0x48, 0x8d, 0x05, 0xd9, 0x0f, 0x00, 0x00,   // 0x401020 lea rax,[rip+0xfd9] # 402000
        0x48, 0x89, 0x45, 0xe0,                     // 0x401027 mov [rbp-0x20],rax
        0x48, 0x8b, 0x4d, 0xe0,                     // 0x40102b mov rcx,[rbp-0x20]
        0x83, 0xe7, 0x03,                           // 0x40102f and edi,0x3
        0x48, 0x63, 0x14, 0xb9,                     // 0x401032 movsxd rdx,[rcx+rdi*4]
        0x48, 0x01, 0xca,                           // 0x401036 add rdx,rcx
        0xff, 0xe2,                                 // 0x401039 jmp rdx
        0x31, 0xc0,                                 // 0x40103b xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40103d mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401041 leave
        0xc3,                                       // 0x401042 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x401043 mov eax,0x1
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401048 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40104c leave
        0xc3,                                       // 0x40104d ret
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x40104e mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401053 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401057 leave
        0xc3,                                       // 0x401058 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401059 mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40105e mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401062 leave
        0xc3,                                       // 0x401063 ret
        0xc3,                                       // 0x401064 ret
    ],
    size: 0x64,
    jump: 0x401039,
    cases: &[0x40103b, 0x401043, 0x40104e, 0x401059],
};

/// [`BASE_FROM_SLOT`] with the same slot named from the stack pointer.
#[rustfmt::skip]
pub(super) const BASE_FROM_STACK_SLOT: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x90,                                       // 0x401009 nop
        0x90,                                       // 0x40100a nop
        0x90,                                       // 0x40100b nop
        0x90,                                       // 0x40100c nop
        0x90,                                       // 0x40100d nop
        0x90,                                       // 0x40100e nop
        0x90,                                       // 0x40100f nop
        0x90,                                       // 0x401010 nop
        0x48, 0x8d, 0x05, 0xe8, 0x0f, 0x00, 0x00,   // 0x401011 lea rax,[rip+0xfe8] # 402000
        0x48, 0x89, 0x44, 0x24, 0x40,               // 0x401018 mov [rsp+0x40],rax
        0x85, 0xf6,                                 // 0x40101d test esi,esi
        0x74, 0x0c,                                 // 0x40101f je 40102d
        0x48, 0x8d, 0x05, 0xd8, 0x0f, 0x00, 0x00,   // 0x401021 lea rax,[rip+0xfd8] # 402000
        0x48, 0x89, 0x44, 0x24, 0x40,               // 0x401028 mov [rsp+0x40],rax
        0x48, 0x8b, 0x4c, 0x24, 0x40,               // 0x40102d mov rcx,[rsp+0x40]
        0x83, 0xe7, 0x03,                           // 0x401032 and edi,0x3
        0x48, 0x63, 0x14, 0xb9,                     // 0x401035 movsxd rdx,[rcx+rdi*4]
        0x48, 0x01, 0xca,                           // 0x401039 add rdx,rcx
        0xff, 0xe2,                                 // 0x40103c jmp rdx
        0x31, 0xc0,                                 // 0x40103e xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401040 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401044 leave
        0xc3,                                       // 0x401045 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x401046 mov eax,0x1
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40104b mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40104f leave
        0xc3,                                       // 0x401050 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401051 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401056 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40105a leave
        0xc3,                                       // 0x40105b ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x40105c mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401061 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401065 leave
        0xc3,                                       // 0x401066 ret
        0xc3,                                       // 0x401067 ret
    ],
    size: 0x67,
    jump: 0x40103c,
    cases: &[0x40103e, 0x401046, 0x401051, 0x40105c],
};

/// A call comes between.
#[rustfmt::skip]
pub(super) const BASE_FROM_STACK_SLOT_OVER_CALL: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xfb,                                 // 0x401009 mov ebx,edi
        0x90,                                       // 0x40100b nop
        0x90,                                       // 0x40100c nop
        0x90,                                       // 0x40100d nop
        0x90,                                       // 0x40100e nop
        0x90,                                       // 0x40100f nop
        0x90,                                       // 0x401010 nop
        0x90,                                       // 0x401011 nop
        0x90,                                       // 0x401012 nop
        0x48, 0x8d, 0x05, 0xe6, 0x0f, 0x00, 0x00,   // 0x401013 lea rax,[rip+0xfe6] # 402000
        0x48, 0x89, 0x44, 0x24, 0x40,               // 0x40101a mov [rsp+0x40],rax
        0x85, 0xf6,                                 // 0x40101f test esi,esi
        0x74, 0x0c,                                 // 0x401021 je 40102f
        0x48, 0x8d, 0x05, 0xd6, 0x0f, 0x00, 0x00,   // 0x401023 lea rax,[rip+0xfd6] # 402000
        0x48, 0x89, 0x44, 0x24, 0x40,               // 0x40102a mov [rsp+0x40],rax
        0xe8, 0x3a, 0x00, 0x00, 0x00,               // 0x40102f call 40106e
        0x48, 0x8b, 0x4c, 0x24, 0x40,               // 0x401034 mov rcx,[rsp+0x40]
        0x83, 0xe3, 0x03,                           // 0x401039 and ebx,0x3
        0x48, 0x63, 0x14, 0x99,                     // 0x40103c movsxd rdx,[rcx+rbx*4]
        0x48, 0x01, 0xca,                           // 0x401040 add rdx,rcx
        0xff, 0xe2,                                 // 0x401043 jmp rdx
        0x31, 0xc0,                                 // 0x401045 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401047 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40104b leave
        0xc3,                                       // 0x40104c ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x40104d mov eax,0x1
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401052 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401056 leave
        0xc3,                                       // 0x401057 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401058 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40105d mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401061 leave
        0xc3,                                       // 0x401062 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401063 mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401068 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40106c leave
        0xc3,                                       // 0x40106d ret
        0xc3,                                       // 0x40106e ret
    ],
    size: 0x6e,
    jump: 0x401043,
    cases: &[0x401045, 0x40104d, 0x401058, 0x401063],
};

/// [`BASE_FROM_STACK_SLOT_OVER_CALL`] with the slot named from the frame
/// pointer.
#[rustfmt::skip]
pub(super) const BASE_FROM_SLOT_OVER_CALL: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xfb,                                 // 0x401009 mov ebx,edi
        0x90,                                       // 0x40100b nop
        0x90,                                       // 0x40100c nop
        0x90,                                       // 0x40100d nop
        0x90,                                       // 0x40100e nop
        0x90,                                       // 0x40100f nop
        0x90,                                       // 0x401010 nop
        0x90,                                       // 0x401011 nop
        0x90,                                       // 0x401012 nop
        0x48, 0x8d, 0x05, 0xe6, 0x0f, 0x00, 0x00,   // 0x401013 lea rax,[rip+0xfe6] # 402000
        0x48, 0x89, 0x45, 0xe0,                     // 0x40101a mov [rbp-0x20],rax
        0x85, 0xf6,                                 // 0x40101e test esi,esi
        0x74, 0x0b,                                 // 0x401020 je 40102d
        0x48, 0x8d, 0x05, 0xd7, 0x0f, 0x00, 0x00,   // 0x401022 lea rax,[rip+0xfd7] # 402000
        0x48, 0x89, 0x45, 0xe0,                     // 0x401029 mov [rbp-0x20],rax
        0xe8, 0x39, 0x00, 0x00, 0x00,               // 0x40102d call 40106b
        0x48, 0x8b, 0x4d, 0xe0,                     // 0x401032 mov rcx,[rbp-0x20]
        0x83, 0xe3, 0x03,                           // 0x401036 and ebx,0x3
        0x48, 0x63, 0x14, 0x99,                     // 0x401039 movsxd rdx,[rcx+rbx*4]
        0x48, 0x01, 0xca,                           // 0x40103d add rdx,rcx
        0xff, 0xe2,                                 // 0x401040 jmp rdx
        0x31, 0xc0,                                 // 0x401042 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401044 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401048 leave
        0xc3,                                       // 0x401049 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x40104a mov eax,0x1
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40104f mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401053 leave
        0xc3,                                       // 0x401054 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401055 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40105a mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40105e leave
        0xc3,                                       // 0x40105f ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401060 mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401065 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401069 leave
        0xc3,                                       // 0x40106a ret
        0xc3,                                       // 0x40106b ret
    ],
    size: 0x6b,
    jump: 0x401040,
    cases: &[0x401042, 0x40104a, 0x401055, 0x401060],
};

/// The block of the jump copies the table's address from another register.
#[rustfmt::skip]
pub(super) const BASE_COPIED: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x48, 0x8d, 0x05, 0xf0, 0x0f, 0x00, 0x00,   // 0x401009 lea rax,[rip+0xff0] # 402000
        0x85, 0xf6,                                 // 0x401010 test esi,esi
        0x74, 0x02,                                 // 0x401012 je 401016
        0xff, 0xc7,                                 // 0x401014 inc edi
        0x48, 0x89, 0xc1,                           // 0x401016 mov rcx,rax
        0x83, 0xe7, 0x03,                           // 0x401019 and edi,0x3
        0x48, 0x63, 0x14, 0xb9,                     // 0x40101c movsxd rdx,[rcx+rdi*4]
        0x48, 0x01, 0xca,                           // 0x401020 add rdx,rcx
        0xff, 0xe2,                                 // 0x401023 jmp rdx
        0x31, 0xc0,                                 // 0x401025 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401027 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40102b leave
        0xc3,                                       // 0x40102c ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x40102d mov eax,0x1
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401032 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401036 leave
        0xc3,                                       // 0x401037 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401038 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40103d mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401041 leave
        0xc3,                                       // 0x401042 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401043 mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401048 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40104c leave
        0xc3,                                       // 0x40104d ret
        0xc3,                                       // 0x40104e ret
    ],
    size: 0x4e,
    jump: 0x401023,
    cases: &[0x401025, 0x40102d, 0x401038, 0x401043],
};

/// [`IN_SLOT`], and a case makes a sum of a row that no jump takes.
#[rustfmt::skip]
pub(super) const IN_SLOT_BESIDE_ANOTHER_BLOCK: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xf3,                                 // 0x401009 mov ebx,esi
        0x83, 0xe7, 0x03,                           // 0x40100b and edi,0x3
        0x48, 0x89, 0x7d, 0xe8,                     // 0x40100e mov [rbp-0x18],rdi
        0x48, 0x8d, 0x05, 0xe7, 0x0f, 0x00, 0x00,   // 0x401012 lea rax,[rip+0xfe7] # 402000
        0x48, 0x8b, 0x4d, 0xe8,                     // 0x401019 mov rcx,[rbp-0x18]
        0x48, 0x63, 0x0c, 0x88,                     // 0x40101d movsxd rcx,[rax+rcx*4]
        0x48, 0x01, 0xc1,                           // 0x401021 add rcx,rax
        0x48, 0x89, 0x4d, 0xe0,                     // 0x401024 mov [rbp-0x20],rcx
        0xeb, 0x09,                                 // 0x401028 jmp 401033
        0xe8, 0x49, 0x00, 0x00, 0x00,               // 0x40102a call 401078
        0xff, 0xcb,                                 // 0x40102f dec ebx
        0x74, 0x10,                                 // 0x401031 je 401043
        0xb9, 0x01, 0x00, 0x00, 0x00,               // 0x401033 mov ecx,0x1
        0x90,                                       // 0x401038 nop
        0x90,                                       // 0x401039 nop
        0x90,                                       // 0x40103a nop
        0x90,                                       // 0x40103b nop
        0x90,                                       // 0x40103c nop
        0x90,                                       // 0x40103d nop
        0x90,                                       // 0x40103e nop
        0x90,                                       // 0x40103f nop
        0xff, 0x65, 0xe0,                           // 0x401040 jmp [rbp-0x20]
        0x31, 0xc0,                                 // 0x401043 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401045 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401049 leave
        0xc3,                                       // 0x40104a ret
        0x4c, 0x8d, 0x15, 0xae, 0x0f, 0x00, 0x00,   // 0x40104b lea r10,[rip+0xfae] # 402000
        0x4d, 0x63, 0x0c, 0x92,                     // 0x401052 movsxd r9,[r10+rdx*4]
        0x4d, 0x01, 0xd1,                           // 0x401056 add r9,r10
        0x4d, 0x89, 0x48, 0x08,                     // 0x401059 mov [r8+0x8],r9
        0x49, 0x89, 0x08,                           // 0x40105d mov [r8],rcx
        0xeb, 0xc8,                                 // 0x401060 jmp 40102a
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401062 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401067 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40106b leave
        0xc3,                                       // 0x40106c ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x40106d mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401072 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401076 leave
        0xc3,                                       // 0x401077 ret
        0xc3,                                       // 0x401078 ret
    ],
    size: 0x78,
    jump: 0x401040,
    cases: &[0x401043, 0x40104b, 0x401062, 0x40106d],
};

/// [`IN_SLOT`] with a selector from many steps.
#[rustfmt::skip]
pub(super) const IN_SLOT_LONG_SELECTOR: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x89, 0xf3,                                 // 0x401009 mov ebx,esi
        0x6b, 0xff, 0x03,                           // 0x40100b imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40100e xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401010 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401013 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401015 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401018 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x40101a imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40101d xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x40101f imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401022 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401024 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401027 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401029 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40102c xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x40102e imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401031 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401033 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401036 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401038 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40103b xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x40103d imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401040 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401042 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401045 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401047 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40104a xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x40104c imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40104f xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401051 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401054 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401056 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401059 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x40105b imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40105e xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401060 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401063 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401065 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401068 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x40106a imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40106d xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x40106f imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401072 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401074 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401077 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401079 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40107c xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x40107e imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401081 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401083 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401086 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401088 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40108b xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x40108d imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401090 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401092 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x401095 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x401097 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40109a xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x40109c imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x40109f xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x4010a1 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x4010a4 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x4010a6 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x4010a9 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x4010ab imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x4010ae xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x4010b0 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x4010b3 xor edi,esi
        0x6b, 0xff, 0x03,                           // 0x4010b5 imul edi,edi,0x3
        0x31, 0xf7,                                 // 0x4010b8 xor edi,esi
        0x83, 0xe7, 0x03,                           // 0x4010ba and edi,0x3
        0x48, 0x89, 0x7d, 0xe8,                     // 0x4010bd mov [rbp-0x18],rdi
        0x48, 0x8d, 0x05, 0x38, 0x0f, 0x00, 0x00,   // 0x4010c1 lea rax,[rip+0xf38] # 402000
        0x48, 0x8b, 0x4d, 0xe8,                     // 0x4010c8 mov rcx,[rbp-0x18]
        0x48, 0x63, 0x0c, 0x88,                     // 0x4010cc movsxd rcx,[rax+rcx*4]
        0x48, 0x01, 0xc1,                           // 0x4010d0 add rcx,rax
        0x48, 0x89, 0x4d, 0xe0,                     // 0x4010d3 mov [rbp-0x20],rcx
        0xeb, 0x09,                                 // 0x4010d7 jmp 4010e2
        0xe8, 0x37, 0x00, 0x00, 0x00,               // 0x4010d9 call 401115
        0xff, 0xcb,                                 // 0x4010de dec ebx
        0x74, 0x10,                                 // 0x4010e0 je 4010f2
        0xb9, 0x01, 0x00, 0x00, 0x00,               // 0x4010e2 mov ecx,0x1
        0x90,                                       // 0x4010e7 nop
        0x90,                                       // 0x4010e8 nop
        0x90,                                       // 0x4010e9 nop
        0x90,                                       // 0x4010ea nop
        0x90,                                       // 0x4010eb nop
        0x90,                                       // 0x4010ec nop
        0x90,                                       // 0x4010ed nop
        0x90,                                       // 0x4010ee nop
        0xff, 0x65, 0xe0,                           // 0x4010ef jmp [rbp-0x20]
        0x31, 0xc0,                                 // 0x4010f2 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x4010f4 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x4010f8 leave
        0xc3,                                       // 0x4010f9 ret
        0x49, 0x89, 0x08,                           // 0x4010fa mov [r8],rcx
        0xeb, 0xda,                                 // 0x4010fd jmp 4010d9
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x4010ff mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401104 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401108 leave
        0xc3,                                       // 0x401109 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x40110a mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40110f mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401113 leave
        0xc3,                                       // 0x401114 ret
        0xc3,                                       // 0x401115 ret
    ],
    size: 0x115,
    jump: 0x4010ef,
    cases: &[0x4010f2, 0x4010fa, 0x4010ff, 0x40110a],
};

/// One path to the jump makes no sum, and the code goes back to the entry.
#[rustfmt::skip]
pub(super) const ENTRY_AGAIN: Form = Form {
    code: &[
        0x85, 0xf6,                                 // 0x401000 test esi,esi
        0x74, 0x15,                                 // 0x401002 je 401019
        0xff, 0xce,                                 // 0x401004 dec esi
        0x74, 0xf8,                                 // 0x401006 je 401000
        0x83, 0xe7, 0x03,                           // 0x401008 and edi,0x3
        0x48, 0x8d, 0x0d, 0xee, 0x0f, 0x00, 0x00,   // 0x40100b lea rcx,[rip+0xfee] # 402000
        0x48, 0x63, 0x14, 0xb9,                     // 0x401012 movsxd rdx,[rcx+rdi*4]
        0x48, 0x01, 0xca,                           // 0x401016 add rdx,rcx
        0xff, 0xe2,                                 // 0x401019 jmp rdx
        0x31, 0xc0,                                 // 0x40101b xor eax,eax
        0xc3,                                       // 0x40101d ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x40101e mov eax,0x1
        0xc3,                                       // 0x401023 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401024 mov eax,0x2
        0xc3,                                       // 0x401029 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x40102a mov eax,0x3
        0xc3,                                       // 0x40102f ret
        0xc3,                                       // 0x401030 ret
    ],
    size: 0x30,
    jump: 0x401019,
    cases: &[0x40101b, 0x40101e, 0x401024, 0x40102a],
};

/// A case goes back to the entry, which sets up one more frame.
#[rustfmt::skip]
pub(super) const FRAME_SET_AGAIN: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x83, 0xe7, 0x03,                           // 0x401009 and edi,0x3
        0x48, 0x8d, 0x05, 0xed, 0x0f, 0x00, 0x00,   // 0x40100c lea rax,[rip+0xfed] # 402000
        0x48, 0x63, 0x0c, 0xb8,                     // 0x401013 movsxd rcx,[rax+rdi*4]
        0x48, 0x01, 0xc1,                           // 0x401017 add rcx,rax
        0x48, 0x89, 0x4d, 0xe0,                     // 0x40101a mov [rbp-0x20],rcx
        0xff, 0x65, 0xe0,                           // 0x40101e jmp [rbp-0x20]
        0x31, 0xc0,                                 // 0x401021 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401023 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401027 leave
        0xc3,                                       // 0x401028 ret
        0xeb, 0xd5,                                 // 0x401029 jmp 401000
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x40102b mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401030 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401034 leave
        0xc3,                                       // 0x401035 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401036 mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40103b mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40103f leave
        0xc3,                                       // 0x401040 ret
        0xc3,                                       // 0x401041 ret
    ],
    size: 0x41,
    jump: 0x40101e,
    cases: &[0x401021, 0x401029, 0x40102b, 0x401036],
};

/// The stack pointer moves between the store of the table's address and the
/// load that names the same slot.
#[rustfmt::skip]
pub(super) const BASE_BEFORE_THE_STACK_GROWS: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x58,                     // 0x401005 sub rsp,0x58
        0x48, 0x8d, 0x05, 0xf0, 0x0f, 0x00, 0x00,   // 0x401009 lea rax,[rip+0xff0] # 402000
        0x48, 0x89, 0x44, 0x24, 0x40,               // 0x401010 mov [rsp+0x40],rax
        0x48, 0x83, 0xec, 0x08,                     // 0x401015 sub rsp,0x8
        0x85, 0xf6,                                 // 0x401019 test esi,esi
        0x74, 0x02,                                 // 0x40101b je 40101f
        0xff, 0xc7,                                 // 0x40101d inc edi
        0x48, 0x8b, 0x4c, 0x24, 0x40,               // 0x40101f mov rcx,[rsp+0x40]
        0x83, 0xe7, 0x03,                           // 0x401024 and edi,0x3
        0x48, 0x63, 0x14, 0xb9,                     // 0x401027 movsxd rdx,[rcx+rdi*4]
        0x48, 0x01, 0xca,                           // 0x40102b add rdx,rcx
        0xff, 0xe2,                                 // 0x40102e jmp rdx
        0x31, 0xc0,                                 // 0x401030 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401032 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401036 leave
        0xc3,                                       // 0x401037 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x401038 mov eax,0x1
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x40103d mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401041 leave
        0xc3,                                       // 0x401042 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401043 mov eax,0x2
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401048 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x40104c leave
        0xc3,                                       // 0x40104d ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x40104e mov eax,0x3
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401053 mov rbx,[rbp-0x8]
        0xc9,                                       // 0x401057 leave
        0xc3,                                       // 0x401058 ret
        0xc3,                                       // 0x401059 ret
    ],
    size: 0x59,
    jump: 0x40102e,
    cases: &[0x401030, 0x401038, 0x401043, 0x40104e],
};

/// The whole dispatch in one block, with room between its steps.
#[rustfmt::skip]
pub(super) const IN_ONE_BLOCK: Form = Form {
    code: &[
        0x83, 0xe7, 0x03,                           // 0x401000 and edi,0x3
        0x48, 0x8d, 0x0d, 0xf6, 0x0f, 0x00, 0x00,   // 0x401003 lea rcx,[rip+0xff6] # 402000
        0x90,                                       // 0x40100a nop
        0x90,                                       // 0x40100b nop
        0x90,                                       // 0x40100c nop
        0x48, 0x63, 0x14, 0xb9,                     // 0x40100d movsxd rdx,[rcx+rdi*4]
        0x90,                                       // 0x401011 nop
        0x90,                                       // 0x401012 nop
        0x90,                                       // 0x401013 nop
        0x48, 0x01, 0xca,                           // 0x401014 add rdx,rcx
        0x90,                                       // 0x401017 nop
        0x90,                                       // 0x401018 nop
        0x90,                                       // 0x401019 nop
        0xff, 0xe2,                                 // 0x40101a jmp rdx
        0x31, 0xc0,                                 // 0x40101c xor eax,eax
        0xc3,                                       // 0x40101e ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x40101f mov eax,0x1
        0xc3,                                       // 0x401024 ret
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401025 mov eax,0x2
        0xc3,                                       // 0x40102a ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x40102b mov eax,0x3
        0xc3,                                       // 0x401030 ret
        0xc3,                                       // 0x401031 ret
    ],
    size: 0x31,
    jump: 0x40101a,
    cases: &[0x40101c, 0x40101f, 0x401025, 0x40102b],
};
