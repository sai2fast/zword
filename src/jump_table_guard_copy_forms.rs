//! Code of `jump_table_guard_copy_tests`: the guard compares the stack slot
//! from which the index was loaded before.
//!
//! As in `jump_table_checked_rows_forms`, the bytes are at 0x401000 and the
//! table is at 0x402000.

use super::forms::Form;

/// The compared slot is an argument, and another slot keeps the index. The
/// second case goes back to the guard. The `nop`s are room for other
/// instructions: before the load, on one of two paths to the guard and in the
/// second case.
#[rustfmt::skip]
pub(super) const FRAME: Form = Form {
    code: &[
        0x55,                                       // 0x401000 push rbp
        0x48, 0x89, 0xe5,                           // 0x401001 mov rbp,rsp
        0x53,                                       // 0x401004 push rbx
        0x48, 0x83, 0xec, 0x28,                     // 0x401005 sub rsp,0x28
        0x90,                                       // 0x401009 nop
        0x90,                                       // 0x40100a nop
        0x8b, 0x75, 0x18,                           // 0x40100b mov esi,DWORD PTR [rbp+0x18]
        0x90,                                       // 0x40100e nop
        0x48, 0x89, 0x75, 0xe0,                     // 0x40100f mov QWORD PTR [rbp-0x20],rsi
        0xf7, 0xc7, 0x01, 0x00, 0x00, 0x00,         // 0x401013 test edi,0x1
        0x74, 0x0c,                                 // 0x401019 je 401027
        0x90,                                       // 0x40101b nop
        0x90,                                       // 0x40101c nop
        0x90,                                       // 0x40101d nop
        0x90,                                       // 0x40101e nop
        0x90,                                       // 0x40101f nop
        0x90,                                       // 0x401020 nop
        0x90,                                       // 0x401021 nop
        0x90,                                       // 0x401022 nop
        0x90,                                       // 0x401023 nop
        0x90,                                       // 0x401024 nop
        0x90,                                       // 0x401025 nop
        0x90,                                       // 0x401026 nop
        0xf7, 0xc7, 0x02, 0x00, 0x00, 0x00,         // 0x401027 test edi,0x2
        0x74, 0x02,                                 // 0x40102d je 401031
        0x90,                                       // 0x40102f nop
        0x90,                                       // 0x401030 nop
        0x90,                                       // 0x401031 nop
        0x83, 0x7d, 0x18, 0x03,                     // 0x401032 cmp DWORD PTR [rbp+0x18],0x3
        0x77, 0x19,                                 // 0x401036 ja 401051
        0x48, 0x8b, 0x45, 0xe0,                     // 0x401038 mov rax,QWORD PTR [rbp-0x20]
        0x48, 0x89, 0xc1,                           // 0x40103c mov rcx,rax
        0x90,                                       // 0x40103f nop
        0x90,                                       // 0x401040 nop
        0x48, 0x8d, 0x15, 0xb8, 0x0f, 0x00, 0x00,   // 0x401041 lea rdx,[rip+0xfb8]
        0x48, 0x63, 0x04, 0x8a,                     // 0x401048 movsxd rax,DWORD PTR [rdx+rcx*4]
        0x48, 0x01, 0xd0,                           // 0x40104c add rax,rdx
        0xff, 0xe0,                                 // 0x40104f jmp rax
        0x31, 0xc0,                                 // 0x401051 xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8,                     // 0x401053 mov rbx,QWORD PTR [rbp-0x8]
        0xc9,                                       // 0x401057 leave
        0xc3,                                       // 0x401058 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x401059 mov eax,0x1
        0xc9,                                       // 0x40105e leave
        0xc3,                                       // 0x40105f ret
        0x90,                                       // 0x401060 nop
        0x90,                                       // 0x401061 nop
        0x90,                                       // 0x401062 nop
        0x90,                                       // 0x401063 nop
        0x90,                                       // 0x401064 nop
        0x90,                                       // 0x401065 nop
        0x90,                                       // 0x401066 nop
        0x90,                                       // 0x401067 nop
        0x90,                                       // 0x401068 nop
        0x90,                                       // 0x401069 nop
        0xff, 0xc7,                                 // 0x40106a inc edi
        0xeb, 0xa5,                                 // 0x40106c jmp 401013
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x40106e mov eax,0x2
        0xc9,                                       // 0x401073 leave
        0xc3,                                       // 0x401074 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401075 mov eax,0x3
        0xc9,                                       // 0x40107a leave
        0xc3,                                       // 0x40107b ret
        0xc3,                                       // 0x40107c ret
    ],
    size: 0x7c,
    jump: 0x40104f,
    cases: &[0x401059, 0x401060, 0x40106e, 0x401075],
};

/// The slot is addressed from the stack pointer, and a register keeps the
/// index.
#[rustfmt::skip]
pub(super) const STACK: Form = Form {
    code: &[
        0x53,                                       // 0x401000 push rbx
        0x48, 0x83, 0xec, 0x20,                     // 0x401001 sub rsp,0x20
        0x89, 0x7c, 0x24, 0x18,                     // 0x401005 mov DWORD PTR [rsp+0x18],edi
        0x8b, 0x44, 0x24, 0x18,                     // 0x401009 mov eax,DWORD PTR [rsp+0x18]
        0x48, 0x89, 0xc3,                           // 0x40100d mov rbx,rax
        0x85, 0xf6,                                 // 0x401010 test esi,esi
        0x74, 0x05,                                 // 0x401012 je 401019
        0x90,                                       // 0x401014 nop
        0x90,                                       // 0x401015 nop
        0x90,                                       // 0x401016 nop
        0x90,                                       // 0x401017 nop
        0x90,                                       // 0x401018 nop
        0x83, 0x7c, 0x24, 0x18, 0x03,               // 0x401019 cmp DWORD PTR [rsp+0x18],0x3
        0x77, 0x10,                                 // 0x40101e ja 401030
        0x48, 0x8d, 0x15, 0xd9, 0x0f, 0x00, 0x00,   // 0x401020 lea rdx,[rip+0xfd9]
        0x48, 0x63, 0x04, 0x9a,                     // 0x401027 movsxd rax,DWORD PTR [rdx+rbx*4]
        0x48, 0x01, 0xd0,                           // 0x40102b add rax,rdx
        0xff, 0xe0,                                 // 0x40102e jmp rax
        0x31, 0xc0,                                 // 0x401030 xor eax,eax
        0x48, 0x83, 0xc4, 0x20,                     // 0x401032 add rsp,0x20
        0x5b,                                       // 0x401036 pop rbx
        0xc3,                                       // 0x401037 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x401038 mov eax,0x1
        0xeb, 0x13,                                 // 0x40103d jmp 401052
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x40103f mov eax,0x2
        0xeb, 0x0c,                                 // 0x401044 jmp 401052
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401046 mov eax,0x3
        0xeb, 0x05,                                 // 0x40104b jmp 401052
        0xb8, 0x04, 0x00, 0x00, 0x00,               // 0x40104d mov eax,0x4
        0x48, 0x83, 0xc4, 0x20,                     // 0x401052 add rsp,0x20
        0x5b,                                       // 0x401056 pop rbx
        0xc3,                                       // 0x401057 ret
        0xc3,                                       // 0x401058 ret
    ],
    size: 0x58,
    jump: 0x40102e,
    cases: &[0x401038, 0x40103f, 0x401046, 0x40104d],
};
