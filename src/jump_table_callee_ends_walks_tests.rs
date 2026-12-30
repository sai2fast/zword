//! What each proof of a table makes of a path that ends at a call: it is left
//! out, a call that returns still counts, and nothing is proved where no path
//! is left. GNU `as` made the bytes, as for the forms of `checked_rows`.

use super::tests::{Callee, ENDS, Form, LEAVES};
use crate::analysis::AnalysisProfile;
use crate::jump_table::JumpTableEvidence;
use crate::jump_table::checked_rows::INDEX_FROM_SLOT;
use crate::jump_table::unguarded::tests::{analyzed, targets};

const RBX_KEPT: &str =
    "rbx keeps its value across a call, as the System V AMD64 calling convention requires";

const R12_KEPT: &str =
    "r12 keeps its value across a call, as the System V AMD64 calling convention requires";

/// A `nop` as long as a call.
const NO_CALL: &[u8] = &[0x0f, 0x1f, 0x44, 0x00, 0x00];

/// `jmp` in place of `js`: every path goes to the call that ends it.
const JMP: &[u8] = &[0xeb];

/// `add rsp, 8; ret` behind the call: the function returns.
const RETURNS: &[u8] = &[
    0x48, 0x83, 0xec, 0x08, 0xff, 0xd0, 0x48, 0x83, 0xc4, 0x08, 0xc3,
];

/// The one way in passes the guard and then the call that ends it.
#[rustfmt::skip]
const KEPT_OVER_THE_CALL: Form = Form {
    code: &[
        0x53,                                               // 0x401000 push rbx
        0x41, 0x54,                                         // 0x401001 push r12
        0x48, 0x83, 0xec, 0x08,                             // 0x401003 sub rsp,0x8
        0x89, 0xfb,                                         // 0x401007 mov ebx,edi
        0x48, 0x83, 0xfb, 0x05,                             // 0x401009 cmp rbx,0x5
        0x77, 0x28,                                         // 0x40100d ja 401037
        0xe8, 0x6c, 0x00, 0x00, 0x00,                       // 0x40100f call 401080
        0xeb, 0x00,                                         // 0x401014 jmp 401016
        0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00,           // 0x401016 jmp [rbx*8+0x402000]
        0xb8, 0x00, 0x00, 0x00, 0x00,                       // 0x40101d mov eax,0x0
        0xeb, 0x13,                                         // 0x401022 jmp 401037
        0xb8, 0x01, 0x00, 0x00, 0x00,                       // 0x401024 mov eax,0x1
        0xeb, 0x0c,                                         // 0x401029 jmp 401037
        0xb8, 0x02, 0x00, 0x00, 0x00,                       // 0x40102b mov eax,0x2
        0xeb, 0x05,                                         // 0x401030 jmp 401037
        0xb8, 0x03, 0x00, 0x00, 0x00,                       // 0x401032 mov eax,0x3
        0x48, 0x83, 0xc4, 0x08,                             // 0x401037 add rsp,0x8
        0x41, 0x5c,                                         // 0x40103b pop r12
        0x5b,                                               // 0x40103d pop rbx
        0xc3,                                               // 0x40103e ret
    ],
    jump: 0x401016,
    cases: [0x40101d, 0x401024, 0x40102b, 0x401032],
};

/// The path behind the call that ends it comes in behind the guard, in front of
/// a call that returns.
#[rustfmt::skip]
const ADDRESSES_BEHIND_THE_GUARD: Form = Form {
    code: &[
        0x53,                                               // 0x401000 push rbx
        0x41, 0x54,                                         // 0x401001 push r12
        0x48, 0x83, 0xec, 0x08,                             // 0x401003 sub rsp,0x8
        0x89, 0xfb,                                         // 0x401007 mov ebx,edi
        0x85, 0xf6,                                         // 0x401009 test esi,esi
        0x78, 0x12,                                         // 0x40100b js 40101f
        0x48, 0x83, 0xfb, 0x03,                             // 0x40100d cmp rbx,0x3
        0x77, 0x30,                                         // 0x401011 ja 401043
        0xe8, 0xe8, 0xff, 0xff, 0xff,                       // 0x401013 call 401000
        0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00,           // 0x401018 jmp [rbx*8+0x402000]
        0x48, 0x8b, 0x1e,                                   // 0x40101f mov rbx,[rsi]
        0xe8, 0x59, 0x00, 0x00, 0x00,                       // 0x401022 call 401080
        0xeb, 0xea,                                         // 0x401027 jmp 401013
        0xb8, 0x00, 0x00, 0x00, 0x00,                       // 0x401029 mov eax,0x0
        0xeb, 0x13,                                         // 0x40102e jmp 401043
        0xb8, 0x01, 0x00, 0x00, 0x00,                       // 0x401030 mov eax,0x1
        0xeb, 0x0c,                                         // 0x401035 jmp 401043
        0xb8, 0x02, 0x00, 0x00, 0x00,                       // 0x401037 mov eax,0x2
        0xeb, 0x05,                                         // 0x40103c jmp 401043
        0xb8, 0x03, 0x00, 0x00, 0x00,                       // 0x40103e mov eax,0x3
        0x48, 0x83, 0xc4, 0x08,                             // 0x401043 add rsp,0x8
        0x41, 0x5c,                                         // 0x401047 pop r12
        0x5b,                                               // 0x401049 pop rbx
        0xc3,                                               // 0x40104a ret
    ],
    jump: 0x401018,
    cases: [0x401029, 0x401030, 0x401037, 0x40103e],
};

/// The path comes in before a guard of the lower half of the index, and the
/// call that returns stands before the paths part.
#[rustfmt::skip]
const ADDRESSES_BEFORE_THE_GUARD: Form = Form {
    code: &[
        0x53,                                               // 0x401000 push rbx
        0x41, 0x54,                                         // 0x401001 push r12
        0x48, 0x83, 0xec, 0x08,                             // 0x401003 sub rsp,0x8
        0x89, 0xfb,                                         // 0x401007 mov ebx,edi
        0xe8, 0xf2, 0xff, 0xff, 0xff,                       // 0x401009 call 401000
        0x85, 0xf6,                                         // 0x40100e test esi,esi
        0x78, 0x0c,                                         // 0x401010 js 40101e
        0x83, 0xfb, 0x03,                                   // 0x401012 cmp ebx,0x3
        0x77, 0x2b,                                         // 0x401015 ja 401042
        0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00,           // 0x401017 jmp [rbx*8+0x402000]
        0x48, 0x8b, 0x1e,                                   // 0x40101e mov rbx,[rsi]
        0xe8, 0x5a, 0x00, 0x00, 0x00,                       // 0x401021 call 401080
        0xeb, 0xea,                                         // 0x401026 jmp 401012
        0xb8, 0x00, 0x00, 0x00, 0x00,                       // 0x401028 mov eax,0x0
        0xeb, 0x13,                                         // 0x40102d jmp 401042
        0xb8, 0x01, 0x00, 0x00, 0x00,                       // 0x40102f mov eax,0x1
        0xeb, 0x0c,                                         // 0x401034 jmp 401042
        0xb8, 0x02, 0x00, 0x00, 0x00,                       // 0x401036 mov eax,0x2
        0xeb, 0x05,                                         // 0x40103b jmp 401042
        0xb8, 0x03, 0x00, 0x00, 0x00,                       // 0x40103d mov eax,0x3
        0x48, 0x83, 0xc4, 0x08,                             // 0x401042 add rsp,0x8
        0x41, 0x5c,                                         // 0x401046 pop r12
        0x5b,                                               // 0x401048 pop rbx
        0xc3,                                               // 0x401049 ret
    ],
    jump: 0x401017,
    cases: [0x401028, 0x40102f, 0x401036, 0x40103d],
};

/// The guard compares the low byte of the index.
#[rustfmt::skip]
const LOW_BYTE: Form = Form {
    code: &[
        0x53,                                               // 0x401000 push rbx
        0x41, 0x54,                                         // 0x401001 push r12
        0x48, 0x83, 0xec, 0x08,                             // 0x401003 sub rsp,0x8
        0x4c, 0x8d, 0x25, 0xf2, 0x0f, 0x00, 0x00,           // 0x401007 lea r12,[rip+0xff2] # 402000
        0x40, 0x0f, 0xb6, 0xdf,                             // 0x40100e movzx ebx,dil
        0x85, 0xf6,                                         // 0x401012 test esi,esi
        0x78, 0x0e,                                         // 0x401014 js 401024
        0x80, 0xfb, 0x03,                                   // 0x401016 cmp bl,0x3
        0x77, 0x2d,                                         // 0x401019 ja 401048
        0x49, 0x63, 0x04, 0x9c,                             // 0x40101b movsxd rax,[r12+rbx*4]
        0x4c, 0x01, 0xe0,                                   // 0x40101f add rax,r12
        0xff, 0xe0,                                         // 0x401022 jmp rax
        0x48, 0x8b, 0x1e,                                   // 0x401024 mov rbx,[rsi]
        0xe8, 0x54, 0x00, 0x00, 0x00,                       // 0x401027 call 401080
        0xeb, 0xe8,                                         // 0x40102c jmp 401016
        0xb8, 0x00, 0x00, 0x00, 0x00,                       // 0x40102e mov eax,0x0
        0xeb, 0x13,                                         // 0x401033 jmp 401048
        0xb8, 0x01, 0x00, 0x00, 0x00,                       // 0x401035 mov eax,0x1
        0xeb, 0x0c,                                         // 0x40103a jmp 401048
        0xb8, 0x02, 0x00, 0x00, 0x00,                       // 0x40103c mov eax,0x2
        0xeb, 0x05,                                         // 0x401041 jmp 401048
        0xb8, 0x03, 0x00, 0x00, 0x00,                       // 0x401043 mov eax,0x3
        0x48, 0x83, 0xc4, 0x08,                             // 0x401048 add rsp,0x8
        0x41, 0x5c,                                         // 0x40104c pop r12
        0x5b,                                               // 0x40104e pop rbx
        0xc3,                                               // 0x40104f ret
    ],
    jump: 0x401022,
    cases: [0x40102e, 0x401035, 0x40103c, 0x401043],
};

/// The guard compares the slot the index was loaded from, and the path that
/// ends writes that slot.
#[rustfmt::skip]
const INDEX_SLOT: Form = Form {
    code: &[
        0x55,                                               // 0x401000 push rbp
        0x48, 0x89, 0xe5,                                   // 0x401001 mov rbp,rsp
        0x48, 0x83, 0xec, 0x20,                             // 0x401004 sub rsp,0x20
        0x8b, 0x45, 0x18,                                   // 0x401008 mov eax,[rbp+0x18]
        0x48, 0x89, 0x45, 0xf0,                             // 0x40100b mov [rbp-0x10],rax
        0x85, 0xff,                                         // 0x40100f test edi,edi
        0x78, 0x1a,                                         // 0x401011 js 40102d
        0x83, 0x7d, 0x18, 0x03,                             // 0x401013 cmp [rbp+0x18],0x3
        0x77, 0x38,                                         // 0x401017 ja 401051
        0x48, 0x8b, 0x4d, 0xf0,                             // 0x401019 mov rcx,[rbp-0x10]
        0x48, 0x8d, 0x15, 0xdc, 0x0f, 0x00, 0x00,           // 0x40101d lea rdx,[rip+0xfdc] # 402000
        0x48, 0x63, 0x04, 0x8a,                             // 0x401024 movsxd rax,[rdx+rcx*4]
        0x48, 0x01, 0xd0,                                   // 0x401028 add rax,rdx
        0xff, 0xe0,                                         // 0x40102b jmp rax
        0x89, 0x75, 0x18,                                   // 0x40102d mov [rbp+0x18],esi
        0xe8, 0x4b, 0x00, 0x00, 0x00,                       // 0x401030 call 401080
        0xeb, 0xdc,                                         // 0x401035 jmp 401013
        0xb8, 0x00, 0x00, 0x00, 0x00,                       // 0x401037 mov eax,0x0
        0xeb, 0x13,                                         // 0x40103c jmp 401051
        0xb8, 0x01, 0x00, 0x00, 0x00,                       // 0x40103e mov eax,0x1
        0xeb, 0x0c,                                         // 0x401043 jmp 401051
        0xb8, 0x02, 0x00, 0x00, 0x00,                       // 0x401045 mov eax,0x2
        0xeb, 0x05,                                         // 0x40104a jmp 401051
        0xb8, 0x03, 0x00, 0x00, 0x00,                       // 0x40104c mov eax,0x3
        0xc9,                                               // 0x401051 leave
        0xc3,                                               // 0x401052 ret
    ],
    jump: 0x40102b,
    cases: [0x401037, 0x40103e, 0x401045, 0x40104c],
};

/// The block of the jump copies the address of the table, which the path that
/// ends loads from memory.
#[rustfmt::skip]
const COPIED_BASE: Form = Form {
    code: &[
        0x53,                                               // 0x401000 push rbx
        0x41, 0x54,                                         // 0x401001 push r12
        0x48, 0x83, 0xec, 0x08,                             // 0x401003 sub rsp,0x8
        0x89, 0xfb,                                         // 0x401007 mov ebx,edi
        0x85, 0xf6,                                         // 0x401009 test esi,esi
        0x78, 0x19,                                         // 0x40100b js 401026
        0x4c, 0x8d, 0x25, 0xec, 0x0f, 0x00, 0x00,           // 0x40100d lea r12,[rip+0xfec] # 402000
        0x48, 0x83, 0xfb, 0x03,                             // 0x401014 cmp rbx,0x3
        0x77, 0x30,                                         // 0x401018 ja 40104a
        0x4c, 0x89, 0xe2,                                   // 0x40101a mov rdx,r12
        0x48, 0x63, 0x04, 0x9a,                             // 0x40101d movsxd rax,[rdx+rbx*4]
        0x48, 0x01, 0xd0,                                   // 0x401021 add rax,rdx
        0xff, 0xe0,                                         // 0x401024 jmp rax
        0x4c, 0x8b, 0x26,                                   // 0x401026 mov r12,[rsi]
        0xe8, 0x52, 0x00, 0x00, 0x00,                       // 0x401029 call 401080
        0xeb, 0xe4,                                         // 0x40102e jmp 401014
        0xb8, 0x00, 0x00, 0x00, 0x00,                       // 0x401030 mov eax,0x0
        0xeb, 0x13,                                         // 0x401035 jmp 40104a
        0xb8, 0x01, 0x00, 0x00, 0x00,                       // 0x401037 mov eax,0x1
        0xeb, 0x0c,                                         // 0x40103c jmp 40104a
        0xb8, 0x02, 0x00, 0x00, 0x00,                       // 0x40103e mov eax,0x2
        0xeb, 0x05,                                         // 0x401043 jmp 40104a
        0xb8, 0x03, 0x00, 0x00, 0x00,                       // 0x401045 mov eax,0x3
        0x48, 0x83, 0xc4, 0x08,                             // 0x40104a add rsp,0x8
        0x41, 0x5c,                                         // 0x40104e pop r12
        0x5b,                                               // 0x401050 pop rbx
        0xc3,                                               // 0x401051 ret
    ],
    jump: 0x401024,
    cases: [0x401030, 0x401037, 0x40103e, 0x401045],
};

/// The sum is made in another block than the jump, and the path that ends
/// brings another destination.
#[rustfmt::skip]
const SUM_BEFORE_THE_JUMP: Form = Form {
    code: &[
        0x53,                                               // 0x401000 push rbx
        0x41, 0x54,                                         // 0x401001 push r12
        0x48, 0x83, 0xec, 0x08,                             // 0x401003 sub rsp,0x8
        0x4c, 0x8d, 0x25, 0xf2, 0x0f, 0x00, 0x00,           // 0x401007 lea r12,[rip+0xff2] # 402000
        0x89, 0xfb,                                         // 0x40100e mov ebx,edi
        0x48, 0x83, 0xfb, 0x03,                             // 0x401010 cmp rbx,0x3
        0x77, 0x31,                                         // 0x401014 ja 401047
        0x49, 0x63, 0x04, 0x9c,                             // 0x401016 movsxd rax,[r12+rbx*4]
        0x4c, 0x01, 0xe0,                                   // 0x40101a add rax,r12
        0x85, 0xf6,                                         // 0x40101d test esi,esi
        0x78, 0x02,                                         // 0x40101f js 401023
        0xff, 0xe0,                                         // 0x401021 jmp rax
        0x48, 0x8b, 0x06,                                   // 0x401023 mov rax,[rsi]
        0xe8, 0x55, 0x00, 0x00, 0x00,                       // 0x401026 call 401080
        0xeb, 0xf4,                                         // 0x40102b jmp 401021
        0xb8, 0x00, 0x00, 0x00, 0x00,                       // 0x40102d mov eax,0x0
        0xeb, 0x13,                                         // 0x401032 jmp 401047
        0xb8, 0x01, 0x00, 0x00, 0x00,                       // 0x401034 mov eax,0x1
        0xeb, 0x0c,                                         // 0x401039 jmp 401047
        0xb8, 0x02, 0x00, 0x00, 0x00,                       // 0x40103b mov eax,0x2
        0xeb, 0x05,                                         // 0x401040 jmp 401047
        0xb8, 0x03, 0x00, 0x00, 0x00,                       // 0x401042 mov eax,0x3
        0x48, 0x83, 0xc4, 0x08,                             // 0x401047 add rsp,0x8
        0x41, 0x5c,                                         // 0x40104b pop r12
        0x5b,                                               // 0x40104d pop rbx
        0xc3,                                               // 0x40104e ret
    ],
    jump: 0x401021,
    cases: [0x40102d, 0x401034, 0x40103b, 0x401042],
};

/// A guard of four values and a call that returns or, on the other path, a
/// guard of five and the call that ends it.
#[rustfmt::skip]
const WIDER_BEFORE_END: Form = Form {
    code: &[
        0x53,                                           // 0x401000 push rbx
        0x89, 0xfb,                                     // 0x401001 mov ebx,edi
        0x85, 0xf6,                                     // 0x401003 test esi,esi
        0x78, 0x0c,                                     // 0x401005 js 401013
        0x83, 0xfb, 0x04,                               // 0x401007 cmp ebx,0x4
        0x73, 0x21,                                     // 0x40100a jae 40102d
        0xe8, 0xef, 0xff, 0xff, 0xff,                   // 0x40100c call 401000
        0xeb, 0x0a,                                     // 0x401011 jmp 40101d
        0x83, 0xfb, 0x05,                               // 0x401013 cmp ebx,0x5
        0x73, 0x15,                                     // 0x401016 jae 40102d
        0xe8, 0x63, 0x00, 0x00, 0x00,                   // 0x401018 call 401080
        0x48, 0x8d, 0x0d, 0xdc, 0x0f, 0x00, 0x00,       // 0x40101d lea rcx,[rip+0xfdc] # 402000
        0x48, 0x63, 0x14, 0x99,                         // 0x401024 movsxd rdx,[rcx+rbx*4]
        0x48, 0x01, 0xca,                               // 0x401028 add rdx,rcx
        0xff, 0xe2,                                     // 0x40102b jmp rdx
        0x31, 0xc0,                                     // 0x40102d xor eax,eax
        0x5b,                                           // 0x40102f pop rbx
        0xc3,                                           // 0x401030 ret
        0xb8, 0x00, 0x00, 0x00, 0x00,                   // 0x401031 mov eax,0x0
        0x5b,                                           // 0x401036 pop rbx
        0xc3,                                           // 0x401037 ret
        0xb8, 0x01, 0x00, 0x00, 0x00,                   // 0x401038 mov eax,0x1
        0x5b,                                           // 0x40103d pop rbx
        0xc3,                                           // 0x40103e ret
        0xb8, 0x02, 0x00, 0x00, 0x00,                   // 0x40103f mov eax,0x2
        0x5b,                                           // 0x401044 pop rbx
        0xc3,                                           // 0x401045 ret
        0xb8, 0x03, 0x00, 0x00, 0x00,                   // 0x401046 mov eax,0x3
        0x5b,                                           // 0x40104b pop rbx
        0xc3,                                           // 0x40104c ret
    ],
    jump: 0x40102b,
    cases: [0x401031, 0x401038, 0x40103f, 0x401046],
};

/// The form with other bytes at an address.
fn patched(form: &Form, at: u64, bytes: &[u8]) -> Form {
    let mut code = form.code.to_vec();
    code[usize::try_from(at - 0x40_1000).unwrap()..][..bytes.len()].copy_from_slice(bytes);
    Form {
        code: code.leak(),
        ..*form
    }
}

fn distances(form: &Form, callee: &[u8]) -> anyhow::Result<Option<JumpTableEvidence>> {
    Ok(Callee::new(callee)
        .read(form, "distances", AnalysisProfile::Current)?
        .1)
}

fn addresses(form: &Form, callee: &[u8]) -> anyhow::Result<Option<JumpTableEvidence>> {
    let elf = Callee::new(callee).elf_of_addresses(form);
    Ok(analyzed(&elf, form.jump, AnalysisProfile::Current, "addresses")?.1)
}

fn is_read(table: Option<JumpTableEvidence>, form: &Form, assumptions: &[&str]) {
    let table = table.unwrap_or_else(|| panic!("no table at {:#x}", form.jump));
    assert_eq!(targets(&table), form.cases);
    assert_eq!(table.assumptions, assumptions);
}

/// Six rows pass the guard and the table has four, so it is refused with the
/// guard. Without the path the guard is on, the table would be read to where
/// it seems to end.
#[test]
fn a_table_of_addresses_whose_guard_is_left_out_is_not_read_to_its_end() -> anyhow::Result<()> {
    let form = &KEPT_OVER_THE_CALL;
    assert!(addresses(form, LEAVES)?.is_none());
    // With `cmp rbx, 3` the table holds with the path, and the call is one
    // that RBX survives.
    let four = &patched(form, 0x40_100c, &[3]);
    is_read(addresses(four, LEAVES)?, four, &[RBX_KEPT]);
    Ok(())
}

/// The register is only said to survive the call that returns.
#[test]
fn a_call_that_ends_a_path_is_none_the_index_is_kept_over() -> anyhow::Result<()> {
    for (form, call) in [
        (&ADDRESSES_BEHIND_THE_GUARD, 0x40_1013),
        (&ADDRESSES_BEFORE_THE_GUARD, 0x40_1009),
    ] {
        is_read(addresses(form, LEAVES)?, form, &[RBX_KEPT, ENDS]);
        let without = &patched(form, call, NO_CALL);
        is_read(addresses(without, LEAVES)?, without, &[ENDS]);
        assert!(addresses(form, RETURNS)?.is_none(), "{call:#x}");
    }
    Ok(())
}

/// A guard of the low byte needs the bytes above it clear on every path, and
/// one path at least that clears them.
#[test]
fn a_guard_of_the_low_byte_leaves_the_path_out() -> anyhow::Result<()> {
    let form = &LOW_BYTE;
    // The address of the table comes from the facts of the whole graph, in
    // which R12 crosses the call.
    is_read(distances(form, LEAVES)?, form, &[R12_KEPT, ENDS]);
    assert!(distances(form, RETURNS)?.is_none());
    assert!(distances(&patched(form, 0x40_1014, JMP), LEAVES)?.is_none());
    Ok(())
}

/// The index is followed back to the load of the slot the guard compares.
#[test]
fn a_guard_of_the_slot_of_the_index_leaves_the_path_out() -> anyhow::Result<()> {
    let form = &INDEX_SLOT;
    is_read(distances(form, LEAVES)?, form, &[INDEX_FROM_SLOT, ENDS]);
    assert!(distances(form, RETURNS)?.is_none());
    // No path is left on which the slot is loaded.
    assert!(distances(&patched(form, 0x40_1011, JMP), LEAVES)?.is_none());

    // `nop; jmp [rcx*8 + 0x402000]`: a table of addresses does not state what
    // this proof assumes, with the path and without it.
    let mut row = vec![0x66, 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0];
    row.extend([0xff, 0x24, 0xcd, 0x00, 0x20, 0x40, 0x00]);
    let form = &Form {
        jump: 0x40_1026,
        ..patched(form, 0x40_101d, &row)
    };
    assert!(addresses(form, LEAVES)?.is_none());
    Ok(())
}

/// The address of the table is followed back to the `lea` that makes it.
#[test]
fn the_address_of_a_table_is_not_taken_from_no_path() -> anyhow::Result<()> {
    let form = &COPIED_BASE;
    is_read(distances(form, LEAVES)?, form, &[ENDS]);
    assert!(distances(form, RETURNS)?.is_none());
    let no_path = &patched(form, 0x40_100b, JMP);
    assert!(distances(no_path, LEAVES)?.is_none());
    // `movsxd rax, [r12+rbx*4]; add rax, r12`: the row load names the register
    // the other blocks set.
    let named = [0x90, 0x90, 0x90, 0x49, 0x63, 0x04, 0x9c, 0x4c, 0x01, 0xe0];
    assert!(distances(&patched(no_path, 0x40_101a, &named), LEAVES)?.is_none());
    Ok(())
}

/// The destination is followed back to the sum that makes it.
#[test]
fn the_destination_of_a_jump_is_not_taken_from_no_path() -> anyhow::Result<()> {
    let form = &SUM_BEFORE_THE_JUMP;
    is_read(distances(form, LEAVES)?, form, &[ENDS]);
    assert!(distances(form, RETURNS)?.is_none());
    assert!(distances(&patched(form, 0x40_101f, JMP), LEAVES)?.is_none());
    Ok(())
}

/// The second guard admits a row the table does not have, on a path that ends
/// at a call. With that path the table is refused, without it the first guard
/// proves the rows over a call that returns.
#[test]
fn a_wider_guard_before_a_call_that_ends_the_path_is_left_out() -> anyhow::Result<()> {
    let form = &WIDER_BEFORE_END;
    is_read(distances(form, LEAVES)?, form, &[RBX_KEPT, ENDS]);
    assert!(distances(form, RETURNS)?.is_none());
    Ok(())
}
