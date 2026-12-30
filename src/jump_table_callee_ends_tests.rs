//! Tables that hold only when a path ends at a call of a function that does
//! not return by the end of its range, and the functions that do not count as
//! one. GNU `as` made the bytes, as for the forms of `checked_rows`.

use super::MAX_CALLEE_BYTES;
use crate::analysis::{AnalysisProfile, FunctionGraph};
use crate::decompile::pipeline;
use crate::image::Image;
use crate::jump_table::JumpTableEvidence;
use crate::jump_table::unguarded::tests::{
    RODATA, TEXT, analyzed, build_elf_of, image_of, rows, targets,
};
use crate::jump_table::values::{Pass, Reading};

/// A function that calls [`DIE`], the address of its jump and its four cases.
pub(super) struct Form {
    pub(super) code: &'static [u8],
    pub(super) jump: u64,
    pub(super) cases: [u64; 4],
}

#[rustfmt::skip]
const BEHIND_THE_GUARD: Form = Form {
    code: &[
        0x53,                                       // 0x401000 push rbx
        0x41, 0x54,                                 // 0x401001 push r12
        0x48, 0x83, 0xec, 0x08,                     // 0x401003 sub rsp,0x8
        0x4c, 0x8d, 0x25, 0xf2, 0x0f, 0x00, 0x00,   // 0x401007 lea r12,[rip+0xff2] # 402000
        0x89, 0xfb,                                 // 0x40100e mov ebx,edi
        0x85, 0xf6,                                 // 0x401010 test esi,esi
        0x78, 0x0f,                                 // 0x401012 js 401023
        0x48, 0x83, 0xfb, 0x03,                     // 0x401014 cmp rbx,0x3
        0x77, 0x2d,                                 // 0x401018 ja 401047
        0x49, 0x63, 0x04, 0x9c,                     // 0x40101a movsxd rax,[r12+rbx*4]
        0x4c, 0x01, 0xe0,                           // 0x40101e add rax,r12
        0xff, 0xe0,                                 // 0x401021 jmp rax
        0x48, 0x8b, 0x1e,                           // 0x401023 mov rbx,[rsi]
        0xe8, 0x55, 0x00, 0x00, 0x00,               // 0x401026 call 401080
        0xeb, 0xed,                                 // 0x40102b jmp 40101a
        0xb8, 0x00, 0x00, 0x00, 0x00,               // 0x40102d mov eax,0x0
        0xeb, 0x13,                                 // 0x401032 jmp 401047
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x401034 mov eax,0x1
        0xeb, 0x0c,                                 // 0x401039 jmp 401047
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x40103b mov eax,0x2
        0xeb, 0x05,                                 // 0x401040 jmp 401047
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401042 mov eax,0x3
        0x48, 0x83, 0xc4, 0x08,                     // 0x401047 add rsp,0x8
        0x41, 0x5c,                                 // 0x40104b pop r12
        0x5b,                                       // 0x40104d pop rbx
        0xc3,                                       // 0x40104e ret
    ],
    jump: 0x401021,
    cases: [0x40102d, 0x401034, 0x40103b, 0x401042],
};

#[rustfmt::skip]
const BEFORE_THE_GUARD: Form = Form {
    code: &[
        0x53,                                       // 0x401000 push rbx
        0x41, 0x54,                                 // 0x401001 push r12
        0x48, 0x83, 0xec, 0x08,                     // 0x401003 sub rsp,0x8
        0x4c, 0x8d, 0x25, 0xf2, 0x0f, 0x00, 0x00,   // 0x401007 lea r12,[rip+0xff2] # 402000
        0x89, 0xfb,                                 // 0x40100e mov ebx,edi
        0x85, 0xf6,                                 // 0x401010 test esi,esi
        0x78, 0x0e,                                 // 0x401012 js 401022
        0x83, 0xfb, 0x03,                           // 0x401014 cmp ebx,0x3
        0x77, 0x2d,                                 // 0x401017 ja 401046
        0x49, 0x63, 0x04, 0x9c,                     // 0x401019 movsxd rax,[r12+rbx*4]
        0x4c, 0x01, 0xe0,                           // 0x40101d add rax,r12
        0xff, 0xe0,                                 // 0x401020 jmp rax
        0x48, 0x8b, 0x1e,                           // 0x401022 mov rbx,[rsi]
        0xe8, 0x56, 0x00, 0x00, 0x00,               // 0x401025 call 401080
        0xeb, 0xe8,                                 // 0x40102a jmp 401014
        0xb8, 0x00, 0x00, 0x00, 0x00,               // 0x40102c mov eax,0x0
        0xeb, 0x13,                                 // 0x401031 jmp 401046
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x401033 mov eax,0x1
        0xeb, 0x0c,                                 // 0x401038 jmp 401046
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x40103a mov eax,0x2
        0xeb, 0x05,                                 // 0x40103f jmp 401046
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401041 mov eax,0x3
        0x48, 0x83, 0xc4, 0x08,                     // 0x401046 add rsp,0x8
        0x41, 0x5c,                                 // 0x40104a pop r12
        0x5b,                                       // 0x40104c pop rbx
        0xc3,                                       // 0x40104d ret
    ],
    jump: 0x401020,
    cases: [0x40102c, 0x401033, 0x40103a, 0x401041],
};

#[rustfmt::skip]
const ANOTHER_BASE: Form = Form {
    code: &[
        0x53,                                       // 0x401000 push rbx
        0x41, 0x54,                                 // 0x401001 push r12
        0x48, 0x83, 0xec, 0x08,                     // 0x401003 sub rsp,0x8
        0x89, 0xfb,                                 // 0x401007 mov ebx,edi
        0x85, 0xf6,                                 // 0x401009 test esi,esi
        0x78, 0x16,                                 // 0x40100b js 401023
        0x4c, 0x8d, 0x25, 0xec, 0x0f, 0x00, 0x00,   // 0x40100d lea r12,[rip+0xfec] # 402000
        0x48, 0x83, 0xfb, 0x03,                     // 0x401014 cmp rbx,0x3
        0x77, 0x31,                                 // 0x401018 ja 40104b
        0x49, 0x63, 0x04, 0x9c,                     // 0x40101a movsxd rax,[r12+rbx*4]
        0x4c, 0x01, 0xe0,                           // 0x40101e add rax,r12
        0xff, 0xe0,                                 // 0x401021 jmp rax
        0x4c, 0x8d, 0x25, 0xd6, 0x10, 0x00, 0x00,   // 0x401023 lea r12,[rip+0x10d6] # 402100
        0xe8, 0x51, 0x00, 0x00, 0x00,               // 0x40102a call 401080
        0xeb, 0xe3,                                 // 0x40102f jmp 401014
        0xb8, 0x00, 0x00, 0x00, 0x00,               // 0x401031 mov eax,0x0
        0xeb, 0x13,                                 // 0x401036 jmp 40104b
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x401038 mov eax,0x1
        0xeb, 0x0c,                                 // 0x40103d jmp 40104b
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x40103f mov eax,0x2
        0xeb, 0x05,                                 // 0x401044 jmp 40104b
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401046 mov eax,0x3
        0x48, 0x83, 0xc4, 0x08,                     // 0x40104b add rsp,0x8
        0x41, 0x5c,                                 // 0x40104f pop r12
        0x5b,                                       // 0x401051 pop rbx
        0xc3,                                       // 0x401052 ret
    ],
    jump: 0x401021,
    cases: [0x401031, 0x401038, 0x40103f, 0x401046],
};

#[rustfmt::skip]
const NO_OTHER_WAY: Form = Form {
    code: &[
        0x53,                                       // 0x401000 push rbx
        0x41, 0x54,                                 // 0x401001 push r12
        0x48, 0x83, 0xec, 0x08,                     // 0x401003 sub rsp,0x8
        0x48, 0x8b, 0x1e,                           // 0x401007 mov rbx,[rsi]
        0xe8, 0x71, 0x00, 0x00, 0x00,               // 0x40100a call 401080
        0x4c, 0x8d, 0x25, 0xea, 0x0f, 0x00, 0x00,   // 0x40100f lea r12,[rip+0xfea] # 402000
        0x83, 0xfb, 0x03,                           // 0x401016 cmp ebx,0x3
        0x77, 0x23,                                 // 0x401019 ja 40103e
        0x49, 0x63, 0x04, 0x9c,                     // 0x40101b movsxd rax,[r12+rbx*4]
        0x4c, 0x01, 0xe0,                           // 0x40101f add rax,r12
        0xff, 0xe0,                                 // 0x401022 jmp rax
        0xb8, 0x00, 0x00, 0x00, 0x00,               // 0x401024 mov eax,0x0
        0xeb, 0x13,                                 // 0x401029 jmp 40103e
        0xb8, 0x01, 0x00, 0x00, 0x00,               // 0x40102b mov eax,0x1
        0xeb, 0x0c,                                 // 0x401030 jmp 40103e
        0xb8, 0x02, 0x00, 0x00, 0x00,               // 0x401032 mov eax,0x2
        0xeb, 0x05,                                 // 0x401037 jmp 40103e
        0xb8, 0x03, 0x00, 0x00, 0x00,               // 0x401039 mov eax,0x3
        0x48, 0x83, 0xc4, 0x08,                     // 0x40103e add rsp,0x8
        0x41, 0x5c,                                 // 0x401042 pop r12
        0x5b,                                       // 0x401044 pop rbx
        0xc3,                                       // 0x401045 ret
    ],
    jump: 0x401022,
    cases: [0x401024, 0x40102b, 0x401032, 0x401039],
};

/// Where the function that prints a message and leaves stands.
const DIE: u64 = TEXT + 0x80;

/// `sub rsp, 8; call rax`, the end of the function.
pub(super) const LEAVES: &[u8] = &[0x48, 0x83, 0xec, 0x08, 0xff, 0xd0];

/// What the image says of the function at [`DIE`].
#[derive(Clone, Copy)]
pub(super) struct Callee<'a> {
    code: &'a [u8],
    /// Its unwind row, from where to where, and whether a handler covers it.
    row: Option<(u64, u64, bool)>,
    /// The size its symbol gives it.
    size: Option<u64>,
}

impl<'a> Callee<'a> {
    pub(super) fn new(code: &'a [u8]) -> Self {
        Self {
            code,
            row: Some((DIE, DIE + code.len() as u64, false)),
            size: Some(code.len() as u64),
        }
    }

    fn elf(&self, form: &Form) -> Vec<u8> {
        const INDEX: usize = 0x200;
        const CIE: usize = 0x300;
        let distance = |to: u64, from: u64| (to.wrapping_sub(from) as i32).to_le_bytes();
        let mut code = form.code.to_vec();
        code.resize((DIE - TEXT) as usize, 0xcc);
        code.extend(self.code);
        let mut functions = vec![(TEXT, form.code.len() as u64)];
        functions.extend(self.size.map(|size| (DIE, size)));

        let mut rodata = rows(RODATA, &form.cases);
        // `.eh_frame_hdr`, `.eh_frame` behind it: version 1, both pointers
        // relative, then the rows by their start.
        rodata.resize(INDEX, 0);
        rodata.extend([1, 0x1b, 3, 0x3b]);
        let at = RODATA + INDEX as u64;
        rodata.extend(distance(RODATA + CIE as u64, at + 4));
        let own = (TEXT, TEXT + form.code.len() as u64, false);
        let records: Vec<_> = std::iter::once(own).chain(self.row).collect();
        let record = |index: usize| RODATA + (CIE + 0x20 * (index + 1)) as u64;
        rodata.extend((records.len() as u32).to_le_bytes());
        for (index, &(start, ..)) in records.iter().enumerate() {
            rodata.extend(distance(start, at));
            rodata.extend(distance(record(index), at));
        }
        rodata.resize(CIE, 0);
        // A CIE with a personality routine ("zPLR").
        rodata.extend(24_u32.to_le_bytes());
        rodata.extend([0, 0, 0, 0, 1, b'z', b'P', b'L', b'R', 0, 1, 0x78, 16, 7]);
        rodata.extend([0x9b, 0, 0, 0, 0, 0x1b, 0x1b, 0, 0, 0]);
        for (index, &(start, end, handler)) in records.iter().enumerate() {
            let at = record(index);
            rodata.resize((at - RODATA) as usize, 0);
            rodata.extend(24_u32.to_le_bytes());
            rodata.extend(((at + 4 - RODATA) as u32 - CIE as u32).to_le_bytes());
            rodata.extend(distance(start, at + 8));
            rodata.extend(((end - start) as u32).to_le_bytes());
            rodata.push(4);
            rodata.extend(u32::from(handler).to_le_bytes());
            rodata.extend([0; 7]);
        }
        let mut elf = build_elf_of(&code, &functions, &rodata);
        // PT_GNU_EH_FRAME behind the two segments.
        elf[56..58].copy_from_slice(&3_u16.to_le_bytes());
        let header = &mut elf[64 + 2 * 56..][..56];
        header[..4].copy_from_slice(&0x6474_e550_u32.to_le_bytes());
        header[4..8].copy_from_slice(&4_u32.to_le_bytes());
        let size = 12 + 8 * records.len() as u64;
        let fields = [0x2000 + INDEX as u64, at, at, size, size, 4];
        for (field, value) in header[8..].as_chunks_mut::<8>().0.iter_mut().zip(fields) {
            *field = value.to_le_bytes();
        }
        elf
    }

    /// The same with a table of 8-byte addresses.
    pub(super) fn elf_of_addresses(&self, form: &Form) -> Vec<u8> {
        let mut elf = self.elf(form);
        for (row, case) in form.cases.iter().enumerate() {
            elf[0x2000 + 8 * row..][..8].copy_from_slice(&case.to_le_bytes());
        }
        elf
    }

    pub(super) fn read(
        &self,
        form: &Form,
        name: &str,
        profile: AnalysisProfile,
    ) -> anyhow::Result<(FunctionGraph, Option<JumpTableEvidence>)> {
        analyzed(&self.elf(form), form.jump, profile, name)
    }

    /// What a pass says of the calls of this function.
    fn end(&self, name: &str) -> anyhow::Result<Option<String>> {
        Ok(end(&image_of(&self.elf(&BEFORE_THE_GUARD), name)?, DIE))
    }
}

fn end(image: &Image, callee: u64) -> Option<String> {
    Pass::new(image, &mut Reading::new()).callee_end(callee)
}

pub(super) const ENDS: &str = "no call of 0x401080 returns: every path through it ends at the call at \
                    0x401084, which does not return there, since the unwind row \
                    0x401080..0x401086 ends with it";

/// The path behind the call comes in behind the guard, brings an index whose
/// upper half the guard does not bound, or another table address.
#[test]
fn a_path_ends_at_a_call_that_ends_the_callees_range() -> anyhow::Result<()> {
    for (name, form) in [
        ("behind the guard", &BEHIND_THE_GUARD),
        ("before the guard", &BEFORE_THE_GUARD),
        ("another base", &ANOTHER_BASE),
    ] {
        let (graph, table) = Callee::new(LEAVES).read(form, name, AnalysisProfile::Current)?;
        let table = table.unwrap_or_else(|| panic!("{name}: no table"));
        assert_eq!(targets(&table), form.cases, "{name}");
        let stated = table.assumptions.iter().filter(|known| *known == ENDS);
        assert_eq!(stated.count(), 1, "{name}: {:?}", table.assumptions);
        // Only the proof leaves the path out: graph and text go on with it.
        assert!(
            !graph
                .warnings
                .iter()
                .any(|known| known.contains("0x401084"))
        );
        let text = pipeline::run(&graph, &pipeline::Context::current())
            .decompilation
            .text();
        assert!(text.contains("switch ("), "{name}: {text}");
        assert!(!text.contains("__function_end("), "{name}: {text}");

        // The results of 0.2.6 and before stay as they were.
        let older = AnalysisProfile::PreOutputs027;
        let (_, table) = Callee::new(LEAVES).read(form, name, older)?;
        assert!(table.is_none(), "{name}, 0.2.6");
    }
    Ok(())
}

/// A table that holds with every path of the graph says nothing of calls.
#[test]
fn a_table_that_holds_without_it_carries_no_such_assumption() -> anyhow::Result<()> {
    // `mov ebx, [rsi]; nop`: the path brings an index the guard bounds.
    let mut code = BEFORE_THE_GUARD.code.to_vec();
    code[0x22..0x25].copy_from_slice(&[0x8b, 0x1e, 0x90]);
    let form = Form {
        code: code.leak(),
        ..BEFORE_THE_GUARD
    };
    let (_, table) = Callee::new(LEAVES).read(&form, "bounded", AnalysisProfile::Current)?;
    let table = table.expect("a table");
    assert!(!table.assumptions.iter().any(|known| known == ENDS));
    Ok(())
}

/// Where no path is left, nothing sets what the proof asks for.
#[test]
fn a_dispatch_only_such_calls_lead_to_has_no_table() -> anyhow::Result<()> {
    let callee = Callee::new(LEAVES);
    let (_, table) = callee.read(&NO_OTHER_WAY, "no other way", AnalysisProfile::Current)?;
    assert!(table.is_none());
    Ok(())
}

/// Each callee with one thing that lets it return, or that leaves open
/// whether it does.
#[test]
fn a_callee_that_may_return_ends_no_path() -> anyhow::Result<()> {
    let plain = Callee::new(LEAVES);
    let end = DIE + LEAVES.len() as u64;
    let jump_to_the_entry = [0x85, 0xff, 0x75, 0x05, 0xe9, 0x77, 0xff, 0xff, 0xff];
    let jump_to_the_entry = [&jump_to_the_entry[..], LEAVES].concat();
    let refused = [
        // `add rsp, 8; ret` behind the call, in its range.
        (
            "goes on behind the call",
            Callee::new(&[
                0x48, 0x83, 0xec, 0x08, 0xff, 0xd0, 0x48, 0x83, 0xc4, 0x08, 0xc3,
            ]),
        ),
        // `test edi, edi; jne over; ret; over:`
        (
            "returns on one path",
            Callee::new(&[
                0x85, 0xff, 0x75, 0x01, 0xc3, 0x48, 0x83, 0xec, 0x08, 0xff, 0xd0,
            ]),
        ),
        (
            "without a range",
            Callee {
                row: None,
                size: None,
                ..plain
            },
        ),
        (
            "with a handler",
            Callee {
                row: Some((DIE, end, true)),
                ..plain
            },
        ),
        // `test edi, edi; jne over; jmp 0x401000; over:`
        ("jumps to another function", Callee::new(&jump_to_the_entry)),
        // `test edi, edi; jne over; jmp rax; over:`
        (
            "jumps through a register",
            Callee::new(&[
                0x85, 0xff, 0x75, 0x02, 0xff, 0xe0, 0x48, 0x83, 0xec, 0x08, 0xff, 0xd0,
            ]),
        ),
        // `test edi, edi; je end`
        (
            "goes over its end",
            Callee::new(&[0x85, 0xff, 0x74, 0x06, 0x48, 0x83, 0xec, 0x08, 0xff, 0xd0]),
        ),
        // `mov eax, 60; syscall`
        (
            "ends with a system call",
            Callee::new(&[0xb8, 60, 0, 0, 0, 0x0f, 0x05]),
        ),
        // `test edi, edi; jne over`, a byte that is no instruction, `over:`
        (
            "bytes that are no instruction",
            Callee::new(&[
                0x85, 0xff, 0x75, 0x01, 0x06, 0x48, 0x83, 0xec, 0x08, 0xff, 0xd0,
            ]),
        ),
        (
            "inside another row",
            Callee {
                row: Some((DIE - 0x10, end, false)),
                size: None,
                ..plain
            },
        ),
        // The function goes on behind its row, as its symbol says.
        (
            "a longer symbol",
            Callee {
                code: &[LEAVES, &[0xc3]].concat(),
                size: Some(7),
                ..plain
            },
        ),
    ];
    for (name, callee) in refused {
        assert_eq!(callee.end(name)?, None, "{name}");
        for form in [&BEHIND_THE_GUARD, &BEFORE_THE_GUARD, &ANOTHER_BASE] {
            let (_, table) = callee.read(form, name, AnalysisProfile::Current)?;
            assert!(table.is_none(), "{name}, {:#x}", form.jump);
        }
    }
    Ok(())
}

/// `call rax; jmp back`: it does not return, but no call ends its range.
#[test]
fn a_loop_is_no_such_callee() -> anyhow::Result<()> {
    assert_eq!(Callee::new(&[0xff, 0xd0, 0xeb, 0xfc]).end("loop")?, None);
    Ok(())
}

#[test]
fn a_callee_may_branch_loop_and_trap_before_its_last_call() -> anyhow::Result<()> {
    // `test edi, edi; jne over; ud2; over:`
    let traps = [
        0x85, 0xff, 0x75, 0x02, 0x0f, 0x0b, 0x48, 0x83, 0xec, 0x08, 0xff, 0xd0,
    ];
    // `again: call rcx; test eax, eax; je again; jmp over; int3; over:`
    let loops = [0xff, 0xd1, 0x85, 0xc0, 0x74, 0xfa, 0xeb, 0x01, 0xcc];
    let loops = [&loops[..], LEAVES].concat();
    for (code, call) in [(&traps[..], "0x40108a"), (&loops, "0x40108d")] {
        let found = Callee::new(code).end("branches")?.expect(call);
        assert!(found.contains(&format!("the call at {call},")), "{found}");
    }
    Ok(())
}

/// Without a row for it, the size a symbol declares is the range.
#[test]
fn a_declared_range_says_it_too() -> anyhow::Result<()> {
    let declared = Callee {
        row: None,
        ..Callee::new(LEAVES)
    };
    let found = declared.end("declared")?.expect("an end");
    let range = "the range 0x401080..0x401086 that a table of the image declares ends with it";
    assert!(found.ends_with(range), "{found}");
    // An image without an unwind index does not say which call has a handler.
    let mut elf = declared.elf(&BEFORE_THE_GUARD);
    elf[56] = 2;
    assert_eq!(end(&image_of(&elf, "no index")?, DIE), None);
    Ok(())
}

/// In Go a function returns when a deferred call recovers from the panic of
/// its callee. An image that may hold Go code is not looked at.
#[test]
fn a_callee_in_a_go_image_ends_no_path() -> anyhow::Result<()> {
    let mut elf = Callee::new(LEAVES).elf(&BEFORE_THE_GUARD);
    assert!(end(&image_of(&elf, "no Go")?, DIE).is_some());
    // The data section gets the name of Go's function table.
    elf[0x31a0..0x31ab].copy_from_slice(b".gopclntab\0");
    elf[0x3200 + 2 * 64] = 0x40;
    elf[0x3200 + 5 * 64 + 32] = 0x60;
    assert_eq!(end(&image_of(&elf, "Go")?, DIE), None);
    Ok(())
}

#[test]
fn a_long_callee_is_not_looked_at() -> anyhow::Result<()> {
    let longest = usize::try_from(MAX_CALLEE_BYTES)? - LEAVES.len();
    let code = [&vec![0x90; longest][..], LEAVES].concat();
    assert!(Callee::new(&code).end("longest")?.is_some());
    let code = [&[0x90][..], &code].concat();
    assert_eq!(Callee::new(&code).end("too long")?, None);
    Ok(())
}

/// The instructions of a callee are paid from the work all tables of the
/// function share, and a callee whose work ran out ends no path.
#[test]
fn the_work_on_callees_is_shared_and_bounded() -> anyhow::Result<()> {
    let work = |code: &[u8], left: usize| -> anyhow::Result<_> {
        let image = image_of(&Callee::new(code).elf(&BEFORE_THE_GUARD), "work")?;
        let mut reading = Reading {
            left: Some(left),
            ..Reading::new()
        };
        let found = Pass::new(&image, &mut reading).callee_end(DIE);
        Ok((found.is_some(), reading.left))
    };
    // One for the question, one for each of the two instructions.
    assert_eq!(work(LEAVES, 3)?, (true, Some(0)));
    assert_eq!(work(LEAVES, 2)?, (false, None));
    let longer = [&[0x90; 5][..], LEAVES].concat();
    assert_eq!(work(&longer, 8)?, (true, Some(0)));
    Ok(())
}

/// A row that was not read, or that another one overlaps, leaves the end of
/// the function open, whatever size its symbol declares.
#[test]
fn a_callee_with_an_unclear_row_ends_no_path() -> anyhow::Result<()> {
    let callee = Callee {
        size: Some(LEAVES.len() as u64),
        ..Callee::new(LEAVES)
    };
    assert!(callee.end("clear row")?.is_some());
    let mut elf = callee.elf(&BEFORE_THE_GUARD);
    // The first row reaches over the second.
    elf[0x232c..0x2330].copy_from_slice(&0xc0_u32.to_le_bytes());
    assert_eq!(end(&image_of(&elf, "overlapped row")?, DIE), None);
    let mut elf = callee.elf(&BEFORE_THE_GUARD);
    // The record of the second row names no CIE.
    elf[0x2344..0x2348].copy_from_slice(&0x7fff_u32.to_le_bytes());
    assert_eq!(end(&image_of(&elf, "unread row")?, DIE), None);
    Ok(())
}

/// A table that ends where the reader ended it takes that for granted
/// already: it is not read when a path must be left out as well.
#[test]
fn a_table_without_proved_rows_does_not_lean_on_a_callee() -> anyhow::Result<()> {
    let mut code = ANOTHER_BASE.code.to_vec();
    // `nop` in place of `cmp rbx, 3; ja out`.
    code[0x14..0x1a].fill(0x90);
    let form = Form {
        code: code.leak(),
        ..ANOTHER_BASE
    };
    let (_, table) = Callee::new(LEAVES).read(&form, "open", AnalysisProfile::Current)?;
    assert!(table.is_none());
    Ok(())
}

/// The tables of 8-byte addresses take the same guards.
#[test]
fn a_table_of_addresses_leaves_such_a_path_out_too() -> anyhow::Result<()> {
    let mut code = BEHIND_THE_GUARD.code.to_vec();
    // `xchg ax, ax; jmp [rbx*8 + 0x402000]`
    code[0x1a..0x23].copy_from_slice(&[0x66, 0x90, 0xff, 0x24, 0xdd, 0, 0x20, 0x40, 0]);
    let form = Form {
        code: code.leak(),
        jump: 0x40_101c,
        ..BEHIND_THE_GUARD
    };
    let read = |callee: &[u8]| {
        let elf = Callee::new(callee).elf_of_addresses(&form);
        analyzed(&elf, form.jump, AnalysisProfile::Current, "addresses")
    };
    let table = read(LEAVES)?.1.expect("a table");
    assert_eq!(targets(&table), form.cases);
    assert!(table.assumptions.iter().any(|known| known == ENDS));
    let returns = [LEAVES, &[0x48, 0x83, 0xc4, 0x08, 0xc3]].concat();
    assert!(read(&returns)?.1.is_none());
    Ok(())
}

/// Another call can enter the block behind the call that ends the path, and
/// goes on to the dispatch from there. (An entry right behind the call, or
/// behind padding, would say that another function starts there.)
#[test]
fn a_block_entered_behind_the_call_is_no_path_that_ends() -> anyhow::Result<()> {
    // Where `ja out` keeps its distance, and where the block with the call
    // and the last case stand.
    let forms = [
        (&BEHIND_THE_GUARD, 0x19, 0x23, 0x42),
        (&BEFORE_THE_GUARD, 0x18, 0x22, 0x41),
    ];
    for (form, guard, block, last) in forms {
        let read = |distance: i32| {
            let mut code = form.code.to_vec();
            // `pop rbx; push rbx` in place of the load, and `cdq` behind the
            // call, which stands one byte earlier.
            code.copy_within(block + 3..block + 8, block + 2);
            code[block..block + 2].copy_from_slice(&[0x5b, 0x53]);
            code[block + 3] += 1;
            code[block + 7] = 0x99;
            // `ja` goes to the last case, which is a call in place of the move.
            code[guard] -= 5;
            code[last] = 0xe8;
            code[last + 1..last + 5].copy_from_slice(&distance.to_le_bytes());
            let form = Form {
                code: code.leak(),
                ..*form
            };
            Callee::new(LEAVES).read(&form, "entered", AnalysisProfile::Current)
        };
        // A call of the function at `DIE` enters no block.
        let elsewhere = i32::try_from(DIE - TEXT)? - i32::try_from(last + 5)?;
        let table = read(elsewhere)?.1.expect("a table");
        assert!(table.assumptions.iter().any(|known| known == ENDS));
        // The instruction behind the `cdq`.
        let (graph, table) = read(-0x1c)?;
        assert!(table.is_none(), "{last:x}: {:?}", graph.call_targets);
    }
    Ok(())
}
