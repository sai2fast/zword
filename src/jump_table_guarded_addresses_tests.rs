//! Tests of a table of addresses behind a guard on part of its index: the low
//! 8, 16 or 32 bits are compared, and the dispatch indexes with all 64. Two
//! paths set the index, so the compared value does not name the row.

use super::absolute::tests::{is_a_switch, is_no_table, with};
use super::forms::{Form, patched};
use super::tests::{TEXT, analyzed, build_elf_of, targets};
use crate::analysis::{AnalysisProfile, FunctionGraph};
use crate::decompile::{DecompilationStatus, pipeline, profile};

const NEAR: u64 = 0x40_1004;
const FAR: u64 = 0x40_100e;
const GUARD: u64 = 0x40_1016;
const BEHIND: u64 = 0x40_101c;

/// The dispatch with room for an instruction or two on each of the paths
/// (`NEAR`, `FAR`), for the comparison (`GUARD`) and behind it (`BEHIND`).
#[rustfmt::skip]
const ROOM: Form = Form {
    code: &[
        0x85, 0xf6,                                     // 0x401000 test esi,esi
        0x74, 0x0a,                                     // 0x401002 je 40100e
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, // 0x401004
        0xeb, 0x08,                                     // 0x40100c jmp 401016
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, // 0x40100e
        0x90, 0x90, 0x90, 0x90,                         // 0x401016
        0x77, 0x0f,                                     // 0x40101a ja 40102b
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, // 0x40101c
        0xff, 0x24, 0xc5, 0x00, 0x20, 0x40, 0x00,       // 0x401024 jmp [rax*8+0x402000]
        0xb8, 0x63, 0x00, 0x00, 0x00,                   // 0x40102b mov eax,0x63
        0xc3,                                           // 0x401030 ret
        0xb8, 0x0a, 0x00, 0x00, 0x00,                   // 0x401031 mov eax,0xa
        0xc3,                                           // 0x401036 ret
        0xb8, 0x15, 0x00, 0x00, 0x00,                   // 0x401037 mov eax,0x15
        0xc3,                                           // 0x40103c ret
        0xb8, 0x20, 0x00, 0x00, 0x00,                   // 0x40103d mov eax,0x20
        0xc3,                                           // 0x401042 ret
        0xb8, 0x2b, 0x00, 0x00, 0x00,                   // 0x401043 mov eax,0x2b
        0xc3,                                           // 0x401048 ret
    ],
    size: 0x49,
    jump: 0x40_1024,
    cases: &[0x40_1031, 0x40_1037, 0x40_103d, 0x40_1043],
};

/// How compilers write the dispatch for an index of one width, and how each
/// part of it goes wrong.
struct Width {
    name: &'static str,
    /// `mov eax, edi` or `movzx eax, dil`, `di`: from the first argument.
    near: &'static [u8],
    /// The same from `[rdx]`.
    far: &'static [u8],
    /// Right in front of the `ja`: a reader of one guard asks for the pair.
    guard: &'static [u8],
    /// `movsx eax, dil` or `di`. The unsigned comparison of 32 bits leaves
    /// no value a sign extension changes, so there is none for that width.
    signed: Option<&'static [u8]>,
    /// The index set from RCX: the low part of another register.
    other: &'static [u8],
}

const WIDTHS: [Width; 3] = [
    Width {
        name: "8 bits",
        near: &[0x40, 0x0f, 0xb6, 0xc7],
        far: &[0x0f, 0xb6, 0x02],
        guard: &[0x90, 0x90, 0x3c, 0x03], // cmp al,0x3
        signed: Some(&[0x40, 0x0f, 0xbe, 0xc7]),
        other: &[0x0f, 0xb6, 0xc1], // movzx eax,cl
    },
    Width {
        name: "16 bits",
        near: &[0x0f, 0xb7, 0xc7],
        far: &[0x0f, 0xb7, 0x02],
        guard: &[0x66, 0x83, 0xf8, 0x03], // cmp ax,0x3
        signed: Some(&[0x0f, 0xbf, 0xc7]),
        other: &[0x0f, 0xb7, 0xc1], // movzx eax,cx
    },
    Width {
        name: "32 bits",
        near: &[0x89, 0xf8],
        far: &[0x8b, 0x02],
        guard: &[0x90, 0x83, 0xf8, 0x03], // cmp eax,0x3
        signed: None,
        other: &[0x89, 0xc8], // mov eax,ecx
    },
];

/// Every other bit of the index is clear on both paths, so the values the
/// guard lets through are the rows. Nothing is taken for granted.
#[test]
fn a_guard_on_part_of_a_widened_index_bounds_a_table_of_addresses() -> anyhow::Result<()> {
    for width in &WIDTHS {
        let parts = [(NEAR, width.near), (FAR, width.far), (GUARD, width.guard)];
        with(&ROOM, &parts, |form| is_a_switch(width.name, form, &[]))?;
    }
    // The other encoding of `mov eax, edi`.
    let [_, _, width] = &WIDTHS;
    let parts: [(u64, &[u8]); 3] = [
        (NEAR, &[0x8b, 0xc7]),
        (FAR, width.far),
        (GUARD, width.guard),
    ];
    with(&ROOM, &parts, |form| is_a_switch("32 bits, 8b", form, &[]))
}

/// A plan of 0.2.6 has read the same table and goes on to print the jump as it
/// is.
#[test]
fn the_switch_over_these_addresses_begins_with_the_outputs_of_0_2_7() -> anyhow::Result<()> {
    let [width, ..] = &WIDTHS;
    let parts = [(NEAR, width.near), (FAR, width.far), (GUARD, width.guard)];
    with(&ROOM, &parts, |form| {
        let rodata: Vec<u8> = form
            .cases
            .iter()
            .flat_map(|row| row.to_le_bytes())
            .collect();
        let bytes = build_elf_of(form.code, &[(TEXT, form.size)], &rodata);
        let read = |profile| analyzed(&bytes, form.jump, profile, "older-outputs");
        let (older, table) = read(AnalysisProfile::PreOutputs027)?;
        let (newer, _) = read(AnalysisProfile::Current)?;
        let table = table.expect("the table of 0.2.6");
        assert_eq!(targets(&table), form.cases);
        assert_eq!(table.default_address, Some(0x40_102b));
        let under = |graph: &FunctionGraph, step| {
            pipeline::run(graph, &pipeline::Context::for_profile(step)).decompilation
        };
        for graph in [&older, &newer] {
            let before = under(graph, profile::before_outputs_027());
            assert_eq!(before.status, DecompilationStatus::Partial);
            assert!(before.text().contains("__jump_indirect("));
            let from = under(graph, profile::current());
            assert_eq!(from.status, DecompilationStatus::Complete);
            assert!(from.text().contains("switch ("), "{}", from.text());
        }
        Ok(())
    })
}

/// Each form differs in one instruction from an accepted one above. The
/// index can then be another number than the one that was compared.
#[test]
fn an_index_that_can_exceed_its_compared_part_has_no_table() -> anyhow::Result<()> {
    for width in &WIDTHS {
        let parts = [(NEAR, width.near), (FAR, width.far), (GUARD, width.guard)];
        let mut code = ROOM.code.to_vec();
        for (at, bytes) in parts {
            code = patched(
                &Form {
                    code: &code,
                    ..ROOM
                },
                at,
                bytes,
            );
        }
        let form = Form {
            code: &code,
            ..ROOM
        };
        // Behind `movzx`, `mov ah, ch` sets bits a byte's guard does not see;
        // the wider guards would, but no reader follows such a write.
        let second_byte = [width.near, &[0x88, 0xec]].concat();
        let mut wrong: Vec<(&str, u64, &[u8])> = vec![
            ("mov rax, rdi on one path", NEAR, &[0x48, 0x89, 0xf8]),
            ("mov rax, rdi on one path, 8b", NEAR, &[0x48, 0x8b, 0xc7]),
            ("mov rax, [rdx] on the other", FAR, &[0x48, 0x8b, 0x02]),
            ("mov ah, ch", NEAR, &second_byte),
            ("cmp ah, 3", GUARD, &[0x90, 0x80, 0xfc, 0x03]),
            ("mov al, cl behind the guard", BEHIND, &[0x88, 0xc8]),
            ("mov al, cl behind the guard, 8a", BEHIND, &[0x8a, 0xc1]),
            ("mov al, ch behind the guard", BEHIND, &[0x88, 0xe8]),
            ("add eax, 1 behind the guard", BEHIND, &[0x83, 0xc0, 0x01]),
            ("another register behind the guard", BEHIND, width.other),
            ("mov eax, ecx behind the guard, 8b", BEHIND, &[0x8b, 0xc1]),
            (
                "movzx eax, ch behind the guard",
                BEHIND,
                &[0x0f, 0xb6, 0xc5],
            ),
        ];
        wrong.extend(width.signed.map(|signed| ("sign extension", NEAR, signed)));
        // The guard sees the whole of a sign-extended dword only from 32 bits on.
        if width.signed.is_some() {
            wrong.push(("movsxd rax, edi", NEAR, &[0x48, 0x63, 0xc7]));
        }
        for (name, at, bytes) in wrong {
            let name = format!("{}, {name}", width.name);
            // The slot holds the accepted instruction: clear it first.
            let clear = vec![0x90; if at == GUARD { 4 } else { 8 }];
            let mut code = form.code.to_vec();
            if code[(at - TEXT) as usize] != 0x90 {
                code = patched(&form, at, &clear);
            }
            with(
                &Form {
                    code: &code,
                    ..form
                },
                &[(at, bytes)],
                |form| is_no_table(&name, form),
            )?;
        }
    }
    Ok(())
}
