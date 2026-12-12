//! Function sources and transfer attributions of PE x86-64 code, against a
//! hand-assembled image.
//!
//! Every expected address below is computed from the instruction encodings
//! written in this file (Intel SDM) and the table layout of
//! `common::corpus::pe`, never from discovery's own output.

mod common;

use anyhow::Result;
use common::{Scratch, corpus};
use serde_json::json;
use zword::analysis::{Limits, analyze_function};
use zword::discovery::{self, CandidateEvidence, DiscoveryLimits};
use zword::function_index::NameQuery;
use zword::image::Image;
use zword::onecall::{self, Detail, Session, Subject, Tool};
use zword::pe_metadata::PeImportTable;

const BASE: u64 = 0x1_4000_0000;
/// `.rdata` is at file offset 0x600 and RVA 0x2000.
const RDATA_FILE: usize = 0x600;
/// The import address table row of `ExitProcess` (`.rdata+0xd8`).
const IAT_SLOT: u64 = BASE + 0x20d8;
/// The delay-load address table row (`.rdata+0x270`) and its descriptor.
const DELAY_SLOT: u64 = BASE + 0x2270;
const DELAY_DESCRIPTOR: u64 = BASE + 0x2200;
/// The slot `GuardCFDispatchFunctionPointer` names in this image.
const GUARD_SLOT: u64 = BASE + 0x2380;

fn rel32(from_next: u64, to: u64) -> [u8; 4] {
    (to.wrapping_sub(from_next) as u32).to_le_bytes()
}

fn put(code: &mut [u8], offset: usize, bytes: &[u8]) {
    code[offset..offset + bytes.len()].copy_from_slice(bytes);
}

/// `.text` at RVA 0x1000. The exception directory row of the builder
/// covers 0x1000..0x100b.
fn code() -> Vec<u8> {
    let mut code = vec![0xcc_u8; 0x200];
    let at = |offset: u64| BASE + 0x1000 + offset;
    // 0x1000: xor eax,eax; jmp 0x1040 (a tail jump out of the row's range).
    put(&mut code, 0x00, &[0x31, 0xc0, 0xe9]);
    put(&mut code, 0x03, &rel32(at(0x07), at(0x40)));
    // 0x100c: ret (the builder's second export).
    code[0x0c] = 0xc3;
    // 0x1040: mov eax,42; ret.
    put(&mut code, 0x40, &[0xb8, 0x2a, 0, 0, 0, 0xc3]);
    // 0x104a after that RET and four INT3: xchg ax,ax aligning two jump
    // table rows (RVAs 0x220de) to 0x104c, as MSVC lays out a table in code.
    // Two bytes before a 4-byte boundary, it is not a hot-patch entry.
    put(
        &mut code,
        0x4a,
        &[0x66, 0x90, 0xde, 0x20, 0x02, 0x00, 0xde, 0x20, 0x02, 0x00],
    );
    // 0x1062 after padding: jmp qword ptr [rip+disp32] through the IAT row.
    put(&mut code, 0x62, &[0xff, 0x25]);
    put(&mut code, 0x64, &rel32(at(0x68), IAT_SLOT));
    // 0x1083 after padding, unaligned: lea rcx,[rdx+10h]; jmp 0x1040 (an
    // unwind funclet).
    put(&mut code, 0x83, &[0x48, 0x8d, 0x8a, 0x10, 0, 0, 0, 0xe9]);
    put(&mut code, 0x8b, &rel32(at(0x8f), at(0x40)));
    // 0x10a4 after padding: xchg ax,ax; mov eax,1; ret (a hot-patchable leaf).
    put(&mut code, 0xa4, &[0x66, 0x90, 0xb8, 1, 0, 0, 0, 0xc3]);
    // 0x10b4 after padding: xchg ax,ax; ret is alignment filler.
    put(&mut code, 0xb4, &[0x66, 0x90, 0xc3]);
    // 0x10c4 after padding: xchg ax,ax; nop; ret is alignment, not an entry.
    put(&mut code, 0xc4, &[0x66, 0x90, 0x90, 0xc3]);
    // 0x10e0: the delay-load thunk: lea rax,[DELAY_SLOT]; jmp 0x1100.
    put(&mut code, 0xe0, &[0x48, 0x8d, 0x05]);
    put(&mut code, 0xe3, &rel32(at(0xe7), DELAY_SLOT));
    code[0xe7] = 0xe9;
    put(&mut code, 0xe8, &rel32(at(0xec), at(0x100)));
    // 0x1100: the tail merge.
    put(&mut code, 0x100, &[0x48, 0x89, 0x4c, 0x24, 0x08]); // mov [rsp+8],rcx
    put(&mut code, 0x105, &[0x48, 0x8b, 0xd0]); // mov rdx,rax
    put(&mut code, 0x108, &[0x48, 0x8d, 0x0d]); // lea rcx,[descriptor]
    put(&mut code, 0x10b, &rel32(at(0x10f), DELAY_DESCRIPTOR));
    code[0x10f] = 0xe8; // call 0x1140
    put(&mut code, 0x110, &rel32(at(0x114), at(0x140)));
    put(&mut code, 0x114, &[0x48, 0x8b, 0x4c, 0x24, 0x08]); // mov rcx,[rsp+8]
    put(&mut code, 0x119, &[0xff, 0xe0]); // jmp rax
    // 0x1140: the helper: mov rax,[rdx]; ret.
    put(&mut code, 0x140, &[0x48, 0x8b, 0x02, 0xc3]);
    // 0x1160: mov rax,[rcx]; jmp qword ptr [GUARD_SLOT].
    put(&mut code, 0x160, &[0x48, 0x8b, 0x01, 0xff, 0x25]);
    put(&mut code, 0x165, &rel32(at(0x169), GUARD_SLOT));
    code
}

fn image(scratch: &Scratch) -> Result<Image> {
    let mut layout = corpus::pe(true, 0x8664, &code());
    // A load configuration at .rdata+0x300 (RVA 0x2300) whose size covers
    // GuardCFDispatchFunctionPointer at offset 120.
    let config = RDATA_FILE + 0x300;
    corpus::le32(&mut layout.bytes, config, 0x100);
    corpus::le64(&mut layout.bytes, config + 120, GUARD_SLOT);
    corpus::le32(&mut layout.bytes, layout.directories + 10 * 8, 0x2300);
    corpus::le32(&mut layout.bytes, layout.directories + 10 * 8 + 4, 0x100);
    let path = scratch.file("sources.dll", &layout.bytes);
    Ok(Image::open(&path)?)
}

#[test]
fn pe_tail_jumps_thunks_funclets_and_hotpatch_leaves_are_function_sources() -> Result<()> {
    let scratch = Scratch::new("discovery-sources");
    let found = discovery::discover(&image(&scratch)?, DiscoveryLimits::default());
    let evidence = |address: u64| {
        found
            .candidates
            .iter()
            .find(|candidate| candidate.address == address)
            .map(|candidate| candidate.evidence.clone())
    };
    assert_eq!(
        evidence(BASE + 0x1040),
        Some(vec![CandidateEvidence::TailJump {
            source: BASE + 0x1002
        }])
    );
    assert_eq!(
        evidence(BASE + 0x1062),
        Some(vec![CandidateEvidence::PeImportThunk { slot: IAT_SLOT }])
    );
    assert_eq!(
        evidence(BASE + 0x1083),
        Some(vec![CandidateEvidence::PaddingAlignedStart])
    );
    assert_eq!(
        evidence(BASE + 0x10a4),
        Some(vec![CandidateEvidence::PaddingAlignedStart])
    );
    for address in [BASE + 0x10b4, BASE + 0x10b5, BASE + 0x10b6] {
        assert_eq!(
            evidence(address),
            None,
            "return-only filler at {address:#x}"
        );
    }
    assert_eq!(
        evidence(BASE + 0x10c4),
        None,
        "alignment NOPs open no entry"
    );
    for address in [BASE + 0x10c5, BASE + 0x10c6] {
        assert_eq!(evidence(address), None);
    }
    // 0x1040 is decoded from the entry before the gap scan, so the padding
    // after its RET follows the end of a function; the two-byte NOP there
    // aligns table rows and opens no entry.
    for address in [BASE + 0x104a, BASE + 0x104b, BASE + 0x104c] {
        assert_eq!(evidence(address), None, "{address:#x}");
    }
    Ok(())
}

#[test]
fn pe_delay_load_and_guard_dispatch_jumps_are_attributed_to_their_slots() -> Result<()> {
    let scratch = Scratch::new("discovery-transfers");
    let image = image(&scratch)?;
    let limits = Limits {
        max_instructions: 256,
        max_blocks: 64,
    };
    let transfer = |entry: u64, jump: u64| -> Result<_> {
        let graph = analyze_function(&image, entry, limits)?;
        Ok(graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == jump)
            .and_then(|record| record.pe_import.clone()))
    };
    let delay = transfer(BASE + 0x10e0, BASE + 0x1119)?.expect("the jmp rax is attributed");
    assert_eq!(delay.use_site.slot_address, DELAY_SLOT);
    assert_eq!(delay.use_site.load_address, BASE + 0x10e0);
    assert_eq!(delay.use_site.setup_address, Some(BASE + 0x110f));
    assert_eq!(delay.target.table, PeImportTable::DelayLoad);
    assert_eq!(
        delay.target.name.as_ref().map(|name| name.text.as_str()),
        Some("ExitProcess")
    );
    // The tail merge alone does not know which row RAX holds.
    assert!(transfer(BASE + 0x1100, BASE + 0x1119)?.is_none());

    let guard = transfer(BASE + 0x1160, BASE + 0x1163)?.expect("the guard jump is attributed");
    assert_eq!(guard.target.slot_address, GUARD_SLOT);
    assert_eq!(
        guard.target.name.as_ref().map(|name| name.text.as_str()),
        Some("_guard_dispatch_icall")
    );
    // The name's offset is the load configuration field's: 0x900 + 120.
    assert_eq!(
        guard.target.name.as_ref().map(|name| name.file_offset),
        Some((RDATA_FILE + 0x300 + 120) as u64)
    );
    Ok(())
}

#[test]
fn one_call_delay_load_marks_the_observed_slot_even_with_duplicate_import_names() -> Result<()> {
    // Both tables have "kernel32.dll!ExitProcess". The exported entry jumps
    // through the delay slot, while the second function jumps through the
    // ordinary slot. Names alone cannot distinguish them.
    let mut code = [0xcc; 0x200];
    let entry = BASE + 0x1000;
    let ordinary = BASE + 0x100c;
    put(&mut code, 0x00, &[0xff, 0x25]);
    put(&mut code, 0x02, &rel32(entry + 6, DELAY_SLOT));
    put(&mut code, 0x0c, &[0xff, 0x25]);
    put(&mut code, 0x0e, &rel32(ordinary + 6, IAT_SLOT));

    let fixture = corpus::pe(true, 0x8664, &code);
    let scratch = Scratch::new("one-call-delay-load");
    let path = scratch.file("delay.dll", &fixture.bytes);
    let session = |bad_layout: bool| {
        let mut bytes = fixture.bytes.clone();
        if bad_layout {
            // An out-of-image delay directory is incomplete. Preserve the
            // jump bytes to prove that instruction evidence is insufficient.
            corpus::le32(&mut bytes, fixture.directories + 13 * 8, 0x4000);
        }
        let input = if bad_layout {
            scratch.file("unreadable-delay.dll", &bytes)
        } else {
            path.clone()
        };
        zword::store::snapshot_input(&input, &scratch.0, bytes.len() as u64)
    };
    let snapshot = session(false)?;
    let open = || {
        let image = zword::lookup::open_image(&snapshot.path, |path| {
            zword::native_view::ImageSource::resolve_in_store(&scratch.0, path)
        })?;
        Ok((snapshot.path.clone(), image))
    };
    let one = Session::new(&scratch.0, &snapshot.binary_id, &open);
    let query = |text: &str| NameQuery {
        text: text.to_owned(),
        ..Default::default()
    };
    let find = onecall::find_function(&one, &query("ExitProcess"), 0, 16)?;
    let rows = find["matches"].as_array().expect("import rows");
    let row_at = |address| {
        let address = onecall::hex(address);
        rows.iter()
            .find(|row| row["address"] == address && row["kind"] == "import")
            .expect("one slot per table")
    };
    let delayed = row_at(DELAY_SLOT);
    let normal = row_at(IAT_SLOT);
    assert_eq!(delayed["library"], normal["library"]);
    assert_eq!(delayed["name"], normal["name"]);
    assert_eq!(delayed["delay_load"], true);
    assert_eq!(
        delayed["delay_load_evidence"]["descriptor_file_offset"],
        0x800
    );
    assert_eq!(delayed["delay_load_evidence"]["iat_file_offset"], 0x870);
    assert!(normal.get("delay_load").is_none(), "{normal}");

    let result = onecall::find_function(&one, &query("entry"), 0, 8)?;
    let exported = &result["matches"][0];
    let jump = "jumps_through_delay_load_slot";
    assert_eq!(exported["named_by"][0], "pe_export");
    assert_eq!(exported[jump]["slot"], onecall::hex(DELAY_SLOT));
    assert_eq!(exported[jump]["import"], "ExitProcess");
    assert_eq!(
        exported["delay_load_evidence"]["jump"],
        json!({"address": onecall::hex(entry), "file_offset": 0x400, "bytes": "ff256a120000"}),
    );

    let brief = |tool, answer| onecall::shaped(tool, Detail::Brief, answer, false);
    let result = brief(Tool::FindFunction, result);
    assert_eq!(result["matches"][0][jump]["slot"], onecall::hex(DELAY_SLOT));
    let interior = brief(Tool::FunctionAt, onecall::function_at(&one, entry + 1)?);
    assert_eq!(interior["match"], "body", "{interior}");
    assert_eq!(interior["function"][jump]["slot"], onecall::hex(DELAY_SLOT));
    let incoming = brief(Tool::FunctionAt, onecall::function_at(&one, ordinary)?);
    assert!(incoming["function"].get(jump).is_none(), "{incoming}");

    let graph = |address| {
        onecall::call_graph(&one, &Subject::Address(address), true, 0, 16)
            .map(|answer| brief(Tool::Callees, answer))
    };
    let delayed = graph(entry)?;
    assert_eq!(delayed["total"], 1, "{delayed}");
    assert_eq!(
        delayed["subject"]["function"][jump]["slot"],
        onecall::hex(DELAY_SLOT)
    );
    let edge = &delayed["callees"][0];
    assert_eq!(edge["delay_load"], true, "{delayed}");
    assert_eq!(edge["slot_address"], onecall::hex(DELAY_SLOT));
    assert_eq!(edge["via"], "jump_through_slot");
    assert_eq!(edge["call_sites"], json!([onecall::hex(entry)]));

    let ordinary = graph(ordinary)?;
    assert_eq!(ordinary["total"], 1, "{ordinary}");
    assert_eq!(
        ordinary["callees"][0]["slot_address"],
        onecall::hex(IAT_SLOT)
    );
    assert!(
        ordinary["callees"][0].get("delay_load").is_none(),
        "{ordinary}"
    );

    let incomplete = session(true)?;
    let open = || {
        let image = zword::lookup::open_image(&incomplete.path, |path| {
            zword::native_view::ImageSource::resolve_in_store(&scratch.0, path)
        })?;
        Ok((incomplete.path.clone(), image))
    };
    let one = Session::new(&scratch.0, &incomplete.binary_id, &open);
    let incomplete = brief(
        Tool::FindFunction,
        onecall::find_function(&one, &query("entry"), 0, 8)?,
    );
    assert!(incomplete["matches"][0].get(jump).is_none(), "{incomplete}");
    assert_eq!(
        incomplete["matches"][0]["delay_load_status"], "unverified",
        "{incomplete}"
    );
    Ok(())
}

#[test]
fn mingw_nop_padded_iat_stubs_and_rdata_switch_tables_are_discovered() -> Result<()> {
    let scratch = Scratch::new("mingw-iat-and-switch");
    // Build a PE x64 image with NOP padding (MinGW style, zero 0xcc padding):
    // - 0x1000: guarded signed 32-bit .rdata switch table (3 cases at 0x1040, 0x1050, 0x1060)
    // - 0x1080: guarded 64-bit absolute .rdata switch table (3 cases at 0x10b0, 0x10c0, 0x10d0)
    // - 0x1100 & 0x1108: two callerless MinGW 8-byte NOP-padded IAT stubs (`ff 25 <disp32> 90 90`)
    let mut code = vec![0x90_u8; 0x200];
    let at = |offset: u64| BASE + 0x1000 + offset;
    let rel_table = BASE + 0x2300;
    let abs_table = BASE + 0x2320;

    // 0x1000: cmp al, 2 (3c 02); ja 0x1070 (77 6c -> 0x1070);
    //         lea rdx, [rip + rel_table] (48 8d 15 disp32);
    //         movzx eax, al (0f b6 c0);
    //         movsxd rax, dword ptr [rdx + rax*4] (48 63 04 82);
    //         add rax, rdx (48 01 d0);
    //         jmp rax (ff e0)
    put(&mut code, 0x00, &[0x3c, 0x02, 0x77, 0x6c]);
    put(&mut code, 0x04, &[0x48, 0x8d, 0x15]);
    put(&mut code, 0x07, &rel32(at(0x0b), rel_table));
    put(
        &mut code,
        0x0b,
        &[
            0x0f, 0xb6, 0xc0, 0x48, 0x63, 0x04, 0x82, 0x48, 0x01, 0xd0, 0xff, 0xe0,
        ],
    );
    // Cases 0, 1, 2 and default for switch 1 (calling 0x1080 in case 0 so both switches run):
    put(&mut code, 0x40, &[0xe8]);
    put(&mut code, 0x41, &rel32(at(0x45), at(0x80)));
    code[0x45] = 0xc3;
    put(&mut code, 0x50, &[0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3]);
    put(&mut code, 0x60, &[0xb8, 0x03, 0x00, 0x00, 0x00, 0xc3]);
    put(&mut code, 0x70, &[0x31, 0xc0, 0xc3]);

    // 0x1080: cmp al, 2 (3c 02); ja 0x10e0 (77 5c);
    //         lea rdx, [rip + abs_table] (48 8d 15 disp32);
    //         movzx eax, al (0f b6 c0);
    //         jmp qword ptr [rdx + rax*8] (ff 24 c2)
    put(&mut code, 0x80, &[0x3c, 0x02, 0x77, 0x5c]);
    put(&mut code, 0x84, &[0x48, 0x8d, 0x15]);
    put(&mut code, 0x87, &rel32(at(0x8b), abs_table));
    put(&mut code, 0x8b, &[0x0f, 0xb6, 0xc0, 0xff, 0x24, 0xc2]);
    put(&mut code, 0xb0, &[0xb8, 0x11, 0x00, 0x00, 0x00, 0xc3]);
    put(&mut code, 0xc0, &[0xb8, 0x22, 0x00, 0x00, 0x00, 0xc3]);
    put(&mut code, 0xd0, &[0xb8, 0x33, 0x00, 0x00, 0x00, 0xc3]);
    put(&mut code, 0xe0, &[0x31, 0xc0, 0xc3]);

    // Two callerless 8-byte MinGW NOP-padded IAT stubs at 0x1100 and 0x1108:
    put(&mut code, 0x100, &[0xff, 0x25]);
    put(&mut code, 0x102, &rel32(at(0x106), IAT_SLOT));
    put(&mut code, 0x108, &[0xff, 0x25]);
    put(&mut code, 0x10a, &rel32(at(0x10e), IAT_SLOT));

    let mut layout = corpus::pe(true, 0x8664, &code);
    // Write signed 32-bit relative offsets at .rdata+0x300 (VA rel_table).
    for (i, case_va) in [at(0x40), at(0x50), at(0x60)].into_iter().enumerate() {
        let delta = (case_va as i64 - rel_table as i64) as i32;
        corpus::le32(&mut layout.bytes, RDATA_FILE + 0x300 + i * 4, delta as u32);
    }
    // Write 64-bit absolute pointers at .rdata+0x320 (VA abs_table).
    for (i, case_va) in [at(0xb0), at(0xc0), at(0xd0)].into_iter().enumerate() {
        corpus::le64(&mut layout.bytes, RDATA_FILE + 0x320 + i * 8, case_va);
    }

    let path = scratch.file("mingw_pe.dll", &layout.bytes);
    let img = Image::open(&path)?;

    // 1. Discovery finds BOTH callerless NOP-padded 8-byte MinGW IAT stubs.
    let found = discovery::discover(&img, DiscoveryLimits::default());
    let has_iat_thunk = |addr: u64| {
        found.candidates.iter().any(|c| {
            c.address == addr
                && c.evidence
                    .contains(&CandidateEvidence::PeImportThunk { slot: IAT_SLOT })
        })
    };
    assert!(
        has_iat_thunk(at(0x100)),
        "first MinGW NOP-padded IAT stub missing"
    );
    assert!(
        has_iat_thunk(at(0x108)),
        "second MinGW NOP-padded IAT stub missing"
    );

    // 2. Discovery explores all switch cases of BOTH .rdata jump tables (not left unexplored).
    let in_unexplored = |addr: u64| {
        found
            .unexplored_ranges
            .iter()
            .any(|r| r.start <= addr && addr < r.end)
    };
    for case_va in [at(0x40), at(0x50), at(0x60), at(0xb0), at(0xc0), at(0xd0)] {
        assert!(
            !in_unexplored(case_va),
            "switch case 0x{case_va:x} should be explored by PE .rdata switch discovery"
        );
    }

    // 3. Full function analysis recovers the 64-bit absolute .rdata jump table cleanly.
    let abs_graph = analyze_function(
        &img,
        at(0x80),
        Limits {
            max_instructions: 256,
            max_blocks: 64,
        },
    )?;
    let block_starts: Vec<u64> = abs_graph.blocks.iter().map(|b| b.start).collect();
    for case_va in [at(0xb0), at(0xc0), at(0xd0)] {
        assert!(
            block_starts.contains(&case_va),
            "64-bit absolute PE jump table missing case 0x{case_va:x}: {block_starts:?}"
        );
    }
    Ok(())
}
