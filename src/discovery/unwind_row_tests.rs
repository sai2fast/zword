//! A prologue pattern inside an x86-64 ELF unwind row that starts elsewhere
//! is not a function start under `DiscoveryPolicy::elf_unwind_row_interiors`,
//! a policy no sweep plan sets yet.
//!
//! The image is built here from the published layouts (ELF gABI, LSB
//! "Exception Frames"):
//!
//! | address  | code                                                        |
//! |----------|-------------------------------------------------------------|
//! | 0x401000 | `dispatch` (symbol, FDE 0x401000..0x401040): `endbr64;`     |
//! |          | `jmp rax`, then three labels only that jump reaches         |
//! | 0x401010 | label: `endbr64; mov eax, 1; ret`                           |
//! | 0x401020 | label and symbol `inner`: `endbr64; ret`                    |
//! | 0x401030 | label `caller` calls: `endbr64; ret`                        |
//! | 0x401040 | `caller` (symbol, FDE 0x401040..0x401046): `call 0x401030;` |
//! |          | `ret`                                                       |
//! | 0x401060 | no symbol, no FDE: `endbr64; ret`                           |
//! | 0x401100 | `.plt` (one FDE over 0x401100..0x401130): the lazy-binding  |
//! |          | header, then two trampolines `endbr64; push n; jmp header`  |

use super::*;

pub(crate) const TEXT: u64 = 0x40_1000;
const TEXT_OFFSET: usize = 0x1000;
const DATA: u64 = 0x40_2000;
const DATA_OFFSET: usize = 0x2000;
const EH_FRAME: u64 = DATA + 0x100;

/// One unwind row: `[begin, end)` and the FDE's call frame instructions.
pub(crate) type Row<'a> = (u64, u64, &'a [u8]);

/// An x86-64 ELF executable with `code` at [`TEXT`], one FDE per row under
/// a "zR" CIE whose entry state is `DW_CFA_def_cfa rsp+8; DW_CFA_offset rip
/// at cfa-8`, a `.eh_frame_hdr` index of the rows, global function symbols
/// `(name, address, size)`, and a `.plt` section header over `plt` when
/// given. The entry point is the start of the code.
pub(crate) fn elf_with_rows(
    code: &[u8],
    rows: &[Row<'_>],
    symbols: &[(&str, u64, u64)],
    plt: Option<std::ops::Range<u64>>,
) -> Vec<u8> {
    assert!(code.len() <= 0x800 && rows.len() <= 24);
    let mut frames: Vec<u8> = Vec::new();
    let entry = |frames: &mut Vec<u8>, mut body: Vec<u8>| {
        while !(body.len() + 4).is_multiple_of(8) {
            body.push(0); // DW_CFA_nop
        }
        frames.extend((body.len() as u32).to_le_bytes());
        frames.extend(body);
    };
    let mut cie = vec![0, 0, 0, 0, 1];
    cie.extend_from_slice(b"zR\0");
    cie.extend([1, 0x78, 16, 1, 0x1b, 0x0c, 7, 8, 0x90, 1]);
    entry(&mut frames, cie);
    let mut index = Vec::new();
    for &(begin, end, rules) in rows {
        let at = EH_FRAME + frames.len() as u64;
        let mut body = ((at + 4 - EH_FRAME) as u32).to_le_bytes().to_vec();
        body.extend(((begin as i64 - (at + 8) as i64) as i32).to_le_bytes());
        body.extend(((end - begin) as u32).to_le_bytes());
        body.push(0);
        body.extend_from_slice(rules);
        entry(&mut frames, body);
        index.push((begin, at));
    }
    frames.extend([0, 0, 0, 0]);
    assert!(frames.len() <= 0x300);
    // .eh_frame_hdr: version 1, eh_frame_ptr pcrel sdata4, count udata4,
    // table datarel sdata4.
    let mut header = vec![1, 0x1b, 0x03, 0x3b];
    header.extend(((EH_FRAME as i64 - (DATA + 4) as i64) as i32).to_le_bytes());
    header.extend((index.len() as u32).to_le_bytes());
    for (begin, fde) in &index {
        header.extend(((*begin as i64 - DATA as i64) as i32).to_le_bytes());
        header.extend(((*fde as i64 - DATA as i64) as i32).to_le_bytes());
    }

    let mut b = vec![0_u8; 0x2c00];
    let put =
        |b: &mut Vec<u8>, at: usize, bytes: &[u8]| b[at..at + bytes.len()].copy_from_slice(bytes);
    let le16 = |b: &mut Vec<u8>, at: usize, value: u16| put(b, at, &value.to_le_bytes());
    let le32 = |b: &mut Vec<u8>, at: usize, value: u32| put(b, at, &value.to_le_bytes());
    let le64 = |b: &mut Vec<u8>, at: usize, value: u64| put(b, at, &value.to_le_bytes());
    put(&mut b, 0, b"\x7fELF\x02\x01\x01");
    le16(&mut b, 16, 2); // ET_EXEC
    le16(&mut b, 18, 62); // EM_X86_64
    le32(&mut b, 20, 1);
    le64(&mut b, 24, TEXT);
    le64(&mut b, 32, 0x40); // e_phoff
    le64(&mut b, 40, 0x2800); // e_shoff
    le16(&mut b, 52, 64);
    le16(&mut b, 54, 56);
    le16(&mut b, 56, 3);
    le16(&mut b, 58, 64);
    le16(&mut b, 60, 8);
    le16(&mut b, 62, 7);
    // PT_LOAD R+X over the headers and the code, PT_LOAD R over the unwind
    // data, PT_GNU_EH_FRAME over the index.
    for (at, (kind, flags, offset, address, size)) in [
        (
            1_u32,
            5_u32,
            0_u64,
            0x40_0000_u64,
            (TEXT_OFFSET + code.len()) as u64,
        ),
        (1, 4, DATA_OFFSET as u64, DATA, 0x400),
        (
            0x6474_e550,
            4,
            DATA_OFFSET as u64,
            DATA,
            header.len() as u64,
        ),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, row)| (0x40 + index * 56, row))
    {
        le32(&mut b, at, kind);
        le32(&mut b, at + 4, flags);
        le64(&mut b, at + 8, offset);
        le64(&mut b, at + 16, address);
        le64(&mut b, at + 24, address);
        le64(&mut b, at + 32, size);
        le64(&mut b, at + 40, size);
        le64(&mut b, at + 48, if kind == 1 { 0x1000 } else { 4 });
    }
    put(&mut b, TEXT_OFFSET, code);
    put(&mut b, DATA_OFFSET, &header);
    put(&mut b, DATA_OFFSET + 0x100, &frames);
    let mut strtab = vec![0_u8];
    let mut symtab = vec![0_u8; 24];
    for &(name, address, size) in symbols {
        let mut symbol = [0_u8; 24];
        symbol[..4].copy_from_slice(&(strtab.len() as u32).to_le_bytes());
        symbol[4] = 0x12; // STB_GLOBAL, STT_FUNC
        symbol[6..8].copy_from_slice(&1_u16.to_le_bytes());
        symbol[8..16].copy_from_slice(&address.to_le_bytes());
        symbol[16..24].copy_from_slice(&size.to_le_bytes());
        symtab.extend(symbol);
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
    }
    assert!(symtab.len() <= 0x200 && strtab.len() <= 0x100);
    put(&mut b, 0x2400, &symtab);
    put(&mut b, 0x2600, &strtab);
    let names = [
        "",
        ".text",
        ".eh_frame_hdr",
        ".eh_frame",
        ".plt",
        ".symtab",
        ".strtab",
        ".shstrtab",
    ];
    let mut shstrtab = Vec::new();
    let mut offsets = Vec::new();
    for name in names {
        offsets.push(shstrtab.len() as u32);
        shstrtab.extend_from_slice(name.as_bytes());
        shstrtab.push(0);
    }
    put(&mut b, 0x2700, &shstrtab);
    // Without a PLT the fifth header is a second, empty note of nothing:
    // SHT_NULL.
    let (plt_type, plt_address, plt_size) = match &plt {
        Some(range) => (1, range.start, range.end - range.start),
        None => (0, 0, 0),
    };
    // sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info,
    // sh_entsize.
    let sections: [(u32, u64, u64, u64, u64, u32, u32, u64); 8] = [
        (0, 0, 0, 0, 0, 0, 0, 0),
        (1, 6, TEXT, TEXT_OFFSET as u64, code.len() as u64, 0, 0, 0),
        (1, 2, DATA, DATA_OFFSET as u64, header.len() as u64, 0, 0, 0),
        (
            1,
            2,
            EH_FRAME,
            DATA_OFFSET as u64 + 0x100,
            frames.len() as u64,
            0,
            0,
            0,
        ),
        (
            plt_type,
            if plt.is_some() { 6 } else { 0 },
            plt_address,
            plt_address.wrapping_sub(TEXT) + TEXT_OFFSET as u64,
            plt_size,
            0,
            0,
            16,
        ),
        (2, 0, 0, 0x2400, symtab.len() as u64, 6, 1, 24),
        (3, 0, 0, 0x2600, strtab.len() as u64, 0, 0, 0),
        (3, 0, 0, 0x2700, shstrtab.len() as u64, 0, 0, 0),
    ];
    for (index, (kind, flags, address, offset, size, link, info, entry)) in
        sections.into_iter().enumerate()
    {
        let at = 0x2800 + index * 64;
        le32(&mut b, at, offsets[index]);
        le32(&mut b, at + 4, kind);
        le64(&mut b, at + 8, flags);
        le64(&mut b, at + 16, address);
        le64(&mut b, at + 24, if kind == 0 { 0 } else { offset });
        le64(&mut b, at + 32, size);
        le32(&mut b, at + 40, link);
        le32(&mut b, at + 44, info);
        le64(&mut b, at + 48, 1);
        le64(&mut b, at + 56, entry);
    }
    b.truncate(0x2800 + 8 * 64);
    b
}

const DISPATCH: u64 = TEXT;
pub(crate) const LABEL: u64 = TEXT + 0x10;
const INNER: u64 = TEXT + 0x20;
const CALLED: u64 = TEXT + 0x30;
const CALLER: u64 = TEXT + 0x40;
const LOOSE: u64 = TEXT + 0x60;
const PLT: u64 = TEXT + 0x100;

fn code(labels_in_plt: bool) -> Vec<u8> {
    let mut code = vec![0xcc_u8; 0x130];
    let mut put = |at: u64, bytes: &[u8]| {
        let at = (at - TEXT) as usize;
        code[at..at + bytes.len()].copy_from_slice(bytes);
    };
    const ENDBR: [u8; 4] = [0xf3, 0x0f, 0x1e, 0xfa];
    put(DISPATCH, &[0xf3, 0x0f, 0x1e, 0xfa, 0xff, 0xe0]);
    put(LABEL, &[0xf3, 0x0f, 0x1e, 0xfa, 0xb8, 1, 0, 0, 0, 0xc3]);
    for at in [INNER, CALLED, LOOSE] {
        put(at, &ENDBR);
        put(at + 4, &[0xc3]);
    }
    // call 0x401030; ret
    put(CALLER, &[0xe8, 0xeb, 0xff, 0xff, 0xff, 0xc3]);
    if labels_in_plt {
        // push [rip+0x2f02]; jmp [rip+0x2f04]; nop dword [rax]
        put(
            PLT,
            &[
                0xff, 0x35, 0x02, 0x2f, 0, 0, 0xff, 0x25, 0x04, 0x2f, 0, 0, 0x0f, 0x1f, 0x40, 0,
            ],
        );
        for (index, at) in [PLT + 0x10, PLT + 0x20].into_iter().enumerate() {
            let back = (PLT as i64 - (at + 14) as i64) as i32;
            put(at, &ENDBR);
            put(at + 4, &[0x68, index as u8, 0, 0, 0, 0xe9]);
            put(at + 10, &back.to_le_bytes());
        }
    }
    code
}

pub(crate) fn fixture(plt_section: bool) -> Vec<u8> {
    elf_with_rows(
        &code(true),
        &[
            (DISPATCH, DISPATCH + 0x40, &[]),
            (CALLER, CALLER + 6, &[]),
            // The PLT's FDE: DW_CFA_def_cfa_offset 16.
            (PLT, PLT + 0x30, &[0x0e, 16]),
        ],
        &[
            ("dispatch", DISPATCH, 0x40),
            ("inner", INNER, 5),
            ("caller", CALLER, 6),
        ],
        plt_section.then_some(PLT..PLT + 0x30),
    )
}

fn discover_fixture(bytes: &[u8], interiors: bool) -> Discovery {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "zword-unwind-rows-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::File::create(&path)
        .unwrap()
        .write_all(bytes)
        .unwrap();
    let image = Image::open(&path).unwrap();
    assert_eq!(image.unwind_facts().ranges.len(), 3);
    let found = discover_with_policy(
        &image,
        DiscoveryLimits::default(),
        DiscoveryPolicy {
            elf_unwind_row_interiors: interiors,
            user_starts: Vec::new(),
            ..DiscoveryPolicy::CURRENT
        },
    );
    drop(image);
    std::fs::remove_file(path).unwrap();
    found
}

fn candidate(found: &Discovery, address: u64) -> Option<&FunctionCandidate> {
    found
        .candidates
        .iter()
        .find(|candidate| candidate.address == address)
}

fn prologue_only(found: &Discovery, address: u64) -> bool {
    candidate(found, address).is_some_and(|candidate| {
        candidate.confidence == CandidateConfidence::Speculative
            && candidate.evidence == [CandidateEvidence::ProloguePattern]
    })
}

const LEFT_OUT: &str = "1 prologue patterns inside ELF unwind rows that start elsewhere were not taken as function starts (1 in the row at 0x401000)";

/// The policy before (and `DiscoveryPolicy::CURRENT`, which the function
/// and code indexes use) keeps the label as a candidate.
#[test]
fn the_policy_before_takes_a_label_inside_another_row_as_a_start() {
    let found = discover_fixture(&fixture(true), false);
    assert!(prologue_only(&found, LABEL));
    assert!(prologue_only(&found, LOOSE));
    assert!(prologue_only(&found, PLT + 0x10) && prologue_only(&found, PLT + 0x20));
    assert!(candidate(&found, INNER).is_some() && candidate(&found, CALLED).is_some());
    assert!(!found.warnings.iter().any(|warning| warning == LEFT_OUT));
}

/// With the policy, a prologue pattern inside the row of another start is
/// left out and counted, and its bytes are still decoded: they are in no
/// unexplored range.
#[test]
fn a_prologue_pattern_inside_another_unwind_row_is_not_a_start() {
    let before = discover_fixture(&fixture(true), false);
    let found = discover_fixture(&fixture(true), true);
    assert!(candidate(&found, LABEL).is_none());
    assert!(found.warnings.iter().any(|warning| warning == LEFT_OUT));
    assert_eq!(found.candidates.len() + 1, before.candidates.len());
    for range in &found.unexplored_ranges {
        assert!(range.end <= LABEL || range.start >= LABEL + 10, "{range:?}");
    }
    assert_eq!(found.decoded_bytes, before.decoded_bytes);
    assert_eq!(found.unexplored_ranges, before.unexplored_ranges);
}

/// Stronger evidence still starts a function inside another row: a symbol
/// and a direct call. A prologue pattern no row covers stays a candidate.
#[test]
fn a_symbol_a_call_target_and_code_outside_every_row_stay_starts() {
    let found = discover_fixture(&fixture(true), true);
    let inner = candidate(&found, INNER).expect("the symbol inside the row");
    assert_eq!(inner.confidence, CandidateConfidence::SymbolTable);
    assert_eq!(inner.name.as_deref(), Some("inner"));
    let called = candidate(&found, CALLED).expect("the call target inside the row");
    assert_eq!(
        called.evidence,
        [CandidateEvidence::DirectCall { source: CALLER }]
    );
    assert!(prologue_only(&found, LOOSE));
    // The row's own start is a start.
    assert!(candidate(&found, DISPATCH).is_some());
}

/// One FDE covers a procedure linkage table, and each trampoline in it is
/// entered on its own: a `.plt` section keeps its prologue patterns.
#[test]
fn the_trampolines_of_a_plt_section_stay_starts() {
    let found = discover_fixture(&fixture(true), true);
    assert!(prologue_only(&found, PLT + 0x10) && prologue_only(&found, PLT + 0x20));
    // Without the section header, and without a dynamic table that names
    // the GOT, nothing says the row is a table: its interior is left out.
    let found = discover_fixture(&fixture(false), true);
    assert!(candidate(&found, PLT + 0x10).is_none() && candidate(&found, PLT + 0x20).is_none());
    assert!(candidate(&found, LABEL).is_none());
}

/// The lazy-binding header names the GOT the dynamic table gives, with or
/// without a `bnd` prefix on its jump.
#[test]
fn the_plt_header_is_recognised_by_its_got_operands() {
    let got = 0x40_4000_u64;
    let at = 0x40_1020_u64;
    let push = ((got + 8) as i64 - (at + 6) as i64) as i32;
    let mut plain = vec![0xff, 0x35];
    plain.extend(push.to_le_bytes());
    plain.extend([0xff, 0x25]);
    plain.extend((((got + 16) as i64 - (at + 12) as i64) as i32).to_le_bytes());
    plain.push(0x90);
    assert!(matches_plt_header(&plain, at, got));
    assert!(!matches_plt_header(&plain, at, got + 8));
    assert!(!matches_plt_header(&plain, at + 1, got));
    assert!(!matches_plt_header(&plain[..11], at, got));
    let mut bnd = vec![0xff, 0x35];
    bnd.extend(push.to_le_bytes());
    bnd.extend([0xf2, 0xff, 0x25]);
    bnd.extend((((got + 16) as i64 - (at + 13) as i64) as i32).to_le_bytes());
    assert!(matches_plt_header(&bnd, at, got));
    // A jump through another slot is not the header.
    let mut other = plain.clone();
    other[8] ^= 0x10;
    assert!(!matches_plt_header(&other, at, got));
}
