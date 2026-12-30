//! Tests of a jump without a teardown of the frame in front of it, through a
//! table of functions in the image's data.

use super::{FUNCTION_TABLE_WARNING_PREFIX, MAX_PART_WORK, Work, part_may_be_jumped_to};
use crate::analysis::{AnalysisProfile, FunctionGraph, Limits, analyze_function_with_profile};
use crate::decompile::{DecompilationStatus, pipeline, profile};
use crate::image::Image;

const BASE: u64 = 0x40_0000;
/// The function under test.
const TEXT: u64 = BASE + 0x1000;
/// Functions of `NEIGHBOUR_BYTES` each.
const FIRST: u64 = TEXT + 0x100;
const SECOND: u64 = TEXT + 0x120;
const NEIGHBOUR_BYTES: u64 = 0x20;
/// The name of both.
const NEIGHBOUR: &str = "neighbour";
/// A `ret` no symbol names.
const UNDECLARED: u64 = TEXT + 0x180;
const CODE_BYTES: usize = 0x200;
const RELOCATIONS: u64 = BASE + 0x2000;
const DATA: u64 = BASE + 0x3000;
const DYNAMIC: u64 = DATA;
/// A word of data that belongs to no table.
const APART: u64 = DATA + 0x100;
const TABLE: u64 = DATA + 0x200;
const UNWIND: u64 = DATA + 0x300;
const DATA_BYTES: usize = 0x400;

/// One image. Each test changes one thing of [`Elf::new`].
struct Elf {
    code: Vec<u8>,
    /// Slots of the data and what each holds once the image is loaded.
    stored: Vec<(u64, u64)>,
    /// The size the symbol of the table declares.
    table_bytes: u64,
    /// Address and size of one more object.
    other: (u64, u64),
    writable: bool,
    /// Whether the loader makes the table read-only.
    sealed: bool,
    /// Whether the image is loaded where it was linked, its addresses in
    /// the file, or moved, its addresses in relocations.
    fixed: bool,
    /// Unwind records: start and size of the code, and its rules. By start.
    unwind: Vec<(u64, u64, &'static [u8])>,
    /// Whether symbols say nothing.
    stripped: bool,
    /// More code, and where.
    more_code: (u64, &'static [u8]),
}

/// `code` in front of `mov eax, esi; lea rdx, [table]; jmp ...`.
fn jump_behind(code: &[u8], table: u64, jump: &[u8]) -> Vec<u8> {
    let mut all = code.to_vec();
    all.extend([0x89, 0xf0, 0x48, 0x8d, 0x15]);
    let next = TEXT + all.len() as u64 + 4;
    all.extend((table.wrapping_sub(next) as u32).to_le_bytes());
    all.extend(jump);
    all
}

/// `jmp [rdx + rax*8]`.
const ROW: &[u8] = &[0xff, 0x24, 0xc2];

/// `test edi, edi; jne +3; xor eax, eax; ret`: what follows is a block of its
/// own.
const NEW_BLOCK: [u8; 7] = [0x85, 0xff, 0x75, 0x03, 0x31, 0xc0, 0xc3];

fn rows(targets: &[u64]) -> Vec<(u64, u64)> {
    (TABLE..).step_by(8).zip(targets.iter().copied()).collect()
}

/// Bytes `.eh_frame_hdr` and `.eh_frame` take up here.
const UNWIND_BYTES: usize = 0xf0;

/// `.eh_frame_hdr` at `at` with its rows, and the records of `.eh_frame` they
/// point to.
fn unwind(at: u64, records: &[(u64, u64, &[u8])]) -> Vec<u8> {
    const RECORD_BYTES: u64 = 0x30;
    let common = (at + 12 + 8 * records.len() as u64).next_multiple_of(8);
    let first_record = common + 0x18;
    let end = first_record + RECORD_BYTES * records.len() as u64;
    let relative = |to: u64, from: u64| (to.wrapping_sub(from) as u32).to_le_bytes();
    let mut bytes = vec![0; (end - at) as usize];
    let mut put = |place: u64, field: &[u8]| {
        bytes[(place - at) as usize..][..field.len()].copy_from_slice(field);
    };
    put(at, &[1, 0x1b, 0x03, 0x3b]);
    put(at + 4, &relative(common, at + 4));
    put(at + 8, &(records.len() as u32).to_le_bytes());
    // At entry the frame address is rsp + 8, the return address below it.
    put(common, &[0x14, 0, 0, 0, 0, 0, 0, 0, 1, b'z', b'R', 0]);
    put(common + 12, &[1, 0x78, 16, 1, 0x1b, 0x0c, 7, 8, 0x90, 1]);
    for (index, &(start, size, rules)) in (0..).zip(records) {
        let row = at + 12 + 8 * index;
        let record = first_record + RECORD_BYTES * index;
        assert!(rules.len() as u64 + 17 <= RECORD_BYTES);
        put(row, &relative(start, at));
        put(row + 4, &relative(record, at));
        put(record, &(RECORD_BYTES as u32 - 4).to_le_bytes());
        put(record + 4, &relative(record + 4, common));
        put(record + 8, &relative(start, record + 8));
        put(record + 12, &(size as u32).to_le_bytes());
        put(record + 17, rules);
    }
    bytes
}

fn open(name: &str, bytes: &[u8]) -> anyhow::Result<Image> {
    let path = std::env::temp_dir().join(format!(
        "zword-stored-code-{name}-{:?}-{}",
        std::thread::current().id(),
        std::process::id()
    ));
    std::fs::write(&path, bytes)?;
    let image = Image::open(&path);
    std::fs::remove_file(&path)?;
    image
}

impl Elf {
    fn new() -> Self {
        Self::with_code(jump_behind(&[], TABLE, ROW))
    }

    fn with_code(code: Vec<u8>) -> Self {
        let stored = rows(&[FIRST, SECOND, FIRST]);
        Self {
            code,
            table_bytes: 8 * stored.len() as u64,
            stored,
            other: (0, 0),
            writable: true,
            sealed: false,
            fixed: false,
            unwind: Vec::new(),
            stripped: false,
            more_code: (UNDECLARED, &[0xc3]),
        }
    }

    fn with_rows(targets: &[u64]) -> Self {
        Self {
            stored: rows(targets),
            table_bytes: 8 * targets.len() as u64,
            ..Self::new()
        }
    }

    fn bytes(&self) -> Vec<u8> {
        const SYMBOLS: usize = 0x3400;
        const STRINGS: usize = 0x3500;
        const HEADERS: usize = 0x3600;
        fn put(elf: &mut [u8], at: usize, words: &[u64]) {
            for (word, slot) in words.iter().zip(elf[at..].as_chunks_mut::<8>().0) {
                *slot = word.to_le_bytes();
            }
        }
        /// Two 32-bit fields.
        fn pair(low: u64, high: u64) -> u64 {
            high << 32 | low
        }
        let mut elf = vec![0; HEADERS + 6 * 64];
        let offset = |address: u64| (address - BASE) as usize;
        elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        let kind = if self.fixed { 2 } else { 3 };
        put(&mut elf, 16, &[pair(kind | 62 << 16, 1), TEXT, 64]);
        put(&mut elf, 40, &[HEADERS as u64]);
        // Sizes and counts of the headers, and the section of their names.
        let counts = [64_u16, 56, 6, 64, if self.stripped { 0 } else { 6 }, 5];
        for (at, count) in (52..).step_by(2).zip(counts) {
            elf[at..at + 2].copy_from_slice(&count.to_le_bytes());
        }
        let relocations = if self.fixed {
            0
        } else {
            24 * self.stored.len()
        };
        let data_flags = if self.writable { 6 } else { 4 };
        let sealed = if self.sealed { DATA_BYTES } else { 0x80 };
        let programs = [
            (1, 5, TEXT, CODE_BYTES),
            (1, 4, RELOCATIONS, relocations),
            (1, data_flags, DATA, DATA_BYTES),
            (if self.fixed { 0 } else { 2 }, 4, DYNAMIC, 5 * 16),
            (0x6474_e552, 4, DATA, sealed),
            (
                if self.unwind.is_empty() {
                    0
                } else {
                    0x6474_e550
                },
                4,
                UNWIND,
                UNWIND_BYTES,
            ),
        ];
        for (at, (kind, flags, address, size)) in (64..).step_by(56).zip(programs) {
            let place = offset(address) as u64;
            let size = size as u64;
            let words = [pair(kind, flags), place, address, address, size, size, 8];
            put(&mut elf, at, &words);
        }
        elf[offset(TEXT)..][..CODE_BYTES].fill(0xc3);
        elf[offset(TEXT)..][..self.code.len()].copy_from_slice(&self.code);
        if self.fixed {
            for &(slot, value) in &self.stored {
                put(&mut elf, offset(slot), &[value]);
            }
        } else {
            for (index, &(slot, value)) in self.stored.iter().enumerate() {
                // R_X86_64_RELATIVE.
                put(
                    &mut elf,
                    offset(RELOCATIONS) + 24 * index,
                    &[slot, 8, value],
                );
            }
            // DT_RELA, DT_RELASZ, DT_RELAENT.
            let dynamic = [7, RELOCATIONS, 8, relocations as u64, 9, 24];
            put(&mut elf, offset(DYNAMIC), &dynamic);
        }
        let (at, more) = self.more_code;
        elf[offset(at)..][..more.len()].copy_from_slice(more);
        if !self.unwind.is_empty() {
            let unwind = unwind(UNWIND, &self.unwind);
            assert!(unwind.len() <= UNWIND_BYTES);
            elf[offset(UNWIND)..][..unwind.len()].copy_from_slice(&unwind);
        }
        // Global functions in .text, and the table as an object in .data.
        let function = |address, size| [pair(35, 0x12 | 1 << 16), address, size];
        let symbols = [
            [0; 3],
            [pair(1, 0x12 | 1 << 16), TEXT, self.code.len() as u64],
            function(FIRST, NEIGHBOUR_BYTES),
            function(SECOND, NEIGHBOUR_BYTES),
            [pair(1, 0x11 | 2 << 16), TABLE, self.table_bytes],
            [pair(1, 0x11 | 2 << 16), self.other.0, self.other.1],
        ];
        put(&mut elf, SYMBOLS, symbols.as_flattened());
        let strings = b"\0name\0.text\0.data\0.symtab\0.strtab\0neighbour\0";
        elf[STRINGS..][..strings.len()].copy_from_slice(strings);
        // Name, type, flags, address, offset, size, link and info, alignment,
        // row size.
        let text = (offset(TEXT) as u64, CODE_BYTES as u64);
        let data = (offset(DATA) as u64, DATA_BYTES as u64);
        let table = (SYMBOLS as u64, 8 * symbols.as_flattened().len() as u64);
        let names = (STRINGS as u64, strings.len() as u64);
        let sections = [
            [pair(6, 1), 6, TEXT, text.0, text.1, 0, 1, 0],
            [pair(12, 1), 3, DATA, data.0, data.1, 0, 1, 0],
            [pair(18, 2), 0, 0, table.0, table.1, pair(4, 1), 8, 24],
            [pair(26, 3), 0, 0, names.0, names.1, 0, 1, 0],
            [pair(26, 3), 0, 0, names.0, names.1, 0, 1, 0],
        ];
        for (at, section) in (HEADERS + 64..).step_by(64).zip(sections) {
            put(&mut elf, at, &section);
        }
        elf
    }

    fn graph(&self, name: &str, profile: AnalysisProfile) -> anyhow::Result<FunctionGraph> {
        let limits = Limits {
            max_instructions: 256,
            max_blocks: 64,
        };
        let image = open(name, &self.bytes())?;
        analyze_function_with_profile(&image, TEXT, limits, profile, None)
    }

    /// The text the newest profiles give the function.
    fn text(&self, name: &str) -> anyhow::Result<(String, DecompilationStatus)> {
        let graph = self.graph(name, AnalysisProfile::Current)?;
        let document = pipeline::run(&graph, &pipeline::Context::current()).decompilation;
        Ok((document.text(), document.status))
    }

    fn is_a_tail_call(&self, name: &str) -> anyhow::Result<String> {
        let (text, status) = self.text(name)?;
        assert!(text.contains("/* tail call */"), "{name}: {text}");
        assert!(!text.contains("__jump_indirect("), "{name}: {text}");
        assert_eq!(status, DecompilationStatus::Complete, "{name}: {text}");
        // Through the row: the program may have stored another function there.
        assert!(text.contains("(((uint64_t (*)())"), "{name}: {text}");
        for row in [
            NEIGHBOUR.to_owned(),
            format!("{FIRST:x}"),
            format!("{SECOND:x}"),
        ] {
            assert!(!text.contains(&row), "{name}: {text}");
        }
        Ok(text)
    }

    fn stays_a_jump(&self, name: &str) -> anyhow::Result<()> {
        let (text, status) = self.text(name)?;
        assert!(text.contains("__jump_indirect("), "{name}: {text}");
        assert!(!text.contains("/* tail call */"), "{name}: {text}");
        assert_ne!(status, DecompilationStatus::Complete, "{name}: {text}");
        Ok(())
    }
}

#[test]
fn a_row_of_a_table_of_functions_is_a_tail_call() -> anyhow::Result<()> {
    let text = Elf::new().is_a_tail_call("moved")?;
    // The arguments are those the function was given.
    assert!(text.contains("(rdi, rsi"), "{text}");
    let fixed = Elf {
        fixed: true,
        ..Elf::new()
    };
    fixed.is_a_tail_call("fixed")?;
    // The index has a constant part, so the code names the second row.
    Elf::with_code(jump_behind(&[], TABLE + 8, ROW)).is_a_tail_call("second row")?;
    // `mov rax, [rdx + rax*8]; jmp rax`
    let loaded = [0x48, 0x8b, 0x04, 0xc2, 0xff, 0xe0];
    Elf::with_code(jump_behind(&[], TABLE, &loaded)).is_a_tail_call("in a register")?;
    Ok(())
}

/// A jump to the function's own entry with the stack and the registers of the
/// caller as at entry does what a call of the function does. Beside a case, it
/// is one more target of the switch.
#[test]
fn a_function_may_be_in_its_own_table() -> anyhow::Result<()> {
    Elf::with_rows(&[FIRST, TEXT]).is_a_tail_call("beside another")?;
    Elf::with_rows(&[TEXT, TEXT]).is_a_tail_call("alone")?;
    Elf::with_rows(&[TEXT, TEXT + 2]).stays_a_jump("beside a case")
}

/// Writable, as for a computed `goto` whose table the program changes,
/// read-only, and read-only once the loader has stored the addresses.
#[test]
fn a_row_that_is_a_case_of_the_function_stays_a_jump() -> anyhow::Result<()> {
    let case = TEXT + 2;
    for targets in [[FIRST, case], [case, TEXT + 8]] {
        for (writable, sealed) in [(true, false), (false, false), (true, true)] {
            for fixed in [false, true] {
                let elf = Elf {
                    writable,
                    sealed,
                    fixed,
                    ..Elf::with_rows(&targets)
                };
                elf.stays_a_jump(&format!("{targets:x?} {writable} {sealed} {fixed}"))?;
            }
        }
    }
    Ok(())
}

/// The program can copy it into the table.
#[test]
fn a_case_stored_apart_from_the_table_leaves_the_jump() -> anyhow::Result<()> {
    let mut elf = Elf::new();
    elf.stored.push((APART, FIRST));
    elf.is_a_tail_call("function apart")?;
    elf.stored.push((APART + 8, TEXT + 2));
    elf.stays_a_jump("case apart")
}

#[test]
fn a_row_that_starts_no_function_leaves_the_jump() -> anyhow::Result<()> {
    Elf::with_rows(&[FIRST, SECOND + 2]).stays_a_jump("inside another function")?;
    // Code that only this row says is a function.
    Elf::with_rows(&[FIRST, UNDECLARED]).stays_a_jump("undeclared")?;
    // `call UNDECLARED` in front: the analysis finds a function there, which
    // no symbol and no unwind record declares.
    let calling = |target: u64, rows: &[u64]| {
        let mut code = vec![0x50, 0xe8];
        code.extend((target.wrapping_sub(TEXT + 6) as u32).to_le_bytes());
        code.push(0x59);
        code.extend(NEW_BLOCK);
        Elf {
            code: jump_behind(&code, TABLE, ROW),
            ..Elf::with_rows(rows)
        }
    };
    calling(UNDECLARED, &[FIRST, SECOND]).is_a_tail_call("called, no row")?;
    calling(UNDECLARED, &[FIRST, UNDECLARED]).stays_a_jump("called")
}

/// The unwind index lists the split-off part of a function as it lists a
/// function; its rules say that a frame is set up when it is entered.
#[test]
fn a_row_that_starts_a_part_of_a_function_leaves_the_jump() -> anyhow::Result<()> {
    let with_rules = |rules| Elf {
        unwind: vec![(FIRST, NEIGHBOUR_BYTES, rules)],
        ..Elf::new()
    };
    with_rules(&[]).is_a_tail_call("function")?;
    // DW_CFA_def_cfa_offset 16
    with_rules(&[0x0e, 16]).stays_a_jump("part")
}

/// It can store it in the table: `lea rcx, [address]` in front.
#[test]
fn an_own_address_the_code_takes_leaves_the_jump() -> anyhow::Result<()> {
    let taking = |address: u64| {
        let mut code = vec![0x48, 0x8d, 0x0d];
        code.extend((address.wrapping_sub(TEXT + 7) as u32).to_le_bytes());
        Elf::with_code(jump_behind(&code, TABLE, ROW))
    };
    taking(UNDECLARED).is_a_tail_call("of other code")?;
    taking(TEXT + 7).stays_a_jump("of its own code")
}

/// What the file holds in the slot is not what the program finds there.
#[test]
fn a_row_no_relocation_fills_leaves_the_jump() -> anyhow::Result<()> {
    let mut elf = Elf::new();
    elf.table_bytes += 8;
    elf.stays_a_jump("one row more")
}

#[test]
fn a_table_need_not_be_writable() -> anyhow::Result<()> {
    for fixed in [false, true] {
        let read_only = Elf {
            writable: false,
            fixed,
            ..Elf::new()
        };
        read_only.is_a_tail_call("read-only")?;
        let sealed = Elf {
            sealed: true,
            fixed,
            ..Elf::new()
        };
        sealed.is_a_tail_call("sealed")?;
    }
    Ok(())
}

#[test]
fn a_table_a_smaller_object_lies_in_leaves_the_jump() -> anyhow::Result<()> {
    for writable in [false, true] {
        let mut elf = Elf {
            writable,
            ..Elf::new()
        };
        elf.is_a_tail_call("bounded")?;
        // Bounded by something else that lies in it, which is no table.
        elf.table_bytes = 0;
        elf.other = (TABLE + 16, 4);
        elf.stays_a_jump("another object")?;
    }
    Ok(())
}

/// Objects that overlap are one table, and each of its rows counts.
#[test]
fn a_table_another_object_runs_into_leaves_the_jump() -> anyhow::Result<()> {
    let with_other = |address| Elf {
        other: (address, 16),
        ..Elf::new()
    };
    with_other(TABLE).is_a_tail_call("inside")?;
    with_other(TABLE + 8).is_a_tail_call("at the end")?;
    with_other(TABLE - 8).stays_a_jump("across the start")?;
    with_other(TABLE + 16).stays_a_jump("across the end")
}

/// A symbol can give any address and any size. Where the end is no address,
/// the sizes of the file tell nothing.
#[test]
fn an_object_past_the_last_address_leaves_the_jump() -> anyhow::Result<()> {
    let with_other = |address, size| Elf {
        other: (address, size),
        ..Elf::new()
    };
    let last = u64::MAX - 7;
    with_other(last, 7).is_a_tail_call("up to the last address")?;
    with_other(last, 8).stays_a_jump("past it")?;
    with_other(8, u64::MAX).stays_a_jump("of the largest size")
}

/// The function reads a row elsewhere: `mov rcx, [rdx + rax*8]`.
#[test]
fn an_index_scaled_otherwise_leaves_the_jump() -> anyhow::Result<()> {
    let with_jump = |scale: u8| {
        let jump = [0x48, 0x8b, 0x0c, 0xc2, 0xff, 0x24, scale];
        Elf::with_code(jump_behind(&[], TABLE, &jump))
    };
    with_jump(0xc2).is_a_tail_call("by eight")?;
    with_jump(0x82).stays_a_jump("by four")
}

#[test]
fn a_table_named_between_its_rows_leaves_the_jump() -> anyhow::Result<()> {
    Elf::with_code(jump_behind(&[], TABLE + 4, ROW)).stays_a_jump("half a row")
}

#[test]
fn a_frame_still_set_up_leaves_the_jump() -> anyhow::Result<()> {
    // `sub rsp, 8`
    let code = jump_behind(&[0x48, 0x83, 0xec, 0x08], TABLE, ROW);
    Elf::with_code(code).stays_a_jump("frame")
}

/// `push rbx; mov rbx, rsi`, then the frame is released in a block in front
/// of the jump's: by `pop rbx`, or by `add rsp, 8`, which leaves RBX changed.
#[test]
fn a_changed_register_the_caller_keeps_leaves_the_jump() -> anyhow::Result<()> {
    let released_by = |release: &[u8]| {
        let mut code = vec![0x53, 0x48, 0x89, 0xf3];
        code.extend(release);
        code.extend(NEW_BLOCK);
        Elf::with_code(jump_behind(&code, TABLE, ROW))
    };
    released_by(&[0x5b]).is_a_tail_call("restored")?;
    released_by(&[0x48, 0x83, 0xc4, 0x08]).stays_a_jump("changed")?;
    // Without a frame: `mov rbx, rsi`.
    let code = jump_behind(&[0x48, 0x89, 0xf3], TABLE, ROW);
    Elf::with_code(code).stays_a_jump("changed without a frame")
}

/// Neither the graph nor the text of an earlier release has it.
#[test]
fn earlier_profiles_keep_the_jump() -> anyhow::Result<()> {
    let named = |graph: &FunctionGraph| {
        let mut warnings = graph.warnings.iter();
        warnings.any(|warning| warning.starts_with(FUNCTION_TABLE_WARNING_PREFIX))
    };
    for elf in [Elf::new(), unbounded(&[FIRST, SECOND])] {
        assert!(!named(
            &elf.graph("earlier", AnalysisProfile::PreOutputs027)?
        ));
        let graph = elf.graph("newest", AnalysisProfile::Current)?;
        assert!(named(&graph));
        let earlier = pipeline::Context::for_profile(profile::before_outputs_027());
        let text = pipeline::run(&graph, &earlier).decompilation.text();
        assert!(text.contains("__jump_indirect("), "{text}");
        assert!(!text.contains("/* tail call */"), "{text}");
    }
    Ok(())
}

/// What an open image keeps of its tables is the same for every profile, so
/// the order in which the profiles ask changes no graph.
#[test]
fn one_open_image_answers_each_profile_alike_in_any_order() -> anyhow::Result<()> {
    let elf = Elf::new();
    let bytes = elf.bytes();
    let of = |image: &Image, profile| -> anyhow::Result<serde_json::Value> {
        let limits = Limits {
            max_instructions: 256,
            max_blocks: 64,
        };
        let graph = analyze_function_with_profile(image, TEXT, limits, profile, None)?;
        Ok(serde_json::to_value(graph)?)
    };
    let earlier = [
        ("0.2.4", AnalysisProfile::PreOutputs025),
        ("0.2.5", AnalysisProfile::PreOutputs026),
        ("0.2.6", AnalysisProfile::PreOutputs027),
    ];
    let newest = of(&open("alone", &bytes)?, AnalysisProfile::Current)?;
    for (release, profile) in earlier {
        let alone = of(&open("alone", &bytes)?, profile)?;
        assert_ne!(alone, newest, "{release}");
        let image = open("shared", &bytes)?;
        for round in 0..2 {
            assert_eq!(of(&image, profile)?, alone, "{release} {round}");
            assert_eq!(of(&image, AnalysisProfile::Current)?, newest, "{round}");
        }
    }
    Ok(())
}

/// Rows without a symbol. They end in front of a word that leads to no code.
fn unbounded(targets: &[u64]) -> Elf {
    Elf {
        table_bytes: 0,
        ..Elf::with_rows(targets)
    }
}

#[test]
fn rows_without_a_symbol_that_all_start_functions_are_a_tail_call() -> anyhow::Result<()> {
    for (fixed, writable) in [(false, false), (false, true), (true, false), (true, true)] {
        let rows = |targets: &[u64]| Elf {
            fixed,
            writable,
            ..unbounded(targets)
        };
        let of = |what: &str| format!("{what} {fixed} {writable}");
        rows(&[FIRST, SECOND, FIRST]).is_a_tail_call(&of("alone"))?;
        let beside = Elf {
            other: (APART, 8),
            ..rows(&[FIRST, SECOND])
        };
        beside.is_a_tail_call(&of("beside an object"))?;
        // Every row counts, the last one and one in front of the row the code
        // names as well.
        for targets in [
            [FIRST, SECOND, SECOND + 2],
            [FIRST, SECOND, UNDECLARED],
            [FIRST, SECOND + 2, SECOND],
        ] {
            rows(&targets).stays_a_jump(&of("into a function"))?;
        }
        let behind = Elf {
            code: jump_behind(&[], TABLE + 8, ROW),
            ..rows(&[SECOND + 2, FIRST, SECOND])
        };
        behind.stays_a_jump(&of("behind the rows of a switch"))?;
        // A pointer to data in every row, and in all but one.
        rows(&[APART, APART + 8]).stays_a_jump(&of("data"))?;
        rows(&[FIRST, APART, SECOND]).stays_a_jump(&of("data between"))?;
        // One table ends there and says nothing of the next.
        let next = [FIRST, SECOND, APART, SECOND + 2, FIRST];
        rows(&next).is_a_tail_call(&of("another table behind a word"))?;
    }
    Ok(())
}

/// The switch of a function without a frame whose cases were all moved to its
/// cold part, and are one: no rule tells that part from a function.
#[test]
fn a_row_that_follows_itself_leaves_the_jump_without_a_symbol() -> anyhow::Result<()> {
    Elf::with_rows(&[FIRST, FIRST]).is_a_tail_call("bounded")?;
    unbounded(&[FIRST, FIRST]).stays_a_jump("alone")?;
    unbounded(&[FIRST]).stays_a_jump("one row")?;
    // Beside a table of functions, whichever row the code names.
    for row in 0..5 {
        let elf = Elf {
            code: jump_behind(&[], TABLE + 8 * row, ROW),
            ..unbounded(&[SECOND, FIRST, SECOND, FIRST, FIRST])
        };
        elf.stays_a_jump(&format!("row {row}"))?;
    }
    Ok(())
}

/// A linker aligns no table that the program reads at an odd address, but a
/// word across two rows holds no pointer either.
#[test]
fn rows_at_no_multiple_of_eight_leave_the_jump_without_a_symbol() -> anyhow::Result<()> {
    let mut elf = Elf {
        fixed: true,
        code: jump_behind(&[], TABLE + 4, ROW),
        ..unbounded(&[FIRST, SECOND])
    };
    for (slot, _) in &mut elf.stored {
        *slot += 4;
    }
    elf.stays_a_jump("half a row on")
}

/// Without symbols the unwind index alone says where functions start.
#[test]
fn a_stripped_image_needs_an_unwind_record_for_each_row() -> anyhow::Result<()> {
    for fixed in [false, true] {
        let mut elf = Elf {
            stripped: true,
            fixed,
            ..unbounded(&[FIRST, SECOND])
        };
        let own = (TEXT, elf.code.len() as u64, &[][..]);
        elf.unwind = vec![own, (FIRST, NEIGHBOUR_BYTES, &[])];
        elf.stays_a_jump("one of two")?;
        elf.unwind.push((SECOND, NEIGHBOUR_BYTES, &[]));
        elf.is_a_tail_call("both")?;
        elf.unwind[2].2 = &[0x0e, 16];
        elf.stays_a_jump("one a part")?;
    }
    Ok(())
}

/// `pop rbx`, a jump and a return: a part that releases its frame. Its rules:
/// the frame address is `rsp + 16`, and `rsp + 8` behind the first byte.
const PART: &[u8] = &[0x5b, 0xe9, 0, 0, 0, 0, 0xc3];
const PART_RULES: &[u8] = &[0x0e, 16, 0x41, 0x0e, 8];

/// Neither jump can lead to where a frame is set up. The second function is
/// the only row, so that nothing but the word apart speaks of the part.
#[test]
fn a_word_in_a_part_counts_only_where_the_stack_is_as_at_entry() -> anyhow::Result<()> {
    // `push rbx; pop rbx` in front: a teardown.
    for code in [&[][..], &[0x53, 0x5b]] {
        let with_rules = |rules: &[&'static [u8]], address: u64| {
            let mut elf = Elf {
                code: jump_behind(code, TABLE, ROW),
                more_code: (FIRST, PART),
                unwind: rules
                    .iter()
                    .map(|&rules| (FIRST, NEIGHBOUR_BYTES, rules))
                    .collect(),
                ..Elf::with_rows(&[SECOND, SECOND])
            };
            elf.stored.push((APART, address));
            elf
        };
        let of = |what: &str| format!("{what} {code:x?}");
        let framed = |at: u64| with_rules(&[PART_RULES], FIRST + at);
        framed(0).is_a_tail_call(&of("in the frame"))?;
        framed(3).is_a_tail_call(&of("inside an instruction"))?;
        framed(1).stays_a_jump(&of("behind the frame"))?;
        framed(6).stays_a_jump(&of("behind the jump"))?;
        // Parts folded into one: each has its rules.
        let folded = [&[0x0e, 16][..], PART_RULES];
        with_rules(&folded, FIRST).is_a_tail_call(&of("folded, in both frames"))?;
        with_rules(&folded, FIRST + 1).stays_a_jump(&of("folded, behind one"))?;
        // ((rip & 15) >= 11) * 8 + rsp + 8, and the same with rsp + 16.
        let stub = &[
            0x0e, 16, 0x41, 0x0f, 11, 0x77, 8, 0x80, 0, 0x3f, 0x1a, 0x3b, 0x2a, 0x33, 0x24, 0x22,
        ];
        let other = &[
            0x0e, 16, 0x41, 0x0f, 11, 0x77, 16, 0x80, 0, 0x3f, 0x1a, 0x3b, 0x2a, 0x33, 0x24, 0x22,
        ];
        with_rules(&[stub], FIRST + 1).is_a_tail_call(&of("a linker's stub"))?;
        with_rules(&[other], FIRST + 1).stays_a_jump(&of("another expression"))?;
        // An instruction that is not known, behind the word.
        with_rules(&[&[0x0e, 16, 0x41, 0x1f]], FIRST).stays_a_jump(&of("unread rules"))?;
    }
    Ok(())
}

/// A relocation can name any slot, also one in front of the last address.
#[test]
fn a_slot_at_the_last_address_ends_no_table() -> anyhow::Result<()> {
    let last = u64::MAX - 7;
    for slots in [&[last][..], &[last - 8, last], &[last + 3], &[u64::MAX]] {
        let mut elf = unbounded(&[FIRST, SECOND]);
        elf.stored.extend(slots.iter().map(|&slot| (slot, FIRST)));
        elf.is_a_tail_call(&format!("{slots:x?}"))?;
    }
    Ok(())
}

/// Folded parts share their words, and a file can declare any number of them:
/// no word here can be a case, and the rules of all parts have to be read to
/// know it.
#[test]
fn parts_that_share_their_words_take_a_bounded_number_of_steps() -> anyhow::Result<()> {
    /// Where the unwind data is loaded, and its place in the file.
    const MANY: u64 = BASE + 0x1_0000;
    /// `pop rbx; mov rax, imm64; ret`: the words lead into the constant.
    const CODE: &[u8] = &[0x5b, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xc3];
    let words: Vec<u64> = (FIRST + 2..FIRST + 11).collect();
    let folded = |parts: usize| {
        let elf = Elf {
            fixed: true,
            more_code: (FIRST, CODE),
            ..unbounded(&words)
        };
        let mut bytes = elf.bytes();
        bytes.resize((MANY - BASE) as usize, 0);
        bytes.extend(unwind(
            MANY,
            &vec![(FIRST, NEIGHBOUR_BYTES, PART_RULES); parts],
        ));
        let size = bytes.len() as u64 - (MANY - BASE);
        // In place of the relocations, which a fixed image has none of, and of
        // the unwind data of `Elf`.
        for (index, kind) in [(1, 1), (5, 0x6474_e550)] {
            let words = [kind | 4 << 32, MANY - BASE, MANY, MANY, size, size, 8];
            let header = &mut bytes[64 + 56 * index..][..56];
            for (slot, word) in header.as_chunks_mut::<8>().0.iter_mut().zip(words) {
                *slot = word.to_le_bytes();
            }
        }
        open(&format!("{parts} parts"), &bytes)
    };
    let steps = |image: &Image, words: &[u64]| {
        let work = Work::new(MAX_PART_WORK);
        let possible = part_may_be_jumped_to(image, words, &work);
        (possible, MAX_PART_WORK - work.0.get())
    };
    let (one, few) = (steps(&folded(1)?, &words), steps(&folded(40)?, &words));
    assert!(!one.0 && !few.0);
    // Each part is charged for its rules, the code and the words.
    let count = words.len() as u64;
    let record = 0x30;
    assert!(one.1 > 4096 + count + record, "{one:?}");
    assert_eq!(one.1 - steps(&folded(1)?, &words[..1]).1, count - 1);
    assert_eq!(few.1, 40 * one.1);
    // The last step of the last part still counts.
    let image = folded(40)?;
    for (steps, possible) in [(few.1, false), (few.1 - 1, true)] {
        let work = Work::new(steps);
        assert_eq!(part_may_be_jumped_to(&image, &words, &work), possible);
    }
    let parts = (MAX_PART_WORK / one.1) as usize;
    let many = folded(parts + 1)?;
    assert!(many.stored_code().is_some_and(|stored| stored.in_part));
    let most = folded(parts)?;
    assert!(most.stored_code().is_some_and(|stored| !stored.in_part));
    Ok(())
}
