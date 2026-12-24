//! Code shapes of Windows and macOS compilers, through the CLI. Each test
//! puts a few instructions in a small hand-built image.

use std::process::Command;

use serde_json::Value;

#[path = "common/native_fixtures.rs"]
mod fixtures;
#[path = "common/pe32_rtti.rs"]
mod pe32;

const X64: u32 = 0x0100_0007;
const ARM64: u32 = 0x0100_000c;
/// Where `macho` and `pe_arm64` put the code.
const CODE: u64 = 0x1_4000_1000;

fn put(bytes: &mut [u8], at: usize, value: &[u8]) {
    bytes[at..at + value.len()].copy_from_slice(value);
}

fn put32(bytes: &mut [u8], at: usize, value: u32) {
    put(bytes, at, &value.to_le_bytes());
}

fn words(code: &[u32]) -> Vec<u8> {
    code.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// A Mach-O executable with one `__text` section.
fn macho(cpu: u32, code: &[u8]) -> Vec<u8> {
    let mut b = vec![0; 0x2000];
    for (at, value) in [
        (0, 0xfeed_facf),
        (4, cpu),
        (12, 2),
        (16, 2),
        (20, 176),
        (24, 1),
    ] {
        put32(&mut b, at, value);
    }
    // LC_SEGMENT_64 with one section, then LC_MAIN.
    let (segment, section) = (32, 32 + 72);
    for (at, value) in [(0, 0x19), (4, 152), (56, 5), (60, 5), (64, 1)] {
        put32(&mut b, segment + at, value);
    }
    put(&mut b, segment + 8, b"__TEXT");
    for (at, value) in [(24, CODE - 0x1000), (32, 0x2000), (48, 0x2000)] {
        put(&mut b, segment + at, &value.to_le_bytes());
    }
    put(&mut b, section, b"__text");
    put(&mut b, section + 16, b"__TEXT");
    put(&mut b, section + 32, &CODE.to_le_bytes());
    put(&mut b, section + 40, &(code.len() as u64).to_le_bytes());
    for (at, value) in [(48, 0x1000), (52, 2), (64, 0x8000_0400)] {
        put32(&mut b, section + at, value);
    }
    for (at, value) in [(0, 0x8000_0028), (4, 24), (8, 0x1000)] {
        put32(&mut b, segment + 152 + at, value);
    }
    put(&mut b, 0x1000, code);
    b
}

/// A PE32+ ARM64 image. Its load configuration names the slot of the
/// Control Flow Guard check at RVA 0x2180.
fn pe_arm64(code: &[u8]) -> Vec<u8> {
    let base = CODE - 0x1000;
    let mut b = vec![0; 0x2400];
    put(&mut b, 0, b"MZ");
    put32(&mut b, 0x3c, 0x80);
    put(&mut b, 0x80, b"PE\0\0\x64\xaa\x02\0");
    put(&mut b, 0x94, &[0xf0, 0, 0x22, 0]);
    let optional = 0x98;
    for (at, value) in [
        (0, 0x20b),
        (16, 0x1000),
        (20, 0x1000),
        (32, 0x1000),
        (36, 0x200),
        (40, 6),
        (48, 6),
        (56, 0x3000),
        (60, 0x400),
        (68, 3),
        (108, 16),
        (112 + 80, 0x2000),
        (112 + 84, 0x140),
    ] {
        put32(&mut b, optional + at, value);
    }
    put(&mut b, optional + 24, &base.to_le_bytes());
    for (index, (name, rva, raw, flags)) in [
        (b".text\0\0\0", 0x1000, 0x400, 0x6000_0020),
        (b".rdata\0\0", 0x2000, 0x1400, 0x4000_0040),
    ]
    .into_iter()
    .enumerate()
    {
        let at = 0x188 + index * 40;
        put(&mut b, at, name);
        for (field, value) in [(8, 0x1000), (12, rva), (16, 0x1000), (20, raw), (36, flags)] {
            put32(&mut b, at + field, value);
        }
    }
    put(&mut b, 0x400, code);
    put32(&mut b, 0x1400, 0x140);
    put(&mut b, 0x1400 + 0x70, &(base + 0x2180).to_le_bytes());
    put(&mut b, 0x1400 + 0x180, &CODE.to_le_bytes());
    b
}

/// A PE32 i386 image: a switch whose rows go through a byte table, a call of
/// ExitProcess, a jump to another function and functions that only data
/// points to.
fn pe_i386() -> Vec<u8> {
    let mut image = pe32::Pe32::new();
    // The switch, its table and the cases that share its rows.
    image.relocate(0x100c);
    image.relocate(0x1013);
    image.pointers(0x2000, &[0x40_1017, 0x40_101d, 0x40_1023]);
    image.text(0x2010, &[0, 1, 2, 2, 1, 0]);
    // An import table with KERNEL32.dll's ExitProcess in slot 0x402060.
    for (rva, value) in [
        (0x2020, 0x2050),
        (0x202c, 0x20c0),
        (0x2030, 0x2060),
        (0x2050, 0x2080),
    ] {
        image.u32(rva, value);
    }
    image.u32(0x2060, 0x2080);
    image.text(0x2082, b"ExitProcess");
    image.text(0x20c0, b"KERNEL32.dll");
    // A function and an address inside one.
    image.pointers(0x3000, &[0x40_10a0, 0x40_1005]);
    let mut b = image.finish(true);
    put32(&mut b, 0x80 + 24 + 96 + 8, 0x2020);
    put32(&mut b, 0x80 + 24 + 96 + 12, 0x28);
    b[0x400..0x600].fill(0xcc);
    for (rva, code) in [
        (0x1000, &I386_SWITCH[..]),
        // push 1; call [ExitProcess]; mov eax, 7; ret
        (
            0x1040,
            &[
                0x6a, 1, 0xff, 0x15, 0x60, 0x20, 0x40, 0, 0xb8, 7, 0, 0, 0, 0xc3,
            ],
        ),
        // mov dword ptr [esp + 4], 5; jmp 0x401080
        (
            0x1060,
            &[0xc7, 0x44, 0x24, 4, 5, 0, 0, 0, 0xe9, 0x13, 0, 0, 0],
        ),
        // mov eax, [esp + 4]; ret
        (0x1080, &[0x8b, 0x44, 0x24, 4, 0xc3]),
        // mov eax, 9; ret
        (0x10a0, &[0xb8, 9, 0, 0, 0, 0xc3]),
    ] {
        put(&mut b, rva - 0xc00, code);
    }
    b
}

fn zword(args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_zword"))
        .args(args)
        .output()
        .expect("running zword");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {stdout}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    stdout
}

/// The status and text of the function at `address`.
fn decompile(name: &str, image: &[u8], address: u64) -> (String, String) {
    let root = fixtures::Scratch::new(name);
    let (file, store) = (root.0.join("image"), root.0.join("store"));
    std::fs::write(&file, image).unwrap();
    let answer: Value = serde_json::from_str(&zword(&[
        "decompile",
        file.to_str().unwrap(),
        &format!("0x{address:x}"),
        "--no-pdb",
        "--detail",
        "full",
        "--store",
        store.to_str().unwrap(),
    ]))
    .unwrap();
    let string = |value: &Value| {
        value
            .as_str()
            .unwrap_or_else(|| panic!("{answer}"))
            .to_owned()
    };
    (
        string(&answer["decompilation"]["status"]),
        string(&answer["pseudocode"]),
    )
}

fn has(text: &str, needles: &[&str]) {
    for needle in needles {
        assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
    }
}

/// Each case of `switch` returns its value.
fn returns(text: &str, cases: &[(&str, &str)]) {
    for (case, value) in cases {
        has(text, &[&format!("{case}:\n        return {value};")]);
    }
}

const TENS: [(&str, &str); 5] = [
    ("case 0", "0xa"),
    ("case 1", "0x14"),
    ("case 2", "0x1e"),
    ("case 3", "0x28"),
    ("default", "0"),
];

#[test]
fn a_macho_x64_table_is_a_switch() {
    let (status, text) = decompile("macho-x64", &macho(X64, &X64_SWITCH), CODE);
    assert_eq!(status, "complete", "{text}");
    has(&text, &["switch (rdi) {"]);
    returns(&text, &TENS);
}

#[test]
fn a_macho_arm64_table_addressed_before_a_loop_is_a_switch() {
    let (status, text) = decompile("macho-a64", &macho(ARM64, &words(&LOOP_SWITCH)), CODE);
    assert_eq!(status, "complete", "{text}");
    has(&text, &["switch (", "+ 1;", "+ 0xa;", "+ 0x64;", "<< 1;"]);
}

#[test]
fn a_pe_arm64_table_of_scaled_signed_rows_is_a_switch() {
    let (status, text) = decompile("pe-a64-table", &pe_arm64(&words(&MSVC_SWITCH)), CODE);
    assert_eq!(status, "complete", "{text}");
    returns(&text, &TENS);
}

#[test]
fn a_table_row_outside_the_code_leaves_the_jump_unresolved() {
    let mut code = MSVC_SWITCH;
    code[17] = 0x10_0000;
    let (status, text) = decompile("pe-a64-bad-table", &pe_arm64(&words(&code)), CODE);
    assert_eq!(status, "partial", "{text}");
    has(&text, &["__jump_indirect("]);
}

#[test]
fn a_control_flow_guard_check_is_left_out_of_a_pe_arm64_call() {
    let (status, text) = decompile("pe-a64-guard", &pe_arm64(&words(&GUARDED_CALL)), CODE);
    assert_eq!(status, "complete", "{text}");
    has(
        &text,
        &[
            "control flow guard checks succeed",
            "((uint64_t (*)())*x0)(5)",
            "+ x1;",
        ],
    );
}

#[test]
fn a_pe_i386_table_behind_a_byte_table_is_a_switch() {
    let (status, text) = decompile("i386-switch", &pe_i386(), 0x40_1000);
    assert_eq!(status, "complete", "{text}");
    returns(
        &text,
        &[
            ("case 0: case 5", "0xa"),
            ("case 1: case 4", "0x14"),
            ("case 2: case 3", "0x1e"),
            ("default", "0"),
        ],
    );
}

#[test]
fn a_pe_i386_function_ends_at_an_import_that_does_not_return() {
    let (status, text) = decompile("i386-exit", &pe_i386(), 0x40_1040);
    assert_eq!(status, "complete", "{text}");
    has(&text, &["ExitProcess(1);"]);
    assert!(!text.contains('7'), "{text}");
}

#[test]
fn a_pe_i386_jump_to_another_function_is_a_tail_call() {
    let (status, text) = decompile("i386-tail", &pe_i386(), 0x40_1060);
    assert_eq!(status, "complete", "{text}");
    has(&text, &["return sub_401080(", "/* tail call */"]);
}

#[test]
fn pe_i386_functions_are_found_through_pointers_and_padding() {
    let root = fixtures::Scratch::new("i386-functions");
    let file = root.0.join("image");
    std::fs::write(&file, pe_i386()).unwrap();
    let inventory: Value = serde_json::from_str(&zword(&[
        "preview-function-inventory",
        file.to_str().unwrap(),
    ]))
    .unwrap();
    let found: Vec<_> = inventory["functions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|function| function["address"].as_str().unwrap())
        .collect();
    // Neither the rows of the switch table nor the pointer to 0x401005,
    // inside a function, starts one.
    assert_eq!(
        found,
        ["0x401000", "0x401040", "0x401060", "0x401080", "0x4010a0"]
    );
}

const X64_SWITCH: [u8; 76] = [
    0x55, 0x48, 0x89, 0xe5, 0x83, 0xff, 3, 0x77, 0x2e, 0x89, 0xf8, 0x48, 0x8d, 0x0d, 0x2a, 0, 0, 0,
    0x48, 0x63, 4, 0x81, 0x48, 1, 0xc8, 0xff, 0xe0, 0xb8, 10, 0, 0, 0, 0x5d, 0xc3, 0xb8, 20, 0, 0,
    0, 0x5d, 0xc3, 0xb8, 30, 0, 0, 0, 0x5d, 0xc3, 0xb8, 40, 0, 0, 0, 0x5d, 0xc3, 0x31, 0xc0, 0x5d,
    0xc3, 0x90, 0xdf, 0xff, 0xff, 0xff, 0xe6, 0xff, 0xff, 0xff, 0xed, 0xff, 0xff, 0xff, 0xf4, 0xff,
    0xff, 0xff,
];
const LOOP_SWITCH: [u32; 24] = [
    0x52800008, 0x52800009, 0x100002aa, 0x6b01011f, 0x5400022a, 0x3868480b, 0x11000508, 0x71000d7f,
    0x54ffff68, 0x386b694c, 0x1000006d, 0x8b0c09ad, 0xd61f01a0, 0x11000529, 0x17fffff5, 0x11002929,
    0x17fffff3, 0x11019129, 0x17fffff1, 0x531f7929, 0x17ffffef, 0x2a0903e0, 0xd65f03c0, 0x06040200,
];
const MSVC_SWITCH: [u32; 20] = [
    0x71000c1f, 0x540001a8, 0x100001c9, 0xb8a05928, 0x8b080928, 0xd61f0100, 0x52800140, 0xd65f03c0,
    0x52800280, 0xd65f03c0, 0x528003c0, 0xd65f03c0, 0x52800500, 0xd65f03c0, 0x52800000, 0xd65f03c0,
    0xfffffff6, 0xfffffff8, 0xfffffffa, 0xfffffffc,
];
const GUARDED_CALL: [u32; 14] = [
    0xa9be7bfd, 0xf9000bf3, 0x910003fd, 0x2a0103f3, 0xf940000f, 0xb0000009, 0xf940c129, 0x528000a0,
    0xd63f0120, 0xd63f01e0, 0x0b130000, 0xf9400bf3, 0xa8c27bfd, 0xd65f03c0,
];
const I386_SWITCH: [u8; 44] = [
    0x8b, 0x44, 0x24, 4, 0x83, 0xf8, 5, 0x77, 0x20, 0x0f, 0xb6, 0x80, 0x10, 0x20, 0x40, 0, 0xff,
    0x24, 0x85, 0, 0x20, 0x40, 0, 0xb8, 10, 0, 0, 0, 0xc3, 0xb8, 20, 0, 0, 0, 0xc3, 0xb8, 30, 0, 0,
    0, 0xc3, 0x31, 0xc0, 0xc3,
];
