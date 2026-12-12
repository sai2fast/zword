//! Names for constant addresses (`names`, the names layer).
//!
//! The fixtures are real machine code (PE and ELF x86-64 RIP-relative
//! `lea`, a 32-bit immediate, Mach-O arm64 `adrp`+`add`) lifted through the
//! whole pipeline; what the image holds at each address is given by hand, as
//! `callees::CalleeNames` reads it from a real image.

use super::*;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph, InstructionRecord};
use crate::decompile::calls::Prototype;
use crate::decompile::literals::LiteralSource;
use crate::decompile::pipeline::{self, Context};
use crate::decompile::profile;
use crate::decompile::tokens::{EntityRef, TokenKind};

/// What an image holds at addresses.
#[derive(Default)]
struct Image {
    format: &'static str,
    architecture: &'static str,
    /// Named function starts (callees).
    functions: Vec<(u64, &'static str)>,
    /// Answers of `address_name`.
    addresses: Vec<(u64, AddressName)>,
    /// `[start, end)` answered `AddressName::Data`.
    data: Vec<(u64, u64)>,
    /// A read-only section: start and bytes.
    rodata: Option<(u64, Vec<u8>)>,
    /// Functions whose prototype is the library's row of their name.
    prototyped: bool,
}

impl CalleeSource for Image {
    fn name(&self, address: u64) -> Option<String> {
        self.functions
            .iter()
            .find(|(start, _)| *start == address)
            .map(|(_, name)| (*name).to_owned())
    }

    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        let Callee::Address(address) = *callee else {
            return None;
        };
        if !self.prototyped {
            return None;
        }
        let name = self.name(address)?;
        let family = protos::Family::for_format(self.format)?;
        let found = protos::lookup(family, None, &name)?;
        crate::decompile::callees::convert(found.prototype, self.format, self.architecture)
    }

    fn constant_literals(&self) -> Option<&dyn LiteralSource> {
        Some(self)
    }

    fn address_name(&self, address: u64) -> Option<AddressName> {
        self.addresses
            .iter()
            .find(|(at, _)| *at == address)
            .map(|(_, name)| name.clone())
            .or_else(|| {
                self.data
                    .iter()
                    .any(|&(start, end)| (start..end).contains(&address))
                    .then_some(AddressName::Data)
            })
    }
}

impl LiteralSource for Image {
    fn string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
        let (start, bytes) = self.rodata.as_ref()?;
        let at = usize::try_from(address.checked_sub(*start)?).ok()?;
        (at < bytes.len()).then(|| StringWindow {
            bytes: bytes[at..bytes.len().min(at + max)].to_vec(),
            previous: at.checked_sub(1).map(|before| bytes[before]),
            pure: false,
            wide: false,
        })
    }

    fn data_symbol(&self, _address: u64) -> Option<(u64, String)> {
        None
    }
}

fn record(address: u64, bytes: &str, flow: &str, successors: &[u64]) -> InstructionRecord {
    InstructionRecord {
        address,
        size: (bytes.len() / 2) as u32,
        bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
        text: String::new(),
        flow: flow.to_owned().into(),
        successors: successors.into(),
        thumb_it: None,
        jump_table: None,
        go_call: None,
        pe_import: None,
        xbe_kernel_import: None,
    }
}

/// One block of straight-line code from `entry`, the last instruction a
/// return; `call_targets` are the direct calls' targets in order.
fn graph(
    format: &str,
    architecture: &str,
    entry: u64,
    code: &[(&str, &str)],
    call_targets: &[u64],
) -> FunctionGraph {
    let mut graph = crate::decompile::macho_cleanup::tests::fixture();
    graph.format = format.to_owned();
    graph.architecture = architecture.to_owned();
    graph.entry = entry;
    graph.status = AnalysisStatus::Complete;
    graph.exception_cleanup = None;
    graph.warnings = Vec::new();
    let mut address = entry;
    let mut instructions = Vec::new();
    for (index, &(bytes, flow)) in code.iter().enumerate() {
        let next = address + (bytes.len() / 2) as u64;
        let successors: Vec<u64> = if index + 1 < code.len() {
            vec![next]
        } else {
            Vec::new()
        };
        instructions.push(record(address, bytes, flow, &successors));
        address = next;
    }
    graph.instruction_count = instructions.len();
    graph.limits.max_instructions = 64;
    graph.call_targets = call_targets.to_vec();
    graph.blocks = vec![Block {
        start: entry,
        instructions,
        successors: smallvec::SmallVec::new(),
    }];
    graph
}

fn text(
    graph: &FunctionGraph,
    source: &dyn CalleeSource,
    profile: &'static profile::SemanticProfile,
) -> String {
    pipeline::run_with(graph, &Context::for_profile(profile), source)
        .decompilation
        .text()
}

/// PE x86-64: `lea rax, [rip+..]` of an import thunk stored to a global,
/// and `lea rcx, [rip+..]` of writable data passed to a call.
fn pe_graph() -> FunctionGraph {
    graph(
        "pe",
        "x86_64",
        0x1_4000_1000,
        &[
            ("4883ec28", "next"),       // sub rsp, 0x28
            ("488d05953c0000", "next"), // lea rax, [rip+0x3c95] -> 0x140004ca0
            ("48890566430000", "next"), // mov [rip+0x4366], rax -> 0x140005378
            ("488d0de7440000", "next"), // lea rcx, [rip+0x44e7] -> 0x140005500
            ("e8e20f0000", "call"),     // call 0x140002000
            ("4883c428", "next"),       // add rsp, 0x28
            ("c3", "return"),
        ],
        &[0x1_4000_2000],
    )
}

fn pe_image() -> Image {
    Image {
        format: "pe",
        architecture: "x86_64",
        functions: vec![(0x1_4000_2000, "RtlEnterCriticalSection")],
        addresses: vec![(
            0x1_4000_4ca0,
            AddressName::ImportThunk("DebugBreak".to_owned()),
        )],
        data: vec![(0x1_4000_5000, 0x1_4000_6000)],
        ..Image::default()
    }
}

#[test]
fn an_import_thunk_prints_its_import_and_data_prints_as_a_global() {
    let graph = pe_graph();
    let image = pe_image();
    // The names layer's own text, which the profile before the use-types
    // layer still prints: the thunk's address stored as an integer.
    let named = text(&graph, &image, profile::before_use_types());
    assert!(
        named.contains("extern uint64_t g_140005378;")
            && named
                .contains("g_140005378 = (uint64_t)DebugBreak /* 0x140004ca0, import thunk */;"),
        "{named}"
    );
    let output = pipeline::run_with(&graph, &Context::for_profile(profile::current()), &image);
    let printed = output.decompilation.text();
    // The use-types layer: a global only stored a function's address is a
    // code pointer, given the same name without the integer cast.
    assert!(
        printed.contains("extern code_ptr_t g_140005378;")
            && printed.contains("g_140005378 = DebugBreak /* 0x140004ca0, import thunk */;"),
        "{printed}"
    );
    assert!(
        printed.contains("RtlEnterCriticalSection(&g_140005500"),
        "{printed}"
    );
    // Each is one token naming the constant's address, assumed.
    let constants = &output.emitted.as_ref().unwrap().calls.constants;
    assert_eq!((constants.stats.strings, constants.stats.names), (0, 2));
    let token = output
        .decompilation
        .lines
        .iter()
        .flat_map(|line| {
            line.tokens.iter().filter(move |token| {
                line.text
                    .get(token.start as usize..(token.start + u32::from(token.len)) as usize)
                    == Some("&g_140005500")
            })
        })
        .next()
        .expect("a token for the data address");
    assert_eq!(token.kind, TokenKind::Global);
    assert_eq!(
        token.entity,
        Some(EntityRef::Address {
            address: 0x1_4000_5500
        })
    );
    // The profile before the layer keeps both addresses, byte for byte.
    let before = text(&graph, &image, profile::before_names());
    assert!(before.contains("= 0x140004ca0;"), "{before}");
    assert!(
        before.contains("RtlEnterCriticalSection(0x140005500"),
        "{before}"
    );
    assert_eq!(
        before,
        text(
            &graph,
            &image,
            profile::without_names(profile::before_return_types())
        )
    );
    // A source that knows nothing of the addresses keeps them too.
    let unknown = Image {
        addresses: Vec::new(),
        data: Vec::new(),
        ..pe_image()
    };
    let printed = text(&graph, &unknown, profile::current());
    assert!(printed.contains("= 0x140004ca0;"), "{printed}");
}

#[test]
fn a_32_bit_immediate_stays_a_number_and_a_landing_is_an_inferred_start() {
    // ELF x86-64 loaded at zero: `mov edi, 0x6010` holds a number that
    // happens to fall in mapped data; `lea rsi` computes 0x6000; `lea rdx`
    // computes 0x2100, which starts with `endbr64`.
    let graph = graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("4883ec08", "next"),       // sub rsp, 8
            ("bf10600000", "next"),     // mov edi, 0x6010
            ("488d35f04f0000", "next"), // lea rsi, [rip+0x4ff0] -> 0x6000
            ("488d15e9100000", "next"), // lea rdx, [rip+0x10e9] -> 0x2100
            ("e8e40f0000", "call"),     // call 0x2000
            ("4883c408", "next"),       // add rsp, 8
            ("c3", "return"),
        ],
        &[0x2000],
    );
    let image = Image {
        format: "elf",
        architecture: "x86_64",
        functions: vec![(0x2000, "register_handler")],
        addresses: vec![(0x2100, AddressName::Landing)],
        data: vec![(0x6000, 0x7000)],
        ..Image::default()
    };
    let printed = text(&graph, &image, profile::current());
    assert!(
        printed
            .contains("register_handler(0x6010, &g_6000, sub_2100 /* inferred function start */"),
        "{printed}"
    );
    let before = text(&graph, &image, profile::before_names());
    assert!(
        before.contains("register_handler(0x6010, 0x6000, 0x2100"),
        "{before}"
    );
}

#[test]
fn data_the_code_only_loads_through_is_named_inside_the_access() {
    // ELF x86-64: a 128-bit load from computed data copied to `[rdi]`.
    let graph = graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("0f1005f91f0000", "next"), // movups xmm0, [rip+0x1ff9] -> 0x3000
            ("0f1107", "next"),         // movups [rdi], xmm0
            ("c3", "return"),
        ],
        &[],
    );
    let image = Image {
        format: "elf",
        architecture: "x86_64",
        data: vec![(0x3000, 0x4000)],
        ..Image::default()
    };
    let printed = text(&graph, &image, profile::current());
    assert!(printed.contains("*(uint128_t*)&g_3000"), "{printed}");
    assert!(!printed.contains("0x3000"), "{printed}");
    let before = text(&graph, &image, profile::before_names());
    assert!(before.contains("*(uint128_t*)0x3000"), "{before}");
    // Code is not data: the address stays a number.
    let code = Image {
        data: Vec::new(),
        ..image
    };
    let printed = text(&graph, &code, profile::current());
    assert!(printed.contains("*(uint128_t*)0x3000"), "{printed}");
}

#[test]
fn a_constant_cfstring_prints_as_cfstr() {
    let graph = graph(
        "macho",
        "aarch64",
        0x1000,
        &[
            ("fd7bbfa9", "next"), // stp x29, x30, [sp, #-16]!
            ("000000d0", "next"), // adrp x0, 0x3000
            ("00400091", "next"), // add x0, x0, #0x10
            ("fd030094", "call"), // bl 0x2000
            ("fd7bc1a8", "next"), // ldp x29, x30, [sp], #16
            ("c0035fd6", "return"),
        ],
        &[0x2000],
    );
    let image = Image {
        format: "macho",
        architecture: "aarch64",
        functions: vec![(0x2000, "CFShow")],
        addresses: vec![(0x3010, AddressName::CfString(b"Say \"hi\"".to_vec()))],
        ..Image::default()
    };
    let printed = text(&graph, &image, profile::current());
    assert!(
        printed.contains("CFShow(CFSTR(\"Say \\\"hi\\\"\") /* 0x3010 */"),
        "{printed}"
    );
    assert!(text(&graph, &image, profile::before_names()).contains("CFShow(0x3010"));
}

/// ELF x86-64: `lea rdi, [rip+..]` of a one-character `.rodata` string
/// passed to a call.
fn short_string_graph() -> FunctionGraph {
    graph(
        "elf",
        "x86_64",
        0x1000,
        &[
            ("4883ec08", "next"),       // sub rsp, 8
            ("488d3df61f0000", "next"), // lea rdi, [rip+0x1ff6] -> 0x3001
            ("e8f00f0000", "call"),     // call 0x2000
            ("4883c408", "next"),       // add rsp, 8
            ("c3", "return"),
        ],
        &[0x2000],
    )
}

#[test]
fn a_short_string_a_char_pointer_parameter_takes_prints_as_its_literal() {
    let graph = short_string_graph();
    let image = Image {
        format: "elf",
        architecture: "x86_64",
        functions: vec![(0x2000, "puts")],
        data: vec![(0x3000, 0x4000)],
        rodata: Some((0x3000, b"\0.\0John\0".to_vec())),
        prototyped: true,
        ..Image::default()
    };
    let printed = text(&graph, &image, profile::current());
    assert!(printed.contains("puts(\".\" /* 0x3001 */)"), "{printed}");
    // The constant-literal rules alone leave so short a run an address.
    let before = text(&graph, &image, profile::before_names());
    assert!(before.contains("puts(0x3001)"), "{before}");
    // Without the prototype the address is only data.
    let unprototyped = Image {
        prototyped: false,
        ..image
    };
    let printed = text(&graph, &unprototyped, profile::current());
    assert!(printed.contains("puts(&g_3001"), "{printed}");
    // The tail a linker shares of a longer string (`"x."`) is a string.
    let tail = Image {
        rodata: Some((0x3000, b"x.\0John\0".to_vec())),
        prototyped: true,
        ..unprototyped
    };
    let printed = text(&graph, &tail, profile::current());
    assert!(printed.contains("puts(\".\" /* 0x3001 */)"), "{printed}");
    // After a byte that is not text, it is only data.
    let binary = Image {
        rodata: Some((0x3000, b"\x90.\0John\0".to_vec())),
        ..tail
    };
    let printed = text(&graph, &binary, profile::current());
    assert!(printed.contains("puts(&g_3001"), "{printed}");
}

/// ELF64 x86-64 executable: `code` R+X at 0x1000 (file 0x1000) and 0x1000
/// bytes R+W at 0x800000 (file after the code), no sections.
fn elf_image(code: &[u8]) -> crate::image::Image {
    const DATA: u64 = 0x80_0000;
    let data_offset = 0x1000 + code.len().next_multiple_of(0x1000);
    let mut bytes = vec![0_u8; data_offset + 0x1000];
    let put = |bytes: &mut Vec<u8>, at: usize, value: &[u8]| {
        bytes[at..at + value.len()].copy_from_slice(value);
    };
    put(&mut bytes, 0, b"\x7fELF\x02\x01\x01");
    put(&mut bytes, 16, &2_u16.to_le_bytes());
    put(&mut bytes, 18, &62_u16.to_le_bytes());
    put(&mut bytes, 20, &1_u32.to_le_bytes());
    put(&mut bytes, 24, &0x1000_u64.to_le_bytes());
    put(&mut bytes, 32, &64_u64.to_le_bytes());
    put(&mut bytes, 52, &64_u16.to_le_bytes());
    put(&mut bytes, 54, &56_u16.to_le_bytes());
    put(&mut bytes, 56, &2_u16.to_le_bytes());
    for (index, (flags, offset, address, size)) in [
        (5_u32, 0x1000_u64, 0x1000_u64, code.len() as u64),
        (6, data_offset as u64, DATA, 0x1000),
    ]
    .into_iter()
    .enumerate()
    {
        let at = 64 + index * 56;
        put(&mut bytes, at, &1_u32.to_le_bytes());
        put(&mut bytes, at + 4, &flags.to_le_bytes());
        for (field, value) in [offset, address, address, size, size, 0x1000]
            .into_iter()
            .enumerate()
        {
            put(&mut bytes, at + 8 + field * 8, &value.to_le_bytes());
        }
    }
    put(&mut bytes, 0x1000, code);
    let path = std::env::temp_dir().join(format!(
        "zword-names-landings-{}-{}.elf",
        std::process::id(),
        code.len()
    ));
    std::fs::write(&path, &bytes).unwrap();
    let image = crate::image::Image::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    image
}

/// The scan reads the whole of a code segment larger than one read of code
/// (64 KiB), a landing across two reads included.
#[test]
fn the_landing_scan_reads_every_window_of_a_large_segment() {
    let mut code = vec![0x90_u8; 0x30000];
    let endbr64 = [0xf3, 0x0f, 0x1e, 0xfa];
    for at in [0x10, 0xfffe, 0x2_0000 - 1, 0x2_f000] {
        code[at..at + 4].copy_from_slice(&endbr64);
    }
    let image = elf_image(&code);
    let book = AddressBook::build(&image, &[], &[(0x1000 + 0x2_e000, 0x1000 + 0x2_f000)]);
    assert!(book.landings_complete);
    // A section of no instructions in the code segment is data.
    assert_eq!(book.lookup(0x1000 + 0x2_e010), Some(AddressName::Data));
    assert_eq!(book.lookup(0x1000 + 0x2_d010), None);
    assert_eq!(
        book.landings,
        vec![
            0x1010,
            0x1000 + 0xfffe,
            0x1000 + 0x2_0000 - 1,
            0x1000 + 0x2_f000
        ]
    );
    assert_eq!(book.lookup(0x1000 + 0x2_f000), Some(AddressName::Landing));
    assert_eq!(book.lookup(0x1000 + 0x2_f004), None);
    assert_eq!(book.lookup(0x80_0010), Some(AddressName::Data));
}

#[test]
fn the_address_book_answers_data_landings_and_cf_strings() {
    let mut book = AddressBook {
        data: vec![(0x5000, 0x6000), (0x8000, 0x8100)],
        landings: vec![0x1100, 0x1200],
        ..AddressBook::default()
    };
    book.cf_strings.insert(0x8010, b"key".to_vec());
    assert_eq!(book.lookup(0x5000), Some(AddressName::Data));
    assert_eq!(book.lookup(0x5fff), Some(AddressName::Data));
    assert_eq!(book.lookup(0x6000), None);
    assert_eq!(book.lookup(0x4fff), None);
    assert_eq!(book.lookup(0x1100), Some(AddressName::Landing));
    assert_eq!(book.lookup(0x1104), None);
    assert_eq!(
        book.lookup(0x8010),
        Some(AddressName::CfString(b"key".to_vec()))
    );
    assert_eq!(book.lookup(0x8020), Some(AddressName::Data));
}

#[test]
fn hex_bytes_decode_and_reject_odd_or_bad_text() {
    assert_eq!(decode_hex("488d05"), Some(vec![0x48, 0x8d, 0x05]));
    assert_eq!(decode_hex("488"), None);
    assert_eq!(decode_hex("zz"), None);
}

fn pe_slice_call_graph(target: u64, len: u32) -> FunctionGraph {
    let disp = (target as i64 - 0x1_4000_100b_i64) as i32;
    let mut lea = String::from("488d0d");
    for byte in disp.to_le_bytes() {
        lea.push_str(&format!("{byte:02x}"));
    }
    let mut mov = String::from("ba");
    for byte in len.to_le_bytes() {
        mov.push_str(&format!("{byte:02x}"));
    }
    graph(
        "pe",
        "x86_64",
        0x1_4000_1000,
        &[
            ("4883ec28", "next"),   // sub rsp, 0x28
            (&lea, "next"),         // lea rcx, [rip + disp] -> target
            (&mov, "next"),         // mov edx, len
            ("e8eb0f0000", "call"), // call 0x140002000
            ("4883c428", "next"),   // add rsp, 0x28
            ("c3", "return"),
        ],
        &[0x1_4000_2000],
    )
}

#[test]
fn length_sliced_packed_rodata_strings_print_as_literals() {
    let rodata = b"xtokenkeypassbearercredential!".to_vec();
    let image = Image {
        format: "pe",
        architecture: "x86_64",
        data: vec![(0x1_4000_5000, 0x1_4000_6000)],
        rodata: Some((0x1_4000_5000, rodata)),
        ..Image::default()
    };
    for (offset, len, expected) in [
        (1_u64, 5_u32, "\"token\""),
        (6, 3, "\"key\""),
        (9, 4, "\"pass\""),
        (13, 6, "\"bearer\""),
        (19, 10, "\"credential\""),
    ] {
        let addr = 0x1_4000_5000 + offset;
        let g = pe_slice_call_graph(addr, len);
        let printed = text(&g, &image, profile::current());
        assert!(
            printed.contains(&format!("{expected} /* {addr:#x} */, {len:#x}"))
                || printed.contains(&format!("{expected} /* {addr:#x} */, {len}")),
            "expected {expected} for {addr:#x} len {len}, got:\n{printed}"
        );
        let before = text(&g, &image, profile::before_sliced_strings());
        assert!(
            before.contains(&format!("&g_{addr:x}")),
            "profile before sliced_strings must keep &g_{addr:x}, got:\n{before}"
        );
    }
}

#[test]
fn length_sliced_string_overrides_truncated_pool_but_keeps_short_c_strings() {
    // 1. Packed pool starting after NUL that exceeds MAX_SHOWN_CHARS (truncated).
    let mut pool = vec![0_u8];
    pool.extend_from_slice(b"token");
    pool.extend(std::iter::repeat_n(b'A', 240));
    pool.push(0);
    let image = Image {
        format: "pe",
        architecture: "x86_64",
        data: vec![(0x1_4000_5000, 0x1_4000_6000)],
        rodata: Some((0x1_4000_5000, pool)),
        ..Image::default()
    };
    let g = pe_slice_call_graph(0x1_4000_5001, 5);
    let printed = text(&g, &image, profile::current());
    assert!(printed.contains("\"token\" /* 0x140005001 */"), "{printed}");
    assert!(!printed.contains("truncated"), "{printed}");

    // 2. Normal short NUL-terminated C string passed alongside a smaller count
    //    (e.g. add_item("washer", 5)): must stay "washer", never "washe".
    let c_rodata = b"\0washer\0".to_vec();
    let c_image = Image {
        format: "pe",
        architecture: "x86_64",
        data: vec![(0x1_4000_5000, 0x1_4000_6000)],
        rodata: Some((0x1_4000_5000, c_rodata)),
        ..Image::default()
    };
    let g2 = pe_slice_call_graph(0x1_4000_5001, 5);
    let printed2 = text(&g2, &c_image, profile::current());
    assert!(
        printed2.contains("\"washer\" /* 0x140005001 */"),
        "{printed2}"
    );
}

#[test]
fn length_sliced_string_rejects_binary_data_and_memchr() {
    // Binary bytes and embedded NUL stay &g_<addr>.
    let rodata = b"\x01\x02\x03\x04ab\x00de\xc3\xa9a".to_vec();
    let image = Image {
        format: "pe",
        architecture: "x86_64",
        data: vec![(0x1_4000_5000, 0x1_4000_6000)],
        rodata: Some((0x1_4000_5000, rodata)),
        ..Image::default()
    };
    for (offset, len) in [(0_u64, 4_u32), (4, 5), (9, 3)] {
        let addr = 0x1_4000_5000 + offset;
        let g = pe_slice_call_graph(addr, len);
        let printed = text(&g, &image, profile::current());
        assert!(
            printed.contains(&format!("&g_{addr:x}")),
            "expected &g_{addr:x} for binary/non-ASCII short slice, got:\n{printed}"
        );
    }

    // memchr(ptr, ch, len) passes a byte value in the second argument, not a length.
    let packed = Image {
        format: "pe",
        architecture: "x86_64",
        functions: vec![(0x1_4000_2000, "memchr")],
        data: vec![(0x1_4000_5000, 0x1_4000_6000)],
        rodata: Some((0x1_4000_5000, b"xtokeny".to_vec())),
        ..Image::default()
    };
    let g = pe_slice_call_graph(0x1_4000_5001, 5);
    let printed = text(&g, &packed, profile::current());
    assert!(printed.contains("&g_140005001"), "{printed}");
}

#[test]
fn length_sliced_string_rejects_inconsistent_lengths_across_calls() {
    // Load 0x140005001 into rbx, call helper(rbx, 5), then call helper(rbx, 3).
    // 0x140001000: 48 83 ec 28          sub rsp, 0x28
    // 0x140001004: 48 8d 1d f6 3f 00 00 lea rbx, [rip+0x3ff6] -> 0x140005001
    // 0x14000100b: 48 89 d9             mov rcx, rbx
    // 0x14000100e: ba 05 00 00 00       mov edx, 5
    // 0x140001013: e8 e8 0f 00 00       call 0x140002000
    // 0x140001018: 48 89 d9             mov rcx, rbx
    // 0x14000101b: ba 03 00 00 00       mov edx, 3
    // 0x140001020: e8 db 0f 00 00       call 0x140002000
    // 0x140001025: 48 83 c4 28          add rsp, 0x28
    // 0x140001029: c3                   ret
    let g = graph(
        "pe",
        "x86_64",
        0x1_4000_1000,
        &[
            ("4883ec28", "next"),
            ("488d1df63f0000", "next"),
            ("4889d9", "next"),
            ("ba05000000", "next"),
            ("e8e80f0000", "call"),
            ("4889d9", "next"),
            ("ba03000000", "next"),
            ("e8db0f0000", "call"),
            ("4883c428", "next"),
            ("c3", "return"),
        ],
        &[0x1_4000_2000, 0x1_4000_2000],
    );
    let image = Image {
        format: "pe",
        architecture: "x86_64",
        data: vec![(0x1_4000_5000, 0x1_4000_6000)],
        rodata: Some((0x1_4000_5000, b"xtokeny".to_vec())),
        ..Image::default()
    };
    let printed = text(&g, &image, profile::current());
    assert!(printed.contains("&g_140005001"), "{printed}");
}
