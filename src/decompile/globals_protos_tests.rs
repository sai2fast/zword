//! Globals, data symbols and prototypes under the use-types layer
//! (`PassSet::USE_TYPES`, profile bit 37), second round: code-pointer
//! globals, Mach-O import pointer slots, Darwin's stack canary, loads of
//! constant data and documented declarations. Each case is a synthetic
//! function printed under the dispatcher before the layer and under
//! `current()`; the expected text is worked out from the listing beside
//! the case.

use super::calls::CalleeSource;
use super::emit::tests::{check_citations, side};
use super::literals::{ImportPointer, LiteralSource, StringWindow};
use super::pipeline::{self, Output};
use super::profile::{self, SemanticProfile};
use super::ssa_build::tests::{
    absolute, based, block, branch, compare, constant, function, load, location, memory, read,
    store, write,
};
use crate::ir::{Effect, FunctionIr, Value};

const LIBSYSTEM: &str = "/usr/lib/libSystem.B.dylib";

/// An image whose tables name function starts, bind `__got` entries and
/// hold constant data.
#[derive(Default)]
struct Image {
    /// Function starts no table names: printed `sub_<address>`.
    starts: Vec<u64>,
    /// The bound `__got` entries, by slot.
    imports: Vec<(u64, ImportPointer)>,
    /// `(address, bits, value)` of constant data.
    constants: Vec<(u64, u16, u64)>,
}

impl LiteralSource for Image {
    fn string_window(&self, _address: u64, _max: usize) -> Option<StringWindow> {
        None
    }

    fn data_symbol(&self, _address: u64) -> Option<(u64, String)> {
        None
    }

    fn import_pointer(&self, slot: u64) -> Option<&ImportPointer> {
        self.imports
            .iter()
            .find(|import| import.0 == slot)
            .map(|import| &import.1)
    }

    fn read_only_value(&self, address: u64, bits: u16) -> Option<u128> {
        self.constants
            .iter()
            .find(|constant| constant.0 == address && constant.1 == bits)
            .map(|constant| u128::from(constant.2))
    }
}

impl CalleeSource for Image {
    fn function_start(&self, address: u64) -> Option<(String, bool)> {
        self.starts
            .contains(&address)
            .then(|| (format!("sub_{address:x}"), false))
    }

    fn constant_literals(&self) -> Option<&dyn LiteralSource> {
        Some(self)
    }

    fn address_name(&self, address: u64) -> Option<super::names::AddressName> {
        // The slots and the globals of the cases lie in mapped data: a
        // Mach-O image below 0x800000, a PE image at 0x140000000.
        let mapped = (0x10_0000..0x80_0000).contains(&address)
            || (0x1_4000_0000..0x1_4100_0000).contains(&address);
        (mapped && !self.starts.contains(&address)).then_some(super::names::AddressName::Data)
    }
}

/// A `__got` entry at `slot` bound to the import `raw` of `library`.
fn bound(slot: u64, raw: &str, library: &str) -> (u64, ImportPointer) {
    (
        slot,
        ImportPointer {
            name: raw.strip_prefix('_').unwrap_or(raw).to_owned(),
            raw: raw.to_owned(),
            library: Some(library.to_owned()),
        },
    )
}

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

fn decompile(
    ir: &FunctionIr,
    format: &str,
    image: &Image,
    dispatcher: &'static SemanticProfile,
) -> Output {
    let options = super::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    pipeline::native(
        ir.clone(),
        Some(side(format, "x86_64")),
        dispatcher,
        &options,
        image,
    )
}

/// The text before the layer and with it.
fn texts(name: &str, ir: &FunctionIr, format: &str, image: &Image) -> (String, String) {
    let before = decompile(ir, format, image, profile::before_use_types_alone());
    let after = decompile(ir, format, image, profile::current_alone());
    assert!(after.profile.has_use_types());
    assert!(!before.profile.has_use_types());
    check_citations(name, &after);
    (before.decompilation.text(), after.decompilation.text())
}

fn has(text: &str, line: &str) {
    assert!(
        text.lines().any(|candidate| candidate.trim() == line),
        "missing `{line}` in:\n{text}"
    );
}

// --- G2: code-pointer globals -------------------------------------------------

/// Globals that are only stored functions' addresses hold code pointers:
/// they are declared `code_ptr_t` and each store gives the function
/// designator, the same 64 bits the cast to `uint64_t` gave (notepad's
/// 0x140001500).
#[test]
fn globals_stored_only_function_addresses_are_code_pointers() {
    let image = Image {
        starts: vec![0x1_4000_5460, 0x1_4000_8f80],
        ..Image::default()
    };
    let ir = function(vec![block(
        0,
        &[],
        vec![
            store(absolute(0x1_4003_53a0), constant(0x1_4000_5460)),
            store(absolute(0x1_4003_5398), constant(0x1_4000_8f80)),
            write("rax", constant(0)),
            ret(),
        ],
    )]);
    let (before, after) = texts("code-pointers", &ir, "pe", &image);
    has(&before, "g_1400353a0 = (uint64_t)sub_140005460;");
    has(&after, "extern code_ptr_t g_1400353a0, g_140035398;");
    has(&after, "g_1400353a0 = sub_140005460;");
    has(&after, "g_140035398 = sub_140008f80;");
    assert!(!after.contains("(uint64_t)sub_"), "{after}");
    assert!(!after.contains("uint64_t g_"), "{after}");
}

/// A global the function also loads keeps its width-only type and the
/// cast: what the load's readers do with the value is not a code
/// pointer's use.
#[test]
fn a_global_also_loaded_is_no_code_pointer() {
    let image = Image {
        starts: vec![0x1_4000_5460],
        ..Image::default()
    };
    let ir = function(vec![block(
        0,
        &[],
        vec![
            store(absolute(0x1_4003_53a0), constant(0x1_4000_5460)),
            write("rax", load(absolute(0x1_4003_53a0))),
            ret(),
        ],
    )]);
    let (_, after) = texts("code-pointer-loaded", &ir, "pe", &image);
    assert!(!after.contains("code_ptr_t"), "{after}");
    has(&after, "g_1400353a0 = (uint64_t)sub_140005460;");
}

/// A global stored a function's address and a number is no code pointer.
#[test]
fn a_global_stored_a_number_too_is_no_code_pointer() {
    let image = Image {
        starts: vec![0x1_4000_5460],
        ..Image::default()
    };
    let ir = function(vec![
        block(
            0,
            &[0x20, 3],
            vec![
                compare(read("rcx"), constant(0)),
                branch(0x20, Some("ne")),
                store(absolute(0x1_4003_53a0), constant(0x1_4000_5460)),
            ],
        ),
        block(3, &[], vec![write("rax", constant(0)), ret()]),
        block(
            0x20,
            &[],
            vec![
                store(absolute(0x1_4003_53a0), constant(7)),
                write("rax", constant(0)),
                ret(),
            ],
        ),
    ]);
    let (_, after) = texts("code-pointer-number", &ir, "pe", &image);
    assert!(!after.contains("code_ptr_t"), "{after}");
}

// --- G5: import pointer slots and Darwin's stack canary ----------------------

const GOT_LOG: u64 = 0x3e_3de8;
const GOT_ALLOCATOR: u64 = 0x3e_3e38;
const GOT_GUARD: u64 = 0x3e_3dc8;

fn darwin() -> Image {
    Image {
        imports: vec![
            bound(GOT_LOG, "__os_log_default", LIBSYSTEM),
            bound(
                GOT_ALLOCATOR,
                "_kCFAllocatorDefault",
                "/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation",
            ),
            bound(GOT_GUARD, "___stack_chk_guard", LIBSYSTEM),
        ],
        ..Image::default()
    }
}

/// A load of a `__got` entry the loader binds to an import is the import's
/// address: returned, it takes the integer cast a data symbol's address
/// takes, and the slot is no global of the text.
#[test]
fn a_load_of_a_bound_got_entry_is_the_imports_address() {
    let ir = function(vec![block(
        0,
        &[],
        vec![write("rax", load(absolute(GOT_LOG))), ret()],
    )]);
    let (before, after) = texts("got-value", &ir, "macho", &darwin());
    has(&before, "extern uint64_t g_3e3de8;");
    has(&before, "return g_3e3de8;");
    has(
        &after,
        "return (uint64_t)&_os_log_default /* 0x3e3de8, import pointer */;",
    );
    assert!(!after.contains("g_3e3de8"), "{after}");
}

/// A read through the pointer a `__got` entry holds reads the import: the
/// address takes no cast where it is only read through.
#[test]
fn a_read_through_a_got_entry_reads_the_import() {
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rax", load(absolute(GOT_ALLOCATOR))),
            write("rax", load(based("rax", 0))),
            ret(),
        ],
    )]);
    let (before, after) = texts("got-read", &ir, "macho", &darwin());
    assert!(before.contains("g_3e3e38"), "{before}");
    has(
        &after,
        "return *(uint64_t*)&kCFAllocatorDefault /* 0x3e3e38, import pointer */;",
    );
    assert!(!after.contains("g_3e3e38"), "{after}");
}

/// A slot no import is bound to keeps its name.
#[test]
fn a_slot_without_a_binding_stays_a_global() {
    let ir = function(vec![block(
        0,
        &[],
        vec![write("rax", load(absolute(0x3e_3df0))), ret()],
    )]);
    let (before, after) = texts("got-unbound", &ir, "macho", &darwin());
    assert_eq!(before, after);
}

/// A function protected by Darwin's stack guard: the prologue copies
/// `*___stack_chk_guard` (read through its `__got` entry) to `rsp - 0x10`,
/// the body stores `rdi` to a global, and the epilogue compares the copy
/// with the guard again, going to a block that stores 1 (where
/// `__stack_chk_fail` would be called) when they differ.
fn darwin_protected(slot: u64) -> FunctionIr {
    function(vec![
        block(
            0,
            &[0x20, 9],
            vec![
                write("rax", load(absolute(slot))),
                write("rax", load(based("rax", 0))),
                store(based("rsp", -0x10), read("rax")),
                store(absolute(0x41_d000), read("rdi")),
                write("rdx", load(based("rsp", -0x10))),
                write("rcx", load(absolute(slot))),
                write("rcx", load(based("rcx", 0))),
                compare(read("rdx"), read("rcx")),
                branch(0x20, Some("ne")),
            ],
        ),
        block(9, &[], vec![write("rax", constant(5)), ret()]),
        block(
            0x20,
            &[],
            vec![
                store(absolute(0x41_d008), constant(1)),
                write("rax", constant(0)),
                ret(),
            ],
        ),
    ])
}

/// Darwin's canary check is folded like the one at `fs:0x28`: under the
/// stated assumption that the canary is intact the comparison is known,
/// the branch to the failure block goes, and the copy is not shown.
#[test]
fn an_intact_darwin_canary_check_is_folded() {
    let ir = darwin_protected(GOT_GUARD);
    let (before, after) = texts("darwin-canary", &ir, "macho", &darwin());
    assert!(before.contains("g_3e3dc8"), "{before}");
    assert!(before.contains("g_41d008 = 1;"), "{before}");
    assert!(
        after.starts_with(
            "// assumes: the stack canary __stack_chk_guard is intact: its copy in the frame and its checks are not shown\n"
        ),
        "{after}"
    );
    has(&after, "g_41d000 = rdi;");
    has(&after, "return 5;");
    assert!(!after.contains("g_41d008"), "{after}");
    assert!(!after.contains("stack_chk_guard)"), "{after}");
    assert!(!after.contains("rsp"), "{after}");
}

/// AArch64 keeps the reloaded copy in a register up to the call of
/// `__stack_chk_fail`, which then reads it as a candidate argument: a
/// reader in the block only the failing arm reaches is no reader, and the
/// check is folded.
#[test]
fn a_reload_read_only_where_the_check_fails_is_still_folded() {
    let mut ir = darwin_protected(GOT_GUARD);
    ir.blocks[2] = block(
        0x20,
        &[],
        vec![
            store(absolute(0x41_d008), read("rdx")),
            write("rax", constant(0)),
            ret(),
        ],
    );
    let (before, after) = texts("darwin-canary-fail-reader", &ir, "macho", &darwin());
    assert!(before.contains("g_41d008 = "), "{before}");
    assert!(
        after.contains("the stack canary __stack_chk_guard is intact"),
        "{after}"
    );
    has(&after, "return 5;");
    assert!(!after.contains("g_41d008"), "{after}");
    assert!(!after.contains("rsp"), "{after}");
}

/// A reload read where the check passes keeps every check: the text shows
/// the canary, and says nothing of an assumption.
#[test]
fn a_darwin_reload_read_elsewhere_keeps_the_check() {
    let mut ir = darwin_protected(GOT_GUARD);
    ir.blocks[1] = block(
        9,
        &[],
        vec![
            store(absolute(0x41_d010), read("rdx")),
            write("rax", constant(5)),
            ret(),
        ],
    );
    let (_, after) = texts("darwin-canary-read", &ir, "macho", &darwin());
    assert!(!after.contains("stack canary"), "{after}");
    assert!(after.contains("g_41d008 = 1;"), "{after}");
    assert!(
        after.contains("&__stack_chk_guard /* 0x3e3dc8, import pointer */"),
        "{after}"
    );
}

/// The same code reading another import's variable is no canary: nothing
/// is folded, and the text shows the comparison.
#[test]
fn a_copy_of_another_import_is_no_canary() {
    let ir = darwin_protected(GOT_ALLOCATOR);
    let (_, after) = texts("darwin-not-canary", &ir, "macho", &darwin());
    assert!(!after.contains("stack canary"), "{after}");
    assert!(after.contains("g_41d008 = 1;"), "{after}");
    assert!(
        after.contains("&kCFAllocatorDefault /* 0x3e3e38, import pointer */"),
        "{after}"
    );
}

/// A guard of the same name bound to another library is not libSystem's.
#[test]
fn a_guard_of_another_library_is_no_canary() {
    let image = Image {
        imports: vec![bound(
            GOT_GUARD,
            "___stack_chk_guard",
            "/usr/lib/libother.dylib",
        )],
        ..Image::default()
    };
    let ir = darwin_protected(GOT_GUARD);
    let (_, after) = texts("darwin-other-guard", &ir, "macho", &image);
    assert!(!after.contains("stack canary"), "{after}");
    assert!(after.contains("g_41d008 = 1;"), "{after}");
}

// --- G6: loads of constant data ----------------------------------------------

/// A load of constant data is the constant, at the load's width: the
/// 64-bit load gives the 64-bit value and a 32-bit load of the same
/// address the 32-bit one.
#[test]
fn a_load_of_constant_data_is_the_constant() {
    let image = Image {
        constants: vec![
            (0x2a_8858, 64, 0x1122_3344_0400_0100),
            (0x2a_8860, 32, 0x0400_0100),
        ],
        ..Image::default()
    };
    let ir = function(vec![block(
        0,
        &[],
        vec![
            store(absolute(0x41_d000), load(absolute(0x2a_8858))),
            Effect::Write {
                destination: location("rax", 0, 32),
                value: Value::Read {
                    location: Box::new(memory(absolute(0x2a_8860), 32)),
                },
                zero_extend_upper: true,
            },
            ret(),
        ],
    )]);
    let (before, after) = texts("constant-data", &ir, "macho", &image);
    assert!(before.contains("g_2a8858"), "{before}");
    has(&after, "g_41d000 = 0x1122334404000100;");
    has(&after, "return 0x4000100;");
    assert!(!after.contains("g_2a88"), "{after}");
}

/// A load the image's reader does not answer (writable data, a slot a
/// fixup writes, a value that reads as an address of the image) stays a
/// load.
#[test]
fn a_load_of_other_data_stays_a_load() {
    let image = Image {
        constants: vec![(0x2a_8858, 32, 7)],
        ..Image::default()
    };
    let ir = function(vec![block(
        0,
        &[],
        vec![write("rax", load(absolute(0x2a_8858))), ret()],
    )]);
    let (before, after) = texts("not-constant-data", &ir, "macho", &image);
    assert_eq!(before, after);
    has(&after, "return g_2a8858;");
}

// --- Recorded runs ----------------------------------------------------------

/// A sweep records the callee answers of its run and a later read replays
/// them: the import pointers and the constant data the layer reads are among
/// them, so the recorded run, the replay of its log after a round trip and
/// the direct decompile print one text.
#[test]
fn a_recorded_run_and_its_replay_print_what_the_direct_decompile_prints() {
    let mut image = darwin();
    image.constants = vec![(0x2a_8858, 64, 0x1122_3344_0400_0100)];
    // The canary case of `darwin_protected`, which also stores a constant
    // datum.
    let ir = function(vec![
        block(
            0,
            &[0x20, 9],
            vec![
                store(absolute(0x41_d010), load(absolute(0x2a_8858))),
                write("rax", load(absolute(GOT_GUARD))),
                write("rax", load(based("rax", 0))),
                store(based("rsp", -0x10), read("rax")),
                store(absolute(0x41_d000), read("rdi")),
                write("rdx", load(based("rsp", -0x10))),
                write("rcx", load(absolute(GOT_GUARD))),
                write("rcx", load(based("rcx", 0))),
                compare(read("rdx"), read("rcx")),
                branch(0x20, Some("ne")),
            ],
        ),
        block(9, &[], vec![write("rax", constant(5)), ret()]),
        block(
            0x20,
            &[],
            vec![
                store(absolute(0x41_d008), constant(1)),
                write("rax", constant(0)),
                ret(),
            ],
        ),
    ]);
    let dispatcher = profile::current();
    let direct = decompile(&ir, "macho", &image, dispatcher)
        .decompilation
        .text();
    assert!(
        direct.contains("stack canary __stack_chk_guard is intact"),
        "{direct}"
    );
    assert!(direct.contains("= 0x1122334404000100;"), "{direct}");

    let options = super::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    let recording = crate::decomp_store::Recording::new(&image);
    let recorded = pipeline::native(
        ir.clone(),
        Some(side("macho", "x86_64")),
        dispatcher,
        &options,
        &recording,
    );
    assert_eq!(recorded.decompilation.text(), direct);
    let log = recording.into_log();
    let bytes = log.encode_v2(0).expect("the log encodes");
    // Version 12: the log holds import-pointer and read-only-value answers.
    assert_eq!(bytes[0], 12);
    let replayed = crate::decomp_store::CalleeLog::decode(&bytes, 0).expect("the log decodes");
    assert_eq!(replayed, log);
    let replay = pipeline::native(
        ir,
        Some(side("macho", "x86_64")),
        dispatcher,
        &options,
        &replayed,
    );
    assert_eq!(replay.decompilation.text(), direct);
}
