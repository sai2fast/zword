//! Results of Thumb functions that no caller uses, over
//! `tests/fixtures/thumb_unread`. What is expected comes from `calls.S`, never
//! from zword's output.

use super::ThumbCalls;
use crate::analysis::{AnalysisProfile, FunctionGraph, Limits, analyze_function_with_profile};
use crate::decompile::callees::{self, CalleeNames};
use crate::decompile::calls::CalleeSource;
use crate::decompile::pipeline::{Context, run_with};
use crate::decompile::profile::{self, SemanticProfile};
use crate::decompile::return_uses::{UnreadResult, UnreadView};
use crate::image::Image;
use crate::strings::fixtures::{Scratch, write};
use std::sync::Arc;

const HARD: &[u8] = include_bytes!("../../../tests/fixtures/thumb_unread/hard.elf");
const SOFT: &[u8] = include_bytes!("../../../tests/fixtures/thumb_unread/soft.elf");

struct Code {
    _root: Scratch,
    image: Image,
    callees: Arc<CalleeNames>,
}

impl Code {
    fn new(file: &[u8]) -> Self {
        let root = Scratch::new("thumb-unread");
        let path = write(&root.0, file);
        let snapshot = crate::store::snapshot_input(&path, &root.0, 1 << 20).unwrap();
        let image = Image::open(&snapshot.path).unwrap();
        let callees = callees::for_binary(&root.0, &snapshot.binary_id, Some(&image));
        Self {
            _root: root,
            image,
            callees,
        }
    }

    fn entry(&self, name: &str) -> u64 {
        let symbols = self.image.function_symbols(1 << 16).unwrap().entries;
        let mut symbols = symbols.into_values();
        let found = symbols.find(|symbol| symbol.name.as_deref() == Some(name));
        found.unwrap_or_else(|| panic!("no symbol {name}")).address
    }

    /// How many calls the answer about the callers of a function names.
    fn unread(&self, name: &str) -> Option<usize> {
        let calls = ThumbCalls::build(&self.image)?;
        let found = calls.unread_result(&self.image, AnalysisProfile::Current, self.entry(name));
        found.map(|unread| unread.calls.len())
    }

    fn graph(&self, name: &str) -> FunctionGraph {
        let limits = Limits {
            max_instructions: 1024,
            max_blocks: 64,
        };
        let (entry, analysis) = (self.entry(name), AnalysisProfile::Current);
        analyze_function_with_profile(&self.image, entry, limits, analysis, None).unwrap()
    }

    fn text_with(
        &self,
        name: &str,
        profile: &'static SemanticProfile,
        callees: &dyn CalleeSource,
    ) -> String {
        let context = Context::for_profile(profile);
        let run = run_with(&self.graph(name), &context, callees);
        run.decompilation.text()
    }

    fn text(&self, name: &str) -> String {
        self.text_with(name, profile::current(), self.callees.as_ref())
    }
}

fn is_void(text: &str, name: &str) -> bool {
    let void = text.contains(&format!("void {name}("));
    let note = text.contains("the return value is not shown: every call in the image");
    assert_eq!(void, note, "{text}");
    void
}

#[test]
fn a_value_no_caller_can_use_is_no_result() {
    for file in [HARD, SOFT] {
        let code = Code::new(file);
        for (name, sites) in [
            ("u_plain", "(1 site)"),
            ("u_paths", "(1 site)"),
            ("u_twice", "(2 sites)"),
            ("u_loop", "(1 site)"),
            ("u_near", "(1 site)"),
        ] {
            let text = code.text(name);
            assert!(is_void(&text, name) && text.contains(sites), "{text}");
            let before = profile::arm32_outputs_027();
            let before = code.text_with(name, before, code.callees.as_ref());
            assert!(!is_void(&before, name), "{before}");
            assert!(before.contains(&format!("uint32_t {name}(")), "{before}");
        }
    }
}

#[test]
fn a_caller_that_may_use_a_register_keeps_the_result() {
    let code = Code::new(HARD);
    for name in [
        "n_uncalled",
        "n_r0",
        "n_r1",
        "n_r2",
        "n_r3",
        "n_r1_kept",
        "n_if",
        "n_path",
        "n_return",
        "n_call",
        "n_r2_call",
        "n_jump",
        "n_svc",
        "n_bkpt",
        "n_forever",
        "n_second",
        "n_many",
        "n_s0_read",
    ] {
        assert_eq!(code.unread(name), None, "{name}");
        assert!(!is_void(&code.text(name), name), "{name}");
    }
}

#[test]
fn another_way_into_a_function_keeps_the_result() {
    let code = Code::new(HARD);
    for name in [
        "n_fall",
        "n_word",
        "n_odd_word",
        "n_distance",
        "n_offset",
        "n_offset31",
        "n_movw",
        "n_near",
        "n_bytes",
        "n_table",
    ] {
        assert_eq!(code.unread(name), None, "{name}");
        assert!(!is_void(&code.text(name), name), "{name}");
    }
    // Whether a jump is the function's own is seen with its code.
    assert_eq!(code.unread("n_tail"), Some(1));
    assert!(!is_void(&code.text("n_tail"), "n_tail"));
}

#[test]
fn a_value_made_for_the_return_is_a_result() {
    let (hard, soft) = (Code::new(HARD), Code::new(SOFT));
    for name in ["n_made", "n_made_r1", "n_ends"] {
        for code in [&hard, &soft] {
            assert_eq!(code.unread(name), Some(1), "{name}");
            assert!(!is_void(&code.text(name), name), "{name}");
        }
    }
    // What it calls may leave a floating-point value in S0.
    for (code, void) in [(&hard, false), (&soft, true)] {
        assert_eq!(code.unread("h_calls"), Some(1));
        assert_eq!(is_void(&code.text("h_calls"), "h_calls"), void);
    }
    for name in ["n_s0", "n_s0_used"] {
        assert_eq!(hard.unread(name), Some(1), "{name}");
        assert!(!is_void(&hard.text(name), name), "{name}");
    }
}

/// The same file with some bytes of it changed, each time they occur.
fn patched(from: &[u8], to: &[u8]) -> Vec<u8> {
    let mut file = SOFT.to_vec();
    let places = |file: &[u8]| {
        let mut windows = file.windows(from.len());
        windows.position(|bytes| bytes == from)
    };
    assert!(places(&file).is_some());
    while let Some(at) = places(&file) {
        file[at..at + from.len()].copy_from_slice(to);
    }
    file
}

#[test]
fn an_image_that_does_not_show_all_its_callers_gives_no_answer() {
    assert_eq!(Code::new(SOFT).unread("u_plain"), Some(1));
    let mut shared = SOFT.to_vec();
    shared[16] = 3; // ET_DYN
    // The program header of the data: read and write, one page.
    let data = [6, 0, 0, 0, 0, 0x10, 0, 0];
    for (case, file) in [
        ("no executable", shared),
        ("no mapping symbols", patched(b"\0$t\0", b"\0$x\0")),
        ("a section of armlink", patched(b"\0.data\0", b"\0RW_IR\0")),
        ("the packed data of TI", patched(b"\0.data\0", b"\0.cinit")),
        (
            "data that is not readable",
            patched(&data, &[2, 0, 0, 0, 0, 0x10, 0, 0]),
        ),
        // `nop; bx lr` to `add r0, pc; bx lr`
        (
            "an address made from the PC",
            patched(&[0, 0xbf, 4, 0x30], &[0x78, 0x44, 4, 0x30]),
        ),
    ] {
        assert_eq!(Code::new(&file).unread("u_plain"), None, "{case}");
    }
}

/// The callers of a function of the image, which other images may call too.
struct Exported<'a>(&'a CalleeNames, bool);

impl CalleeSource for Exported<'_> {
    fn unread_result_viewed(&self, entry: u64, view: UnreadView) -> Option<Arc<UnreadResult>> {
        self.0.unread_result_viewed(entry, view)
    }

    fn exported_entry(&self, _: u64) -> bool {
        self.1
    }
}

#[test]
fn an_exported_function_keeps_the_result() {
    let code = Code::new(SOFT);
    for exported in [false, true] {
        let callees = Exported(&code.callees, exported);
        let text = code.text_with("u_plain", profile::current(), &callees);
        assert_eq!(text.contains("the return value is not shown"), !exported);
    }
}

#[test]
fn the_answers_of_a_recorded_run_give_the_same_text() {
    use crate::decomp_store::{CalleeLog, Recording};
    let code = Code::new(HARD);
    for name in [
        "u_plain",
        "n_r0",
        "n_tail",
        "n_made",
        "n_made_r1",
        "n_s0_used",
    ] {
        let graph = code.graph(name);
        let selected = profile::for_graph(profile::current(), &graph);
        let recording = Recording::for_profile(code.callees.as_ref(), selected);
        let direct = code.text_with(name, profile::current(), &recording);
        assert_eq!(direct, code.text(name), "{name}");
        let entry = code.entry(name);
        let log = recording.into_log().encode(entry).unwrap();
        let log = CalleeLog::decode_for_profile(&log, entry, selected.id, "arm", "elf").unwrap();
        let again = code.text_with(name, profile::current(), &log);
        assert_eq!(again, direct, "{name}");
    }
}
