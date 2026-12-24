//! What x87 code of a Delphi image prints as, from the bytes to the text.

use crate::analysis::{AnalysisProfile, Limits};
use crate::decompile::pipeline::{self, Context};
use crate::image::Image;

/// The text of a function made of `code`, in an image with the linker
/// version and section names of Borland Delphi, or without them.
pub(crate) fn text(code: &[u8], delphi: bool) -> String {
    text_at(code, delphi, 0x401000)
}

/// The text of the function at `address` in the image of `code` (see `text`).
pub(crate) fn text_at(code: &[u8], delphi: bool, address: u64) -> String {
    let bytes = crate::sweep::pe32_fixture::Pe32::new().finish(false);
    text_in(bytes, code, delphi, address)
}

/// `text` in an image that imports `name` from KERNEL32 through the slot
/// 0x402160.
pub(crate) fn text_importing(name: &str, code: &[u8], delphi: bool) -> String {
    let mut pe = crate::sweep::pe32_fixture::Pe32::new();
    pe.u32(0x2100, 0x2140);
    pe.u32(0x210c, 0x21c0);
    pe.u32(0x2110, 0x2160);
    pe.u32(0x2140, 0x2180);
    pe.u32(0x2160, 0x2180);
    pe.text(0x2182, name.as_bytes());
    pe.text(0x21c0, b"KERNEL32.dll");
    let mut bytes = pe.finish(false);
    // The import directory.
    let at = 0x80 + 24 + 96 + 8;
    bytes[at..at + 4].copy_from_slice(&0x2100u32.to_le_bytes());
    bytes[at + 4..at + 8].copy_from_slice(&0x28u32.to_le_bytes());
    text_in(bytes, code, delphi, 0x401000)
}

/// The image of `code` (see [`text`]).
pub(crate) fn delphi_image(code: &[u8]) -> Image {
    let bytes = crate::sweep::pe32_fixture::Pe32::new().finish(false);
    image_in(bytes, code, true)
}

fn image_in(mut bytes: Vec<u8>, code: &[u8], delphi: bool) -> Image {
    bytes[0x400..0x400 + code.len()].copy_from_slice(code);
    if delphi {
        bytes[0x9a] = 2;
        bytes[0x9b] = 25;
        for (index, name) in [b"CODE\0\0\0\0", b"BSS\0\0\0\0\0", b"DATA\0\0\0\0"]
            .into_iter()
            .enumerate()
        {
            let at = 0x178 + 40 * index;
            bytes[at..at + 8].copy_from_slice(name);
        }
    }
    Image::open_snapshot_bytes(std::path::Path::new("float.exe"), bytes.into()).unwrap()
}

fn text_in(bytes: Vec<u8>, code: &[u8], delphi: bool, address: u64) -> String {
    let image = image_in(bytes, code, delphi);
    let limits = Limits {
        max_blocks: 64,
        max_instructions: 256,
    };
    let graph = crate::analysis::analyze_function_with_profile(
        &image,
        address,
        limits,
        AnalysisProfile::I386CallerCleanup,
        None,
    )
    .unwrap();
    pipeline::run(&graph, &Context::current())
        .decompilation
        .text()
}

/// `fld xword [esp+4]; ret 12`: EAX holds nothing of the result.
#[test]
fn a_function_that_leaves_a_number_returns_it() {
    let shown = text(&[0xdb, 0x6c, 0x24, 0x04, 0xc2, 0x0c, 0x00], true);
    assert!(shown.contains("long double sub_401000("), "{shown}");
    assert!(shown.contains("return *(long double*)"), "{shown}");
}

/// `test eax,eax; je L; fadd st0,st0; L: ret`: one path returns the number
/// as the function received it, and the other's sum is not lost.
#[test]
fn a_number_returned_as_received_on_one_path_is_still_a_result() {
    let shown = text(&[0x85, 0xc0, 0x74, 0x02, 0xdc, 0xc0, 0xc3], true);
    assert!(shown.contains("long double sub_401000("), "{shown}");
    assert!(shown.contains("fp0 + fp0"), "{shown}");
    assert!(shown.contains("return"), "{shown}");
}

/// `mov eax,[eax]; fld qword [eax+edx*8]; ret`: the pointer in the address
/// of a `double` is not itself read as one.
#[test]
fn the_address_of_a_double_is_read_as_integers() {
    let shown = text(&[0x8b, 0x00, 0xdd, 0x04, 0xd0, 0xc3], true);
    assert!(
        shown.contains("return *(double*)(*eax + edx * 8);"),
        "{shown}"
    );
}

/// Images without the Delphi marks keep the text they had.
#[test]
fn other_images_have_no_x87_values() {
    for code in [
        &[0xdb, 0x6c, 0x24, 0x04, 0xc2, 0x0c, 0x00][..],
        &[0x85, 0xc0, 0x74, 0x02, 0xdc, 0xc0, 0xc3],
        &[0x8b, 0x00, 0xdd, 0x04, 0xd0, 0xc3],
    ] {
        let shown = text(code, false);
        assert!(!shown.contains("long double"), "{shown}");
        assert!(!shown.contains("fp0"), "{shown}");
    }
}

/// Delphi's `Trunc`: `sub esp,12; fnstcw [esp]; fnstcw [esp+2]; wait;
/// or word [esp+2],0xf00; fldcw [esp+2]; fistp qword [esp+4]; wait;
/// fldcw [esp]; pop ecx; pop eax; pop edx; ret`.
const TRUNCATE: [u8; 35] = [
    0x83, 0xec, 0x0c, 0xd9, 0x3c, 0x24, 0xd9, 0x7c, 0x24, 0x02, 0x9b, 0x66, 0x81, 0x4c, 0x24, 0x02,
    0x00, 0x0f, 0xd9, 0x6c, 0x24, 0x02, 0xdf, 0x7c, 0x24, 0x04, 0x9b, 0xd9, 0x2c, 0x24, 0x59, 0x58,
    0x5a, 0xc3, 0x90,
];

#[test]
fn a_store_while_the_control_word_truncates_is_a_c_cast() {
    let shown = text(&TRUNCATE, true);
    assert!(shown.contains("(int64_t)fp0"), "{shown}");
    assert!(!shown.contains("__opaque"), "{shown}");
}

/// Rounding bits other than "toward zero" are not taken for it.
#[test]
fn another_control_word_keeps_the_opaque_statements() {
    let mut code = TRUNCATE;
    code[17] = 0x04;
    let shown = text(&code, true);
    assert!(!shown.contains("(int64_t)fp0"), "{shown}");
    assert!(shown.contains("__opaque"), "{shown}");
}

/// `fsin; fnstsw ax; sahf; jp L; ret; L: fstp st0; fldz; ret`, the run-time
/// library's sine: 0 for a number the instruction cannot take.
#[test]
fn a_sine_and_the_test_of_its_range_are_c() {
    let shown = text(
        &[
            0xd9, 0xfe, 0xdf, 0xe0, 0x9e, 0x7a, 0x01, 0xc3, 0xdd, 0xd8, 0xd9, 0xee, 0xc3,
        ],
        true,
    );
    assert!(
        shown.contains("if (fabsl(fp0) >= 9223372036854775808.0L) return 0.0L;"),
        "{shown}"
    );
    assert!(shown.contains("v1 = sinl(fp0);"), "{shown}");
    assert!(shown.contains("return v1;"), "{shown}");
}

/// `fld1; fldz; fxch; fsubp; ret`: both halves of the exchange read what
/// was there before it.
#[test]
fn an_exchange_swaps_two_numbers() {
    let shown = text(
        &[0xd9, 0xe8, 0xd9, 0xee, 0xd9, 0xc9, 0xde, 0xe9, 0xc3],
        true,
    );
    assert!(shown.contains("return 0.0L - 1.0L;"), "{shown}");
}

/// `sub esp,12; fstp xword [esp]; fld xword [esp]; add esp,12; ret`: ten
/// bytes of the frame are one variable.
#[test]
fn an_extended_number_in_the_frame_is_a_local() {
    let shown = text(
        &[
            0x83, 0xec, 0x0c, 0xdb, 0x3c, 0x24, 0xdb, 0x2c, 0x24, 0x83, 0xc4, 0x0c, 0xc3,
        ],
        true,
    );
    assert!(shown.contains("long double local_c;"), "{shown}");
    assert!(shown.contains("local_c = fp0;"), "{shown}");
}

/// `fld1; fmul dword [L]; ret; L: 100.0`: a constant beside the code that
/// uses it.
#[test]
fn a_number_in_the_code_section_prints_as_itself() {
    let code = [
        0xd9, 0xe8, 0xd8, 0x0d, 0x0c, 0x10, 0x40, 0x00, 0xc3, 0x90, 0x90, 0x90, 0x00, 0x00, 0xc8,
        0x42,
    ];
    let shown = text(&code, true);
    assert!(shown.contains("return 1.0L * 100.0f;"), "{shown}");
    assert!(
        shown.contains("constants in the code section are what the file holds"),
        "{shown}"
    );
}

/// `fld1`, then forty times `fadd dword [L + 4 * n]`: more constants than
/// one line of evidence holds.
#[test]
fn many_numbers_in_the_code_section_all_print() {
    let mut code = vec![0xd9, 0xe8];
    let table = 0x401000 + 2 + 40 * 6 + 1;
    for index in 0..40_u32 {
        code.extend([0xd8, 0x05]);
        code.extend((table + 4 * index).to_le_bytes());
    }
    code.push(0xc3);
    for index in 0..40_u16 {
        code.extend((f32::from(index) + 0.5).to_le_bytes());
    }
    let shown = text(&code, true);
    for index in 0..40 {
        assert!(shown.contains(&format!("+ {index}.5f")), "{index}: {shown}");
    }
    assert!(!shown.contains("__opaque"), "{shown}");
}

/// `fld1; fbstp [eax]; ret`: the text must not show a store of a number it
/// does not name.
#[test]
fn an_instruction_without_a_model_keeps_all_the_statements() {
    let shown = text(&[0xd9, 0xe8, 0xdf, 0x30, 0xc3], true);
    assert_eq!(shown.matches("__opaque").count(), 2, "{shown}");
}

/// `fld1; call [eax]; ret`: the callee may take the number.
#[test]
fn a_call_of_which_nothing_is_known_must_find_the_stack_empty() {
    let shown = text(&[0xd9, 0xe8, 0xff, 0x10, 0xc3], true);
    assert!(!shown.contains("long double"), "{shown}");
}

/// `fld dword [eax]; fchs; fdiv dword [edx]; fstp dword [eax]; ret`: C
/// would divide two `float`s as `float`s.
#[test]
fn a_negated_float_is_still_a_float() {
    let shown = text(
        &[0xd9, 0x00, 0xd9, 0xe0, 0xd8, 0x32, 0xd9, 0x18, 0xc3],
        true,
    );
    assert!(shown.contains("(long double)-*(float*)"), "{shown}");
}

/// Eight numbers of `[eax + 4 * n]` added up and stored at `[edx]`: longer
/// than a statement usually gets, and still one assignment.
#[test]
fn a_long_expression_and_its_store_are_one_assignment() {
    let mut code = vec![0xd9, 0x00];
    for index in 1..8 {
        code.extend([0xd8, 0x40, 4 * index]);
    }
    code.extend([0xd9, 0x1a, 0xc3]);
    let shown = text(&code, true);
    assert!(!shown.contains("__f32_bits"), "{shown}");
    assert!(shown.contains("= (float)("), "{shown}");
}

/// A Delphi routine that reads its stack argument only as a `float`: `push
/// ebp; mov ebp,esp; fld dword [ebp+8]; fstp dword [eax]; pop ebp; ret 4`.
const FLOAT_CALLEE: [u8; 12] = [
    0x55, 0x8b, 0xec, 0xd9, 0x45, 0x08, 0xd9, 0x18, 0x5d, 0xc2, 0x04, 0x00,
];

/// One with an integer, pushed first, and a `float`: `push ebp; mov
/// ebp,esp; mov ecx,[ebp+12]; mov [eax],ecx; fld dword [ebp+8]; fstp dword
/// [eax+4]; pop ebp; ret 8`.
const INTEGER_AND_FLOAT_CALLEE: [u8; 18] = [
    0x55, 0x8b, 0xec, 0x8b, 0x4d, 0x0c, 0x89, 0x08, 0xd9, 0x45, 0x08, 0xd9, 0x58, 0x04, 0x5d, 0xc2,
    0x08, 0x00,
];

/// The image of a caller at 0x401000 and `callee` at 0x401020.
fn with_callee(caller: &[u8], callee: &[u8]) -> Vec<u8> {
    let mut code = caller.to_vec();
    code.resize(0x20, 0xcc);
    code.extend_from_slice(callee);
    code
}

/// `push 1.0f; call sub_401020; ret`: a constant passed to a
/// `float` parameter prints as a `float` constant.
#[test]
fn a_constant_passed_to_a_float_parameter_is_a_float() {
    let code = with_callee(
        &[
            0x68, 0x00, 0x00, 0x80, 0x3f, 0xe8, 0x16, 0x00, 0x00, 0x00, 0xc3,
        ],
        &FLOAT_CALLEE,
    );
    let caller = text_at(&code, true, 0x401000);
    let callee = text_at(&code, true, 0x401020);
    assert!(callee.contains("float stack_4"), "{callee}");
    assert!(caller.contains("sub_401020(eax, 1.0f)"), "{caller}");
}

/// `fld qword [edx]; add esp,-4; fstp dword [esp]; call sub_401020; ret`:
/// the bits stored for the argument are read back as the number they are.
#[test]
fn an_x87_expression_passed_to_a_float_parameter_stays_a_float() {
    let code = with_callee(
        &[
            0xdd, 0x02, 0x83, 0xc4, 0xfc, 0xd9, 0x1c, 0x24, 0xe8, 0x13, 0x00, 0x00, 0x00, 0xc3,
        ],
        &FLOAT_CALLEE,
    );
    let caller = text_at(&code, true, 0x401000);
    assert!(
        caller.contains("v1 = __f32_bits((float)*(double*)edx);"),
        "{caller}"
    );
    assert!(
        caller.contains("sub_401020(eax, __f32_from_bits(v1))"),
        "{caller}"
    );
}

/// `push dword [edx]; call sub_401020; ret`: an unknown dword passed to a
/// `float` parameter has its bits reinterpreted.
#[test]
fn an_unknown_dword_passed_to_a_float_parameter_reinterprets_its_bits() {
    let code = with_callee(
        &[0xff, 0x32, 0xe8, 0x19, 0x00, 0x00, 0x00, 0xc3],
        &FLOAT_CALLEE,
    );
    let caller = text_at(&code, true, 0x401000);
    assert!(
        caller.contains("sub_401020(eax, __f32_from_bits("),
        "{caller}"
    );
}

/// A callee with an integer and a `float` stack argument, called with an
/// unknown dword (integer, offset 8) and 1.0f (`float`, offset 4): only the
/// last printed argument is a float.
#[test]
fn a_callee_with_an_integer_and_a_float_argument_takes_each_as_declared() {
    let code = with_callee(
        &[
            0xff, 0x32, 0x68, 0x00, 0x00, 0x80, 0x3f, 0xe8, 0x14, 0x00, 0x00, 0x00, 0xc3,
        ],
        &INTEGER_AND_FLOAT_CALLEE,
    );
    let callee = text_at(&code, true, 0x401020);
    assert!(
        callee.contains("uint32_t stack_8, float stack_4"),
        "{callee}"
    );
    let caller = text_at(&code, true, 0x401000);
    assert!(caller.contains("sub_401020(eax, *edx, 1.0f)"), "{caller}");
}
