//! ARM32 decompilation of GCC-built Cortex-M4F code from stripped ELF
//! images (semantic row 85, IR schema 61), through the CLI.
//!
//! The fixtures are the images in `tests/fixtures/arm32_gcc/` (see its
//! README for the source, compiler and flags). The expected text comes from
//! the source and GCC's listing of each function (the `.objdump.txt` next
//! to each image), never from zword's output.

use std::{fs, path::PathBuf, process::Command};

use serde_json::Value;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/arm32_gcc");

fn scratch(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("zword-arm32-gcc-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

fn zword(args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_zword"))
        .args(args)
        .output()
        .expect("running zword");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "zword {args:?} failed: {}{}",
        stdout,
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_str(stdout.trim()).unwrap_or_else(|error| panic!("{error}: {stdout}"))
}

/// The pseudocode of the function at `address` of `<image>.elf`, in a store
/// of the test's own, through the function index (every function here is
/// reached by a direct call from the reset handler, the ELF entry).
fn decompile(test: &str, image: &str, address: &str) -> String {
    let root = scratch(&format!("{test}-{image}-{address}"));
    let store = root.join("store");
    let path = format!("{FIXTURES}/{image}.elf");
    let reply = zword(&[
        "decompile",
        &path,
        address,
        "--store",
        store.to_str().unwrap(),
        "--detail",
        "full",
    ]);
    let _ = fs::remove_dir_all(&root);
    reply["pseudocode"]
        .as_str()
        .unwrap_or_else(|| panic!("no pseudocode: {reply}"))
        .to_owned()
}

fn has(text: &str, needle: &str) {
    assert!(text.contains(needle), "expected {needle:?} in:\n{text}");
}

fn lacks(text: &str, needle: &str) {
    assert!(!text.contains(needle), "unexpected {needle:?} in:\n{text}");
}

/// `read_register` saves only LR (`push {lr}`) and returns with
/// `ldr.w pc, [sp], #4`, the single-register `POP.W {pc}`: both paths
/// return, one the zero `read_byte` gave, the other the low byte of the
/// local it filled.
#[test]
fn a_t32_pop_of_the_pc_alone_returns() {
    let text = decompile("pop-pc", "m4-hard-O2", "0x8000018");
    lacks(&text, "__unknown_continuation");
    lacks(&text, "control or predication effect is unsupported");
    has(&text, "sub_8000008(");
    has(&text, "uint8_t field_0;");
    has(&text, "sub_8000008(&local_c, arm_r0)");
    has(&text, "return local_c.field_0;");
    assert_eq!(text.matches("return").count(), 2, "{text}");
}

/// GCC's Cortex-M4 multiplies and divides (`m4-hard-O2.elf.objdump.txt`):
/// each function is one instruction and `bx lr`, so its result is the
/// instruction's value with the operands in the listing's order. A
/// division is the quotient intrinsic, signed for `sdiv` only.
#[test]
fn multiplies_and_divides_are_modeled() {
    for (address, expected) in [
        // mla r0, r1, r0, r2
        ("0x8000030", "return arm_r1 * arm_r0 + arm_r2;"),
        // mls r0, r1, r0, r2
        ("0x8000038", "return arm_r2 - arm_r1 * arm_r0;"),
        // mul.w r1, r2, r1; mul.w r0, r1, r0
        ("0x8000040", "return arm_r2 * arm_r1 * arm_r0;"),
        // umull r0, r1, r0, r1: the low word in r0
        ("0x800004c", "return arm_r0 * arm_r1;"),
        // smull r0, r1, r0, r1: the operands sign-extended
        ("0x8000054", "return (uint64_t)arm_r0 * (uint64_t)arm_r1;"),
        // udiv r0, r0, r1 / sdiv r0, r0, r1
        (
            "0x800006c",
            "return __aarch64_divide_bits32__arm_r0(arm_r0=arm_r0, arm_r1=arm_r1);",
        ),
        (
            "0x8000074",
            "return __aarch64_divide_bits32_signed__arm_r0(arm_r0=arm_r0, arm_r1=arm_r1);",
        ),
    ] {
        let text = decompile("multiply", "m4-hard-O2", address);
        lacks(&text, "scalar effect is unsupported");
        lacks(&text, "unknown_arm_r");
        has(&text, expected);
    }
    // smull's operands are signed 32-bit values.
    has(
        &decompile("multiply-signed", "m4-hard-O2", "0x8000054"),
        "(int32_t arm_r0, int32_t arm_r1)",
    );
}

/// The VFP functions of the GCC fixtures lift without an opaque effect from
/// IR schema 61: loads and stores (`load_float`, `store_float`,
/// `float_bits`), core-register transfers (`to_int`, `dmix` of
/// m4-hard-O2, whose doubles go through libgcc), single- and
/// double-precision arithmetic (`fmix`, `dmix` of m7-hard-O2),
/// comparisons (`fless`, `dless`) and conversions (`from_int`, `to_int`,
/// `to_uint`, `widen`, `narrow`), each reached through the function index
/// from the reset handler. The listing beside each image gives the
/// instructions.
#[test]
fn vfp_functions_lift_without_opaque_effects() {
    for (image, address) in [
        ("m4-hard-O2", "0x8000088"),   // fmix
        ("m4-hard-O2", "0x800009c"),   // dmix (libgcc calls)
        ("m4-hard-O2", "0x80000e0"),   // fless
        ("m4-hard-O2", "0x8000108"),   // from_int
        ("m4-hard-O2", "0x8000114"),   // to_int
        ("m4-hard-O2", "0x8000120"),   // to_uint
        ("m4-hard-O2", "0x8000154"),   // store_float
        ("m4-hard-O2", "0x8000164"),   // load_float
        ("m4-hard-O2", "0x8000174"),   // float_bits
        ("m4-softfp-O2", "0x8000168"), // load_float, soft-float
        ("m7-hard-O2", "0x800009c"),   // dmix: vdiv.f64, vfma.f64, vsub.f64
        ("m7-hard-O2", "0x80000bc"),   // dless: vcmpe.f64
        ("m7-hard-O2", "0x80000f0"),   // widen: vcvt.f64.f32, vadd.f64
        ("m7-hard-O2", "0x80000fc"),   // narrow: vcvt.f32.f64
    ] {
        let text = decompile("vfp", image, address);
        for marker in [
            "ARM32 scalar effect is unsupported",
            "ARM32 VFP instruction is unsupported",
            "__opaque",
            "__unknown_continuation",
            "unknown_arm_r",
        ] {
            assert!(
                !text.contains(marker),
                "{image} {address}: unexpected {marker:?} in:\n{text}"
            );
        }
    }
}

/// Under the soft-float calling convention the operands arrive in core
/// registers and the result leaves in r0, so the text shows each VFP
/// operation whole: `load_float` subtracts `p[1]` from `p[3]` (`vldr s14,
/// [r0, #12]`, `vldr s15, [r0, #4]`, `vsub.f32 s15, s14, s15`), `fless`
/// compares `a < b` (`vcmpe.f32` and `vmrs APSR_nzcv` read by `ite mi`),
/// and `from_int` converts from a fixed-point number with one fraction
/// bit (`vcvt.f32.s32 s14, s14, #1`). Under the hard-float convention
/// `dless` compares d0 with d1 (`vcmpe.f64 d0, d1`).
#[test]
fn soft_float_operations_show_their_operands() {
    let text = decompile("softfp", "m4-softfp-O2", "0x8000168");
    has(
        &text,
        "return __arm32_float_bits32_subtract_32(*(uint32_t*)(arm_r0 + 0xc), *(uint32_t*)(arm_r0 + 4), arm_fpscr);",
    );
    let text = decompile("softfp", "m4-softfp-O2", "0x80000e0");
    has(&text, "__float_olt(arm_r0, arm_r1, arm_fpscr) ? 1");
    let text = decompile("softfp", "m4-softfp-O2", "0x8000108");
    has(
        &text,
        "fraction_bits1_from_signed_fixed_32(arm_r0, arm_fpscr)",
    );
    let text = decompile("hard", "m7-hard-O2", "0x80000bc");
    has(&text, "__float_olt(arm_d0, arm_d1, arm_fpscr) ? 1");
}

/// Under the hard-float AAPCS32 the images declare (`EF_ARM_ABI_FLOAT_HARD`
/// and `Tag_ABI_VFP_args: VFP registers`), floating-point parameters arrive
/// in S0-S15 (D0-D7) and the result leaves in S0 or D0: `fmix(a, b, c)`
/// returns `(a + b) * c - a / b` from s0, s1 and s2 (`vfnms.f32 s0, s15,
/// s2` after `vdiv.f32 s0, s15, s1` and `vadd.f32 s15, s15, s1`), and the
/// m7 `dmix(a, b)` returns `a * b + a / b - b` from d0 and d1 (`vsub.f64
/// d0, d7, d1`). The soft-float image's `load_float` still returns in r0.
#[test]
fn hard_float_parameters_and_results_use_the_vfp_registers() {
    let text = decompile("hardfloat", "m4-hard-O2", "0x8000088");
    has(
        &text,
        "/*float*/ uint32_t sub_8000088(uint64_t arm_d0, uint64_t arm_d1)",
    );
    has(
        &text,
        "return /*float*/ __arm32_float_bits32_fused_negated_multiply_subtract_32(",
    );
    let text = decompile("hardfloat", "m7-hard-O2", "0x800009c");
    has(
        &text,
        "/*double*/ uint64_t sub_800009c(uint64_t arm_d0, uint64_t arm_d1)",
    );
    has(&text, "return /*double*/ __arm32_float_bits64_subtract_64(");
    let text = decompile("hardfloat", "m4-softfp-O2", "0x8000168");
    has(&text, "uint32_t sub_8000168(uint32_t arm_r0)");
    lacks(&text, "/*float*/");
}
