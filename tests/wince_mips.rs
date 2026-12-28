//! Handwritten PE32 images. No CE SDK or vendor binaries required.
use std::{
    fs,
    io::Write,
    sync::atomic::{AtomicUsize, Ordering},
};
use zword::{
    analysis::{FunctionGraph, Limits, analyze_function},
    decompile::pipeline,
    discovery,
    image::Image,
};

fn put(d: &mut [u8], off: usize, words: &[u32]) {
    for (bytes, w) in d[off..].chunks_exact_mut(4).zip(words) {
        bytes.copy_from_slice(&w.to_le_bytes());
    }
}

fn fixture(code: &[u32]) -> Vec<u8> {
    let mut d = vec![0; 0x600];
    d[..2].copy_from_slice(b"MZ");
    put(&mut d, 60, &[0x80]);
    put(&mut d, 0x80, &[0x4550, 0x20166, 0, 0, 0, 0x10200e0, 0x10b]);
    put(
        &mut d,
        0x98 + 16,
        &[0x1000, 0x1000, 0x2000, 0x10000, 0x1000, 512],
    );
    put(&mut d, 0x98 + 56, &[0x3000, 512, 0, 9]);
    put(&mut d, 0x98 + 92, &[16, 0, 0, 0x2040, 40, 0, 0, 0x2000, 20]);
    for (i, (name, flags)) in [(".text", 0x60000020), (".pdata", 0x40000040)]
        .iter()
        .enumerate()
    {
        let off = 0x178 + i * 40;
        d[off..off + name.len()].copy_from_slice(name.as_bytes());
        put(
            &mut d,
            off + 8,
            &[
                512,
                (i as u32 + 1) * 4096,
                512,
                (i as u32 + 1) * 512,
                0,
                0,
                0,
                *flags,
            ],
        );
    }
    put(&mut d, 0x200, &[0x03e00008, 0]);
    put(&mut d, 0x210, code);
    put(
        &mut d,
        0x400,
        &[0x11010, 0x11010 + code.len() as u32 * 4, 0, 0, 0x11010],
    );
    put(&mut d, 0x440, &[0x2080, 0, 0, 0x2090, 0x20c0]);
    put(&mut d, 0x480, &[0x20a0, 0]);
    put(&mut d, 0x4c0, &[0x20a0, 0]);
    d[0x490..0x49b].copy_from_slice(b"example.dll");
    d[0x4a2..0x4aa].copy_from_slice(b"ReadItem");
    d
}
fn with_image<T>(bytes: &[u8], inspect: impl FnOnce(&Image) -> T) -> T {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "zword-ce-{}-{}.exe",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::File::create_new(&path)
        .unwrap()
        .write_all(bytes)
        .unwrap();
    let result = inspect(&Image::open(&path).unwrap());
    fs::remove_file(path).unwrap();
    result
}
fn analyze(code: &[u32]) -> FunctionGraph {
    with_image(&fixture(code), |image| {
        analyze_function(
            image,
            0x11010,
            Limits {
                max_instructions: 1024,
                max_blocks: 256,
            },
        )
        .unwrap()
    })
}
fn render(g: FunctionGraph) -> String {
    pipeline::run_owned(g, &pipeline::Context::current())
        .decompilation
        .text()
}
const RET: u32 = 0x03e00008;

fn has_unwind_entry(bytes: &[u8], entry: u64) -> bool {
    with_image(bytes, |image| {
        discovery::discover(image, Default::default())
            .candidates
            .iter()
            .any(|c| {
                c.address == entry
                    && c.evidence
                        .iter()
                        .any(|e| matches!(e, discovery::CandidateEvidence::UnwindTable))
            })
    })
}

#[test]
fn detects_only_ce_and_discovers_exception_va() {
    let d = fixture(&[RET, 0x2402002a]);
    assert!(has_unwind_entry(&d, 0x11010));
    assert!(render(analyze(&[RET, 0x2402002a])).contains("0x2a"));
    for (offset, value) in [(0x98 + 68, 3), (0x84, 0x20169)] {
        let mut other = d.clone();
        put(&mut other, offset, &[value]);
        with_image(&other, |img| assert_ne!(img.info.architecture, "mips32le"));
        assert!(!has_unwind_entry(&other, 0x11010));
    }
}

#[test]
fn ignores_malformed_exception_rows() {
    let d = fixture(&[RET, 0]);
    for (offset, value) in [
        (0x404, 0x12004),
        (0x404, 0x11019),
        (0x404, 0x1100c),
        (0x410, 0x1101c),
        (0x98 + 124, 19),
    ] {
        let mut bad = d.clone();
        put(&mut bad, offset, &[value]);
        assert!(!has_unwind_entry(&bad, 0x11010));
    }
}

#[test]
fn an_exception_record_can_straddle_a_mapped_read_boundary() {
    let mut d = fixture(&[RET, 0]);
    d.resize(0x1600, 0);
    put(&mut d, 0x98 + 56, &[0x4000]);
    put(&mut d, 0x98 + 124, &[205 * 20]);
    put(&mut d, 0x178 + 40 + 8, &[0x1200, 0x2000, 0x1200]);
    put(&mut d, 0x400 + 204 * 20, &[0x11020, 0x11028, 0, 0, 0x11020]);
    assert!(has_unwind_entry(&d, 0x11020));
}
