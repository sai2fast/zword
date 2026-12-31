//! `zword traits`: the report itself, and the graphics interfaces.

mod traits_support;

use traits_support::{Pe, elf, folder, macho, names, traits, write};

const ID: &str = "graphics-api";

#[test]
fn names_the_interface_and_where_the_import_is() {
    let folder = folder("graphics-pe");
    let image = Pe::importing(&[
        ("KERNEL32.dll", &["ExitProcess"]),
        ("D3D11.dll", &["D3D11CreateDevice"]),
        ("OPENGL32.dll", &["glClear"]),
    ])
    .build();
    let path = write(&folder, "game.exe", &image);
    assert_eq!(names(&path, ID), ["Direct3D 11", "OpenGL"]);
    let report = traits(&path, ID);
    let evidence = &report["findings"][0]["evidence"][0];
    let at = evidence["file_offset"].as_u64().expect("offset") as usize;
    assert_eq!(&image[at..at + 9], b"D3D11.dll");
    assert_eq!(report["findings"][0]["certainty"], "observed");
}

#[test]
fn reads_elf_and_macho_libraries() {
    let folder = folder("graphics-unix");
    let path = write(
        &folder,
        "game",
        &elf(&["libc.so.6", "libGL.so.1", "libvulkan.so.1"]),
    );
    assert_eq!(names(&path, ID), ["OpenGL", "Vulkan"]);
    let metal = "/System/Library/Frameworks/Metal.framework/Versions/A/Metal";
    let path = write(
        &folder,
        "app",
        &macho(&["/usr/lib/libSystem.B.dylib", metal]),
    );
    assert_eq!(names(&path, ID), ["Metal"]);
}

#[test]
fn a_program_without_one_is_checked_and_has_no_finding() {
    let folder = folder("graphics-none");
    // A name that only contains a known one is another library.
    let image = Pe::importing(&[("d3d11on12helper.dll", &["Run"])]).build();
    let path = write(&folder, "tool.exe", &image);
    assert!(names(&path, ID).is_empty());
}

#[test]
fn a_damaged_import_table_is_not_checked_rather_than_empty() {
    let folder = folder("graphics-damaged");
    let mut image = Pe::importing(&[("d3d9.dll", &["Direct3DCreate9"])]).build();
    // The library name points outside the image.
    image[0x200 + 12..0x200 + 16].copy_from_slice(&0x7fff_0000u32.to_le_bytes());
    let path = write(&folder, "broken.exe", &image);
    let report = traits(&path, ID);
    assert_eq!(report["not_checked"][0]["criterion"], ID, "{report}");
    assert!(report["checked"].as_array().is_some_and(Vec::is_empty));
    let mut cut = elf(&["libGL.so.1"]);
    cut.truncate(130);
    let path = write(&folder, "cut", &cut);
    assert_eq!(traits(&path, ID)["not_checked"][0]["criterion"], ID);
    // The loaded segment begins at the last file offset there is.
    let mut forged = elf(&["libGL.so.1"]);
    let load = (0..usize::from(forged[56]))
        .map(|row| 64 + row * 56)
        .find(|at| forged[*at] == 1)
        .expect("PT_LOAD");
    forged[load + 8..load + 16].copy_from_slice(&u64::MAX.to_le_bytes());
    let path = write(&folder, "forged", &forged);
    assert_eq!(traits(&path, ID)["not_checked"][0]["criterion"], ID);
}

#[test]
fn another_kind_of_file_is_not_applicable() {
    let folder = folder("graphics-other");
    let path = write(&folder, "notes.txt", b"d3d11.dll");
    let report = traits(&path, ID);
    assert_eq!(report["kind"], "other");
    assert_eq!(report["not_applicable"][0], ID);
}

#[test]
fn an_unknown_criterion_is_refused() {
    let folder = folder("graphics-unknown");
    let path = write(&folder, "a", b"a");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_zword"))
        .arg("traits")
        .arg(&path)
        .args(["--only", "nonsense"])
        .output()
        .expect("running zword traits");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("nonsense"));
}

#[test]
fn delay_loaded_libraries_do_not_hide_the_others() {
    let folder = folder("graphics-delay");
    // A descriptor, its end, and the name table of one function.
    let mut section = Vec::new();
    for value in [
        1u32,
        0x2000 + 0x80,
        0x2000 + 0x70,
        0x2000 + 0x60,
        0x2000 + 0x50,
        0,
        0,
        0,
    ] {
        section.extend(value.to_le_bytes());
    }
    section.resize(0x50, 0);
    for _ in 0..2 {
        section.extend((0x2000u64 + 0x90).to_le_bytes());
        section.extend([0; 8]);
    }
    section.resize(0x80, 0);
    section.extend(b"d3d12.dll\0");
    section.resize(0x90, 0);
    section.extend(b"\0\0D3D12CreateDevice\0");
    let mut pe = Pe::importing(&[("opengl32.dll", &["glClear"])]).section(".didat", &section);
    pe.directories.push((13, 1, 0, 64));
    let path = write(&folder, "Game.exe", &pe.build());
    assert_eq!(names(&path, ID), ["OpenGL", "Direct3D 12"]);
}
