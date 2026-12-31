//! The graphics interfaces a program draws with, from the libraries it loads.

use anyhow::Result;

use super::{Criterion, Evidence, Finding, Kind, Subject, base_name};

pub const CRITERION: Criterion = Criterion {
    id: "graphics-api",
    title: "graphics interfaces (Direct3D, DirectDraw, OpenGL, Vulkan, Metal)",
    kinds: &[Kind::Pe, Kind::Elf, Kind::MachO],
    run,
};

/// Library name without its extension or version, and the interface.
const INTERFACES: &[(&str, &str)] = &[
    ("ddraw", "DirectDraw"),
    ("d3dim", "Direct3D 3"),
    ("d3dim700", "Direct3D 7"),
    ("d3d8", "Direct3D 8"),
    ("d3d9", "Direct3D 9"),
    ("d3d10", "Direct3D 10"),
    ("d3d10_1", "Direct3D 10"),
    ("d3d10core", "Direct3D 10"),
    ("d3d11", "Direct3D 11"),
    ("d3d12", "Direct3D 12"),
    ("d2d1", "Direct2D"),
    ("dcomp", "DirectComposition"),
    ("opengl32", "OpenGL"),
    ("libgl", "OpenGL"),
    ("libopengl", "OpenGL"),
    ("opengl", "OpenGL"),
    ("libegl", "EGL"),
    ("libglesv2", "OpenGL ES"),
    ("libglesv1_cm", "OpenGL ES"),
    ("vulkan-1", "Vulkan"),
    ("libvulkan", "Vulkan"),
    ("glide2x", "Glide"),
    ("glide3x", "Glide"),
    ("metal", "Metal"),
];

fn run(subject: &Subject) -> Result<Vec<Finding>> {
    let mut findings: Vec<Finding> = Vec::new();
    for library in subject.libraries()? {
        let name = base_name(&library.name);
        // `d3d11.dll`, `libGL.so.1`, `libvulkan.1.dylib`, `Metal`
        let stem = name.split('.').next().unwrap_or_default();
        let Some((_, interface)) = INTERFACES.iter().find(|(known, _)| *known == stem) else {
            continue;
        };
        let what = if library.delay {
            format!("{} (delay-loaded)", library.name)
        } else {
            library.name.clone()
        };
        let evidence = Evidence::at(what, library.file_offset);
        match findings
            .iter_mut()
            .find(|finding| finding.name == *interface)
        {
            Some(finding) => finding.evidence.push(evidence),
            None => findings.push(Finding::observed(*interface, vec![evidence])),
        }
    }
    Ok(findings)
}
