//! Extra call-site evidence for a Thumb nonlocal transfer. An ADR is not
//! itself a reason to cut a path. Check its consumer, the boundary of the
//! following text, and other entries. Recheck after graph refinement.
use super::{
    ArmMode, Block, FunctionGraph, Image, InstructionSet, arm32_unapplied_site_in, called_function,
    declared_extents, observed_arm_mode_with, stays_in_isa,
};

pub(super) const MARKER: &str = "inline text addressed by Thumb ADR at 0x";
const LIMIT: usize = 128;

// Include the terminating NUL. Reject empty, tiny, control and binary data.
fn text_length(bytes: &[u8]) -> Option<usize> {
    let stop = bytes.iter().take(LIMIT).position(|&x| x == 0)?;
    let text = &bytes[..stop];
    (stop >= 8
        && text.iter().all(|&x| (0x20..=0x7e).contains(&x))
        && text.iter().any(u8::is_ascii_alphabetic)
        && text.contains(&b' '))
    .then_some(stop + 1)
}

// T1 ADR r0, followed by two 32-bit BLs. Only a single alignment NOP
// between the second BL and its data is accepted, where necessary.
fn boundary(adr: u64, opcode: &[u8], after: u64, bytes: &[u8]) -> Option<(u64, u64)> {
    let [imm, 0xa0] = opcode else {
        return None;
    };
    if adr & 1 != 0 || adr.checked_add(10)? != after || after > u64::from(u32::MAX) {
        return None;
    }
    let literal = ((adr + 4) & !3) + 4 * u64::from(*imm);
    if literal != (after + 3) & !3 {
        return None;
    }
    let padding = (literal - after) as usize;
    if padding != 0 && bytes.get(..padding)? != [0x00, 0xbf] {
        return None;
    }
    // Only the actual string, including its NUL, has to fit in ARM32.
    let end = literal + text_length(bytes.get(padding..)?)? as u64;
    (end <= 1 << 32).then_some((literal, end))
}

pub(super) fn read_only(image: &Image, lo: u64, hi: u64) -> bool {
    let mut mappings = image
        .info
        .segments
        .iter()
        .filter(|s| s.address < hi && lo < s.address.saturating_add(s.memory_size));
    let Some(s) = mappings.next() else {
        return false;
    };
    lo < hi
        && mappings.next().is_none()
        && s.readable
        && s.executable
        && !s.writable
        && lo >= s.address
        && hi - s.address <= s.file_size.min(s.memory_size)
        && arm32_unapplied_site_in(image, lo, hi).is_none()
}

pub(super) fn evidence(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
    block: &Block,
    index: usize,
) -> Option<String> {
    if isa != InstructionSet::Arm32(ArmMode::Thumb) || image.info.format != "elf" {
        return None;
    }
    let seq = block.instructions.get(index.checked_sub(2)?..=index)?;
    let [adr, consumer, call] = seq else {
        return None;
    };
    if adr.flow != "next"
        || adr.size != 2
        || consumer.flow != "call"
        || consumer.size != 4
        || call.flow != "call"
        || call.size != 4
        || adr.address.checked_add(2)? != consumer.address
        || consumer.address.checked_add(4)? != call.address
        || seq.iter().any(|r| {
            r.thumb_it.is_some()
                || observed_arm_mode_with(image, r.address, true) != Some(ArmMode::Thumb)
        })
        || !stays_in_isa(isa, consumer)
        || !stays_in_isa(isa, call)
        || !consumer.successors.contains(&call.address)
        || !adr.successors.contains(&consumer.address)
    {
        return None;
    }
    let after = call.address.checked_add(4)?;
    let mut buf = [0; LIMIT + 2];
    let bytes = image.read_code_into(after, &mut buf).ok()?;
    let (literal, end) = boundary(adr.address, adr.bytes.as_slice(), after, bytes)?;
    let consumer_target = called_function(image, isa, consumer)?;
    if consumer_target == called_function(image, isa, call)?
        || !image.is_executable_address(consumer_target)
        || observed_arm_mode_with(image, consumer_target, true) != Some(ArmMode::Thumb)
        || image.arm32_weak_function(consumer_target)
        || !read_only(image, adr.address, end)
    {
        return None;
    }
    // The incoming path must include the address computation. Reject other
    // branch, call or declared entries into the sequence or its literal.
    let protected = adr.address + 2..end;
    if protected.contains(&graph.entry)
        || graph.call_targets.iter().any(|t| protected.contains(t))
        || declared_extents(image)
            .range(protected.clone())
            .next()
            .is_some()
    {
        return None;
    }
    for r in graph.blocks.iter().flat_map(|b| &b.instructions) {
        // Once the continuation is removed, decoded characters inside the
        // string are unreachable. No edge from outside may enter them.
        if (after..end).contains(&r.address) {
            continue;
        }
        for &to in r.successors.iter() {
            if protected.contains(&to)
                && ![
                    (adr.address, consumer.address),
                    (consumer.address, call.address),
                    (call.address, after),
                ]
                .contains(&(r.address, to))
            {
                return None;
            }
        }
    }
    Some(format!("{MARKER}{:x} starts at 0x{literal:x}", adr.address))
}

#[cfg(test)]
mod tests {
    use super::boundary;

    #[test]
    fn thumb_adr_t1_fields_and_text_limits() {
        // DDI 0403E.e A7.7.7, T1. Both halfword positions use 0x1004
        // as their base. The inline text always begins at 0x100c.
        for (adr, bytes) in [
            (0x1000, &b"\x00\xbfsample text\0"[..]),
            (0x1002, &b"sample text\0"[..]),
        ] {
            for rd in 0..8 {
                for imm in 0..=u8::MAX {
                    let got = boundary(adr, &[imm, 0xa0 | rd], adr + 10, bytes);
                    assert_eq!(
                        got,
                        (rd == 0 && imm == 2).then_some((0x100c, 0x1018)),
                        "adr={adr:#x} rd={rd} imm={imm}"
                    );
                }
            }
        }
        for n in 2..=129 {
            let mut text = vec![b'a'; n];
            text[1] = b' ';
            text.push(0);
            let at = |literal| boundary(literal - 10, &[2, 0xa0], literal, &text);
            assert_eq!(at(12).is_some(), (8..=127).contains(&n), "length={n}");
            // The first byte of text is 12 bytes below the end of ARM32.
            assert_eq!(
                at(0xffff_fff4).is_some(),
                (8..=11).contains(&n),
                "length={n}"
            );
        }
    }

    #[test]
    fn thumb_adr_weak_site_evidence_is_rechecked_after_refinement() {
        use crate::analysis::{
            AnalysisProfile, ArmMode, Image, InstructionSet, Limits, analyze_with_isa,
            arm32_extra_loads, call_cycles, ends_without_ground, noreturn_calls_by,
        };
        const BASE: u64 = 0x0800_0000;
        let isa = InstructionSet::Arm32(ArmMode::Thumb);
        let _cycles = call_cycles::enter(true);
        let _loads = arm32_extra_loads::enter(true);
        for adr in [16usize, 18] {
            // Two distinct direct Thumb BLs, pointing to +60 and +76.
            let mut bytes = crate::discovery::thumb_call_fixture();
            let code = &mut bytes[0x100..0x152];
            code[26..40].copy_from_slice(b"\x00\xbfsample text\0");
            code[adr..adr + 2].copy_from_slice(&[2, 0xa0]);
            for (at, dst) in [(adr + 2, 60), (adr + 6, 76)] {
                let halfwords = (dst - at - 4) / 2;
                code[at..at + 4].copy_from_slice(&[0, 0xf0, halfwords as u8, 0xf8]);
            }
            let mut image =
                Image::open_snapshot_bytes(std::path::Path::new("adr.elf"), bytes.into()).unwrap();
            let mut graph = analyze_with_isa(
                &image,
                BASE + adr as u64,
                Limits {
                    max_instructions: 32,
                    max_blocks: 16,
                },
                isa,
                None,
                None,
                AnalysisProfile::Current,
            )
            .unwrap();
            let find = |reason: &str| {
                noreturn_calls_by(&image, &graph, isa, true, &mut |target, _| {
                    (target == BASE + 76).then(|| (reason.to_owned(), true))
                })
            };
            assert!(find("other evidence").is_empty());
            let sites = find("Thumb saved-context transfer at 0x800004c");
            let [(call, reason, false)] = sites.as_slice() else {
                panic!("unexpected sites {sites:?}");
            };
            assert_eq!(*call, BASE + adr as u64 + 6);
            assert!(reason.contains(super::MARKER));
            let ends = || std::iter::once((*call, reason.as_str()));
            graph.blocks[0].instructions[2].successors.clear();
            assert!(ends_without_ground(&image, &graph, isa, ends()).is_empty());
            // A later pass may have discovered an entry into the sequence
            // or the string. Either invalidates the original evidence.
            for target in (adr + 2..40).step_by(2) {
                graph.call_targets.insert(0, BASE + target as u64);
                assert_eq!(ends_without_ground(&image, &graph, isa, ends()), [*call]);
                graph.call_targets.remove(0);
            }
            image.info.segments[0].writable = true;
            assert_eq!(ends_without_ground(&image, &graph, isa, ends()), [*call]);
        }
    }

    #[test]
    fn thumb_adr_exact_inline_boundary() {
        assert_eq!(
            boundary(2, &[2, 0xa0], 12, b"sample text\0"),
            Some((12, 24))
        );
        assert_eq!(
            boundary(0, &[2, 0xa0], 10, b"\0\xbfsample text\0"),
            Some((12, 24))
        );
        assert_eq!(boundary(0, &[2, 0xa0], 10, b"\0\0sample text\0"), None);
        assert_eq!(boundary(2, &[3, 0xa0], 12, b"sample text\0"), None);
        assert_eq!(boundary(2, &[2, 0xa1], 12, b"sample text\0"), None);
        assert_eq!(boundary(2, &[2, 0xa0], 12, b"sample text"), None);
        assert_eq!(boundary(2, &[2, 0xa0], 12, b"sample\x01 text\0"), None);
        assert_eq!(boundary(2, &[2, 0xa0], 12, &[0x41; 132]), None);
        assert_eq!(
            boundary(u64::MAX - 1, &[2, 0xa0], 8, b"sample text\0"),
            None
        );
    }
}
