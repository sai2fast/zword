//! Go amd64 ABIInternal register inputs from the compiler's stack split.
//! Each full word saved and reloaded accounts for eight bytes of _func.args.
//! Requiring the entire area rules out gaps, stack inputs and FP slots.
//! A multiword source parameter can still occupy several registers.

use crate::go_pclntab::{GoFunction, GoTable};
use crate::image::Image;

// REX and ModRM for AX, BX, CX, DI, SI, R8, R9, R10, R11 at disp8(SP).
const MOV: [(u8, u8); 9] = [
    (0x48, 0x44),
    (0x48, 0x5c),
    (0x48, 0x4c),
    (0x48, 0x7c),
    (0x48, 0x74),
    (0x4c, 0x44),
    (0x4c, 0x4c),
    (0x4c, 0x54),
    (0x4c, 0x5c),
];

/// Mutually exclusive evidence, copied out of a borrowed name entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Proof {
    Physical(u8),
    Displaced(u8),
    Padded(u8),
    AlignedRestart(u8),
    FlatTrace(u8),
    Prefix(u8),
    Stack(u8),
}

impl Proof {
    pub(super) fn provenance(self) -> Option<crate::go_pclntab::GoFrame> {
        match self {
            Self::Prefix(n) | Self::FlatTrace(n) => Some(crate::go_pclntab::GoFrame::Spills(n)),
            proof => proof.frame(Padding::CallAndJump),
        }
    }

    pub(super) fn frame(self, padding: Padding) -> Option<crate::go_pclntab::GoFrame> {
        use crate::go_pclntab::GoFrame;
        match self {
            Self::Displaced(n) => Some(GoFrame::Spills(n)),
            Self::Padded(n) if !matches!(padding, Padding::Original) => Some(GoFrame::Spills(n)),
            Self::AlignedRestart(n) if matches!(padding, Padding::CallAndJump) => {
                Some(GoFrame::Spills(n))
            }
            Self::Stack(n) => Some(GoFrame::Stack(n)),
            _ => None,
        }
    }
}

pub(super) enum Padding {
    Original,
    Call,
    CallAndJump,
}

pub(super) fn count(
    image: &Image,
    table: &GoTable,
    f: &GoFunction,
    groups: Option<crate::go_pclntab::GoGroups>,
) -> Option<Proof> {
    let size = u8::try_from(f.args_size?).ok()?;
    let restricted = groups.is_some_and(|g| g.restart_only());
    if f.flag != 0
        || (f.func_id != 0 && !restricted)
        || size == 0
        || size > 72
        || !size.is_multiple_of(8)
    {
        return None;
    }
    let count = size / 8;
    let mut prefix = [0; 26];
    let code = image.read_code_into(f.address, &mut prefix).ok()?;
    // Displaced guards only inform grouping in the new signature layer.
    // Do not change physical call arguments or historical answers.
    let large = code.starts_with(&[0x49, 0x89, 0xe4]);
    let displaced = large || code.first() == Some(&0x4c);
    if displaced && groups.is_none() {
        return None;
    }
    let split = stack_branch(f.address, code)?;
    // Both the call and jump may need up to five bytes of padding.
    // Read only within this pclntab entry.
    let mut buffer = [0; 10 * MOV.len() + 20];
    let len = usize::try_from(f.end.checked_sub(split)?)
        .ok()?
        .min(10 * usize::from(count) + 20);
    let path = image.read_code_into(split, &mut buffer[..len]).ok()?;
    let (target, proof) = restart(f.address, split, path, count, displaced)?;
    let index = table
        .entries
        .binary_search_by_key(&target, |entry| entry.address)
        .ok()?;
    let helper = &table.entries[index];
    if helper.flag & 4 == 0 || !helper.is_stack_growth() {
        return None;
    }
    // The restart can bound a callee's register inputs even if its
    // parameters are all scalars. Keep this out of historic call lists.
    if large || (matches!(proof, Proof::Padded(_) | Proof::AlignedRestart(_)) && groups.is_none()) {
        return Some(Proof::Prefix(count));
    }
    // Keep an ordinary physical spill visible to callers on every layer.
    // A wrapper or newly recognized displaced path is signature evidence only.
    if restricted && (f.func_id != 0 || !matches!(proof, Proof::Physical(_))) {
        return Some(Proof::FlatTrace(count));
    }
    Some(proof)
}

fn stack_branch(entry: u64, code: &[u8]) -> Option<u64> {
    // Large frames subtract the excess from a copy of SP. Both the
    // borrow and the guard comparison must lead to the same spill.
    if let [0x49, 0x89, 0xe4, 0x49, 0x81, 0xec, rest @ ..] = code {
        let (excess, rest) = rest.split_first_chunk::<4>()?;
        let (borrow, rest) = rest.strip_prefix(&[0x0f, 0x82])?.split_first_chunk::<4>()?;
        let rest = rest.strip_prefix(&[0x4d, 0x3b, 0x66, 0x10, 0x0f, 0x86])?;
        let excess = i32::from_le_bytes(*excess);
        let borrow = i32::from_le_bytes(*borrow);
        let guard = i32::from_le_bytes(*rest.first_chunk()?);
        if excess < 3968 || excess % 8 != 0 || guard <= 0 || guard.checked_add(10)? != borrow {
            return None;
        }
        return entry.checked_add(26 + u64::try_from(guard).ok()?);
    }
    // Medium frames compare SP minus the excess over StackSmall in R12.
    // The JBE displacement is relative to the end of the entire prefix.
    let after_cmp = match code {
        [0x49, 0x3b, 0x66, 0x10, rest @ ..] => rest,
        [0x4c, 0x8d, 0x64, 0x24, d, 0x4d, 0x3b, 0x66, 0x10, rest @ ..]
            if *d >= 128 && d.is_multiple_of(8) =>
        {
            rest
        }
        [
            0x4c,
            0x8d,
            0xa4,
            0x24,
            a,
            b,
            c,
            d,
            0x4d,
            0x3b,
            0x66,
            0x10,
            rest @ ..,
        ] if a.is_multiple_of(8)
            && (-3968..-128).contains(&i32::from_le_bytes([*a, *b, *c, *d])) =>
        {
            rest
        }
        _ => return None,
    };
    let (len, displacement) = match after_cmp {
        [0x76, d, ..] if *d < 128 => (2, u64::from(*d)),
        [0x0f, 0x86, a, b, c, d, ..] => {
            (6, u64::try_from(i32::from_le_bytes([*a, *b, *c, *d])).ok()?)
        }
        _ => return None,
    };
    (displacement > 0).then_some(())?;
    entry.checked_add((code.len() - after_cmp.len()) as u64 + len + displacement)
}

// The compiler inserts one NOP, never a sequence of arbitrary instructions.
fn after_nop(bytes: &[u8]) -> &[u8] {
    match bytes {
        [0x90, tail @ ..]
        | [0x66, 0x90, tail @ ..]
        | [0x0f, 0x1f, 0, tail @ ..]
        | [0x0f, 0x1f, 0x40, 0, tail @ ..]
        | [0x0f, 0x1f, 0x44, 0, 0, tail @ ..] => tail,
        _ => bytes,
    }
}

fn restart(
    entry: u64,
    split: u64,
    path: &[u8],
    count: u8,
    displaced: bool,
) -> Option<(u64, Proof)> {
    let moves = MOV.get(..usize::from(count))?;
    let mut rest = path;
    for ((rex, mode), slot) in moves.iter().zip(1u8..) {
        rest = rest.strip_prefix(&[*rex, 0x89, *mode, 0x24, slot * 8])?;
    }
    // cmd/internal/obj/x86 pads a near call at a 32-byte boundary.
    // Match a single exact NOP. Keep the old 0..=2 byte cases distinct
    // because they already supply physical arguments to callers.
    let before = rest.len();
    let rest = after_nop(rest);
    let call_pad = before - rest.len();
    let [0xe8, a, b, c, d, loads @ ..] = rest else {
        return None;
    };
    let call = split.checked_add((path.len() - rest.len()) as u64)?;
    let proof = if call_pad > 2 {
        if !call.is_multiple_of(32) {
            return None;
        }
        Proof::Padded(count)
    } else if displaced {
        Proof::Displaced(count)
    } else {
        Proof::Physical(count)
    };
    let next = call.checked_add(5)?;
    let target = next.checked_add_signed(i64::from(i32::from_le_bytes([*a, *b, *c, *d])))?;
    let mut rest = loads;
    for ((rex, mode), slot) in moves.iter().zip(1u8..) {
        rest = rest.strip_prefix(&[*rex, 0x8b, *mode, 0x24, slot * 8])?;
    }
    let before = rest.len();
    let rest = after_nop(rest);
    let jump_pad = before - rest.len();
    let jump = next.checked_add((loads.len() - rest.len()) as u64)?;
    let proof = if jump_pad == 0 {
        proof
    } else {
        // A short branch cannot straddle the boundary from three bytes away.
        if !jump.is_multiple_of(32)
            || (jump_pad > 2 && rest.first() == Some(&0xeb))
            || (call_pad != 0 && !call.is_multiple_of(32))
        {
            return None;
        }
        Proof::AlignedRestart(count)
    };
    let back = match rest {
        [0xeb, d, ..] => jump
            .checked_add(2)?
            .checked_add_signed(i64::from(i8::from_le_bytes([*d])))?,
        [0xe9, a, b, c, d, ..] => jump
            .checked_add(5)?
            .checked_add_signed(i64::from(i32::from_le_bytes([*a, *b, *c, *d])))?,
        _ => return None,
    };
    (back == entry).then_some((target, proof))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn go_large_frame_checks_both_edges_of_the_guard() {
        let mut code = [
            0x49, 0x89, 0xe4, 0x49, 0x81, 0xec, 0x30, 0x10, 0, 0, 0x0f, 0x82, 0x30, 0, 0, 0, 0x4d,
            0x3b, 0x66, 0x10, 0x0f, 0x86, 0x26, 0, 0, 0,
        ];
        assert_eq!(stack_branch(0x1000, &code), Some(0x1040));
        code[12] += 1;
        assert_eq!(stack_branch(0x1000, &code), None);
        code[12] -= 1;
        code[22] += 1;
        assert_eq!(stack_branch(0x1000, &code), None);
        code[22] -= 1;
        code[6..10].copy_from_slice(&3968i32.to_le_bytes());
        assert_eq!(stack_branch(0x1000, &code), Some(0x1040));
        code[6..10].copy_from_slice(&3960i32.to_le_bytes());
        assert_eq!(stack_branch(0x1000, &code), None);
        code[6..10].copy_from_slice(&3968i32.to_le_bytes());
        code[6] += 1;
        assert_eq!(stack_branch(0x1000, &code), None);
    }

    #[test]
    fn go_spills_restart_after_an_aligned_jump_pad() {
        let mut path = [
            0x48, 0x89, 0x44, 0x24, 8, 0x48, 0x89, 0x5c, 0x24, 16, 0xe8, 1, 0, 0, 0, 0x48, 0x8b,
            0x44, 0x24, 8, 0x48, 0x8b, 0x5c, 0x24, 16, 0x66, 0x90, 0xeb, 0xbe, 0, 0, 0,
        ];
        let target = |bytes: &[u8]| restart(0x1000, 0x1025, bytes, 2, false).map(|p| p.0);
        assert_eq!(target(&path[..29]), Some(0x1035));
        path[27..].copy_from_slice(&[0xe9, 0xbb, 0xff, 0xff, 0xff]);
        assert_eq!(target(&path), Some(0x1035));
        assert_eq!(target(&path[..31]), None);
        assert_eq!(restart(0x1001, 0x1026, &path, 2, true), None);
        path[28] += 1;
        assert_eq!(target(&path), None);
        path[28] -= 1;
        path[25] = 0x90;
        assert_eq!(target(&path), None);
        path[25] = 0x66;
        path[24] = 8;
        assert_eq!(target(&path), None);
        path[24] = 16;
        assert_eq!(target(&path), Some(0x1035));
        path[21] = 0x89;
        assert_eq!(target(&path), None);
    }

    #[test]
    fn go_spills_separate_joint_alignment_from_call_only_evidence() {
        let mut path = [
            0x48, 0x89, 0x44, 0x24, 8, 0x48, 0x89, 0x5c, 0x24, 16, 0x48, 0x89, 0x4c, 0x24, 24,
            0x48, 0x89, 0x7c, 0x24, 32, 0x48, 0x89, 0x74, 0x24, 40, 0x0f, 0x1f, 0x44, 0, 0, 0xe8,
            1, 0, 0, 0, 0x48, 0x8b, 0x44, 0x24, 8, 0x48, 0x8b, 0x5c, 0x24, 16, 0x48, 0x8b, 0x4c,
            0x24, 24, 0x48, 0x8b, 0x7c, 0x24, 32, 0x48, 0x8b, 0x74, 0x24, 40, 0x66, 0x90, 0xe9,
            0x9b, 0xff, 0xff, 0xff,
        ];
        let (target, proof) = restart(0x1000, 0x1022, &path, 5, true).unwrap();
        assert_eq!(target, 0x1046);
        assert_eq!(proof.frame(Padding::Call), None);
        assert_eq!(
            proof.frame(Padding::CallAndJump),
            Some(crate::go_pclntab::GoFrame::Spills(5))
        );
        // Same area, but the last input is never restored.
        path[55..60].fill(0x90);
        assert_eq!(restart(0x1000, 0x1022, &path, 5, true), None);
    }

    #[test]
    fn go_spills_accept_compiler_padding_before_the_growth_call() {
        let mut path = [
            0x48, 0x89, 0x44, 0x24, 8, 0x48, 0x89, 0x5c, 0x24, 16, 0x0f, 0x1f, 0x40, 0x00, 0xe8, 1,
            0, 0, 0, 0x48, 0x8b, 0x44, 0x24, 8, 0x48, 0x8b, 0x5c, 0x24, 16, 0xeb, 0xcf,
        ];
        assert_eq!(
            restart(0x1000, 0x1012, &path, 2, false),
            Some((0x1026, Proof::Padded(2)))
        );
        assert!(restart(0x1001, 0x1013, &path, 2, false).is_none());
        assert_eq!(Proof::Padded(2).frame(Padding::Original), None);
        assert_eq!(
            Proof::Padded(2).frame(Padding::Call),
            Proof::Displaced(2).frame(Padding::Original)
        );
        path[11] = 0x10;
        assert!(restart(0x1000, 0x1012, &path, 2, true).is_none());
        path[11] = 0x1f;
        path[28] = 8;
        assert!(restart(0x1000, 0x1012, &path, 2, false).is_none());
    }

    #[test]
    fn go_frame_displaced_guard_branches_from_the_end_of_the_compare() {
        let guard = [
            0x4c, 0x8d, 0x64, 0x24, 0xc8, 0x4d, 0x3b, 0x66, 0x10, 0x76, 0x15,
        ];
        assert_eq!(stack_branch(0x1000, &guard), Some(0x1020));
        assert_eq!(stack_branch(0x1000, &guard[..10]), None);
        let wide = [
            0x4c, 0x8d, 0xa4, 0x24, 0x58, 0xff, 0xff, 0xff, 0x4d, 0x3b, 0x66, 0x10, 0x0f, 0x86,
            0x20, 1, 0, 0,
        ];
        assert_eq!(stack_branch(0x1000, &wide), Some(0x1132));
        let mut wrong = guard;
        wrong[4] = 8;
        assert_eq!(stack_branch(0x1000, &wrong), None);
    }

    #[test]
    fn only_a_matching_round_trip_to_the_entry_accounts_for_every_word() {
        let start = 0x1000;
        let split = stack_branch(start, &[0x49, 0x3b, 0x66, 0x10, 0x76, 0x1a]).unwrap();
        let mut path = [
            0x48, 0x89, 0x44, 0x24, 8, 0x48, 0x89, 0x5c, 0x24, 16, 0xe8, 1, 0, 0, 0, 0x48, 0x8b,
            0x44, 0x24, 8, 0x48, 0x8b, 0x5c, 0x24, 16, 0xeb, 0xc5,
        ];
        assert_eq!(
            restart(start, split, &path, 2, false),
            Some((0x1030, Proof::Physical(2)))
        );
        assert_eq!(
            restart(start, split, &path, 2, true),
            Some((0x1030, Proof::Displaced(2)))
        );
        assert_eq!(restart(start, split, &path, 3, false), None);
        assert_eq!(restart(start, split, &path[..26], 2, false), None);
        assert_eq!(restart(start + 1, split, &path, 2, false), None);
        path[24] = 8;
        assert_eq!(restart(start, split, &path, 2, false), None);
    }
}
