//! Recognize a contiguous AArch64 load and relative branch sequence.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct JumpTableRead {
    pub table: u64,
    pub relative_base: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct GuardedDispatch {
    pub table: u64,
    pub relative_base: u64,
    pub entries: u16,
}

/// The unsigned comparison and conditional select constrain the index
/// loaded by the dispatch to 0..=bound whenever execution follows the
/// entire sequence from `pc`.
pub(super) fn guarded_dispatch(words: [u32; 8], pc: u64) -> Option<GuardedDispatch> {
    let [
        compare,
        select,
        adrp,
        table_add,
        load,
        adr,
        target_add,
        branch,
    ] = words;
    // CMP Xindex, #bound is SUBS XZR, Xindex, #bound with no shift.
    if compare & 0xffc0_001f != 0xf100_001f {
        return None;
    }
    let index = (compare >> 5) & 31;
    let bound = (compare >> 10) & 0xfff;
    // CSEL Xindex, Xindex, XZR, LS keeps the index when <= bound
    // unsigned and otherwise clamps it to zero.
    if index == 31
        || bound >= 256
        || select != (0x9a9f_9000 | (index << 5) | index)
        || (load >> 16) & 31 != index
    {
        return None;
    }
    let JumpTableRead {
        table,
        relative_base,
    } = relative_dispatch(
        [adrp, table_add, load, adr, target_add, branch],
        pc.checked_add(8)?,
    )?;
    Some(GuardedDispatch {
        table,
        relative_base,
        entries: bound as u16 + 1,
    })
}

/// Decode only the dispatch instructions. A caller must independently
/// establish reachability, validate the mapping, and read the table bytes.
pub(super) fn relative_dispatch(words: [u32; 6], pc: u64) -> Option<JumpTableRead> {
    let [adrp, table_add, load, adr, target_add, branch] = words;
    if pc & 3 != 0
        || adrp & 0x9f00_0000 != 0x9000_0000
        || table_add & 0xff80_0000 != 0x9100_0000
        || load & 0xffe0_fc00 != 0xb8a0_7800
        || adr & 0x9f00_0000 != 0x1000_0000
        || target_add & 0xffe0_fc00 != 0x8b00_0000
    {
        return None;
    }
    pc.checked_add(24)?;

    // ADRP Xbase; ADD Xbase, Xbase, #imm;
    // LDRSW Xoffset, [Xbase, Xindex, LSL #2].
    let base = adrp & 31;
    let index = (load >> 16) & 31;
    let offset = load & 31;
    if base == 31
        || index == base
        || offset == 31
        || table_add & 31 != base
        || (table_add >> 5) & 31 != base
        || (load >> 5) & 31 != base
    {
        return None;
    }
    let shift = if table_add & (1 << 22) != 0 { 12 } else { 0 };
    let low = u64::from((table_add >> 10) & 0xfff) << shift;
    let table = (pc & !0xfff)
        .checked_add_signed(pc_relative_immediate(adrp) * 4096)?
        .checked_add(low)?;

    // ADR Xrelative; ADD Xtarget, Xrelative, Xoffset; BR Xtarget.
    let relative = adr & 31;
    let lhs = (target_add >> 5) & 31;
    let rhs = (target_add >> 16) & 31;
    let target = target_add & 31;
    let uses_live_values = (lhs, rhs) == (relative, offset) || (lhs, rhs) == (offset, relative);
    if relative == 31
        || relative == offset
        || !uses_live_values
        || target == 31
        || branch != (0xd61f_0000 | (target << 5))
    {
        return None;
    }
    let relative_base = (pc + 12).checked_add_signed(pc_relative_immediate(adr))?;
    Some(JumpTableRead {
        table,
        relative_base,
    })
}

fn pc_relative_immediate(word: u32) -> i64 {
    let immediate = (((word >> 5) & 0x7ffff) << 2) | ((word >> 29) & 3);
    i64::from((immediate as i32) << 11 >> 11)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORIGINAL_DISPATCH: [u32; 6] = [
        0x9000_0011,
        0x9129_6231,
        0xb8b0_7a30,
        0x1000_0011,
        0x8b10_0230,
        0xd61f_0200,
    ];

    const GUARDED_DISPATCH: [u32; 8] = [
        0xf100_3e1f, // CMP X16, #15
        0x9a9f_9210, // CSEL X16, X16, XZR, LS
        ORIGINAL_DISPATCH[0],
        ORIGINAL_DISPATCH[1],
        ORIGINAL_DISPATCH[2],
        ORIGINAL_DISPATCH[3],
        ORIGINAL_DISPATCH[4],
        ORIGINAL_DISPATCH[5],
    ];

    #[test]
    fn verifies_unsigned_clamp_for_the_loaded_index() {
        let expected = GuardedDispatch {
            table: 0x19a58,
            relative_base: 0x196d8,
            entries: 16,
        };
        assert_eq!(guarded_dispatch(GUARDED_DISPATCH, 0x196c4), Some(expected));
        let mut words = GUARDED_DISPATCH;
        words[0] = 0xf103_fe1f; // CMP X16, #255
        assert_eq!(
            guarded_dispatch(words, 0x196c4),
            Some(GuardedDispatch {
                entries: 256,
                ..expected
            })
        );
        words[0] = 0xf104_021f; // CMP X16, #256
        assert_eq!(guarded_dispatch(words, 0x196c4), None);
    }

    #[test]
    fn rejects_signed_or_narrow_checks_and_index_clobbers() {
        for (index, bit_flip) in [
            (0, 1 << 31), // Compare W16, leaving X16's high bits unchecked.
            (0, 1 << 22), // Shift the comparison bound by 12.
            (0, 1 << 5),  // Compare an unrelated register.
            (1, 4 << 12), // CSEL uses LE, a signed comparison.
            (1, 1 << 10), // Change CSEL to CSINC.
            (1, 1 << 16), // Select X30 instead of zero.
            (1, 1),       // Leave the loaded index unchanged.
            (4, 2 << 16), // The load bypasses the clamped index.
        ] {
            let mut words = GUARDED_DISPATCH;
            words[index] ^= bit_flip;
            assert_eq!(
                guarded_dispatch(words, 0x196c4),
                None,
                "{index}:{bit_flip:#x}"
            );
        }
    }

    #[test]
    fn original_sequence_and_commuted_add() {
        let expected = Some(JumpTableRead {
            table: 0x19a58,
            relative_base: 0x196d8,
        });
        assert_eq!(relative_dispatch(ORIGINAL_DISPATCH, 0x196cc), expected);
        let mut words = ORIGINAL_DISPATCH;
        words[4] = 0x8b11_0210; // ADD X16, X16, X17
        assert_eq!(relative_dispatch(words, 0x196cc), expected);
    }

    #[test]
    fn rejects_changed_dataflow_and_addressing_modes() {
        for (index, bit_flip) in [
            (0, 1 << 31), // ADRP -> ADR
            (1, 1 << 5),  // Another input register
            (1, 1 << 23), // Reserved encoding bit
            (2, 1 << 12), // Remove LSL #2
            (2, 1 << 16), // Load index becomes X17, already the table address
            (3, 1),       // ADR overwrites the loaded signed offset
            (4, 1 << 10), // Shift the saved offset before addition
            (5, 1 << 5),  // Branch to an unrelated register
            (5, 1 << 21), // BR -> BLR
        ] {
            let mut words = ORIGINAL_DISPATCH;
            words[index] ^= bit_flip;
            assert_eq!(
                relative_dispatch(words, 0x196cc),
                None,
                "{index}:{bit_flip:#x}"
            );
        }
    }

    #[test]
    fn signed_address_immediates_are_checked() {
        let mut words = ORIGINAL_DISPATCH;
        words[0] = 0xf0ff_fff1; // ADRP X17, #-4096
        words[3] = 0x10ff_ff11; // ADR X17, #-32
        assert_eq!(
            relative_dispatch(words, 0x3000),
            Some(JumpTableRead {
                table: 0x2a58,
                relative_base: 0x2fec,
            })
        );
        assert_eq!(relative_dispatch(words, 0), None);
        assert_eq!(relative_dispatch(words, 0x3002), None);
        assert_eq!(relative_dispatch(words, !3), None);
        words[0] = 0xb000_0011; // ADRP X17, #4096
        assert_eq!(relative_dispatch(words, !0xfff), None);
    }
}
