//! ARM64 code the Windows linker makes for imports.

use crate::image::Image;

fn word(code: &[u8], index: usize) -> Option<u32> {
    let bytes = code.get(4 * index..4 * index + 4)?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

fn page(word: u32, address: u64, register: u32) -> Option<u64> {
    if word & 0x9f00_001f != 0x9000_0000 | register {
        return None;
    }
    let pages = (word >> 5 & 0x7_ffff) << 2 | word >> 29 & 3;
    let offset = i64::from((pages << 11) as i32 >> 11) << 12;
    (address & !0xfff).checked_add_signed(offset)
}

/// The address `adrp xN, page; add xN, xN, #low` at `index` puts in xN.
fn formed(code: &[u8], index: usize, address: u64, register: u32) -> Option<u64> {
    let page = page(word(code, index)?, address + 4 * index as u64, register)?;
    let add = word(code, index + 1)?;
    (add & 0xffc0_03ff == 0x9100_0000 | register << 5 | register)
        .then(|| page + u64::from(add >> 10 & 0xfff))
}

/// The target of the `b` in `word`.
pub(crate) fn branch(word: u32, address: u64) -> Option<u64> {
    let offset = i64::from((word << 6) as i32 >> 4);
    (word >> 26 == 5).then(|| address.wrapping_add_signed(offset))
}

/// The slot an import stub jumps through:
/// `adrp xN, page; ldr xN, [xN, #low]; br xN`.
pub(crate) fn import_stub(address: u64, code: &[u8]) -> Option<u64> {
    let jump = word(code, 2)?;
    let register = jump >> 5 & 31;
    let load = word(code, 1)?;
    if jump & 0xffff_fc1f != 0xd61f_0000
        || load & 0xffc0_03ff != 0xf940_0000 | register << 5 | register
    {
        return None;
    }
    page(word(code, 0)?, address, register)?.checked_add(u64::from(load >> 10 & 0xfff) * 8)
}

/// The import table row and the tail merge routine of a delay-load thunk:
/// `adrp x17, row; add x17, x17, #low; b merge`.
pub(crate) fn delay_load(address: u64, code: &[u8]) -> Option<(u64, u64)> {
    let merge = branch(word(code, 2)?, address + 8)?;
    Some((formed(code, 0, address, 17)?, merge))
}

/// The routine the delay-load thunks of one module share. It passes the
/// module's descriptor in X0 and the row in X1 to the delay-load helper and
/// jumps to the address the helper returns.
pub(crate) struct TailMerge {
    pub descriptor: u64,
    pub call: u64,
    pub jump: u64,
}

pub(crate) fn tail_merge(image: &Image, address: u64) -> Option<TailMerge> {
    const MOV_X1_X17: u32 = 0xaa11_03e1;
    const MOV_X16_X0: u32 = 0xaa00_03f0;
    const BR_X16: u32 = 0xd61f_0200;
    const MAX_INSTRUCTIONS: usize = 40;
    let code = image.read_code(address, 4 * MAX_INSTRUCTIONS).ok()?;
    let words: Vec<u32> = (0..MAX_INSTRUCTIONS)
        .map_while(|index| word(&code, index))
        .collect();
    let jump = words.iter().position(|&word| word == BR_X16)?;
    // The one call: BL or BLR.
    let call = words[..jump]
        .iter()
        .position(|&word| word >> 26 == 0x25 || word & 0xffff_fc1f == 0xd63f_0000)?;
    let transfers = |word: &u32| {
        word >> 26 & 0x1f == 5
            || word >> 25 & 0x3f == 0x1a
            || word >> 25 == 0x6b
            || word >> 24 == 0x54
    };
    if words[..call]
        .iter()
        .chain(&words[call + 1..jump])
        .any(transfers)
        || words.get(call + 1) != Some(&MOV_X16_X0)
        || !words[..call].contains(&MOV_X1_X17)
    {
        return None;
    }
    let descriptor = (0..call)
        .rev()
        .find_map(|index| formed(&code, index, address, 0))?;
    let at = |index: usize| address + 4 * index as u64;
    Some(TailMerge {
        descriptor,
        call: at(call),
        jump: at(jump),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn an_import_stub_gives_the_slot_it_jumps_through() {
        // adrp x16, 0x5000; ldr x16, [x16, #0x18]; br x16
        let stub = [0x9000_0030, 0xf940_0e10, 0xd61f_0200];
        assert_eq!(import_stub(0x1010, &bytes(&stub)), Some(0x5018));
        // br x17, and a load of another register
        assert_eq!(
            import_stub(0x1010, &bytes(&[stub[0], stub[1], 0xd61f_0220])),
            None
        );
        assert_eq!(
            import_stub(0x1010, &bytes(&[stub[0], 0xf940_0e11, stub[2]])),
            None
        );
        assert_eq!(import_stub(0x1010, &bytes(&stub[..2])), None);
    }

    #[test]
    fn a_delay_load_thunk_gives_its_row_and_the_shared_routine() {
        // adrp x17, 0x5000; add x17, x17, #0x40; b .+0x100
        let thunk = [0x9000_0031, 0x9101_0231, 0x1400_0040];
        assert_eq!(delay_load(0x1000, &bytes(&thunk)), Some((0x5040, 0x1108)));
        // adrp x16
        assert_eq!(
            delay_load(0x1000, &bytes(&[0x9000_0030, thunk[1], thunk[2]])),
            None
        );
    }
}
