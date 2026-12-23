//! Successful scalar transfers for verified A32 and Thumb encodings.

use super::{
    ArmMode, Effect, EffectiveAddress, EffectiveAddressParts, LiftStatus, Lifted, Location, Value,
    read_location, register,
};

pub(super) fn lift(mode: ArmMode, bytes: &[u8], pc: u64) -> Option<Lifted> {
    match (mode, bytes) {
        (ArmMode::Arm, &[b0, b1, b2, b3]) => {
            let word = u32::from_le_bytes([b0, b1, b2, b3]);
            if word & 0xff7f_0000 != 0xe51f_0000 {
                return None;
            }
            let rt = (word >> 12) & 0xf;
            let displacement = literal_displacement(word & 0xfff, word & 0x0080_0000 != 0);
            load_literal(rt, pc, 8, displacement)
        }
        (ArmMode::Thumb, &[lo, hi]) => lift_t16(u32::from(u16::from_le_bytes([lo, hi])), pc),
        (ArmMode::Thumb, &[b0, b1, b2, b3]) => {
            let first = u32::from(u16::from_le_bytes([b0, b1]));
            let second = u32::from(u16::from_le_bytes([b2, b3]));
            lift_t32(first, second, pc)
        }
        _ => None,
    }
}

fn lift_t16(word: u32, pc: u64) -> Option<Lifted> {
    let rn = (word >> 3) & 7;
    let rt = word & 7;
    match word {
        0x4800..=0x4fff => load_literal((word >> 8) & 7, pc, 4, ((word & 0xff) * 4) as i32),
        0x5000..=0x5fff => {
            let rm = (word >> 6) & 7;
            let (load, bits, signed) = match (word >> 9) & 7 {
                0 => (false, 32, false),
                1 => (false, 16, false),
                2 => (false, 8, false),
                3 => (true, 8, true),
                4 => (true, 32, false),
                5 => (true, 16, false),
                6 => (true, 8, false),
                7 => (true, 16, true),
                _ => unreachable!(),
            };
            transfer(load, rt, bits, signed, address(Some(rn), Some(rm), 0, None))
        }
        0x7000..=0x8fff => {
            let bits = if word < 0x8000 { 8 } else { 16 };
            let offset = i64::from((word >> 6) & 0x1f) * i64::from(bits / 8);
            transfer(
                word & 0x800 != 0,
                rt,
                bits,
                false,
                address(Some(rn), None, offset, None),
            )
        }
        _ => None,
    }
}

fn lift_t32(first: u32, second: u32, pc: u64) -> Option<Lifted> {
    let rn = first & 0xf;
    let rt = second >> 12;
    let imm12 = second & 0xfff;
    if first & 0xff7f == 0xf85f {
        return load_literal(rt, pc, 4, literal_displacement(imm12, first & 0x80 != 0));
    }
    match first & 0xfff0 {
        0xf8c0 | 0xf8d0 if rn != 15 => transfer(
            first & 0x10 != 0,
            rt,
            32,
            false,
            address(Some(rn), None, i64::from(imm12), None),
        ),
        _ => None,
    }
}

fn literal_displacement(imm12: u32, add: bool) -> i32 {
    if add { imm12 as i32 } else { -(imm12 as i32) }
}

fn load_literal(rt: u32, pc: u64, bias: u32, displacement: i32) -> Option<Lifted> {
    let base = (pc as u32).wrapping_add(bias) & !3;
    let target = u64::from(base.wrapping_add_signed(displacement));
    transfer(true, rt, 32, false, address(None, None, 0, Some(target)))
}

pub(super) fn address(
    base: Option<u32>,
    index: Option<u32>,
    displacement: i64,
    absolute: Option<u64>,
) -> EffectiveAddress {
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base: base.map(register),
        index: index.map(register),
        index_signed: false,
        scale: 1,
        displacement,
        address_bits: 32,
        absolute,
        align_down: 0,
    })
}

pub(super) fn transfer(
    load: bool,
    rt: u32,
    bits: u16,
    signed: bool,
    address: EffectiveAddress,
) -> Option<Lifted> {
    if rt == 15 {
        return None;
    }
    let memory = Location::Memory { address, bits };
    let mut slice = register(rt);
    let (destination, value) = if load {
        let mut value = read_location(memory);
        if bits < 32 {
            value = Value::Extend {
                value: Box::new(value),
                bits: 32,
                signed,
            };
        }
        (Location::Register { slice }, value)
    } else {
        slice.bits = bits as u8;
        (memory, read_location(Location::Register { slice }))
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination,
            value,
            zero_extend_upper: false,
        }],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thumb_subword_loads_and_stores_keep_access_width() {
        // LDRSB r4, [r0, r1] and STRB r2, [r0, r1].
        let (_, effects) = lift(ArmMode::Thumb, &[0x44, 0x56], 0x20108).unwrap();
        assert!(matches!(effects.as_slice(), [Effect::Write {
            destination: Location::Register { slice },
            value: Value::Extend { value, signed: true, bits: 32 },
            ..
        }] if *slice == register(4) && matches!(value.as_ref(), Value::Read { location }
            if matches!(location.as_ref(), Location::Memory { address, bits: 8 }
                if address.base == Some(register(0)) && address.index == Some(register(1))))));
        let (_, effects) = lift(ArmMode::Thumb, &[0x42, 0x54], 0x20126).unwrap();
        assert!(matches!(effects.as_slice(), [Effect::Write {
            destination: Location::Memory { bits: 8, .. },
            value: Value::Read { location }, ..
        }] if matches!(location.as_ref(), Location::Register { slice }
            if slice.root == "arm_r2" && slice.low_bit == 0 && slice.bits == 8)));
    }

    #[test]
    fn thumb_literal_aligns_pc_and_wraps_the_32_bit_address() {
        let (_, effects) = lift(ArmMode::Thumb, &[0xdf, 0xf8, 0x10, 0x30], 0x20156).unwrap();
        assert!(matches!(effects.as_slice(), [Effect::Write {
            value: Value::Read { location }, ..
        }] if matches!(location.as_ref(), Location::Memory { address, bits: 32 }
            if address.absolute == Some(0x20168))));
        let (_, effects) = lift(ArmMode::Thumb, &[0x5f, 0xf8, 0x08, 0x20], 0xffff_fffc).unwrap();
        assert!(matches!(effects.as_slice(), [Effect::Write {
            value: Value::Read { location }, ..
        }] if matches!(location.as_ref(), Location::Memory { address, bits: 32 }
            if address.absolute == Some(0xffff_fff8))));
    }
}
