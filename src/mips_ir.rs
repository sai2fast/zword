//! Scalar data effects for the PlayStation MIPS-I profile. The caller
//! schedules delayed loads and places control effects after branch slots.

use crate::ir::{
    BinaryOp, Effect, EffectiveAddress, EffectiveAddressParts, LiftStatus, Location, RegisterSlice,
    Value,
};
use crate::mips::{AluOp, Decoded, MemoryOp, Operand, Operation};

pub(crate) fn constant32(value: u32) -> Value {
    Value::Constant {
        value: u64::from(value),
        bits: 32,
    }
}

fn gpr(index: u8, bits: u8) -> RegisterSlice {
    RegisterSlice {
        root: format!("mips_r{index}").into(),
        low_bit: 0,
        bits,
    }
}

fn read(location: Location) -> Value {
    Value::Read {
        location: Box::new(location),
    }
}

fn read_low_gpr(index: u8, bits: u8) -> Value {
    if index == 0 {
        Value::Constant {
            value: 0,
            bits: u16::from(bits),
        }
    } else {
        read(Location::Register {
            slice: gpr(index, bits),
        })
    }
}

pub(crate) fn read_gpr(index: u8) -> Value {
    read_low_gpr(index, 32)
}

fn write(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

pub(crate) fn write_gpr(index: u8, value: Value) -> Option<Effect> {
    (index != 0).then(|| {
        write(
            Location::Register {
                slice: gpr(index, 32),
            },
            value,
        )
    })
}

fn binary(op: BinaryOp, left: Value, right: Value) -> Value {
    Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits: 32,
    }
}

fn operand(value: Operand) -> Value {
    match value {
        Operand::Register(index) => read_gpr(index),
        Operand::SignedImmediate(value) => constant32(i32::from(value) as u32),
        Operand::UnsignedImmediate(value) => constant32(u32::from(value)),
    }
}

fn complement(value: Value) -> Value {
    binary(BinaryOp::Xor, value, constant32(u32::MAX))
}

fn less_than(left: Value, right: Value, signed: bool) -> Value {
    use BinaryOp::{And, Or, ShiftRight, Subtract, Xor};
    // Flip both sign bits to turn signed comparison into unsigned ordering.
    let (left, right) = if signed {
        (
            binary(Xor, left, constant32(1 << 31)),
            binary(Xor, right, constant32(1 << 31)),
        )
    } else {
        (left, right)
    };
    // Borrow out of the high bit of a - b is the unsigned less-than bit.
    let generate = binary(And, complement(left.clone()), right.clone());
    let propagate = complement(binary(Xor, left.clone(), right.clone()));
    let difference = binary(Subtract, left, right);
    let borrow = binary(Or, generate, binary(And, propagate, difference));
    binary(ShiftRight, borrow, constant32(31))
}

fn alu(op: AluOp, left: u8, right: Operand) -> Value {
    let left = read_gpr(left);
    let mut rhs = operand(right);
    match op {
        AluOp::LessThanSigned | AluOp::LessThanUnsigned => {
            return less_than(left, rhs, op == AluOp::LessThanSigned);
        }
        AluOp::Nor => return complement(binary(BinaryOp::Or, left, rhs)),
        AluOp::ShiftLeft | AluOp::ShiftRight | AluOp::ShiftArithmeticRight
            if matches!(right, Operand::Register(_)) =>
        {
            rhs = binary(BinaryOp::And, rhs, constant32(31));
        }
        _ => {}
    }
    let operation = match op {
        AluOp::Add => BinaryOp::Add,
        AluOp::Subtract => BinaryOp::Subtract,
        AluOp::ShiftLeft => BinaryOp::ShiftLeft,
        AluOp::ShiftRight => BinaryOp::ShiftRight,
        AluOp::ShiftArithmeticRight => BinaryOp::ShiftArithmeticRight,
        AluOp::And => BinaryOp::And,
        AluOp::Or => BinaryOp::Or,
        AluOp::Xor => BinaryOp::Xor,
        _ => unreachable!("the caller selects a scalar nontrapping operation"),
    };
    binary(operation, left, rhs)
}

fn address(base: u8, offset: i16) -> EffectiveAddress {
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base: (base != 0).then(|| gpr(base, 32)),
        index: None,
        index_signed: false,
        scale: 1,
        displacement: if base == 0 { 0 } else { i64::from(offset) },
        address_bits: 32,
        absolute: (base == 0).then(|| u64::from(i32::from(offset) as u32)),
        align_down: 0,
    })
}

fn aligned_load(destination: u8, address: EffectiveAddress, bits: u16, signed: bool) -> Effect {
    // The memory read still occurs when the loaded value is discarded.
    if destination == 0 {
        return Effect::DiscardLoad { address, bits };
    }
    let value = read(Location::Memory { address, bits });
    let value = if bits == 32 {
        value
    } else {
        Value::Extend {
            value: Box::new(value),
            bits: 32,
            signed,
        }
    };
    write(
        Location::Register {
            slice: gpr(destination, 32),
        },
        value,
    )
}

fn product_register(high: bool) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: if high { "mips_hi" } else { "mips_lo" }.into(),
            bits: 32,
            low_bit: 0,
        },
    }
}

fn write_product(low: Value, high: Value) -> Vec<Effect> {
    vec![
        write(product_register(false), low),
        write(product_register(true), high),
    ]
}

fn multiply(left: u8, right: u8, signed: bool) -> Vec<Effect> {
    let extend = |index| {
        Box::new(Value::Extend {
            value: Box::new(read_gpr(index)),
            bits: 64,
            signed,
        })
    };
    let product = Value::Binary {
        op: BinaryOp::Multiply,
        left: extend(left),
        right: extend(right),
        bits: 64,
    };
    // A write to a 32-bit product register keeps the low 32 bits of
    // its input. Shift the high half down before the HI write.
    let high = Value::Binary {
        op: BinaryOp::ShiftRight,
        left: Box::new(product.clone()),
        right: Box::new(constant32(32)),
        bits: 64,
    };
    write_product(product, high)
}

fn divide(left: u8, right: u8, signed: bool) -> Vec<Effect> {
    let half = |remainder| Value::MipsDivide {
        left: Box::new(read_gpr(left)),
        right: Box::new(read_gpr(right)),
        signed,
        remainder,
    };
    write_product(half(false), half(true))
}

fn opaque(reason: &str) -> (LiftStatus, Vec<Effect>) {
    (
        LiftStatus::Opaque,
        vec![Effect::Opaque {
            reason: reason.into(),
        }],
    )
}

/// Lift one non-control instruction after the surrounding scheduler has
/// accounted for its load delay. Memory effects model successful accesses;
/// product effects model the completed state, without interruption or restart.
pub(crate) fn lift(decoded: &Decoded, hi_lo: bool) -> (LiftStatus, Vec<Effect>) {
    let effect = match decoded.operation {
        Operation::Nop => None,
        Operation::Alu {
            op: AluOp::TrappingAdd | AluOp::TrappingSubtract,
            ..
        } => {
            return opaque("MIPS signed arithmetic overflow exceptions are not lifted");
        }
        Operation::Alu {
            op,
            destination,
            left,
            right,
        } => write_gpr(destination, alu(op, left, right)),
        Operation::LoadUpper {
            destination,
            immediate,
        } => write_gpr(destination, constant32(u32::from(immediate) << 16)),
        Operation::Memory {
            op,
            register,
            base,
            offset,
        } => {
            let address = address(base, offset);
            match op {
                MemoryOp::Load { bits, signed } => {
                    Some(aligned_load(register, address, bits, signed))
                }
                MemoryOp::Store { bits } => Some(write(
                    Location::Memory { address, bits },
                    read_low_gpr(register, bits as u8),
                )),
                MemoryOp::UnalignedLoad | MemoryOp::UnalignedStore => {
                    return opaque("MIPS unaligned word merge instructions are not lifted");
                }
            }
        }
        Operation::ReadProductRegister { destination, high } => {
            write_gpr(destination, read(product_register(high)))
        }
        Operation::WriteProductRegister { source, high } => {
            Some(write(product_register(high), read_gpr(source)))
        }
        Operation::Multiply { .. } | Operation::Divide { .. } if !hi_lo => {
            return opaque("MIPS HI/LO multiply and divide are not lifted");
        }
        Operation::Multiply {
            left,
            right,
            signed,
        } => return (LiftStatus::Exact, multiply(left, right, signed)),
        Operation::Divide {
            left,
            right,
            signed,
        } => {
            // The two writes still bound the effect when the divisor is zero
            // or a signed quotient overflows. Those results remain unmodeled.
            return (LiftStatus::Partial, divide(left, right, signed));
        }
        Operation::Transfer => return opaque("MIPS delayed transfer requires block scheduling"),
        Operation::Opaque(reason) => return opaque(reason),
    };
    (LiftStatus::Exact, vec![effect.unwrap_or(Effect::Nop)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::eval::Machine;

    #[test]
    fn signed_and_unsigned_less_than_distinguish_high_bits_and_equality() {
        let machine = Machine::new(0);
        let values = [
            0,
            1,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_0001,
            0xffff_fffe,
            u32::MAX,
        ];
        for left in values {
            for right in values {
                for signed in [false, true] {
                    let expected = if signed {
                        (left as i32) < (right as i32)
                    } else {
                        left < right
                    };
                    let value = less_than(constant32(left), constant32(right), signed);
                    assert_eq!(machine.value(&value).unwrap(), Some(u128::from(expected)));
                }
            }
        }
    }

    #[test]
    fn scalar_memory_retains_width_and_a_discarded_register_load() {
        let decode = |word: u32| crate::mips::decode(0x8001_0000, &word.to_le_bytes()).unwrap();
        let (status, effects) = lift(&decode(0x8002_fffc), false);
        assert_eq!(status, LiftStatus::Exact);
        assert!(matches!(&effects[..], [Effect::Write {
            value: Value::Extend { signed: true, bits: 32, value },
            ..
        }] if matches!(value.as_ref(), Value::Read { location }
            if matches!(location.as_ref(), Location::Memory { bits: 8, address }
                if address.absolute == Some(0xffff_fffc) && address.address_bits == 32))));

        let (status, effects) = lift(&decode(0x8fa0_0004), false);
        assert_eq!(status, LiftStatus::Exact);
        assert!(
            matches!(&effects[..], [Effect::DiscardLoad { bits: 32, address }]
            if address.base.as_ref().is_some_and(|base| base.root == "mips_r29")
                && address.displacement == 4)
        );
    }

    fn product_values(effects: &[Effect]) -> (&Value, &Value) {
        let [
            Effect::Write {
                destination: low,
                value: low_value,
                zero_extend_upper: false,
            },
            Effect::Write {
                destination: high,
                value: high_value,
                zero_extend_upper: false,
            },
        ] = effects
        else {
            panic!("expected exactly the two HI/LO writes: {effects:?}");
        };
        assert_eq!(low, &product_register(false));
        assert_eq!(high, &product_register(true));
        (low_value, high_value)
    }

    #[test]
    fn multiply_writes_the_halves_of_the_full_signed_or_unsigned_product() {
        for (function, signed) in [(0x18, true), (0x19, false)] {
            let word: u32 = (5 << 21) | (6 << 16) | function;
            let decoded = crate::mips::decode(0x8001_0000, &word.to_le_bytes()).unwrap();
            let (status, effects) = lift(&decoded, true);
            assert_eq!(status, LiftStatus::Exact);
            let (lo, hi) = product_values(&effects);
            for seed in 0..128 {
                let machine = Machine::new(seed);
                let left = machine.register("mips_r5").unwrap() as u32;
                let right = machine.register("mips_r6").unwrap() as u32;
                let expected = if signed {
                    (i64::from(left as i32) * i64::from(right as i32)) as u64
                } else {
                    u64::from(left) * u64::from(right)
                };
                assert_eq!(machine.value(lo).unwrap().unwrap() as u32, expected as u32);
                assert_eq!(machine.value(hi).unwrap(), Some(u128::from(expected >> 32)));
            }
        }
    }

    #[test]
    fn div_and_divu_keep_only_the_typed_quotient_and_remainder_writes() {
        for (function, signed) in [(0x1a, true), (0x1b, false)] {
            let word: u32 = (5 << 21) | (6 << 16) | function;
            let decoded = crate::mips::decode(0x8001_0000, &word.to_le_bytes()).unwrap();
            let (status, effects) = lift(&decoded, true);
            assert_eq!(status, LiftStatus::Partial);
            let (lo, hi) = product_values(&effects);
            for (value, remainder) in [(lo, false), (hi, true)] {
                assert_eq!(
                    value,
                    &Value::MipsDivide {
                        left: Box::new(read_gpr(5)),
                        right: Box::new(read_gpr(6)),
                        signed,
                        remainder,
                    }
                );
            }
        }
    }

    #[test]
    fn older_profiles_preserve_the_published_opaque_instruction_effects() {
        for word in 0x00a6_0018u32..=0x00a6_001b {
            let decoded = crate::mips::decode(0x8001_0000, &word.to_le_bytes()).unwrap();
            assert_eq!(
                lift(&decoded, false),
                (
                    LiftStatus::Opaque,
                    vec![Effect::Opaque {
                        reason: "MIPS HI/LO multiply and divide are not lifted".into(),
                    }]
                )
            );
        }
    }
}
