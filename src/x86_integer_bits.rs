//! Scalar x86 bit tests, scans, and counts in the decoded feature profile.

use iced_x86::{Instruction, Mnemonic, OpKind};

use super::{
    Effect, LiftStatus, Location, Value, X86BitCountOp, X86BitUpdate,
    effective_address_with_absolute, location_bits, read, register_slice,
};

pub(super) fn lift(
    instruction: &Instruction,
    allow_mem_reg: bool,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.has_lock_prefix() {
        return None;
    }
    lift_with_any_prefix(instruction, allow_mem_reg)
}

/// Lift the successful execution of the instruction, including a form
/// whose LOCK prefix the caller records separately.
pub(super) fn lift_with_any_prefix(
    instruction: &Instruction,
    allow_mem_reg: bool,
) -> Option<(LiftStatus, Vec<Effect>)> {
    use Mnemonic::*;
    if instruction.op_count() != 2 {
        return None;
    }
    let effect = match instruction.mnemonic() {
        Bt => bit_test(instruction, None, allow_mem_reg)?,
        Bts => bit_test(instruction, Some(X86BitUpdate::Set), allow_mem_reg)?,
        Btr => bit_test(instruction, Some(X86BitUpdate::Reset), allow_mem_reg)?,
        Btc => bit_test(instruction, Some(X86BitUpdate::Complement), allow_mem_reg)?,
        Bsf => bit_count(instruction, X86BitCountOp::ForwardScan)?,
        Bsr => bit_count(instruction, X86BitCountOp::ReverseScan)?,
        Popcnt => bit_count(instruction, X86BitCountOp::Population)?,
        Lzcnt => bit_count(instruction, X86BitCountOp::LeadingZeros)?,
        Tzcnt => bit_count(instruction, X86BitCountOp::TrailingZeros)?,
        _ => return None,
    };
    Some((LiftStatus::Exact, vec![effect]))
}

fn bit_test(
    instruction: &Instruction,
    update: Option<X86BitUpdate>,
    allow_mem_reg: bool,
) -> Option<Effect> {
    let target = rm(instruction, 0)?;
    let bits = location_bits(&target);
    if !matches!(bits, 16 | 32 | 64) {
        return None;
    }
    let index = match instruction.op1_kind() {
        OpKind::Immediate8 => Value::Constant {
            value: u64::from(instruction.immediate8()),
            bits: 8,
        },
        OpKind::Register if allow_mem_reg || matches!(target, Location::Register { .. }) => {
            let slice = register_slice(instruction.op1_register())?;
            if u16::from(slice.bits) != bits {
                return None;
            }
            read(Location::Register { slice })
        }
        _ => return None,
    };
    Some(Effect::X86BitTest {
        target,
        index,
        update,
        bits,
    })
}

fn bit_count(instruction: &Instruction, op: X86BitCountOp) -> Option<Effect> {
    if instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = register_slice(instruction.op0_register())?;
    let source = rm(instruction, 1)?;
    if !matches!(destination.bits, 16 | 32 | 64)
        || location_bits(&source) != u16::from(destination.bits)
    {
        return None;
    }
    Some(Effect::X86BitCount {
        op,
        destination,
        source: read(source),
    })
}

fn rm(instruction: &Instruction, index: u32) -> Option<Location> {
    match instruction.op_kind(index) {
        OpKind::Register => Some(Location::Register {
            slice: register_slice(instruction.op_register(index))?,
        }),
        OpKind::Memory => Some(Location::Memory {
            address: effective_address_with_absolute(instruction, true)?,
            bits: u16::try_from(instruction.memory_size().size().checked_mul(8)?).ok()?,
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use iced_x86::{Decoder, DecoderOptions};

    use super::*;

    fn decode(bytes: &[u8]) -> Instruction {
        let instruction = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::NONE).decode();
        assert!(!instruction.is_invalid());
        assert_eq!(instruction.len(), bytes.len());
        instruction
    }

    fn effect(bytes: &[u8]) -> Effect {
        let (status, mut effects) = lift(&decode(bytes), true).expect("supported bit instruction");
        assert_eq!(status, LiftStatus::Exact);
        assert_eq!(effects.len(), 1);
        effects.remove(0)
    }

    #[test]
    fn distinguishes_local_bit_operands_from_signed_memory_bit_strings() {
        assert!(matches!(
            effect(&[0x48, 0x0f, 0xab, 0xc1]), // bts rcx,rax
            Effect::X86BitTest {
                target: Location::Register { slice }, index,
                update: Some(X86BitUpdate::Set), bits: 64,
            } if slice.root == "rcx" && index == read(Location::Register {
                slice: register_slice(iced_x86::Register::RAX).unwrap(),
            })
        ));
        assert!(matches!(
            effect(&[0x64, 0x66, 0x0f, 0xba, 0x30, 0xff]), // btr word ptr fs:[rax],255
            Effect::X86BitTest {
                target: Location::Memory { address, bits: 16 },
                index: Value::Constant { value: 255, bits: 8 },
                update: Some(X86BitUpdate::Reset), bits: 16,
            } if address.segment.as_deref() == Some("fs") && address.base.as_ref().is_some_and(|base| base.root == "rax")
        ));
        assert!(matches!(
            effect(&[0x0f, 0xba, 0xf8, 0xfc]), // btc eax,252
            Effect::X86BitTest {
                update: Some(X86BitUpdate::Complement),
                bits: 32,
                ..
            }
        ));
        assert!(matches!(
            effect(&[0x0f, 0xa3, 0xc0]), // bt eax,eax
            Effect::X86BitTest {
                update: None,
                bits: 32,
                ..
            }
        ));
        assert!(matches!(
            effect(&[0x48, 0x0f, 0xbb, 0x08]), // btc [rax],rcx
            Effect::X86BitTest {
                target: Location::Memory { bits: 64, .. },
                index: Value::Read { .. },
                update: Some(X86BitUpdate::Complement),
                bits: 64,
            }
        ));
        assert!(lift(&decode(&[0x48, 0x0f, 0xbb, 0x08]), false).is_none());
        assert!(lift(&decode(&[0xf0, 0x48, 0x0f, 0xba, 0x28, 0x23]), true).is_none());
    }

    #[test]
    fn decodes_scans_and_counts_with_mandatory_prefixes_and_widths() {
        for (bytes, expected, width, memory) in [
            (
                &[0x66, 0x0f, 0xbc, 0xc1][..],
                X86BitCountOp::ForwardScan,
                16,
                false,
            ),
            (&[0x0f, 0xbd, 0xc1], X86BitCountOp::ReverseScan, 32, false),
            (
                &[0xf3, 0x48, 0x0f, 0xb8, 0x08],
                X86BitCountOp::Population,
                64,
                true,
            ),
            (
                &[0xf3, 0x48, 0x0f, 0xbd, 0xc1],
                X86BitCountOp::LeadingZeros,
                64,
                false,
            ),
            (
                &[0x66, 0xf3, 0x0f, 0xbc, 0x08],
                X86BitCountOp::TrailingZeros,
                16,
                true,
            ),
        ] {
            let Effect::X86BitCount {
                op,
                destination,
                source: Value::Read { location },
            } = effect(bytes)
            else {
                panic!("expected scalar bit count")
            };
            assert_eq!(op, expected);
            assert_eq!(destination.bits, width);
            assert_eq!(location_bits(&location), u16::from(width));
            assert_eq!(matches!(*location, Location::Memory { .. }), memory);
        }
    }
}
