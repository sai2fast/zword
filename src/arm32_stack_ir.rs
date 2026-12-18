//! Successful stack transfers and Armv7 interworking returns for verified encodings.

use iced_x86::FlowControl;

use super::{
    ArmMode, BinaryOp, Decoded, Effect, LiftStatus, Location, arm32, binary, constant, memory,
    read, read_location, register, unsupported,
};

enum StackOp {
    Push(u16),
    Pop(u16),
    LoadReturn(u32),
    FrameReturn(u16),
    BranchExchangeReturn,
    InvalidList,
}

const SP: u32 = 13;
const LR: u32 = 14;
const PC: u32 = 15;

/// `frames` (IR schema 62) adds the A32 forms of an APCS frame: a push of
/// the PC and the `LDM SP, {..., SP, PC}` return.
pub(super) fn lift(
    mode: ArmMode,
    bytes: &[u8],
    decoded: &Decoded,
    frames: bool,
) -> Option<(LiftStatus, Vec<Effect>)> {
    let operation = match (mode, bytes) {
        (ArmMode::Arm, &[b0, b1, b2, b3]) => {
            decode_a32(u32::from_le_bytes([b0, b1, b2, b3]), bytes, frames)
        }
        (ArmMode::Thumb, &[lo, hi]) => decode_t16(u16::from_le_bytes([lo, hi])),
        (ArmMode::Thumb, &[b0, b1, b2, b3]) => {
            decode_t32(u16::from_le_bytes([b0, b1]), u16::from_le_bytes([b2, b3]))
        }
        _ => None,
    }?;
    let effects = match (operation, decoded.flow()) {
        (StackOp::InvalidList, _) => {
            return Some(unsupported("ARM32 stack register list is unsupported"));
        }
        (StackOp::Push(list), Some(FlowControl::Next)) => push(list),
        (StackOp::Pop(list), Some(FlowControl::Return)) if list & (1 << PC) != 0 => pop(list),
        (StackOp::Pop(list), Some(FlowControl::Next)) if list & (1 << PC) == 0 => pop(list),
        (StackOp::LoadReturn(offset), Some(FlowControl::Return)) => vec![
            stack_writeback(BinaryOp::Add, offset),
            Effect::Arm32Return {
                target: read_location(memory(SP, 0)),
            },
        ],
        (StackOp::FrameReturn(list), Some(FlowControl::Return)) => frame_return(list),
        (StackOp::BranchExchangeReturn, Some(FlowControl::Return)) => {
            vec![Effect::Arm32Return { target: read(LR) }]
        }
        _ => return None,
    };
    Some((LiftStatus::Exact, effects))
}

fn decode_a32(word: u32, bytes: &[u8], frames: bool) -> Option<StackOp> {
    if let Some(offset) = arm32::a32_stack_return_adjustment(bytes) {
        return Some(StackOp::LoadReturn(offset));
    }
    if frames && let Some(list) = arm32::a32_frame_return_list(bytes) {
        return Some(StackOp::FrameReturn(list));
    }
    if word == 0xe12f_ff1e {
        return Some(StackOp::BranchExchangeReturn);
    }
    let list = word as u16;
    match word & 0xffff_0000 {
        // A32 may push the PC from schema 62 (the APCS frame, `push {...,
        // fp, ip, lr, pc}`); SP stays unpredictable.
        0xe92d_0000 => {
            let forbidden = if frames {
                1 << SP
            } else {
                (1 << SP) | (1 << PC)
            };
            return Some(multiple(list, forbidden, 1, StackOp::Push));
        }
        0xe8bd_0000 => return Some(multiple(list, 1 << SP, 1, StackOp::Pop)),
        _ => {}
    }
    let rt = (word >> 12) & 0xf;
    match word & 0xffff_0fff {
        0xe52d_0004 if rt != SP && rt != PC => Some(StackOp::Push(1 << rt)),
        0xe49d_0004 if rt != SP && rt != PC => Some(StackOp::Pop(1 << rt)),
        _ => None,
    }
}

fn decode_t16(halfword: u16) -> Option<StackOp> {
    let low = halfword & 0xff;
    let high = halfword & 0x100 != 0;
    match halfword & 0xfe00 {
        0xb400 => Some(multiple(low | (u16::from(high) << LR), 0, 1, StackOp::Push)),
        0xbc00 => Some(multiple(low | (u16::from(high) << PC), 0, 1, StackOp::Pop)),
        _ if halfword == 0x4770 => Some(StackOp::BranchExchangeReturn),
        _ => None,
    }
}

fn decode_t32(first: u16, second: u16) -> Option<StackOp> {
    let rt = u32::from(second >> 12);
    // `LDR PC, [SP], #imm8` (`POP.W {pc}`): a return wherever the graph
    // recorded one (`DecodeProfile::System`); the flow check below keeps
    // an indirect-branch record of an earlier graph unlifted.
    let [lo, hi] = first.to_le_bytes();
    let [lo2, hi2] = second.to_le_bytes();
    if let Some(offset) = arm32::t32_stack_return_adjustment(&[lo, hi, lo2, hi2]) {
        return Some(StackOp::LoadReturn(offset));
    }
    match first {
        0xe92d => Some(multiple(second, (1 << SP) | (1 << PC), 2, StackOp::Push)),
        0xe8bd if second & ((1 << LR) | (1 << PC)) == (1 << LR) | (1 << PC) => {
            Some(StackOp::InvalidList)
        }
        0xe8bd => Some(multiple(second, 1 << SP, 2, StackOp::Pop)),
        0xf84d if second & 0xfff == 0x0d04 && rt != SP && rt != PC => Some(StackOp::Push(1 << rt)),
        0xf85d if second & 0xfff == 0x0b04 && rt != SP && rt != PC => Some(StackOp::Pop(1 << rt)),
        _ => None,
    }
}

fn multiple(list: u16, forbidden: u16, minimum: u32, op: fn(u16) -> StackOp) -> StackOp {
    if list & forbidden != 0 || list.count_ones() < minimum {
        StackOp::InvalidList
    } else {
        op(list)
    }
}

/// A pushed PC (A32 only: the APCS frame's `push {..., fp, ip, lr, pc}`)
/// takes the highest slot and stores the address of the push plus 8 or 12
/// (the architecture leaves it to the implementation), which nothing reads
/// back: the slot is left unwritten, the others stay where `bytes` puts
/// them.
fn push(list: u16) -> Vec<Effect> {
    let bytes = list.count_ones() * 4;
    let Location::Memory { address, .. } = memory(SP, -i64::from(bytes)) else {
        unreachable!("memory helper produces a memory location");
    };
    vec![
        Effect::StoreWords32 {
            address,
            values: (0..PC)
                .filter(|reg| list & (1 << reg) != 0)
                .map(read)
                .collect(),
        },
        stack_writeback(BinaryOp::Subtract, bytes),
    ]
}

fn pop(list: u16) -> Vec<Effect> {
    let mut effects = Vec::with_capacity(list.count_ones() as usize + 1);
    let mut offset = 0;
    for reg in (0..PC).filter(|reg| list & (1 << reg) != 0) {
        effects.push(Effect::Write {
            destination: Location::Register {
                slice: register(reg),
            },
            value: read_location(memory(SP, offset)),
            zero_extend_upper: false,
        });
        offset += 4;
    }
    effects.push(stack_writeback(BinaryOp::Add, list.count_ones() * 4));
    if list & (1 << PC) != 0 {
        effects.push(Effect::Arm32Return {
            target: read_location(memory(SP, offset)),
        });
    }
    effects
}

/// `LDM SP, {..., SP, PC}`: each register of the list, SP among them, is
/// the word at its place in the list from the old SP, and the PC's word is
/// the return address.
fn frame_return(list: u16) -> Vec<Effect> {
    let mut effects = Vec::with_capacity(list.count_ones() as usize);
    let mut target = None;
    for (slot, reg) in (0..=PC).filter(|reg| list & (1 << reg) != 0).enumerate() {
        let value = read_location(memory(SP, slot as i64 * 4));
        if reg == PC {
            target = Some(value);
        } else {
            effects.push(Effect::Write {
                destination: Location::Register {
                    slice: register(reg),
                },
                value,
                zero_extend_upper: false,
            });
        }
    }
    effects.extend(target.map(|target| Effect::Arm32Return { target }));
    effects
}

fn stack_writeback(op: BinaryOp, bytes: u32) -> Effect {
    Effect::Write {
        destination: Location::Register {
            slice: register(SP),
        },
        value: binary(op, read(SP), constant(bytes), 32),
        zero_extend_upper: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lift_bytes(mode: ArmMode, bytes: &[u8]) -> Option<(LiftStatus, Vec<Effect>)> {
        let decoded = arm32::decode(mode, bytes, 0xffff_fffc);
        lift(mode, bytes, &decoded, true)
    }

    #[test]
    fn push_stores_in_register_order_below_original_sp() {
        for (mode, bytes) in [
            (ArmMode::Arm, &0xe92d_4090u32.to_le_bytes()[..]),
            (ArmMode::Thumb, &[0x90, 0xb5][..]),
            (ArmMode::Thumb, &[0x2d, 0xe9, 0x90, 0x40][..]),
        ] {
            let (status, effects) = lift_bytes(mode, bytes).unwrap();
            assert_eq!(status, LiftStatus::Exact);
            let [Effect::StoreWords32 { address, values }, writeback] = effects.as_slice() else {
                panic!("unexpected PUSH effects: {effects:?}");
            };
            assert_eq!(address.base, Some(register(SP)));
            assert_eq!(address.displacement, -12);
            assert_eq!(address.address_bits, 32);
            assert_eq!(*values, [read(4), read(7), read(LR)]);
            assert_eq!(*writeback, stack_writeback(BinaryOp::Subtract, 12));
        }
    }

    #[test]
    fn pop_restores_original_slots_and_returns_via_raw_pc() {
        for (mode, bytes) in [
            (ArmMode::Arm, &0xe8bd_8090u32.to_le_bytes()[..]),
            (ArmMode::Thumb, &[0x90, 0xbd][..]),
            (ArmMode::Thumb, &[0xbd, 0xe8, 0x90, 0x80][..]),
        ] {
            let (status, effects) = lift_bytes(mode, bytes).unwrap();
            assert_eq!(status, LiftStatus::Exact);
            assert_eq!(
                effects,
                [
                    Effect::Write {
                        destination: Location::Register { slice: register(4) },
                        value: read_location(memory(SP, 0)),
                        zero_extend_upper: false,
                    },
                    Effect::Write {
                        destination: Location::Register { slice: register(7) },
                        value: read_location(memory(SP, 4)),
                        zero_extend_upper: false,
                    },
                    stack_writeback(BinaryOp::Add, 12),
                    Effect::Arm32Return {
                        target: read_location(memory(SP, 8))
                    },
                ],
            );
        }
    }

    #[test]
    fn single_register_aliases_preserve_stack_adjustment_without_a_return() {
        for (mode, push_bytes, pop_bytes) in [
            (
                ArmMode::Arm,
                &[0x04, 0x40, 0x2d, 0xe5][..],
                &[0x04, 0x40, 0x9d, 0xe4][..],
            ),
            (ArmMode::Thumb, &[0x10, 0xb4][..], &[0x10, 0xbc][..]),
            (
                ArmMode::Thumb,
                &[0x4d, 0xf8, 0x04, 0x4d][..],
                &[0x5d, 0xf8, 0x04, 0x4b][..],
            ),
        ] {
            assert_eq!(
                lift_bytes(mode, push_bytes),
                Some((LiftStatus::Exact, push(1 << 4)))
            );
            assert_eq!(
                lift_bytes(mode, pop_bytes),
                Some((
                    LiftStatus::Exact,
                    vec![
                        Effect::Write {
                            destination: Location::Register { slice: register(4) },
                            value: read_location(memory(SP, 0)),
                            zero_extend_upper: false,
                        },
                        stack_writeback(BinaryOp::Add, 4),
                    ]
                ))
            );
        }
    }

    #[test]
    fn return_effect_preserves_raw_target_and_postindex_uses_original_sp() {
        for (mode, bytes) in [
            (ArmMode::Arm, &0xe12f_ff1eu32.to_le_bytes()[..]),
            (ArmMode::Thumb, &[0x70, 0x47][..]),
        ] {
            assert_eq!(
                lift_bytes(mode, bytes),
                Some((
                    LiftStatus::Exact,
                    vec![Effect::Arm32Return { target: read(LR) }]
                ))
            );
        }
        for offset in [4, 56, 4095] {
            let word = 0xe49d_f000u32 | offset;
            assert_eq!(
                lift_bytes(ArmMode::Arm, &word.to_le_bytes()),
                Some((
                    LiftStatus::Exact,
                    vec![
                        stack_writeback(BinaryOp::Add, offset),
                        Effect::Arm32Return {
                            target: read_location(memory(SP, 0))
                        },
                    ]
                ))
            );
        }
        // T32 `LDR PC, [SP], #4` is an indirect branch in the earlier
        // decode profiles' graphs and stays unlifted there; decoded as
        // the current ARM32 ELF analysis decodes it, it is the same
        // post-indexed return as A32 `LDR PC, [SP], #4`.
        let bytes = [0x5d, 0xf8, 0x04, 0xfb];
        assert!(lift_bytes(ArmMode::Thumb, &bytes).is_none());
        let decoded =
            arm32::decode_with_profile(ArmMode::Thumb, &bytes, 0x800, arm32::DecodeProfile::System);
        assert_eq!(
            lift(ArmMode::Thumb, &bytes, &decoded, true),
            Some((
                LiftStatus::Exact,
                vec![
                    stack_writeback(BinaryOp::Add, 4),
                    Effect::Arm32Return {
                        target: read_location(memory(SP, 0))
                    },
                ]
            ))
        );
    }

    /// GCC's APCS frame (`mov ip, sp; push {r4-r9, fp, ip, lr, pc}; sub fp,
    /// ip, #4`): the stack moves down by all ten slots, the PC's, the
    /// highest, is a dummy that nothing reads back and is left unwritten.
    #[test]
    fn a32_push_of_the_pc_leaves_its_slot_unwritten() {
        let bytes = 0xe92d_dbf0u32.to_le_bytes();
        let decoded = arm32::decode(ArmMode::Arm, &bytes, 0x2000);
        let (status, effects) = lift(ArmMode::Arm, &bytes, &decoded, true).unwrap();
        assert_eq!(status, LiftStatus::Exact);
        let [Effect::StoreWords32 { address, values }, writeback] = effects.as_slice() else {
            panic!("unexpected PUSH effects: {effects:?}");
        };
        assert_eq!(address.displacement, -40);
        assert_eq!(*values, [4, 5, 6, 7, 8, 9, 11, 12, 14].map(read));
        assert_eq!(*writeback, stack_writeback(BinaryOp::Subtract, 40));
        // Before schema 62 the PC in the list stays an unsupported list.
        let (status, effects) = lift(ArmMode::Arm, &bytes, &decoded, false).unwrap();
        assert_eq!(status, LiftStatus::Opaque);
        assert!(matches!(effects.as_slice(), [Effect::Opaque { .. }]));
    }

    /// The same frame's epilogue, `ldm sp, {r4-r9, fp, sp, pc}`: the list
    /// names SP and PC, which take the words stored for IP (the caller's
    /// SP) and LR. Only the decoding of the current ARM32 ELF analysis
    /// (`DecodeProfile::Frames`) reads the load as the return it is.
    #[test]
    fn a32_ldm_of_sp_and_pc_is_a_return() {
        let bytes = 0xe89d_abf0u32.to_le_bytes();
        let decoded =
            arm32::decode_with_profile(ArmMode::Arm, &bytes, 0x2000, arm32::DecodeProfile::Frames);
        assert_eq!(decoded.flow(), Some(FlowControl::Return));
        let write = |reg, slot: i64| Effect::Write {
            destination: Location::Register {
                slice: register(reg),
            },
            value: read_location(memory(SP, slot * 4)),
            zero_extend_upper: false,
        };
        assert_eq!(
            lift(ArmMode::Arm, &bytes, &decoded, true),
            Some((
                LiftStatus::Exact,
                vec![
                    write(4, 0),
                    write(5, 1),
                    write(6, 2),
                    write(7, 3),
                    write(8, 4),
                    write(9, 5),
                    write(11, 6),
                    write(SP, 7),
                    Effect::Arm32Return {
                        target: read_location(memory(SP, 32))
                    },
                ]
            ))
        );
        // Earlier profiles (`System` included) read it as an indirect
        // branch and leave it unlifted, as do a list without SP and a
        // write-back form.
        for profile in [arm32::DecodeProfile::Parallel, arm32::DecodeProfile::System] {
            let earlier = arm32::decode_with_profile(ArmMode::Arm, &bytes, 0x2000, profile);
            assert_ne!(earlier.flow(), Some(FlowControl::Return));
            assert_eq!(lift(ArmMode::Arm, &bytes, &earlier, true), None);
        }
        assert_eq!(lift(ArmMode::Arm, &bytes, &decoded, false), None);
        for word in [0xe89d_8bf0u32, 0xe8bd_abf0] {
            let bytes = word.to_le_bytes();
            let decoded = arm32::decode_with_profile(
                ArmMode::Arm,
                &bytes,
                0x2000,
                arm32::DecodeProfile::Frames,
            );
            assert_ne!(
                lift(ArmMode::Arm, &bytes, &decoded, true)
                    .and_then(|(_, effects)| effects.last().cloned()),
                Some(Effect::Arm32Return {
                    target: read_location(memory(SP, 32))
                }),
                "{word:#x}"
            );
        }
    }

    #[test]
    fn unpredictable_register_lists_cannot_fall_back_to_a_partial_return() {
        for (mode, bytes) in [
            (ArmMode::Arm, &0xe92d_2010u32.to_le_bytes()[..]),
            (ArmMode::Arm, &0xe8bd_a010u32.to_le_bytes()[..]),
            (ArmMode::Thumb, &[0x00, 0xb4][..]),
            (ArmMode::Thumb, &[0x00, 0xbc][..]),
            (ArmMode::Thumb, &[0xbd, 0xe8, 0x00, 0x80][..]),
            (ArmMode::Thumb, &[0xbd, 0xe8, 0x10, 0xc0][..]),
        ] {
            let (status, effects) = lift_bytes(mode, bytes).unwrap();
            assert_eq!(status, LiftStatus::Opaque);
            assert!(matches!(effects.as_slice(), [Effect::Opaque { .. }]));
        }
    }
}
