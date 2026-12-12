use iced_x86::FlowControl;
use yaxpeax_arch::{Decoder, U8Reader};
use yaxpeax_arm::armv8::a64::{DecodeError, InstDecoder, Instruction, Opcode, Operand};

pub(crate) const INSTRUCTION_BYTES: usize = 4;

pub(crate) fn is_aarch64(architecture: &str) -> bool {
    matches!(architecture, "aarch64" | "aarch64_ilp32")
}

pub(crate) fn decode(bytes: &[u8]) -> Result<Instruction, DecodeError> {
    // A64 instruction fetches are always little-endian. An ELF data byte
    // order flag does not change the order of these instruction bytes.
    InstDecoder::default().decode(&mut U8Reader::new(bytes))
}

pub(crate) fn flow(instruction: &Instruction) -> Option<FlowControl> {
    Some(match instruction.opcode {
        Opcode::B | Opcode::Bcc(14..=15) | Opcode::BCcc(14..=15) => {
            FlowControl::UnconditionalBranch
        }
        Opcode::BL => FlowControl::Call,
        Opcode::Bcc(_)
        | Opcode::BCcc(_)
        | Opcode::CBZ
        | Opcode::CBNZ
        | Opcode::TBZ
        | Opcode::TBNZ => FlowControl::ConditionalBranch,
        Opcode::BR | Opcode::BRAA | Opcode::BRAAZ | Opcode::BRAB | Opcode::BRABZ => {
            FlowControl::IndirectBranch
        }
        Opcode::BLR | Opcode::BLRAA | Opcode::BLRAAZ | Opcode::BLRAB | Opcode::BLRABZ => {
            FlowControl::IndirectCall
        }
        Opcode::RET
        | Opcode::RETAA
        | Opcode::RETAB
        | Opcode::RETAASPPC
        | Opcode::RETABSPPC
        | Opcode::RETAASPPCR
        | Opcode::RETABSPPCR => FlowControl::Return,
        // Exception return may transfer to a different instruction stream.
        Opcode::ERET | Opcode::ERETAA | Opcode::ERETAB | Opcode::DRPS => {
            FlowControl::IndirectBranch
        }
        Opcode::UDF
        | Opcode::SVC
        | Opcode::HVC
        | Opcode::SMC
        | Opcode::BRK
        | Opcode::HLT
        | Opcode::DCPS1
        | Opcode::DCPS2
        | Opcode::DCPS3 => FlowControl::Exception,
        Opcode::Invalid => return None,
        _ => FlowControl::Next,
    })
}

pub(crate) fn direct_target(address: u64, instruction: &Instruction) -> Option<u64> {
    if !matches!(
        flow(instruction),
        Some(FlowControl::Call | FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch)
    ) {
        return None;
    }
    instruction.operands.iter().find_map(|operand| {
        if let Operand::PCOffset(offset) = operand {
            Some(address.wrapping_add_signed(*offset))
        } else {
            None
        }
    })
}

/// A canonical frame record, optionally preceded by landing-pad and PAC hints.
/// This is speculative entry evidence, independent of the decoder.
pub(crate) fn frame_sequence(bytes: &[u8]) -> Option<usize> {
    fn word(bytes: &[u8]) -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?))
    }

    let mut frame = 0;
    if matches!(word(bytes)?, 0xd503245f | 0xd50324df) {
        frame += INSTRUCTION_BYTES;
    }
    if matches!(word(&bytes[frame..])?, 0xd503233f | 0xd503237f) {
        frame += INSTRUCTION_BYTES;
    }
    let save = word(&bytes[frame..])?;
    let setup = word(&bytes[frame + INSTRUCTION_BYTES..])?;
    // STP x29, x30, [sp, #-offset]!; MOV x29, sp
    let pre_index_frame = save & 0xffe0_7fff == 0xa9a0_7bfd && setup == 0x9100_03fd;
    // SUB sp, sp, #imm; STP x29, x30, [sp, #offset] (16-byte aligned SP and
    // non-negative STP offset inside the allocated frame).
    let sub_imm = {
        let imm12 = (save >> 10) & 0xfff;
        let shift = if (save >> 22) & 1 != 0 { 12 } else { 0 };
        imm12 << shift
    };
    let stp_offset = ((setup >> 15) & 0x3f) * 8;
    let sub_then_stp_frame = save & 0xff80_03ff == 0xd100_03ff
        && sub_imm != 0
        && sub_imm % 16 == 0
        && setup & 0xffe0_7fff == 0xa900_7bfd
        && stp_offset + 16 <= sub_imm;
    (pre_index_frame || sub_then_stp_frame).then_some(frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_target_only_accepts_control_flow_instructions() {
        let decode_word = |word: u32| decode(&word.to_le_bytes()).expect("valid aarch64 word");
        // ADRP x0, #0x1000
        let adrp = decode_word(0x9000_0000);
        assert_eq!(direct_target(0x4000, &adrp), None);
        // ADR x0, #0x10
        let adr = decode_word(0x1000_0080);
        assert_eq!(direct_target(0x4000, &adr), None);
        // LDR x0, #0x10 (literal)
        let ldr_lit = decode_word(0x5800_0080);
        assert_eq!(direct_target(0x4000, &ldr_lit), None);
        // BL #0x20
        let bl = decode_word(0x9400_0008);
        assert_eq!(direct_target(0x4000, &bl), Some(0x4020));
        // B #0x20
        let b = decode_word(0x1400_0008);
        assert_eq!(direct_target(0x4000, &b), Some(0x4020));
        // B.EQ #0x10
        let beq = decode_word(0x5400_0080);
        assert_eq!(direct_target(0x4000, &beq), Some(0x4010));
        // CBZ x0, #0x10
        let cbz = decode_word(0xb400_0080);
        assert_eq!(direct_target(0x4000, &cbz), Some(0x4010));
    }

    #[test]
    fn frame_sequence_recognizes_pre_index_and_sub_then_stp_prologues() {
        let words = |items: &[u32]| {
            items
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<u8>>()
        };
        // STP x29, x30, [sp, #-0x20]!; MOV x29, sp
        assert_eq!(frame_sequence(&words(&[0xa9be_7bfd, 0x9100_03fd])), Some(0));
        // BTI c; SUB sp, sp, #0x40; STP x29, x30, [sp, #0x10]
        assert_eq!(
            frame_sequence(&words(&[0xd503_245f, 0xd101_03ff, 0xa901_7bfd])),
            Some(4)
        );
        // SUB sp, sp, #0 (no-op immediate) must not match.
        assert_eq!(frame_sequence(&words(&[0xd100_03ff, 0xa901_7bfd])), None);
        // Unaligned SUB sp, sp, #8 (not 16-byte aligned) must not match.
        assert_eq!(frame_sequence(&words(&[0xd100_23ff, 0xa900_7bfd])), None);
        // STP offset past allocated frame (SUB sp, sp, #0x10; STP [sp, #0x10]) must not match.
        assert_eq!(frame_sequence(&words(&[0xd100_43ff, 0xa902_7bfd])), None);
    }
}
