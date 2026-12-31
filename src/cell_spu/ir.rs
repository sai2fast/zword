//! Checked SPU integer and local-store effects.
//! Lane zero is the leftmost word and the architecturally preferred slot.

use std::sync::{Arc, OnceLock};

use crate::analysis::InstructionRecord;
use crate::ir::{
    BinaryOp, ControlTarget, Effect, InstructionIr, LiftStatus, Location, RegisterSlice, Value,
    decode_hex_into, opaque,
};

use super::{Fields, LOCAL_WORD_MASK, Operands, decode_word, opcodes, sign_extend};

fn constant(value: u32) -> Value {
    Value::Constant {
        value: u64::from(value),
        bits: 32,
    }
}

fn register_slice(register: u32, lane: u8) -> RegisterSlice {
    RegisterSlice {
        root: format!("spu_r{register}_w{lane}").into(),
        low_bit: 0,
        bits: 32,
    }
}

fn location(register: u32, lane: u8) -> Location {
    Location::Register {
        slice: register_slice(register, lane),
    }
}

fn quadword_lanes(register: u32) -> Arc<[RegisterSlice; 4]> {
    static LANES: OnceLock<[Arc<[RegisterSlice; 4]>; 128]> = OnceLock::new();
    LANES.get_or_init(|| {
        std::array::from_fn(|register| {
            Arc::new(std::array::from_fn(|lane| {
                register_slice(register as u32, lane as u8)
            }))
        })
    })[register as usize]
        .clone()
}

fn read(register: u32, lane: u8) -> Value {
    Value::Read {
        location: Box::new(location(register, lane)),
    }
}

fn write(register: u32, lane: u8, value: Value) -> Effect {
    Effect::Write {
        destination: location(register, lane),
        value,
        zero_extend_upper: false,
    }
}

fn lanes(register: u32, mut value: impl FnMut(u8) -> Value) -> Vec<Effect> {
    (0..4)
        .map(|lane| write(register, lane, value(lane)))
        .collect()
}

fn binary(op: BinaryOp, left: Value, right: Value, bits: u16) -> Value {
    Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits,
    }
}

fn word(op: BinaryOp, left: Value, right: Value) -> Value {
    binary(op, left, right, 32)
}

fn not(value: Value) -> Value {
    word(BinaryOp::Xor, value, constant(u32::MAX))
}

fn compare_equal(left: Value, right: Value) -> Value {
    use BinaryOp::{Or, ShiftRight, Subtract, Xor};

    // The top bit of (d | -d) is set exactly when d is nonzero.
    let difference = word(Xor, left, right);
    let negated = word(Subtract, constant(0), difference.clone());
    let nonzero = word(ShiftRight, word(Or, difference, negated), constant(31));
    word(Subtract, nonzero, constant(1))
}

fn compare_greater(mut left: Value, mut right: Value, signed: bool) -> Value {
    use BinaryOp::{ShiftRight, Subtract, Xor};

    // XORing both sign bits maps signed ordering onto unsigned ordering.
    if signed {
        left = word(Xor, left, constant(1 << 31));
        right = word(Xor, right, constant(1 << 31));
    }
    let extend = |value| Value::Extend {
        value: Box::new(value),
        bits: 64,
        signed: false,
    };
    // The widened subtraction underflows exactly when left > right.
    let difference = binary(Subtract, extend(right), extend(left), 64);
    let borrow = binary(ShiftRight, difference, constant(63), 64);
    word(Subtract, constant(0), borrow)
}

pub(crate) fn lift_record(
    record: &InstructionRecord,
    local_store_semantics: bool,
) -> InstructionIr {
    use BinaryOp::{Add, And, Or, RotateLeft, ShiftLeft, Subtract, Xor};
    use iced_x86::FlowControl;

    let mut bytes = [0; 4];
    if record.size != 4
        || record.address & LOCAL_WORD_MASK != record.address
        || decode_hex_into(&record.bytes, &mut bytes) != Some(4)
    {
        return opaque(record, "incomplete or invalid Cell SPU word");
    }
    let raw = u32::from_be_bytes(bytes);
    let Some(opcode) = opcodes::OPCODES[(raw >> 21) as usize].filter(|op| raw & op.reserved == 0)
    else {
        return opaque(record, "unrecognized Cell SPU instruction");
    };
    let fields = Fields(raw);
    let (rt, ra, rb) = (fields.rt(), fields.ra(), fields.rb());
    let literal = fields.immediate(16, 7);
    let immediate = sign_extend(fields.immediate(10, 14), 10) as u32;
    let arithmetic = |op| lanes(rt, |lane| word(op, read(ra, lane), read(rb, lane)));
    let arithmetic_immediate = |op| lanes(rt, |lane| word(op, read(ra, lane), constant(immediate)));
    let mut status = LiftStatus::Exact;
    let effects = match opcode.name {
        "ila" => lanes(rt, |_| constant(fields.immediate(18, 7))),
        "il" => lanes(rt, |_| constant(sign_extend(literal, 16) as u32)),
        "ilh" => lanes(rt, |_| constant(literal | (literal << 16))),
        "ilhu" => lanes(rt, |_| constant(literal << 16)),
        "iohl" => lanes(rt, |lane| word(Or, read(rt, lane), constant(literal))),
        "a" => arithmetic(Add),
        "ai" => arithmetic_immediate(Add),
        "sf" => lanes(rt, |lane| word(Subtract, read(rb, lane), read(ra, lane))),
        "sfi" => lanes(rt, |lane| {
            word(Subtract, constant(immediate), read(ra, lane))
        }),
        "and" => arithmetic(And),
        "or" => arithmetic(Or),
        "xor" => arithmetic(Xor),
        "andi" => arithmetic_immediate(And),
        "ori" => arithmetic_immediate(Or),
        "xori" => arithmetic_immediate(Xor),
        "andc" => lanes(rt, |lane| word(And, read(ra, lane), not(read(rb, lane)))),
        "orc" => lanes(rt, |lane| word(Or, read(ra, lane), not(read(rb, lane)))),
        "nand" => lanes(rt, |lane| not(word(And, read(ra, lane), read(rb, lane)))),
        "nor" => lanes(rt, |lane| not(word(Or, read(ra, lane), read(rb, lane)))),
        "eqv" => lanes(rt, |lane| not(word(Xor, read(ra, lane), read(rb, lane)))),
        "andbi" | "andhi" | "orbi" | "orhi" | "xorbi" | "xorhi" => {
            let mask = if opcode.name.ends_with("bi") {
                (immediate & 255) * 0x0101_0101
            } else {
                (immediate & 0xffff) * 0x0001_0001
            };
            let operator = if opcode.name.starts_with("and") {
                And
            } else if opcode.name.starts_with("xor") {
                Xor
            } else {
                Or
            };
            lanes(rt, |lane| word(operator, read(ra, lane), constant(mask)))
        }
        "rot" => arithmetic(RotateLeft),
        "roti" => lanes(rt, |lane| {
            word(RotateLeft, read(ra, lane), constant(rb & 31))
        }),
        "shl" => lanes(rt, |lane| {
            let count = word(And, read(rb, lane), constant(63));
            word(ShiftLeft, read(ra, lane), count)
        }),
        "shli" => {
            let count = rb & 63;
            if count >= 32 {
                lanes(rt, |_| constant(0))
            } else {
                lanes(rt, |lane| word(ShiftLeft, read(ra, lane), constant(count)))
            }
        }
        "clz" => lanes(rt, |lane| Value::CountLeadingZeros {
            value: Box::new(read(ra, lane)),
            bits: 32,
        }),
        "ceq" => lanes(rt, |lane| compare_equal(read(ra, lane), read(rb, lane))),
        "ceqi" => lanes(rt, |lane| {
            compare_equal(read(ra, lane), constant(immediate))
        }),
        "cgt" | "clgt" => lanes(rt, |lane| {
            compare_greater(read(ra, lane), read(rb, lane), opcode.name == "cgt")
        }),
        "cgti" | "clgti" => lanes(rt, |lane| {
            compare_greater(read(ra, lane), constant(immediate), opcode.name == "cgti")
        }),
        "selb" => lanes(fields.rc4_rt(), |lane| {
            let selector = read(rt, lane);
            let clear_bits = word(And, read(ra, lane), not(selector.clone()));
            let set_bits = word(And, read(rb, lane), selector);
            word(Or, clear_bits, set_bits)
        }),
        "lqd" | "lqx" | "lqa" | "lqr" | "stqd" | "stqx" | "stqa" | "stqr"
            if local_store_semantics =>
        {
            let displacement = (sign_extend(literal, 16) as u32) << 2;
            let unaligned = match opcode.operands {
                Operands::QuadDisplacement => word(Add, read(ra, 0), constant(immediate << 4)),
                Operands::RtRaRb => word(Add, read(ra, 0), read(rb, 0)),
                Operands::QuadAbsolute => constant(displacement),
                Operands::QuadRelative => {
                    constant((record.address as u32).wrapping_add(displacement))
                }
                _ => return opaque(record, "unrecognized Cell SPU local-store addressing"),
            };
            // IBM SPU ISA pp. 31–39: the context can supply a smaller local
            // store limit than the physical 256 KiB. Keep that mask symbolic.
            let limit = Value::Read {
                location: Box::new(Location::Register {
                    slice: RegisterSlice {
                        root: "spu_lslr".into(),
                        low_bit: 0,
                        bits: 32,
                    },
                }),
            };
            let address = word(And, word(And, unaligned, limit), constant(!15));
            vec![Effect::SpuLocalStoreQuadword {
                address: Arc::new(address),
                lanes: quadword_lanes(rt),
                store: opcode.name.starts_with('s'),
            }]
        }
        "nop" | "lnop" | "hbra" | "hbrr" => vec![Effect::Nop],
        "hbr" if decode_word(record.address, raw).is_some() => vec![Effect::Nop],
        "br" | "bra" | "brsl" | "brasl" => {
            let Some(decoded) = decode_word(record.address, raw) else {
                return opaque(record, "unrecognized Cell SPU direct transfer");
            };
            let Some(address) = decoded.target else {
                return opaque(record, "unresolved Cell SPU direct transfer");
            };
            let mut effects = Vec::new();
            if matches!(
                opcode.operands,
                Operands::BranchLinkAbsolute | Operands::BranchLinkRelative
            ) {
                let link = ((record.address + 4) & LOCAL_WORD_MASK) as u32;
                effects = lanes(rt, |lane| constant(if lane == 0 { link } else { 0 }));
            }
            let target = ControlTarget::Direct { address };
            if decoded.flow == FlowControl::Call {
                // The link write is known at callee entry, while the callee's
                // effects and return are unresolved.
                status = LiftStatus::Partial;
                effects.push(Effect::Call { target });
            } else {
                effects.push(Effect::Branch {
                    target,
                    condition: None,
                });
            }
            effects
        }
        _ => return opaque(record, "Cell SPU instruction effects are unmodeled"),
    };

    InstructionIr {
        address: record.address,
        size: record.size,
        bytes: record.bytes.as_str().into(),
        status,
        effects,
        pe_import: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluate_address(value: &Value, limit: u32) -> u32 {
        match value {
            Value::Constant { value, bits: 32 } => *value as u32,
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } if slice.bits == 32 && slice.low_bit == 0 => {
                    match slice.root.as_str() {
                        "spu_lslr" => limit,
                        "spu_r3_w0" => 0x1_2345,
                        "spu_r4_w0" => 0x15,
                        "spu_r5_w0" => 0xffff_fffe,
                        input => panic!("unexpected address input {input}"),
                    }
                }
                other => panic!("unexpected address input {other:?}"),
            },
            Value::Binary {
                op,
                left,
                right,
                bits: 32,
            } => {
                let left = evaluate_address(left, limit);
                let right = evaluate_address(right, limit);
                match op {
                    BinaryOp::Add => left.wrapping_add(right),
                    BinaryOp::And => left & right,
                    other => panic!("unexpected address operator {other:?}"),
                }
            }
            other => panic!("unexpected address expression {other:?}"),
        }
    }

    #[test]
    fn quadword_loads_and_stores_lift_both_directions_with_symbolic_limit() {
        // GNU SPU assembler 2.42 witnesses cover all four address forms.
        let cases = [
            ("34ffc183", 0x00, 3, false, 0x1_2330, 0x2330),
            ("24ffc183", 0x04, 3, true, 0x1_2330, 0x2330),
            ("38810284", 0x08, 4, false, 0x10, 0x10),
            ("28810284", 0x0c, 4, true, 0x10, 0x10),
            ("30fffffe", 0x10, 126, false, 0x3_fff0, 0x3ff0),
            ("20fffffe", 0x14, 126, true, 0x3_fff0, 0x3ff0),
            ("3380017f", 0x18, 127, false, 0x20, 0x20),
            ("238000ff", 0x1c, 127, true, 0x20, 0x20),
        ];
        for (bytes, pc, register, should_store, full_address, small_address) in cases {
            let record = InstructionRecord {
                address: pc,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex(bytes).unwrap(),
                text: String::new(),
                flow: "next".into(),
                successors: smallvec::smallvec![pc + 4],
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            };
            assert_eq!(lift_record(&record, false).status, LiftStatus::Opaque);
            let lifted = lift_record(&record, true);
            assert_eq!(lifted.status, LiftStatus::Exact);
            let [
                Effect::SpuLocalStoreQuadword {
                    address,
                    lanes,
                    store,
                },
            ] = lifted.effects.as_slice()
            else {
                panic!("missing quadword effect for {bytes}");
            };
            assert_eq!(*store, should_store, "{bytes}");
            assert_eq!(evaluate_address(address, 0x3_ffff), full_address, "{bytes}");
            assert_eq!(evaluate_address(address, 0x3fff), small_address, "{bytes}");
            for (lane, slice) in lanes.iter().enumerate() {
                assert_eq!(*slice, register_slice(register, lane as u8), "{bytes}");
            }
        }
    }
}
