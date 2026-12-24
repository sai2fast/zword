//! Delphi: a `double` or `Extended` of the frame written in pieces.
//!
//! The compiler sets such a local with integer stores: `x := 0` is two or
//! three stores of zero, `x := 4.0` is one store of each half, and `x := y`
//! copies the halves through a register. Next to the `fld` and `fstp` that
//! use the whole number the local has no one type, and no name. The pieces
//! become one store here.
//!
//! Only stores that follow each other directly as memory states are joined:
//! nothing reads or writes memory between them, so one store of all the
//! bytes leaves the same memory, whatever the bytes mean.

use super::calls::entry_stack_offset;
use super::hir::{
    Class, Const128, Function, IntrinsicDef, IntrinsicId, Op, Value, ValueId, ValueOp, VarId,
};
use crate::ir::X87Format;
use crate::ssa::Variable;

/// One store of a run, with the place and size of what it writes.
struct Piece {
    store: ValueId,
    addr: ValueId,
    v: ValueId,
    offset: i64,
    bytes: i64,
}

/// What a run of stores writes, as one value.
enum Whole {
    Constant(u128),
    /// The loads of the low and the high half of another frame place.
    Copy(ValueId, ValueId),
}

/// Join the pieces of split floating-point stores. Returns whether anything
/// changed.
pub(super) fn run(function: &mut Function) -> bool {
    let Some(sp) = function
        .vars
        .iter()
        .position(|var| matches!(&var.variable, Variable::Register { root } if root == "esp"))
    else {
        return false;
    };
    let sp = sp as VarId;
    let places = float_places(function, sp);
    if places.is_empty() {
        return false;
    }
    let mut changed = false;
    for block in 0..function.blocks.len() {
        for last in function.blocks[block].body.clone() {
            for (count, bytes) in [(3, 10), (2, 8)] {
                if let Some(pieces) = run_of(function, sp, block, last, count)
                    && covers(&pieces, bytes)
                    && places.contains(&(pieces[0].offset, bytes))
                    && let Some(whole) = whole(function, sp, block, &pieces, last)
                {
                    join(function, block, last, &pieces, whole);
                    changed = true;
                    break;
                }
            }
        }
    }
    if changed {
        function.recount();
    }
    changed
}

/// The value operation `id` is, with its first operand.
fn operation(function: &Function, id: ValueId) -> Option<(ValueOp, ValueId)> {
    let Op::Intrinsic { name, args } = &function.value(id).op else {
        return None;
    };
    match function.intrinsics.get(*name as usize)? {
        IntrinsicDef::Value { op } => Some((*op, *args.first()?)),
        _ => None,
    }
}

/// The frame places read or written whole as a `double` or an 80-bit
/// number, and their bytes.
fn float_places(function: &Function, sp: VarId) -> Vec<(i64, i64)> {
    const DOUBLE: X87Format = X87Format::F64;
    let mut found = Vec::new();
    for id in 0..function.values.len() as ValueId {
        let addr = match function.value(id).op {
            Op::Load { addr, .. } if function.value(id).bits == 80 => Some((addr, 10)),
            Op::Store { addr, v, .. } if function.value(v).bits == 80 => Some((addr, 10)),
            Op::Store { addr, v, .. } => match operation(function, v) {
                Some((ValueOp::X87To { format: DOUBLE }, _)) => Some((addr, 8)),
                _ => None,
            },
            _ => match operation(function, id) {
                Some((ValueOp::X87From { format: DOUBLE }, read)) => {
                    match function.value(read).op {
                        Op::Load { addr, .. } => Some((addr, 8)),
                        _ => None,
                    }
                }
                _ => None,
            },
        };
        if let Some((addr, bytes)) = addr
            && let Some(offset) = entry_stack_offset(function, addr, sp)
        {
            found.push((offset, bytes));
        }
    }
    found
}

/// The `count` stores that end in `last`, each the memory state the next
/// one starts from, by the offset they write.
fn run_of(
    function: &Function,
    sp: VarId,
    block: usize,
    last: ValueId,
    count: usize,
) -> Option<Vec<Piece>> {
    let mut pieces: Vec<Piece> = Vec::with_capacity(count);
    let mut at = last;
    for _ in 0..count {
        let Op::Store { mem_in, addr, v } = function.value(at).op else {
            return None;
        };
        if at != last && !function.blocks[block].body.contains(&at) {
            return None;
        }
        let bits = function.value(v).bits;
        if !matches!(bits, 16 | 32) {
            return None;
        }
        pieces.push(Piece {
            store: at,
            addr,
            v,
            offset: entry_stack_offset(function, addr, sp)?,
            bytes: i64::from(bits / 8),
        });
        at = mem_in;
    }
    pieces.sort_by_key(|piece| piece.offset);
    Some(pieces)
}

/// Whether the pieces are the dwords of `bytes` bytes, in order, and for an
/// 80-bit number the word after them.
fn covers(pieces: &[Piece], bytes: i64) -> bool {
    let mut end = pieces[0].offset;
    for piece in pieces {
        if piece.offset != end || (piece.bytes == 2 && end != pieces[0].offset + 8) {
            return false;
        }
        end += piece.bytes;
    }
    end == pieces[0].offset + bytes
}

/// The memory state the run of `pieces` starts from.
fn before(function: &Function, pieces: &[Piece]) -> Option<ValueId> {
    pieces.iter().find_map(|piece| {
        let Op::Store { mem_in, .. } = function.value(piece.store).op else {
            return None;
        };
        pieces
            .iter()
            .all(|other| other.store != mem_in)
            .then_some(mem_in)
    })
}

fn whole(
    function: &Function,
    sp: VarId,
    block: usize,
    pieces: &[Piece],
    last: ValueId,
) -> Option<Whole> {
    let constants: Option<Vec<u128>> = pieces
        .iter()
        .map(|piece| match function.value(piece.v).op {
            Op::Const(constant) => Some(constant.get()),
            _ => None,
        })
        .collect();
    let (whole, loads) = if let Some(constants) = constants {
        let mut joined = 0;
        for (piece, constant) in pieces.iter().zip(constants) {
            let mask = (1u128 << (piece.bytes * 8)) - 1;
            joined |= (constant & mask) << ((piece.offset - pieces[0].offset) * 8);
        }
        // Other 80-bit numbers have no text, and an infinity or a NaN no
        // `double` one.
        let printable = match pieces.len() {
            2 => f64::from_bits(joined as u64).is_finite(),
            _ => joined == 0,
        };
        if !printable {
            return None;
        }
        (Whole::Constant(joined), Vec::new())
    } else {
        let [low, high] = pieces else {
            return None;
        };
        let start = before(function, pieces)?;
        let source = |piece: &Piece| {
            let value = function.value(piece.v);
            let Op::Load { mem, addr } = value.op else {
                return None;
            };
            // Read before the run, or between its two stores.
            let state = mem == start || (mem != last && pieces.iter().any(|p| p.store == mem));
            (value.uses == 1 && state && function.blocks[block].body.contains(&piece.v))
                .then(|| entry_stack_offset(function, addr, sp))?
        };
        let (from, to) = (source(low)?, low.offset);
        if source(high)? != from + 4 || (from < to + 8 && to < from + 8) {
            return None;
        }
        (Whole::Copy(low.v, high.v), vec![low.v, high.v])
    };
    // Only the next store of the run, and the loads of the copy, start from
    // a store that goes away.
    let inside = |store: ValueId| {
        let loads = loads.iter().filter(
            |&&load| matches!(function.value(load).op, Op::Load { mem, .. } if mem == store),
        );
        1 + loads.count() as u32
    };
    pieces
        .iter()
        .all(|piece| piece.store == last || function.value(piece.store).uses == inside(piece.store))
        .then_some(whole)
}

/// Make `last` the store of `whole` over all the pieces and drop the rest.
fn join(function: &mut Function, block: usize, last: ValueId, pieces: &[Piece], whole: Whole) {
    let Some(start) = before(function, pieces) else {
        return;
    };
    let addr = pieces[0].addr;
    let mut dropped: Vec<ValueId> = pieces
        .iter()
        .map(|piece| piece.store)
        .filter(|&store| store != last)
        .collect();
    let mut placed = Vec::new();
    let v = match whole {
        Whole::Constant(joined) if pieces.len() == 3 => {
            add(function, last, Op::Const(Const128::new(joined)), 80)
        }
        Whole::Constant(joined) => {
            let bits = add(function, last, Op::Const(Const128::new(joined)), 64);
            as_double(function, last, bits, &mut placed)
        }
        Whole::Copy(low, high) => {
            let Op::Load { addr: from, .. } = function.value(low).op else {
                return;
            };
            dropped.extend([low, high]);
            let read = add(
                function,
                last,
                Op::Load {
                    mem: start,
                    addr: from,
                },
                64,
            );
            placed.push(read);
            as_double(function, last, read, &mut placed)
        }
    };
    function.values[last as usize].op = Op::Store {
        mem_in: start,
        addr,
        v,
    };
    for &id in &dropped {
        // Nothing reads it any more; its operands are not to count.
        let value = &mut function.values[id as usize];
        value.op = Op::constant(0);
        value.class = Class::Int;
        value.bits = 32;
    }
    let body = &mut function.blocks[block].body;
    body.retain(|id| !dropped.contains(id));
    if let Some(at) = body.iter().position(|&id| id == last) {
        body.splice(at..at, placed);
    }
}

/// The 64 bits `bits` as the `double` they are, for the text.
fn as_double(
    function: &mut Function,
    like: ValueId,
    bits: ValueId,
    placed: &mut Vec<ValueId>,
) -> ValueId {
    let format = X87Format::F64;
    let mut id = bits;
    for (op, width) in [
        (ValueOp::X87From { format }, 80),
        (ValueOp::X87To { format }, 64),
    ] {
        let op = Op::Intrinsic {
            name: intrinsic(function, op),
            args: Box::new([id]),
        };
        id = add(function, like, op, width);
        placed.push(id);
    }
    id
}

fn intrinsic(function: &mut Function, op: ValueOp) -> IntrinsicId {
    let wanted = IntrinsicDef::Value { op };
    let found = function.intrinsics.iter().position(|def| *def == wanted);
    found.unwrap_or_else(|| {
        function.intrinsics.push(wanted);
        function.intrinsics.len() - 1
    }) as IntrinsicId
}

fn add(function: &mut Function, like: ValueId, op: Op, bits: u16) -> ValueId {
    let (origin, basis) = {
        let value = function.value(like);
        (value.origin, value.basis)
    };
    function.values.push(Value {
        op,
        bits,
        class: Class::Int,
        origin,
        basis,
        uses: 0,
        tainted: false,
        rule: None,
    });
    (function.values.len() - 1) as ValueId
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::rules::tests::Sketch;
    use crate::ir::BinaryOp;

    /// A frame with a place at -0x20 that a later `fld` reads whole.
    struct Frame {
        sketch: Sketch,
        esp: ValueId,
        mem: ValueId,
    }

    impl Frame {
        fn new() -> Self {
            let mut sketch = Sketch::new();
            sketch.function.delphi = true;
            let root = "esp".to_owned();
            let esp = sketch.int(32);
            sketch.function.vars[0].variable = Variable::Register { root };
            let mem = sketch.memory();
            Self { sketch, esp, mem }
        }

        fn at(&mut self, offset: i32) -> ValueId {
            let offset = self.sketch.k(u128::from(offset as u32), 32);
            self.sketch.bin(BinaryOp::Add, self.esp, offset, 32)
        }

        fn store(&mut self, offset: i32, v: ValueId) -> ValueId {
            let addr = self.at(offset);
            let mem_in = self.mem;
            self.mem = self
                .sketch
                .place(Op::Store { mem_in, addr, v }, 0, Class::Mem);
            self.mem
        }

        fn constant(&mut self, offset: i32, value: u128, bits: u16) {
            let v = self.sketch.k(value, bits);
            self.store(offset, v);
        }

        fn load(&mut self, offset: i32, bits: u16) -> ValueId {
            let addr = self.at(offset);
            self.sketch.op(
                Op::Load {
                    mem: self.mem,
                    addr,
                },
                bits,
            )
        }

        /// Read the place whole, run the pass and give the stores left, as
        /// offset, bits and the constant or the loaded offset.
        fn left(mut self, bits: u16, extra: &[ValueId]) -> Vec<(i64, u16, Stored)> {
            let mut read = self.load(-0x20, bits);
            if bits == 64 {
                let format = X87Format::F64;
                let name = intrinsic(&mut self.sketch.function, ValueOp::X87From { format });
                let args = Box::new([read]);
                read = self.sketch.op(Op::Intrinsic { name, args }, 80);
            }
            let mut seen = vec![read, self.mem];
            seen.extend(extra);
            self.sketch.returns(0, &seen);
            self.sketch.function.recount();
            let mut function = self.sketch.finish();
            let before = function.blocks[0].body.len();
            let changed = run(&mut function);
            assert_eq!(function.validate(), Ok(()));
            assert!(changed || function.blocks[0].body.len() == before);
            let sp = function
                .vars
                .iter()
                .position(
                    |var| matches!(&var.variable, Variable::Register { root } if root == "esp"),
                )
                .unwrap() as VarId;
            let place = |addr| entry_stack_offset(&function, addr, sp).unwrap();
            function.blocks[0]
                .body
                .iter()
                .filter_map(|&id| {
                    let Op::Store { addr, v, .. } = function.value(id).op else {
                        return None;
                    };
                    let mut from = v;
                    while let Some((_, inner)) = operation(&function, from) {
                        from = inner;
                    }
                    let stored = match function.value(from).op {
                        Op::Const(constant) => Stored::Constant(constant.get()),
                        Op::Load { addr, .. } => Stored::Loaded(place(addr)),
                        _ => Stored::Other,
                    };
                    Some((place(addr), function.value(v).bits, stored))
                })
                .collect()
        }
    }

    #[derive(Debug, PartialEq)]
    enum Stored {
        Constant(u128),
        Loaded(i64),
        Other,
    }

    #[test]
    fn the_halves_of_a_constant_are_one_double_in_either_order() {
        for swapped in [false, true] {
            let mut frame = Frame::new();
            let mut halves = [(-0x20, 0), (-0x1c, 0x4010_0000)];
            if swapped {
                halves.reverse();
            }
            for (offset, value) in halves {
                frame.constant(offset, value, 32);
            }
            let four = u128::from(4.0f64.to_bits());
            assert_eq!(
                frame.left(64, &[]),
                [(-0x20, 64, Stored::Constant(four))],
                "{swapped}"
            );
        }
    }

    #[test]
    fn three_zeros_are_one_extended_zero() {
        let mut frame = Frame::new();
        frame.constant(-0x20, 0, 32);
        frame.constant(-0x1c, 0, 32);
        frame.constant(-0x18, 0, 16);
        assert_eq!(frame.left(80, &[]), [(-0x20, 80, Stored::Constant(0))]);
    }

    /// Another extended number, a NaN, a missing word and a place no
    /// floating-point instruction uses keep their stores.
    #[test]
    fn what_is_no_plain_number_keeps_its_stores() {
        // Offset, value and width of each piece.
        type Pieces = [(i32, u128, u16)];
        let cases: [(&Pieces, u16); 4] = [
            (&[(-0x20, 0, 32), (-0x1c, 0, 32), (-0x18, 1, 16)], 80),
            (&[(-0x20, 0, 32), (-0x1c, 0x7ff8_0000, 32)], 64),
            (&[(-0x20, 0, 32), (-0x1c, 0, 32)], 80),
            (&[(-0x30, 0, 32), (-0x2c, 0, 32)], 64),
        ];
        for (pieces, bits) in cases {
            let mut frame = Frame::new();
            for &(offset, value, width) in pieces {
                frame.constant(offset, value, width);
            }
            assert_eq!(frame.left(bits, &[]).len(), pieces.len(), "{pieces:?}");
        }
    }

    /// A read between the halves sees only the first; a store between them
    /// is a memory state of its own.
    #[test]
    fn what_stands_between_the_halves_keeps_them_apart() {
        let mut frame = Frame::new();
        frame.constant(-0x20, 0, 32);
        let seen = frame.load(-0x20, 32);
        frame.constant(-0x1c, 0, 32);
        assert_eq!(frame.left(64, &[seen]).len(), 2);

        let mut frame = Frame::new();
        frame.constant(-0x20, 0, 32);
        frame.constant(-0x40, 7, 32);
        frame.constant(-0x1c, 0, 32);
        assert_eq!(frame.left(64, &[]).len(), 3);
    }

    /// `mov eax, [low]; mov [to], eax; mov eax, [high]; mov [to+4], eax`,
    /// and both reads first.
    #[test]
    fn a_copy_by_halves_is_one_copy() {
        for between in [true, false] {
            let mut frame = Frame::new();
            let low = frame.load(-0x40, 32);
            if between {
                frame.store(-0x20, low);
                let high = frame.load(-0x3c, 32);
                frame.store(-0x1c, high);
            } else {
                let high = frame.load(-0x3c, 32);
                frame.store(-0x20, low);
                frame.store(-0x1c, high);
            }
            assert_eq!(
                frame.left(64, &[]),
                [(-0x20, 64, Stored::Loaded(-0x40))],
                "{between}"
            );
        }
    }

    /// An overlapping source, halves of two places, swapped halves and a
    /// half read again stay two stores.
    #[test]
    fn what_is_no_whole_copy_keeps_its_stores() {
        for (low, high, again) in [
            (-0x24, -0x20, false),
            (-0x40, -0x38, false),
            (-0x3c, -0x40, false),
            (-0x40, -0x3c, true),
        ] {
            let mut frame = Frame::new();
            let first = frame.load(low, 32);
            frame.store(-0x20, first);
            let second = frame.load(high, 32);
            frame.store(-0x1c, second);
            let extra = if again { vec![second] } else { Vec::new() };
            assert_eq!(frame.left(64, &extra).len(), 2, "{low:#x} {high:#x}");
        }
    }
}
