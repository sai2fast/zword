//! Values as terms in a normal form: two values with the same term are equal.

use std::collections::HashMap;

use super::super::eval;
use super::super::hir::{Pred, SlotId, VarId};
use crate::ir::BinaryOp;

pub(super) type Term = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Shape {
    Const(u128),
    /// What a variable holds at the guard.
    Var(u32),
    Entry(VarId),
    /// What the statement at an index before the guard computes.
    Opaque(u32),
    Slot(SlotId),
    Bin(u8, Term, Term),
    Not(Term),
    Ext(bool, Term),
    Extract(u8, Term),
    Load(Term),
    Eq(Term, Term),
    Ult(Term, Term),
    Slt(Term, Term),
}

#[derive(Default)]
pub(super) struct Terms {
    shapes: Vec<(Shape, u16)>,
    ids: HashMap<(Shape, u16), Term>,
}

impl Terms {
    pub(super) fn len(&self) -> usize {
        self.shapes.len()
    }

    pub(super) fn make(&mut self, shape: Shape, bits: u16) -> Term {
        let next = self.shapes.len() as Term;
        *self.ids.entry((shape, bits)).or_insert_with(|| {
            self.shapes.push((shape, bits));
            next
        })
    }

    pub(super) fn constant(&mut self, value: u128, bits: u16) -> Term {
        self.make(Shape::Const(value & eval::mask(bits)), bits)
    }

    pub(super) fn shape(&self, term: Term) -> Shape {
        self.shapes[term as usize].0
    }

    pub(super) fn bits(&self, term: Term) -> u16 {
        self.shapes[term as usize].1
    }

    pub(super) fn known(&self, term: Term) -> Option<u128> {
        match self.shape(term) {
            Shape::Const(value) => Some(value),
            _ => None,
        }
    }

    /// A term as another plus a constant.
    pub(super) fn sum(&self, term: Term) -> (Term, u128) {
        if let Shape::Bin(op, base, offset) = self.shape(term)
            && op == BinaryOp::Add as u8
            && let Some(offset) = self.known(offset)
        {
            return (base, offset);
        }
        (term, 0)
    }

    pub(super) fn plus(&mut self, term: Term, more: u128) -> Term {
        let bits = self.bits(term);
        let (base, offset) = self.sum(term);
        let total = offset.wrapping_add(more) & eval::mask(bits);
        if let Some(value) = self.known(base) {
            return self.constant(value.wrapping_add(total), bits);
        }
        if total == 0 {
            return base;
        }
        let total = self.constant(total, bits);
        self.make(Shape::Bin(BinaryOp::Add as u8, base, total), bits)
    }

    pub(super) fn binary(&mut self, op: BinaryOp, a: Term, b: Term) -> Term {
        let bits = self.bits(a);
        match (op, self.known(a), self.known(b)) {
            (_, Some(x), Some(y)) => {
                let value = eval::binary(op, x, y, bits);
                self.constant(value, bits)
            }
            (BinaryOp::Add, _, Some(y)) => self.plus(a, y),
            (BinaryOp::Add, Some(x), _) => self.plus(b, x),
            (BinaryOp::Subtract, _, Some(y)) => self.plus(a, y.wrapping_neg()),
            (BinaryOp::Subtract, ..) if self.sum(a).0 == self.sum(b).0 => {
                let value = self.sum(a).1.wrapping_sub(self.sum(b).1);
                self.constant(value, bits)
            }
            _ => self.make(Shape::Bin(op as u8, a, b), bits),
        }
    }

    pub(super) fn not(&mut self, term: Term) -> Term {
        let bits = self.bits(term);
        match self.shape(term) {
            Shape::Const(value) => self.constant(!value, bits),
            Shape::Not(inner) => inner,
            _ => self.make(Shape::Not(term), bits),
        }
    }

    pub(super) fn extend(&mut self, signed: bool, term: Term, bits: u16) -> Term {
        let Some(value) = self.known(term) else {
            return self.make(Shape::Ext(signed, term), bits);
        };
        let width = self.bits(term);
        let negative = signed && value >> (width - 1) & 1 == 1;
        let high = if negative { !eval::mask(width) } else { 0 };
        self.constant(value | high, bits)
    }

    pub(super) fn extract(&mut self, lo: u8, term: Term, bits: u16) -> Term {
        match self.shape(term) {
            Shape::Const(value) => self.constant(value >> lo, bits),
            Shape::Ext(_, inner) if lo == 0 && self.bits(inner) == bits => inner,
            Shape::Ext(_, inner) if lo == 0 && self.bits(inner) > bits => {
                self.extract(0, inner, bits)
            }
            _ => self.make(Shape::Extract(lo, term), bits),
        }
    }

    /// `term` where `fact` holds.
    pub(super) fn given(&mut self, fact: Term, term: Term) -> Term {
        if let Shape::Eq(value, known) = self.shape(fact)
            && value == term
        {
            return known;
        }
        let bits = self.bits(term);
        match self.shape(term) {
            Shape::Ext(signed, inner) => {
                let inner = self.given(fact, inner);
                self.extend(signed, inner, bits)
            }
            Shape::Extract(lo, inner) => {
                let inner = self.given(fact, inner);
                self.extract(lo, inner, bits)
            }
            _ => term,
        }
    }

    /// The operands of two extensions of one kind from one width.
    fn narrowed(&self, a: Term, b: Term, wanted: bool) -> Option<(Term, Term)> {
        match (self.shape(a), self.shape(b)) {
            (Shape::Ext(s, x), Shape::Ext(t, y))
                if s == wanted && t == wanted && self.bits(x) == self.bits(y) =>
            {
                Some((x, y))
            }
            _ => None,
        }
    }

    /// `value` as a constant of the operand an extension widens, or `None`
    /// when no operand extends to it.
    fn unextended(&mut self, signed: bool, inner: Term, value: Term) -> Option<Term> {
        let known = self.known(value)?;
        let (width, bits) = (self.bits(inner), self.bits(value));
        let narrow = self.constant(known, width);
        (self.extend(signed, narrow, bits) == value).then_some(narrow)
    }

    pub(super) fn compare(&mut self, pred: Pred, a: Term, b: Term) -> Term {
        match pred {
            Pred::Eq => self.equal(a, b),
            Pred::Ult => self.below(a, b),
            Pred::Ugt => self.below(b, a),
            Pred::Slt => self.less(a, b),
            Pred::Sgt => self.less(b, a),
            Pred::Ne | Pred::Uge | Pred::Ule | Pred::Sge | Pred::Sle => {
                let opposite = self.compare(super::super::structure_loops::inverse(pred), a, b);
                self.not(opposite)
            }
        }
    }

    fn equal(&mut self, a: Term, b: Term) -> Term {
        let bits = self.bits(a);
        let ((x, p), (y, q)) = (self.sum(a), self.sum(b));
        if x == y {
            return self.constant(u128::from(p == q), 1);
        }
        match (self.known(a), self.known(b)) {
            (Some(_), Some(_)) => return self.constant(0, 1),
            (Some(_), None) => return self.equal(b, a),
            _ => {}
        }
        if p == q {
            let zero = self.constant(0, bits);
            for (sum, term) in [(x, y), (y, x)] {
                match self.shape(sum) {
                    Shape::Bin(op, l, r) if op == BinaryOp::Add as u8 && l == term => {
                        return self.equal(r, zero);
                    }
                    Shape::Bin(op, l, r) if op == BinaryOp::Add as u8 && r == term => {
                        return self.equal(l, zero);
                    }
                    _ => {}
                }
            }
        }
        if let Some(value) = self.known(b) {
            let rest = self.constant(value.wrapping_sub(p), bits);
            if self.known(rest) == Some(0)
                && let Shape::Bin(op, left, right) = self.shape(x)
                && let Some(by) = self.known(right)
            {
                let below = by.wrapping_neg() & eval::mask(bits);
                if op == BinaryOp::And as u8 && below.is_power_of_two() {
                    let end = self.constant(below, bits);
                    return self.below(left, end);
                }
                if op == BinaryOp::ShiftLeft as u8
                    && let Shape::Ext(false, inner) = self.shape(left)
                    && u128::from(self.bits(inner)) + by <= u128::from(bits)
                {
                    let zero = self.constant(0, self.bits(inner));
                    return self.equal(inner, zero);
                }
            }
            match self.shape(x) {
                Shape::Bin(op, left, right)
                    if op == BinaryOp::Subtract as u8 && self.known(rest) == Some(0) =>
                {
                    return self.equal(left, right);
                }
                Shape::Ext(signed, inner) => {
                    return match self.unextended(signed, inner, rest) {
                        Some(narrow) => self.equal(inner, narrow),
                        None => self.constant(0, 1),
                    };
                }
                _ => {}
            }
            return self.make(Shape::Eq(x, rest), 1);
        }
        if p == q
            && let Some((x, y)) = self
                .narrowed(x, y, false)
                .or_else(|| self.narrowed(x, y, true))
        {
            return self.equal(x, y);
        }
        let (left, right, offset) = if x < y {
            (x, y, q.wrapping_sub(p))
        } else {
            (y, x, p.wrapping_sub(q))
        };
        let right = self.plus(right, offset);
        self.make(Shape::Eq(left, right), 1)
    }

    /// `a < b`, unsigned.
    fn below(&mut self, a: Term, b: Term) -> Term {
        let all = eval::mask(self.bits(a));
        if a == b {
            return self.constant(0, 1);
        }
        match (self.known(a), self.known(b)) {
            (Some(x), Some(y)) => self.constant(u128::from(x < y), 1),
            (_, Some(0)) => self.constant(0, 1),
            (_, Some(1)) => {
                let zero = self.constant(0, self.bits(a));
                self.equal(a, zero)
            }
            (_, Some(y)) => match self.shape(a) {
                Shape::Ext(false, inner) if y > eval::mask(self.bits(inner)) => self.constant(1, 1),
                Shape::Ext(false, inner) => {
                    let narrow = self.constant(y, self.bits(inner));
                    self.below(inner, narrow)
                }
                _ => self.make(Shape::Ult(a, b), 1),
            },
            (Some(x), _) if x == all => self.constant(0, 1),
            (Some(x), _) => {
                let next = self.constant(x + 1, self.bits(a));
                let opposite = self.below(b, next);
                self.not(opposite)
            }
            _ => match self.narrowed(a, b, false) {
                Some((a, b)) => self.below(a, b),
                None => self.make(Shape::Ult(a, b), 1),
            },
        }
    }

    /// `a < b`, signed.
    fn less(&mut self, a: Term, b: Term) -> Term {
        let bits = self.bits(a);
        let least = 1u128 << (bits - 1);
        if a == b {
            return self.constant(0, 1);
        }
        let positive = |terms: &Self, term: Term| match terms.shape(term) {
            Shape::Const(value) => value < least,
            Shape::Ext(false, _) => true,
            _ => false,
        };
        if positive(self, a) && positive(self, b) {
            return self.below(a, b);
        }
        match (self.known(a), self.known(b)) {
            (Some(x), Some(y)) => {
                let holds = eval::compare(Pred::Slt, x, y, bits);
                self.constant(u128::from(holds), 1)
            }
            (_, Some(y)) if y == least => self.constant(0, 1),
            (_, Some(_)) => {
                if let Shape::Ext(true, inner) = self.shape(a)
                    && let Some(narrow) = self.unextended(true, inner, b)
                {
                    return self.less(inner, narrow);
                }
                self.make(Shape::Slt(a, b), 1)
            }
            (Some(x), _) if x == least - 1 => self.constant(0, 1),
            (Some(x), _) => {
                let next = self.constant(x.wrapping_add(1), bits);
                let opposite = self.less(b, next);
                self.not(opposite)
            }
            _ => match self.narrowed(a, b, true) {
                Some((a, b)) => self.less(a, b),
                None => self.make(Shape::Slt(a, b), 1),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BITS: u16 = 4;
    const NARROW: u16 = 3;

    /// What `term` is worth with the variables holding `vars`.
    fn worth(terms: &Terms, term: Term, vars: [u128; 2]) -> u128 {
        let of = |term| worth(terms, term, vars);
        let bits = terms.bits(term);
        let compare = |pred, a, b| u128::from(eval::compare(pred, of(a), of(b), terms.bits(a)));
        let value = match terms.shape(term) {
            Shape::Const(value) => value,
            Shape::Var(var) => vars[var as usize],
            Shape::Bin(op, a, b) => {
                let op = OPS.into_iter().find(|&known| known as u8 == op).unwrap();
                eval::binary(op, of(a), of(b), bits)
            }
            Shape::Not(a) => !of(a),
            Shape::Ext(signed, a) => extended(of(a), signed, terms.bits(a)),
            Shape::Extract(lo, a) => of(a) >> lo,
            Shape::Eq(a, b) => compare(Pred::Eq, a, b),
            Shape::Ult(a, b) => compare(Pred::Ult, a, b),
            Shape::Slt(a, b) => compare(Pred::Slt, a, b),
            other => panic!("{other:?}"),
        };
        value & eval::mask(bits)
    }

    fn extended(value: u128, signed: bool, from: u16) -> u128 {
        let negative = signed && value >> (from - 1) & 1 == 1;
        value | if negative { !eval::mask(from) } else { 0 }
    }

    const OPS: [BinaryOp; 6] = [
        BinaryOp::Add,
        BinaryOp::Subtract,
        BinaryOp::And,
        BinaryOp::Or,
        BinaryOp::Xor,
        BinaryOp::ShiftLeft,
    ];
    const PREDS: [Pred; 10] = [
        Pred::Eq,
        Pred::Ne,
        Pred::Ult,
        Pred::Ule,
        Pred::Ugt,
        Pred::Uge,
        Pred::Slt,
        Pred::Sle,
        Pred::Sgt,
        Pred::Sge,
    ];

    /// Every rewrite keeps the value: terms built at random are worth what
    /// their operations compute, for all values of two 4-bit variables.
    #[test]
    fn a_term_is_worth_what_its_operations_compute() {
        let mut state = 1u64;
        let mut random = |below: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        let inputs: Vec<[u128; 2]> = (0..256).map(|n| [n & 15, n >> 4]).collect();
        for _ in 0..400 {
            let mut terms = Terms::default();
            let mut made: Vec<(Term, Vec<u128>)> = (0..2u32)
                .map(|var| {
                    let term = terms.make(Shape::Var(var), BITS);
                    (term, inputs.iter().map(|vars| vars[var as usize]).collect())
                })
                .collect();
            for _ in 0..12 {
                let (a, left) = made[random(made.len())].clone();
                let wide = |entry: &&(Term, Vec<u128>)| terms.bits(entry.0) == terms.bits(a);
                let alike: Vec<_> = made.iter().filter(wide).cloned().collect();
                let (b, right) = alike[random(alike.len())].clone();
                let bits = terms.bits(a);
                let each = |op: &dyn Fn(u128, u128) -> u128| -> Vec<u128> {
                    left.iter().zip(&right).map(|(&x, &y)| op(x, y)).collect()
                };
                let (term, values) = match random(7) {
                    0 => {
                        let value = random(16) as u128 & eval::mask(bits);
                        (terms.constant(value, bits), vec![value; inputs.len()])
                    }
                    1 | 2 => {
                        let op = OPS[random(OPS.len())];
                        let values = each(&|x, y| eval::binary(op, x, y, bits));
                        (terms.binary(op, a, b), values)
                    }
                    3 if bits < BITS => {
                        let signed = random(2) == 0;
                        let values = each(&|x, _| extended(x, signed, bits) & eval::mask(BITS));
                        (terms.extend(signed, a, BITS), values)
                    }
                    4 if bits == BITS => {
                        let lo = random(2) as u8;
                        let values = each(&|x, _| x >> lo & eval::mask(NARROW));
                        (terms.extract(lo, a, NARROW), values)
                    }
                    5 => (terms.not(a), each(&|x, _| !x & eval::mask(bits))),
                    _ => {
                        let pred = PREDS[random(PREDS.len())];
                        let values = each(&|x, y| u128::from(eval::compare(pred, x, y, bits)));
                        (terms.compare(pred, a, b), values)
                    }
                };
                for (&vars, &expected) in inputs.iter().zip(&values) {
                    let shape = terms.shape(term);
                    assert_eq!(worth(&terms, term, vars), expected, "{shape:?} {vars:?}");
                }
                let fact = terms.compare(Pred::Eq, a, b);
                let given = terms.given(fact, term);
                for (n, &vars) in inputs.iter().enumerate() {
                    if left[n] == right[n] {
                        assert_eq!(worth(&terms, given, vars), values[n], "given {vars:?}");
                    }
                }
                made.push((term, values));
            }
        }
    }
}
