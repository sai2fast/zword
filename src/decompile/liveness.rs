//! Block liveness over fixed-width bit sets.
//!
//! Each block summarises its instructions as the variables it reads before
//! writing them (`uses`) and the variables it writes (`defs`). The solver is
//! a backward worklist: O(E * V / 64) word operations.

use super::limits::{Budget, LimitHit};

/// `rows` bit sets of `bits` bits each, stored contiguously.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitMatrix {
    words: usize,
    bits: usize,
    data: Vec<u64>,
}

impl BitMatrix {
    pub fn new(rows: usize, bits: usize) -> Self {
        let words = bits.div_ceil(64);
        Self {
            words,
            bits,
            data: vec![0; rows * words],
        }
    }

    pub fn words(&self) -> usize {
        self.words
    }

    pub fn bits(&self) -> usize {
        self.bits
    }

    pub fn row(&self, row: usize) -> &[u64] {
        &self.data[row * self.words..(row + 1) * self.words]
    }

    pub fn row_mut(&mut self, row: usize) -> &mut [u64] {
        &mut self.data[row * self.words..(row + 1) * self.words]
    }

    pub fn get(&self, row: usize, bit: usize) -> bool {
        bit < self.bits && self.row(row)[bit / 64] >> (bit % 64) & 1 == 1
    }

    pub fn set(&mut self, row: usize, bit: usize) {
        if bit < self.bits {
            self.row_mut(row)[bit / 64] |= 1 << (bit % 64);
        }
    }

    /// Set every bit of a row.
    pub fn fill_row(&mut self, row: usize) {
        let bits = self.bits;
        for (index, word) in self.row_mut(row).iter_mut().enumerate() {
            let remaining = bits - (index * 64).min(bits);
            *word = if remaining >= 64 {
                u64::MAX
            } else {
                (1u64 << remaining) - 1
            };
        }
    }

    /// Set bits of a row in ascending order.
    pub fn iter_row(&self, row: usize) -> impl Iterator<Item = usize> + '_ {
        iter_bits(self.row(row))
    }
}

/// Set bits of a word slice in ascending order.
pub fn iter_bits(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    words.iter().enumerate().flat_map(|(index, &word)| {
        let mut rest = word;
        std::iter::from_fn(move || {
            if rest == 0 {
                return None;
            }
            let bit = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            Some(index * 64 + bit)
        })
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Liveness {
    pub live_in: BitMatrix,
    pub live_out: BitMatrix,
}

/// Solve `in(b) = uses(b) | (out(b) & !defs(b))`, `out(b) = union in(s)`.
/// `exit_uses` lists variables observed when control leaves the function
/// at the end of a block; they are live out of that block.
pub fn solve(
    successors: &[Vec<u32>],
    predecessors: &[Vec<u32>],
    uses: &BitMatrix,
    defs: &BitMatrix,
    exit_uses: &BitMatrix,
    budget: &mut Budget,
) -> Result<Liveness, LimitHit> {
    solve_from(successors, predecessors, uses, defs, exit_uses, budget)
}

/// [`solve`] over borrowed or inline edge lists.
pub(super) fn solve_from<S: AsRef<[u32]>, P: AsRef<[u32]>>(
    successors: &[S],
    predecessors: &[P],
    uses: &BitMatrix,
    defs: &BitMatrix,
    exit_uses: &BitMatrix,
    budget: &mut Budget,
) -> Result<Liveness, LimitHit> {
    let blocks = successors.len();
    let bits = uses.bits();
    let words = uses.words() as u64;
    let mut live_in = BitMatrix::new(blocks, bits);
    let mut live_out = BitMatrix::new(blocks, bits);
    // Later blocks first reaches a fixed point sooner on forward-ordered graphs.
    let mut pending: Vec<u32> = (0..blocks as u32).collect();
    let mut queued = vec![true; blocks];
    let mut scratch = vec![0u64; uses.words()];
    while let Some(block) = pending.pop() {
        let block = block as usize;
        queued[block] = false;
        scratch.copy_from_slice(exit_uses.row(block));
        for &successor in successors[block].as_ref() {
            budget.spend(words + 1)?;
            for (out, &input) in scratch.iter_mut().zip(live_in.row(successor as usize)) {
                *out |= input;
            }
        }
        live_out.row_mut(block).copy_from_slice(&scratch);
        budget.spend(words + 1)?;
        let mut changed = false;
        let (block_uses, block_defs) = (uses.row(block), defs.row(block));
        for (index, slot) in live_in.row_mut(block).iter_mut().enumerate() {
            let value = block_uses[index] | (scratch[index] & !block_defs[index]);
            changed |= value != *slot;
            *slot = value;
        }
        if changed {
            for &predecessor in predecessors[block].as_ref() {
                if !std::mem::replace(&mut queued[predecessor as usize], true) {
                    pending.push(predecessor);
                }
            }
        }
    }
    Ok(Liveness { live_in, live_out })
}

/// Rows of bit numbers, made a row at a time: the `uses` or `defs` of
/// [`solve_live_out`], where a row holds a few of many bits.
#[derive(Debug, Clone)]
pub(super) struct SparseRows {
    starts: Vec<u32>,
    bits: Vec<u32>,
    /// The row each bit was last added to, so that a row lists it once.
    added: Vec<u32>,
}

impl SparseRows {
    /// No rows yet; the first row is being made. Bits are below `bits`.
    pub(super) fn new(bits: usize) -> Self {
        Self {
            starts: vec![0],
            bits: Vec::new(),
            added: vec![u32::MAX; bits],
        }
    }

    /// Add `bit` to the row being made.
    pub(super) fn set(&mut self, bit: usize) {
        let row = (self.starts.len() - 1) as u32;
        if let Some(added) = self.added.get_mut(bit)
            && *added != row
        {
            *added = row;
            self.bits.push(bit as u32);
        }
    }

    /// Close the row being made and start the next.
    pub(super) fn end_row(&mut self) {
        self.starts.push(self.bits.len() as u32);
    }

    fn row(&self, row: usize) -> &[u32] {
        &self.bits[self.starts[row] as usize..self.starts[row + 1] as usize]
    }
}

/// `live_out` of [`solve_from`], for a caller that needs nothing else and
/// whose `uses` and `defs` hold few bits a block. `live_out` is made in the
/// rows of `exit_uses`: a block's row holds its exit uses until the block
/// is first visited, and then its last `live_out`, which holds them too and
/// which the next visit only adds to (`live_in` only grows). Every visit,
/// and so every step spent and the result, is that of `solve_from`.
pub(super) fn solve_live_out<S: AsRef<[u32]>, P: AsRef<[u32]>>(
    successors: &[S],
    predecessors: &[P],
    uses: &SparseRows,
    defs: &SparseRows,
    exit_uses: BitMatrix,
    budget: &mut Budget,
) -> Result<BitMatrix, LimitHit> {
    let blocks = successors.len();
    let words = exit_uses.words() as u64;
    let mut live_in = BitMatrix::new(blocks, exit_uses.bits());
    let mut live_out = exit_uses;
    let mut pending: Vec<u32> = (0..blocks as u32).collect();
    let mut queued = vec![true; blocks];
    let mut scratch = vec![0u64; live_out.words()];
    while let Some(block) = pending.pop() {
        let block = block as usize;
        queued[block] = false;
        scratch.copy_from_slice(live_out.row(block));
        for &successor in successors[block].as_ref() {
            budget.spend(words + 1)?;
            for (out, &input) in scratch.iter_mut().zip(live_in.row(successor as usize)) {
                *out |= input;
            }
        }
        live_out.row_mut(block).copy_from_slice(&scratch);
        budget.spend(words + 1)?;
        // `uses | (out & !defs)`.
        for &bit in defs.row(block) {
            scratch[bit as usize / 64] &= !(1 << (bit % 64));
        }
        for &bit in uses.row(block) {
            scratch[bit as usize / 64] |= 1 << (bit % 64);
        }
        let row = live_in.row_mut(block);
        if *row != *scratch {
            row.copy_from_slice(&scratch);
            for &predecessor in predecessors[block].as_ref() {
                if !std::mem::replace(&mut queued[predecessor as usize], true) {
                    pending.push(predecessor);
                }
            }
        }
    }
    Ok(live_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::dom::tests::{Rng, predecessors, random_graph};
    use crate::decompile::limits::WORK_BUDGET;

    #[test]
    fn bit_matrix_rows_are_independent_and_iterate_in_order() {
        let mut matrix = BitMatrix::new(3, 130);
        assert_eq!(matrix.words(), 3);
        matrix.set(1, 0);
        matrix.set(1, 64);
        matrix.set(1, 129);
        matrix.set(1, 130); // out of range: ignored
        matrix.set(2, 5);
        assert_eq!(matrix.iter_row(1).collect::<Vec<_>>(), [0, 64, 129]);
        assert_eq!(matrix.iter_row(0).count(), 0);
        assert!(matrix.get(2, 5) && !matrix.get(2, 6) && !matrix.get(1, 130));
        matrix.fill_row(0);
        assert_eq!(
            matrix.iter_row(0).collect::<Vec<_>>(),
            (0..130).collect::<Vec<_>>()
        );
        assert_eq!(matrix.iter_row(2).collect::<Vec<_>>(), [5]);
    }

    /// Liveness from its definition: a variable is live into a block when
    /// some path from the block's start reaches a read of it before a write.
    fn live_in_by_search(
        successors: &[Vec<u32>],
        uses: &BitMatrix,
        defs: &BitMatrix,
        exit_uses: &BitMatrix,
        block: usize,
        variable: usize,
    ) -> bool {
        let mut seen = vec![false; successors.len()];
        let mut pending = vec![block];
        seen[block] = true;
        while let Some(current) = pending.pop() {
            if uses.get(current, variable) {
                return true;
            }
            if defs.get(current, variable) {
                continue;
            }
            if exit_uses.get(current, variable) {
                return true;
            }
            for &next in &successors[current] {
                if !std::mem::replace(&mut seen[next as usize], true) {
                    pending.push(next as usize);
                }
            }
        }
        false
    }

    #[test]
    fn loop_carries_a_use_around_the_backedge_but_not_past_a_write() {
        // 0 -> 1 -> 2 -> 1, 2 -> 3. Variable 0 is read in 2; variable 1 is
        // written in 1 and read in 3; variable 2 is observed at the exit.
        let successors = vec![vec![1], vec![2], vec![1, 3], vec![]];
        let preds = predecessors(&successors);
        let mut uses = BitMatrix::new(4, 3);
        let mut defs = BitMatrix::new(4, 3);
        let mut exits = BitMatrix::new(4, 3);
        uses.set(2, 0);
        defs.set(1, 1);
        uses.set(3, 1);
        exits.set(3, 2);
        let mut budget = Budget::new(WORK_BUDGET);
        let live = solve(&successors, &preds, &uses, &defs, &exits, &mut budget).unwrap();
        let row = |matrix: &BitMatrix, block| matrix.iter_row(block).collect::<Vec<_>>();
        assert_eq!(row(&live.live_in, 0), [0, 2]);
        assert_eq!(row(&live.live_in, 1), [0, 2]);
        assert_eq!(row(&live.live_out, 1), [0, 1, 2]);
        assert_eq!(row(&live.live_in, 2), [0, 1, 2]);
        assert_eq!(row(&live.live_in, 3), [1, 2]);
        assert_eq!(row(&live.live_out, 3), [2]);
    }

    #[test]
    fn random_graphs_match_liveness_by_path_search() {
        let mut rng = Rng(0x11fe_5eed);
        for round in 0..300 {
            let blocks = 1 + rng.below(12) as usize;
            let variables = 1 + rng.below(70) as usize;
            let successors = random_graph(&mut rng, blocks);
            let preds = predecessors(&successors);
            let mut uses = BitMatrix::new(blocks, variables);
            let mut defs = BitMatrix::new(blocks, variables);
            let mut exits = BitMatrix::new(blocks, variables);
            for (block, succs) in successors.iter().enumerate().take(blocks) {
                for variable in 0..variables {
                    match rng.below(8) {
                        0 => uses.set(block, variable),
                        1 => defs.set(block, variable),
                        2 => {
                            uses.set(block, variable);
                            defs.set(block, variable);
                        }
                        3 if succs.is_empty() => exits.set(block, variable),
                        _ => {}
                    }
                }
            }
            let mut budget = Budget::new(WORK_BUDGET);
            let live = solve(&successors, &preds, &uses, &defs, &exits, &mut budget).unwrap();
            for block in 0..blocks {
                for variable in 0..variables {
                    assert_eq!(
                        live.live_in.get(block, variable),
                        live_in_by_search(&successors, &uses, &defs, &exits, block, variable),
                        "round {round}, block {block}, variable {variable}"
                    );
                }
            }
        }
    }

    #[test]
    fn live_out_from_rows_matches_the_full_solve_and_its_steps() {
        let mut rng = Rng(0x5a7e_0b17);
        for round in 0..400 {
            let blocks = 1 + rng.below(14) as usize;
            let variables = 1 + rng.below(140) as usize;
            let successors = random_graph(&mut rng, blocks);
            let preds = predecessors(&successors);
            let mut uses = BitMatrix::new(blocks, variables);
            let mut defs = BitMatrix::new(blocks, variables);
            let mut exits = BitMatrix::new(blocks, variables);
            let mut use_rows = SparseRows::new(variables);
            let mut def_rows = SparseRows::new(variables);
            for block in 0..blocks {
                for _ in 0..rng.below(2 * variables as u64 + 1) {
                    let variable = rng.below(variables as u64 + 1) as usize;
                    match rng.below(5) {
                        0 | 1 => {
                            uses.set(block, variable);
                            use_rows.set(variable);
                        }
                        2 => {
                            defs.set(block, variable);
                            def_rows.set(variable);
                        }
                        3 => {
                            uses.set(block, variable);
                            use_rows.set(variable);
                            defs.set(block, variable);
                            def_rows.set(variable);
                        }
                        _ => exits.set(block, variable),
                    }
                }
                use_rows.end_row();
                def_rows.end_row();
            }
            for steps in [WORK_BUDGET, 1 + rng.below(40 * blocks as u64)] {
                let mut full_budget = Budget::new(steps);
                let full = solve(&successors, &preds, &uses, &defs, &exits, &mut full_budget);
                let mut budget = Budget::new(steps);
                let out = solve_live_out(
                    &successors,
                    &preds,
                    &use_rows,
                    &def_rows,
                    exits.clone(),
                    &mut budget,
                );
                assert_eq!(budget.remaining(), full_budget.remaining(), "round {round}");
                match (full, out) {
                    (Ok(full), Ok(out)) => assert_eq!(out, full.live_out, "round {round}"),
                    (Err(_), Err(_)) => {}
                    _ => panic!("round {round}: one solve ran out of steps"),
                }
            }
        }
    }

    #[test]
    fn exhausted_budget_is_reported() {
        let successors = vec![vec![1], vec![0]];
        let preds = predecessors(&successors);
        let sets = BitMatrix::new(2, 64);
        let mut budget = Budget::new(1);
        assert!(solve(&successors, &preds, &sets, &sets, &sets, &mut budget).is_err());
    }
}
