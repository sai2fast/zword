//! A mechanised check of the printed text.
//!
//! `eval::run_tree` runs the statement tree, which the text is printed
//! from. The printer then rewrites what it prints: nested tests merge into
//! `&&` and `||` conditions, a copy before a return folds into the return,
//! an `else` after an arm that never falls through moves after the `if`,
//! conditions flip, one-statement arms move onto the `if` line, and
//! jump-table dispatches print as `switch` statements whose cases fall into
//! one another. None of that is in the tree, so none of it is checked by
//! running the tree.
//!
//! This module runs the text itself. It parses the control structure of
//! the printed lines on its own: braces, `if`/`else if`/`else`, `while`,
//! `do`/`while`, `while (true)`, `switch`/`case`/`default`, labels,
//! `goto`, `break`, `continue`, and the `&&`, `||`, `!` and brackets of
//! every condition. What the printer records per line (`emit_text::Piece`)
//! says only what each statement, each condition between the logical
//! operators, the selector of a switch and each exit stands for; the
//! control flow between them is the text's. The parsed program then runs
//! on the same initial state as the IR, with C's meaning for every
//! construct, and its trace must refine the IR's exactly as the tree's
//! does. A negated condition must print as the condition itself under `!`
//! or with its comparison inverted, which is checked on the text too.

use std::collections::HashMap;

use crate::ir::FunctionIr;

use super::emit::Cond;
use super::emit_text::{self, Piece, Recorded, label_name, landing_name};
use super::eval::{self, Event, Exit, ExitStep, StopReason, TreeDriver, TreeTrace};
use super::hir::{BlockId, Function, ValueId};
use super::limits::Budget;
use super::pipeline::Output;

/// Work given to the reprint of a function for the check.
const CHECK_BUDGET: u64 = 1 << 40;
/// Deepest nesting of conditions or constructs the parser follows.
const MAX_DEPTH: usize = 512;
/// How far from the entry stack pointer a register save is looked for.
/// Windows x64 code also saves above it, in the home space of its caller.
const MAX_FRAME: u64 = 1 << 20;

/// The outcome of checking one function's text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextCheck {
    /// The text ran on this many seeds and refined the IR on each.
    Passed { compared: usize },
    /// The text could not be checked, and why.
    Skipped(String),
    /// The text does not mean what the IR does, or does not parse.
    Failed(String),
}

#[derive(Debug, Clone)]
enum Formula {
    True,
    Atom(usize),
    Not(Box<Formula>),
    And(Box<Formula>, Box<Formula>),
    Or(Box<Formula>, Box<Formula>),
}

/// One step of the program the text compiles to.
#[derive(Debug, Clone)]
enum Step {
    Pieces(Vec<Piece>),
    /// Jump to `target` when the formula is `when`.
    Test {
        formula: Formula,
        atoms: Vec<(Cond, Vec<Piece>)>,
        when: bool,
        target: usize,
        /// The test of a `while`.
        first: bool,
    },
    Jump(usize),
    Goto(String),
    Switch {
        sel: ValueId,
        table: Vec<(u64, usize)>,
        default: usize,
    },
    Exit(BlockId),
}

const PATCH: usize = usize::MAX;

/// A recorded condition of a line: its byte range, what it tests, the text
/// of the condition it negates, and whether it is an integer comparison.
type Atom = (usize, usize, Cond, Option<String>, bool);

/// A condition of one line: the formula over the line's atoms.
struct Condition {
    formula: Formula,
    /// Each condition with what runs just before it is tested.
    atoms: Vec<(Cond, Vec<Piece>)>,
    /// Byte offset just after the `)` that closes the condition.
    end: usize,
}

struct Parser<'a> {
    lines: Vec<&'a str>,
    runs: &'a [Vec<Piece>],
    at: usize,
    end: usize,
    steps: Vec<Step>,
    labels: HashMap<String, usize>,
    /// Open loops and switches: where `continue` goes, the jumps of their
    /// `break` statements and of their `continue` statements to patch.
    open: Vec<Open>,
    depth: usize,
}

struct Open {
    /// `None` for a switch: `continue` belongs to the enclosing loop.
    continue_at: Option<ContinueAt>,
    breaks: Vec<usize>,
    /// Jumps of `continue` to a test not laid out yet.
    continues: Vec<usize>,
}

#[derive(Clone, Copy)]
enum ContinueAt {
    Known(usize),
    /// The test of a `do`/`while`, not laid out yet: jumps to patch.
    Pending,
}

fn err<T>(line: usize, what: impl Into<String>) -> Result<T, String> {
    Err(format!("line {}: {}", line + 1, what.into()))
}

/// Whether `negated` is the text of the negation of `plain`: `!` before it,
/// with or without brackets, or, for an integer comparison (`integer`), its
/// comparison operator inverted.
fn negation_of(plain: &str, negated: &str, integer: bool) -> bool {
    // `!` binds tighter than every binary operator, so it may stand
    // unbracketed only before a condition with none outside brackets: the
    // printer spaces every binary operator.
    let mut depth = 0i32;
    let unary = plain.chars().all(|c| {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth -= 1,
            ' ' if depth == 0 => return false,
            _ => {}
        }
        true
    });
    if let Some(rest) = negated.strip_prefix('!')
        && ((rest == plain && unary) || rest == format!("({plain})"))
    {
        return true;
    }
    if !integer {
        return false;
    }
    let position = plain
        .bytes()
        .zip(negated.bytes())
        .position(|(a, b)| a != b)
        .unwrap_or(plain.len().min(negated.len()));
    const INVERSE: [(&str, &str); 6] = [
        ("==", "!="),
        ("!=", "=="),
        ("<=", ">"),
        (">=", "<"),
        ("<", ">="),
        (">", "<="),
    ];
    INVERSE.iter().any(|(from, to)| {
        plain[position..].starts_with(from)
            && negated[position..].starts_with(to)
            && plain[position + from.len()..] == negated[position + to.len()..]
            && plain[..position] == negated[..position]
            // Not part of a longer operator: `a < b` against `a << b`.
            && !plain[position + from.len()..].starts_with(['<', '>', '='])
    })
}

/// Parse `case a: case b ... c:` into the values it lists.
fn case_values(text: &str) -> Option<Vec<u64>> {
    let number = |word: &str| match word.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => word.parse::<u64>().ok(),
    };
    let mut values = Vec::new();
    let mut rest = text.trim();
    while !rest.is_empty() {
        rest = rest.strip_prefix("case ")?;
        let colon = rest.find(':')?;
        let label = rest[..colon].trim();
        match label.split_once(" ... ") {
            Some((low, high)) => {
                let (low, high) = (number(low.trim())?, number(high.trim())?);
                if high < low || high - low > super::switch::MAX_CASES {
                    return None;
                }
                values.extend(low..=high);
            }
            None => values.push(number(label)?),
        }
        rest = rest[colon + 1..].trim_start();
    }
    (!values.is_empty()).then_some(values)
}

fn is_label(text: &str) -> bool {
    text.strip_suffix(':').is_some_and(|name| {
        !name.is_empty()
            && name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            && name != "default"
    })
}

/// The leading pieces of a line that run where control reaches it.
fn split_prefix(pieces: &[Piece]) -> (Vec<Piece>, Vec<Piece>) {
    let count = pieces
        .iter()
        .take_while(|piece| matches!(piece, Piece::Stmt { prefix: true, .. }))
        .count();
    (pieces[..count].to_vec(), pieces[count..].to_vec())
}

impl Parser<'_> {
    fn text(&self, line: usize) -> &str {
        self.lines[line].trim_start()
    }

    fn lead(&self, line: usize) -> usize {
        self.lines[line].len() - self.text(line).len()
    }

    fn push(&mut self, step: Step) -> usize {
        self.steps.push(step);
        self.steps.len() - 1
    }

    fn pieces(&mut self, pieces: Vec<Piece>) {
        if !pieces.is_empty() {
            self.push(Step::Pieces(pieces));
        }
    }

    fn patch(&mut self, at: usize) {
        let here = self.steps.len();
        match &mut self.steps[at] {
            Step::Test { target, .. } | Step::Jump(target) => *target = here,
            Step::Switch { default, .. } => *default = here,
            _ => {}
        }
    }

    /// The condition that starts at byte `start` of line `line`, after the
    /// opening bracket, up to its closing bracket.
    fn condition(&self, line: usize, start: usize) -> Result<Condition, String> {
        self.condition_of(line, start, &self.runs[line])
    }

    /// As `condition`, for the condition `pieces` record.
    fn condition_of(
        &self,
        line: usize,
        start: usize,
        pieces: &[Piece],
    ) -> Result<Condition, String> {
        let text = self.lines[line];
        // Each condition, and the statements that print nothing recorded
        // just before it: they run when the test reaches it.
        let mut atoms: Vec<Atom> = Vec::new();
        let mut pre: Vec<Vec<Piece>> = Vec::new();
        let mut waiting = Vec::new();
        for piece in pieces {
            match piece {
                Piece::Atom {
                    cond,
                    start,
                    end,
                    plain,
                    integer,
                } => {
                    atoms.push((
                        *start as usize,
                        *end as usize,
                        *cond,
                        plain.clone(),
                        *integer,
                    ));
                    pre.push(std::mem::take(&mut waiting));
                }
                Piece::Stmt { prefix: false, .. } => waiting.push(piece.clone()),
                _ => {}
            }
        }
        for (atom_start, atom_end, cond, plain, integer) in &atoms {
            let Some(printed) = text.get(*atom_start..*atom_end) else {
                return err(line, "a condition lies outside its line");
            };
            if cond.negate {
                match plain {
                    Some(plain) if negation_of(plain, printed, *integer) => {}
                    _ => {
                        return err(
                            line,
                            format!("`{printed}` is not the negation of {plain:?}"),
                        );
                    }
                }
            }
        }
        let mut used = vec![false; atoms.len()];
        let mut position = start;
        let formula = self.or(line, &atoms, &mut used, &mut position, 0)?;
        skip_spaces(text, &mut position);
        if !text[position..].starts_with(')') {
            return err(line, format!("a condition does not end at `)`: {text}"));
        }
        if used.contains(&false) {
            return err(
                line,
                "a recorded condition is not part of the text's condition",
            );
        }
        Ok(Condition {
            formula,
            atoms: atoms.iter().map(|atom| atom.2).zip(pre).collect(),
            end: position + 1,
        })
    }

    #[allow(clippy::type_complexity)]
    fn or(
        &self,
        line: usize,
        atoms: &[Atom],
        used: &mut [bool],
        position: &mut usize,
        depth: usize,
    ) -> Result<Formula, String> {
        let mut left = self.and(line, atoms, used, position, depth)?;
        loop {
            skip_spaces(self.lines[line], position);
            if self.lines[line][*position..].starts_with("||") {
                *position += 2;
                let right = self.and(line, atoms, used, position, depth)?;
                left = Formula::Or(Box::new(left), Box::new(right));
            } else {
                return Ok(left);
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn and(
        &self,
        line: usize,
        atoms: &[Atom],
        used: &mut [bool],
        position: &mut usize,
        depth: usize,
    ) -> Result<Formula, String> {
        let mut left = self.unary(line, atoms, used, position, depth)?;
        loop {
            skip_spaces(self.lines[line], position);
            if self.lines[line][*position..].starts_with("&&") {
                *position += 2;
                let right = self.unary(line, atoms, used, position, depth)?;
                left = Formula::And(Box::new(left), Box::new(right));
            } else {
                return Ok(left);
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn unary(
        &self,
        line: usize,
        atoms: &[Atom],
        used: &mut [bool],
        position: &mut usize,
        depth: usize,
    ) -> Result<Formula, String> {
        if depth > MAX_DEPTH {
            return err(line, "conditions nest too deeply");
        }
        let text = self.lines[line];
        skip_spaces(text, position);
        // Statements printed before a test as the operands of a comma
        // expression (`(s, c)`): what they run is that test's `pre`.
        if let Some(end) = self.runs[line].iter().find_map(|piece| match piece {
            Piece::Comma { start, end } if *start as usize == *position => Some(*end as usize),
            _ => None,
        }) {
            *position = end;
            return self.unary(line, atoms, used, position, depth + 1);
        }
        if let Some(index) = atoms.iter().position(|atom| atom.0 == *position) {
            if used[index] {
                return err(line, "a condition is read twice");
            }
            used[index] = true;
            *position = atoms[index].1;
            return Ok(Formula::Atom(index));
        }
        let rest = &text[*position..];
        if rest.starts_with("true") {
            *position += 4;
            return Ok(Formula::True);
        }
        if rest.starts_with('!') {
            *position += 1;
            let inner = self.unary(line, atoms, used, position, depth + 1)?;
            return Ok(Formula::Not(Box::new(inner)));
        }
        if rest.starts_with('(') {
            *position += 1;
            let inner = self.or(line, atoms, used, position, depth + 1)?;
            skip_spaces(text, position);
            if !text[*position..].starts_with(')') {
                return err(line, "an unbalanced bracket in a condition");
            }
            *position += 1;
            return Ok(inner);
        }
        err(line, format!("unparsed condition text at `{rest}`"))
    }

    /// Statements up to the line that closes the enclosing block, which is
    /// left for the caller. What that line runs on arrival runs at the end
    /// of this block.
    fn block(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return err(self.at, "constructs nest too deeply");
        }
        while self.at < self.end {
            let line = self.at;
            let text = self.text(line).to_owned();
            if text.starts_with('}') {
                let (prefix, _) = split_prefix(&self.runs[line]);
                self.pieces(prefix);
                self.depth -= 1;
                return Ok(());
            }
            if text.starts_with("case ") || text == "default:" {
                // The end of a case: the caller lays out the next one.
                let (prefix, _) = split_prefix(&self.runs[line]);
                self.pieces(prefix);
                self.depth -= 1;
                return Ok(());
            }
            self.item(line, &text)?;
        }
        err(self.at, "the function body is not closed")
    }

    fn expect_close(&mut self, exact: &str) -> Result<usize, String> {
        let line = self.at;
        if line >= self.end || self.text(line) != exact {
            return err(line, format!("expected `{exact}`"));
        }
        self.at += 1;
        Ok(line)
    }

    fn item(&mut self, line: usize, text: &str) -> Result<(), String> {
        let lead = self.lead(line);
        let (prefix, rest) = split_prefix(&self.runs[line]);
        if text.starts_with("if (") {
            self.pieces(prefix);
            return self.if_(line, lead + 4);
        }
        if text == "while (true) {" {
            self.pieces(prefix);
            self.at += 1;
            let top = self.steps.len();
            self.open(Some(ContinueAt::Known(top)));
            self.block()?;
            self.expect_close("}")?;
            self.push(Step::Jump(top));
            self.close();
            return Ok(());
        }
        if text.starts_with("while (") {
            // What the loop's head runs is part of each test.
            self.pieces(prefix);
            let top = self.steps.len();
            let head: Vec<Piece> = rest
                .iter()
                .filter(|piece| matches!(piece, Piece::Head { .. }))
                .cloned()
                .collect();
            self.pieces(head);
            let condition = self.condition(line, lead + 7)?;
            if self.lines[line][condition.end..].trim() != "{" {
                return err(line, "a `while` without a block");
            }
            let test = self.push(Step::Test {
                formula: condition.formula,
                atoms: condition.atoms,
                when: false,
                target: PATCH,
                first: true,
            });
            self.at += 1;
            self.open(Some(ContinueAt::Known(top)));
            self.block()?;
            self.expect_close("}")?;
            self.push(Step::Jump(top));
            self.patch(test);
            self.close();
            return Ok(());
        }
        if text == "do {" {
            self.pieces(prefix);
            self.at += 1;
            let top = self.steps.len();
            self.open(Some(ContinueAt::Pending));
            self.block()?;
            let tail = self.at;
            if tail >= self.end || !self.text(tail).starts_with("} while (") {
                return err(tail, "a `do` without its `while`");
            }
            // `continue` in a `do` goes to its test.
            let continues = self
                .open
                .last_mut()
                .map(|open| std::mem::take(&mut open.continues))
                .unwrap_or_default();
            for at in continues {
                self.patch(at);
            }
            let condition = self.condition(tail, self.lead(tail) + 9)?;
            if self.lines[tail][condition.end..].trim() != ";" {
                return err(tail, "a `do`/`while` test without `;`");
            }
            self.push(Step::Test {
                formula: condition.formula,
                atoms: condition.atoms,
                when: true,
                target: top,
                first: false,
            });
            self.at += 1;
            self.close();
            return Ok(());
        }
        if text.starts_with("switch (") {
            return self.switch(line, lead + 8, prefix);
        }
        if is_label(text) {
            self.pieces(prefix);
            let name = text.trim_end_matches(':').to_owned();
            if self.labels.insert(name, self.steps.len()).is_some() {
                return err(line, "a label is defined twice");
            }
            self.at += 1;
            return Ok(());
        }
        self.pieces(prefix);
        if let Some(start) = rest.iter().find_map(|piece| match piece {
            Piece::Choice { start } => Some(*start as usize),
            _ => None,
        }) {
            return self.choice(line, start, &rest);
        }
        self.tail(line, text, rest)?;
        self.at += 1;
        Ok(())
    }

    /// A statement that runs one of two arms on its condition (the
    /// source-expressions layer: `v = (c) ? a : b;`, `v = (c);`,
    /// `__x86_save_vector_arguments(p, c);`). The condition runs as an
    /// `if`'s does, from byte `start` to its closing bracket; the pieces
    /// after `Arm { then_: true }` are what runs when it holds, those after
    /// `Arm { then_: false }` what runs when it does not.
    fn choice(&mut self, line: usize, start: usize, pieces: &[Piece]) -> Result<(), String> {
        if !self.lines[line].trim_end().ends_with(';') {
            return err(line, "a choice does not end as a statement");
        }
        self.arms(line, start, pieces)?;
        self.at += 1;
        Ok(())
    }

    /// A choice of the line and what its arms run, choices of their own
    /// included. `pieces` start with its condition and end with its arms.
    fn arms(&mut self, line: usize, start: usize, pieces: &[Piece]) -> Result<(), String> {
        let mut depth = 0;
        let mut arms = [None; 2];
        for (at, piece) in pieces.iter().enumerate() {
            match piece {
                Piece::Choice { .. } if arms[0].is_some() => depth += 1,
                Piece::ChoiceEnd => depth -= 1,
                Piece::Arm { then_ } if depth == 0 => arms[usize::from(!then_)] = Some(at),
                _ => {}
            }
        }
        let [Some(yes), Some(no)] = arms else {
            return err(line, "a choice without its two arms");
        };
        if no < yes {
            return err(line, "a choice's arms are out of order");
        }
        let condition = self.condition_of(line, start, &pieces[..yes])?;
        let test = self.push(Step::Test {
            formula: condition.formula,
            atoms: condition.atoms,
            when: false,
            target: PATCH,
            first: false,
        });
        self.arm(line, &pieces[yes + 1..no])?;
        let skip = self.push(Step::Jump(PATCH));
        self.patch(test);
        self.arm(line, &pieces[no + 1..])?;
        self.patch(skip);
        Ok(())
    }

    /// What one arm of a choice runs.
    fn arm(&mut self, line: usize, pieces: &[Piece]) -> Result<(), String> {
        let choice = pieces
            .iter()
            .position(|piece| matches!(piece, Piece::Choice { .. }));
        let end = pieces
            .iter()
            .rposition(|piece| matches!(piece, Piece::ChoiceEnd));
        let statements = |pieces: &[Piece]| {
            if pieces
                .iter()
                .all(|piece| matches!(piece, Piece::Stmt { .. }))
            {
                Ok(pieces.to_vec())
            } else {
                err(line, "an arm of a choice runs more than statements")
            }
        };
        let (Some(at), Some(end)) = (choice, end) else {
            self.pieces(statements(pieces)?);
            return Ok(());
        };
        let Piece::Choice { start } = pieces[at] else {
            unreachable!("`choice` finds a choice");
        };
        self.pieces(statements(&pieces[..at])?);
        self.arms(line, start as usize, &pieces[at + 1..end])?;
        self.pieces(statements(&pieces[end + 1..])?);
        Ok(())
    }

    fn open(&mut self, continue_at: Option<ContinueAt>) {
        self.open.push(Open {
            continue_at,
            breaks: Vec::new(),
            continues: Vec::new(),
        });
    }

    fn close(&mut self) {
        if let Some(open) = self.open.pop() {
            for at in open.breaks {
                self.patch(at);
            }
        }
    }

    /// A statement, exit or jump, alone on a line or after the condition of
    /// a one-line `if`. `pieces` are what it runs.
    fn tail(&mut self, line: usize, text: &str, pieces: Vec<Piece>) -> Result<(), String> {
        let text = text.trim();
        let exit = pieces
            .iter()
            .position(|piece| matches!(piece, Piece::Exit { .. }));
        let jump = text == "break;" || text == "continue;" || text.starts_with("goto ");
        if jump {
            if pieces
                .iter()
                .any(|piece| !matches!(piece, Piece::Stmt { .. }))
            {
                return err(line, "a jump runs an exit or a condition");
            }
            self.pieces(pieces);
            if text == "break;" {
                let at = self.push(Step::Jump(PATCH));
                match self.open.last_mut() {
                    Some(open) => open.breaks.push(at),
                    None => return err(line, "`break` outside a loop or switch"),
                }
            } else if text == "continue;" {
                let Some(owner) = self
                    .open
                    .iter()
                    .rposition(|open| open.continue_at.is_some())
                else {
                    return err(line, "`continue` outside a loop");
                };
                match self.open[owner].continue_at {
                    Some(ContinueAt::Known(top)) => {
                        self.push(Step::Jump(top));
                    }
                    _ => {
                        let at = self.push(Step::Jump(PATCH));
                        self.open[owner].continues.push(at);
                    }
                }
            } else {
                let name = text
                    .strip_prefix("goto ")
                    .and_then(|name| name.strip_suffix(';'))
                    .ok_or_else(|| format!("line {}: a malformed goto", line + 1))?;
                self.push(Step::Goto(name.trim().to_owned()));
            }
            return Ok(());
        }
        if text.starts_with("if ")
            || text.starts_with("while ")
            || text.starts_with("switch ")
            || text.starts_with("do ")
            || text.starts_with("else")
            || text.starts_with("case ")
        {
            return err(line, format!("an unparsed construct: {text}"));
        }
        if pieces
            .iter()
            .any(|piece| matches!(piece, Piece::Atom { .. } | Piece::Sel { .. }))
        {
            return err(line, "a statement line holds a condition");
        }
        match exit {
            Some(index) => {
                // A `void` function's tail call is a call statement and
                // `return;` (readable-declarations layer).
                // A register thunk's comment goes on after "tail call" (row 83).
                let void_tail_call = text.contains("; return; /* tail call");
                if !(text.starts_with("return") || text.starts_with("__") || void_tail_call) {
                    return err(line, format!("an exit that does not print as one: {text}"));
                }
                if index + 1 != pieces.len() {
                    return err(line, "a statement follows an exit on its line");
                }
                let Piece::Exit { block } = pieces[index] else {
                    unreachable!("an exit position holds an exit");
                };
                self.pieces(pieces[..index].to_vec());
                self.push(Step::Exit(block));
            }
            None => self.pieces(pieces),
        }
        Ok(())
    }

    /// `if (c) {`, `if (c) statement`, and the `else` chain after them.
    /// `start` is the byte after the opening bracket.
    fn if_(&mut self, line: usize, start: usize) -> Result<(), String> {
        let condition = self.condition(line, start)?;
        let rest = self.lines[line][condition.end..].trim().to_owned();
        let test = self.push(Step::Test {
            formula: condition.formula,
            atoms: condition.atoms,
            when: false,
            target: PATCH,
            first: false,
        });
        if rest != "{" {
            // One statement on the line of its `if`: what the line runs
            // after its conditions is the arm.
            let arm: Vec<Piece> = {
                let pieces = &self.runs[line];
                let last_atom = pieces
                    .iter()
                    .rposition(|piece| matches!(piece, Piece::Atom { .. }));
                pieces[last_atom.map_or(0, |at| at + 1)..].to_vec()
            };
            self.tail(line, &rest, arm)?;
            self.patch(test);
            self.at += 1;
            return Ok(());
        }
        self.at += 1;
        self.block()?;
        let close = self.at;
        if close >= self.end {
            return err(close, "an `if` is not closed");
        }
        let text = self.text(close).to_owned();
        if text == "}" {
            self.at += 1;
            self.patch(test);
            return Ok(());
        }
        if text == "} else {" {
            let skip = self.push(Step::Jump(PATCH));
            self.patch(test);
            self.at += 1;
            self.block()?;
            self.expect_close("}")?;
            self.patch(skip);
            return Ok(());
        }
        if text.starts_with("} else if (") {
            let skip = self.push(Step::Jump(PATCH));
            self.patch(test);
            let start = self.lead(close) + 11;
            // The rest of the chain is an `if` of its own on this line; what
            // the line ran on arrival belongs to the arm that closed.
            self.if_(close, start)?;
            self.patch(skip);
            return Ok(());
        }
        err(close, format!("an `if` closes with `{text}`"))
    }

    fn switch(&mut self, line: usize, start: usize, prefix: Vec<Piece>) -> Result<(), String> {
        self.pieces(prefix);
        let text = self.lines[line];
        let sel = self.runs[line].iter().find_map(|piece| match piece {
            Piece::Sel {
                value,
                start: at,
                end,
            } if *at as usize == start => Some((*value, *end as usize)),
            _ => None,
        });
        let Some((sel, end)) = sel else {
            return err(line, "a switch without its selector");
        };
        if text[end..].trim() != ") {" {
            return err(line, "a malformed switch line");
        }
        let test = self.push(Step::Switch {
            sel,
            table: Vec::new(),
            default: PATCH,
        });
        self.open(None);
        self.at += 1;
        let mut table: Vec<(u64, usize)> = Vec::new();
        let mut default = None;
        let mut first = true;
        loop {
            let line = self.at;
            if line >= self.end {
                return err(line, "a switch is not closed");
            }
            let text = self.text(line).to_owned();
            if text == "}" {
                if first && !split_prefix(&self.runs[line]).0.is_empty() {
                    return err(line, "a switch runs something no case reaches");
                }
                break;
            }
            // What a case line runs on arrival ended the previous case,
            // where the parser put it; before the first case nothing runs.
            let (prefix, rest) = split_prefix(&self.runs[line]);
            if (first && !prefix.is_empty()) || !rest.is_empty() {
                return err(line, "a case line runs something");
            }
            first = false;
            let here = self.steps.len();
            if text == "default:" {
                if default.replace(here).is_some() {
                    return err(line, "two defaults");
                }
            } else {
                let values = case_values(&text)
                    .ok_or_else(|| format!("line {}: a malformed case", line + 1))?;
                for value in values {
                    if table.iter().any(|&(known, _)| known == value) {
                        return err(line, "a value labels two cases");
                    }
                    table.push((value, here));
                }
            }
            self.at += 1;
            self.block()?;
        }
        self.at += 1;
        if let Step::Switch {
            table: slot,
            default: other,
            ..
        } = &mut self.steps[test]
        {
            *slot = table;
            *other = default.unwrap_or(PATCH);
        }
        if default.is_none() {
            self.patch(test);
        }
        self.close();
        Ok(())
    }
}

fn skip_spaces(text: &str, position: &mut usize) {
    while text.as_bytes().get(*position) == Some(&b' ') {
        *position += 1;
    }
}

/// The parsed program of a function's text.
struct Program {
    steps: Vec<Step>,
    labels: HashMap<String, usize>,
}

fn parse(recorded: &Recorded) -> Result<Program, String> {
    if recorded.lines.len() != recorded.runs.len() {
        return Err("the record does not cover every line".to_owned());
    }
    // A long control line prints on several lines, each continuation
    // starting with its `&&` or `||` (`emit_text::wrap_headers`), and
    // runs nothing: joined to the line before with one space, it gives back
    // the line its pieces describe.
    let mut texts: Vec<String> = Vec::with_capacity(recorded.lines.len());
    let mut joined: Vec<Vec<Piece>> = Vec::with_capacity(recorded.runs.len());
    for (line, run) in recorded.lines.iter().zip(&recorded.runs) {
        let trimmed = line.text.trim_start();
        if let Some(last) = texts.last_mut()
            && (trimmed.starts_with("&& ") || trimmed.starts_with("|| "))
        {
            if !run.is_empty() {
                return Err("a continued line runs something".to_owned());
            }
            last.push(' ');
            last.push_str(trimmed);
            continue;
        }
        texts.push(line.text.clone());
        joined.push(run.clone());
    }
    let lines: Vec<&str> = texts.iter().map(String::as_str).collect();
    // The body follows the header line, the first line at the left margin
    // that opens a block, and ends at the last line.
    let header = lines
        .iter()
        .position(|line| !line.starts_with(' ') && line.ends_with('{'))
        .ok_or("no function header")?;
    let last = lines.len().checked_sub(1).ok_or("no lines")?;
    if lines[last] != "}" || last <= header {
        return Err("the function body is not closed".to_owned());
    }
    let mut parser = Parser {
        lines,
        runs: &joined,
        at: header + 1,
        end: last,
        steps: Vec::new(),
        labels: HashMap::new(),
        open: Vec::new(),
        depth: 0,
    };
    while parser.at < parser.end {
        let line = parser.at;
        let text = parser.text(line).to_owned();
        if text.starts_with('}') || text.starts_with("case ") || text == "default:" {
            return err(line, format!("`{text}` closes nothing"));
        }
        parser.item(line, &text)?;
    }
    // The final `}` runs what waits for it, then control would run off the
    // end of the function, unless the brace stands for a `void`
    // function's last `return;`.
    let (prefix, rest) = split_prefix(&joined[last]);
    parser.pieces(prefix);
    if let [Piece::Exit { block }] = rest[..] {
        parser.push(Step::Exit(block));
    }
    Ok(Program {
        steps: parser.steps,
        labels: parser.labels,
    })
}

/// Run statements; the reason the run stopped, if it did.
fn run_pieces(driver: &mut TreeDriver<'_>, pieces: &[Piece]) -> Result<Option<StopReason>, String> {
    for piece in pieces {
        let (Piece::Stmt { stmt, .. } | Piece::Head { stmt }) = piece else {
            return Err(format!("a statement step holds {piece:?}"));
        };
        if let Some(reason) = driver
            .statement(stmt)
            .map_err(|error| format!("{error:?}"))?
        {
            return Ok(Some(reason));
        }
    }
    Ok(None)
}

/// A condition's value with C's short circuit; `Err(reason)` when the run
/// stopped in a statement that runs before a test.
fn evaluate(
    driver: &mut TreeDriver<'_>,
    formula: &Formula,
    atoms: &[(Cond, Vec<Piece>)],
) -> Result<Result<Option<bool>, StopReason>, String> {
    Ok(Ok(match formula {
        Formula::True => Some(true),
        Formula::Atom(index) => {
            let (cond, pre) = &atoms[*index];
            if let Some(reason) = run_pieces(driver, pre)? {
                return Ok(Err(reason));
            }
            driver.cond(*cond).map_err(|error| format!("{error:?}"))?
        }
        Formula::Not(inner) => match evaluate(driver, inner, atoms)? {
            Ok(value) => value.map(|value| !value),
            stopped => return Ok(stopped),
        },
        Formula::And(left, right) => match evaluate(driver, left, atoms)? {
            Ok(Some(true)) => return evaluate(driver, right, atoms),
            other => return Ok(other),
        },
        Formula::Or(left, right) => match evaluate(driver, left, atoms)? {
            Ok(Some(false)) => return evaluate(driver, right, atoms),
            other => return Ok(other),
        },
    }))
}

/// Run the parsed text from the entry.
fn run(
    function: &Function,
    output: &Output,
    program: &Program,
    seed: u64,
    max_steps: usize,
) -> Result<TreeTrace, String> {
    let emitted = output.emitted.as_ref().ok_or("nothing was emitted")?;
    let mut driver = TreeDriver::new(function, &emitted.tree, &emitted.calls, seed);
    let label = |name: &str| {
        program
            .labels
            .get(name)
            .copied()
            .ok_or_else(|| format!("no label `{name}` in the text"))
    };
    let mut pc = 0;
    let mut steps = 0;
    let exit = loop {
        if steps == max_steps {
            break Exit::Stop(StopReason::StepLimit);
        }
        steps += 1;
        let Some(step) = program.steps.get(pc) else {
            return Err("control runs off the end of the text".to_owned());
        };
        pc += 1;
        match step {
            Step::Pieces(pieces) => {
                if let Some(reason) = run_pieces(&mut driver, pieces)? {
                    break Exit::Stop(reason);
                }
            }
            Step::Test {
                formula,
                atoms,
                when,
                target,
                first,
            } => {
                driver.pre_test(*first);
                let value = evaluate(&mut driver, formula, atoms)?;
                driver.pre_test(false);
                match value {
                    Err(reason) => break Exit::Stop(reason),
                    Ok(None) => break Exit::Stop(StopReason::PoisonBranch),
                    Ok(Some(value)) if value == *when => pc = *target,
                    Ok(Some(_)) => {}
                }
            }
            Step::Jump(target) => pc = *target,
            Step::Goto(name) => pc = label(name)?,
            Step::Switch {
                sel,
                table,
                default,
            } => match driver.int(*sel).map_err(|error| format!("{error:?}"))? {
                None => break Exit::Stop(StopReason::PoisonBranch),
                Some(value) => {
                    pc = table
                        .iter()
                        .find(|&&(known, _)| u128::from(known) == value)
                        .map_or(*default, |&(_, at)| at);
                }
            },
            Step::Exit(block) => match driver.exit(*block).map_err(|error| format!("{error:?}"))? {
                ExitStep::Leave(exit) => break exit,
                ExitStep::Next(next) => {
                    let landing = landing_name(function, *block, next);
                    pc = match program.labels.get(&landing) {
                        Some(&at) => at,
                        None => label(&label_name(function, next))?,
                    };
                }
            },
        }
    };
    Ok(driver.finish(exit))
}

/// The printed lines with what each runs, for reading a failed check.
pub fn dump(output: &Output) -> String {
    let (Some(emitted), Some(function)) = (output.emitted.as_ref(), output.ssa.hir()) else {
        return String::new();
    };
    let jump_tables = output
        .side
        .as_ref()
        .map_or(&[][..], |side| &side.jump_tables[..]);
    let Ok((_, recorded)) = emit_text::emit_recorded(
        &output.ir,
        function,
        &emitted.calls,
        &emitted.summary,
        output.profile,
        jump_tables,
        Budget::new(CHECK_BUDGET),
        emitted.types.as_ref(),
    ) else {
        return String::new();
    };
    let mut text = String::new();
    for (line, run) in recorded.lines.iter().zip(&recorded.runs) {
        text.push_str(&line.text);
        text.push('\n');
        for piece in run {
            text.push_str(&format!("        # {piece:?}\n"));
        }
    }
    text
}

/// Which stores save a register the text only lists: they are on no line, so
/// where they run is not part of what it says.
fn saves(events: &[Event], saved: &[String], seed: u64) -> Vec<bool> {
    let entry =
        ["rsp", "esp", "sp", "arm_r13"].map(|root| eval::initial_register(seed, root) as u64);
    let saved: Vec<u128> = saved
        .iter()
        .map(|register| eval::initial_register(seed, register))
        .collect();
    events
        .iter()
        .map(|event| {
            matches!(event, Event::Store { address, value: Some(value), .. }
                if saved.contains(value)
                    && entry.iter().any(|sp| sp.abs_diff(*address) <= MAX_FRAME))
        })
        .collect()
}

/// Drop the [`saves`] from both traces.
fn drop_saves(ir: &mut eval::IrTrace, tree: &mut eval::TreeTrace, saved: &[String], seed: u64) {
    if saved.is_empty() {
        return;
    }
    let drop = saves(&tree.events, saved, seed);
    let known = saves(&ir.events, saved, seed);
    // A signed return address is unknown to the IR: it is the store to the
    // place of a save that only the text knows.
    let mut unknown: HashMap<u64, i64> = HashMap::new();
    for (events, drop, by) in [(&tree.events, &drop, 1), (&ir.events, &known, -1)] {
        for (event, _) in events.iter().zip(drop).filter(|(_, drop)| **drop) {
            if let Event::Store { address, .. } = event {
                *unknown.entry(*address).or_default() += by;
            }
        }
    }
    let mut known = known.into_iter();
    ir.events.retain(|event| {
        if known.next().unwrap_or(false) {
            return false;
        }
        let Event::Store {
            address,
            value: None,
            ..
        } = event
        else {
            return true;
        };
        let left = unknown.get_mut(address).filter(|left| **left > 0);
        let paired = left.is_some();
        left.into_iter().for_each(|left| *left -= 1);
        !paired
    });
    for call in &mut tree.named_calls {
        *call -= drop[..*call].iter().filter(|drop| **drop).count();
    }
    let mut drop = drop.into_iter();
    tree.events.retain(|_| !drop.next().unwrap_or(false));
}

/// Check the text of one function's output against its IR on `seeds`.
pub fn check(ir: &FunctionIr, output: &Output, seeds: std::ops::Range<u64>) -> TextCheck {
    let (Some(emitted), Some(function)) = (output.emitted.as_ref(), output.ssa.hir()) else {
        return TextCheck::Skipped("the emitter did not run".to_owned());
    };
    if output.decompilation.coverage.output_limited {
        return TextCheck::Skipped("the output limit was reached".to_owned());
    }
    let jump_tables = output
        .side
        .as_ref()
        .map_or(&[][..], |side| &side.jump_tables[..]);
    let recorded = match emit_text::emit_recorded(
        &output.ir,
        function,
        &emitted.calls,
        &emitted.summary,
        output.profile,
        jump_tables,
        Budget::new(CHECK_BUDGET),
        emitted.types.as_ref(),
    ) {
        Ok((_, recorded)) => recorded,
        Err(error) => return TextCheck::Failed(format!("the reprint failed: {error:?}")),
    };
    let mut printed: Vec<&str> = output
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .collect();
    // The structures the struct-types layer defines above the function, and
    // the library types the named-objects layer defines in it.
    printed.drain(..emit_text::type_definition_lines(&printed));
    printed.drain(emit_text::library_definition_lines(&printed));
    let reprinted: Vec<&str> = recorded
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .collect();
    if printed != reprinted {
        return TextCheck::Failed("the reprint differs from the text".to_owned());
    }
    if recorded.orphans > 0 {
        return TextCheck::Skipped(format!(
            "{} hidden register saves are on no line",
            recorded.orphans
        ));
    }
    let program = match parse(&recorded) {
        Ok(program) => program,
        Err(error) => return TextCheck::Failed(format!("parse: {error}")),
    };
    let x86_32 = output
        .side
        .as_ref()
        .is_some_and(|side| side.architecture == "i386");
    let mut compared = 0;
    for seed in seeds {
        let mut expected = match eval::run_ir_with_image(ir, seed, 16, &emitted.tree.image, x86_32)
        {
            Ok(trace) => trace,
            Err(eval::Unmodeled(_)) => continue,
        };
        let mut actual = match run(function, output, &program, seed, 100_000) {
            Ok(trace) => trace,
            Err(error) if error.starts_with("Unmodeled") => continue,
            // A memory join on no line leaves its memory state unset; a run
            // that reads it cannot be checked.
            Err(error) if recorded.orphan_joins > 0 && error.starts_with("Invalid") => {
                return TextCheck::Skipped(format!(
                    "{} memory joins are on no line",
                    recorded.orphan_joins
                ));
            }
            Err(error) => return TextCheck::Failed(format!("seed {seed}: {error}")),
        };
        if eval::check_refines_tree(&expected, &actual).is_err() {
            drop_saves(&mut expected, &mut actual, &emitted.tree.hidden_saves, seed);
            if let Err(error) = eval::check_refines_tree(&expected, &actual) {
                return TextCheck::Failed(format!("seed {seed}: {error}"));
            }
        }
        compared += 1;
    }
    if compared == 0 {
        return TextCheck::Skipped("the evaluator models no seed".to_owned());
    }
    TextCheck::Passed { compared }
}

#[cfg(test)]
#[path = "structure_check_tests.rs"]
mod tests;
