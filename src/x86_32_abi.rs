//! 32-bit x86 Windows calling conventions (PE i386 graphs, IR schema 49).
//!
//! A 32-bit call passes its arguments on the stack, and under `__stdcall`,
//! `__fastcall` and `__thiscall` the callee removes them itself with
//! `ret N` ("Argument passing and naming conventions", Microsoft Learn).
//! The stack pointer after a call therefore depends on the callee, and no
//! value of it can be assumed without evidence. This module reads that
//! evidence, labels where it came from, and models a call only when it
//! fixes the bytes the callee pops:
//!
//! - the callee's own code (observed, [`I386Basis::CalleeCode`]): every
//!   `ret N` of a direct callee with its stack pointer back at the return
//!   address, followed through the callee's pushes, pops, frame pointer and
//!   its own calls, and the registers ECX and EDX it reads before writing
//!   them (`__thiscall`, `__fastcall`). [`annotate`] records it in the
//!   caller's graph as `i386 callee stack:` warnings;
//! - matching near returns after an unresolved call (inferred, PE i386
//!   sweep v187). [`infer_return_pops`] checks a possible stack balance.
//!   A call relying on that balance keeps the decompilation partial;
//! - an `@N` decoration of an import name (observed, [`I386Basis::Decoration`]);
//! - the declared prototype of an import (`WINAPI` is `__stdcall`; inferred
//!   from the prototype database, [`I386Basis::ImportPrototype`]);
//! - the caller removing the bytes it passed right after the call
//!   (`add esp, N`, `pop ecx`; inferred `__cdecl`, [`I386Basis::CallerCleanup`]).
//!
//! The same register evidence fixes a function's own interface: a function
//! whose entry reads ECX or EDX before writing them is `__thiscall` or
//! `__fastcall` (see [`own_convention`]), so its parameter list names those
//! registers and not only the stack words its returns pop. A body that
//! reads another register at entry, which no 32-bit convention passes,
//! keeps the convention its returns show; a read of the frame pointer EBP
//! is no such register, because a prologue helper may set it.
//!
//! Where none applies, or the evidence disagrees, the call keeps its opaque
//! effect with a reason saying which. A modeled call is `Effect::AbiCall`
//! under [`CallConvention::I386`], followed, when the callee pops bytes, by
//! the write `esp = esp + N` (see `callee_effects::kept_call`). The caller's
//! stack depth is then followed over its graph with the modeled calls: a
//! return whose stack pointer is not the one at entry, or a join whose paths
//! disagree about it, puts every call of the function back.
//!
//! [`annotate`] also attributes calls and jumps through import address
//! table slots (`call [__imp__X]`, and `call esi` after `mov esi,
//! [__imp__X]` on every path), as the x86-64 graph annotation does for
//! RIP-relative slots.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, MemorySize,
    Mnemonic, OpAccess, OpKind, Register,
};
use serde::{Deserialize, Serialize};

use crate::analysis::{AnalysisProfile, FunctionGraph, InstructionRecord, Limits};
use crate::image::Image;
use crate::ir::{
    BinaryOp, CallConvention, ControlTarget, Effect, IrBlock, LiftStatus, Location, RegisterSlice,
    Value,
};
use crate::pe_import_calls::{PeImportTransfer, PeImportUse};
use crate::pe_metadata::PeImportTarget;

/// Prefix of the graph warning that lists, per direct callee, what its
/// code shows about its stack and register interface.
pub const CALLEE_STACK_WARNING_PREFIX: &str = "i386 callee stack: ";

/// The convention of one modeled call.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum I386Kind {
    /// Arguments on the stack, removed by the caller.
    Cdecl,
    /// Arguments on the stack, removed by the callee.
    Stdcall,
    /// The first two arguments in ECX and EDX, the rest on the stack,
    /// removed by the callee.
    Fastcall,
    /// `this` in ECX, the arguments on the stack, removed by the callee.
    Thiscall,
    /// The MSVC stack probe (`_alloca_probe`, `__chkstk`): it moves the
    /// stack pointer down by EAX bytes and returns.
    StackProbe,
    /// Delphi register convention, one register argument: EAX, the rest
    /// on the stack, removed by the callee.
    Register1,
    /// Delphi register convention, two register arguments: EAX and EDX.
    Register2,
    /// Delphi register convention, three register arguments: EAX, EDX
    /// and ECX.
    Register3,
    /// A call on a Delphi image whose convention is not known: the callee
    /// keeps what every convention here keeps and removes the words pushed
    /// for it. Which registers it takes is not known.
    Unresolved,
}

impl I386Kind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cdecl => "i386_cdecl",
            Self::Stdcall => "i386_stdcall",
            Self::Fastcall => "i386_fastcall",
            Self::Thiscall => "i386_thiscall",
            Self::StackProbe => "i386_stack_probe",
            Self::Register1 => "i386_register1",
            Self::Register2 => "i386_register2",
            Self::Register3 => "i386_register3",
            Self::Unresolved => "i386_unresolved",
        }
    }

    /// The registers a call reads: the stack pointer and the register
    /// arguments.
    pub const fn input_registers(self) -> &'static [&'static str] {
        match self {
            Self::Cdecl | Self::Stdcall => &["esp"],
            Self::Fastcall => &["esp", "ecx", "edx"],
            Self::Thiscall => &["esp", "ecx"],
            Self::StackProbe => &["esp", "eax"],
            Self::Register1 => &["esp", "eax"],
            Self::Register2 => &["esp", "eax", "edx"],
            Self::Register3 | Self::Unresolved => &["esp", "eax", "edx", "ecx"],
        }
    }

    /// Integer argument registers in parameter order.
    pub const fn argument_registers(self) -> &'static [&'static str] {
        match self {
            Self::Cdecl | Self::Stdcall | Self::StackProbe | Self::Unresolved => &[],
            Self::Fastcall => &["ecx", "edx"],
            Self::Thiscall => &["ecx"],
            Self::Register1 => &["eax"],
            Self::Register2 => &["eax", "edx"],
            Self::Register3 => &["eax", "edx", "ecx"],
        }
    }
}

/// What fixed the convention of a call.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum I386Basis {
    /// The callee's returns, read from its code (observed).
    CalleeCode,
    /// The return immediate is observed. The position of the return
    /// address after an inner call is inferred.
    CalleeReturns,
    /// The `@N` of the import's decorated name (observed).
    Decoration,
    /// The import's declared prototype (inferred from the database).
    ImportPrototype,
    /// The caller removes the pushed arguments right after the call
    /// (inferred `__cdecl`).
    CallerCleanup,
    /// The function's own returns (its own interface).
    OwnReturns,
    /// The registers the function's own entry reads (its own interface):
    /// ECX for `__thiscall`, ECX and EDX for `__fastcall`.
    OwnEntry,
    /// The Control Flow Guard check slot the load configuration declares
    /// (observed): `__guard_check_icall_fptr`, called with the target in
    /// ECX and removing nothing.
    GuardCheck,
    /// The words pushed for the call, on a Delphi image: assumed to be what
    /// the callee removes, because nothing else says it. For a call through a
    /// pointer also the registers written for it ([`prepared_registers`]).
    PendingPushes,
    /// The code of every method a virtual or dynamic call of a Delphi image
    /// may reach, from the class its object is found to have
    /// (`crate::delphi_classes`). The class is inferred.
    ClassMethods,
    /// The type of the event (an event field's handler, `crate::delphi_classes`),
    /// from the class its object is found to have.
    EventType,
    /// The type of every event at the offset, when no class of the object is
    /// known: they must agree.
    EventTypes,
    /// The declaration of the DirectX interface the object has.
    Interface,
    /// The code of every method with the number, of any class
    /// (`call` by number with no known object, `@CallDynaInst`).
    NumberedMethods,
    /// The code of the method at the slot of every object type whose table
    /// pointer is the one the call loads (`mov r,[eax+P]; call [r+slot]`).
    ObjectMethods,
}

impl I386Basis {
    pub const fn name(self) -> &'static str {
        match self {
            Self::CalleeCode => "callee ret",
            Self::CalleeReturns => "callee ret, depth unproven",
            Self::Decoration => "decorated name",
            Self::ImportPrototype => "import prototype",
            Self::PendingPushes => "set up before the call",
            Self::CallerCleanup => "caller cleanup",
            Self::OwnReturns => "own returns",
            Self::OwnEntry => "own entry registers",
            Self::GuardCheck => "load config guard check",
            Self::ClassMethods => "methods of the object's class",
            Self::EventType => "type of the event of the object's class",
            Self::EventTypes => "type of every event at the offset",
            Self::Interface => "the interface's declaration",
            Self::NumberedMethods => "every method with the number",
            Self::ObjectMethods => "every object type whose table is there",
        }
    }
}

/// A modeled 32-bit call.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct I386Call {
    pub kind: I386Kind,
    /// Bytes of arguments the callee removes when it returns (`ret N`).
    pub callee_pops: u16,
    /// Stack argument words the call passes, when the evidence fixes them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_words: Option<u8>,
    pub basis: I386Basis,
    /// ECX and EDX (bits 1 and 2) when the callee's code hands them back as
    /// they were: Delphi's constructor helper does.
    /// EBX, ESI and EDI (bits 3, 6 and 7) when it does not.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub keeps: u8,
    /// EAX, ECX and EDX (bits 0 to 2) of which the callee's code reads at
    /// most the low 8 bits, and (bits 4 to 6) at most the low 16: a Delphi
    /// Byte, Boolean or Word argument. The caller leaves the rest of the
    /// register as it happens to be.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub narrow: u8,
    /// How many x87 stack registers the callee takes from the caller and how
    /// many it leaves there, when its code proves both. `None` proves
    /// nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x87: Option<(u8, u8)>,
    /// How many x87 stack registers of the caller lie below those
    /// (`decompile::x87_values` sets it).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub x87_base: u8,
    /// Stack argument dwords the callee reads only as x87 loads of a
    /// single float (bit 0 is the first stack argument). Zero unless the
    /// callee is a Delphi routine.
    #[serde(default, skip_serializing_if = "is_zero_mask")]
    pub floats: u64,
}

fn is_zero(value: &u8) -> bool {
    *value == 0
}

fn is_zero_mask(value: &u64) -> bool {
    *value == 0
}

impl I386Call {
    /// The x87 slots the call passes values in, the deepest first.
    pub(crate) fn x87_arguments(self) -> &'static [&'static str] {
        let (takes, _) = self.x87.unwrap_or((0, 0));
        self.x87_slots(takes)
    }

    /// The x87 slot that holds the call's result, when it returns a
    /// floating-point number.
    pub(crate) fn x87_result(self) -> Option<&'static str> {
        let (_, gives) = self.x87.unwrap_or((0, 0));
        self.x87_slots(gives).last().copied()
    }

    fn x87_slots(self, count: u8) -> &'static [&'static str] {
        let base = usize::from(self.x87_base);
        crate::ir::X87_SLOTS
            .get(base..base + usize::from(count))
            .unwrap_or(&[])
    }

    /// Whether the call leaves an x87 slot as it was: those below the values
    /// it takes and leaves.
    pub(crate) fn keeps_x87_slot(self, slot: u8) -> bool {
        self.x87.is_none() || slot < self.x87_base
    }

    /// The bits of a register argument the callee reads, when it reads only
    /// the low ones.
    pub(crate) fn narrow_bits(self, root: &str) -> Option<u16> {
        let bit = match root {
            "eax" => 1,
            "ecx" => 2,
            "edx" => 4,
            _ => return None,
        };
        if self.narrow & bit != 0 {
            Some(8)
        } else if self.narrow & (bit << 4) != 0 {
            Some(16)
        } else {
            None
        }
    }

    /// Whether the callee leaves another value in a register every
    /// convention keeps: hand-written code may.
    pub(crate) fn spoils_register(self, root: &str) -> bool {
        REGISTERS
            .iter()
            .position(|(_, name)| *name == root)
            .is_some_and(|index| self.keeps & SPOILED & (1 << index) != 0)
    }

    /// Whether the callee hands back this register, which its convention
    /// does not promise.
    pub(crate) fn keeps_register(self, root: &str) -> bool {
        match root {
            "ecx" => self.keeps & 2 != 0,
            "edx" => self.keeps & 4 != 0,
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Evidence about a callee
// ---------------------------------------------------------------------------

/// What a callee's code shows about its interface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CalleeStack {
    /// The `N` of every return, when all agree and each finds the stack
    /// pointer at the return address; otherwise why not.
    pub pops: Result<u16, String>,
    /// A conditional cleanup when `pops` is still `depth-unknown`.
    /// Keep it separate so a nested walk cannot use it as a proven depth
    /// for stack reads, frame restoration or a tail transfer.
    pub inferred_pops: Option<u16>,
    /// v188 can use independently witnessed caller cleanup for a
    /// conditional plain return. Older graph pins lack this word.
    caller_cleanup_first: bool,
    /// A nested walk saw a nonreturning import (possibly via a thunk).
    /// Only used to veto inference in enclosing walks, never serialized.
    noreturn_import: bool,
    /// ECX or EDX read before the callee writes it.
    pub ecx: bool,
    pub edx: bool,
    /// A register outside the conventions' inputs read before it is
    /// written (EAX, EBX, ESI, EDI, EBP), other than to save it. The first
    /// such register, named in the call-site messages; [`Self::others`] has
    /// the whole set.
    pub other: Option<&'static str>,
    /// Every register outside the conventions' inputs read before it is
    /// written, by [`REGISTERS`] bit. The walk fills it; the warning text
    /// names only [`Self::other`], so [`Self::parse`] leaves it empty.
    pub others: u8,
    /// Bytes of stack arguments the callee reads above its return address.
    pub stack_read: u16,
    /// The address of an argument slot is used as a value: the callee may
    /// read any number of arguments (a variadic callee, a `va_list`).
    pub escapes: bool,
    /// The callee is the MSVC stack probe.
    pub probe: bool,
    /// EAX read before the callee writes it. Only shown and parsed for a
    /// Delphi callee ([`Self::delphi`]), where EAX is the first argument.
    pub eax: bool,
    /// The callee is a Delphi register-convention routine (the PE32 image
    /// is a Delphi binary and the callee's code takes its arguments in
    /// registers).
    pub delphi: bool,
    /// EAX, ECX and EDX (by [`REGISTERS`] bit) that hold their entry value at
    /// every return of a Delphi routine: the run-time library's constructor
    /// helper saves the arguments of the constructor calling it.
    kept: u8,
    /// Which bytes of the entry values of EAX, ECX and EDX are read, by
    /// [`byte_mask`]. Only shown and parsed for a Delphi callee; a register
    /// that is taken without a known byte is read whole.
    bytes: [u8; 3],
    /// EAX, ECX and EDX whose entry value a Delphi routine only pushes, and
    /// then uses ([`State::used`]). Not kept past [`summarize_uncached`].
    pushed: u8,
    /// A Delphi routine that removes as many stack words as EDX says
    /// ([`pops_counted_words`]).
    counted: bool,
    /// As [`I386Call::x87`], of a Delphi routine.
    pub(crate) x87: Option<(u8, u8)>,
    /// As [`I386Call::floats`], of a Delphi routine.
    pub(crate) floats: u64,
    /// Scratch while the body is walked: stack dwords read only as x87
    /// single-float operands, and dwords used in any other way.
    float_seen: u64,
    float_other: u64,
    /// Some direct caller reads what the function, a Delphi one, leaves in
    /// EAX: only in the line for the function itself.
    pub(crate) result_read: bool,
    /// The address is a pointer routines are called through, and this many
    /// stack words are pushed for most of its calls ([`pointer_words`]).
    through: Option<u8>,
    /// The address is a method call of the function, and the methods it may
    /// reach are summarised under this one ([`method_calls`]).
    method: Option<u64>,
    /// The code of a callee that is one block without branches or calls
    /// ending in its return (observed bytes): a call to it can be composed
    /// exactly (`inline::compose`) when no convention describes it.
    pub straight: Option<Vec<u8>>,
    /// The address is the load configuration's guard check slot (the
    /// entry is a slot, not a callee).
    pub guard: bool,
}

impl Default for CalleeStack {
    fn default() -> Self {
        Self {
            pops: Err("not analyzed".to_owned()),
            inferred_pops: None,
            caller_cleanup_first: false,
            noreturn_import: false,
            ecx: false,
            edx: false,
            other: None,
            others: 0,
            stack_read: 0,
            escapes: false,
            probe: false,
            eax: false,
            delphi: false,
            kept: 0,
            bytes: [0; 3],
            pushed: 0,
            counted: false,
            x87: None,
            floats: 0,
            result_read: false,
            through: None,
            method: None,
            float_seen: 0,
            float_other: 0,
            straight: None,
            guard: false,
        }
    }
}

#[path = "x86_32_inline.rs"]
mod inline;

/// Distinct callees summarized per function.
const MAX_SUMMARIZED_CALLEES: usize = 128;
/// Methods one method call may reach that are looked at.
const MAX_METHODS: usize = 256;
/// Numbers of the code section recorded per function.
const MAX_NUMBERS: usize = 256;
/// The warnings that list them, by address ([`code_numbers`]).
pub(crate) const CODE_NUMBER_WARNING_PREFIX: &str =
    "floating-point constants in the code section: ";
/// Levels of nested direct callees a summary follows.
const NESTED_DEPTH: u32 = 2;
/// Bounds of one callee's traversal.
const SUMMARY_LIMITS: Limits = Limits {
    max_instructions: 4096,
    max_blocks: 512,
};
/// Summaries one thread keeps per image.
const MAX_CACHED: usize = 1 << 16;
/// Bytes of code the calls are looked for in; a larger image has none.
const MAX_CALL_SITE_BYTES: u64 = 64 << 20;
/// Calls of one function whose following code is read.
const MAX_CALL_SITES: usize = 256;
/// Instructions read after one call, on all paths together.
const MAX_RESULT_STEPS: usize = 48;
/// Most stack argument words a call is shown with.
const MAX_STACK_WORDS: u16 = 64;

/// The callee summaries one thread keeps for the image it is analysing.
///
/// `image` is that image's [`Image::pe32_evidence_id`], which no other
/// binary has: a thread that goes on to another binary starts over, also
/// when the two have the same layout and entry bytes.
#[derive(Default)]
struct SummaryCache {
    image: u64,
    summaries: HashMap<(u64, u32, AnalysisProfile), CalleeStack>,
    noreturn_slots: HashMap<u64, bool>,
    /// Where the direct calls of each address return to ([`call_sites`]).
    call_sites: Option<HashMap<u64, Vec<u64>>>,
    /// The stack words calls through each pointer take ([`pointer_words`]).
    pointer_words: Option<HashMap<u64, u8>>,
}

thread_local! {
    static CACHE: RefCell<SummaryCache> = RefCell::new(SummaryCache::default());
}

use crate::pe_metadata::PeImportIndex;

/// The import slots of a PE32 image, read once per image
/// ([`Image::pe32_import_index`]).
pub(crate) fn pe32_imports(image: &Image) -> Option<&PeImportIndex> {
    image.pe32_import_index().map(|index| &**index)
}

impl CalleeStack {
    pub(crate) fn words(&self) -> Vec<String> {
        let mut words = Vec::new();
        if self.probe {
            words.push("probe".to_owned());
            return words;
        }
        if self.guard {
            words.push("guard".to_owned());
            return words;
        }
        if let Some(count) = self.through {
            words.push(format!("through={count}"));
            return words;
        }
        if let Some(method) = self.method {
            words.push(format!("method={method:x}"));
            return words;
        }
        match &self.pops {
            Ok(pops) => words.push(format!("ret={pops}")),
            Err(reason) => words.push(format!("unknown={reason}")),
        }
        if let Some(bytes) = self.inferred_pops {
            words.push(format!("unproven={bytes}"));
            if self.caller_cleanup_first {
                words.push("caller-cleanup-first".to_owned());
            }
        }
        if self.ecx {
            words.push("ecx".to_owned());
        }
        if self.edx {
            words.push("edx".to_owned());
        }
        if self.delphi {
            words.push("delphi".to_owned());
            if self.eax {
                words.push("eax".to_owned());
            }
            if self.counted {
                words.push("counted".to_owned());
            }
            if self.result_read {
                words.push("result".to_owned());
            }
            if self.kept != 0 {
                words.push(format!("keeps={}", self.kept));
            }
            if self.narrow() != 0 {
                words.push(format!("low={}", self.narrow()));
            }
            if let Some((takes, gives)) = self.x87 {
                words.push(format!("x87={takes}/{gives}"));
            }
            if self.floats != 0 {
                words.push(format!("float={:x}", self.floats));
            }
        }
        if let Some(other) = self.other {
            words.push(format!("in={other}"));
        }
        if self.stack_read > 0 {
            words.push(format!("args={}", self.stack_read));
        }
        if self.escapes {
            words.push("escapes".to_owned());
        }
        if let Some(code) = &self.straight {
            words.push(format!(
                "code={}",
                code.iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            ));
        }
        words
    }

    fn parse(words: &[String]) -> Option<Self> {
        let mut summary = Self::default();
        for word in words {
            match word.as_str() {
                "probe" => summary.probe = true,
                "guard" => summary.guard = true,
                "ecx" => summary.ecx = true,
                "edx" => summary.edx = true,
                "delphi" => summary.delphi = true,
                "counted" => summary.counted = true,
                "result" => summary.result_read = true,
                "eax" => summary.eax = true,
                "escapes" => summary.escapes = true,
                "caller-cleanup-first" => summary.caller_cleanup_first = true,
                word => {
                    if let Some(pops) = word.strip_prefix("ret=") {
                        summary.pops = Ok(pops.parse().ok()?);
                    } else if let Some(reason) = word.strip_prefix("unknown=") {
                        summary.pops = Err(reason.to_owned());
                    } else if let Some(bytes) = word.strip_prefix("unproven=") {
                        let bytes = bytes.parse::<u16>().ok()?;
                        if bytes % 4 != 0 || bytes > MAX_STACK_WORDS * 4 {
                            return None;
                        }
                        summary.inferred_pops = Some(bytes);
                    } else if let Some(registers) = word.strip_prefix("keeps=") {
                        summary.kept = registers.parse::<u8>().ok()? & (VOLATILE | SPOILED);
                    } else if let Some(registers) = word.strip_prefix("low=") {
                        let narrow = registers.parse::<u8>().ok()?;
                        for (index, bytes) in summary.bytes.iter_mut().enumerate() {
                            if narrow & (1 << index) != 0 {
                                *bytes = 0b0001;
                            } else if narrow & (0x10 << index) != 0 {
                                *bytes = 0b0011;
                            }
                        }
                    } else if let Some(stack) = word.strip_prefix("x87=") {
                        let (takes, gives) = stack.split_once('/')?;
                        let count = |text: &str| text.parse::<u8>().ok().filter(|&n| n <= 8);
                        summary.x87 = Some((count(takes)?, count(gives)?));
                    } else if let Some(hex) = word.strip_prefix("float=") {
                        summary.floats = u64::from_str_radix(hex, 16).ok()?;
                    } else if let Some(count) = word.strip_prefix("through=") {
                        let count = count.parse::<u8>().ok()?;
                        if u16::from(count) > MAX_STACK_WORDS {
                            return None;
                        }
                        summary.through = Some(count);
                    } else if let Some(hex) = word.strip_prefix("method=") {
                        summary.method = Some(u64::from_str_radix(hex, 16).ok()?);
                    } else if let Some(register) = word.strip_prefix("in=") {
                        summary.other = Some(register_name(register)?);
                    } else if let Some(bytes) = word.strip_prefix("args=") {
                        summary.stack_read = bytes.parse().ok()?;
                    } else if let Some(hex) = word.strip_prefix("code=") {
                        let code = crate::ir::decode_hex(hex)?;
                        if code.is_empty() || code.len() > inline::MAX_HELPER_BYTES {
                            return None;
                        }
                        summary.straight = Some(code);
                    } else {
                        return None;
                    }
                }
            }
        }
        if summary.caller_cleanup_first && summary.inferred_pops != Some(0) {
            return None;
        }
        if summary.inferred_pops.is_some()
            && !matches!(&summary.pops, Err(reason) if reason == "depth-unknown")
        {
            return None;
        }
        if summary.eax && !summary.delphi {
            return None;
        }
        if summary.floats != 0 && !summary.delphi {
            return None;
        }
        Some(summary)
    }
}

impl CalleeStack {
    /// The registers of which only low bits are read, as [`I386Call::narrow`]
    /// has them.
    fn narrow(&self) -> u8 {
        let mut narrow = 0;
        for (index, taken) in [self.eax, self.ecx, self.edx].into_iter().enumerate() {
            match self.bytes[index] {
                0b0001 if taken => narrow |= 1 << index,
                0b0010 | 0b0011 if taken => narrow |= 0x10 << index,
                _ => {}
            }
        }
        narrow
    }

    /// The bytes read of a register this callee takes.
    fn bytes_read(&self, index: usize) -> u8 {
        match self.bytes[index] {
            0 => 0b1111,
            bytes => bytes,
        }
    }
}

fn register_name(name: &str) -> Option<&'static str> {
    REGISTERS
        .iter()
        .map(|(_, name)| *name)
        .find(|known| *known == name)
}

/// The general registers, in the order of [`State::entry`]'s bits.
const REGISTERS: [(Register, &str); 8] = [
    (Register::EAX, "eax"),
    (Register::ECX, "ecx"),
    (Register::EDX, "edx"),
    (Register::EBX, "ebx"),
    (Register::ESP, "esp"),
    (Register::EBP, "ebp"),
    (Register::ESI, "esi"),
    (Register::EDI, "edi"),
];
const ESP: usize = 4;
const EBP: usize = 5;
/// EAX, ECX and EDX: what a call under every convention may change.
const VOLATILE: u8 = 0b111;

fn is_high_byte(register: Register) -> bool {
    matches!(
        register,
        Register::AH | Register::CH | Register::DH | Register::BH
    )
}

/// The bytes of a register root an 8-, 16- or 32-bit access covers: bit 0
/// is the low byte, bit 1 the high byte (AH, CH, DH, BH).
fn byte_mask(register: Register) -> u8 {
    if is_high_byte(register) {
        return 0b0010;
    }
    match register.size() {
        1 => 0b0001,
        2 => 0b0011,
        _ => 0b1111,
    }
}

fn index_of(register: Register) -> Option<usize> {
    if register == Register::None || !register.is_gpr() {
        return None;
    }
    let full = register.full_register32();
    REGISTERS.iter().position(|(known, _)| *known == full)
}

// ---------------------------------------------------------------------------
// Graph annotation (analysis)
// ---------------------------------------------------------------------------

/// Attribute the import slots of a PE i386 graph's calls and jumps, and
/// record what the code of each direct callee shows about its interface.
/// The warnings are evidence, not gaps: they mark nothing partial.
pub(crate) fn annotate(image: &Image, graph: &mut FunctionGraph, profile: AnalysisProfile) {
    if graph.format != "pe" || graph.architecture != "i386" {
        return;
    }
    if let Some(imports) = pe32_imports(image) {
        attribute_import_slots(graph, imports);
    }
    let guard = image.pe32_guard_check_slot();
    let mut targets = BTreeSet::new();
    let mut guarded = false;
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        let Some(instruction) = decode(record) else {
            continue;
        };
        if record.flow == "call" && instruction.op0_kind() == OpKind::NearBranch32 {
            let target = instruction.near_branch_target();
            if target != instruction.next_ip() && image.is_executable_address(target) {
                targets.insert(target);
            }
        }
        if record.flow == "indirect_call" && guard.is_some() && absolute_slot(&instruction) == guard
        {
            guarded = true;
        }
    }
    let delphi = image.pe32_delphi();
    if targets.is_empty() && !guarded && !delphi {
        return;
    }
    let mut summaries: BTreeMap<u64, Vec<String>> = targets
        .into_iter()
        .take(MAX_SUMMARIZED_CALLEES)
        .map(|target| {
            (
                target,
                summarize(image, target, NESTED_DEPTH, profile).words(),
            )
        })
        .collect();
    if let Some(slot) = guard.filter(|_| guarded) {
        summaries.insert(
            slot,
            CalleeStack {
                guard: true,
                ..CalleeStack::default()
            }
            .words(),
        );
    }
    if delphi {
        // Address 0 is no callee: its line marks the image as a Delphi one
        // and says which registers this function itself takes, found as a
        // caller finds them ([`delphi_registers`] reads it back).
        let own = summarize(image, graph.entry, NESTED_DEPTH, profile);
        let mut words = vec!["delphi".to_owned()];
        for (taken, name) in [(own.ecx, "ecx"), (own.edx, "edx"), (own.eax, "eax")] {
            if taken {
                words.push(name.to_owned());
            }
        }
        if let Some((takes, gives)) = own.x87.filter(|&x87| x87 != (0, 0)) {
            words.push(format!("x87={takes}/{gives}"));
        }
        if own.floats != 0 {
            words.push(format!("float={:x}", own.floats));
        }
        if result_is_read(image, graph.entry, profile) {
            words.push("result".to_owned());
        }
        summaries.insert(DELPHI_MARKER, words);
        let pointers: BTreeSet<u64> = graph
            .blocks
            .iter()
            .flat_map(|block| (0..block.instructions.len()).map(move |index| (block, index)))
            .filter(|(block, index)| block.instructions[*index].flow == "indirect_call")
            .filter_map(|(block, index)| match goes_through(block, index) {
                Through::Pointer(address) => Some(address),
                _ => None,
            })
            .collect();
        for (pointer, count) in taken_through(image, pointers) {
            summaries.entry(pointer).or_insert_with(|| {
                CalleeStack {
                    through: Some(count),
                    ..CalleeStack::default()
                }
                .words()
            });
        }
        summaries.extend(method_calls(image, graph, profile));
        for warning in
            crate::callee_effects::warnings(CODE_NUMBER_WARNING_PREFIX, &code_numbers(image, graph))
        {
            if !graph.warnings.contains(&warning) {
                graph.warnings.push(warning);
            }
        }
    }
    for warning in crate::callee_effects::warnings(CALLEE_STACK_WARNING_PREFIX, &summaries) {
        if !graph.warnings.contains(&warning) {
            graph.warnings.push(warning);
        }
    }
}

/// The address under which [`annotate`] records the function's own registers
/// on a Delphi image. No code is mapped there.
const DELPHI_MARKER: u64 = 0;

/// How many register arguments (EAX, EDX, ECX in that order) the function of
/// this graph takes, when it comes from a Delphi image.
pub(crate) fn delphi_registers(graph: &FunctionGraph) -> Option<u8> {
    if graph.architecture != "i386" {
        return None;
    }
    let own = callee_summaries(graph).remove(&DELPHI_MARKER)?;
    own.delphi.then_some(match (own.ecx, own.edx, own.eax) {
        (true, _, _) => 3,
        (_, true, _) => 2,
        (_, _, true) => 1,
        _ => 0,
    })
}

/// The x87 registers the function of this graph takes and leaves, when its
/// code proves them and there are any.
pub(crate) fn delphi_x87(graph: &FunctionGraph) -> Option<(u8, u8)> {
    if graph.architecture != "i386" {
        return None;
    }
    callee_summaries(graph).remove(&DELPHI_MARKER)?.x87
}

/// The stack argument dwords the function of this graph reads only as x87
/// single floats (bit 0 is the first), when its code proves it and there are
/// any.
pub(crate) fn delphi_floats(graph: &FunctionGraph) -> u64 {
    if graph.architecture != "i386" {
        return 0;
    }
    callee_summaries(graph)
        .remove(&DELPHI_MARKER)
        .map_or(0, |own| own.floats)
}

/// Whether some direct caller of the function of this graph, one of a Delphi
/// image, reads what it leaves in EAX.
pub(crate) fn delphi_result_read(graph: &FunctionGraph) -> bool {
    graph.architecture == "i386"
        && callee_summaries(graph)
            .remove(&DELPHI_MARKER)
            .is_some_and(|own| own.result_read)
}

/// The classes of a Delphi image and the objects its method calls go to.
pub(crate) fn read_delphi_classes(image: &Image) -> crate::delphi_classes::Model {
    let called: Vec<u64> = call_sites(image).into_keys().collect();
    crate::delphi_classes::Model::build(image, code_bytes(image), &called, &|entry| {
        summarize(image, entry, NESTED_DEPTH, AnalysisProfile::Current).kept & VOLATILE
    })
}

/// The lines for the method calls of a Delphi function whose object has a
/// known class: one per call that names the methods it may reach, and one
/// for those methods together.
fn method_calls(
    image: &Image,
    graph: &FunctionGraph,
    profile: AnalysisProfile,
) -> BTreeMap<u64, Vec<String>> {
    let mut lines = BTreeMap::new();
    let Some(model) = image.delphi_classes() else {
        return lines;
    };
    // The keys whose summary was tried, found or not.
    let mut tried = HashSet::new();
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        if !matches!(record.flow.as_str(), "call" | "indirect_call") {
            continue;
        }
        // Outside the 32-bit addresses, so that it is no callee's.
        let Some((key, target)) = method_target(model, record.address) else {
            continue;
        };
        if tried.insert(key) {
            let summary = match target {
                MethodTarget::Site(site) => {
                    let methods: Vec<CalleeStack> = model
                        .classes
                        .implementations(site)
                        .into_iter()
                        .take(MAX_METHODS)
                        .map(|method| summarize(image, u64::from(method), NESTED_DEPTH, profile))
                        .collect();
                    methods_together(&methods)
                }
                MethodTarget::Fixed(fixed) => Some(fixed_summary(fixed)),
                MethodTarget::Numbered(number) => {
                    together_known(image, model.classes.numbered(number), profile)
                }
                MethodTarget::Object(pointer, slot) => {
                    together_known(image, model.classes.object_methods(pointer, slot), profile)
                }
            };
            if let Some(together) = summary {
                lines.insert(key, together.words());
            }
        }
        if !lines.contains_key(&key) {
            continue;
        }
        lines.insert(
            record.address,
            CalleeStack {
                method: Some(key),
                ..CalleeStack::default()
            }
            .words(),
        );
    }
    lines
}

/// The summary of the methods together, when there are some, not too many,
/// and all of them are known as [`methods_together`] needs them.
fn together_known(
    image: &Image,
    found: BTreeSet<u32>,
    profile: AnalysisProfile,
) -> Option<CalleeStack> {
    let methods: Vec<CalleeStack> = found
        .into_iter()
        .take(MAX_METHODS + 1)
        .map(|method| summarize(image, u64::from(method), NESTED_DEPTH, profile))
        .collect();
    let unknown = methods.is_empty()
        || methods.len() > MAX_METHODS
        || methods.iter().any(|method| {
            method.other.is_some() || (method.pops.is_err() && method.inferred_pops.is_none())
        });
    if unknown {
        None
    } else {
        methods_together(&methods)
    }
}

/// The object a call of a Delphi image goes to, as [`method_calls`] reads it.
enum MethodTarget {
    /// A method of the class the object is found to have.
    Site(crate::delphi_classes::Site),
    /// An event handler called with the words of [`crate::delphi_classes::Fixed`].
    Fixed(crate::delphi_classes::Fixed),
    /// A method by its number, of any class.
    Numbered(u16),
    /// A method at a slot of the object types with a table pointer.
    Object(u32, u32),
}

/// The key of a call's methods and what they are, for a call at `address`.
fn method_target(
    model: &crate::delphi_classes::Model,
    address: u64,
) -> Option<(u64, MethodTarget)> {
    if let Some(&site) = model.sites.get(&address) {
        return Some((site.key(), MethodTarget::Site(site)));
    }
    if let Some(&fixed) = model.fixed.get(&address) {
        let key = 4u64 << 48
            | u64::from(fixed.stdcall) << 9
            | u64::from(fixed.known_class) << 8
            | u64::from(fixed.words);
        return Some((key, MethodTarget::Fixed(fixed)));
    }
    if let Some(&number) = model.by_number_only.get(&address) {
        return Some((
            crate::delphi_classes::numbered_key(number),
            MethodTarget::Numbered(number),
        ));
    }
    let &(pointer, slot) = model.by_table.get(&address)?;
    // Both below 1 << 24, or the key would not tell them apart.
    if pointer >= 1 << 24 || slot >= 1 << 24 {
        return None;
    }
    let key = 5u64 << 48 | u64::from(pointer) << 24 | u64::from(slot);
    Some((key, MethodTarget::Object(pointer, slot)))
}

/// What a call of a fixed method returns and removes. An event handler with
/// `words` words (Self and one per parameter) returns the words in EAX, EDX
/// and ECX, and removes those beyond the third from the stack. A stdcall
/// method (a DirectX interface's, `Fixed::stdcall`) takes all its words on
/// the stack and pops them; it is not Delphi and has no register results.
fn fixed_summary(fixed: crate::delphi_classes::Fixed) -> CalleeStack {
    let words = fixed.words;
    if fixed.stdcall {
        let bytes = 4 * u16::from(words);
        return CalleeStack {
            pops: Ok(bytes),
            stack_read: bytes,
            ..CalleeStack::default()
        };
    }
    let stack = if words > 3 {
        4 * u16::from(words - 3)
    } else {
        0
    };
    CalleeStack {
        pops: Ok(stack),
        stack_read: stack,
        delphi: true,
        eax: words >= 1,
        edx: words >= 2,
        ecx: words >= 3,
        ..CalleeStack::default()
    }
}

/// What a caller may count on for a call that reaches one of these methods.
/// They were declared alike: a register or stack word one of them reads is an
/// argument of all, and all remove the same words. `None` when the returns
/// of none are understood, or two disagree.
fn methods_together(methods: &[CalleeStack]) -> Option<CalleeStack> {
    // A body that seems to read another register at its entry is not
    // understood.
    let methods: Vec<&CalleeStack> = methods
        .iter()
        .filter(|method| method.other.is_none())
        .collect();
    // The `N` of a return is observed also where the depth at it is not
    // proven, as for a direct call.
    let mut pops = methods
        .iter()
        .filter_map(|method| method.pops.clone().ok().or(method.inferred_pops));
    let removed = pops.next()?;
    if pops.any(|other| other != removed) {
        return None;
    }
    let mut together = CalleeStack {
        pops: Ok(removed),
        delphi: true,
        ..CalleeStack::default()
    };
    for method in &methods {
        for (index, taken) in [method.eax, method.ecx, method.edx].into_iter().enumerate() {
            if taken {
                together.bytes[index] |= method.bytes_read(index);
            }
        }
        together.eax |= method.eax;
        together.ecx |= method.ecx;
        together.edx |= method.edx;
        together.kept |= method.kept & SPOILED;
        // More than it removes is no argument: one body reads too far.
        together.stack_read = together.stack_read.max(method.stack_read.min(removed));
        together.floats |= method.floats;
    }
    let mut x87 = methods.iter().filter_map(|method| method.x87);
    together.x87 = x87.next();
    if x87.any(|other| Some(other) != together.x87) {
        return None;
    }
    Some(together)
}

/// Where the direct calls (`call rel32`) of each address in the image's code
/// return to. Bytes that only look like a call add a site to look at.
fn call_sites(image: &Image) -> HashMap<u64, Vec<u64>> {
    let code = code_bytes(image);
    let inside = |address: u64| {
        code.iter()
            .any(|(start, bytes)| address >= *start && address - start < bytes.len() as u64)
    };
    let mut sites: HashMap<u64, Vec<u64>> = HashMap::new();
    for (start, bytes) in &code {
        for (at, call) in bytes.windows(5).enumerate() {
            if call[0] != 0xe8 {
                continue;
            }
            let next = start + at as u64 + 5;
            let distance = i32::from_le_bytes([call[1], call[2], call[3], call[4]]);
            let target = u64::from((next as u32).wrapping_add_signed(distance));
            if inside(target) {
                sites.entry(target).or_default().push(next);
            }
        }
    }
    sites
}

/// The bytes of the executable segments, none when there are too many.
fn code_bytes(image: &Image) -> Vec<(u64, Vec<u8>)> {
    let code: Vec<(u64, u64)> = image
        .info
        .segments
        .iter()
        .filter(|segment| segment.executable)
        .map(|segment| (segment.address, segment.file_size.min(segment.memory_size)))
        .collect();
    if code.iter().map(|&(_, size)| size).sum::<u64>() > MAX_CALL_SITE_BYTES {
        return Vec::new();
    }
    code.into_iter()
        .map(|(start, size)| {
            let mut bytes = Vec::with_capacity(size as usize);
            while (bytes.len() as u64) < size {
                let want = (size - bytes.len() as u64).min(64 * 1024) as usize;
                match image.read_code(start + bytes.len() as u64, want) {
                    Ok(read) if !read.is_empty() => bytes.extend(read),
                    _ => break,
                }
            }
            (start, bytes)
        })
        .collect()
}

/// How many stack words the calls through each pointer in memory take, by
/// what the image's code pushes for them. Only calls count whose pushes no
/// other call or pop comes between, and most of them must agree. The code is
/// read from each direct call target to the next.
fn pointer_words(image: &Image, sites: &HashMap<u64, Vec<u64>>) -> HashMap<u64, u8> {
    let mut entries: Vec<u64> = sites.keys().copied().collect();
    entries.sort_unstable();
    let mut votes: HashMap<u64, BTreeMap<u32, usize>> = HashMap::new();
    let mut factory = InstructionInfoFactory::new();
    for (start, bytes) in code_bytes(image) {
        let end = start + bytes.len() as u64;
        for (at, &entry) in entries.iter().enumerate() {
            if entry < start || entry >= end {
                continue;
            }
            let stop = entries.get(at + 1).map_or(end, |next| end.min(*next));
            let code = &bytes[(entry - start) as usize..(stop - start) as usize];
            // The words pushed, unless something else may have moved the
            // stack since; and the pointer each register was loaded from.
            let mut pushed = Some(0u32);
            let mut loaded = [None::<u64>; 8];
            let mut previous = None;
            let mut code = Decoder::with_ip(32, code, entry, DecoderOptions::NONE)
                .into_iter()
                .take_while(|instruction| !instruction.is_invalid())
                .peekable();
            while let Some(instruction) = code.next() {
                let before = previous.replace(instruction);
                match instruction.flow_control() {
                    FlowControl::Next => {}
                    FlowControl::Call | FlowControl::IndirectCall => {
                        let pointer = match instruction.op0_kind() {
                            OpKind::Register => index_of(instruction.op0_register())
                                .and_then(|register| loaded[register]),
                            OpKind::Memory => absolute_operand(&instruction),
                            _ => None,
                        };
                        if let (Some(pointer), Some(words)) = (pointer, pushed) {
                            *votes.entry(pointer).or_default().entry(words).or_default() += 1;
                        }
                        // A call that is known to nobody here may leave some.
                        if pointer.is_some() {
                            pushed = pushed.map(|_| 0);
                        } else if pushed != Some(0) {
                            pushed = None;
                        }
                        loaded = [None; 8];
                        continue;
                    }
                    _ => {
                        pushed = Some(0);
                        loaded = [None; 8];
                        continue;
                    }
                }
                let pointer = (instruction.mnemonic() == Mnemonic::Mov
                    && instruction.op0_kind() == OpKind::Register
                    && instruction.op1_kind() == OpKind::Memory)
                    .then(|| {
                        absolute_operand(&instruction).or_else(|| {
                            let base = index_of(instruction.memory_base())?;
                            (instruction.memory_index() == Register::None
                                && instruction.memory_displacement32() == 0)
                                .then_some(loaded[base])
                                .flatten()
                        })
                    })
                    .flatten();
                for used in factory.info(&instruction).used_registers() {
                    if !matches!(used.access(), OpAccess::Read | OpAccess::CondRead)
                        && let Some(register) = index_of(used.register())
                    {
                        loaded[register] = None;
                    }
                }
                if let Some(register) = index_of(instruction.op0_register())
                    && pointer.is_some()
                {
                    loaded[register] = pointer;
                }
                let words = -instruction.stack_pointer_increment() / 4;
                let frame = instruction.mnemonic() == Mnemonic::Mov
                    && instruction.op0_kind() == OpKind::Memory
                    && instruction.memory_segment() == Register::FS;
                if pushes_a_continuation(before.as_ref(), &instruction) {
                    pushed = Some(0);
                } else if instruction.mnemonic() == Mnemonic::Push && words > 0 {
                    pushed = pushed.map(|pushed| pushed + words as u32);
                } else if let Some(bytes) = pushes_a_float(&instruction, code.peek()) {
                    pushed = pushed.map(|pushed| pushed + bytes / 4);
                } else if frame {
                    pushed = Some(0);
                } else if words != 0
                    || instruction.op_count() > 0
                        && instruction.op0_kind() == OpKind::Register
                        && instruction.op0_register() == Register::ESP
                {
                    pushed = None;
                }
            }
        }
    }
    votes
        .into_iter()
        .filter_map(|(pointer, votes)| {
            let all: usize = votes.values().sum();
            let (&words, &most) = votes.iter().max_by_key(|&(_, &count)| count)?;
            (most >= 2 && most * 3 >= all * 2 && words <= u32::from(MAX_STACK_WORDS))
                .then_some((pointer, words as u8))
        })
        .collect()
}

/// The [`pointer_words`] of some pointers.
fn taken_through(image: &Image, pointers: BTreeSet<u64>) -> Vec<(u64, u8)> {
    if pointers.is_empty() {
        return Vec::new();
    }
    CACHE.with(|cache| {
        let cache = &mut *cache.borrow_mut();
        let sites = cache.call_sites.get_or_insert_with(|| call_sites(image));
        let words = cache
            .pointer_words
            .get_or_insert_with(|| pointer_words(image, sites));
        pointers
            .into_iter()
            .filter_map(|pointer| Some((pointer, *words.get(&pointer)?)))
            .collect()
    })
}

/// Whether some direct call of the Delphi function at `entry` is followed by
/// a read of what it left in EAX. EAX is the first argument register too, so
/// a routine that returns it as it came (`if s <> nil then Length := ...`)
/// looks from inside like one without a result.
fn result_is_read(image: &Image, entry: u64, profile: AnalysisProfile) -> bool {
    let sites = CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache
            .call_sites
            .get_or_insert_with(|| call_sites(image))
            .get(&entry)
            .cloned()
    });
    sites.is_some_and(|sites| {
        sites
            .into_iter()
            .take(MAX_CALL_SITES)
            .any(|next| reads_result(image, next, profile))
    })
}

/// Whether the code at `next`, just after a call, reads EAX before writing
/// it. So does another call whose callee takes EAX. Any other call, a return
/// or a jump that is not followed ends the path: what they take is not known
/// here.
fn reads_result(image: &Image, next: u64, profile: AnalysisProfile) -> bool {
    let mut factory = InstructionInfoFactory::new();
    // The address, and the bytes of EAX overwritten since the call.
    let mut work = vec![(next, 0u8)];
    let mut steps = MAX_RESULT_STEPS;
    while let Some((mut address, mut written)) = work.pop() {
        while steps > 0 && written != 0b1111 {
            steps -= 1;
            let Ok(bytes) = image.read_code(address, 15) else {
                break;
            };
            let mut decoder = Decoder::with_ip(32, &bytes, address, DecoderOptions::NONE);
            let instruction = decoder.decode();
            if instruction.is_invalid() {
                break;
            }
            let cleared = instruction.mnemonic() != Mnemonic::Push
                && reads_not_counted(&instruction) == Some(0)
                || sets_a_constant(&instruction);
            let mut overwritten = 0;
            for used in factory.info(&instruction).used_registers() {
                if index_of(used.register()) != Some(0) {
                    continue;
                }
                let mask = byte_mask(used.register());
                let reads = !matches!(used.access(), OpAccess::Write | OpAccess::CondWrite);
                if reads && !cleared && mask & !written != 0 {
                    return true;
                }
                if matches!(used.access(), OpAccess::Write | OpAccess::ReadWrite) {
                    overwritten |= mask;
                }
            }
            written |= overwritten;
            if instruction.flow_control() == FlowControl::Call
                && written == 0
                && instruction.op0_kind() == OpKind::NearBranch32
            {
                let target = instruction.near_branch_target();
                if image.is_executable_address(target)
                    && summarize(image, target, NESTED_DEPTH, profile).eax
                {
                    return true;
                }
            }
            address = match instruction.flow_control() {
                FlowControl::Next => instruction.next_ip(),
                FlowControl::ConditionalBranch => {
                    work.push((instruction.near_branch_target(), written));
                    instruction.next_ip()
                }
                FlowControl::UnconditionalBranch => instruction.near_branch_target(),
                _ => break,
            };
        }
    }
    false
}

/// The callee summaries a graph's warnings record.
pub(crate) fn callee_summaries(graph: &FunctionGraph) -> HashMap<u64, CalleeStack> {
    graph
        .warnings
        .iter()
        .flat_map(|warning| {
            crate::callee_effects::parse_warning(CALLEE_STACK_WARNING_PREFIX, warning)
        })
        .filter_map(|(target, words)| Some((target, CalleeStack::parse(&words)?)))
        .collect()
}

/// Attach the import a call or jump goes through: `call [slot]`, `jmp
/// [slot]`, or `call reg` / `jmp reg` where every path loads the register
/// from the slot (`mov reg, [slot]`) and nothing writes it since.
fn attribute_import_slots(graph: &mut FunctionGraph, imports: &crate::pe_metadata::PeImportIndex) {
    let is_slot = |address: u64| imports.contains_key(&address);
    // The register facts at each instruction, from the stack walk.
    let mut loaded: HashMap<u64, (u64, u64)> = HashMap::new();
    let _ = walk(
        graph,
        false,
        &mut |_, _, _| CallStep::Unknown,
        &mut |record, instruction, state| {
            if !matches!(record.flow.as_str(), "indirect_call" | "indirect_branch")
                || instruction.op0_kind() != OpKind::Register
            {
                return;
            }
            if let Some(index) = index_of(instruction.op0_register())
                && let Some((slot, load)) = state.slots[index]
                && is_slot(slot)
            {
                loaded.insert(record.address, (slot, load));
            } else {
                loaded.remove(&record.address);
            }
        },
        &is_slot,
    );
    for record in graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        if record.pe_import.is_some()
            || !matches!(record.flow.as_str(), "indirect_call" | "indirect_branch")
        {
            continue;
        }
        let Some(instruction) = decode(record) else {
            continue;
        };
        let use_site = match absolute_slot(&instruction) {
            Some(slot) => Some(PeImportUse {
                slot_address: slot,
                load_address: record.address,
                setup_address: None,
            }),
            None => loaded
                .get(&record.address)
                .map(|&(slot, load)| PeImportUse {
                    slot_address: slot,
                    load_address: load,
                    setup_address: None,
                }),
        };
        if let Some(use_site) = use_site
            && let Some(target) = imports.get(&use_site.slot_address)
        {
            record.pe_import = Some(Box::new(PeImportTransfer {
                use_site,
                target: target.clone(),
            }));
        }
    }
}

/// The import slot a PE i386 transfer's annotation names, when the graph's
/// bytes show it as [`attribute_import_slots`] found it: `call` / `jmp
/// dword ptr [slot]` at the transfer itself, or `call reg` / `jmp reg`
/// with `mov reg, [slot]` at the annotation's load address. A stored
/// annotation that the bytes do not show gives `None`.
pub(crate) fn witnessed_import_slot(
    blocks: &[crate::analysis::Block],
    record: &InstructionRecord,
) -> Option<u64> {
    let annotation = record.pe_import.as_ref()?;
    let slot = annotation.use_site.slot_address;
    if annotation.target.slot_address != slot || annotation.use_site.setup_address.is_some() {
        return None;
    }
    let transfer = decode(record)?;
    if !matches!(transfer.code(), Code::Call_rm32 | Code::Jmp_rm32) {
        return None;
    }
    match transfer.op0_kind() {
        OpKind::Memory => (absolute_slot(&transfer) == Some(slot)
            && annotation.use_site.load_address == record.address)
            .then_some(slot),
        OpKind::Register => {
            let load = blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .find(|load| load.address == annotation.use_site.load_address)?;
            let mov = decode(load)?;
            (mov.mnemonic() == Mnemonic::Mov
                && mov.op0_kind() == OpKind::Register
                && mov.op0_register() == transfer.op0_register()
                && mov.op1_kind() == OpKind::Memory
                && absolute_operand(&mov) == Some(slot))
            .then_some(slot)
        }
        _ => None,
    }
}

/// The slot of `call dword ptr [slot]` / `jmp dword ptr [slot]` (an
/// absolute address with no segment override).
fn absolute_slot(instruction: &Instruction) -> Option<u64> {
    if !matches!(instruction.code(), Code::Call_rm32 | Code::Jmp_rm32)
        || instruction.op0_kind() != OpKind::Memory
    {
        return None;
    }
    absolute_operand(instruction)
}

/// The address of a floating-point number an x87 instruction reads at a
/// fixed place.
pub(crate) fn number_operand(instruction: &Instruction) -> Option<u64> {
    use iced_x86::MemorySize::{Float32, Float64, Float80};
    (instruction.memory_base() == Register::None
        && instruction.memory_index() == Register::None
        && matches!(instruction.memory_size(), Float32 | Float64 | Float80)
        && matches!(instruction.segment_prefix(), Register::None | Register::DS)
        && instruction.memory_displ_size() == 4)
        .then(|| u64::from(instruction.memory_displacement32()))
}

/// The numbers x87 instructions of the graph read in a code section, where
/// the compiler puts the constants of an expression: the bytes of each by its
/// address. They are taken to stay as the file has them, as
/// the code around them is: a patched image may leave the section writable.
/// The text says so.
fn code_numbers(image: &Image, graph: &FunctionGraph) -> BTreeMap<u64, Vec<String>> {
    let mut found: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    for instruction in graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(decode)
    {
        let Some(address) = number_operand(&instruction) else {
            continue;
        };
        let size = instruction.memory_size().size();
        let constant = image.info.segments.iter().any(|segment| {
            segment.executable
                && address >= segment.address
                && address + size as u64
                    <= segment.address + segment.file_size.min(segment.memory_size)
        });
        if !constant || found.len() == MAX_NUMBERS && !found.contains_key(&address) {
            continue;
        }
        if let Ok(bytes) = image.read_code(address, size)
            && bytes.len() == size
            && found.get(&address).is_none_or(|known| known.len() < size)
        {
            found.insert(address, bytes);
        }
    }
    found
        .into_iter()
        .map(|(address, bytes)| {
            let bytes: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
            (address, vec![bytes])
        })
        .collect()
}

/// The numbers [`code_numbers`] recorded for the function of this graph.
pub(crate) fn delphi_numbers(graph: &FunctionGraph) -> Vec<(u64, Vec<u8>)> {
    if graph.architecture != "i386" {
        return Vec::new();
    }
    graph
        .warnings
        .iter()
        .flat_map(|warning| {
            crate::callee_effects::parse_warning(CODE_NUMBER_WARNING_PREFIX, warning)
        })
        .filter_map(|(address, words)| {
            let bytes = crate::ir::decode_hex(words.first()?)?;
            Some((address, bytes.to_vec()))
        })
        .collect()
}

fn absolute_operand(instruction: &Instruction) -> Option<u64> {
    (instruction.memory_base() == Register::None
        && instruction.memory_index() == Register::None
        && instruction.memory_size().size() == 4
        && matches!(instruction.segment_prefix(), Register::None | Register::DS)
        && instruction.memory_displ_size() == 4)
        .then(|| u64::from(instruction.memory_displacement32()))
}

pub(crate) fn decode(record: &InstructionRecord) -> Option<Instruction> {
    let mut bytes = [0; 15];
    let length = crate::ir::decode_hex_into(&record.bytes, &mut bytes)?;
    if length == 0 || length != record.size as usize {
        return None;
    }
    let instruction =
        Decoder::with_ip(32, &bytes[..length], record.address, DecoderOptions::NONE).decode();
    (!instruction.is_invalid() && instruction.len() == length).then_some(instruction)
}

/// The summary of the callee at `target`, `depth` levels into its own
/// direct callees.
fn summarize(image: &Image, target: u64, depth: u32, profile: AnalysisProfile) -> CalleeStack {
    let key = image.pe32_evidence_id();
    // A thread can alternate between saved v128 and v187 plans and a new sweep.
    let cache_key = (target, depth, profile);
    let cached = CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.image != key {
            cache.image = key;
            cache.summaries.clear();
            cache.noreturn_slots.clear();
            cache.call_sites = None;
            cache.pointer_words = None;
        }
        cache.summaries.get(&cache_key).cloned()
    });
    if let Some(summary) = cached {
        return summary;
    }
    // A summary in progress answers as unknown to a recursive call.
    CACHE.with(|cache| {
        cache.borrow_mut().summaries.insert(
            cache_key,
            CalleeStack {
                pops: Err("recursive".to_owned()),
                ..CalleeStack::default()
            },
        );
    });
    let summary = summarize_uncached(image, target, depth, profile);
    CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.summaries.len() >= MAX_CACHED {
            cache.summaries.clear();
        }
        cache.summaries.insert(cache_key, summary.clone());
    });
    summary
}

fn summarize_uncached(
    image: &Image,
    target: u64,
    depth: u32,
    profile: AnalysisProfile,
) -> CalleeStack {
    let unknown = |reason: &str| CalleeStack {
        pops: Err(reason.to_owned()),
        ..CalleeStack::default()
    };
    if image
        .read_code(target, PROBE.len())
        .is_ok_and(|bytes| is_stack_probe(&bytes))
    {
        return CalleeStack {
            probe: true,
            pops: Ok(0),
            ..CalleeStack::default()
        };
    }
    if image
        .read_code(target, 16)
        .is_ok_and(|bytes| is_cookie_check(target, &bytes))
    {
        // `__security_check_cookie`: under the assumption that the cookie
        // is intact (as on x86-64), it returns at once with ECX read.
        return CalleeStack {
            pops: Ok(0),
            ecx: true,
            ..CalleeStack::default()
        };
    }
    let Ok(graph) = crate::analysis::analyze_function_with_profile(
        image,
        target,
        SUMMARY_LIMITS,
        AnalysisProfile::PreXbeKernelImports,
        None,
    ) else {
        return unknown("unanalyzed");
    };
    let imports = pe32_imports(image);
    let is_slot = |address: u64| imports.is_some_and(|imports| imports.contains_key(&address));
    let guard = image.pe32_guard_check_slot();
    let import_pops = |slot: u64| {
        if guard == Some(slot) {
            return Some(0);
        }
        let import = imports?.get(&slot)?;
        import_evidence(import).ok().map(|evidence| evidence.pops)
    };
    let mut nested: HashMap<u64, CalleeStack> = HashMap::new();
    let mut nested_of = |address: u64| -> CalleeStack {
        nested
            .entry(address)
            .or_insert_with(|| {
                if depth == 0 {
                    CalleeStack {
                        pops: Err("depth".to_owned()),
                        ..CalleeStack::default()
                    }
                } else {
                    summarize(image, address, depth - 1, profile)
                }
            })
            .clone()
    };
    let delphi = image.pe32_delphi();
    let mut summary = if profile == AnalysisProfile::I386Abi {
        summarize_with_kept(&graph, delphi, &is_slot, &import_pops, &mut nested_of)
    } else {
        summarize_image_with_returns(
            profile,
            &graph,
            delphi,
            &is_slot,
            &import_pops,
            &mut nested_of,
            &|slot| {
                let Some(import) = imports.and_then(|index| index.get(&slot)) else {
                    return false;
                };
                // An import's no-return contract is shared by all callers and
                // profiles of this image. Avoid repeating prototype lookups.
                CACHE.with(|cache| {
                    let mut cache = cache.borrow_mut();
                    if cache.noreturn_slots.len() >= MAX_CACHED {
                        cache.noreturn_slots.clear();
                    }
                    *cache
                        .noreturn_slots
                        .entry(slot)
                        .or_insert_with(|| noreturn_import(import))
                })
            },
        )
    };
    if delphi {
        // A Delphi routine takes its first arguments in EAX, EDX and ECX,
        // so those reads are its inputs, not unknown registers.
        summary.delphi = true;
        summary.x87 = crate::x87_stack::summary(&graph, &mut |address| nested_of(address).x87);
        summary.counted = pops_counted_words(&graph);
        summary.others &= !1;
        let parked = summary.others & parked_registers(&graph);
        if parked != 0 {
            summary.others &= !parked;
            summary.other = (0..REGISTERS.len())
                .find(|index| summary.others & (1 << index) != 0)
                .map(|index| REGISTERS[index].1);
        }
        summary.kept |= spoiled_registers(&graph);
        let pushed = std::mem::take(&mut summary.pushed);
        summary.eax |= pushed & 1 != 0;
        summary.ecx |= pushed & 2 != 0;
        summary.edx |= pushed & 4 != 0;
        for (index, bytes) in summary.bytes.iter_mut().enumerate() {
            if pushed & (1 << index) != 0 {
                *bytes = 0b1111;
            }
        }
        if summary.other == Some("eax") {
            summary.other = (0..REGISTERS.len())
                .find(|index| summary.others & (1 << index) != 0)
                .map(|index| REGISTERS[index].1);
        }
        if summary.ecx {
            summary.edx = true;
        }
        if summary.ecx || summary.edx {
            summary.eax = true;
        }
        if summary.inferred_pops.is_none()
            && !summary.noreturn_import
            && matches!(&summary.pops, Err(reason) if reason == "depth-unknown" || reason == "tail")
            && let Some(pops) = delphi_return_pops(&graph, &is_slot, &import_pops, &mut nested_of)
        {
            summary.pops = Err("depth-unknown".to_owned());
            summary.inferred_pops = Some(pops);
        }
    }
    if summary.pops.is_err() || summary.other.is_some() {
        summary.straight = straight_code(&graph);
    }
    summary
}

/// The bits of EBX, ESI and EDI in [`I386Call::keeps`] and
/// [`CalleeStack::kept`]: there they say that the callee does *not* hand the
/// register back ([`spoiled_registers`]).
const SPOILED: u8 = 0b1100_1000;

/// EBX, ESI and EDI when the function writes them and nothing in it puts the
/// caller's value back: the hand-written helpers of the runtime that pass a
/// moving pointer in ESI.
fn spoiled_registers(graph: &FunctionGraph) -> u8 {
    let mut factory = InstructionInfoFactory::new();
    let (mut written, mut back) = (0u8, parked_registers(graph));
    for instruction in graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(decode)
    {
        if matches!(instruction.code(), Code::Pop_r32 | Code::Popad) {
            back |= match index_of(instruction.op0_register()) {
                Some(index) if instruction.code() == Code::Pop_r32 => 1 << index,
                _ => SPOILED,
            };
            continue;
        }
        if reads_not_counted(&instruction).is_some() && instruction.mnemonic() == Mnemonic::Mov {
            continue;
        }
        for used in factory.info(&instruction).used_registers() {
            if let Some(index) = index_of(used.register())
                && !matches!(used.access(), OpAccess::Read | OpAccess::CondRead)
                && used.access() != OpAccess::None
            {
                written |= 1 << index;
            }
        }
    }
    written & !back & SPOILED
}

/// The registers of the caller's that a routine keeps in EAX, ECX or EDX and
/// puts back before it returns, by index: `mov edx, edi; mov edi, eax; ...;
/// mov edi, edx; ret`. It saves them there as others do with a push, and does
/// not use their values.
fn parked_registers(graph: &FunctionGraph) -> u8 {
    let Some(code) = graph
        .blocks
        .iter()
        .map(|block| block.instructions.iter().map(decode).collect())
        .collect::<Option<Vec<Vec<Instruction>>>>()
    else {
        return 0;
    };
    let Some(entry) = graph
        .blocks
        .iter()
        .position(|block| block.start == graph.entry)
    else {
        return 0;
    };
    let copies = |instruction: &Instruction, to: Register, from: Register| {
        instruction.mnemonic() == Mnemonic::Mov
            && instruction.op0_kind() == OpKind::Register
            && instruction.op1_kind() == OpKind::Register
            && instruction.op0_register() == to
            && instruction.op1_register() == from
    };
    let mut factory = InstructionInfoFactory::new();
    // Whether an instruction reads the register, and whether it writes it.
    let mut uses = |instruction: &Instruction, register: Register| {
        let mut found = (false, false);
        for used in factory.info(instruction).used_registers() {
            if used.register().full_register32() == register {
                let read = matches!(used.access(), OpAccess::Read | OpAccess::CondRead);
                let write = matches!(used.access(), OpAccess::Write | OpAccess::CondWrite);
                found.0 |= !write;
                found.1 |= !read;
            }
        }
        found
    };
    let mut parked = 0;
    for own in [Register::EBX, Register::ESI, Register::EDI] {
        for place in [Register::EAX, Register::ECX, Register::EDX] {
            let Some(saved) = code[entry]
                .iter()
                .position(|instruction| copies(instruction, place, own))
            else {
                continue;
            };
            // Nothing touches the register before that, and then it gets a
            // value of its own.
            let first = code[entry]
                .iter()
                .enumerate()
                .filter(|&(at, _)| at != saved)
                .map(|(at, instruction)| (at, uses(instruction, own)))
                .find(|(_, used)| *used != (false, false));
            if !matches!(first, Some((at, (false, true))) if at > saved) {
                continue;
            }
            let mut kept = true;
            for (block, instructions) in code.iter().enumerate() {
                let mut back = false;
                for (at, instruction) in instructions.iter().enumerate() {
                    match instruction.flow_control() {
                        FlowControl::Next
                        | FlowControl::ConditionalBranch
                        | FlowControl::UnconditionalBranch => {}
                        FlowControl::Return => kept &= back,
                        // A call changes the place it is kept in.
                        _ => kept = false,
                    }
                    if copies(instruction, own, place) {
                        back = true;
                        continue;
                    }
                    if uses(instruction, own).1 {
                        back = false;
                    }
                    kept &= (block, at) == (entry, saved)
                        || uses(instruction, place) == (false, false)
                        || block == entry && at < saved;
                }
                kept &= !graph.blocks[block].successors.is_empty()
                    || instructions
                        .last()
                        .is_some_and(|last| last.flow_control() == FlowControl::Return);
            }
            if kept && let Some(index) = index_of(own) {
                parked |= 1 << index;
            }
        }
    }
    parked
}

/// The bytes of a graph that is one block, entered at its start, with no
/// branch or call before the return that ends it.
fn straight_code(graph: &FunctionGraph) -> Option<Vec<u8>> {
    let [block] = graph.blocks.as_slice() else {
        return None;
    };
    if block.start != graph.entry
        || !block.successors.is_empty()
        || block.instructions.len() > inline::MAX_HELPER_INSTRUCTIONS
        || block.instructions.last()?.flow != "return"
    {
        return None;
    }
    let mut code = Vec::new();
    let mut next = graph.entry;
    for record in &block.instructions {
        if record.address != next || !matches!(record.flow.as_str(), "next" | "return") {
            return None;
        }
        code.extend(crate::ir::decode_hex(&record.bytes)?);
        next = record.address + u64::from(record.size);
    }
    (code.len() <= inline::MAX_HELPER_BYTES).then_some(code)
}

fn call_slot(instruction: &Instruction, state: &State) -> Option<u64> {
    if instruction.op0_kind() == OpKind::Register {
        let index = index_of(instruction.op0_register())?;
        return state.slots[index].map(|(slot, _)| slot);
    }
    absolute_slot(instruction)
}

/// The summary of one traversed callee. `import_pops` gives the bytes an
/// import slot's callee pops, `nested_of` the summary of a direct callee.
pub(crate) fn summarize_graph(
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_pops: &dyn Fn(u64) -> Option<u16>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
) -> CalleeStack {
    summarize_with_kept(graph, false, is_slot, import_pops, nested_of)
}

/// [`summarize_graph`], for a Delphi image with [`CalleeStack::kept`] and
/// [`CalleeStack::pushed`].
fn summarize_with_kept(
    graph: &FunctionGraph,
    delphi: bool,
    is_slot: &dyn Fn(u64) -> bool,
    import_pops: &dyn Fn(u64) -> Option<u16>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
) -> CalleeStack {
    let mut summary = CalleeStack::default();
    // Which nested callees take ECX or EDX, for the entry values a body
    // hands on.
    let mut forwarded: Vec<(u8, u64)> = Vec::new();
    let mut handed = [0u8; 3];
    // A Delphi callee whose own depth is only inferred was stepped over: so
    // is the depth here.
    let mut inferred = false;
    let mut factory = InstructionInfoFactory::new();
    let report = walk(
        graph,
        delphi,
        &mut |_record, instruction, state| {
            if let Some(slot) = call_slot(instruction, state)
                && let Some(pops) = import_pops(slot)
            {
                return CallStep::Pops(i64::from(pops));
            }
            if instruction.op0_kind() == OpKind::NearBranch32 {
                let address = instruction.near_branch_target();
                if address == instruction.next_ip() {
                    // `call $+5`: a push of the next address.
                    return CallStep::Pops(-4);
                }
                let callee = nested_of(address);
                let mask = u8::from(callee.ecx) << 1
                    | u8::from(callee.edx) << 2
                    | u8::from(callee.delphi && callee.eax);
                if mask != 0 {
                    // Of a register this body wrote in part, the callee
                    // gets an entry value only if it reads another part.
                    let mut mask = mask & state.entry;
                    for (index, bytes) in handed.iter_mut().enumerate() {
                        let read = callee.bytes_read(index) & !state.written_bytes[index];
                        if delphi && read == 0 {
                            mask &= !(1 << index);
                        }
                        if mask & (1 << index) != 0 {
                            *bytes |= read;
                        }
                    }
                    forwarded.push((mask, address));
                }
                if callee.probe {
                    return CallStep::Unknown;
                }
                let pops = match (callee.pops, callee.inferred_pops) {
                    (Ok(pops), _) => Some(pops),
                    (Err(_), Some(pops)) if delphi => {
                        inferred = true;
                        Some(pops)
                    }
                    // Nothing after the call runs.
                    (Err(reason), _) if delphi && reason == "no-return" => Some(0),
                    _ => None,
                };
                if callee.delphi && callee.kept != 0 {
                    return CallStep::Keeps {
                        pops: pops.map(i64::from),
                        registers: callee.kept,
                    };
                }
                if let Some(pops) = pops {
                    return CallStep::Pops(i64::from(pops));
                }
            }
            if delphi && state.esp == Some(0) {
                // Nothing is pushed: the callee has no word to remove but
                // this function's own return address.
                return CallStep::Pops(0);
            }
            CallStep::Unknown
        },
        &mut |record, instruction, state| {
            // Every path counts, one that never returns too: what an abort
            // reads is an input of the call.
            observe_body(&mut summary, &mut factory, record, instruction, state);
        },
        is_slot,
    );
    for (mask, _) in forwarded {
        summary.ecx |= mask & 0b010 != 0;
        summary.edx |= mask & 0b100 != 0;
        summary.eax |= mask & 0b001 != 0;
    }
    for (bytes, handed) in summary.bytes.iter_mut().zip(handed) {
        *bytes |= handed;
    }
    let mut pops: Option<u16> = None;
    let mut problem: Option<&str> = None;
    if report.conflict {
        problem = Some("join");
    }
    if delphi {
        summary.pushed = report.used;
        summary.kept = report
            .exits
            .iter()
            .fold(VOLATILE, |kept, exit| match exit.kind {
                ExitKind::Return(_) => kept & exit.same,
                _ => 0,
            });
        if report.exits.is_empty() {
            summary.kept = 0;
        }
    }
    for exit in &report.exits {
        let found = match exit.kind {
            ExitKind::Return(bytes) => Some(bytes),
            ExitKind::TailImport(slot) => {
                // The import reads arguments this body does not: how many
                // is not known here.
                summary.escapes = true;
                import_pops(slot)
            }
            ExitKind::TailDirect(address) => {
                // What the function jumped to reads is read by this one.
                let tail = nested_of(address);
                summary.stack_read = summary.stack_read.max(tail.stack_read);
                summary.escapes |= tail.escapes || tail.pops.is_err();
                summary.ecx |= tail.ecx;
                summary.edx |= tail.edx;
                summary.eax |= tail.eax;
                for (index, taken) in [tail.eax, tail.ecx, tail.edx].into_iter().enumerate() {
                    if taken {
                        summary.bytes[index] |= tail.bytes_read(index);
                    }
                }
                if summary.other.is_none() {
                    summary.other = tail.other;
                }
                summary.others |= tail.others;
                tail.pops.ok()
            }
            ExitKind::Unresolved => None,
        };
        let Some(found) = found else {
            problem.get_or_insert("tail");
            continue;
        };
        match exit.esp {
            Some(0) => {}
            Some(_) => {
                problem.get_or_insert("unbalanced");
            }
            None => {
                problem.get_or_insert("depth-unknown");
            }
        }
        match pops {
            Some(known) if known != found => {
                problem.get_or_insert("mixed-returns");
            }
            _ => pops = Some(found),
        }
    }
    summary.pops = match (problem, pops) {
        (Some(problem), _) => Err(problem.to_owned()),
        (None, Some(pops)) => Ok(pops),
        (None, None) => Err("no-return".to_owned()),
    };
    if delphi && report.exits.is_empty() {
        // `Halt`: paths that disagree about the depth never return either.
        summary.pops = Err("no-return".to_owned());
    }
    if inferred && summary.pops.is_ok() {
        summary.pops = Err("depth-unknown".to_owned());
    }
    // Float arguments count only for a plain Delphi return: a tail jump,
    // a conflict, a block no path reached, an escaped argument address or
    // an unknown depth gives none.
    let plain = report
        .exits
        .iter()
        .all(|exit| matches!(exit.kind, ExitKind::Return(_)));
    summary.floats = if delphi
        && summary.pops.is_ok()
        && !report.conflict
        && !report.unreached
        && !summary.escapes
        && plain
    {
        summary.float_seen & !summary.float_other
    } else {
        0
    };
    summary.float_seen = 0;
    summary.float_other = 0;
    summary
}

/// Keep the first walk's evidence intact. In particular, replacing a
/// nonreturning import's conventional pop with an unknown value could
/// hide a conflicting join. Veto the retry instead, also through thunks.
#[cfg(test)]
fn summarize_with_returns(
    profile: AnalysisProfile,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_pops: &dyn Fn(u64) -> Option<u16>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
    noreturn_slot: &dyn Fn(u64) -> bool,
) -> CalleeStack {
    summarize_image_with_returns(
        profile,
        graph,
        false,
        is_slot,
        import_pops,
        nested_of,
        noreturn_slot,
    )
}

fn summarize_image_with_returns(
    profile: AnalysisProfile,
    graph: &FunctionGraph,
    delphi: bool,
    is_slot: &dyn Fn(u64) -> bool,
    import_pops: &dyn Fn(u64) -> Option<u16>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
    noreturn_slot: &dyn Fn(u64) -> bool,
) -> CalleeStack {
    let blocked = std::cell::Cell::new(false);
    let mut summary = summarize_with_kept(
        graph,
        delphi,
        is_slot,
        &|slot| {
            if noreturn_slot(slot) {
                blocked.set(true);
            }
            import_pops(slot)
        },
        &mut |target| {
            let nested = nested_of(target);
            // On a Delphi image a callee known not to return ends its path:
            // the depth after it does not matter.
            if nested.noreturn_import
                && !(delphi && matches!(&nested.pops, Err(reason) if reason == "no-return"))
            {
                blocked.set(true);
            }
            nested
        },
    );
    summary.noreturn_import = blocked.get();
    if delphi && is_class_create(graph) {
        summary.other = None;
        summary.kept |= 0b110;
        summary.pops = Ok(0);
    }
    if delphi && is_raise(graph) {
        // @RaiseExcept reads its exception record in EAX and never returns.
        summary.eax = true;
        summary.ecx = false;
        summary.edx = false;
        summary.other = None;
        summary.others = 0;
        summary.stack_read = 0;
        summary.pops = Err("no-return".to_owned());
    }
    if !summary.noreturn_import && matches!(&summary.pops, Err(reason) if reason == "depth-unknown")
    {
        summary.inferred_pops = infer_return_pops(profile, graph, is_slot, import_pops, nested_of);
        summary.caller_cleanup_first = profile == AnalysisProfile::I386CallerCleanup
            && summary.inferred_pops == Some(0)
            && !summary.ecx
            && !summary.edx;
    }
    summary
}

/// Retry only a depth-unknown summary, without collecting argument reads
/// at guessed offsets. A normal near return from the original address slot
/// removes its immediate from the caller's arguments. Check that *one*
/// conventional interpretation balances every path: unresolved indirect
/// calls return with no cleanup, and nested conditional summaries remove their
/// stated bytes. Never invent a pop to rescue an unmatched push.
///
/// This is a consistency check. We cannot prove an indirect call returns,
/// preserves the return slot or even follows a standard convention.
fn infer_return_pops(
    profile: AnalysisProfile,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_pops: &dyn Fn(u64) -> Option<u16>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
) -> Option<u16> {
    // The analyzer marks ordinary indirect calls partial. Any further
    // gap could hide a different exit or a nonreturning call.
    if (graph.status != crate::analysis::AnalysisStatus::Complete && graph.warnings.is_empty())
        || graph
            .warnings
            .iter()
            .any(|warning| !warning.starts_with("unresolved indirect call at "))
    {
        return None;
    }
    let mut valid = true;
    let mut factory = InstructionInfoFactory::new();
    let report = walk(
        graph,
        false,
        &mut |_, instruction, state| {
            match instruction.code() {
                Code::Call_rm32 => {
                    if let Some(slot) = call_slot(instruction, state) {
                        if let Some(bytes) = import_pops(slot) {
                            return CallStep::Pops(i64::from(bytes));
                        }
                        if is_slot(slot) {
                            return CallStep::Unknown;
                        }
                    }
                    CallStep::Pops(0)
                }
                Code::Call_rel32_32 => {
                    let target = instruction.near_branch_target();
                    if target == instruction.next_ip() {
                        return CallStep::Pops(-4);
                    }
                    let nested = nested_of(target);
                    if nested.probe {
                        return CallStep::Unknown;
                    }
                    match (nested.pops, nested.inferred_pops) {
                        (Ok(bytes), _) | (_, Some(bytes)) => CallStep::Pops(i64::from(bytes)),
                        // Only v187 assumed a zero pop at the nesting
                        // limit. This direct target was never checked for
                        // probes or noreturn thunks. Enclosing retries
                        // must not inherit a result based on that guess.
                        (Err(reason), _)
                            if reason == "depth" && profile == AnalysisProfile::I386Returns =>
                        {
                            CallStep::Pops(0)
                        }
                        _ => CallStep::Unknown,
                    }
                }
                _ => CallStep::Unknown,
            }
        },
        &mut |_, instruction, state| {
            // Leaving the tracked frame, even transiently, can move the
            // return address. Reject visible writes overlapping its slot.
            // The ordinary frame transfer models only 32-bit ENTER/LEAVE.
            if state.esp.is_none_or(|esp| esp > 0 || esp % 4 != 0)
                || matches!(instruction.code(), Code::Enterw_imm16_imm8 | Code::Leavew)
                // POPAD restores registers from memory, including a
                // possible frame pointer whose value the walk has lost.
                || (profile == AnalysisProfile::I386CallerCleanup
                    && matches!(instruction.code(), Code::Pushad | Code::Popad))
            {
                valid = false;
            }
            for memory in factory.info(instruction).used_memory() {
                if matches!(
                    memory.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                ) && let Some(offset) =
                    frame_offset(state, memory.base(), memory.index(), memory.displacement())
                    && offset < 4
                    && offset + memory.memory_size().size() as i64 > 0
                {
                    valid = false;
                }
            }
        },
        is_slot,
    );
    if !valid || report.conflict {
        return None;
    }
    let mut pops = None;
    for exit in report.exits {
        let (ExitKind::Return(bytes), Some(0)) = (exit.kind, exit.esp) else {
            return None;
        };
        if bytes % 4 != 0 || bytes > MAX_STACK_WORDS * 4 || pops.is_some_and(|n| n != bytes) {
            return None;
        }
        pops = Some(bytes);
    }
    pops
}

/// What the returns of a Delphi routine remove when a call hides its stack
/// depth: the immediate all of them share. A compiled routine that returns
/// at all returns with its frame removed, so the depth is assumed and not
/// proven, as for [`infer_return_pops`] whose label the result shares. The
/// idea is Ghidra's (`FunctionPurgeAnalysisCmd`, Apache-2.0), which takes the
/// purge from a return without following the stack.
///
/// Refused when the paths contradict each other, when a return is seen at a
/// wrong depth, or when something other than a call loses the depth (a
/// routine that pops by a computed amount).
fn delphi_return_pops(
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_pops: &dyn Fn(u64) -> Option<u16>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
) -> Option<u16> {
    let report = walk(
        graph,
        true,
        &mut |_, instruction, state| {
            if let Some(pops) = call_slot(instruction, state).and_then(import_pops) {
                return CallStep::Pops(i64::from(pops));
            }
            if instruction.op0_kind() != OpKind::NearBranch32 {
                return CallStep::Unknown;
            }
            let target = instruction.near_branch_target();
            if target == instruction.next_ip() {
                return CallStep::Pops(-4);
            }
            let nested = nested_of(target);
            match (&nested.pops, nested.inferred_pops) {
                _ if nested.probe => CallStep::Unknown,
                (Ok(pops), _) => CallStep::Pops(i64::from(*pops)),
                (_, Some(pops)) => CallStep::Pops(i64::from(pops)),
                (Err(reason), _) if reason == "no-return" => CallStep::Pops(0),
                _ => CallStep::Unknown,
            }
        },
        &mut |_, _, _| {},
        is_slot,
    );
    if report.conflict || report.lost {
        return None;
    }
    let mut pops = None;
    for exit in report.exits {
        let bytes = match exit.kind {
            ExitKind::Return(bytes) => bytes,
            ExitKind::TailDirect(address) => {
                let tail = nested_of(address);
                match tail.pops.ok().or(tail.inferred_pops) {
                    Some(bytes) => bytes,
                    // A jump into code that is not understood (a patch, an
                    // unresolved switch): the routine's own returns decide.
                    None => continue,
                }
            }
            ExitKind::TailImport(slot) => import_pops(slot)?,
            ExitKind::Unresolved => continue,
        };
        if exit.esp.is_some_and(|esp| esp != 0)
            || bytes % 4 != 0
            || bytes > MAX_STACK_WORDS * 4
            || pops.is_some_and(|known| known != bytes)
        {
            return None;
        }
        pops = Some(bytes);
    }
    pops
}

/// What one instruction of a summarized body reads.
fn observe_body(
    summary: &mut CalleeStack,
    factory: &mut InstructionInfoFactory,
    _record: &InstructionRecord,
    instruction: &Instruction,
    state: &State,
) {
    let info = factory.info(instruction);
    // Registers read before any write on some path.
    let skipped = reads_not_counted(instruction);
    for used in info.used_registers() {
        // PUSHAD saves every register: it takes none as an argument.
        if state.delphi && instruction.code() == Code::Pushad
            || !matches!(
                used.access(),
                OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
            )
        {
            continue;
        }
        let Some(index) = index_of(used.register()) else {
            continue;
        };
        if index == ESP || skipped == Some(index) || state.entry & (1 << index) == 0 {
            continue;
        }
        // Bytes the body wrote itself on every path.
        let read = byte_mask(used.register());
        if (read & !state.written_bytes[index]) == 0 {
            continue;
        }
        // `mov bl, 1; mov eax, ebx`: the value is the byte the body wrote,
        // and nobody passes only the upper ones.
        if state.delphi
            && (read & state.written_bytes[index] & 1 != 0 || sets_a_constant(instruction))
        {
            continue;
        }
        if let Some(bytes) = summary.bytes.get_mut(index) {
            *bytes |= read & !state.written_bytes[index];
        }
        if index == 0 {
            summary.eax = true;
        }
        match index {
            1 => summary.ecx = true,
            2 => summary.edx = true,
            _ => {
                summary.others |= 1 << index;
                summary.other.get_or_insert(REGISTERS[index].1);
            }
        }
    }
    // Stack arguments read, and argument addresses used as values.
    for memory in info.used_memory() {
        let Some(offset) =
            frame_offset(state, memory.base(), memory.index(), memory.displacement())
        else {
            continue;
        };
        if offset < 4 {
            continue;
        }
        if matches!(
            memory.access(),
            OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
        ) {
            let end = offset + memory.memory_size().size() as i64 - 4;
            let end = end.clamp(0, i64::from(MAX_STACK_WORDS) * 4) as u16;
            summary.stack_read = summary.stack_read.max(end);
        }
    }
    // Stack argument dwords: a single-float x87 read keeps its bit, any
    // other access to the dword clears it.
    let x87 = crate::x87_stack::stack_effect(instruction).is_some();
    for memory in info.used_memory() {
        let base = memory.base();
        let Some(offset) = frame_offset(state, base, memory.index(), memory.displacement()) else {
            if matches!(base, Register::ESP | Register::EBP) {
                // An unknown place on the frame: any dword may be touched.
                summary.float_other = u64::MAX;
            }
            continue;
        };
        let size = memory.memory_size().size() as i64;
        let single = x87
            && memory.memory_size() == MemorySize::Float32
            && matches!(memory.access(), OpAccess::Read | OpAccess::CondRead)
            && offset >= 4
            && (offset - 4) % 4 == 0
            && size == 4;
        let bits = dword_bits(offset, size);
        if single {
            summary.float_seen |= bits;
        } else {
            summary.float_other |= bits;
        }
    }
    match instruction.mnemonic() {
        Mnemonic::Lea => {
            if let Some(offset) = frame_offset(
                state,
                instruction.memory_base(),
                instruction.memory_index(),
                u64::from(instruction.memory_displacement32()),
            ) && offset >= 4
            {
                summary.escapes = true;
                summary.float_other |= dword_bits(offset, 1);
            }
        }
        Mnemonic::Mov
            if instruction.op1_kind() == OpKind::Register
                && (instruction.op1_register() == Register::ESP
                    || instruction.op1_register() == Register::EBP && state.ebp.is_some())
                && !matches!(instruction.op0_register(), Register::ESP | Register::EBP) =>
        {
            summary.escapes = true;
            if instruction.op1_register() == Register::EBP {
                // A nested routine may read this frame's arguments
                // through the copy.
                summary.float_other = u64::MAX;
            }
        }
        Mnemonic::Push
            if instruction.op0_kind() == OpKind::Register
                && instruction.op0_register() == Register::ESP =>
        {
            summary.escapes = true;
        }
        Mnemonic::Push
            if instruction.op0_kind() == OpKind::Register
                && instruction.op0_register() == Register::EBP
                && state.ebp.is_some() =>
        {
            // Pushing this frame's pointer: a nested routine may read the
            // arguments through it. The prologue's push is the caller's.
            summary.float_other = u64::MAX;
        }
        _ => {}
    }
}

/// The register an instruction reads without depending on its value: a
/// push (a save, or `push ecx` to make room for a local), a zeroing
/// idiom, `mov edi, edi`.
fn reads_not_counted(instruction: &Instruction) -> Option<usize> {
    let same = instruction.op_count() == 2
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
        && instruction.op0_register() == instruction.op1_register();
    match instruction.mnemonic() {
        Mnemonic::Push if instruction.op0_kind() == OpKind::Register => {
            index_of(instruction.op0_register())
        }
        Mnemonic::Xor | Mnemonic::Sub | Mnemonic::Sbb | Mnemonic::Mov if same => {
            index_of(instruction.op0_register())
        }
        _ => None,
    }
}

/// `or eax, -1`, `and eax, 0`: a read that does not matter.
fn sets_a_constant(instruction: &Instruction) -> bool {
    instruction.op0_kind() == OpKind::Register
        && match (instruction.mnemonic(), instruction.op1_kind()) {
            (Mnemonic::Or, OpKind::Immediate8to32) => instruction.immediate8to32() == -1,
            (Mnemonic::And, OpKind::Immediate8to32) => instruction.immediate8to32() == 0,
            _ => false,
        }
}

/// The bits of the argument dwords (bit 0 is the one at entry + 4) that an
/// access of `size` bytes at the entry-relative `offset` touches. Dwords
/// from 64 on have no bit.
fn dword_bits(offset: i64, size: i64) -> u64 {
    let start = offset.max(4);
    let end = offset + size;
    if start >= end {
        return 0;
    }
    let first = (start - 4) / 4;
    let last = ((end - 1 - 4) / 4).min(63);
    if first > 63 {
        return 0;
    }
    let width = (last - first + 1) as u32;
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    mask << first
}

/// The entry-relative offset of `[base + index + displacement]` when its
/// base is the stack pointer or the frame pointer at a known depth.
fn frame_offset(state: &State, base: Register, index: Register, displacement: u64) -> Option<i64> {
    if index != Register::None {
        return None;
    }
    let displacement = i64::from(displacement as u32 as i32);
    match base {
        Register::ESP => state.esp.map(|esp| esp + displacement),
        Register::EBP => state.ebp.map(|ebp| ebp + displacement),
        _ => None,
    }
}

/// The MSVC stack probe, `_alloca_probe` / `__chkstk` (chkstk.asm): it
/// moves the stack pointer down by EAX bytes, touching each page, and
/// returns. Compared byte for byte, with an optional `bnd` prefix on the
/// branch and the return.
const PROBE: [u8; 40] = [
    0x51, // push ecx
    0x8d, 0x4c, 0x24, 0x04, // lea ecx, [esp+4]
    0x2b, 0xc8, // sub ecx, eax
    0x1b, 0xc0, // sbb eax, eax
    0xf7, 0xd0, // not eax
    0x23, 0xc8, // and ecx, eax
    0x8b, 0xc4, // mov eax, esp
    0x25, 0x00, 0xf0, 0xff, 0xff, // and eax, 0FFFFF000h
    0x3b, 0xc8, // cmp ecx, eax
    0x72, 0x0a, // jb cs30
    0x8b, 0xc1, // mov eax, ecx
    0x59, // pop ecx
    0x94, // xchg eax, esp
    0x8b, 0x00, // mov eax, [eax]
    0x89, 0x04, 0x24, // mov [esp], eax
    0xc3, // ret
    0x2d, 0x00, 0x10, 0x00, 0x00, // sub eax, 1000h
    0x85, // test [eax], eax (first byte)
];

/// MSVC's `__security_check_cookie`: `cmp ecx, [__security_cookie]`, a
/// `jne` to the failure report, and `ret` (each branch and the return
/// optionally with a `bnd` prefix).
fn is_cookie_check(address: u64, bytes: &[u8]) -> bool {
    let mut decoder = Decoder::with_ip(32, bytes, address, DecoderOptions::NONE);
    let compare = decoder.decode();
    let branch = decoder.decode();
    let ret = decoder.decode();
    compare.code() == Code::Cmp_r32_rm32
        && compare.op0_register() == Register::ECX
        && compare.op1_kind() == OpKind::Memory
        && absolute_operand(&compare).is_some()
        && matches!(branch.code(), Code::Jne_rel8_32 | Code::Jne_rel32_32)
        && ret.code() == Code::Retnd
}

fn is_stack_probe(bytes: &[u8]) -> bool {
    // The `bnd` forms add one F2 byte before the branch and the return,
    // and the branch then skips one byte more.
    let mut bnd = Vec::with_capacity(PROBE.len() + 2);
    bnd.extend_from_slice(&PROBE[..22]);
    bnd.extend_from_slice(&[0xf2, 0x72, 0x0b]);
    bnd.extend_from_slice(&PROBE[24..33]);
    bnd.extend_from_slice(&[0xf2, 0xc3]);
    bnd.extend_from_slice(&PROBE[34..]);
    bytes.starts_with(&PROBE) || bytes.starts_with(&bnd[..PROBE.len()])
}

// ---------------------------------------------------------------------------
// The stack walk
// ---------------------------------------------------------------------------

/// The state the walk follows at one instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct State {
    /// The stack pointer, relative to its value at entry.
    esp: Option<i64>,
    /// The frame pointer, when it holds an entry-relative stack address.
    ebp: Option<i64>,
    /// The frame pointer the last PUSHAD saved, which POPAD restores
    /// (`None` when no PUSHAD is open on every path).
    pushad_ebp: Option<Option<i64>>,
    /// Registers that may still hold their value from entry (bit per
    /// [`REGISTERS`] entry).
    entry: u8,
    /// The function is one of a Delphi image; the three fields below are
    /// only followed there.
    delphi: bool,
    /// Registers that hold their entry value on every path.
    same: u8,
    /// Where EAX, ECX and EDX were pushed with their entry value, relative to
    /// the entry stack pointer, while the word is still theirs.
    saved: [Option<i64>; 3],
    /// EAX, ECX and EDX whose pushed entry value was used: passed to a call
    /// or loaded back. Restoring the register is no use.
    used: u8,
    /// Bytes of each register written on every path, by [`byte_mask`]: a
    /// read of only those bytes reads no entry value. `mov cl, ...` marks
    /// the low byte, `mov ch, ...` the high one, `mov cx, ...` both.
    written_bytes: [u8; 8],
    /// The import slot each register was loaded from on every path, and
    /// the address of the load.
    slots: [Option<(u64, u64)>; 8],
}

impl State {
    fn entry(delphi: bool) -> Self {
        Self {
            esp: Some(0),
            ebp: None,
            pushad_ebp: None,
            entry: 0xff,
            delphi,
            same: 0xff,
            saved: [None; 3],
            used: 0,
            written_bytes: [0; 8],
            slots: [None; 8],
        }
    }

    /// The join of two states, and whether their stack pointers are both
    /// known and differ.
    fn join(&self, other: &Self) -> (Self, bool) {
        let conflict = matches!((self.esp, other.esp), (Some(a), Some(b)) if a != b);
        let same = |a: Option<i64>, b: Option<i64>| if a == b { a } else { None };
        let mut slots = [None; 8];
        let mut written_bytes = [0; 8];
        for index in 0..8 {
            if self.slots[index] == other.slots[index] {
                slots[index] = self.slots[index];
            }
            written_bytes[index] = self.written_bytes[index] & other.written_bytes[index];
        }
        (
            Self {
                esp: same(self.esp, other.esp),
                ebp: same(self.ebp, other.ebp),
                pushad_ebp: if self.pushad_ebp == other.pushad_ebp {
                    self.pushad_ebp
                } else {
                    None
                },
                entry: self.entry | other.entry,
                delphi: self.delphi,
                same: self.same & other.same,
                saved: std::array::from_fn(|index| {
                    self.saved[index].filter(|_| self.saved[index] == other.saved[index])
                }),
                used: self.used | other.used,
                written_bytes,
                slots,
            },
            conflict,
        )
    }
}

/// How a call changes the stack pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallStep {
    /// The stack pointer after the call is the one before it plus this
    /// (the bytes the callee pops; -4 for a call to the next instruction).
    Pops(i64),
    /// As `Pops`, for a callee that leaves these volatile registers (by
    /// [`REGISTERS`] bit) as they were on some path to its return.
    Keeps { pops: Option<i64>, registers: u8 },
    /// A frame helper: the stack pointer after the call is the one before
    /// it plus `esp`, the frame pointer that plus `ebp` (unknown for `None`).
    Frame { esp: i64, ebp: Option<i64> },
    /// The stack pointer after the call is not known to the walk.
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExitKind {
    Return(u16),
    TailImport(u64),
    TailDirect(u64),
    Unresolved,
}

#[derive(Debug, Clone, Copy)]
struct Exit {
    kind: ExitKind,
    esp: Option<i64>,
    /// [`State::same`] at the exit.
    same: u8,
}

#[derive(Debug, Default)]
struct Report {
    /// [`State::used`] on any path.
    used: u8,
    exits: Vec<Exit>,
    /// Paths that join disagree about a known stack pointer.
    conflict: bool,
    /// The depth became unknown at something other than a call.
    lost: bool,
    /// A block no path reached: its reads were never seen.
    unreached: bool,
    /// Returns found, by address, with the stack pointer there.
    returns: BTreeMap<u64, Option<i64>>,
}

/// A prologue loop that moves the stack pointer a fixed number of times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClearingLoop {
    /// Bytes one turn pushes.
    pub bytes: u32,
    /// Turns, at least one.
    pub count: u32,
}

/// The loops with which Delphi's prologue clears its locals (`mov ecx, N`,
/// then `push 0; push 0; dec ecx; jnz`, or one push a turn) or touches the
/// pages of a large frame (`mov eax, N`, then `add esp, -0xffc; push eax;
/// dec eax; jnz`), by the address of the loop's block. The bytes of the
/// block are exactly those, and its only other predecessor ends with the
/// `mov` that sets the count.
pub(crate) fn clearing_loops(graph: &FunctionGraph) -> HashMap<u64, ClearingLoop> {
    let mut loops = HashMap::new();
    for block in &graph.blocks {
        if !matches!(block.instructions.len(), 3 | 4) {
            continue;
        }
        let code: String = block
            .instructions
            .iter()
            .map(|record| record.bytes.as_str().to_owned())
            .collect();
        let (bytes, counter) = match code.as_str() {
            "6a006a004975f9" => (8, Code::Mov_r32_imm32),
            "6a004975fb" => (4, Code::Mov_r32_imm32),
            "81c404f0ffff504875f6" => (0x1000, Code::Mov_r32_imm32),
            _ => continue,
        };
        let register = if bytes == 0x1000 {
            Register::EAX
        } else {
            Register::ECX
        };
        let mut before = graph
            .blocks
            .iter()
            .filter(|other| other.start != block.start && other.successors.contains(&block.start));
        let (Some(previous), None) = (before.next(), before.next()) else {
            continue;
        };
        let Some(set) = previous.instructions.last().and_then(decode) else {
            continue;
        };
        let count = set.immediate32();
        if set.code() == counter
            && set.op0_register() == register
            && (1..=0x10_0000).contains(&count)
        {
            loops.insert(block.start, ClearingLoop { bytes, count });
        }
    }
    loops
}

/// Where a Delphi constructor's stack moves are taken to happen, so that its
/// paths agree about the depth.
///
/// A constructor called with DL set creates the object itself, under an
/// exception frame of 16 bytes only that path has:
///
/// ```text
///     test dl, dl; je L; add esp, -16; call @ClassCreate
/// L:  ...
///     test bl, bl; je M; call @AfterConstruction; pop fs:[0]; add esp, 12
/// M:  ...
/// ```
///
/// Reserving the 16 bytes before the first `je`, and releasing them at `M`,
/// on both paths gives each access the place it has on the path that made
/// the frame. The other path finds the same words 16 bytes higher, and
/// between `L` and `M` it reads only what it pushed there itself.
#[derive(Debug, Default)]
struct ConstructorFrame {
    /// The `test` before the first `je`: 16 bytes are reserved after it.
    reserve: HashSet<u64>,
    /// `M`: they are released before its first instruction. With the
    /// `add esp, 12` that did it.
    release: HashMap<u64, u64>,
    /// The three instructions that no longer move the stack pointer.
    still: HashSet<u64>,
}

const CONSTRUCTOR_FRAME: i64 = 16;

/// The exception frame of a constructor, when both its ends are there and no
/// other path leads between a branch and where its two ways meet.
fn constructor_frame(graph: &FunctionGraph) -> ConstructorFrame {
    let mut frame = ConstructorFrame::default();
    let into = |start: u64| -> Vec<u64> {
        graph
            .blocks
            .iter()
            .filter(|block| block.successors.contains(&start))
            .map(|block| block.start)
            .collect()
    };
    // The block that skips `arm`, and where the two meet again.
    let around = |arm: &crate::analysis::Block| {
        let &[meet] = arm.successors.as_slice() else {
            return None;
        };
        let &[before] = into(arm.start).as_slice() else {
            return None;
        };
        let before = graph.blocks.iter().find(|block| block.start == before)?;
        let mut ways = into(meet);
        ways.sort_unstable();
        let mut expected = vec![arm.start, before.start];
        expected.sort_unstable();
        (before.successors.len() == 2 && before.successors.contains(&meet) && ways == expected)
            .then_some((before, meet))
    };
    for block in &graph.blocks {
        let texts: Vec<_> = block
            .instructions
            .iter()
            .map(|record| record.bytes.as_str())
            .collect();
        let code: Vec<&str> = texts.iter().map(|text| &**text).collect();
        match code.as_slice() {
            ["83c4f0", call] if call.starts_with("e8") => {
                let Some((before, _)) = around(block) else {
                    continue;
                };
                if let [.., test, _] = before.instructions.as_slice()
                    && &*test.bytes.as_str() == "84d2"
                {
                    frame.reserve.insert(test.address);
                    frame.still.insert(block.instructions[0].address);
                }
            }
            [.., "648f0500000000", "83c40c"] => {
                let Some((_, meet)) = around(block) else {
                    continue;
                };
                let count = block.instructions.len();
                frame
                    .release
                    .insert(meet, block.instructions[count - 1].address);
                for record in &block.instructions[count - 2..] {
                    frame.still.insert(record.address);
                }
            }
            _ => {}
        }
    }
    if frame.reserve.len() != 1 || frame.release.is_empty() {
        return ConstructorFrame::default();
    }
    frame
}

/// Whether the function is `@ClassCreate`, by the code that fills the
/// exception frame its caller, a constructor, made room for: it keeps ECX and
/// EDX, and reads EBP only to save it there.
fn is_class_create(graph: &FunctionGraph) -> bool {
    let code: String = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .map(|record| record.bytes.as_str().to_owned())
        .collect();
    code.starts_with("52515384d2")
        && code
            .split_once("31d28d4c2410648b1a8919896908c74104")
            .is_some_and(|(_, rest)| rest.get(8..) == Some("89410c64890a5b595ac3"))
}

/// Whether the code is Delphi's @RaiseExcept: it pops the return address
/// into EDX, pushes the registers and the exception frame of the run-time
/// library, and jumps through an import slot. Its bytes up to that slot.
fn is_raise(graph: &FunctionGraph) -> bool {
    let mut records: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .collect();
    records.sort_by_key(|record| record.address);
    let code: String = records
        .iter()
        .map(|record| record.bytes.as_str().to_owned())
        .collect();
    raises_from_start(&code)
}

/// The hex of the @RaiseExcept body, from its `pop edx` to `jmp [slot]`
/// (the slot's address is left out).
pub(crate) const RAISE_BODY: &str = "5a54555756535052546a076a0168defaed0e52ff25";

/// Whether code in hex is @RaiseExcept from its first byte: the body, or the
/// check for a nil object before it (`or eax,eax; jne; mov eax,0xd8; call`).
pub(crate) fn raises_from_start(hex: &str) -> bool {
    hex.starts_with(RAISE_BODY)
        || hex
            .strip_prefix("09c0750ab8d8000000e8")
            .and_then(|rest| rest.get(8..))
            .is_some_and(|rest| rest.starts_with(RAISE_BODY))
}

/// Follow the stack pointer, the frame pointer, entry values and loaded
/// import slots over the graph from its entry. `call_step` says what each
/// call does to the stack pointer; `visit` sees every instruction with the
/// state before it, the last time with the final one.
fn walk(
    graph: &FunctionGraph,
    delphi: bool,
    call_step: &mut dyn FnMut(&InstructionRecord, &Instruction, &State) -> CallStep,
    visit: &mut dyn FnMut(&InstructionRecord, &Instruction, &State),
    is_slot: &dyn Fn(u64) -> bool,
) -> Report {
    let mut report = Report::default();
    let starts: HashMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.start, index))
        .collect();
    let Some(&entry) = starts.get(&graph.entry) else {
        report.conflict = true;
        return report;
    };
    let decoded: Vec<Vec<Option<Instruction>>> = graph
        .blocks
        .iter()
        .map(|block| block.instructions.iter().map(decode).collect())
        .collect();
    let loops = if delphi {
        clearing_loops(graph)
    } else {
        HashMap::new()
    };
    let constructor = if delphi {
        constructor_frame(graph)
    } else {
        ConstructorFrame::default()
    };
    let mut factory = InstructionInfoFactory::new();
    let mut states: Vec<Option<State>> = vec![None; graph.blocks.len()];
    states[entry] = Some(State::entry(delphi));
    let mut work = vec![entry];
    let mut exits: BTreeMap<u64, Exit> = BTreeMap::new();
    // Each block's state can only lose information, a bounded number of
    // times; the bound guards the loop all the same.
    let mut budget = graph.blocks.len().saturating_mul(64).max(1024);
    while let Some(block_index) = work.pop() {
        if budget == 0 {
            report.conflict = true;
            break;
        }
        budget -= 1;
        let block = &graph.blocks[block_index];
        let Some(mut state) = states[block_index].clone() else {
            continue;
        };
        let mut last: Option<(&InstructionRecord, Instruction)> = None;
        for (record, instruction) in block.instructions.iter().zip(&decoded[block_index]) {
            let Some(instruction) = instruction else {
                // An instruction that does not decode: nothing is known
                // after it.
                report.lost = true;
                state.esp = None;
                state.ebp = None;
                state.slots = [None; 8];
                last = None;
                continue;
            };
            if constructor.release.contains_key(&record.address) {
                state.esp = state.esp.map(|esp| esp + CONSTRUCTOR_FRAME);
            }
            visit(record, instruction, &state);
            let step = if matches!(
                instruction.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                Some(call_step(record, instruction, &state))
            } else {
                None
            };
            if instruction.flow_control() == FlowControl::Return && record.flow != "branch" {
                let kind = match instruction.code() {
                    Code::Retnd => ExitKind::Return(0),
                    Code::Retnd_imm16 => ExitKind::Return(instruction.immediate16()),
                    _ => ExitKind::Unresolved,
                };
                exits.insert(
                    record.address,
                    Exit {
                        kind,
                        esp: state.esp,
                        same: state.same,
                    },
                );
                report.returns.insert(record.address, state.esp);
            }
            let known = state.esp.is_some();
            let still = constructor
                .still
                .contains(&record.address)
                .then_some(state.esp);
            transfer(
                &mut factory,
                &mut state,
                instruction,
                step,
                is_slot,
                record.address,
            );
            if let Some(esp) = still {
                state.esp = esp;
            }
            if constructor.reserve.contains(&record.address) {
                state.esp = state.esp.map(|esp| esp - CONSTRUCTOR_FRAME);
            }
            report.lost |= known && step.is_none() && state.esp.is_none();
            report.used |= state.used;
            last = Some((record, *instruction));
        }
        // A jump that leaves the graph: a tail call.
        if let Some((record, instruction)) = &last
            && matches!(
                instruction.flow_control(),
                FlowControl::UnconditionalBranch | FlowControl::IndirectBranch
            )
            && !block
                .successors
                .iter()
                .any(|successor| starts.contains_key(successor))
        {
            let kind = if let Some(slot) = absolute_slot(instruction) {
                ExitKind::TailImport(slot)
            } else if instruction.op0_kind() == OpKind::NearBranch32 {
                ExitKind::TailDirect(instruction.near_branch_target())
            } else if record.pe_import.is_some() {
                ExitKind::TailImport(
                    record
                        .pe_import
                        .as_ref()
                        .map_or(0, |import| import.use_site.slot_address),
                )
            } else {
                ExitKind::Unresolved
            };
            // The stack pointer before the jump: the jump does not move it.
            exits.insert(
                record.address,
                Exit {
                    kind,
                    esp: state.esp,
                    same: state.same,
                },
            );
        }
        // A clearing loop is followed once, with what all its turns push.
        let turns = loops.get(&block.start);
        if let Some(clearing) = turns {
            state.esp = state
                .esp
                .map(|esp| esp - i64::from(clearing.bytes) * i64::from(clearing.count - 1));
        }
        for successor in &block.successors {
            if turns.is_some() && *successor == block.start {
                continue;
            }
            let Some(&next) = starts.get(successor) else {
                continue;
            };
            let joined = match &states[next] {
                None => Some(state.clone()),
                Some(existing) => {
                    let (joined, conflict) = existing.join(&state);
                    report.conflict |= conflict;
                    (joined != *existing).then_some(joined)
                }
            };
            if let Some(joined) = joined {
                states[next] = Some(joined);
                work.push(next);
            }
        }
    }
    report.unreached = states.iter().any(Option::is_none);
    report.exits = exits.into_values().collect();
    report
}

/// The register a pop gives back the entry value it was pushed with. So does
/// `mov eax, [ebp - 4]` after the loop that touched the pages of a large
/// frame: Delphi keeps EAX there whether it is an argument or not.
fn restored_register(state: &State, instruction: &Instruction) -> Option<usize> {
    if state.delphi
        && instruction.code() == Code::Mov_r32_rm32
        && instruction.op0_register() == Register::EAX
        && instruction.memory_base() == Register::EBP
        && instruction.memory_index() == Register::None
        && state.esp.is_some_and(|esp| esp <= -0x1000)
        && let (Some(ebp), Some(slot)) = (state.ebp, state.saved[0])
        && slot == ebp - 4
        && instruction.memory_displacement32() as i32 == -4
    {
        return Some(0);
    }
    if instruction.code() != Code::Pop_r32 {
        return None;
    }
    let index = index_of(instruction.op0_register()).filter(|index| *index < 3)?;
    (state.saved[index].is_some() && state.saved[index] == state.esp).then_some(index)
}

/// Follow the pushed entry values of EAX, ECX and EDX through one instruction
/// of a Delphi function: [`State::saved`] and [`State::used`].
///
/// Delphi makes room for one local with `push ecx`, so a pushed ECX counts
/// only when a call is known to take the word or something loads it. It never
/// does that with EAX or EDX.
fn follow_saved(
    factory: &mut InstructionInfoFactory,
    state: &mut State,
    instruction: &Instruction,
    step: Option<CallStep>,
) {
    const ECX_INDEX: usize = 1;
    if let (Some(step), Some(esp)) = (step, state.esp) {
        let pops = match step {
            CallStep::Pops(pops) => Some(pops),
            CallStep::Keeps { pops, .. } => pops,
            CallStep::Frame { .. } => Some(0),
            CallStep::Unknown => None,
        };
        for index in 0..3 {
            let Some(slot) = state.saved[index] else {
                continue;
            };
            let taken = match pops {
                Some(pops) => slot >= esp && slot < esp + pops,
                None => index != ECX_INDEX && slot >= esp,
            };
            if taken {
                state.used |= 1 << index;
                state.saved[index] = None;
            }
        }
        return;
    }
    if restored_register(state, instruction).is_some() {
        return;
    }
    let popped = (instruction.code() == Code::Pop_r32)
        .then_some(state.esp)
        .flatten();
    let stack_only = matches!(
        instruction.mnemonic(),
        Mnemonic::Pop | Mnemonic::Popad | Mnemonic::Ret | Mnemonic::Leave | Mnemonic::Push
    );
    let accesses: Vec<(i64, bool, bool)> = factory
        .info(instruction)
        .used_memory()
        .iter()
        .filter_map(|memory| {
            let offset = frame_offset(state, memory.base(), memory.index(), memory.displacement())?;
            let reads = !matches!(memory.access(), OpAccess::Write | OpAccess::CondWrite);
            let writes = !matches!(memory.access(), OpAccess::Read | OpAccess::CondRead);
            Some((offset, reads, writes))
        })
        .collect();
    for index in 0..3 {
        let Some(slot) = state.saved[index] else {
            continue;
        };
        for &(offset, reads, writes) in &accesses {
            if !(offset..offset + 4).contains(&slot) {
                continue;
            }
            if reads && !stack_only || popped == Some(slot) && index != ECX_INDEX {
                state.used |= 1 << index;
            }
            if writes || popped == Some(slot) {
                state.saved[index] = None;
            }
        }
    }
    if instruction.code() == Code::Push_r32
        && let Some(index) = index_of(instruction.op0_register())
        && index < 3
        && state.same & (1 << index) != 0
    {
        state.saved[index] = state.esp.map(|esp| esp - 4);
    }
}

/// The state after one instruction.
fn transfer(
    factory: &mut InstructionInfoFactory,
    state: &mut State,
    instruction: &Instruction,
    step: Option<CallStep>,
    is_slot: &dyn Fn(u64) -> bool,
    address: u64,
) {
    if state.delphi {
        follow_saved(factory, state, instruction, step);
    }
    let restored = restored_register(state, instruction);
    let info = factory.info(instruction);
    // Entry values and loaded slots of the registers written.
    let mut written: u8 = 0;
    let mut partly: u8 = 0;
    for used in info.used_registers() {
        let Some(index) = index_of(used.register()) else {
            continue;
        };
        match used.access() {
            OpAccess::Write | OpAccess::ReadWrite => {
                if used.register().size() == 4 {
                    written |= 1 << index;
                } else {
                    partly |= 1 << index;
                    state.written_bytes[index] |= byte_mask(used.register());
                }
            }
            OpAccess::CondWrite | OpAccess::ReadCondWrite => partly |= 1 << index,
            _ => {}
        }
    }
    if let Some(index) = reads_not_counted(instruction)
        && instruction.mnemonic() == Mnemonic::Mov
    {
        // `mov edi, edi` changes nothing.
        written &= !(1 << index);
    }
    if let Some(step) = step {
        written |= VOLATILE;
        if let CallStep::Keeps { registers, .. } = step {
            written &= !(VOLATILE & registers);
        }
    }
    state.entry &= !written;
    if state.delphi {
        state.same &= !(written | partly);
    }
    for index in 0..8 {
        if written & (1 << index) != 0 {
            // No byte of the entry value is left on this path. The mask
            // must say so too: paths join it with AND, and a partly
            // written path on the other side would otherwise restore a
            // byte that this path overwrote whole.
            state.written_bytes[index] = 0b1111;
        }
        if (written | partly) & (1 << index) != 0 {
            state.slots[index] = None;
        }
    }
    if let Some(index) = restored {
        state.entry |= 1 << index;
        state.same |= 1 << index;
        state.written_bytes[index] = 0;
        state.saved[index] = None;
    }
    if instruction.mnemonic() == Mnemonic::Mov
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Memory
        && let Some(index) = index_of(instruction.op0_register())
        && instruction.op0_register().size() == 4
        && let Some(slot) = absolute_operand(instruction)
        && is_slot(slot)
    {
        state.slots[index] = Some((slot, address));
    }

    // The stack and frame pointers.
    let esp_before = state.esp;
    let ebp_before = state.ebp;
    if let Some(step) = step {
        state.esp = match step {
            CallStep::Pops(pops) => esp_before.map(|esp| esp + pops),
            CallStep::Keeps { pops, .. } => esp_before.zip(pops).map(|(esp, pops)| esp + pops),
            CallStep::Frame { esp, ebp } => {
                state.ebp = ebp.and_then(|ebp| esp_before.map(|before| before + ebp));
                esp_before.map(|before| before + esp)
            }
            CallStep::Unknown => None,
        };
        return;
    }
    match instruction.mnemonic() {
        Mnemonic::Leave => {
            state.esp = ebp_before.map(|ebp| ebp + 4);
            state.ebp = None;
            return;
        }
        Mnemonic::Enter => {
            if instruction.immediate8_2nd() == 0 {
                let frame = esp_before.map(|esp| esp - 4);
                state.ebp = frame;
                state.esp = frame.map(|frame| frame - i64::from(instruction.immediate16()));
            } else {
                state.esp = None;
                state.ebp = None;
            }
            return;
        }
        _ => {}
    }
    // `push esp` only reads it.
    let pushes = state.delphi && instruction.mnemonic() == Mnemonic::Push;
    let destination =
        (instruction.op_count() > 0 && instruction.op0_kind() == OpKind::Register && !pushes)
            .then(|| instruction.op0_register());
    let writes_esp = written & (1 << ESP) != 0 || partly & (1 << ESP) != 0;
    let writes_ebp = written & (1 << 5) != 0 || partly & (1 << 5) != 0;
    let explicit_esp = destination == Some(Register::ESP) && writes_esp;
    let explicit_ebp = destination == Some(Register::EBP) && writes_ebp;
    let source_register =
        (instruction.op1_kind() == OpKind::Register).then(|| instruction.op1_register());
    let immediate = match instruction.op1_kind() {
        OpKind::Immediate8to32 | OpKind::Immediate32 | OpKind::Immediate8 => {
            Some(i64::from(instruction.immediate(1) as i32))
        }
        _ => None,
    };
    let lea_base = |state_esp: Option<i64>, state_ebp: Option<i64>| {
        if instruction.mnemonic() != Mnemonic::Lea || instruction.memory_index() != Register::None {
            return None;
        }
        let displacement = i64::from(instruction.memory_displacement32() as i32);
        match instruction.memory_base() {
            Register::ESP => state_esp.map(|esp| esp + displacement),
            Register::EBP => state_ebp.map(|ebp| ebp + displacement),
            _ => None,
        }
    };
    if explicit_esp {
        state.esp = match (instruction.mnemonic(), source_register, immediate) {
            (Mnemonic::Add, None, Some(value)) => esp_before.map(|esp| esp + value),
            (Mnemonic::Sub, None, Some(value)) => esp_before.map(|esp| esp - value),
            (Mnemonic::Mov, Some(Register::EBP), _) => ebp_before,
            (Mnemonic::Lea, _, _) => lea_base(esp_before, ebp_before),
            _ => None,
        };
    } else if writes_esp {
        // Pushes, pops and the other implicit stack operations. A pop of
        // ESP itself replaces it.
        let increment = i64::from(instruction.stack_pointer_increment());
        state.esp = if increment != 0 && destination != Some(Register::ESP) {
            esp_before.map(|esp| esp + increment)
        } else {
            None
        };
    }
    if explicit_ebp {
        state.ebp = match (instruction.mnemonic(), source_register, immediate) {
            (Mnemonic::Mov, Some(Register::ESP), _) => esp_before,
            (Mnemonic::Lea, _, _) => lea_base(esp_before, ebp_before),
            (Mnemonic::Add, None, Some(value)) => ebp_before.map(|ebp| ebp + value),
            (Mnemonic::Sub, None, Some(value)) => ebp_before.map(|ebp| ebp - value),
            _ => None,
        };
    } else if writes_ebp {
        state.ebp = None;
    }
    match instruction.code() {
        Code::Pushad if state.delphi => state.pushad_ebp = Some(ebp_before),
        Code::Popad if state.delphi => state.ebp = state.pushad_ebp.take().flatten(),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Imports
// ---------------------------------------------------------------------------

fn noreturn_import(import: &PeImportTarget) -> bool {
    use crate::decompile::protos::{self, Family, NoReturn};

    import.name.as_ref().is_some_and(|name| {
        crate::analysis::is_noreturn_name(&name.text, false)
            || protos::lookup(Family::Windows, Some(&import.library.text), &name.text)
                .is_some_and(|found| found.prototype.noreturn() == NoReturn::Never)
    })
}

/// What an import's name or prototype says about calls to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImportEvidence {
    pub kind: I386Kind,
    pub pops: u16,
    pub words: Option<u8>,
    pub basis: I386Basis,
}

/// The convention of calls to an import, from an `@N` decoration of its
/// name or its declared prototype.
pub(crate) fn import_evidence(import: &PeImportTarget) -> Result<ImportEvidence, String> {
    let Some(name) = import.name.as_ref().map(|name| name.text.as_str()) else {
        return Err("an import by ordinal has no prototype".to_owned());
    };
    let name = name.strip_prefix("__imp_").unwrap_or(name);
    // `@name@N`: __fastcall, N bytes of arguments, the first two dwords
    // in ECX and EDX.
    if let Some(rest) = name.strip_prefix('@')
        && let Some((_, bytes)) = rest.rsplit_once('@')
        && let Ok(bytes) = bytes.parse::<u16>()
    {
        if bytes > 8 || bytes % 4 != 0 {
            return Err(format!(
                "fastcall import {name}: which of its {bytes} argument bytes are on the stack is not known"
            ));
        }
        return Ok(ImportEvidence {
            kind: I386Kind::Fastcall,
            pops: 0,
            words: Some(0),
            basis: I386Basis::Decoration,
        });
    }
    // `_name@N` / `name@N`: __stdcall.
    if let Some((_, bytes)) = name.rsplit_once('@')
        && !bytes.is_empty()
        && bytes.len() <= 5
        && bytes.bytes().all(|byte| byte.is_ascii_digit())
        && let Ok(bytes) = bytes.parse::<u16>()
        && bytes % 4 == 0
    {
        return Ok(ImportEvidence {
            kind: I386Kind::Stdcall,
            pops: bytes,
            words: u8::try_from(bytes / 4).ok(),
            basis: I386Basis::Decoration,
        });
    }
    use crate::decompile::abi::DeclaredConvention;
    let Some(lookup) = crate::decompile::protos::lookup(
        crate::decompile::protos::Family::Windows,
        Some(&import.library.text),
        name,
    ) else {
        return Err(format!("import {name} has no decoration or prototype"));
    };
    let prototype = lookup.prototype;
    if prototype.is_unprototyped() {
        return Err(format!("import {name} is declared without parameters"));
    }
    let bytes = prototype.stdcall_argument_bytes();
    match (prototype.convention(), prototype.is_variadic()) {
        (DeclaredConvention::C, true) => Ok(ImportEvidence {
            kind: I386Kind::Cdecl,
            pops: 0,
            words: None,
            basis: I386Basis::ImportPrototype,
        }),
        (DeclaredConvention::C, false) => Ok(ImportEvidence {
            kind: I386Kind::Cdecl,
            pops: 0,
            words: bytes.and_then(|bytes| u8::try_from(bytes / 4).ok()),
            basis: I386Basis::ImportPrototype,
        }),
        (DeclaredConvention::Stdcall, false) => match bytes {
            Some(bytes) => Ok(ImportEvidence {
                kind: I386Kind::Stdcall,
                pops: u16::try_from(bytes).map_err(|_| "too many argument bytes".to_owned())?,
                words: u8::try_from(bytes / 4).ok(),
                basis: I386Basis::ImportPrototype,
            }),
            None => Err(format!(
                "stdcall import {name}: a parameter's stack size is not known"
            )),
        },
        (convention, _) => Err(format!(
            "import {name} is declared {}, which is not modeled",
            convention.name()
        )),
    }
}

// ---------------------------------------------------------------------------
// Modeling calls (IR)
// ---------------------------------------------------------------------------

/// The opaque reason a call keeps when its convention is not fixed.
fn unmodeled(reason: impl Into<String>) -> Effect {
    Effect::Opaque {
        reason: format!("32-bit call stack effect is not known: {}", reason.into()),
    }
}

/// Model the calls of a lifted PE i386 function (see the module
/// documentation). `blocks` are the lifted blocks of `graph`, one
/// instruction per record.
pub(crate) fn model_calls(
    graph: &FunctionGraph,
    blocks: &mut [IrBlock],
    schema_version: u32,
) -> usize {
    model_calls_without(graph, blocks, schema_version, &HashSet::new(), true)
}

/// [`model_calls`], with the calls at `opaque` not composed from the code of
/// their callee, and with or without the classes objects are found to have.
fn model_calls_without(
    graph: &FunctionGraph,
    blocks: &mut [IrBlock],
    schema_version: u32,
    opaque: &HashSet<u64>,
    methods: bool,
) -> usize {
    if graph.format != "pe" || graph.blocks.len() != blocks.len() {
        return 0;
    }
    let callees = callee_summaries(graph);
    let mut decisions: HashMap<u64, Result<Decision, String>> = HashMap::new();
    let delphi = callees.get(&DELPHI_MARKER).is_some_and(|own| own.delphi);
    // The constants the pushes right before each call left at the call's
    // stack pointer, by offset.
    let mut pushed: HashMap<u64, Vec<(i64, u32)>> = HashMap::new();
    for (block, lifted) in graph.blocks.iter().zip(blocks.iter()) {
        if block.instructions.len() != lifted.instructions.len() {
            return 0;
        }
        for (index, (record, instruction)) in block
            .instructions
            .iter()
            .zip(&lifted.instructions)
            .enumerate()
        {
            let target = match instruction.effects.as_slice() {
                [Effect::Call { target }, Effect::Opaque { .. }]
                    if instruction.status == LiftStatus::Partial =>
                {
                    target
                }
                _ => continue,
            };
            let next = instruction
                .address
                .wrapping_add(u64::from(instruction.size));
            if matches!(target, ControlTarget::Direct { address } if *address == next) {
                // A call to the next instruction pushes its address: it is
                // no call, and stays as it is.
                continue;
            }
            let cleanup = caller_cleanup(graph, block, index)
                .filter(|_| !(delphi && pops_its_own(graph, block, index)));
            let returns = index + 1 < block.instructions.len() || !block.successors.is_empty();
            // A frame helper no convention describes: its effect is
            // composed from its code instead.
            let straight = match target {
                ControlTarget::Direct { address }
                    if record.pe_import.is_none() && !opaque.contains(&record.address) =>
                {
                    callees
                        .get(address)
                        .filter(|callee| {
                            !callee.probe && (callee.pops.is_err() || callee.other.is_some())
                        })
                        .and_then(|callee| callee.straight.clone())
                        .map(|code| (*address, code))
                }
                _ => None,
            };
            let methods = callees
                .get(&record.address)
                .and_then(|call| call.method)
                .filter(|_| delphi && methods)
                .filter(|key| {
                    // A class unknown: the event's setup must be the one it takes.
                    let unknown = key >> 48 == 4 && key >> 8 & 1 == 0;
                    !unknown || event_setup_agrees(block, index, (key & 0xff) as u8)
                })
                .filter(|key| {
                    // The evidence comes from types that may be unrelated: the
                    // registers the methods take (ECX, EDX, else EAX) must be set
                    // up. Methods that take only EAX get EDX holding the table.
                    if key >> 48 != 5 {
                        return true;
                    }
                    let Some(summary) = callees.get(key) else {
                        return false;
                    };
                    let taken = if summary.ecx {
                        3
                    } else if summary.edx {
                        2
                    } else if summary.eax {
                        1
                    } else {
                        0
                    };
                    prepared_registers(block, index).0 >= taken
                })
                .and_then(|key| Some((key, callees.get(&key)?)));
            if let Some((key, reached)) = methods
                && let Ok(call) = decide(
                    &ControlTarget::Direct { address: key },
                    record,
                    &callees,
                    None,
                    true,
                )
            {
                let basis = match (key >> 48, key >> 8 & 1) {
                    (3, _) => I386Basis::NumberedMethods,
                    (5, _) => I386Basis::ObjectMethods,
                    (4, _) if key >> 9 & 1 == 1 => I386Basis::Interface,
                    (4, 1) => I386Basis::EventType,
                    (4, _) => I386Basis::EventTypes,
                    _ => I386Basis::ClassMethods,
                };
                decisions.insert(
                    record.address,
                    Ok(Decision::Call(I386Call {
                        keeps: reached.kept & SPOILED,
                        narrow: reached.narrow(),
                        x87: reached.x87,
                        floats: reached.floats,
                        basis,
                        ..call
                    })),
                );
                continue;
            }
            let decision = match straight {
                Some((entry, code)) if returns => Ok(Decision::Inline(entry, code)),
                _ => match counted_words(target, &callees, block, index) {
                    Some(words) => Ok(Decision::Call(I386Call {
                        keeps: 0,
                        narrow: 0,
                        x87: None,
                        x87_base: 0,
                        floats: 0,
                        kind: I386Kind::Register2,
                        callee_pops: u16::from(words) * 4,
                        stack_words: Some(words),
                        basis: I386Basis::CalleeCode,
                    })),
                    None => decide(target, record, &callees, cleanup, returns).map(Decision::Call),
                },
            };
            if matches!(decision, Ok(Decision::Inline(..))) {
                pushed.insert(record.address, pushes_before(block, index));
            }
            let decision = match (decision, target) {
                (Ok(Decision::Call(call)), ControlTarget::Direct { address }) if delphi => {
                    Ok(Decision::Call(I386Call {
                        keeps: callees
                            .get(address)
                            .map_or(0, |callee| callee.kept & (0b110 | SPOILED)),
                        narrow: callees.get(address).map_or(0, CalleeStack::narrow),
                        x87: callees.get(address).and_then(|callee| callee.x87),
                        floats: callees.get(address).map_or(0, |callee| callee.floats),
                        ..call
                    }))
                }
                (decision, _) => decision,
            };
            decisions.insert(record.address, decision);
        }
    }
    if decisions.is_empty() {
        return 0;
    }
    // On a Delphi image every routine leaves EBX, ESI, EDI and EBP as they
    // were, and a call nothing is known about still removes the arguments
    // pushed for it: first that is assumed, and given up when the stack does
    // not balance with it.
    if delphi {
        let prologue = prologue_blocks(graph);
        let mut cleaned: HashMap<u64, u32> = HashMap::new();
        let mut direct: HashMap<u64, u64> = HashMap::new();
        let mut prepared: HashMap<u64, (u8, u8)> = HashMap::new();
        // What the other calls through the same pointer take.
        let mut others: HashMap<u64, u32> = HashMap::new();
        let mut pointers: HashMap<Through, Vec<u64>> = HashMap::new();
        for block in &graph.blocks {
            for (index, record) in block.instructions.iter().enumerate() {
                if matches!(decisions.get(&record.address), Some(Err(_))) {
                    if let Some(call) = decode(record)
                        && call.op0_kind() == OpKind::NearBranch32
                    {
                        direct.insert(record.address, call.near_branch_target());
                    } else {
                        prepared.insert(record.address, prepared_registers(block, index));
                        let through = goes_through(block, index);
                        pointers.entry(through).or_default().push(record.address);
                        if let Through::Pointer(pointer) = through
                            && let Some(words) =
                                callees.get(&pointer).and_then(|callee| callee.through)
                        {
                            others.insert(record.address, u32::from(words) * 4);
                        }
                    }
                    let pushed = pending_pushes(block, index, prologue.contains(&block.start));
                    let removed = caller_cleanup(graph, block, index)
                        .filter(|_| !pops_its_own(graph, block, index))
                        .map_or(0, u32::from);
                    if let Some(bytes) = pushed.checked_sub(removed) {
                        cleaned.insert(record.address, bytes);
                    }
                }
            }
        }
        let balances = |decisions: &HashMap<u64, Result<Decision, String>>,
                        cleaned: &HashMap<u64, u32>| {
            let trial = walk(
                graph,
                true,
                &mut |record, _, _| match decisions.get(&record.address) {
                    Some(Ok(Decision::Call(call))) if call.kind != I386Kind::StackProbe => {
                        CallStep::Pops(i64::from(call.callee_pops))
                    }
                    Some(Err(_)) => cleaned
                        .get(&record.address)
                        .map_or(CallStep::Unknown, |bytes| CallStep::Pops(i64::from(*bytes))),
                    _ => CallStep::Unknown,
                },
                &mut |_, _, _| {},
                &|_| false,
            );
            !trial.conflict
                && trial
                    .returns
                    .values()
                    .all(|esp| esp.is_none_or(|esp| esp == 0))
        };
        let guess = |decisions: &HashMap<u64, Result<Decision, String>>,
                     mut cleaned: HashMap<u64, u32>| {
            let plain = cleaned.clone();
            let mut carried = cleaned.clone();
            carry_earlier_arguments(graph, decisions, &mut carried);
            let mut both = carried.clone();
            leave_later_arguments(graph, decisions, &mut both);
            leave_later_arguments(graph, decisions, &mut cleaned);
            let shared = share_pushed_words(graph, decisions, true);
            let alone = share_pushed_words(graph, decisions, false);
            // Of those that balance, the first in which the calls through
            // one pointer agree best.
            [plain, carried, cleaned, both, shared, alone]
                .into_iter()
                .filter(|cleaned| balances(decisions, cleaned))
                .min_by_key(|cleaned| {
                    pointers
                        .values()
                        .map(|calls| {
                            let mut counts: Vec<_> =
                                calls.iter().filter_map(|call| cleaned.get(call)).collect();
                            counts.sort_unstable();
                            counts.dedup();
                            counts.len().saturating_sub(1)
                        })
                        .sum::<usize>()
                })
        };
        // First with what the other calls through a pointer show, as if it
        // were known; then without.
        let told = (!others.is_empty())
            .then(|| {
                let mut known = decisions.clone();
                let mut open = cleaned.clone();
                for (&address, &bytes) in &others {
                    open.remove(&address);
                    known.insert(
                        address,
                        Ok(Decision::Call(I386Call {
                            keeps: 0,
                            narrow: 0,
                            x87: None,
                            x87_base: 0,
                            floats: 0,
                            kind: I386Kind::Unresolved,
                            callee_pops: bytes as u16,
                            stack_words: None,
                            basis: I386Basis::PendingPushes,
                        })),
                    );
                }
                let mut found = guess(&known, open)?;
                found.extend(others);
                Some(found)
            })
            .flatten();
        let cleaned = told
            .or_else(|| guess(&decisions, cleaned))
            .unwrap_or_default();
        for (address, bytes) in cleaned {
            let Ok(bytes) = u16::try_from(bytes) else {
                continue;
            };
            let callee = direct.get(&address).and_then(|target| callees.get(target));
            // The registers a direct callee takes are known even when its
            // returns are not; then the pushed words complete its arguments.
            let kind = match callee {
                Some(callee) if callee.ecx => I386Kind::Register3,
                Some(callee) if callee.edx => I386Kind::Register2,
                Some(callee) if callee.eax => I386Kind::Register1,
                Some(_) => I386Kind::Unresolved,
                None => match prepared.get(&address).map(|(count, _)| count) {
                    Some(3) => I386Kind::Register3,
                    Some(2) => I386Kind::Register2,
                    Some(1) => I386Kind::Register1,
                    // No register is set up: a call through a pointer to a
                    // Windows function, or one without arguments.
                    Some(_) => I386Kind::Stdcall,
                    None => I386Kind::Unresolved,
                },
            };
            decisions.insert(
                address,
                Ok(Decision::Call(I386Call {
                    keeps: callee.map_or(0, |callee| callee.kept & SPOILED),
                    narrow: match callee {
                        Some(callee) => callee.narrow(),
                        None => prepared.get(&address).map_or(0, |(_, narrow)| *narrow),
                    },
                    x87: callee.and_then(|callee| callee.x87),
                    x87_base: 0,
                    floats: callee.map_or(0, |callee| callee.floats),
                    kind,
                    callee_pops: bytes,
                    stack_words: (kind != I386Kind::Unresolved)
                        .then(|| u8::try_from(bytes / 4).ok())
                        .flatten(),
                    basis: I386Basis::PendingPushes,
                })),
            );
        }
    }
    // Follow the stack with the modeled calls: every return must find the
    // stack pointer at the return address, and joins must agree. A frame
    // helper's call is composed with what the walk knows at it.
    let mut composed: HashMap<u64, Result<Vec<Effect>, String>> = HashMap::new();
    let report = walk(
        graph,
        delphi,
        &mut |record, instruction, state| match decisions.get(&record.address) {
            Some(Ok(Decision::Call(call))) if call.kind == I386Kind::StackProbe => {
                CallStep::Unknown
            }
            Some(Ok(Decision::Call(call))) => CallStep::Pops(i64::from(call.callee_pops)),
            Some(Ok(Decision::Inline(entry, code))) => {
                let site = inline::CallSite {
                    ebp: state.esp.zip(state.ebp).map(|(esp, ebp)| ebp - esp),
                    pushed: pushed.get(&record.address).cloned().unwrap_or_default(),
                };
                match inline::compose(
                    *entry,
                    code,
                    record.address,
                    record.size,
                    &site,
                    schema_version,
                ) {
                    Ok((effects, esp, ebp)) => {
                        composed.insert(record.address, Ok(effects));
                        CallStep::Frame { esp, ebp }
                    }
                    Err(reason) => {
                        composed.insert(record.address, Err(reason));
                        CallStep::Unknown
                    }
                }
            }
            None if instruction.op0_kind() == OpKind::NearBranch32
                && instruction.near_branch_target() == instruction.next_ip() =>
            {
                CallStep::Pops(-4)
            }
            _ => CallStep::Unknown,
        },
        &mut |_, _, _| {},
        &|_| false,
    );
    // A Delphi helper whose code cannot be composed is a call like another
    // when its returns are understood.
    if delphi && opaque.is_empty() {
        let failed: HashSet<u64> = composed
            .iter()
            .filter(|(_, effects)| effects.is_err())
            .map(|(address, _)| *address)
            .filter(|address| {
                matches!(decisions.get(address), Some(Ok(Decision::Inline(entry, _)))
                    if callees.get(entry).is_some_and(|callee| callee.pops.is_ok()))
            })
            .collect();
        if !failed.is_empty() {
            return model_calls_without(graph, blocks, schema_version, &failed, methods);
        }
    }
    let unbalanced = report
        .returns
        .values()
        .any(|esp| matches!(esp, Some(esp) if *esp != 0));
    let failure = if report.conflict {
        Some("the stack depth disagrees where paths join under the modeled calls")
    } else if unbalanced {
        Some(
            "a return does not find the stack pointer at the return address under the modeled calls",
        )
    } else {
        None
    };
    // The stack says that some object has another class.
    if failure.is_some()
        && decisions.values().any(|decision| {
            matches!(decision, Ok(Decision::Call(call)) if matches!(
                call.basis,
                I386Basis::ClassMethods
                    | I386Basis::EventType
                    | I386Basis::EventTypes
                    | I386Basis::Interface
                    | I386Basis::NumberedMethods
                    | I386Basis::ObjectMethods
            ))
        })
    {
        return model_calls_without(graph, blocks, schema_version, opaque, false);
    }
    let mut exact = 0;
    for lifted in blocks.iter_mut() {
        for instruction in &mut lifted.instructions {
            let Some(decision) = decisions.get(&instruction.address) else {
                continue;
            };
            let [Effect::Call { target }, Effect::Opaque { .. }] = instruction.effects.as_slice()
            else {
                continue;
            };
            let target = target.clone();
            instruction.effects = match (decision, failure) {
                (Ok(_), Some(failure)) => vec![Effect::Call { target }, unmodeled(failure)],
                (Err(reason), _) => vec![Effect::Call { target }, unmodeled(reason.clone())],
                (Ok(Decision::Call(call)), None) => modeled(target, *call),
                (Ok(Decision::Inline(entry, _)), None) => {
                    match composed.get(&instruction.address) {
                        Some(Ok(effects)) => {
                            instruction.status = LiftStatus::Exact;
                            exact += 1;
                            effects.clone()
                        }
                        Some(Err(reason)) => vec![
                            Effect::Call { target },
                            unmodeled(format!(
                                "the frame helper 0x{entry:x} cannot be composed: {reason}"
                            )),
                        ],
                        None => vec![
                            Effect::Call { target },
                            unmodeled(format!("the frame helper 0x{entry:x} is not reached")),
                        ],
                    }
                }
            };
        }
    }
    exact
}

/// The blocks in which the registers a routine saves may still be pushed: the
/// entry block, and those that follow one that ends in the loop that touches
/// or clears a large frame, with no call before them.
fn prologue_blocks(graph: &FunctionGraph) -> HashSet<u64> {
    let mut blocks: Vec<&crate::analysis::Block> = graph
        .blocks
        .iter()
        .filter(|block| block.start >= graph.entry)
        .collect();
    blocks.sort_by_key(|block| block.start);
    let mut found = HashSet::from([graph.entry]);
    let mut reach = graph.entry;
    for block in blocks {
        if reach > block.start {
            // An earlier block jumps past this one. Later blocks can still
            // follow both.
        } else {
            found.insert(block.start);
        }
        reach = reach.max(block.successors.iter().copied().max().unwrap_or(0));
        if block
            .instructions
            .iter()
            .filter_map(decode)
            .any(|instruction| {
                matches!(
                    instruction.flow_control(),
                    FlowControl::Call | FlowControl::IndirectCall
                )
            })
        {
            break;
        }
    }
    found
}

/// What a call nothing is known about goes through: calls through one pointer
/// or one method slot take the same arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Through {
    Direct(u64),
    /// A pointer in memory, `call [p]` or `mov edi, [p]; mov edi, [edi]; call edi`.
    Pointer(u64),
    /// `call [ecx + slot]`.
    Method(u64),
    /// Anything else, by the call's own address.
    Other(u64),
}

fn goes_through(block: &crate::analysis::Block, index: usize) -> Through {
    let record = &block.instructions[index];
    let other = Through::Other(record.address);
    let Some(call) = decode(record) else {
        return other;
    };
    match call.op0_kind() {
        OpKind::NearBranch32 => return Through::Direct(call.near_branch_target()),
        OpKind::Memory => {
            return match absolute_operand(&call) {
                Some(address) => Through::Pointer(address),
                None if call.memory_index() == Register::None => {
                    Through::Method(u64::from(call.memory_displacement32()))
                }
                None => other,
            };
        }
        OpKind::Register => {}
        _ => return other,
    }
    // Back to where the register was loaded, through itself.
    let register = call.op0_register();
    for earlier in block.instructions[..index].iter().rev().filter_map(decode) {
        if earlier.op_count() == 0
            || earlier.op0_kind() != OpKind::Register
            || earlier.op0_register() != register
        {
            continue;
        }
        if earlier.mnemonic() != Mnemonic::Mov || earlier.op1_kind() != OpKind::Memory {
            return other;
        }
        if let Some(address) = absolute_operand(&earlier) {
            return Through::Pointer(address);
        }
        if earlier.memory_base() != register || earlier.memory_index() != Register::None {
            return other;
        }
    }
    other
}

/// What one instruction does to the words a block pushed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Words {
    Push(u32),
    /// Taken by a `pop` into EAX, ECX or EDX, or by a call that is known.
    Take(u32),
    /// A call nothing is known about, by its address.
    Call(u64, Through),
    /// The frame, saved registers or a `try`: no argument is waiting here.
    Clear,
}

/// The pushed words, block by block, in order.
fn word_steps(
    graph: &FunctionGraph,
    decisions: &HashMap<u64, Result<Decision, String>>,
) -> Vec<Vec<Words>> {
    let volatile = |register| index_of(register).is_some_and(|index| index < 3);
    let prologue = prologue_blocks(graph);
    let mut all = Vec::with_capacity(graph.blocks.len());
    for block in &graph.blocks {
        let entered = prologue.contains(&block.start);
        let mut steps = Vec::new();
        let decoded: Vec<Option<Instruction>> = block.instructions.iter().map(decode).collect();
        for (index, record) in block.instructions.iter().enumerate() {
            match decisions.get(&record.address) {
                Some(Ok(Decision::Call(call))) if call.kind != I386Kind::StackProbe => {
                    steps.push(Words::Take(u32::from(call.callee_pops) / 4));
                    continue;
                }
                Some(Ok(_)) => {
                    steps.push(Words::Clear);
                    continue;
                }
                Some(Err(_)) => {
                    steps.push(Words::Call(record.address, goes_through(block, index)));
                    continue;
                }
                None => {}
            }
            let Some(instruction) = &decoded[index] else {
                steps.push(Words::Clear);
                continue;
            };
            let to_handlers = instruction.mnemonic() == Mnemonic::Mov
                && instruction.memory_segment() == Register::FS
                && instruction.op0_kind() == OpKind::Memory;
            let words = -instruction.stack_pointer_increment() / 4;
            if instruction.mnemonic() == Mnemonic::Push && words > 0 {
                let previous = index.checked_sub(1).and_then(|at| decoded[at].as_ref());
                steps.push(
                    if entered && saves_or_makes_room(block, index, instruction)
                        || pushes_a_continuation(previous, instruction)
                    {
                        Words::Clear
                    } else {
                        Words::Push(words as u32)
                    },
                );
            } else if let Some(bytes) =
                pushes_a_float(instruction, decoded.get(index + 1).and_then(Option::as_ref))
            {
                steps.push(Words::Push(bytes / 4));
            } else if instruction.code() == Code::Pop_r32 && volatile(instruction.op0_register()) {
                // The end of a `try`, or of the function: the pops that lead
                // to it take no argument.
                let end = decoded[index + 1..]
                    .iter()
                    .flatten()
                    .find(|next| next.code() != Code::Pop_r32 || !volatile(next.op0_register()));
                let ends = end.is_some_and(|next| {
                    next.code() == Code::Pop_r32
                        || next.flow_control() == FlowControl::Return
                        || next.memory_segment() == Register::FS
                });
                steps.push(if ends { Words::Clear } else { Words::Take(1) });
            } else if to_handlers
                || words != 0
                || instruction.op_count() > 0
                    && instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register() == Register::ESP
            {
                steps.push(Words::Clear);
            }
        }
        all.push(steps);
    }
    all
}

/// How many bytes each call nothing is known about removes, when the words a
/// block pushes are followed to who takes them. Delphi keeps the first parts
/// of an expression on the stack (`push eax`, other calls, `pop edx`), so a
/// call leaves what the pops and the known calls after it still need. It takes
/// the words pushed since the call before it, and the last such call of a
/// block takes all that are left. With `alike`, calls that go through one
/// pointer or method slot take the same number, the least any of them finds.
///
/// Only a guess: the function's stack must balance with it.
fn share_pushed_words(
    graph: &FunctionGraph,
    decisions: &HashMap<u64, Result<Decision, String>>,
    alike: bool,
) -> HashMap<u64, u32> {
    let blocks = word_steps(graph, decisions);
    let mut taken: HashMap<u64, u32> = HashMap::new();
    let mut most: HashMap<Through, u32> = HashMap::new();
    for limited in [false, true] {
        if limited && !alike {
            break;
        }
        for steps in &blocks {
            // What is needed from the stack after each step.
            let mut needed = vec![0u32; steps.len()];
            let mut need = 0u32;
            for (index, step) in steps.iter().enumerate().rev() {
                needed[index] = need;
                match *step {
                    Words::Push(words) => need = need.saturating_sub(words),
                    Words::Take(words) => need += words,
                    Words::Clear => need = 0,
                    Words::Call(..) => {}
                }
            }
            let last = steps
                .iter()
                .rposition(|step| matches!(step, Words::Call(..)));
            // The words on the stack, how many of them lie below what was
            // pushed since the last call, and how many there would be had no
            // guess taken any.
            let (mut depth, mut older, mut untaken) = (0u32, 0u32, 0u32);
            for (index, step) in steps.iter().enumerate() {
                match *step {
                    Words::Push(words) => {
                        depth += words;
                        untaken += words;
                    }
                    Words::Take(words) => {
                        depth = depth.saturating_sub(words);
                        untaken = untaken.saturating_sub(words);
                        older = older.min(depth);
                    }
                    Words::Clear => (depth, older, untaken) = (0, 0, 0),
                    Words::Call(address, through) => {
                        let free = depth.saturating_sub(needed[index]);
                        let recent = depth - older;
                        let mut words = if recent == 0 || last == Some(index) {
                            free
                        } else {
                            recent.min(free)
                        };
                        let limit = most.entry(through).or_insert(u32::MAX);
                        if limited {
                            words = words.min(*limit);
                        } else {
                            let found = if recent == 0 { untaken } else { recent };
                            *limit = (*limit).min(found);
                        }
                        taken.insert(address, words * 4);
                        depth -= words;
                        older = depth;
                    }
                }
            }
        }
    }
    taken
}

/// Whether an instruction takes a `try` frame off: `mov fs:[eax], edx`. The
/// one that puts a frame on stores ESP.
fn removes_a_handler(instruction: &Instruction) -> bool {
    instruction.mnemonic() == Mnemonic::Mov
        && instruction.op0_kind() == OpKind::Memory
        && instruction.memory_segment() == Register::FS
        && instruction.op1_kind() == OpKind::Register
        && instruction.op1_register() != Register::ESP
}

/// Whether `instruction`, right after `previous`, pushes the address a
/// `finally` block continues at: its `ret` takes that, no call does.
fn pushes_a_continuation(previous: Option<&Instruction>, instruction: &Instruction) -> bool {
    instruction.code() == Code::Pushd_imm32 && previous.is_some_and(removes_a_handler)
}

/// The bytes `add esp, -12` makes room for when `next` stores a float there
/// (`fstp tbyte ptr [esp]`): an argument.
fn pushes_a_float(instruction: &Instruction, next: Option<&Instruction>) -> Option<u32> {
    let bytes = match (instruction.mnemonic(), instruction.op1_kind()) {
        (Mnemonic::Add, OpKind::Immediate8to32) => -(instruction.immediate8to32()),
        (Mnemonic::Sub, OpKind::Immediate8to32) => instruction.immediate8to32(),
        _ => return None,
    };
    let next = next?;
    (instruction.op0_register() == Register::ESP
        && matches!(bytes, 4 | 8 | 12)
        && next.mnemonic() == Mnemonic::Fstp
        && next.op0_kind() == OpKind::Memory
        && next.memory_base() == Register::ESP
        && next.memory_index() == Register::None
        && next.memory_displacement32() == 0
        && next.memory_size().size().next_multiple_of(4) == bytes as usize)
        .then_some(bytes as u32)
}

/// Whether the push at `at` of a prologue block saves a register of the
/// caller's or makes room for one local, and so pushes no argument.
fn saves_or_makes_room(
    block: &crate::analysis::Block,
    at: usize,
    instruction: &Instruction,
) -> bool {
    let saved = matches!(
        instruction.op0_register(),
        Register::EBX | Register::ESI | Register::EDI | Register::EBP
    ) && !block.instructions[..at].iter().any(|earlier| {
        decode(earlier).is_some_and(|earlier| {
            earlier.op0_kind() == OpKind::Register
                && earlier.op0_register() == instruction.op0_register()
                && !matches!(
                    earlier.mnemonic(),
                    Mnemonic::Push | Mnemonic::Cmp | Mnemonic::Test
                )
        })
    });
    // `push ebp; mov ebp, esp; push ecx`: room for one local.
    let room = instruction.op0_register() == Register::ECX
        && block.instructions[..at]
            .iter()
            .rev()
            .filter_map(decode)
            .find(|earlier| earlier.mnemonic() != Mnemonic::Push)
            .is_some_and(|earlier| {
                earlier.mnemonic() == Mnemonic::Mov
                    && earlier.op0_register() == Register::EBP
                    && earlier.op1_register() == Register::ESP
            });
    // The same without a frame: the next use of the stack stores into it.
    let room = room
        || instruction.op0_register() == Register::ECX
            && block.instructions[..at]
                .iter()
                .map_while(decode)
                .all(|earlier| earlier.mnemonic() == Mnemonic::Push)
            && block.instructions[at + 1..]
                .iter()
                .map_while(decode)
                .find(|later| {
                    later.memory_base() == Register::ESP
                        || later.stack_pointer_increment() != 0
                        || later.flow_control() != FlowControl::Next
                })
                .is_some_and(|later| {
                    later.mnemonic() == Mnemonic::Mov
                        && later.op0_kind() == OpKind::Memory
                        && later.memory_displacement32() == 0
                });
    saved || room
}

/// Bytes pushed for the call at `index`: the pushes before it in its block,
/// back to the previous call or to anything else that moves the stack
/// pointer. Registers a prologue saves and the frame a `try` sets up (which
/// ends by storing ESP in `fs:[0]`) are no arguments.
fn pending_pushes(block: &crate::analysis::Block, index: usize, prologue: bool) -> u32 {
    let mut bytes = 0;
    for (at, record) in block.instructions[..index].iter().enumerate().rev() {
        let Some(instruction) = decode(record) else {
            break;
        };
        match instruction.mnemonic() {
            Mnemonic::Push => {
                let previous = at
                    .checked_sub(1)
                    .and_then(|at| decode(&block.instructions[at]));
                if prologue && saves_or_makes_room(block, at, &instruction)
                    || pushes_a_continuation(previous.as_ref(), &instruction)
                {
                    break;
                }
                bytes += -instruction.stack_pointer_increment() as u32;
            }
            Mnemonic::Mov
                if instruction.memory_segment() == Register::FS
                    && instruction.op0_kind() == OpKind::Memory =>
            {
                break;
            }
            _ if let Some(float) = pushes_a_float(
                &instruction,
                block.instructions.get(at + 1).and_then(decode).as_ref(),
            ) =>
            {
                bytes += float;
            }
            _ if instruction.stack_pointer_increment() != 0
                || instruction.flow_control() != FlowControl::Next
                || instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register() == Register::ESP =>
            {
                break;
            }
            _ => {}
        }
    }
    bytes
}

/// Delphi pushes an argument, makes another call to compute the next one and
/// pushes that. Words that a call known to remove fewer finds pushed for it
/// belong to the next call nothing is known about: add them to what that one
/// is assumed to remove (`cleaned`).
fn carry_earlier_arguments(
    graph: &FunctionGraph,
    decisions: &HashMap<u64, Result<Decision, String>>,
    cleaned: &mut HashMap<u64, u32>,
) {
    let prologue = prologue_blocks(graph);
    for block in &graph.blocks {
        let mut waiting = 0u32;
        for (index, record) in block.instructions.iter().enumerate() {
            let Some(decision) = decisions.get(&record.address) else {
                if decode(record).is_none_or(|instruction| {
                    instruction.stack_pointer_increment() > 0
                        || instruction.op0_kind() == OpKind::Register
                            && instruction.op0_register() == Register::ESP
                }) {
                    // The caller removes words itself.
                    waiting = 0;
                }
                continue;
            };
            match decision {
                Ok(Decision::Call(call)) if call.kind != I386Kind::StackProbe => {
                    let pushed = pending_pushes(block, index, prologue.contains(&block.start));
                    waiting = (waiting + pushed).saturating_sub(u32::from(call.callee_pops));
                }
                Ok(_) => waiting = 0,
                Err(_) => {
                    if let Some(bytes) = cleaned.get_mut(&record.address) {
                        *bytes += waiting;
                    }
                    waiting = 0;
                }
            }
        }
    }
}

/// The other way round: when a call known to remove its words finds fewer pushed
/// since the call before it, the missing ones were pushed before that call:
/// take them from what it was assumed to remove (`cleaned`).
fn leave_later_arguments(
    graph: &FunctionGraph,
    decisions: &HashMap<u64, Result<Decision, String>>,
    cleaned: &mut HashMap<u64, u32>,
) {
    let prologue = prologue_blocks(graph);
    for block in &graph.blocks {
        // The words the calls after this point still miss.
        let mut missing = 0u32;
        for (index, record) in block.instructions.iter().enumerate().rev() {
            let known = match decisions.get(&record.address) {
                Some(Ok(Decision::Call(call))) if call.kind != I386Kind::StackProbe => {
                    Some(u32::from(call.callee_pops))
                }
                Some(Err(_)) => None,
                Some(_) => {
                    missing = 0;
                    continue;
                }
                None => continue,
            };
            let pushed = pending_pushes(block, index, prologue.contains(&block.start));
            match known {
                Some(removed) => missing = (missing + removed).saturating_sub(pushed),
                None => {
                    if let Some(bytes) = cleaned.get_mut(&record.address) {
                        let left = missing.min(*bytes);
                        *bytes -= left;
                        missing -= left;
                    }
                }
            }
        }
    }
}

/// How many of EAX, EDX and ECX, in that order, the code before the indirect
/// call at `index` sets up for it: the register is written after the previous
/// call of the block and nothing uses the value but the load of the callee's
/// address, which goes through the object in EAX:
///
/// ```text
/// mov edx, [ebp-8]    second argument
/// mov eax, [ebp-4]    the object, first argument
/// mov ecx, [eax]      its method table: no argument
/// call [ecx+0x18]
/// ```
///
/// With it the registers of which only low bits are written, as
/// [`I386Call::narrow`] has them.
fn prepared_registers(block: &crate::analysis::Block, index: usize) -> (u8, u8) {
    let Some(call) = block.instructions.get(index).and_then(decode) else {
        return (0, 0);
    };
    let mut factory = InstructionInfoFactory::new();
    // Registers the callee's address comes from, still to be found.
    let mut address: u8 = 0;
    for used in factory.info(&call).used_registers() {
        if let Some(register) = index_of(used.register()).filter(|register| *register != ESP) {
            address |= 1 << register;
        }
    }
    let target = address;
    // Registers whose last write was seen, those of them set up for the call,
    // and those something read after that write.
    let (mut seen, mut ready, mut read) = (target, 0u8, 0u8);
    let mut narrow = 0u8;
    // Whether the callee's address was loaded from memory in the block.
    let mut loaded = false;
    for record in block.instructions[..index].iter().rev() {
        let Some(instruction) = decode(record) else {
            break;
        };
        if instruction.flow_control() != FlowControl::Next {
            // The first argument may be what the call before returned:
            // `call f; pop edx; call edi`.
            let returns = matches!(
                instruction.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            );
            if returns && ready & 0b100 != 0 && (seen | read) & 1 == 0 {
                ready |= 1;
            }
            break;
        }
        let (mut reads, mut writes) = (0u8, 0u8);
        for used in factory.info(&instruction).used_registers() {
            let Some(register) = index_of(used.register()) else {
                continue;
            };
            let bit = 1 << register;
            match used.access() {
                OpAccess::Read | OpAccess::CondRead => reads |= bit,
                OpAccess::Write | OpAccess::CondWrite => {
                    writes |= bit;
                    if seen & bit == 0 && register < 3 {
                        match byte_mask(used.register()) {
                            0b0001 => narrow |= bit,
                            0b0011 => narrow |= bit << 4,
                            _ => {}
                        }
                    }
                }
                OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                    reads |= bit;
                    writes |= bit;
                }
                _ => {}
            }
        }
        // `xor edx, edx` reads nothing.
        if reads_not_counted(&instruction).is_some() {
            reads &= !writes;
        }
        // `pop ecx` takes back what was pushed for the call before.
        if instruction.code() != Code::Pop_r32 || writes & 0b010 == 0 {
            ready |= writes & !seen & !read;
        }
        seen |= writes;
        if writes & address != 0 {
            if instruction.op1_kind() == OpKind::Memory {
                loaded = true;
            } else if !loaded {
                // `mov esi, eax; call esi`: EAX is the callee's address
                // itself, no object.
                seen |= reads;
            }
            // One step of the callee's address: what it reads is no other
            // use of the object.
            address = address & !writes | reads;
        } else {
            read |= reads & !writes;
        }
    }
    // The object may come from before the block: `test eax, eax; jz`.
    if address & 1 != 0 && (target | seen) & 1 == 0 && loaded {
        ready |= 1;
    }
    let count = [0b001, 0b100, 0b010]
        .iter()
        .take_while(|bit| ready & **bit != 0)
        .count() as u8;
    (count, narrow & (ready | ready << 4))
}

/// Whether the code before the call at `index` sets up what an event handler
/// of `words` words takes: the registers, and as many pushes as are left.
fn event_setup_agrees(block: &crate::analysis::Block, index: usize, words: u8) -> bool {
    let pushes = block.instructions[..index]
        .iter()
        .rev()
        .map_while(|record| decode(record).filter(|code| code.flow_control() == FlowControl::Next))
        .filter(|code| code.mnemonic() == iced_x86::Mnemonic::Push)
        .count();
    prepared_registers(block, index).0 == words.min(3)
        && pushes == usize::from(words.saturating_sub(3))
}

/// Give the stack moves of a Delphi function that are not one plain push or
/// pop their effect: a prologue loop ([`clearing_loops`]) all its turns at
/// once, PUSHAD and POPAD their 32 bytes, PUSHFD and POPFD their 4. POPAD keeps the frame pointer when
/// it restores the value the register has anyway.
pub(crate) fn model_stack_moves(ir: &mut crate::ir::FunctionIr) {
    if ir.delphi.is_none() {
        return;
    }
    let Some(graph) = own_graph(ir) else {
        return;
    };
    let loops = clearing_loops(&graph);
    let constructor = constructor_frame(&graph);
    let mut keeps_frame: BTreeMap<u64, bool> = BTreeMap::new();
    walk(
        &graph,
        true,
        &mut |_, _, _| CallStep::Unknown,
        &mut |record, instruction, state| {
            if instruction.code() == Code::Popad {
                // The last visit has the final state.
                let same = state.ebp.is_some() && state.pushad_ebp == Some(state.ebp);
                keeps_frame.insert(record.address, same);
            }
        },
        &|_| false,
    );
    // An instruction reads the state before it, so the release is one of its
    // own: the `add esp, 12`, moved to where the two ways meet.
    for (&meet, &address) in &constructor.release {
        let released = ir.blocks.iter_mut().find_map(|block| {
            let at = block
                .instructions
                .iter()
                .position(|instruction| instruction.address == address)?;
            Some(block.instructions.remove(at))
        });
        if let Some(mut released) = released
            && let Some(block) = ir.blocks.iter_mut().find(|block| block.start == meet)
        {
            released.effects = vec![stack_pop(CONSTRUCTOR_FRAME as u16)];
            block.instructions.insert(0, released);
        }
    }
    for block in &mut ir.blocks {
        if let Some(clearing) = loops.get(&block.start) {
            let start = block.start;
            let bytes = i64::from(clearing.bytes) * i64::from(clearing.count);
            let clears = clearing.bytes <= 8;
            let (reason, counter): (&str, &[&str]) = if clears {
                ("sets the locals to 0", &[])
            } else {
                ("touches the pages of the frame", &["eax"])
            };
            for (index, instruction) in block.instructions.iter_mut().enumerate() {
                instruction.effects = if index == 0 {
                    let mut effects = crate::ir::i386_stack_move(reason, counter, -bytes);
                    if clears {
                        // The loop counts ECX down to 0 and leaves it there.
                        effects.push(Effect::Write {
                            destination: Location::Register {
                                slice: RegisterSlice {
                                    root: "ecx".into(),
                                    low_bit: 0,
                                    bits: 32,
                                },
                            },
                            value: Value::Constant { value: 0, bits: 32 },
                            zero_extend_upper: false,
                        });
                    }
                    effects
                } else {
                    vec![Effect::Nop]
                };
            }
            block.successors.retain(|successor| *successor != start);
            continue;
        }
        for instruction in &mut block.instructions {
            let address = instruction.address;
            if constructor.still.contains(&address)
                && !constructor.release.values().any(|&moved| moved == address)
            {
                instruction.effects.retain(|effect| {
                    !matches!(effect, Effect::Write { destination: Location::Register { slice }, .. }
                        if slice.root == "esp")
                });
                if instruction.effects.is_empty() {
                    instruction.effects.push(Effect::Nop);
                }
            }
            if constructor.reserve.contains(&address) {
                instruction.effects.push(stack_move(-CONSTRUCTOR_FRAME));
            }
            instruction.effects = match instruction.bytes.as_str() {
                "9c" => crate::ir::i386_stack_move("saves the flags", &[], -4),
                "9d" => {
                    let mut effects = crate::ir::i386_stack_move("restores the flags", &[], 4);
                    if let Some(Effect::BoundedOpaque {
                        flags,
                        direction_flag,
                        ..
                    }) = effects.first_mut()
                    {
                        *flags = true;
                        *direction_flag = true;
                    }
                    effects
                }
                "60" => crate::ir::i386_stack_move("saves the registers", &[], -32),
                "61" => {
                    let mut registers = vec!["eax", "ecx", "edx", "ebx", "esi", "edi"];
                    if !keeps_frame
                        .get(&instruction.address)
                        .is_some_and(|same| *same)
                    {
                        registers.push("ebp");
                    }
                    crate::ir::i386_stack_move("restores the registers", &registers, 32)
                }
                _ => continue,
            };
        }
    }
}

/// How one call is modeled.
#[derive(Debug, Clone)]
enum Decision {
    Call(I386Call),
    /// A frame helper at this entry, with its code, composed exactly.
    Inline(u64, Vec<u8>),
}

/// The constants the `push imm` instructions right before the call at
/// `index` leave at the call's stack pointer, by offset from it.
fn pushes_before(block: &crate::analysis::Block, index: usize) -> Vec<(i64, u32)> {
    let mut pushed = Vec::new();
    let mut offset = 0;
    for record in block.instructions[..index].iter().rev() {
        let Some(instruction) = decode(record) else {
            break;
        };
        if !matches!(instruction.code(), Code::Pushd_imm32 | Code::Pushd_imm8) {
            break;
        }
        pushed.push((offset, instruction.immediate(0) as u32));
        offset += 4;
    }
    pushed
}

/// The effects of a modeled call.
fn modeled(target: ControlTarget, call: I386Call) -> Vec<Effect> {
    let mut effects = vec![Effect::AbiCall {
        target,
        convention: CallConvention::I386(call),
        link_address: None,
        go_evidence: None,
    }];
    let esp = || Location::Register {
        slice: RegisterSlice {
            root: "esp".into(),
            low_bit: 0,
            bits: 32,
        },
    };
    let read = |location: Location| Value::Read {
        location: Box::new(location),
    };
    if call.kind == I386Kind::StackProbe {
        let eax = Location::Register {
            slice: RegisterSlice {
                root: "eax".into(),
                low_bit: 0,
                bits: 32,
            },
        };
        effects.push(Effect::Write {
            destination: esp(),
            value: Value::Binary {
                op: BinaryOp::Subtract,
                left: Box::new(read(esp())),
                right: Box::new(read(eax)),
                bits: 32,
            },
            zero_extend_upper: false,
        });
    } else if call.callee_pops > 0 {
        effects.push(stack_pop(call.callee_pops));
    }
    effects
}

/// `esp = esp + bytes`: the bytes a callee removes from the stack.
pub(crate) fn stack_pop(bytes: u16) -> Effect {
    stack_move(i64::from(bytes))
}

/// `esp = esp + bytes`.
fn stack_move(bytes: i64) -> Effect {
    let esp = Location::Register {
        slice: RegisterSlice {
            root: "esp".into(),
            low_bit: 0,
            bits: 32,
        },
    };
    Effect::Write {
        destination: esp.clone(),
        value: Value::Binary {
            op: BinaryOp::Add,
            left: Box::new(Value::Read {
                location: Box::new(esp),
            }),
            right: Box::new(Value::Constant {
                value: u64::from(bytes as u32),
                bits: 32,
            }),
            bits: 32,
        },
        zero_extend_upper: false,
    }
}

/// Whether an effect is one [`modeled`] adds after a call: the stack
/// pointer moved by a constant or, after a stack probe, down by EAX.
pub(crate) fn is_stack_adjustment(effect: &Effect) -> bool {
    let Effect::Write {
        destination: Location::Register { slice },
        value:
            Value::Binary {
                op,
                left,
                right,
                bits: 32,
            },
        zero_extend_upper: false,
    } = effect
    else {
        return false;
    };
    let is = |value: &Value, root: &str| {
        matches!(value, Value::Read { location } if matches!(location.as_ref(),
            Location::Register { slice } if slice.root == root && slice.low_bit == 0 && slice.bits == 32))
    };
    slice.root == "esp"
        && slice.low_bit == 0
        && slice.bits == 32
        && is(left, "esp")
        && match op {
            BinaryOp::Add => matches!(right.as_ref(), Value::Constant { bits: 32, .. }),
            BinaryOp::Subtract => is(right, "eax"),
            _ => false,
        }
}

/// The bytes the caller removes from the stack right after the call:
/// `add esp, N`, `lea esp, [esp+N]`, or one or two `pop` of a volatile
/// register. The next instruction is the one after the call in its block,
/// or the first of its only successor.
fn caller_cleanup(
    graph: &FunctionGraph,
    block: &crate::analysis::Block,
    index: usize,
) -> Option<u16> {
    let following: Vec<&InstructionRecord> = if index + 1 < block.instructions.len() {
        block.instructions[index + 1..].iter().take(2).collect()
    } else {
        match block.successors.as_slice() {
            [next] => graph
                .blocks
                .iter()
                .find(|other| other.start == *next)
                .map(|other| other.instructions.iter().take(2).collect())
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    };
    let first = decode(following.first()?)?;
    let is_pop_volatile = |instruction: &Instruction| {
        instruction.code() == Code::Pop_r32
            && matches!(
                instruction.op0_register(),
                Register::ECX | Register::EDX | Register::EAX
            )
    };
    match (first.mnemonic(), first.op0_kind(), first.op0_register()) {
        (Mnemonic::Add, OpKind::Register, Register::ESP)
            if matches!(
                first.op1_kind(),
                OpKind::Immediate8to32 | OpKind::Immediate32
            ) =>
        {
            let bytes = first.immediate(1) as i32;
            (bytes > 0 && bytes % 4 == 0).then(|| bytes as u16)
        }
        (Mnemonic::Lea, OpKind::Register, Register::ESP)
            if first.memory_base() == Register::ESP && first.memory_index() == Register::None =>
        {
            let bytes = first.memory_displacement32() as i32;
            (bytes > 0 && bytes % 4 == 0).then(|| bytes as u16)
        }
        _ if is_pop_volatile(&first) => {
            // `pop ecx` removes one argument; a second pop right after a
            // second.
            let second = following.get(1).and_then(|record| decode(record));
            Some(if second.as_ref().is_some_and(is_pop_volatile) {
                8
            } else {
                4
            })
        }
        _ => None,
    }
}

/// Whether the pops after the call at `index` of a Delphi function take back
/// words of the function's own, not the arguments of that call.
fn pops_its_own(graph: &FunctionGraph, block: &crate::analysis::Block, index: usize) -> bool {
    releases_frame(graph, block, index) || restores_a_register(graph, block, index)
}

/// Whether what one of the pops after the call at `index` takes from the
/// stack is used: the register is read before anything writes it, or EDX
/// goes into the next call (a cleanup pops ECX).
fn restores_a_register(
    graph: &FunctionGraph,
    block: &crate::analysis::Block,
    index: usize,
) -> bool {
    let mut factory = InstructionInfoFactory::new();
    let mut popped = 0u8;
    let mut pops = true;
    let mut rest = &block.instructions[index + 1..];
    let mut successors = block.successors.as_slice();
    // The rest of the block, and on while there is one way or the next
    // instructions follow a jump that is not taken.
    for _ in 0..3 {
        for instruction in rest.iter().map_while(decode) {
            if pops
                && instruction.code() == Code::Pop_r32
                && let Some(register @ 0..3) = index_of(instruction.op0_register())
            {
                popped |= 1 << register;
                continue;
            }
            pops = false;
            if popped == 0 {
                return false;
            }
            match instruction.flow_control() {
                FlowControl::Next | FlowControl::ConditionalBranch => {}
                FlowControl::UnconditionalBranch => break,
                FlowControl::Call | FlowControl::IndirectCall => return popped & 0b100 != 0,
                _ => return false,
            }
            if reads_not_counted(&instruction).is_some() {
                // `xor ecx, ecx` only writes; `push ecx` makes room.
                if let Some(register) = index_of(instruction.op0_register())
                    && instruction.mnemonic() != Mnemonic::Push
                {
                    popped &= !(1 << register);
                }
                continue;
            }
            let info = factory.info(&instruction);
            let touched = |reads: bool| {
                info.used_registers()
                    .iter()
                    .filter(|used| {
                        matches!(
                            used.access(),
                            OpAccess::Read
                                | OpAccess::CondRead
                                | OpAccess::ReadWrite
                                | OpAccess::ReadCondWrite
                        ) == reads
                    })
                    .filter_map(|used| index_of(used.register()))
                    .fold(0u8, |all, register| all | 1 << register)
            };
            if touched(true) & popped != 0 {
                return true;
            }
            popped &= !touched(false);
        }
        let next = match successors {
            [next] => *next,
            [taken, other] => {
                let after = rest
                    .last()
                    .map(|last| last.address.wrapping_add(u64::from(last.size)));
                match after {
                    Some(after) if after == *taken || after == *other => after,
                    _ => return false,
                }
            }
            _ => return false,
        };
        let Some(next) = graph.blocks.iter().find(|block| block.start == next) else {
            return false;
        };
        rest = &next.instructions;
        successors = &next.successors;
    }
    false
}

/// Whether the pops after the call at `index` release the function's own
/// locals: Delphi ends a small frame with `pop ecx` once per word, then
/// restores the saved registers and returns.
fn releases_frame(graph: &FunctionGraph, block: &crate::analysis::Block, index: usize) -> bool {
    let rest = &block.instructions[index + 1..];
    let following = match (rest, block.successors.as_slice()) {
        ([], [next]) => graph
            .blocks
            .iter()
            .find(|other| other.start == *next)
            .map_or(rest, |other| other.instructions.as_slice()),
        _ => rest,
    };
    following
        .iter()
        .map_while(decode)
        .find(|instruction| {
            instruction.code() != Code::Pop_r32
                || !matches!(
                    instruction.op0_register(),
                    Register::EAX | Register::ECX | Register::EDX
                )
        })
        .is_some_and(|instruction| matches!(instruction.mnemonic(), Mnemonic::Pop | Mnemonic::Ret))
}

/// The stack words of a call whose callee takes their count in EDX
/// ([`CalleeStack::counted`]), when the caller's block sets it to a constant.
fn counted_words(
    target: &ControlTarget,
    callees: &HashMap<u64, CalleeStack>,
    block: &crate::analysis::Block,
    index: usize,
) -> Option<u8> {
    let ControlTarget::Direct { address } = target else {
        return None;
    };
    if !callees.get(address)?.counted {
        return None;
    }
    let mut factory = InstructionInfoFactory::new();
    for record in block.instructions[..index].iter().rev() {
        let instruction = decode(record)?;
        if instruction.code() == Code::Mov_r32_imm32 && instruction.op0_register() == Register::EDX
        {
            return u8::try_from(instruction.immediate32())
                .ok()
                .filter(|words| u16::from(*words) <= MAX_STACK_WORDS);
        }
        let writes = factory
            .info(&instruction)
            .used_registers()
            .iter()
            .any(|used| {
                used.register().full_register32() == Register::EDX
                    && !matches!(used.access(), OpAccess::Read | OpAccess::CondRead)
            });
        if writes || instruction.flow_control() != FlowControl::Next {
            return None;
        }
    }
    None
}

/// Whether a routine removes as many words as EDX says at its entry: it
/// saves EDX, indexes its stack arguments with it, and ends with
/// `lea esp, [esp+edx*4]` and a jump to the popped return address. The
/// run-time library's string concatenation does.
fn pops_counted_words(graph: &FunctionGraph) -> bool {
    let decoded = |block: &crate::analysis::Block| -> Vec<Instruction> {
        block.instructions.iter().map_while(decode).collect()
    };
    let indexed = |instruction: &Instruction| {
        instruction.memory_base() == Register::ESP
            && instruction.memory_index() == Register::EDX
            && instruction.memory_index_scale() == 4
    };
    let entry = graph.blocks.iter().find(|block| block.start == graph.entry);
    let reads = entry.is_some_and(|block| {
        let mut code = decoded(block);
        // The loop over the words may begin right after the entry block.
        if let [next] = block.successors[..]
            && let Some(next) = graph.blocks.iter().find(|block| block.start == next)
        {
            code.extend(decoded(next));
        }
        let saved = code
            .iter()
            .position(|i| i.code() == Code::Push_r32 && i.op0_register() == Register::EDX);
        let read = code
            .iter()
            .position(|i| i.mnemonic() == Mnemonic::Mov && indexed(i));
        saved.is_some_and(|saved| read.is_some_and(|read| saved < read))
    });
    reads
        && graph.blocks.iter().any(|block| {
            matches!(decoded(block).as_slice(), [.., pop, lea, jump]
                if pop.code() == Code::Pop_r32
                    && lea.code() == Code::Lea_r32_m
                    && lea.op0_register() == Register::ESP
                    && indexed(lea)
                    && lea.memory_displacement32() == 0
                    && jump.code() == Code::Jmp_rm32
                    && jump.op0_register() == pop.op0_register())
        })
}

/// The convention of one call, or why it is not fixed.
fn decide(
    target: &ControlTarget,
    record: &InstructionRecord,
    callees: &HashMap<u64, CalleeStack>,
    cleanup: Option<u16>,
    returns: bool,
) -> Result<I386Call, String> {
    let words = |bytes: u16| u8::try_from(bytes / 4).ok();
    // An import, from its name or prototype.
    if let Some(import) = &record.pe_import {
        let evidence = import_evidence(&import.target)?;
        if evidence.pops > 0 && cleanup.is_some_and(|bytes| bytes == evidence.pops) {
            return Err(format!(
                "the {} says the callee removes {} bytes, and the caller removes them too",
                evidence.basis.name(),
                evidence.pops
            ));
        }
        return Ok(I386Call {
            keeps: 0,
            narrow: 0,
            x87: None,
            x87_base: 0,
            floats: 0,
            kind: evidence.kind,
            callee_pops: evidence.pops,
            stack_words: evidence.words,
            basis: evidence.basis,
        });
    }
    if let ControlTarget::Direct { address } = target {
        let Some(callee) = callees.get(address) else {
            return Err(format!("no evidence about the callee 0x{address:x}"));
        };
        if callee.probe {
            return Ok(I386Call {
                keeps: 0,
                narrow: 0,
                x87: None,
                x87_base: 0,
                floats: 0,
                kind: I386Kind::StackProbe,
                callee_pops: 0,
                stack_words: Some(0),
                basis: I386Basis::CalleeCode,
            });
        }
        if let Some(other) = callee.other {
            return Err(format!(
                "the callee 0x{address:x} reads {other} at entry, outside the 32-bit conventions"
            ));
        }
        let kind_for = |pops: u16| match (callee.ecx, callee.edx) {
            _ if callee.delphi && callee.ecx => I386Kind::Register3,
            _ if callee.delphi && callee.edx => I386Kind::Register2,
            _ if callee.delphi && callee.eax => I386Kind::Register1,
            (true, true) => I386Kind::Fastcall,
            (true, false) => I386Kind::Thiscall,
            (false, true) => I386Kind::Fastcall,
            (false, false) if pops > 0 => I386Kind::Stdcall,
            (false, false) => I386Kind::Cdecl,
        };
        // A Delphi nested procedure takes its parent's frame as one more
        // stack word, which the caller removes itself: it reads more words
        // than its returns pop.
        let read = callee.stack_read.div_ceil(4) * 4;
        let frame_word = callee.delphi && read > 0;
        match &callee.pops {
            Ok(pops) => {
                let kind = kind_for(*pops);
                // Stack words: what the callee pops, or for a caller-clean
                // callee what it reads.
                let stack_words = if callee.delphi {
                    // `escapes` says nothing here: every try block stores
                    // the stack pointer.
                    words(read.max(*pops))
                } else if *pops > 0 {
                    words(*pops)
                } else if !callee.escapes {
                    words(callee.stack_read.div_ceil(4) * 4)
                } else {
                    None
                };
                return Ok(I386Call {
                    keeps: 0,
                    narrow: 0,
                    x87: None,
                    x87_base: 0,
                    floats: 0,
                    kind,
                    callee_pops: *pops,
                    stack_words,
                    basis: I386Basis::CalleeCode,
                });
            }
            Err(reason) if reason == "no-return" || !returns => {
                // A callee that never returns: what it pops is never seen.
                return Ok(I386Call {
                    keeps: 0,
                    narrow: 0,
                    x87: None,
                    x87_base: 0,
                    floats: 0,
                    kind: kind_for(0),
                    callee_pops: 0,
                    stack_words: (!callee.escapes)
                        .then(|| words(callee.stack_read.div_ceil(4) * 4))
                        .flatten(),
                    basis: I386Basis::CalleeCode,
                });
            }
            Err(reason) => {
                // A plain return and independently observed caller cleanup
                // describe the same stack effect. The caller's evidence
                // suffices unless the convention needs register arguments.
                let caller_cleanup = cleanup
                    .filter(|_| !callee.ecx && !callee.edx && !(callee.delphi && callee.eax));
                let use_cleanup = callee.caller_cleanup_first && caller_cleanup.is_some();
                if let Some(bytes) = callee.inferred_pops
                    && !use_cleanup
                {
                    // As for a decorated import, do not count the same
                    // cleanup twice, even if a frame reset would hide it.
                    if bytes > 0 && cleanup == Some(bytes) && !(frame_word && read > bytes) {
                        return Err(format!(
                            "the callee 0x{address:x}'s ret {bytes} (depth unproven) conflicts with caller cleanup"
                        ));
                    }
                    // Reads after an unknown call can be missing. For
                    // caller-clean returns only use the caller's evidence.
                    return Ok(I386Call {
                        keeps: 0,
                        narrow: 0,
                        x87: None,
                        x87_base: 0,
                        floats: 0,
                        kind: kind_for(bytes),
                        callee_pops: bytes,
                        stack_words: if callee.delphi {
                            words(read.max(bytes))
                        } else if bytes == 0 {
                            cleanup.and_then(words)
                        } else {
                            words(bytes)
                        },
                        basis: I386Basis::CalleeReturns,
                    });
                }
                if let Some(bytes) = caller_cleanup {
                    return Ok(I386Call {
                        keeps: 0,
                        narrow: 0,
                        x87: None,
                        x87_base: 0,
                        floats: 0,
                        kind: I386Kind::Cdecl,
                        callee_pops: 0,
                        stack_words: words(bytes),
                        basis: I386Basis::CallerCleanup,
                    });
                }
                return Err(format!(
                    "the callee 0x{address:x}'s returns are not understood ({reason})"
                ));
            }
        }
    }
    // The load configuration's guard check: the target in ECX, nothing on
    // the stack.
    if let Some(slot) = decode(record).as_ref().and_then(absolute_slot)
        && callees.get(&slot).is_some_and(|callee| callee.guard)
    {
        return Ok(I386Call {
            keeps: 0,
            narrow: 0,
            x87: None,
            x87_base: 0,
            floats: 0,
            kind: I386Kind::Thiscall,
            callee_pops: 0,
            stack_words: Some(0),
            basis: I386Basis::GuardCheck,
        });
    }
    if !returns {
        return Ok(I386Call {
            keeps: 0,
            narrow: 0,
            x87: None,
            x87_base: 0,
            floats: 0,
            kind: I386Kind::Cdecl,
            callee_pops: 0,
            stack_words: None,
            basis: I386Basis::CallerCleanup,
        });
    }
    match cleanup {
        Some(bytes) => Ok(I386Call {
            keeps: 0,
            narrow: 0,
            x87: None,
            x87_base: 0,
            floats: 0,
            kind: I386Kind::Cdecl,
            callee_pops: 0,
            stack_words: words(bytes),
            basis: I386Basis::CallerCleanup,
        }),
        None => Err("an indirect call with no evidence of who removes its arguments".to_owned()),
    }
}

/// The `// assumes:` text for the conventions of a function's calls when
/// the first is a 32-bit x86 one: each convention with its number of calls
/// and what fixed it, `i386_stdcall 3 (callee ret 2, import prototype 1),
/// i386_cdecl 1 (caller cleanup 1)`. `None` for any other first call, whose
/// line stays as it was.
pub(crate) fn header_conventions(
    conventions: impl Iterator<Item = Option<CallConvention>>,
) -> Option<String> {
    let mut first = true;
    // Kind, then basis, in order of first appearance, with counts.
    let mut kinds: Vec<(I386Kind, usize, Vec<(I386Basis, usize)>)> = Vec::new();
    for convention in conventions {
        let call = match convention {
            Some(CallConvention::I386(call)) => call,
            _ if first => return None,
            _ => continue,
        };
        first = false;
        let position = match kinds.iter().position(|(kind, ..)| *kind == call.kind) {
            Some(position) => position,
            None => {
                kinds.push((call.kind, 0, Vec::new()));
                kinds.len() - 1
            }
        };
        let (_, count, bases) = &mut kinds[position];
        *count += 1;
        match bases.iter_mut().find(|(basis, _)| *basis == call.basis) {
            Some((_, count)) => *count += 1,
            None => bases.push((call.basis, 1)),
        }
    }
    if first {
        return None;
    }
    Some(
        kinds
            .iter()
            .map(|(kind, count, bases)| {
                let bases: Vec<String> = bases
                    .iter()
                    .map(|(basis, count)| format!("{} {count}", basis.name()))
                    .collect();
                format!("{} {count} ({})", kind.name(), bases.join(", "))
            })
            .collect::<Vec<_>>()
            .join(", "),
    )
}

/// The convention a PE i386 function's own interface is summarised under:
/// `__fastcall` or `__thiscall` when its entry reads ECX or EDX before
/// writing them, otherwise `__cdecl` or `__stdcall` after its own returns.
///
/// A function that reads ECX at entry takes it as `this` (`__thiscall`) or
/// as its first argument (`__fastcall`); one that reads EDX too takes both
/// as arguments. A body whose entry reads another register, which no 32-bit
/// convention passes, keeps the convention its returns show: the register
/// evidence is not enough to pick one, and guessing would put an argument
/// list on a function that does not have it. The frame pointer EBP is
/// excepted: a prologue helper may set it without this walk modelling the
/// helper's write.
pub(crate) fn own_convention(ir: &crate::ir::FunctionIr) -> CallConvention {
    let mut pops: Option<u16> = None;
    let mut mixed = false;
    for effect in ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .flat_map(|instruction| &instruction.effects)
    {
        if let Effect::Return { stack_pop_bytes } = effect {
            match pops {
                Some(known) if known != *stack_pop_bytes => mixed = true,
                _ => pops = Some(*stack_pop_bytes),
            }
        }
    }
    let pops = if mixed { 0 } else { pops.unwrap_or(0) };
    let by_returns = if pops > 0 {
        I386Kind::Stdcall
    } else {
        I386Kind::Cdecl
    };
    let (kind, basis) = match (ir.delphi, entry_registers(ir)) {
        // A Delphi routine: what its callers see (`decide`'s `kind_for`).
        (Some(3..), _) => (I386Kind::Register3, I386Basis::OwnEntry),
        (Some(2), _) => (I386Kind::Register2, I386Basis::OwnEntry),
        (Some(1), _) => (I386Kind::Register1, I386Basis::OwnEntry),
        (Some(0), _) => (by_returns, I386Basis::OwnReturns),
        (None, Some((true, true))) => (I386Kind::Fastcall, I386Basis::OwnEntry),
        (None, Some((true, false))) => (I386Kind::Thiscall, I386Basis::OwnEntry),
        // EDX without ECX: the second register argument is read, as a
        // callee's summary reads it (see `decide`'s `kind_for`).
        (None, Some((false, true))) => (I386Kind::Fastcall, I386Basis::OwnEntry),
        (None, Some((false, false)) | None) => (by_returns, I386Basis::OwnReturns),
    };
    CallConvention::I386(I386Call {
        keeps: 0,
        narrow: 0,
        x87: ir.x87,
        x87_base: 0,
        floats: ir.float_args,
        kind,
        callee_pops: pops,
        stack_words: None,
        basis,
    })
}

/// The entry values of ECX and EDX that the function's own body reads,
/// followed exactly as a callee's interface is (see [`summarize_graph`]): a
/// push or zeroing idiom only saves a register, a write of some of the
/// register's bytes leaves the others an entry value, and a call clobbers
/// the volatile registers. `None` when the body reads another register at
/// entry, or an instruction does not decode: its interface is then not one
/// the model understands. EBP alone is no such register (see below).
fn entry_registers(ir: &crate::ir::FunctionIr) -> Option<(bool, bool)> {
    let graph = own_graph(ir)?;
    let summary = summarize_graph(&graph, &|_| false, &|_| None, &mut |_| CalleeStack {
        pops: Err("depth".to_owned()),
        ..CalleeStack::default()
    });
    // EBP is the frame pointer. A prologue helper (MSVC's __SEH_prolog4,
    // __EH_prolog3) sets it with a call the walk does not model, so a read
    // of EBP is no evidence against the register arguments. Any other
    // register read at entry is outside every 32-bit convention here.
    if (summary.others & !(1 << EBP)) != 0 {
        return None;
    }
    Some((summary.ecx, summary.edx))
}

/// The instructions of a lifted function as the graph the summary walk
/// reads: the same blocks, successors and bytes, with no imports (a call to
/// an import is opaque to the walk, as it is to an unknown callee).
fn own_graph(ir: &crate::ir::FunctionIr) -> Option<FunctionGraph> {
    let mut blocks = Vec::with_capacity(ir.blocks.len());
    for block in &ir.blocks {
        let mut instructions = Vec::with_capacity(block.instructions.len());
        for instruction in &block.instructions {
            let record = InstructionRecord {
                address: instruction.address,
                size: instruction.size,
                bytes: crate::analysis::RecordBytes::from_hex(instruction.bytes.as_str())?,
                text: String::new(),
                flow: crate::analysis::Flow::default(),
                successors: crate::analysis::Successors::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: instruction.pe_import.clone(),
                xbe_kernel_import: None,
            };
            // An instruction whose bytes do not decode may read any
            // register, so the walks cannot claim the body ignores one.
            decode(&record)?;
            instructions.push(record);
        }
        // A `ret` that ends a block with successors is a Delphi
        // `try`/`finally` jump (see `crate::analysis`): it is no exit.
        if !block.successors.is_empty()
            && let Some(last) = instructions.last_mut()
            && decode(last).is_some_and(|instruction| instruction.code() == Code::Retnd)
        {
            last.flow = crate::analysis::Flow::from_static("branch");
            last.successors = block.successors.as_slice().into();
        }
        blocks.push(crate::analysis::Block {
            start: block.start,
            instructions,
            successors: block.successors.as_slice().into(),
        });
    }
    Some(FunctionGraph {
        schema_version: ir.source_schema_version,
        stage: "lifted".to_owned(),
        format: "pe".to_owned(),
        architecture: "i386".to_owned(),
        arm_mode: None,
        entry: ir.entry,
        limits: SUMMARY_LIMITS,
        status: ir.status,
        boundary_confidence: ir.boundary_confidence,
        instruction_count: blocks.iter().map(|block| block.instructions.len()).sum(),
        blocks,
        exception_cleanup: None,
        call_targets: Vec::new(),
        warnings: Vec::new(),
    })
}

#[cfg(test)]
#[path = "x86_32_abi_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "x86_32_abi_cache_tests.rs"]
mod cache_tests;
