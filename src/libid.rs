//! Library-function identification for statically linked run-time code.
//!
//! A stripped image still carries the compiler's own run-time routines:
//! MSVC's start-up and exit registration, the deallocation the compiler
//! calls from deleting destructors, the UCRT's inline `printf` wrappers,
//! GCC's `crtstuff` routines. No table names them. This module names some
//! of them from their code, with rules written from the published shape of
//! each routine (the MSVC and UCRT headers and sources that ship with the
//! compiler, GCC's `crtstuff.c`), not from any other tool's signature data.
//! There is no signature database: each rule is code in this file.
//!
//! Every rule checks what an instruction decoder reads from the image: the
//! calls a routine makes and the import or name each call reaches through
//! the image's own tables, the constants it passes, and its length. A rule
//! that does not hold exactly names nothing; a routine whose shape several
//! library routines share (MSVC's `FID_conflict` cases) is named only when
//! the observed operands decide which one it is.
//!
//! The names are inferred. The caller records them apart from the names
//! a table gives (`NameSource::Identified` in `decompile::callees`), with
//! the rule that matched as their evidence, and they label call targets
//! only: nothing about a routine's convention or extent follows from them.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, Instruction, OpKind, Register};

use crate::image::Image;

/// Longest routine body a rule reads.
const MAX_BODY_BYTES: usize = 512;
/// Instructions of one body a rule reads.
const MAX_BODY_INSTRUCTIONS: usize = 96;
/// Bytes read at once; a body that starts within the last
/// [`MAX_BODY_BYTES`] of a window is read again from the next one.
const WINDOW: usize = 64 * 1024;
/// Function starts decoded in all.
const MAX_STARTS: usize = 1 << 20;
/// Callers with the deleting-destructor shape a routine needs before it is
/// named `operator delete`.
const MIN_DELETE_CALLERS: usize = 3;

/// A routine named from its code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Identified {
    pub address: u64,
    /// The routine's name as its library spells it.
    pub name: String,
    /// The rule that matched: the evidence for the name.
    pub rule: &'static str,
}

/// The integer parameters of the routine a rule names, from its C
/// declaration: `int atexit(void (*)(void))`, `_onexit_t _onexit(_onexit_t)`,
/// `void operator delete(void*, size_t)` and `(void*)`,
/// `int _vsnwprintf(wchar_t*, size_t, const wchar_t*, va_list)` (and the
/// narrow form), `unsigned __int64* __local_stdio_printf_options(void)`,
/// `_tlgWriteTransfer_EventWriteTransfer(hProvider, pEventMetadata,
/// pActivityId, pRelatedActivityId, cData, pData)`, and the `crtstuff`
/// routines, which take none.
pub fn parameters(rule: &str) -> Option<u8> {
    Some(match rule {
        "msvc_onexit" | "msvc_atexit" | "msvc_atexit_inlined" | "msvc_delete_forward" => 1,
        "msvc_sized_delete" => 2,
        "ucrt_vsnprintf" => 4,
        "tracelogging_write_transfer" => 6,
        "ucrt_printf_options" | "gcc_crtstuff" => 0,
        _ => return None,
    })
}

/// What the image's tables already say, for the rules to resolve calls.
pub struct Tables<'a> {
    /// Import slots and the raw name of the import bound to each.
    pub slots: &'a HashMap<u64, String>,
    /// Function starts a table names (import stubs and thunks included),
    /// with the raw name.
    pub functions: &'a HashMap<u64, String>,
    /// The starts among `functions` that are named only for the start they
    /// jump to (a `jmp rel32` thunk): a rule may name them by their own
    /// code.
    pub thunks: &'a HashSet<u64>,
}

/// Where a transfer goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    /// Through the pointer slot at this address (`call [rip+x]`).
    Slot(u64),
    /// To this address (`call rel32`, `jmp rel32` out of the body).
    Direct(u64),
    /// Through a register or computed memory.
    Other,
}

#[derive(Debug, Clone, Copy)]
struct Transfer {
    at: usize,
    call: bool,
    target: Target,
}

/// One decoded routine body: its instructions in address order.
struct Body {
    start: u64,
    instructions: Vec<Instruction>,
    transfers: Vec<Transfer>,
}

/// An import name without the `_o_` prefix of the UCRT's private exports
/// (`api-ms-win-crt-private`): `_o__crt_atexit` is `_crt_atexit`, `_o_free`
/// is `free`. Every other name is returned unchanged.
fn library_name(raw: &str) -> &str {
    raw.strip_prefix("_o_")
        .filter(|rest| !rest.is_empty())
        .unwrap_or(raw)
}

/// Decode the body that starts at `start` in `bytes` (read at `base`). The
/// body ends at the first return, unconditional jump or trap past every
/// forward branch seen so far, or at `end` when the table gave one.
fn decode_body(base: u64, bytes: &[u8], start: u64, end: Option<u64>) -> Option<Body> {
    let offset = usize::try_from(start.checked_sub(base)?).ok()?;
    let available = bytes.get(offset..)?;
    let limit = end
        .and_then(|end| usize::try_from(end.checked_sub(start)?).ok())
        .unwrap_or(MAX_BODY_BYTES)
        .min(MAX_BODY_BYTES)
        .min(available.len());
    let mut decoder = Decoder::with_ip(64, &available[..limit], start, DecoderOptions::NONE);
    let mut instructions = Vec::new();
    let mut furthest = start;
    let mut finished = false;
    while decoder.can_decode() && instructions.len() < MAX_BODY_INSTRUCTIONS {
        let instruction = decoder.decode();
        if instruction.is_invalid() {
            return None;
        }
        let next = instruction.next_ip();
        let flow = instruction.flow_control();
        let inside = |target: u64| target > instruction.ip() && target < start + limit as u64;
        if matches!(
            flow,
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
        ) && instruction.op0_kind() == OpKind::NearBranch64
            && inside(instruction.near_branch_target())
        {
            furthest = furthest.max(instruction.near_branch_target());
        }
        instructions.push(instruction);
        // `hlt` and `ud2` end a path too (`_start` ends in `hlt` after the
        // call to `__libc_start_main`).
        let traps = matches!(
            instruction.mnemonic(),
            iced_x86::Mnemonic::Hlt | iced_x86::Mnemonic::Ud2 | iced_x86::Mnemonic::Int3
        );
        let stops = traps
            || matches!(
                flow,
                FlowControl::Return | FlowControl::Interrupt | FlowControl::Exception
            )
            || (matches!(
                flow,
                FlowControl::UnconditionalBranch | FlowControl::IndirectBranch
            ) && !(instruction.op0_kind() == OpKind::NearBranch64
                && inside(instruction.near_branch_target())));
        if stops && next > furthest {
            finished = true;
            break;
        }
    }
    if !finished && end.is_none() {
        return None;
    }
    let mut transfers = Vec::new();
    for (at, instruction) in instructions.iter().enumerate() {
        let call = match instruction.flow_control() {
            FlowControl::Call | FlowControl::IndirectCall => true,
            FlowControl::UnconditionalBranch | FlowControl::IndirectBranch => false,
            _ => continue,
        };
        let target = match instruction.op0_kind() {
            OpKind::NearBranch64 => {
                let target = instruction.near_branch_target();
                if !call && target > start && target < start + limit as u64 {
                    continue; // a jump within the body
                }
                Target::Direct(target)
            }
            OpKind::Memory if instruction.is_ip_rel_memory_operand() => {
                Target::Slot(instruction.ip_rel_memory_address())
            }
            _ => Target::Other,
        };
        transfers.push(Transfer { at, call, target });
    }
    Some(Body {
        start,
        instructions,
        transfers,
    })
}

/// Bodies decoded before the rules see them: a bound on what is held at
/// once, so the pass over a large image keeps little memory.
const BATCH: usize = 256;

/// The bodies of every start in `starts` (sorted, with the table's end
/// when it has one), read window by window from the executable segments
/// and handed to `visit` [`BATCH`] at a time.
fn bodies(image: &Image, starts: &BTreeMap<u64, Option<u64>>, mut visit: impl FnMut(&[Body])) {
    let mut out = Vec::with_capacity(BATCH);
    let mut seen = 0_usize;
    for segment in image
        .info
        .segments
        .iter()
        .filter(|segment| segment.executable)
    {
        let length = segment.file_size.min(segment.memory_size);
        let end = segment.address.saturating_add(length);
        let mut base = segment.address;
        let mut pending = starts.range(segment.address..end).peekable();
        while pending.peek().is_some() && base < end {
            let read = usize::try_from(end - base).unwrap_or(WINDOW).min(WINDOW);
            let Ok(bytes) = image.read_code(base, read) else {
                visit(&out);
                return;
            };
            // Bodies that start in this window, except those so close to
            // its end that they may run past it (unless it is the last).
            let last = base + read as u64 >= end;
            let cut = if last {
                end
            } else {
                base + (read - MAX_BODY_BYTES) as u64
            };
            while let Some(&(&start, &limit)) = pending.peek() {
                if start >= cut {
                    break;
                }
                pending.next();
                if let Some(body) = decode_body(base, &bytes, start, limit) {
                    out.push(body);
                    seen += 1;
                    if out.len() >= BATCH {
                        visit(&out);
                        out.clear();
                    }
                    if seen >= MAX_STARTS {
                        visit(&out);
                        return;
                    }
                }
            }
            base = cut;
        }
    }
    visit(&out);
}

/// The first three instructions of the Microsoft x64 stack probe (`sub
/// rsp, 10h; mov [rsp], r10; mov [rsp+8], r11`), as the assembler encodes
/// them: where the search for a probe looks at all. The body is then
/// decoded and checked whole ([`is_msvc_x64_stack_probe`]).
const STACK_PROBE_START: [u8; 13] = [
    0x48, 0x83, 0xec, 0x10, 0x4c, 0x89, 0x14, 0x24, 0x4c, 0x89, 0x5c, 0x24, 0x08,
];
/// Bytes of a probe body read for the check: the routine is 78 bytes long.
const MAX_STACK_PROBE_BYTES: usize = 128;
/// Probes named in one image. The C runtime has one; an image linked from
/// several static runtimes may hold a copy of each.
const MAX_STACK_PROBES: usize = 64;

/// Whether the code at the start of `bytes` is the stack probe of the
/// Microsoft x64 C runtime, `__chkstk` (`_alloca_probe` is the same
/// routine), instruction for instruction as `chkstk.asm` gives it:
///
/// ```text
///       sub   rsp, 10h
///       mov   [rsp], r10
///       mov   [rsp+8], r11
///       xor   r11, r11
///       lea   r10, [rsp+18h]      ; the caller's stack pointer
///       sub   r10, rax            ; less the size
///       cmovb r10, r11            ; or 0 when that wraps
///       mov   r11, gs:[10h]       ; the stack limit of the thread
///       cmp   r10, r11
///       jae   done                ; the new frame is already committed
///       and   r10w, 0F000h
/// next: lea   r11, [r11-1000h]
///       mov   byte ptr [r11], 0   ; touch the next page down
///       cmp   r10, r11
///       jne   next
/// done: mov   r10, [rsp]
///       mov   r11, [rsp+8]
///       add   rsp, 10h
///       ret
/// ```
///
/// The system libraries carry a second form that touches each page by a
/// read and loops while the new stack pointer is below the page: `test
/// [r11], r11b` in place of the store and `jb next` in place of `jne next`
/// (ntdll.dll). It is accepted as that pair only.
///
/// Every instruction, operand and branch target is compared; one that
/// differs makes the routine something else. What the accepted body does
/// is read off the listing: it writes R10, R11 and the flags, and restores
/// R10 and R11 from the two slots it saved them in; RAX and every other
/// register are only read; the stack pointer is lowered by 16 and raised
/// by 16; the stores are to its own two slots and, in the first form, one
/// zero byte to each page below the thread's stack limit down to the page
/// of the new stack pointer, all of it below the caller's stack pointer.
pub fn is_msvc_x64_stack_probe(address: u64, bytes: &[u8]) -> bool {
    use iced_x86::{MemorySize, Mnemonic};
    if !bytes.starts_with(&STACK_PROBE_START) {
        return false;
    }
    let mut decoder = Decoder::with_ip(64, bytes, address, DecoderOptions::NONE);
    let mut body = [Instruction::default(); 19];
    for slot in &mut body {
        if !decoder.can_decode() {
            return false;
        }
        *slot = decoder.decode();
        if slot.is_invalid() {
            return false;
        }
    }
    let is = |at: usize, mnemonic: Mnemonic, operands: u32| {
        body[at].mnemonic() == mnemonic
            && body[at].op_count() == operands
            && !body[at].has_lock_prefix()
            && !body[at].has_rep_prefix()
            && !body[at].has_repne_prefix()
    };
    let register = |at: usize, operand: u32, register: Register| {
        body[at].op_kind(operand) == OpKind::Register && body[at].op_register(operand) == register
    };
    // A memory operand `segment:[base + displacement]` with no index.
    let memory = |at: usize, operand: u32, base: Register, displacement: i64, segment: Register| {
        body[at].op_kind(operand) == OpKind::Memory
            && body[at].memory_base() == base
            && body[at].memory_index() == Register::None
            && body[at].memory_displacement64() == displacement as u64
            && body[at].segment_prefix() == segment
    };
    let immediate = |at: usize, value: u64| {
        matches!(
            body[at].op_kind(1),
            OpKind::Immediate8
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate8to16
                | OpKind::Immediate8to32
                | OpKind::Immediate8to64
                | OpKind::Immediate32to64
        ) && body[at].immediate(1) == value
    };
    let branch = |at: usize, to: usize| {
        body[at].op_kind(0) == OpKind::NearBranch64
            && body[at].near_branch_target() == body[to].ip()
    };
    let none = Register::None;
    is(0, Mnemonic::Sub, 2)
        && register(0, 0, Register::RSP)
        && immediate(0, 0x10)
        && is(1, Mnemonic::Mov, 2)
        && memory(1, 0, Register::RSP, 0, none)
        && register(1, 1, Register::R10)
        && is(2, Mnemonic::Mov, 2)
        && memory(2, 0, Register::RSP, 8, none)
        && register(2, 1, Register::R11)
        && is(3, Mnemonic::Xor, 2)
        && register(3, 0, Register::R11)
        && register(3, 1, Register::R11)
        && is(4, Mnemonic::Lea, 2)
        && register(4, 0, Register::R10)
        && memory(4, 1, Register::RSP, 0x18, none)
        && is(5, Mnemonic::Sub, 2)
        && register(5, 0, Register::R10)
        && register(5, 1, Register::RAX)
        && is(6, Mnemonic::Cmovb, 2)
        && register(6, 0, Register::R10)
        && register(6, 1, Register::R11)
        && is(7, Mnemonic::Mov, 2)
        && register(7, 0, Register::R11)
        && memory(7, 1, none, 0x10, Register::GS)
        && body[7].memory_size() == MemorySize::UInt64
        && is(8, Mnemonic::Cmp, 2)
        && register(8, 0, Register::R10)
        && register(8, 1, Register::R11)
        && is(9, Mnemonic::Jae, 1)
        && branch(9, 15)
        && is(10, Mnemonic::And, 2)
        && register(10, 0, Register::R10W)
        && immediate(10, 0xf000)
        && is(11, Mnemonic::Lea, 2)
        && register(11, 0, Register::R11)
        && memory(11, 1, Register::R11, -0x1000, none)
        && memory(12, 0, Register::R11, 0, none)
        && body[12].memory_size() == MemorySize::UInt8
        && ((is(12, Mnemonic::Mov, 2) && immediate(12, 0) && is(14, Mnemonic::Jne, 1))
            || (is(12, Mnemonic::Test, 2)
                && register(12, 1, Register::R11L)
                && is(14, Mnemonic::Jb, 1)))
        && is(13, Mnemonic::Cmp, 2)
        && register(13, 0, Register::R10)
        && register(13, 1, Register::R11)
        && branch(14, 11)
        && is(15, Mnemonic::Mov, 2)
        && register(15, 0, Register::R10)
        && memory(15, 1, Register::RSP, 0, none)
        && body[15].memory_size() == MemorySize::UInt64
        && is(16, Mnemonic::Mov, 2)
        && register(16, 0, Register::R11)
        && memory(16, 1, Register::RSP, 8, none)
        && body[16].memory_size() == MemorySize::UInt64
        && is(17, Mnemonic::Add, 2)
        && register(17, 0, Register::RSP)
        && immediate(17, 0x10)
        && is(18, Mnemonic::Ret, 0)
}

/// The addresses in the executable segments of a PE x86-64 image where the
/// Microsoft x64 stack probe stands ([`is_msvc_x64_stack_probe`]),
/// ascending. The segments are searched for the probe's first bytes, so a
/// probe no table lists as a function (the runtime declares it as a leaf)
/// is found too; each place is then checked whole.
pub fn msvc_x64_stack_probes(image: &Image) -> Vec<u64> {
    let mut found = Vec::new();
    if image.info.architecture != "x86_64" || image.info.format != "pe" {
        return found;
    }
    for segment in image
        .info
        .segments
        .iter()
        .filter(|segment| segment.executable)
    {
        let length = segment.file_size.min(segment.memory_size);
        let end = segment.address.saturating_add(length);
        let mut base = segment.address;
        while base < end {
            let read = usize::try_from(end - base).unwrap_or(WINDOW).min(WINDOW);
            let Ok(bytes) = image.read_code(base, read) else {
                break;
            };
            let last = base + read as u64 >= end;
            // A start so close to the window's end that the body may run
            // past it is looked at from the next window.
            let cut = if last {
                bytes.len()
            } else {
                bytes.len().saturating_sub(MAX_STACK_PROBE_BYTES)
            };
            let mut at = 0;
            while at < cut {
                let Some(skip) = bytes[at..cut].iter().position(|&byte| byte == 0x48) else {
                    break;
                };
                at += skip;
                let rest = &bytes[at..];
                if rest.starts_with(&STACK_PROBE_START) {
                    let address = base + at as u64;
                    let body = &rest[..rest.len().min(MAX_STACK_PROBE_BYTES)];
                    if is_msvc_x64_stack_probe(address, body) {
                        found.push(address);
                        if found.len() >= MAX_STACK_PROBES {
                            return found;
                        }
                    }
                }
                at += 1;
            }
            if last || cut == 0 {
                break;
            }
            base += cut as u64;
        }
    }
    found
}

/// One body, read alone.
fn body_at(image: &Image, start: u64) -> Option<Body> {
    let bytes = image.read_code(start, MAX_BODY_BYTES).ok()?;
    decode_body(start, &bytes, start, None)
}

/// Resolves the names of transfer targets: the tables, then what the rules
/// identified so far.
struct Names<'a> {
    tables: &'a Tables<'a>,
    found: HashMap<u64, Identified>,
}

impl Names<'_> {
    /// The library name a transfer reaches, if a table or a rule names it.
    fn of(&self, target: Target) -> Option<&str> {
        match target {
            Target::Slot(slot) => self.tables.slots.get(&slot).map(|name| library_name(name)),
            Target::Direct(address) => self
                .tables
                .functions
                .get(&address)
                .map(|name| library_name(name))
                .or_else(|| self.found.get(&address).map(|found| found.name.as_str())),
            Target::Other => None,
        }
    }

    fn add(&mut self, address: u64, name: &str, rule: &'static str) {
        if self.tables.functions.contains_key(&address) && !self.tables.thunks.contains(&address) {
            return; // a table's name stands
        }
        self.found.entry(address).or_insert_with(|| Identified {
            address,
            name: name.to_owned(),
            rule,
        });
    }
}

/// The rule of [`Identified::rule`] with this name.
pub(crate) fn rule_named(name: &str) -> Option<&'static str> {
    RULES.iter().copied().find(|rule| *rule == name)
}

/// Every rule that identifies a routine.
const RULES: [&str; 8] = [
    "msvc_onexit",
    "msvc_atexit",
    "msvc_atexit_inlined",
    "msvc_delete_forward",
    "msvc_sized_delete",
    "ucrt_vsnprintf",
    "ucrt_printf_options",
    "gcc_crtstuff",
];

/// Identify the run-time routines of an x86-64 image. `starts` are the
/// function starts the image's own tables declare (PE exception directory,
/// symbols, unwind data), with their ends where given.
pub fn identify(
    image: &Image,
    starts: &BTreeMap<u64, Option<u64>>,
    tables: &Tables<'_>,
) -> Vec<Identified> {
    if image.info.architecture != "x86_64" {
        return Vec::new();
    }
    let mut names = Names {
        tables,
        found: HashMap::new(),
    };
    match image.info.format.as_str() {
        "pe" => msvc(image, starts, &mut names),
        "elf" => crtstuff(image, &mut names),
        _ => {}
    }
    let mut found: Vec<Identified> = names.found.into_values().collect();
    found.sort_by_key(|found| found.address);
    found
}

/// The MSVC and UCRT rules, over every declared function body.
fn msvc(image: &Image, starts: &BTreeMap<u64, Option<u64>>, names: &mut Names<'_>) {
    let mut atexits: Vec<(u64, Target)> = Vec::new();
    let mut getters: HashMap<u64, bool> = HashMap::new();
    let mut callers: HashMap<u64, BTreeSet<u64>> = HashMap::new();
    bodies(image, starts, |batch| {
        exit_registration(batch, names, &mut atexits);
        printf_wrappers(image, batch, names, &mut getters);
        delete_callers(batch, &mut callers);
        tracelogging(batch, names);
    });
    // `atexit` (same file): `return _onexit(f) != nullptr ? 0 : -1;`, one
    // call to the `_onexit` found above and nothing else.
    for (start, target) in atexits {
        if names.of(target) == Some("_onexit") {
            names.add(start, "atexit", "msvc_atexit");
        }
    }
    sized_delete(image, callers, names);
}

/// `_onexit` and, as candidates for `atexit`, the small bodies whose one
/// call or jump converts its result to `0` or `-1`.
fn exit_registration(bodies: &[Body], names: &mut Names<'_>, atexits: &mut Vec<(u64, Target)>) {
    // `_onexit` (vcstartup `utility.cpp`): registers its argument in the
    // module's own onexit table through `_register_onexit_function`, or,
    // when the table is the `-1` sentinel of an EXE that uses the process
    // table, through `_crt_atexit`; it makes no other call. It returns its
    // argument or null. `atexit` with `_onexit` inlined into it (an EXE's
    // vcstartup, PDB-checked in rustfmt.exe) has the same calls and
    // converts that result to `0` or `-1` (`neg; sbb; neg; dec`): it is
    // named `atexit`.
    let negates = |body: &Body| {
        body.instructions
            .iter()
            .any(|instruction| instruction.code() == Code::Sbb_r32_rm32)
    };
    for body in bodies {
        if body.instructions.len() > 40 || body.transfers.len() != 2 {
            continue;
        }
        let called: BTreeSet<&str> = body
            .transfers
            .iter()
            .filter(|transfer| transfer.call)
            .filter_map(|transfer| names.of(transfer.target))
            .collect();
        let sentinel = body.instructions.iter().any(|instruction| {
            instruction.code() == Code::Cmp_rm64_imm8
                && instruction.is_ip_rel_memory_operand()
                && instruction.immediate8to64() == -1
        });
        if sentinel
            && called == BTreeSet::from(["_crt_atexit", "_register_onexit_function"])
            && body.transfers.iter().all(|transfer| transfer.call)
        {
            if negates(body) {
                names.add(body.start, "atexit", "msvc_atexit_inlined");
            } else {
                names.add(body.start, "_onexit", "msvc_onexit");
            }
        }
    }
    for body in bodies {
        if body.instructions.len() <= 12 && body.transfers.len() == 1 && negates(body) {
            atexits.push((body.start, body.transfers[0].target));
        }
    }
}

/// TraceLogging's event writer (`TraceLoggingProvider.h`,
/// `_tlgWriteTransfer_EventWriteTransfer`): it fills the first two event
/// data descriptors with the provider's and the event's metadata, marked
/// with the descriptor types 2 (`EVENT_DATA_DESCRIPTOR_TYPE_PROVIDER_METADATA`)
/// and 1 (`EVENT_DATA_DESCRIPTOR_TYPE_EVENT_METADATA`) in the `Reserved`
/// fields at offsets 0xc and 0x1c, and hands everything to
/// `EventWriteTransfer`, its only call.
fn tracelogging(bodies: &[Body], names: &mut Names<'_>) {
    for body in bodies {
        if body.instructions.len() > 48 || body.transfers.len() != 1 {
            continue;
        }
        if names.of(body.transfers[0].target) != Some("EventWriteTransfer") {
            continue;
        }
        let marks = |offset: u64, kind: u32| {
            body.instructions.iter().any(|instruction| {
                instruction.code() == Code::Mov_rm32_imm32
                    && instruction.op0_kind() == OpKind::Memory
                    && instruction.memory_index() == Register::None
                    && instruction.memory_displacement64() == offset
                    && instruction.immediate32() == kind
            })
        };
        if marks(0xc, 2) && marks(0x1c, 1) {
            names.add(
                body.start,
                "_tlgWriteTransfer_EventWriteTransfer",
                "tracelogging_write_transfer",
            );
        }
    }
}

/// The UCRT's inline wrappers `_vsnwprintf` and `_vsnprintf`
/// (`corecrt_wstdio.h`, `corecrt_stdio.h`): they call
/// `__stdio_common_vswprintf` / `__stdio_common_vsprintf` with the
/// module's printf options (`*__local_stdio_printf_options()`) or-ed with
/// `_CRT_INTERNAL_PRINTF_LEGACY_VSPRINTF_NULL_TERMINATION` (1), their own
/// buffer, count, format and argument list in that order, a null locale,
/// and return `-1` for a negative result. Other wrappers of the same
/// routines pass other options or a locale and are left unnamed.
fn printf_wrappers(
    image: &Image,
    bodies: &[Body],
    names: &mut Names<'_>,
    getters: &mut HashMap<u64, bool>,
) {
    for body in bodies {
        let [first, second] = body.transfers[..] else {
            continue;
        };
        let (true, true, Target::Direct(getter)) = (first.call, second.call, first.target) else {
            continue;
        };
        let wide = match names.of(second.target) {
            Some("__stdio_common_vswprintf") => true,
            Some("__stdio_common_vsprintf") => false,
            _ => continue,
        };
        let is_getter = *getters
            .entry(getter)
            .or_insert_with(|| options_getter(image, getter));
        if !is_getter || !forwards_to_common(body, first.at, second.at) {
            continue;
        }
        let name = if wide { "_vsnwprintf" } else { "_vsnprintf" };
        names.add(body.start, name, "ucrt_vsnprintf");
        names.add(
            getter,
            "__local_stdio_printf_options",
            "ucrt_printf_options",
        );
    }
}

/// `lea rax, [rip+x]; ret`: the shape of `__local_stdio_printf_options`,
/// which returns the address of the module's options variable.
fn options_getter(image: &Image, address: u64) -> bool {
    let Some(body) = body_at(image, address) else {
        return false;
    };
    matches!(&body.instructions[..], [lea, ret]
        if lea.code() == Code::Lea_r64_m
            && lea.op0_register() == Register::RAX
            && lea.is_ip_rel_memory_operand()
            && ret.flow_control() == FlowControl::Return)
}

/// A symbolic value of the forwarding check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sym {
    /// The routine's own integer argument `n` (rcx, rdx, r8, r9).
    Arg(u8),
    Zero,
    /// What the options getter returned.
    Options,
    /// The options value it points to.
    OptionsValue,
    /// That value or-ed with a constant.
    OptionsOr(i64),
}

/// Whether the body hands its four arguments to the common routine called
/// at `common` as `(options | 1, a0, a1, a2, NULL, a3)` after calling the
/// options getter at `getter`, and clamps a negative result to `-1`.
fn forwards_to_common(body: &Body, getter: usize, common: usize) -> bool {
    use Register::{R8, R9, R10, R11, RAX, RCX, RDX, RSP};
    let mut regs: HashMap<Register, Sym> = HashMap::from([
        (RCX, Sym::Arg(0)),
        (RDX, Sym::Arg(1)),
        (R8, Sym::Arg(2)),
        (R9, Sym::Arg(3)),
    ]);
    // Stack slots by their offset from the stack pointer at entry.
    let mut stack: HashMap<i64, Sym> = HashMap::new();
    let mut depth: i64 = 0; // bytes pushed and reserved since entry
    for (at, instruction) in body.instructions.iter().enumerate().take(common + 1) {
        let reg0 = instruction.op0_register().full_register();
        match instruction.code() {
            Code::Push_r64 => depth += 8,
            Code::Sub_rm64_imm8 | Code::Sub_rm64_imm32 if reg0 == RSP => {
                depth += instruction.immediate32to64();
            }
            Code::Mov_r64_rm64 if instruction.op1_kind() == OpKind::Register => {
                match regs.get(&instruction.op1_register()).copied() {
                    Some(value) => regs.insert(reg0, value),
                    None => regs.remove(&reg0),
                };
            }
            Code::Mov_r64_rm64
                if instruction.op1_kind() == OpKind::Memory
                    && instruction.memory_base() == RAX
                    && instruction.memory_index() == Register::None
                    && instruction.memory_displacement64() == 0
                    && regs.get(&RAX) == Some(&Sym::Options) =>
            {
                regs.insert(reg0, Sym::OptionsValue);
            }
            Code::Or_rm64_imm8 | Code::Or_rm64_imm32
                if instruction.op0_kind() == OpKind::Register =>
            {
                match regs.get(&reg0) {
                    Some(Sym::OptionsValue) => {
                        regs.insert(reg0, Sym::OptionsOr(instruction.immediate32to64()));
                    }
                    _ => {
                        regs.remove(&reg0);
                    }
                }
            }
            Code::Mov_rm64_r64 | Code::And_rm64_imm8 | Code::Mov_rm64_imm32
                if instruction.op0_kind() == OpKind::Memory
                    && instruction.memory_base() == RSP
                    && instruction.memory_index() == Register::None =>
            {
                let slot = instruction.memory_displacement64() as i64 - depth;
                let value = match instruction.code() {
                    Code::Mov_rm64_r64 => regs.get(&instruction.op1_register()).copied(),
                    Code::And_rm64_imm8 if instruction.immediate8to64() == 0 => Some(Sym::Zero),
                    Code::Mov_rm64_imm32 if instruction.immediate32to64() == 0 => Some(Sym::Zero),
                    _ => None,
                };
                match value {
                    Some(value) => stack.insert(slot, value),
                    None => stack.remove(&slot),
                };
            }
            _ if at == getter => {
                // The getter is a call: it leaves its result in rax and may
                // clobber every other volatile register.
                for register in [RAX, RCX, RDX, R8, R9, R10, R11] {
                    regs.remove(&register);
                }
                regs.insert(RAX, Sym::Options);
            }
            _ if at == common => {}
            _ => {
                // Any other write to a tracked register forgets it.
                if instruction.op0_kind() == OpKind::Register
                    && instruction.code() != Code::Cmp_rm64_r64
                {
                    regs.remove(&reg0);
                }
            }
        }
    }
    let at_call = |offset: i64| stack.get(&(offset - depth)).copied();
    let forwards = regs.get(&RCX) == Some(&Sym::OptionsOr(1))
        && regs.get(&RDX) == Some(&Sym::Arg(0))
        && regs.get(&R8) == Some(&Sym::Arg(1))
        && regs.get(&R9) == Some(&Sym::Arg(2))
        && at_call(0x20) == Some(Sym::Zero)
        && at_call(0x28) == Some(Sym::Arg(3));
    let clamps = body.instructions[common + 1..]
        .iter()
        .any(|instruction| instruction.code() == Code::Cmovs_r32_rm32);
    forwards && clamps
}

/// The deleting destructors MSVC emits (`??_G`, the scalar deleting
/// destructor) take a flags argument in edx and, when its bit 0 is set,
/// hand the object and its size to `operator delete(void*, size_t)`:
/// `test bl, 1; je; mov edx, <size>; mov rcx, <object>; call <delete>`.
/// The sized `operator delete` of the MSVC run-time library forwards to the
/// unsized one (`delete_scalar_size.cpp`), so its body is a single jump. A
/// routine called that way from at least [`MIN_DELETE_CALLERS`] functions
/// whose own flags test is that one, and whose body is one jump, is named
/// `operator delete`; so is the routine it jumps to, when no table names
/// it. A vector deleting destructor (`??_E`) also tests bit 1 and calls
/// `operator delete[]` on one path; a caller that tests bit 1 is not
/// counted.
fn delete_callers(bodies: &[Body], callers: &mut HashMap<u64, BTreeSet<u64>>) {
    for body in bodies {
        let instructions = &body.instructions;
        let tests = |mask: i64| {
            instructions.iter().any(|instruction| {
                instruction.code() == Code::Test_rm8_imm8
                    && instruction.op0_kind() == OpKind::Register
                    && i64::from(instruction.immediate8()) == mask
            })
        };
        if !tests(1) || tests(2) {
            continue;
        }
        for transfer in &body.transfers {
            let (true, Target::Direct(target)) = (transfer.call, transfer.target) else {
                continue;
            };
            let at = transfer.at;
            if at < 3 {
                continue;
            }
            // Within the three instructions before the call: the size in
            // edx, the object in rcx; before those, the flags test and the
            // branch around the call.
            let window = &instructions[at.saturating_sub(4)..at];
            let size = window.iter().any(|instruction| {
                instruction.code() == Code::Mov_r32_imm32
                    && instruction.op0_register() == Register::EDX
                    && instruction.immediate32() > 0
            });
            let object = window.iter().any(|instruction| {
                instruction.code() == Code::Mov_r64_rm64
                    && instruction.op0_register() == Register::RCX
                    && instruction.op1_kind() == OpKind::Register
            });
            let guarded = window.windows(2).any(|pair| {
                pair[0].code() == Code::Test_rm8_imm8
                    && pair[0].immediate8() == 1
                    && pair[1].flow_control() == FlowControl::ConditionalBranch
                    && pair[1].near_branch_target() == instructions[at].next_ip()
            });
            if size && object && guarded {
                callers.entry(target).or_default().insert(body.start);
            }
        }
    }
}

/// Names the routines [`delete_callers`] found called by enough deleting
/// destructors, when their body is one jump (see the rule's description at
/// [`delete_callers`]).
fn sized_delete(image: &Image, callers: HashMap<u64, BTreeSet<u64>>, names: &mut Names<'_>) {
    let mut found: Vec<(u64, usize)> = callers
        .into_iter()
        .filter(|(_, callers)| callers.len() >= MIN_DELETE_CALLERS)
        .map(|(target, callers)| (target, callers.len()))
        .collect();
    found.sort_unstable();
    for (target, _) in found {
        let Some(body) = body_at(image, target) else {
            continue;
        };
        let [jump] = &body.instructions[..] else {
            continue;
        };
        if jump.code() != Code::Jmp_rel32_64 {
            continue;
        }
        names.add(target, "operator delete", "msvc_sized_delete");
        names.add(
            jump.near_branch_target(),
            "operator delete",
            "msvc_delete_forward",
        );
    }
}

/// GCC's `crtstuff.c` routines, which every GCC-linked x86-64 ELF image
/// carries after its entry point: `deregister_tm_clones` and
/// `register_tm_clones` load `_ITM_deregisterTMCloneTable` /
/// `_ITM_registerTMCloneTable` from the GOT and jump to it when set;
/// `__do_global_dtors_aux` calls `__cxa_finalize` (when present) and
/// `deregister_tm_clones`; `frame_dummy` jumps to `register_tm_clones`.
/// They are found by decoding the routines that follow the entry point.
fn crtstuff(image: &Image, names: &mut Names<'_>) {
    const FOLLOWING: usize = 8;
    let Some(entry) = image.info.entry else {
        return;
    };
    let Ok(bytes) = image.read_code(entry, 4096) else {
        return;
    };
    // The routines after the entry point, each starting at the first
    // instruction past the previous one's end and its padding.
    let mut at = entry;
    let mut found = Vec::new();
    for _ in 0..FOLLOWING {
        let Some(body) = decode_body(entry, &bytes, at, None) else {
            break;
        };
        let mut next = body.instructions.last().map_or(at, Instruction::next_ip);
        found.push(body);
        // Skip padding: nops, int3 and their multi-byte forms.
        let mut decoder = Decoder::with_ip(
            64,
            bytes
                .get(usize::try_from(next - entry).unwrap_or(usize::MAX)..)
                .unwrap_or(&[]),
            next,
            DecoderOptions::NONE,
        );
        while decoder.can_decode() {
            let instruction = decoder.decode();
            if !matches!(
                instruction.mnemonic(),
                iced_x86::Mnemonic::Nop | iced_x86::Mnemonic::Int3
            ) {
                break;
            }
            next = instruction.next_ip();
        }
        at = next;
    }
    let loads_slot = |body: &Body, name: &str| {
        body.instructions.iter().any(|instruction| {
            instruction.code() == Code::Mov_r64_rm64
                && instruction.op0_register() == Register::RAX
                && instruction.is_ip_rel_memory_operand()
                && names
                    .tables
                    .slots
                    .get(&instruction.ip_rel_memory_address())
                    .is_some_and(|slot| slot == name)
        }) && body.transfers.iter().all(|transfer| !transfer.call)
            && body.instructions.len() <= 20
            && body.instructions.iter().any(|instruction| {
                instruction.code() == Code::Jmp_rm64 && instruction.op0_register() == Register::RAX
            })
    };
    let mut deregister = None;
    let mut register = None;
    for body in &found {
        if loads_slot(body, "_ITM_deregisterTMCloneTable") {
            deregister = Some(body.start);
            names.add(body.start, "deregister_tm_clones", "gcc_crtstuff");
        } else if loads_slot(body, "_ITM_registerTMCloneTable") {
            register = Some(body.start);
            names.add(body.start, "register_tm_clones", "gcc_crtstuff");
        }
    }
    for body in &found {
        let targets: Vec<Target> = body
            .transfers
            .iter()
            .map(|transfer| transfer.target)
            .collect();
        let calls_deregister = deregister.is_some_and(|deregister| {
            body.transfers
                .iter()
                .any(|transfer| transfer.call && transfer.target == Target::Direct(deregister))
        });
        let others_finalize = body.transfers.iter().all(|transfer| {
            transfer.call
                && (Some(transfer.target) == deregister.map(Target::Direct)
                    || names.of(transfer.target) == Some("__cxa_finalize"))
        });
        if calls_deregister && others_finalize && body.instructions.len() <= 24 {
            names.add(body.start, "__do_global_dtors_aux", "gcc_crtstuff");
        }
        let jumps_register = register.is_some_and(|register| {
            matches!(targets[..], [Target::Direct(target)] if target == register)
                && !body.transfers[0].call
                && body.instructions.len() <= 2
        });
        if jumps_register {
            names.add(body.start, "frame_dummy", "gcc_crtstuff");
        }
    }
}

#[cfg(test)]
#[path = "libid_tests.rs"]
mod tests;
