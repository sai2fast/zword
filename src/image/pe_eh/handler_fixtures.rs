//! Independently authored PE x64 classification fixtures. The routines are
//! data for the scanner and are never loaded or executed.

pub(super) struct Bytes {
    pub rva: u64,
    pub file_offset: u64,
    pub bytes: Vec<u8>,
}

pub(super) struct Import {
    pub slot_rva: u64,
    pub slot_file_offset: u64,
    pub descriptor_file_offset: u64,
    pub lookup_file_offset: u64,
    pub library: &'static str,
    pub library_file_offset: u64,
    pub name: &'static str,
    pub name_file_offset: u64,
}

pub(super) struct Export {
    pub rva: u64,
    pub ordinal: u32,
    pub directory_file_offset: u64,
    pub address_table_file_offset: u64,
    pub name_pointer_file_offset: u64,
    pub name_ordinal_file_offset: u64,
    pub name: &'static str,
    pub name_file_offset: u64,
    pub target_file_offset: u64,
}

pub(super) struct Fixture {
    pub image_base: u64,
    pub module: Option<(&'static str, u64)>,
    pub code: Vec<Bytes>,
    pub data: Vec<Bytes>,
    pub unwind_rows: Vec<(u64, u64)>,
    pub writable: Vec<(u64, u64)>,
    pub imports: Vec<Import>,
    pub exports: Vec<Export>,
}

pub(super) const IMAGE_BASE: u64 = 0x1_8000_0000;
pub(super) const COOKIE_SLOT: u64 = 0x72c200;
pub(super) const COOKIE_HANDLER: u64 = 0x1f3100;
pub(super) const COMMON: u64 = 0x1f3280;
pub(super) const COOKIE_COMPARE: u64 = 0x1f2150;
pub(super) const IMPORT_FAILURE: u64 = 0x1f2190;
pub(super) const QUIET: u64 = 0x1f2250;
pub(super) const FH4_WRAPPER: u64 = 0x5d6100;
pub(super) const C_WRAPPER: u64 = 0x5d6190;
pub(super) const FH3_WRAPPER: u64 = 0x5d6220;
pub(super) const INLINE_HANDLER: u64 = 0x1f3380;
pub(super) const CALL_HELPER_HANDLER: u64 = 0x1f33c0;
pub(super) const CALL_HELPER: u64 = 0x1f3420;
pub(super) const FAST_FAIL_COMPARE: u64 = 0x1f3490;
pub(super) const FAST_FAIL: u64 = 0x1f34c0;

pub(super) const RUNTIME: &str = "api-ms-win-crt-private-l1-1-0.dll";
pub(super) const C_THUNK: u64 = 0x1f3170;
pub(super) const FH4_THUNK: u64 = 0x1f3180;
pub(super) const FH3_THUNK: u64 = 0x1f31a0;
pub(super) const CLEANUP_THUNK: u64 = 0x1f31b0;
const HANDLER_SLOTS: [u64; 3] = [0x634040, 0x634048, 0x634050];
pub(super) const TERMINATE_SLOT: u64 = 0x634080;
const CLEANUP_SLOT: u64 = 0x634090;

pub(super) const DISPATCHER: u64 = 0x2200;
pub(super) const EXPORT_COMPARE: u64 = 0x2300;
pub(super) const EXPORT_FAILURE: u64 = 0x2340;
pub(super) const UNWINDER: u64 = 0x2380;
pub(super) const TERMINATE_EXPORT: u64 = 0x23a0;
pub(super) const INERT: u64 = 0x23e0;
pub(super) const NOISY: u64 = 0x2400;
pub(super) const CONTINUE_SEARCH: u64 = 0x2430;
pub(super) const INVALID_STORE: u64 = 0x2450;
pub(super) const EXPORT_WRAPPER: u64 = 0x2500;
pub(super) const EXPORT_CHECK_HANDLER: u64 = 0x2580;
pub(super) const EXPORT_HELPER: u64 = 0x25c0;

// Emit transfers from addresses rather than copying relocations or instruction
// streams. The prefix covers the opcode and any ModR/M byte.
pub(super) fn relative(at: u64, prefix: &[u8], target: u64) -> Vec<u8> {
    let end = at + prefix.len() as u64 + 4;
    let displacement = i32::try_from(target as i64 - end as i64).unwrap();
    let mut bytes = prefix.to_vec();
    bytes.extend(displacement.to_le_bytes());
    bytes
}

struct Routine {
    start: u64,
    bytes: Vec<u8>,
}

impl Routine {
    fn new(start: u64) -> Self {
        Self {
            start,
            bytes: Vec::new(),
        }
    }

    fn push(&mut self, instructions: &[u8]) {
        self.bytes.extend_from_slice(instructions);
    }

    fn branch(&mut self, opcode: &[u8], target: u64) {
        self.push(&relative(
            self.start + self.bytes.len() as u64,
            opcode,
            target,
        ));
    }

    fn finish(self) -> Bytes {
        Bytes {
            rva: self.start,
            file_offset: self.start,
            bytes: self.bytes,
        }
    }
}

fn bytes(at: u64, instructions: &[u8]) -> Bytes {
    let mut routine = Routine::new(at);
    routine.push(instructions);
    routine.finish()
}

fn thunk(at: u64, slot: u64) -> Bytes {
    let mut routine = Routine::new(at);
    routine.branch(&[0xff, 0x25], slot); // jmp [rip + slot]
    routine.finish()
}

fn compare(at: u64, failure: u64) -> Bytes {
    let mut routine = Routine::new(at);
    routine.branch(&[0x48, 0x3b, 0x0d], COOKIE_SLOT); // cmp rcx,[rip + cookie]
    routine.push(&[0x74, 5]); // je success over the failure transfer
    routine.branch(&[0xe9], failure);
    routine.push(&[0x4c, 0x8b, 0xd1, 0xc3]); // success: mov r10,rcx; ret
    routine.finish()
}

fn helper(at: u64, check: u64, tail: bool) -> Bytes {
    let mut routine = Routine::new(at);
    routine.push(&[0x4c, 0x8b, 0xd2, 0x41, 0x8b, 0x08]); // mov r10,rdx; mov ecx,[r8]
    if tail {
        routine.branch(&[0xe9], check);
    } else {
        routine.push(&[0x48, 0x83, 0xec, 0x28]);
        routine.branch(&[0xe8], check);
        routine.push(&[0x48, 0x83, 0xc4, 0x28, 0xc3]);
    }
    routine.finish()
}

/// A cookie helper that reads a list of codes from RDX, one switch case a
/// code, as `__GSHandlerCheckCommon` does in MSVC 14.51. A code it does
/// not know calls `failure`.
pub(super) fn unwind_code_helper(at: u64, check: u64, failure: u64) -> Bytes {
    const TABLE: u64 = 84;
    const MAP: u64 = TABLE + 8;
    let mut routine = Routine::new(at);
    // mov [rsp+8],rbx; push rdi; sub rsp,0x20; mov ebx,[r8]; xor edi,edi
    routine.push(&[
        0x48, 0x89, 0x5c, 0x24, 8, 0x57, 0x48, 0x83, 0xec, 0x20, 0x41, 0x8b, 0x18, 0x33, 0xff,
    ]);
    routine.branch(&[0x4c, 0x8d, 0x15], 0); // lea r10,[image base]
    routine.push(&[0x0f, 0xb6, 0x04, 0x3a, 0x3c, 3, 0x77, 48]); // next: movzx eax,byte [rdx+rdi]; cmp al,3; ja unknown
    routine.push(&[0x41, 0x0f, 0xb6, 0x84, 0x02]); // movzx eax,byte [r10+rax+map]
    routine.push(&((at + MAP) as u32).to_le_bytes());
    routine.push(&[0x41, 0x8b, 0x8c, 0x82]); // mov ecx,[r10+rax*4+table]
    routine.push(&((at + TABLE) as u32).to_le_bytes());
    routine.push(&[0x49, 0x03, 0xca, 0xff, 0xe1]); // add rcx,r10; jmp rcx
    routine.push(&[0xff, 0xc7, 0xeb, 3, 0x83, 0xc7, 2]); // one: inc edi; jmp done; two: add edi,2
    routine.push(&[0x3b, 0xfb, 0x72, 0xd7]); // done: cmp edi,ebx; jb next
    routine.push(&[0x48, 0x8b, 0x5c, 0x24, 0x30, 0x48, 0x83, 0xc4, 0x20, 0x5f]); // mov rbx,[rsp+0x30]; add rsp,0x20; pop rdi
    routine.branch(&[0xe9], check);
    routine.branch(&[0xe8], failure); // unknown:
    routine.push(&[0xcc]);
    for case in [52, 56] {
        routine.push(&((at + case) as u32).to_le_bytes());
    }
    routine.push(&[0, 1, 1, 0]);
    routine.finish()
}

fn handler(at: u64, check: u64, inline: bool) -> Bytes {
    let mut routine = Routine::new(at);
    if inline {
        routine.push(&[0x49, 0x8b, 0x41, 0x38, 0x8b, 0x08]); // mov rax,[r9+0x38]; mov ecx,[rax]
    } else {
        routine.push(&[0x48, 0x8b, 0xca, 0x4d, 0x8b, 0x41, 0x38, 0x49, 0x8b, 0xd1]);
        // mov rcx,rdx; mov r8,[r9+0x38]; mov rdx,r9
    }
    routine.push(&[0x48, 0x83, 0xec, 0x38]);
    routine.branch(&[0xe8], check);
    routine.push(&[0xb8, 1, 0, 0, 0, 0x48, 0x83, 0xc4, 0x38, 0xc3]);
    routine.finish()
}

#[derive(Clone, Copy)]
enum Delegate {
    Call(u64),
    CallSlot(u64),
    Tail(u64),
}

fn wrapper(at: u64, common: u64, delegate: Delegate, scope_table: bool) -> Bytes {
    let mut routine = Routine::new(at);
    // Allocate home space, then preserve the four incoming arguments.
    routine.push(&[
        0x48, 0x83, 0xec, 0x58, 0x48, 0x89, 0x4c, 0x24, 0x28, 0x48, 0x89, 0x54, 0x24, 0x30, 0x4c,
        0x89, 0x44, 0x24, 0x38, 0x4c, 0x89, 0x4c, 0x24, 0x40, 0x49, 0x8b, 0x41,
        0x38, // rax = dispatcher->HandlerData
        0x48, 0x8b, 0xca, 0x49, 0x8b, 0xd1,
    ]);
    if scope_table {
        // r8 = HandlerData + 4 + 16 * *(uint32_t *)HandlerData
        routine.push(&[
            0x44, 0x8b, 0x00, 0x49, 0xc1, 0xe0, 4, 0x4e, 0x8d, 0x44, 0x00, 4,
        ]);
    } else {
        routine.push(&[0x4c, 0x8d, 0x40, 4]); // r8 = HandlerData + 4
    }
    routine.branch(&[0xe8], common);
    routine.push(&[
        0x48, 0x8b, 0x4c, 0x24, 0x28, 0x48, 0x8b, 0x54, 0x24, 0x30, 0x4c, 0x8b, 0x44, 0x24, 0x38,
        0x4c, 0x8b, 0x4c, 0x24, 0x40,
    ]);
    if let Delegate::Tail(target) = delegate {
        routine.push(&[0x48, 0x83, 0xc4, 0x58]);
        routine.branch(&[0xe9], target);
    } else {
        match delegate {
            Delegate::Call(target) => routine.branch(&[0xe8], target),
            Delegate::CallSlot(slot) => routine.branch(&[0xff, 0x15], slot),
            Delegate::Tail(_) => unreachable!(),
        }
        routine.push(&[0x48, 0x83, 0xc4, 0x58, 0xc3]);
    }
    routine.finish()
}

fn import(slot: u64, entry: u64, library: &'static str, name: &'static str) -> Import {
    let metadata = 0x820000 + 0x100 * entry;
    Import {
        slot_rva: slot,
        slot_file_offset: slot,
        descriptor_file_offset: metadata,
        lookup_file_offset: metadata + 0x20,
        library,
        library_file_offset: metadata + 0x40,
        name,
        name_file_offset: metadata + 0x80,
    }
}

pub(super) fn import_handlers() -> Fixture {
    let imports = vec![
        import(HANDLER_SLOTS[0], 0, RUNTIME, "__C_specific_handler"),
        import(HANDLER_SLOTS[1], 1, RUNTIME, "__CxxFrameHandler4"),
        import(HANDLER_SLOTS[2], 2, RUNTIME, "__CxxFrameHandler3"),
        import(TERMINATE_SLOT, 3, "kernel32.dll", "TerminateProcess"),
        import(CLEANUP_SLOT, 4, "fixture_runtime.dll", "fixture_cleanup"),
    ];
    let mut failure = Routine::new(IMPORT_FAILURE);
    failure.push(&[0x48, 0x83, 0xec, 0x28]);
    failure.branch(&[0xe8], QUIET);
    failure.push(&[0x48, 0xc7, 0xc1, 0xff, 0xff, 0xff, 0xff]); // mov rcx,-1
    failure.branch(&[0xff, 0x15], TERMINATE_SLOT);
    failure.push(&[0x48, 0x83, 0xc4, 0x28, 0xc3]);
    let code = vec![
        handler(COOKIE_HANDLER, COMMON, false),
        helper(COMMON, COOKIE_COMPARE, true),
        compare(COOKIE_COMPARE, IMPORT_FAILURE),
        failure.finish(),
        bytes(
            QUIET,
            &[
                0x48, 0x83, 0xec, 0x28, 0x89, 0x44, 0x24, 8, 0x48, 0x83, 0xc4, 0x28, 0xc3,
            ],
        ),
        wrapper(FH4_WRAPPER, COMMON, Delegate::Tail(FH4_THUNK), false),
        wrapper(
            C_WRAPPER,
            COMMON,
            Delegate::CallSlot(HANDLER_SLOTS[0]),
            true,
        ),
        wrapper(FH3_WRAPPER, COMMON, Delegate::Call(FH3_THUNK), false),
        thunk(C_THUNK, HANDLER_SLOTS[0]),
        thunk(FH4_THUNK, HANDLER_SLOTS[1]),
        thunk(FH3_THUNK, HANDLER_SLOTS[2]),
        thunk(CLEANUP_THUNK, CLEANUP_SLOT),
        handler(INLINE_HANDLER, FAST_FAIL_COMPARE, true),
        handler(CALL_HELPER_HANDLER, CALL_HELPER, false),
        helper(CALL_HELPER, FAST_FAIL_COMPARE, false),
        compare(FAST_FAIL_COMPARE, FAST_FAIL),
        bytes(FAST_FAIL, &[0xb9, 2, 0, 0, 0, 0xcd, 0x29, 0x90]),
    ];
    let rows = code
        .iter()
        .map(|chunk| (chunk.rva, chunk.rva + chunk.bytes.len() as u64))
        .collect();
    let data = imports
        .iter()
        .map(|row| bytes(row.slot_rva, &[0; 8]))
        .collect();
    Fixture {
        image_base: IMAGE_BASE,
        module: None,
        code,
        data,
        unwind_rows: rows,
        writable: vec![(COOKIE_SLOT, 8)],
        imports,
        exports: Vec::new(),
    }
}

fn export(rva: u64, ordinal: u32, name: &'static str) -> Export {
    let offset = 0x4600 + 0x40 * u64::from(ordinal);
    Export {
        rva,
        ordinal,
        name,
        directory_file_offset: 0x4600,
        target_file_offset: rva,
        address_table_file_offset: offset,
        name_pointer_file_offset: offset + 4,
        name_ordinal_file_offset: offset + 8,
        name_file_offset: offset + 0x10,
    }
}

pub(super) fn export_handlers() -> Fixture {
    let mut dispatcher = Routine::new(DISPATCHER);
    dispatcher.push(&[0x48, 0x83, 0xec, 0x28]);
    dispatcher.branch(&[0xe8], INERT);
    dispatcher.branch(&[0xe8], UNWINDER);
    dispatcher.push(&[0xff, 0xd0, 0xff, 0xd2, 0x41, 0x89, 0x41, 0x48]); // call rax; call rdx; mov [r9+0x48],eax
    dispatcher.push(&[0x48, 0x83, 0xc4, 0x28, 0xc3]);

    let mut failure = Routine::new(EXPORT_FAILURE);
    failure.push(&[
        0x48, 0x83, 0xec, 0x28, 0x48, 0xc7, 0xc1, 0xff, 0xff, 0xff, 0xff,
    ]);
    failure.branch(&[0xe8], TERMINATE_EXPORT);
    failure.push(&[0x48, 0x83, 0xc4, 0x28, 0xc3]);

    let code = vec![
        dispatcher.finish(),
        compare(EXPORT_COMPARE, EXPORT_FAILURE),
        failure.finish(),
        bytes(UNWINDER, &[0xc3]),
        bytes(INERT, &[0xc3]),
        bytes(NOISY, &[0x48, 0x89, 0x11, 0xc3]), // mov [rcx],rdx; ret
        bytes(
            TERMINATE_EXPORT,
            &[0x4c, 0x8b, 0xd1, 0xb8, 0x41, 0x01, 0, 0, 0x0f, 0x05, 0xc3],
        ),
        bytes(CONTINUE_SEARCH, &[0xb8, 1, 0, 0, 0, 0xc3]),
        bytes(INVALID_STORE, &[0x49, 0x89, 0x01, 0xb8, 2, 0, 0, 0, 0xc3]),
        wrapper(
            EXPORT_WRAPPER,
            EXPORT_HELPER,
            Delegate::Call(DISPATCHER),
            true,
        ),
        handler(EXPORT_CHECK_HANDLER, EXPORT_HELPER, false),
        helper(EXPORT_HELPER, EXPORT_COMPARE, true),
    ];
    let rows = code
        .iter()
        .map(|chunk| (chunk.rva, chunk.rva + chunk.bytes.len() as u64))
        .collect();
    Fixture {
        image_base: IMAGE_BASE,
        module: Some(("ntdll.dll", 0x4620)),
        code,
        data: Vec::new(),
        unwind_rows: rows,
        writable: vec![(COOKIE_SLOT, 8)],
        imports: Vec::new(),
        exports: vec![
            export(DISPATCHER, 1, "__C_specific_handler"),
            export(UNWINDER, 2, "RtlUnwindEx"),
            export(TERMINATE_EXPORT, 3, "NtTerminateProcess"),
        ],
    }
}
// Original synthetic FuncInfo4 data shared by the field decoder and sparse PE tests.
pub(super) const SCOPE_DATA: u64 = 0x6e5200;
pub(super) const SCOPE_INFO: u64 = SCOPE_DATA + 4;
pub(super) const SCOPE_BEGIN: u64 = 0x350500;
pub(super) const SCOPE_END: u64 = SCOPE_BEGIN + 0x60;
pub(super) const SCOPE_CATCH: u64 = 0x5de700;
pub(super) const SCOPE_CONTINUATION: u64 = SCOPE_BEGIN + 0x28;
pub(super) const SCOPE_ACTIONS: [(u64, u8); 3] = [(CLEANUP_THUNK, 3), (0x344780, 1), (0x189810, 2)];

pub(super) fn scope_fh4() -> Vec<u8> {
    const UNWIND: u64 = SCOPE_DATA + 0x20;
    const TRIES: u64 = SCOPE_DATA + 0x40;
    const CATCHES: u64 = SCOPE_DATA + 0x50;
    const IP: u64 = SCOPE_DATA + 0x60;
    let mut bytes = vec![0; 0x65];
    let mut place = |rva: u64, data: &[u8]| {
        bytes[(rva - SCOPE_DATA) as usize..][..data.len()].copy_from_slice(data);
    };
    let word = |rva: u64| (rva as u32).to_le_bytes();
    place(SCOPE_DATA, &word(SCOPE_INFO));
    let mut info = vec![0x18]; // Inline unwind map and try map.
    for rva in [UNWIND, TRIES, IP] {
        info.extend(word(rva));
    }
    place(SCOPE_INFO, &info);

    let mut unwind = vec![6]; // Three states.
    // Each row points back to the preceding row, or to the map start for state 0.
    for ((rva, kind), distance) in SCOPE_ACTIONS.into_iter().zip([1, 5, 6]) {
        unwind.push((distance << 2 | kind) << 1);
        unwind.extend(word(rva));
        if kind != 3 {
            unwind.push(0x30); // Frame displacement 0x18.
        }
    }
    place(UNWIND, &unwind);
    let mut tries = vec![2, 0, 0, 2]; // One try entry with state 0 and catch state 1.
    tries.extend(word(CATCHES));
    place(TRIES, &tries);
    let mut catches = vec![2, 0x18]; // One catch and one absolute continuation.
    catches.extend(word(SCOPE_CATCH));
    catches.extend(word(SCOPE_CONTINUATION));
    place(CATCHES, &catches);
    place(IP, &[4, 0, 2, 0x20, 0]); // State 0 covers the first 16 bytes.
    bytes
}
