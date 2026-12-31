//! Synthetic Apple kernelcaches built byte by byte from the public formats
//! (mach-o/loader.h, mach-o/fixup-chains.h, xnu sysent/syscall_sw/mig.h,
//! libkern kmod.h, the Arm A64 encodings). Expected values in the tests are
//! the values written here, never values read back through zword.
//!
//! Included by `tests/kernelcache.rs` and `tests/hostile_inputs.rs`.
#![allow(dead_code)]

pub const BASE: u64 = 0xffff_fe00_0700_4000;

// Layout of the fileset collection (file offset == address - BASE).
pub const TEXT: u64 = 0x0;
pub const KERNEL_HEADER: u64 = 0x1000;
pub const KEXT_HEADER: u64 = 0x2000;
pub const PRELINK_INFO: u64 = 0x4000;
pub const TEXT_EXEC: u64 = 0x8000;
pub const KEXT_CODE: u64 = 0x14000;
pub const DATA_CONST: u64 = 0x18000;
pub const KEXT_DATA: u64 = 0x24000;
pub const LINKEDIT: u64 = 0x28000;
pub const FILE_SIZE: u64 = 0x2c000;

// Kernel code.
pub const SYSCALL_HANDLERS: u64 = 0x8000; // 4 bytes per syscall number
pub const ENOSYS: u64 = 0x9000;
pub const KERN_INVALID: u64 = 0x9100;
pub const TRAP_HANDLERS: u64 = 0x9200; // 4 bytes per trap number
pub const MIG_SERVER: u64 = 0x9600;
pub const MIG_STUBS: u64 = 0x9700; // 4 bytes per routine
pub const MIG_VM_SERVER: u64 = 0x9680;
pub const MIG_VM_STUBS: u64 = 0x9800; // 4 bytes per routine
pub const METACLASS_CTOR: u64 = 0xa000;
pub const GETMETA_OSOBJECT: u64 = 0xa100;
pub const GETMETA_IOSERVICE: u64 = 0xa110;
pub const F_FREE: u64 = 0xa200;
pub const F_INIT: u64 = 0xa210;
pub const F_START_IOSERVICE: u64 = 0xa220;
pub const KERNEL_INIT: u64 = 0xa400;
pub const PANIC_SITE: u64 = 0xa800;
pub const PANIC: u64 = 0xa900;
// Kext code.
pub const KEXT_STUB: u64 = 0x14000;
pub const GETMETA_DRIVER: u64 = 0x14100;
pub const F_START_DRIVER: u64 = 0x14200;
pub const KMOD_START: u64 = 0x14300;
pub const KMOD_STOP: u64 = 0x14310;
pub const KEXT_INIT: u64 = 0x14400;
// Kernel data.
pub const SYSENT: u64 = 0x18000;
pub const SYSCALL_COUNT: usize = 556;
pub const MACH_TRAPS: u64 = 0x1c000;
pub const MIG_SUBSYSTEM: u64 = 0x1d000;
pub const MIG_ROUTINES: u32 = 43;
pub const MIG_VM_SUBSYSTEM: u64 = 0x1d800;
pub const MIG_VM_ROUTINES: u32 = 22;
pub const META_OSOBJECT: u64 = 0x1e000;
pub const META_IOSERVICE: u64 = 0x1e100;
pub const VTABLE_OSOBJECT: u64 = 0x1f000;
pub const VTABLE_IOSERVICE: u64 = 0x1f100;
pub const STRINGS: u64 = 0x20000;
// Kext data.
pub const GOT: u64 = 0x24000;
pub const META_DRIVER: u64 = 0x24100;
pub const DRIVER_NAME: u64 = 0x24200;
pub const VTABLE_DRIVER: u64 = 0x24300;
pub const KMOD_INFO: u64 = 0x24800;

pub const KEXT_ID: &str = "com.example.driver";
/// The kernel's LC_UNIXTHREAD pc, outside the collection as in iOS 17+.
pub const KERNEL_ENTRY_OUTSIDE: u64 = 0xffff_fc00_0ebb_4000;

pub fn va(offset: u64) -> u64 {
    BASE + offset
}

// ---------------------------------------------------------------------------
// A64 encodings (Arm ARM C6).

pub const RET: u32 = 0xd65f_03c0;
pub const RETAB: u32 = 0xd65f_0fff;
pub const PACIBSP: u32 = 0xd503_237f;
pub const BR_X16: u32 = 0xd61f_0200;
pub const BTI_C: u32 = 0xd503_245f;
/// STR x8, [sp, #0].
pub const STR_X8_SP: u32 = 0xf900_03e8;

pub fn adrp(rd: u32, pc: u64, target: u64) -> u32 {
    let pages = ((target >> 12) as i64 - (pc >> 12) as i64) as u64;
    let immlo = (pages & 3) as u32;
    let immhi = ((pages >> 2) & 0x7ffff) as u32;
    0x9000_0000 | (immlo << 29) | (immhi << 5) | rd
}

pub fn add_imm(rd: u32, rn: u32, imm: u64) -> u32 {
    assert!(imm < 0x1000);
    0x9100_0000 | ((imm as u32) << 10) | (rn << 5) | rd
}

pub fn ldr_imm(rt: u32, rn: u32, offset: u64) -> u32 {
    assert!(offset.is_multiple_of(8) && offset / 8 < 0x1000);
    0xf940_0000 | (((offset / 8) as u32) << 10) | (rn << 5) | rt
}

pub fn movz_w(rd: u32, imm: u16) -> u32 {
    0x5280_0000 | (u32::from(imm) << 5) | rd
}

/// MOV Xd, XZR (ORR Xd, XZR, XZR).
pub fn mov_x_zero(rd: u32) -> u32 {
    0xaa1f_03e0 | rd
}

pub fn bl(pc: u64, target: u64) -> u32 {
    let delta = ((target as i64 - pc as i64) / 4) as u32 & 0x03ff_ffff;
    0x9400_0000 | delta
}

/// The address in the page of `target` plus its low 12 bits, for ADRP+ADD.
pub fn adrp_add(rd: u32, pc: u64, target: u64) -> [u32; 2] {
    [adrp(rd, pc, target), add_imm(rd, rd, target & 0xfff)]
}

// ---------------------------------------------------------------------------
// Byte helpers.

pub struct Bytes(pub Vec<u8>);

impl Bytes {
    pub fn u16(&mut self, at: u64, value: u16) {
        self.0[at as usize..at as usize + 2].copy_from_slice(&value.to_le_bytes());
    }
    pub fn u32(&mut self, at: u64, value: u32) {
        self.0[at as usize..at as usize + 4].copy_from_slice(&value.to_le_bytes());
    }
    pub fn u64(&mut self, at: u64, value: u64) {
        self.0[at as usize..at as usize + 8].copy_from_slice(&value.to_le_bytes());
    }
    pub fn put(&mut self, at: u64, bytes: &[u8]) {
        self.0[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
    }
    pub fn code(&mut self, at: u64, words: &[u32]) {
        for (index, word) in words.iter().enumerate() {
            self.u32(at + index as u64 * 4, *word);
        }
    }
}

fn name16(name: &str) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..name.len()].copy_from_slice(name.as_bytes());
    out
}

/// One LC_SEGMENT_64 with optional sections (segment, section names).
pub fn segment_command(
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    prot: u32,
    sections: &[(&str, u64, u64)],
) -> Vec<u8> {
    let mut command = Vec::new();
    command.extend(0x19u32.to_le_bytes());
    command.extend(((72 + 80 * sections.len()) as u32).to_le_bytes());
    command.extend(name16(name));
    for value in [vmaddr, vmsize, fileoff, filesize] {
        command.extend(value.to_le_bytes());
    }
    command.extend(prot.to_le_bytes());
    command.extend(prot.to_le_bytes());
    command.extend((sections.len() as u32).to_le_bytes());
    command.extend(0u32.to_le_bytes());
    for (section, address, size) in sections {
        command.extend(name16(section));
        command.extend(name16(name));
        command.extend(address.to_le_bytes());
        command.extend(size.to_le_bytes());
        command.extend(((address - BASE) as u32).to_le_bytes()); // offset
        command.extend([0u8; 12]); // align, reloff, nreloc
        command.extend(0u32.to_le_bytes()); // flags
        command.extend([0u8; 12]); // reserved1..3
    }
    command
}

pub fn fileset_entry(id: &str, vmaddr: u64, fileoff: u64) -> Vec<u8> {
    let mut command = Vec::new();
    let size = (32 + id.len() + 1).div_ceil(8) * 8;
    command.extend(0x8000_0035u32.to_le_bytes());
    command.extend((size as u32).to_le_bytes());
    command.extend(vmaddr.to_le_bytes());
    command.extend(fileoff.to_le_bytes());
    command.extend(32u32.to_le_bytes());
    command.extend(0u32.to_le_bytes());
    command.extend(id.as_bytes());
    command.resize(size, 0);
    command
}

/// LC_UNIXTHREAD with ARM_THREAD_STATE64 (flavor 6, 68 words): pc after
/// x0-x28, fp, lr and sp.
pub fn unix_thread(pc: u64) -> Vec<u8> {
    let mut command = Vec::new();
    command.extend(5u32.to_le_bytes());
    command.extend((16 + 68 * 4u32).to_le_bytes());
    command.extend(6u32.to_le_bytes());
    command.extend(68u32.to_le_bytes());
    let mut state = vec![0u8; 68 * 4];
    state[32 * 8..32 * 8 + 8].copy_from_slice(&pc.to_le_bytes());
    command.extend(state);
    command
}

fn linkedit_command(command: u32, offset: u64, size: u64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(command.to_le_bytes());
    out.extend(16u32.to_le_bytes());
    out.extend((offset as u32).to_le_bytes());
    out.extend((size as u32).to_le_bytes());
    out
}

pub fn mach_header(file_type: u32, commands: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(0xfeed_facfu32.to_le_bytes());
    out.extend(0x0100_000cu32.to_le_bytes()); // CPU_TYPE_ARM64
    out.extend(0x8000_0002u32.to_le_bytes()); // arm64e with capability bit
    out.extend(file_type.to_le_bytes());
    out.extend((commands.len() as u32).to_le_bytes());
    out.extend((commands.iter().map(Vec::len).sum::<usize>() as u32).to_le_bytes());
    out.extend(0u32.to_le_bytes());
    out.extend(0u32.to_le_bytes());
    for command in commands {
        out.extend(command);
    }
    out
}

// ---------------------------------------------------------------------------
// Chained fixups, DYLD_CHAINED_PTR_64_KERNEL_CACHE (8): target:30
// cacheLevel:2 diversity:16 addrDiv:1 key:2 next:12 isAuth:1, stride 4.

#[derive(Clone, Copy)]
pub struct Auth {
    pub key: u8,
    pub diversity: u16,
    pub address_diversity: bool,
}

pub struct Pointer {
    pub at: u64,
    pub target: u64,
    pub auth: Option<Auth>,
}

pub fn kernel_cache_pointer(target_offset: u64, auth: Option<Auth>, next: u64) -> u64 {
    assert!(target_offset < 1 << 30 && next < 1 << 12);
    let mut raw = target_offset | (next << 51);
    if let Some(auth) = auth {
        raw |= 1 << 63;
        raw |= u64::from(auth.diversity) << 32;
        raw |= u64::from(auth.address_diversity) << 48;
        raw |= u64::from(auth.key) << 49;
    }
    raw
}

/// Write the chains for `pointers` (all inside one segment that starts at
/// `segment_offset` with 16 KiB pages) and return the
/// LC_DYLD_CHAINED_FIXUPS payload.
pub fn chain_pointers(
    bytes: &mut Bytes,
    pointers: &mut [Pointer],
    segment_index: u32,
    segment_count: u32,
    segment_offset: u64,
    page_count: u16,
) -> Vec<u8> {
    pointers.sort_by_key(|pointer| pointer.at);
    let page = 0x4000u64;
    let mut page_starts = vec![0xffffu16; page_count as usize];
    for (index, pointer) in pointers.iter().enumerate() {
        let page_index = ((pointer.at - segment_offset) / page) as usize;
        let next = pointers
            .get(index + 1)
            .filter(|next| (next.at - segment_offset) / page == page_index as u64)
            .map_or(0, |next| (next.at - pointer.at) / 4);
        if page_starts[page_index] == 0xffff {
            page_starts[page_index] = ((pointer.at - segment_offset) % page) as u16;
        }
        bytes.u64(
            pointer.at,
            kernel_cache_pointer(pointer.target, pointer.auth, next),
        );
    }
    // dyld_chained_fixups_header (28 bytes, padded to 32).
    let mut blob = Vec::new();
    blob.extend(0u32.to_le_bytes()); // fixups_version
    blob.extend(32u32.to_le_bytes()); // starts_offset
    blob.extend(0u32.to_le_bytes()); // imports_offset
    blob.extend(0u32.to_le_bytes()); // symbols_offset
    blob.extend(0u32.to_le_bytes()); // imports_count
    blob.extend(1u32.to_le_bytes()); // imports_format
    blob.extend(0u32.to_le_bytes()); // symbols_format
    blob.resize(32, 0);
    // dyld_chained_starts_in_image.
    let starts_in_image = blob.len();
    blob.extend(segment_count.to_le_bytes());
    let info_at = blob.len();
    blob.resize(info_at + 4 * segment_count as usize, 0);
    let segment_info = blob.len() - starts_in_image;
    blob[info_at + 4 * segment_index as usize..info_at + 4 * segment_index as usize + 4]
        .copy_from_slice(&(segment_info as u32).to_le_bytes());
    // dyld_chained_starts_in_segment.
    let size = 22 + 2 * page_count as u32;
    blob.extend(size.to_le_bytes());
    blob.extend(0x4000u16.to_le_bytes());
    blob.extend(8u16.to_le_bytes()); // DYLD_CHAINED_PTR_64_KERNEL_CACHE
    blob.extend(segment_offset.to_le_bytes());
    blob.extend(0u32.to_le_bytes()); // max_valid_pointer
    blob.extend(page_count.to_le_bytes());
    for start in page_starts {
        blob.extend(start.to_le_bytes());
    }
    blob
}

// ---------------------------------------------------------------------------
// XNU constants for the tables written below.

/// Return type and argument count of syscall `number` in the fixture: the
/// probe rows match bsd/kern/syscalls.master, others are arbitrary.
pub fn syscall_shape(number: usize) -> (u32, u16) {
    match number {
        1 => (0, 1),
        2 => (1, 0),
        3 | 4 => (6, 3),
        5 => (1, 3),
        6 => (1, 1),
        7 => (1, 4),
        _ => (1, (number % 4) as u16),
    }
}

/// Reserved numbers in the fixture (handled by `enosys`).
pub fn syscall_reserved(number: usize) -> bool {
    matches!(
        number,
        8 | 11 | 17 | 19 | 21 | 22 | 38 | 40 | 44 | 45 | 62 | 63 | 64
    )
}

/// Mach trap argument counts written into the fixture.
pub fn trap_shape(number: usize) -> Option<u32> {
    match number {
        10 => Some(4),
        26..=29 => Some(0),
        31 => Some(7),
        36 => Some(1),
        100 => Some(8),
        _ => None,
    }
}

/// The `ptrauth_string_discriminator` of a mangled name, computed here with
/// an independent SipHash-2-4 (SipHash paper, Aumasson and Bernstein) over
/// the key Clang uses for stable pointer authentication hashes.
pub fn discriminator(text: &str) -> u16 {
    let key: [u8; 16] = [
        0xb5, 0xd4, 0xc9, 0xeb, 0x79, 0x10, 0x4a, 0x79, 0x6f, 0xec, 0x8b, 0x1b, 0x42, 0x87, 0x81,
        0xd4,
    ];
    ((siphash(&key, text.as_bytes()) % 0xffff) + 1) as u16
}

fn siphash(key: &[u8; 16], message: &[u8]) -> u64 {
    let k0 = u64::from_le_bytes(key[..8].try_into().unwrap());
    let k1 = u64::from_le_bytes(key[8..].try_into().unwrap());
    let mut v = [
        k0 ^ 0x736f6d6570736575,
        k1 ^ 0x646f72616e646f6d,
        k0 ^ 0x6c7967656e657261,
        k1 ^ 0x7465646279746573,
    ];
    fn sip_round(v: &mut [u64; 4]) {
        v[0] = v[0].wrapping_add(v[1]);
        v[2] = v[2].wrapping_add(v[3]);
        v[1] = v[1].rotate_left(13) ^ v[0];
        v[3] = v[3].rotate_left(16) ^ v[2];
        v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[1]);
        v[0] = v[0].wrapping_add(v[3]);
        v[1] = v[1].rotate_left(17) ^ v[2];
        v[3] = v[3].rotate_left(21) ^ v[0];
        v[2] = v[2].rotate_left(32);
    }
    let mut padded = message.to_vec();
    padded.resize(message.len() / 8 * 8 + 8, 0);
    let last = padded.len() - 1;
    padded[last] = message.len() as u8;
    for &block in padded.as_chunks::<8>().0 {
        let m = u64::from_le_bytes(block);
        v[3] ^= m;
        sip_round(&mut v);
        sip_round(&mut v);
        v[0] ^= m;
    }
    v[2] ^= 0xff;
    for _ in 0..4 {
        sip_round(&mut v);
    }
    v[0] ^ v[1] ^ v[2] ^ v[3]
}

pub const MANGLED_FREE: &str = "_ZN8OSObject4freeEv";
pub const MANGLED_INIT: &str = "_ZN8OSObject4initEv";
pub const MANGLED_START: &str = "_ZN9IOService5startEPS_";

fn ia(text: &str) -> Option<Auth> {
    Some(Auth {
        key: 0,
        diversity: discriminator(text),
        address_diversity: true,
    })
}

fn plist() -> Vec<u8> {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<plist version=\"1.0\"><dict>\
         <key>_PrelinkInfoDictionary</key><array>\
         <dict><key>CFBundleIdentifier</key><string>com.apple.kernel</string>\
         <key>CFBundleVersion</key><string>27.2.0</string></dict>\
         <dict><key>CFBundleIdentifier</key><string ID=\"7\">{KEXT_ID}</string>\
         <key>CFBundleVersion</key><string>1.0</string>\
         <key>_PrelinkKmodInfo</key><integer size=\"64\">0x{:x}</integer></dict>\
         </array></dict></plist>\n",
        va(KMOD_INFO)
    )
    .into_bytes()
}

/// An arm64e MH_FILESET kernel collection with a kernel and one kext.
pub fn fileset_kernelcache() -> Vec<u8> {
    let mut bytes = Bytes(vec![0u8; FILE_SIZE as usize]);
    let mut pointers: Vec<Pointer> = Vec::new();
    let mut pointer = |at: u64, target: u64, auth: Option<Auth>| {
        pointers.push(Pointer { at, target, auth });
    };

    // --- kernel code --------------------------------------------------------
    for number in 0..SYSCALL_COUNT {
        bytes.u32(SYSCALL_HANDLERS + number as u64 * 4, RET);
    }
    for at in [
        ENOSYS,
        KERN_INVALID,
        MIG_SERVER,
        MIG_VM_SERVER,
        METACLASS_CTOR,
        F_FREE,
        F_INIT,
        F_START_IOSERVICE,
        PANIC,
    ] {
        bytes.u32(at, RET);
    }
    for number in 0..128 {
        bytes.u32(TRAP_HANDLERS + number * 4, RET);
    }
    for index in 0..u64::from(MIG_ROUTINES) {
        bytes.u32(MIG_STUBS + index * 4, RET);
    }
    for index in 0..u64::from(MIG_VM_ROUTINES) {
        bytes.u32(MIG_VM_STUBS + index * 4, RET);
    }
    for (function, meta) in [
        (GETMETA_OSOBJECT, META_OSOBJECT),
        (GETMETA_IOSERVICE, META_IOSERVICE),
    ] {
        let [a, b] = adrp_add(0, va(function), va(meta));
        bytes.code(function, &[a, b, RET]);
    }
    // Static initializers: OSMetaClass(this, name, super, size).
    let strings = [("OSObject", STRINGS), ("IOService", STRINGS + 0x10)];
    for (name, at) in strings {
        bytes.put(at, name.as_bytes());
    }
    bytes.put(STRINGS + 0x40, b"%s: unexpected state %d\0");
    bytes.put(STRINGS + 0x80, b"vm_object_lock_fail\0");
    let mut code = vec![PACIBSP];
    let mut pc = va(KERNEL_INIT) + 4;
    let emit = |code: &mut Vec<u32>, pc: &mut u64, words: &[u32]| {
        code.extend_from_slice(words);
        *pc += 4 * words.len() as u64;
    };
    for (meta, name, superclass, size) in [
        (META_OSOBJECT, STRINGS, None, 0x10u16),
        (META_IOSERVICE, STRINGS + 0x10, Some(META_OSOBJECT), 0x88),
    ] {
        let words = adrp_add(0, pc, va(meta));
        emit(&mut code, &mut pc, &words);
        let words = adrp_add(1, pc, va(name));
        emit(&mut code, &mut pc, &words);
        match superclass {
            Some(superclass) => {
                let words = adrp_add(2, pc, va(superclass));
                emit(&mut code, &mut pc, &words);
            }
            None => emit(&mut code, &mut pc, &[mov_x_zero(2)]),
        }
        emit(&mut code, &mut pc, &[movz_w(3, size)]);
        let call = bl(pc, va(METACLASS_CTOR));
        emit(&mut code, &mut pc, &[call]);
    }
    code.push(RETAB);
    bytes.code(KERNEL_INIT, &code);
    // A panic call whose format names the function.
    let mut code = vec![PACIBSP];
    let mut pc = va(PANIC_SITE) + 4;
    let words = adrp_add(0, pc, va(STRINGS + 0x40));
    emit(&mut code, &mut pc, &words);
    // Darwin arm64 passes the variadic __func__ argument on the stack.
    let words = adrp_add(8, pc, va(STRINGS + 0x80));
    emit(&mut code, &mut pc, &words);
    emit(&mut code, &mut pc, &[STR_X8_SP]);
    let call = bl(pc, va(PANIC));
    emit(&mut code, &mut pc, &[call]);
    code.push(RETAB);
    bytes.code(PANIC_SITE, &code);

    // --- kext code ------------------------------------------------------------
    // Stub: ADRP x16, GOT; LDR x16, [x16, #0]; BR x16.
    bytes.code(
        KEXT_STUB,
        &[
            adrp(16, va(KEXT_STUB), va(GOT)),
            ldr_imm(16, 16, GOT & 0xfff),
            BR_X16,
        ],
    );
    // With a BTI c landing pad, as arm64e kernels build it.
    let [a, b] = adrp_add(0, va(GETMETA_DRIVER) + 4, va(META_DRIVER));
    bytes.code(GETMETA_DRIVER, &[BTI_C, a, b, RET]);
    for at in [F_START_DRIVER, KMOD_START, KMOD_STOP] {
        bytes.u32(at, RET);
    }
    bytes.put(DRIVER_NAME, b"MyDriver\0");
    let mut code = vec![PACIBSP];
    let mut pc = va(KEXT_INIT) + 4;
    let words = adrp_add(0, pc, va(META_DRIVER));
    emit(&mut code, &mut pc, &words);
    let words = adrp_add(1, pc, va(DRIVER_NAME));
    emit(&mut code, &mut pc, &words);
    // The superclass metaclass comes through the GOT: ADRP x2; LDR x2.
    let words = [adrp(2, pc, va(GOT + 8)), ldr_imm(2, 2, (GOT + 8) & 0xfff)];
    emit(&mut code, &mut pc, &words);
    emit(&mut code, &mut pc, &[movz_w(3, 0x100)]);
    let call = bl(pc, va(KEXT_STUB));
    emit(&mut code, &mut pc, &[call]);
    code.push(RETAB);
    bytes.code(KEXT_INIT, &code);

    // --- kernel data: sysent -------------------------------------------------
    for number in 0..SYSCALL_COUNT {
        let at = SYSENT + number as u64 * 24;
        let handler = if syscall_reserved(number) {
            ENOSYS
        } else {
            SYSCALL_HANDLERS + number as u64 * 4
        };
        pointer(at, handler, None);
        let (return_type, arg_count) = syscall_shape(number);
        bytes.u32(at + 16, return_type);
        bytes.u16(at + 20, arg_count);
        bytes.u16(at + 22, arg_count * 4);
    }
    // mach_trap_table: {int argc; handler; int u32_words} in 24 bytes.
    for number in 0..128u64 {
        let at = MACH_TRAPS + number * 24;
        match trap_shape(number as usize) {
            Some(argc) => {
                // Recent kernels pack {u8 arg_count, u8 u32_words, u8
                // returns_port, u8 pad}; trap 26..=29 return ports.
                let returns_port = u32::from((26..=29).contains(&number));
                bytes.u32(at, argc | (argc << 8) | (returns_port << 16));
                pointer(at + 8, TRAP_HANDLERS + number * 4, None);
                bytes.u32(at + 16, argc);
            }
            None => pointer(at + 8, KERN_INVALID, None),
        }
    }
    // MIG: mach_port subsystem, classic 40-byte routine descriptors.
    pointer(
        MIG_SUBSYSTEM,
        MIG_SERVER,
        Some(Auth {
            key: 0,
            diversity: 0,
            address_diversity: true,
        }),
    );
    bytes.u32(MIG_SUBSYSTEM + 8, 3200);
    bytes.u32(MIG_SUBSYSTEM + 12, 3200 + MIG_ROUTINES);
    bytes.u32(MIG_SUBSYSTEM + 16, 0x2c);
    for index in 0..u64::from(MIG_ROUTINES) {
        let at = MIG_SUBSYSTEM + 32 + index * 40;
        pointer(at + 8, MIG_STUBS + index * 4, None);
        bytes.u32(at + 16, 2);
    }
    // MIG: mach_vm subsystem with the 32-byte descriptors of recent
    // kernels {impl, stub, argc, descr count, reply descr count, max reply}.
    pointer(MIG_VM_SUBSYSTEM, MIG_VM_SERVER, None);
    bytes.u32(MIG_VM_SUBSYSTEM + 8, 4800);
    bytes.u32(MIG_VM_SUBSYSTEM + 12, 4800 + MIG_VM_ROUTINES);
    bytes.u32(MIG_VM_SUBSYSTEM + 16, 0x40);
    for index in 0..u64::from(MIG_VM_ROUTINES) {
        let at = MIG_VM_SUBSYSTEM + 32 + index * 32;
        // Routine 2 is absent, as removed routines are.
        if index != 2 {
            pointer(at + 8, MIG_VM_STUBS + index * 4, None);
        }
        bytes.u32(at + 16, 3);
        bytes.u32(at + 28, 0x30);
    }
    // vtables: offset-to-top 0, RTTI 0, then virtual functions.
    let osobject = [
        (F_FREE, ia(MANGLED_FREE)),
        (
            GETMETA_OSOBJECT,
            ia("_ZNK15OSMetaClassBase12getMetaClassEv"),
        ),
        (F_INIT, ia(MANGLED_INIT)),
    ];
    for (index, (target, auth)) in osobject.iter().enumerate() {
        pointer(VTABLE_OSOBJECT + 16 + index as u64 * 8, *target, *auth);
    }
    let ioservice = [
        (F_FREE, ia(MANGLED_FREE)),
        (
            GETMETA_IOSERVICE,
            ia("_ZNK15OSMetaClassBase12getMetaClassEv"),
        ),
        (F_INIT, ia(MANGLED_INIT)),
        (F_START_IOSERVICE, ia(MANGLED_START)),
    ];
    for (index, (target, auth)) in ioservice.iter().enumerate() {
        pointer(VTABLE_IOSERVICE + 16 + index as u64 * 8, *target, *auth);
    }

    // --- kext data ------------------------------------------------------------
    pointer(GOT, METACLASS_CTOR, None);
    pointer(GOT + 8, META_IOSERVICE, None);
    let driver = [
        (F_FREE, ia(MANGLED_FREE)),
        (GETMETA_DRIVER, ia("_ZNK15OSMetaClassBase12getMetaClassEv")),
        (F_INIT, ia(MANGLED_INIT)),
        (F_START_DRIVER, ia(MANGLED_START)),
    ];
    for (index, (target, auth)) in driver.iter().enumerate() {
        pointer(VTABLE_DRIVER + 16 + index as u64 * 8, *target, *auth);
    }
    // kmod_info (libkern/kmod.h, `#pragma pack(push, 4)`): name at 16,
    // version at 80, reference_count 144, then 8-byte fields at 148, 156,
    // 164, 172, start 180 and stop 188.
    bytes.put(KMOD_INFO + 16, KEXT_ID.as_bytes());
    bytes.put(KMOD_INFO + 80, b"1.0");
    pointer(KMOD_INFO + 180, KMOD_START, None);
    pointer(KMOD_INFO + 188, KMOD_STOP, None);

    // --- fixups, plist, headers -----------------------------------------------
    let blob = chain_pointers(&mut bytes, &mut pointers, 3, 5, DATA_CONST, 4);
    bytes.put(LINKEDIT, &blob);
    let plist = plist();
    bytes.put(PRELINK_INFO, &plist);

    const RX: u32 = 5;
    const R: u32 = 1;
    const RW: u32 = 3;
    let kernel = mach_header(
        2, // MH_EXECUTE
        &[
            segment_command(
                "__TEXT",
                va(KERNEL_HEADER),
                0x1000,
                KERNEL_HEADER,
                0x1000,
                R,
                &[],
            ),
            segment_command(
                "__TEXT_EXEC",
                va(TEXT_EXEC),
                KEXT_CODE - TEXT_EXEC,
                TEXT_EXEC,
                KEXT_CODE - TEXT_EXEC,
                RX,
                &[("__text", va(TEXT_EXEC), KEXT_CODE - TEXT_EXEC)],
            ),
            segment_command(
                "__DATA_CONST",
                va(DATA_CONST),
                KEXT_DATA - DATA_CONST,
                DATA_CONST,
                KEXT_DATA - DATA_CONST,
                RW,
                &[],
            ),
            // SPTM-era kernels start outside the collection.
            unix_thread(KERNEL_ENTRY_OUTSIDE),
        ],
    );
    bytes.put(KERNEL_HEADER, &kernel);
    let kext = mach_header(
        0xb, // MH_KEXT_BUNDLE
        &[
            segment_command(
                "__TEXT",
                va(KEXT_HEADER),
                0x1000,
                KEXT_HEADER,
                0x1000,
                R,
                &[],
            ),
            segment_command(
                "__TEXT_EXEC",
                va(KEXT_CODE),
                0x4000,
                KEXT_CODE,
                0x4000,
                RX,
                &[("__text", va(KEXT_CODE), 0x4000)],
            ),
            segment_command(
                "__DATA_CONST",
                va(KEXT_DATA),
                0x4000,
                KEXT_DATA,
                0x4000,
                RW,
                &[],
            ),
        ],
    );
    bytes.put(KEXT_HEADER, &kext);
    let top = mach_header(
        0xc, // MH_FILESET
        &[
            segment_command("__TEXT", va(TEXT), 0x4000, TEXT, 0x4000, R, &[]),
            segment_command(
                "__PRELINK_INFO",
                va(PRELINK_INFO),
                0x4000,
                PRELINK_INFO,
                0x4000,
                RW,
                &[("__info", va(PRELINK_INFO), plist.len() as u64)],
            ),
            segment_command(
                "__TEXT_EXEC",
                va(TEXT_EXEC),
                DATA_CONST - TEXT_EXEC,
                TEXT_EXEC,
                DATA_CONST - TEXT_EXEC,
                RX,
                &[],
            ),
            segment_command(
                "__DATA_CONST",
                va(DATA_CONST),
                LINKEDIT - DATA_CONST,
                DATA_CONST,
                LINKEDIT - DATA_CONST,
                RW,
                &[],
            ),
            segment_command("__LINKEDIT", va(LINKEDIT), 0x4000, LINKEDIT, 0x4000, R, &[]),
            linkedit_command(0x8000_0034, LINKEDIT, blob.len() as u64),
            fileset_entry("com.apple.kernel", va(KERNEL_HEADER), KERNEL_HEADER),
            fileset_entry(KEXT_ID, va(KEXT_HEADER), KEXT_HEADER),
        ],
    );
    assert!(top.len() as u64 <= KERNEL_HEADER);
    bytes.put(TEXT, &top);
    bytes.0
}

// ---------------------------------------------------------------------------
// An iOS 12-14 style prelinked kernel with threaded rebases.

pub const OLD_BASE: u64 = 0xffff_fff0_0700_4000;
pub const OLD_THREAD_STARTS: u64 = 0x800; // __TEXT,__thread_starts
pub const OLD_CODE: u64 = 0x4000;
pub const OLD_DATA: u64 = 0x8000;
pub const OLD_PRELINK_TEXT: u64 = 0xc000;
pub const OLD_PRELINK_INFO: u64 = 0x10000;
pub const OLD_SIZE: u64 = 0x14000;
pub const OLD_KMOD_INFO: u64 = 0xd800;
pub const OLD_KEXT_ID: &str = "com.example.old";

/// A threaded slot (xnu `rebase_chain`): plain pointers store the unslid
/// target in 51 bits (top byte in bits 43..=50); authenticated pointers store
/// a 32-bit offset from the kernel header with diversity, addrDiv and key.
pub fn threaded_slot(target: u64, auth: Option<Auth>, next: u64) -> u64 {
    assert!(next < 1 << 11);
    match auth {
        Some(auth) => {
            (1 << 63)
                | (next << 51)
                | (u64::from(auth.key) << 49)
                | (u64::from(auth.address_diversity) << 48)
                | (u64::from(auth.diversity) << 32)
                | (target - OLD_BASE)
        }
        None => (next << 51) | ((target >> 56) << 43) | (target & 0x7ff_ffff_ffff),
    }
}

pub fn old_offset(address: u64) -> u64 {
    address - OLD_BASE
}

pub fn prelinked_kernelcache() -> Vec<u8> {
    let mut bytes = Bytes(vec![0u8; OLD_SIZE as usize]);
    let old = |offset: u64| OLD_BASE + offset;
    // Handlers: one RET each.
    for number in 0..SYSCALL_COUNT as u64 {
        bytes.u32(OLD_CODE + number * 4, RET);
    }
    let enosys = OLD_CODE + 0x1000;
    bytes.u32(enosys, RET);
    // sysent with threaded slots: a single chain through every handler.
    let mut slots = Vec::new();
    for number in 0..SYSCALL_COUNT {
        let at = OLD_DATA + number as u64 * 24;
        let handler = if syscall_reserved(number) {
            enosys
        } else {
            OLD_CODE + number as u64 * 4
        };
        // Odd entries are signed with IA and address diversity.
        let auth = (number % 2 == 1).then_some(Auth {
            key: 0,
            diversity: 0x1000 + number as u16,
            address_diversity: true,
        });
        slots.push((at, old(handler), auth));
        let (return_type, arg_count) = syscall_shape(number);
        bytes.u32(at + 16, return_type);
        bytes.u16(at + 20, arg_count);
        bytes.u16(at + 22, arg_count * 4);
    }
    // kmod_info of the embedded kext with its start and stop functions.
    let kext_code = OLD_PRELINK_TEXT + 0x1000;
    bytes.u32(kext_code, RET);
    bytes.u32(kext_code + 4, RET);
    bytes.put(OLD_KMOD_INFO + 16, OLD_KEXT_ID.as_bytes());
    // kmod_info is `#pragma pack(4)`: start at 180, stop at 188, so these
    // slots sit 4 bytes off the 8-byte stride and need a chain of their own.
    slots.push((OLD_KMOD_INFO + 180, old(kext_code), None));
    slots.push((OLD_KMOD_INFO + 188, old(kext_code + 4), None));
    slots.sort_by_key(|slot| slot.0);
    let mut chain_starts = vec![slots[0].0 as u32];
    for (index, &(at, target, auth)) in slots.iter().enumerate() {
        let next = match slots.get(index + 1) {
            Some(next) if (next.0 - at) % 8 == 0 => (next.0 - at) / 8,
            Some(next) => {
                chain_starts.push(next.0 as u32);
                0
            }
            None => 0,
        };
        bytes.u64(at, threaded_slot(target, auth, next));
    }
    // __thread_starts: header bit 0 = 8-byte stride, then the chain starts
    // as offsets from the kernel header, then the 0xffffffff terminator.
    assert_eq!(chain_starts.len(), 2);
    bytes.u32(OLD_THREAD_STARTS, 1);
    bytes.u32(OLD_THREAD_STARTS + 4, chain_starts[0]);
    bytes.u32(OLD_THREAD_STARTS + 8, chain_starts[1]);
    bytes.u32(OLD_THREAD_STARTS + 12, u32::MAX);
    // Embedded kext header in __PRELINK_TEXT.
    const RX: u32 = 5;
    let kext = mach_header_at(
        0xb,
        &[
            segment_command_at(
                "__TEXT",
                old(OLD_PRELINK_TEXT),
                0x1000,
                OLD_PRELINK_TEXT,
                0x1000,
                1,
            ),
            segment_command_at("__TEXT_EXEC", old(kext_code), 0x1000, kext_code, 0x1000, RX),
            segment_command_at(
                "__DATA",
                old(OLD_PRELINK_TEXT + 0x1800),
                0x800,
                OLD_PRELINK_TEXT + 0x1800,
                0x800,
                3,
            ),
        ],
    );
    bytes.put(OLD_PRELINK_TEXT, &kext);
    let plist = format!(
        "<plist version=\"1.0\"><dict><key>_PrelinkInfoDictionary</key><array>\
         <dict><key>CFBundleIdentifier</key><string>{OLD_KEXT_ID}</string>\
         <key>CFBundleVersion</key><string>2.5</string>\
         <key>_PrelinkExecutableLoadAddr</key><integer size=\"64\">0x{:x}</integer>\
         <key>_PrelinkExecutableSourceAddr</key><integer size=\"64\">0x{:x}</integer>\
         <key>_PrelinkExecutableSize</key><integer size=\"64\">0x2000</integer>\
         <key>_PrelinkKmodInfo</key><integer size=\"64\">0x{:x}</integer>\
         </dict>\
         <dict><key>CFBundleIdentifier</key><string>com.example.codeless</string></dict>\
         </array></dict></plist>",
        old(OLD_PRELINK_TEXT),
        old(OLD_PRELINK_TEXT),
        old(OLD_KMOD_INFO)
    );
    bytes.put(OLD_PRELINK_INFO, plist.as_bytes());
    let top = mach_header_at(
        2,
        &[
            segment_command_with_sections(
                "__TEXT",
                old(0),
                0x4000,
                0,
                0x4000,
                1,
                &[(
                    "__thread_starts",
                    old(OLD_THREAD_STARTS),
                    16,
                    OLD_THREAD_STARTS,
                )],
            ),
            segment_command_at("__TEXT_EXEC", old(OLD_CODE), 0x4000, OLD_CODE, 0x4000, RX),
            segment_command_at("__DATA_CONST", old(OLD_DATA), 0x4000, OLD_DATA, 0x4000, 3),
            segment_command_at(
                "__PRELINK_TEXT",
                old(OLD_PRELINK_TEXT),
                0x4000,
                OLD_PRELINK_TEXT,
                0x4000,
                RX,
            ),
            segment_command_with_sections(
                "__PRELINK_INFO",
                old(OLD_PRELINK_INFO),
                0x4000,
                OLD_PRELINK_INFO,
                0x4000,
                3,
                &[(
                    "__info",
                    old(OLD_PRELINK_INFO),
                    plist.len() as u64,
                    OLD_PRELINK_INFO,
                )],
            ),
        ],
    );
    bytes.put(0, &top);
    bytes.0
}

fn segment_command_at(
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    prot: u32,
) -> Vec<u8> {
    segment_command_with_sections(name, vmaddr, vmsize, fileoff, filesize, prot, &[])
}

fn segment_command_with_sections(
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    prot: u32,
    sections: &[(&str, u64, u64, u64)],
) -> Vec<u8> {
    let mut command = Vec::new();
    command.extend(0x19u32.to_le_bytes());
    command.extend(((72 + 80 * sections.len()) as u32).to_le_bytes());
    command.extend(name16(name));
    for value in [vmaddr, vmsize, fileoff, filesize] {
        command.extend(value.to_le_bytes());
    }
    command.extend(prot.to_le_bytes());
    command.extend(prot.to_le_bytes());
    command.extend((sections.len() as u32).to_le_bytes());
    command.extend(0u32.to_le_bytes());
    for (section, address, size, offset) in sections {
        command.extend(name16(section));
        command.extend(name16(name));
        command.extend(address.to_le_bytes());
        command.extend(size.to_le_bytes());
        command.extend((*offset as u32).to_le_bytes());
        command.extend([0u8; 12]);
        command.extend(0u32.to_le_bytes());
        command.extend([0u8; 12]);
    }
    command
}

fn mach_header_at(file_type: u32, commands: &[Vec<u8>]) -> Vec<u8> {
    mach_header(file_type, commands)
}

// ---------------------------------------------------------------------------
// Image4 wrappers.

pub fn der(tag: u8, value: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    if value.len() < 128 {
        out.push(value.len() as u8);
    } else {
        let length = value.len().to_be_bytes();
        let first = length.iter().position(|&byte| byte != 0).unwrap();
        out.push(0x80 | (length.len() - first) as u8);
        out.extend_from_slice(&length[first..]);
    }
    out.extend_from_slice(value);
    out
}

/// IM4P: SEQUENCE { IA5 "IM4P", IA5 type, IA5 description, OCTET payload,
/// [compression SEQUENCE { INTEGER 1, INTEGER size }] }.
pub fn im4p(payload: &[u8], expanded: Option<usize>) -> Vec<u8> {
    let mut value = der(0x16, b"IM4P");
    value.extend(der(0x16, b"krnl"));
    value.extend(der(0x16, b"KernelManagement_host-1.0"));
    value.extend(der(0x04, payload));
    if let Some(expanded) = expanded {
        let size = (expanded as u64).to_be_bytes();
        let first = size.iter().position(|&byte| byte != 0).unwrap_or(7);
        let mut size = size[first..].to_vec();
        if size[0] & 0x80 != 0 {
            size.insert(0, 0);
        }
        let mut info = der(0x02, &[1]);
        info.extend(der(0x02, &size));
        value.extend(der(0x30, &info));
    }
    der(0x30, &value)
}

/// complzss with literal-only tokens (BootX lzss.c): 384-byte header with
/// big-endian Adler-32, expanded and compressed sizes.
pub fn complzss(plain: &[u8]) -> Vec<u8> {
    let mut tokens = Vec::new();
    for chunk in plain.chunks(8) {
        tokens.push(0xffu8 >> (8 - chunk.len()));
        tokens.extend_from_slice(chunk);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in plain {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    let mut payload = vec![0u8; 384];
    payload[..8].copy_from_slice(b"complzss");
    payload[8..12].copy_from_slice(&((b << 16) | a).to_be_bytes());
    payload[12..16].copy_from_slice(&(plain.len() as u32).to_be_bytes());
    payload[16..20].copy_from_slice(&(tokens.len() as u32).to_be_bytes());
    payload[20..24].copy_from_slice(&1u32.to_be_bytes());
    payload.extend_from_slice(&tokens);
    payload
}
