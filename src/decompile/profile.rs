//! Semantic profile table.
//!
//! A semantic profile freezes everything that decides the bytes of a saved
//! decompilation: the IR schema, the SSA document schema, the pseudocode
//! schema and the set of passes. Profiles up to 35 are the legacy pipeline,
//! one per IR schema, and are described here without changing what they
//! produce. Later profiles share an IR schema with a legacy profile, so a
//! profile can no longer be derived from the IR schema alone.

use serde::{Deserialize, Serialize};

use crate::decomp_store::semantic_profile_for_ir;
use crate::decompile::DECOMPILATION_SCHEMA_VERSION;
use crate::ir::{
    AARCH64_AES_IR_SCHEMA_VERSION, AARCH64_BOUNDED_OPAQUE_IR_SCHEMA_VERSION,
    AARCH64_DIT_IR_SCHEMA_VERSION, AARCH64_PAC_LR_IR_SCHEMA_VERSION,
    AARCH64_PE_GAPS_IR_SCHEMA_VERSION, AARCH64_SYSTEM_IR_SCHEMA_VERSION,
    AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION, ARM32_INDIRECT_IR_SCHEMA_VERSION,
    I386_ABI_IR_SCHEMA_VERSION, IR_SCHEMA_VERSION, LEGACY_IR_SCHEMA_VERSION,
    MIPS_HI_LO_IR_SCHEMA_VERSION, MIPS_I_IR_SCHEMA_VERSION, MIPS_O32_IR_SCHEMA_VERSION,
    NATIVE_COVERAGE_IR_SCHEMA_VERSION, PPU_CONDITION_IR_SCHEMA_VERSION,
    R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION, R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION,
    R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION, SPU_LOCAL_STORE_IR_SCHEMA_VERSION,
    X86_AVX512_X87_IR_SCHEMA_VERSION, X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
    X86_SIMD_IR_SCHEMA_VERSION, X86_VEX_EXTRACT_IR_SCHEMA_VERSION, decode_hex_into,
    graph_has_aarch64_aes, graph_has_aarch64_bounded_opaque, graph_has_aarch64_pe_gaps,
    graph_has_aarch64_system, graph_has_aarch64_vector_compare_add, graph_has_mips_hi_lo,
    graph_has_modeled_dit, graph_has_x86_avx512_or_x87, graph_has_x86_packed_convert,
    graph_has_x86_simd, graph_has_x86_vex_extract, graph_has_x86_xmm_argument_write,
    supports_schema,
};
use crate::ssa::SSA_SCHEMA_VERSION;

/// Pass bits frozen per profile id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassSet(pub u64);

impl PassSet {
    /// `ssa::build_ssa` followed by `decompile::render`.
    pub const LEGACY: Self = Self(1);
    /// Pruned SSA and HIR construction (`ssa_build`).
    pub const PRUNED_SSA: Self = Self(1 << 1);
    /// The flat HIR listing used until the C-like emitter lands.
    pub const FLAT_LISTING: Self = Self(1 << 2);
    /// Constant propagation, algebraic simplification, value numbering and
    /// dead-code elimination (`simplify`).
    pub const SIMPLIFY: Self = Self(1 << 3);
    /// Branch conditions recovered from flag rules (`conditions`).
    pub const CONDITIONS: Self = Self(1 << 4);
    /// Call results named, tail calls and arguments recovered (`calls`),
    /// and the function's own interface summarised (`summary`).
    pub const CALLS: Self = Self(1 << 5);
    /// The C-like emitter with per-token provenance (`emit`).
    pub const EMIT: Self = Self(1 << 6);
    /// The readability layer (`docs`: batch 10b, track `readable`): the
    /// structurer joins paths that only meet inside a cycle with more than
    /// one entry or whose every exit leaves the function. The text stays
    /// a translation of the same tree; only the layout changes.
    pub const READABLE: Self = Self(1 << 7);
    /// Unknown call operands and heuristic arity are visible in the pseudocode.
    pub const EXPLICIT_CALL_ARGUMENTS: Self = Self(1 << 8);
    /// Recover signed AArch64 comparisons from flag-setting addition by a constant.
    pub const AARCH64_SIGNED_ADD: Self = Self(1 << 9);
    /// Give a call with no recorded fallthrough its own synthetic terminator.
    pub const PRECISE_NORETURN: Self = Self(1 << 10);
    /// Fixed ARC runtime signatures from an exact libobjc import binding.
    pub const OBJC_ARC_CONTRACTS: Self = Self(1 << 11);
    /// Discharge the unused ABI state of a terminal, verified zero-argument
    /// no-return import call.
    pub const TERMINAL_NORETURN_ABI: Self = Self(1 << 12);
    /// Print only the calls whose ABI assumption remains after qualification
    /// in the pseudocode header. Archived profiles keep their old text.
    pub const QUALIFIED_ABI_HEADER: Self = Self(1 << 13);
    /// Print each Objective-C message send with its selector and what is
    /// known of the receiver's class as a comment on the call's line, and
    /// the method a function implements above its definition
    /// (`objc_messages`). Archived profiles keep their old text.
    pub const OBJC_MESSAGES: Self = Self(1 << 14);
    /// Print a constant address read as a pointer as the read-only string
    /// or the named data it points at (`literals`).
    pub const CONSTANT_LITERALS: Self = Self(1 << 15);
    /// Print the types known prototypes give the values that flow into and
    /// out of their calls (`library_types`). Archived profiles keep their
    /// old text.
    pub const LIBRARY_TYPES: Self = Self(1 << 16);
    /// Shorter text over library types (`readable_text`): the function's
    /// own parameters joined to the typed values they flow into, its return
    /// type from the typed values it returns, named stack buffers, implicit
    /// conversions and exact idioms printed as plain C. Archived profiles
    /// keep their old text.
    pub const READABLE_TEXT: Self = Self(1 << 17);
    /// Types inferred from use over the readable-text layer
    /// (`inferred_types`): casts C makes implicit are not printed,
    /// variables and parameters read only at a narrower width are declared
    /// at it, and pointers read at one width are declared as pointers to
    /// it. Archived profiles keep their old text.
    pub const INFERRED_TYPES: Self = Self(1 << 18);
    /// Shorter control flow (`readable_structure`): a tail that several
    /// places would print again is printed once and jumped to, the arms of a
    /// copied tail meet again where they do, known function starts print as
    /// their names, and exact flag tests as C comparisons. Archived profiles
    /// keep their old text. Applied over `INFERRED_TYPES`.
    pub const READABLE_STRUCTURE: Self = Self(1 << 19);
    /// Fewer and typed declarations (`readable_declarations`): a value
    /// read once is printed at its reader where nothing between can change
    /// it, a function whose every exit leaves no value or what a `void`
    /// callee left is declared `void`, and the function's own documented
    /// prototype, found by its symbol, types its parameters. Archived
    /// profiles keep their old text. Applied over `READABLE_STRUCTURE`.
    pub const READABLE_DECLARATIONS: Self = Self(1 << 20);
    /// Library type names wherever they are exact (`library_types`): a
    /// signed type a documented prototype gives (`LRESULT`, `BOOL`,
    /// `HRESULT`) types a value every reader of which reads its bits alike
    /// as signed or unsigned, and a parameter the inferred-types layer
    /// declares narrower is spelled with the unsigned library type of that
    /// width its reads are given (`DWORD rcx`). Archived profiles keep
    /// their old text. Applied over `READABLE_DECLARATIONS`.
    pub const NAMED_TYPES: Self = Self(1 << 21);
    /// Casts C makes implicit printed only where they change a value
    /// (`exact casts`): a frame slot reused at several widths is named per
    /// width when every load reads the store of its own width, and a cast
    /// that C's implicit conversions (integer promotions, the usual
    /// arithmetic conversions, assignment, argument and return conversion)
    /// make exact is not printed. Archived profiles keep their old text.
    /// Applied over `NAMED_TYPES`.
    pub const EXACT_CASTS: Self = Self(1 << 22);
    /// Structures recovered from use (`struct_types`): a pointer accessed
    /// at several constant offsets with one width each, and read otherwise
    /// only as a pointer, is declared a pointer to a structure of the
    /// function laid out from those accesses (`struct s_<entry>_<n>`), and
    /// its accesses print as fields (`p->field_10`). Archived profiles keep
    /// their old text. Applied last, over `EXACT_CASTS` and any layer
    /// between.
    pub const STRUCT_TYPES: Self = Self(1 << 23);
    /// Types propagated to what holds a value (`propagated_types`): a frame
    /// slot reused at several widths whose narrower loads are only given to
    /// destinations of their own width is one declaration of the widest; a
    /// variable or a frame slot given only strings and read only as a
    /// pointer is `const char *`; a frame slot or a global that only holds
    /// values of one library type is declared with it; and a choice between
    /// two strings passed to a call is passed as the strings. Archived
    /// profiles keep their old text. Applied last, over `STRUCT_TYPES`.
    pub const PROPAGATED_TYPES: Self = Self(1 << 24);
    /// Types read from the image's own callees (`library_types`, callee
    /// bodies): a direct call to a function of the image that no prototype
    /// types takes the library types that function's own text gives its
    /// parameters and its result, and a callee whose own text is declared
    /// `void` leaves no result. Each callee is read under the profile
    /// without this layer, so the reading is bounded and no answer depends
    /// on another's. Archived profiles keep their old text. Applied last,
    /// over `PROPAGATED_TYPES`.
    pub const CALLEE_TYPES: Self = Self(1 << 25);
    /// Arrays and documented layouts (`array_types`): an access at a
    /// pointer plus an index scaled by exactly the access's width prints as
    /// `p[i]`, and a fixed address only so indexed is an array global
    /// (`g_<address>[i]`); a pointer a documented prototype gives as a
    /// pointer to a libc or Win32 structure whose layout zword holds for
    /// the target prints its fields by name; an internal function's
    /// parameter takes the type every one of its call sites agrees on; and
    /// a size whose every use is signed is no unsigned `size_t`. Archived
    /// profiles keep their old text. Applied last, over `CALLEE_TYPES`.
    pub const ARRAY_TYPES: Self = Self(1 << 26);
    /// Types that make casts exact (`cast_types`): a zero extension an
    /// idiom spells (`(0 & m) | field`) reads as the value it extends; an
    /// inserted field keeps no cast C's conversions make; the sign
    /// extension idiom given to an unsigned destination is the narrower
    /// signed value; a narrow unsigned operand of a signed comparison is
    /// compared as the `int` C promotes it to; a 64-bit variable read as a
    /// signed number is `int64_t`; and a named frame slot or global that
    /// holds only one inferred pointer type is declared with it. Archived
    /// profiles keep their old text. Applied last, over `ARRAY_TYPES`.
    pub const CAST_TYPES: Self = Self(1 << 27);
    /// Names for addresses (`names`): a constant address the code reads as
    /// a pointer prints as what the image says is there when no earlier
    /// rule names it: an import thunk as the import's name, a code address
    /// whose bytes are an indirect-branch landing (`endbr64`, `bti c`) as
    /// `sub_<address>` marked inferred, a Mach-O constant `CFString` as
    /// `CFSTR("...")`, a one-character or empty string a prototype's
    /// `char *` parameter takes as its literal, and an address of a mapped
    /// data section as `&g_<address>`. Archived profiles keep their old
    /// text. Applied last, over `CAST_TYPES`.
    pub const NAMES: Self = Self(1 << 28);
    /// Return types read from the callers (`return_uses`): a function every
    /// caller of which in the image overwrites the result registers before
    /// reading them, whose address nothing in the image may take and to
    /// whose entry nothing but its own code jumps, is declared `void` and
    /// its returns show no value. Archived profiles keep their old text.
    /// Applied last, over `NAMES` (profile bit 36).
    pub const RETURN_TYPES: Self = Self(1 << 29);
    /// Fields and indexes (`field_types`): a constant address of mapped
    /// data is never an element step of a typed pointer, and a structure
    /// pointer may step by its own size, take a field's address and keep
    /// accesses the layout cannot hold under their casts. Archived profiles
    /// keep their old text. Applied over `RETURN_TYPES` (profile bit 46).
    pub const FIELD_TYPES: Self = Self(1 << 39);
    /// Internal-callee arity read from the callee's own body (`callee_reads`):
    /// cross-register argument forwarding and known prototypes of forwarded
    /// calls count as reads, and a complete closed callee fixes its exact
    /// argument count (including zero-argument callees and trimming caller
    /// register writes the callee never reads). Archived profiles keep their
    /// old text. Applied over `FIELD_TYPES` (profile bit 47).
    pub const CALLEE_ARITY: Self = Self(1 << 40);
    /// Length-sliced string literals (`names::sliced_string`): a computed
    /// read-only data pointer passed alongside a consistent constant byte
    /// length in the adjacent ABI argument slot (such as Rust `&str` or Go
    /// `string` slices) renders those exact bytes as a C string literal when
    /// NUL-terminated detection fails or truncates a packed string pool.
    /// Applied over `CALLEE_ARITY` (profile bit 48).
    pub const SLICED_STRINGS: Self = Self(1 << 41);
    /// Merged exit epilogues and loop-header cleanup (`structure_merge`,
    /// `emit::build_with_layout_options`): repeated 4-to-7 line exit epilogues
    /// (such as duplicated drop/free blocks) are merged before forward-jump
    /// folding, intervening named labels are guarded during folding, and
    /// `clean_loops` applies to non-SIMD functions as well. Applied last, over
    /// `SLICED_STRINGS` (profile bit 49).
    pub const MERGED_EXITS: Self = Self(1 << 42);
    /// Per-variable storage comments on declarations (`emit_text`): each
    /// variable, frame slot, and global declaration carries a trailing comment
    /// naming its observed register and memory backing (`// eax | ram 0x4060`).
    /// Applied over `MERGED_EXITS` (profile bit 50).
    pub const VAR_STORAGE: Self = Self(1 << 43);
    /// Extended Go ABI and noreturn callee arity (`calls`, `summary`,
    /// `callee_reads`): recovers Go floating-point parameters and arguments
    /// (`xmm0` to `xmm14` on amd64, `v0` to `v15` on arm64), recognizes Go
    /// runtime stack-growth and write-barrier stubs as zero user-argument
    /// calls, and recovers exact arity for closed `NoReturn`/trap helpers and
    /// zero-read wrappers that overwrite the first argument register before
    /// forwarding. Applied over `VAR_STORAGE` (profile bit 51).
    pub const EXTENDED_ABI_ARITY: Self = Self(1 << 44);
    /// Types read from how values are used (`use_types`): a parameter
    /// whose every read is signed is `int32_t` (`int64_t`), and a bit
    /// field or arithmetic shift the text prints with an unsigned cast is
    /// of that type, so an unsigned widening of it prints no second cast;
    /// an arithmetic shift is a signed read, a pointer may point to 128-bit
    /// elements, a named datum's address is a pointer as it is, and a
    /// double negation, a repeated constant lane, a cut of an extension
    /// and a shifted 64-bit literal print folded. Frame objects of several
    /// fields print as local structures, globals and byte tables take the
    /// names of their data symbols, and typed pointer steps print in
    /// elements. Archived profiles keep their old text. Applied over
    /// `EXTENDED_ABI_ARITY` (profile bit 37).
    pub const USE_TYPES: Self = Self(1 << 30);
    /// Mixed Boolean-arithmetic in the simplifier: `(x & y) + (x | y)`
    /// is `x + y` when both bitwise operations read the same two values
    /// at the addition's width. Archived profiles keep their old text.
    /// Applied last, over `USE_TYPES` (profile bit 38).
    pub const MBA_ADD: Self = Self(1 << 31);
    /// The second integer return register (X1 under AAPCS64, RDX under
    /// System V AMD64): a function that leaves a value it wrote there at a
    /// return shows it as the second half of a pair result where the
    /// evidence says it is returned, and is partial otherwise
    /// (`pair_results`). Archived profiles keep their old text. Applied
    /// last, over `MBA_ADD` (profile bit 39).
    pub const PAIR_RESULTS: Self = Self(1 << 32);
    /// Valid C where the meaning is known (`valid_c`): a call shows the
    /// argument count the callee's own body or a format string gives it, an
    /// argument list nothing gives prints a comment instead of `?`, an x86
    /// division, wide multiplication or arithmetic shift whose C form is
    /// exact prints as `/`, `%`, `*` or `>>`, another multi-register
    /// intrinsic prints as a call without member access, a call through an
    /// integer is cast to a function pointer, and the x87 clearing sequence
    /// is modeled. Archived profiles keep their old text. Applied last, over
    /// `PAIR_RESULTS` (profile bit 40).
    pub const VALID_C: Self = Self(1 << 33);
    /// Control flow as source code writes it (`emit`, `structure_loops`,
    /// docs/pseudocode-semantics.md "Source structure"): a loop whose guard
    /// before it and test at its end are one condition is a `while`, an
    /// error path that ends in a call that does not return is nested under
    /// its test while the path that returns goes on after it, a loop left
    /// through a block that only jumps on is left by `break`, a joined
    /// return value is returned where it is set, and a result a caller
    /// only hands on to callers that ignore it is no result
    /// (`return_uses`). Archived profiles keep their old text. Applied last,
    /// over `VALID_C` (profile bit 41).
    pub const SOURCE_STRUCTURE: Self = Self(1 << 34);
    /// Returns where the binary has them in a frame built without
    /// optimization (`emit::source_returns`): only the bare epilogue is
    /// printed again at each return, a block that sets the return value or
    /// a void return's `nop` block is a `return`, a block with statements
    /// is never copied, and a branch nests the arm it falls through to.
    /// Archived profiles keep their old text. Applied last, over
    /// `SOURCE_STRUCTURE` (profile bit 42).
    pub const SOURCE_RETURNS: Self = Self(1 << 35);
    /// `switch` statements of unoptimized code (`switch`,
    /// docs/pseudocode-semantics.md "Switch statements"): a jump table whose
    /// dispatch reads its selector again from the memory the guard compared
    /// is a `switch` on that selector. Archived profiles keep their old
    /// text. Applied last, over `SOURCE_RETURNS` (profile bit 43).
    pub const UNOPTIMIZED_SWITCHES: Self = Self(1 << 36);
    /// Addition recovered from XOR and carry terms in the simplifier:
    /// `(x ^ y) + 2 * (x & y)` is `x + y` when the XOR and the AND read the
    /// same two values and every value has the addition's width, with the
    /// doubling written `<< 1`, `* 2` or as the AND added to itself. The
    /// XOR is the sum without carries and the doubled AND the carries.
    /// Archived profiles keep their old text. Applied last, over
    /// `UNOPTIMIZED_SWITCHES` (profile bit 44).
    pub const MBA_CARRY_ADD: Self = Self(1 << 37);
    /// A load is read once (`condense_loads`, issue #46): a load whose
    /// reader is written out to a temporary before a memory write keeps a
    /// variable of its own when the text would read it again at another
    /// reader. Archived profiles keep their old text. Applied last, over
    /// `MBA_CARRY_ADD` (profile bit 45).
    pub const LOADS_READ_ONCE: Self = Self(1 << 38);
    /// AAPCS64 floating-point results: a value an AArch64 function leaves
    /// in V0 for its return, which nothing else in the text shows, is the
    /// value its return statement shows (`xmm_results::sites_for`), under
    /// the type its writer's width gives. Archived profiles keep their old
    /// text. Applied last, over `MBA_ADD` (profile bit 52).
    pub const AAPCS64_FLOAT_RESULTS: Self = Self(1 << 45);
    /// Recorded answers: a recorded run gives and keeps in its callee log
    /// every answer the direct decompile reads (`callees::records_every_answer`),
    /// under the `recorded-answers/v1` callee digest. The layer also carries
    /// three corrections that change text: an escaped stack region whose
    /// inside the function compares is no local structure, an AArch64
    /// intrinsic that writes a V register reads all of them for the
    /// floating-point results, and those results cover AArch64 ILP32.
    /// Archived profiles keep their old text. Applied last, over
    /// `AAPCS64_FLOAT_RESULTS` (profile bit 53).
    pub const RECORDED_ANSWERS: Self = Self(1 << 46);
    /// Shown arity: a callee's argument count is proved against what the
    /// text shows (`callee_reads::StoredReads::shown_arity`). A call cycle
    /// is read as its least fixpoint, an unresolved indirect call reads the
    /// arguments its own call shows, and a variadic register save area is
    /// no read of the registers it stores; an argument whose low bits the
    /// caller wrote over the register's entry value is those bits. Archived
    /// profiles keep their old text. Applied last, over `RECORDED_ANSWERS`
    /// (profile bit 54).
    pub const SHOWN_ARITY: Self = Self(1 << 47);
    /// Strict shown arity limits the proof to observed register reads. An unresolved
    /// indirect call or tail jump that leaves an argument register past the
    /// arguments it shows holding the entry value leaves the body open; an
    /// argument a prototype declares wider than the bits written over the
    /// register's entry value is not narrowed to them; and a direct tail
    /// jump to a callee with a prototype is no forward of the body.
    /// Archived profiles keep their old text. Applied last, over
    /// `SHOWN_ARITY` (profile bit 55).
    pub const STRICT_SHOWN_ARITY: Self = Self(1 << 48);
    /// Unknown bits nothing reads: a register an x86-64 call left unknown
    /// and the function then wrote in its low 8 or 16 bits only is an
    /// argument or result of that width to the bit demand (both x86-64
    /// conventions leave the bits above a narrow argument or result
    /// undefined), through joins and zero extensions; an unknown read only
    /// as the kept upper part of a narrow write and unshown call arguments
    /// leaves when calls stay unchanged; flags `inc` or `dec` computed over
    /// unknown flags are those of the addition or subtraction to a condition
    /// that does not read the carry they keep; `pcmpeq` of a register with
    /// itself is all ones whatever the register held; and bitwise `and`
    /// demands no bit provably zero in the other operand. Archived profiles
    /// keep their old text. Applied last, over `STRICT_SHOWN_ARITY` (profile
    /// bit 56).
    pub const UNREAD_UNKNOWN_BITS: Self = Self(1 << 49);
    /// Proved callee-preserved registers across local, non-interposable direct
    /// callees (integer and vector/FP registers never written on any
    /// return-reaching path or saved full-width to a private frame slot and
    /// restored, solved as a bounded greatest fixed point across transitive
    /// calls, local direct tail calls, and call cycles). Applied last, over
    /// `UNREAD_UNKNOWN_BITS` (profile bit 57).
    pub const CALLEE_PRESERVED_REGS: Self = Self(1 << 50);
    /// Jump tables whose base or selector stays in a register the calling
    /// convention has a callee preserve, across calls to local,
    /// non-interposable direct callees proved to keep it (the proof of
    /// `CALLEE_PRESERVED_REGS` over those registers): their evidence then
    /// takes nothing beyond the table's bytes for granted, and the dispatch
    /// is a switch. Applied last, over `CALLEE_PRESERVED_REGS` (profile bit
    /// 51).
    pub const CALLEE_SAVED_TABLE_BASES: Self = Self(1 << 51);
    /// The callee proofs of `CALLEE_PRESERVED_REGS` and
    /// `CALLEE_SAVED_TABLE_BASES` under strict rules (the strict
    /// `PreservedAbi` layouts, callee log tags 11 to 16): `cpuid`, `rdtsc` and
    /// `xgetbv` write every register they write, a callee jump table that
    /// takes anything beyond its bytes for granted proves nothing, an ELF
    /// `ET_DYN` image without `DF_1_PIE` interposes its exports, the callee's
    /// graph is built under rules fixed by the tag, a table's callees are
    /// asked for every callee-saved register, and only guarded entries of
    /// the dispatch are read. Applied last, over `CALLEE_SAVED_TABLE_BASES`
    /// (profile bit 59).
    pub const STRICT_CALLEE_PROOFS: Self = Self(1 << 52);
    /// Indirect jumps that leave the function, read further: a jump at
    /// entry stack through a pointer read from what a call returned is a
    /// tail call whatever the call was given (a call's result is no table
    /// index), and so is a jump whose target can only be constants at
    /// which the tables declare another function. Applied last, over
    /// `STRICT_CALLEE_PROOFS` (profile bit 60).
    pub const INDIRECT_TAIL_TARGETS: Self = Self(1 << 53);
    /// Indirect jumps whose target the image's static data decides: a load
    /// of a fixed row of a recovered jump table is that row's value, a jump
    /// whose target then folds to one of its recorded targets goes there,
    /// and a function start the image's function table declares (an ELF
    /// frame description, a stripped image's only one) counts for
    /// `INDIRECT_TAIL_TARGETS` as a named one does. Applied last, over
    /// `INDIRECT_TAIL_TARGETS` (profile bit 61).
    pub const STATIC_JUMP_TARGETS: Self = Self(1 << 54);
    /// Separate exhaustive switches from speculative rows and import ABI assumptions.
    pub const STRICT_TABLES: Self = Self(1 << 55);
    /// Tail joins and exact ELF C++ exception declarations (profile bit 63).
    pub const ARGUMENT_EVIDENCE: Self = Self(1 << 56);
    /// Direct Go ABIInternal calls with an empty input area.
    pub const GO_INPUTS: Self = Self(1 << 57);
    /// Full integer register banks proved by Go stack growth spills.
    pub const GO_SPILLS: Self = Self(1 << 58);
    /// Keep call-site evidence across target and argument selection.
    pub const CALL_PROOFS: Self = Self(1 << 59);
    /// Go amd64 forwarding wrappers with a proved register prefix.
    pub const GO_TAIL_INPUTS: Self = Self(1 << 60);
    /// Use the same input evidence in signatures and at transfers.
    pub const INPUT_PROOFS: Self = Self(1 << 61);
    pub const GO_FRAMES: Self = Self(1 << 62);
    /// Signature groups proved across padded Go stack-growth calls.
    pub const PADDED_SPILLS: Self = Self(1 << 63);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// A semantic profile id.
///
/// Ids were `u32` until every bit from 0x200000 to 0x80000000 became a lazy
/// twin offset (the propagated-types layer took the last one). The id is
/// now a `u64` whose low 32 bits mean exactly what they meant before, so
/// every id ever written is the same number with the same profile. Each
/// persisted form of an id is a decimal number, never a fixed-width field:
/// the decompilation manifest's `semantic_profile` (JSON), the sweep
/// profile key's `semantic_profile` (JSON, and the `serde_json` bytes its
/// sweep id digests), the semantic cache file name (`{id}`) and the stale
/// artifact message. `serde_json` writes a `u64` and a `u32` of the same
/// value as the same digits, so manifests, sweep ids, cache names and pins
/// written before the change load and replay byte for byte. After bit 63
/// the low twelve bits still designate a row. New generations use disjoint
/// row ranges without changing the meaning of any existing id.
pub type ProfileId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SemanticProfile {
    pub id: ProfileId,
    pub ir_schema: u32,
    pub ssa_schema: u32,
    pub decompilation_schema: u32,
    pub passes: PassSet,
    /// Digest of the embedded prototype database, once a profile uses one.
    pub proto_db: Option<[u8; 32]>,
}

impl SemanticProfile {
    /// Whether this profile runs exactly the legacy lift, SSA and render calls.
    pub const fn is_legacy(&self) -> bool {
        self.passes.contains(PassSet::LEGACY)
    }

    pub const fn has_call_site_evidence(&self) -> bool {
        self.decompilation_schema == CALL_SITE_DECOMPILATION_SCHEMA_VERSION
    }

    /// Whether this profile reports a floating-point return value or call
    /// argument that its pseudocode does not show (`xmm_results`): rows 72
    /// to 75 and their twins, which only PE32+ x86-64 graphs select.
    pub const fn reports_unrendered_xmm_results(&self) -> bool {
        matches!(
            base_profile_id(self.id),
            X86_PACKED_CONVERT_PROFILE
                | PE_CATCH_CONTINUATION_PROFILE
                | X86_FLOAT_VALUES_PROFILE
                | X86_CARRIED_LOAD_PROFILE
                | X86_GUARD_DISPATCH_PROFILE
                | PE_RESOURCE_CALLS_PROFILE
                | X86_SIMD_PROFILE
                | X86_AVX512_X87_PROFILE
        )
    }

    /// Whether this profile shows the floating-point values a Microsoft
    /// x64 function passes in XMM0 to XMM3 and returns in XMM0, and reports
    /// only those its text still leaves out: rows 74 and 75 and their twins
    /// (row 75 is layered over row 74).
    pub const fn renders_xmm_values(&self) -> bool {
        matches!(
            base_profile_id(self.id),
            X86_FLOAT_VALUES_PROFILE
                | X86_CARRIED_LOAD_PROFILE
                | X86_GUARD_DISPATCH_PROFILE
                | PE_RESOURCE_CALLS_PROFILE
                | X86_SIMD_PROFILE
                | X86_AVX512_X87_PROFILE
        )
    }

    /// Whether this profile shows the floating-point value a function of
    /// the System V AMD64 or AAPCS64 convention leaves in its return
    /// register (`xmm_results`): row 83, and the Microsoft x64 rows, which
    /// also show arguments.
    pub const fn renders_float_returns(&self) -> bool {
        self.renders_xmm_values()
            || matches!(
                base_profile_id(self.id),
                SYSTEM_FLOAT_VALUES_PROFILE | AARCH64_BOUNDED_OPAQUE_PROFILE
            )
    }

    /// Whether this profile lists a floating-point parameter, read from an
    /// argument register the body does not also read as the integer
    /// register of its position.
    pub const fn renders_float_parameters(&self) -> bool {
        self.renders_float_returns()
    }

    /// Whether this profile names the frame slots of an ARM32 function by
    /// their offset from the stack pointer at entry (`arm_r13`), as the
    /// frame of an x86 or AArch64 function is named: row 85 and its twins,
    /// which only ARM32 graphs select.
    pub const fn names_arm32_frame(&self) -> bool {
        base_profile_id(self.id) == ARM32_INDIRECT_PROFILE
    }

    /// Whether this profile renders the continuations of a PE32+ x86-64
    /// function that only an exception reaches (a catch continuation, an
    /// `__except` body) as routines after the ordinary body (`pe_catch`):
    /// rows 73 to 75 and their twins (74 is layered over 73, 75 over 74).
    pub const fn renders_pe_catch_continuations(&self) -> bool {
        matches!(
            base_profile_id(self.id),
            PE_CATCH_CONTINUATION_PROFILE
                | X86_FLOAT_VALUES_PROFILE
                | X86_CARRIED_LOAD_PROFILE
                | X86_GUARD_DISPATCH_PROFILE
                | PE_RESOURCE_CALLS_PROFILE
                | X86_SIMD_PROFILE
                | X86_AVX512_X87_PROFILE
        )
    }

    /// Whether this profile shows the return register a call finds set for
    /// it alone (`rax=` at a control-flow guard dispatch) however long the
    /// history of the memory its loads read (`calls::carry_return_registers`):
    /// row 75 and its twins, which only PE32+ x86-64 graphs select.
    pub const fn carries_registers_through_loads(&self) -> bool {
        matches!(
            base_profile_id(self.id),
            X86_CARRIED_LOAD_PROFILE
                | X86_GUARD_DISPATCH_PROFILE
                | PE_RESOURCE_CALLS_PROFILE
                | X86_SIMD_PROFILE
                | X86_AVX512_X87_PROFILE
        )
    }

    /// Whether this profile shows a Control Flow Guard dispatch whose
    /// target no table names as a call through that target, recognises a
    /// dispatch the load configuration does not name by its `jmp rax`
    /// routine, and shows `_guard_check_icall` with its one argument
    /// (`calls::describe`): row 81 and its twins, which only PE32+ x86-64
    /// graphs select. Such a dispatch is then not also shown with its
    /// carried `rax=` (row 75's rendering).
    pub const fn dispatches_guard_targets(&self) -> bool {
        matches!(
            base_profile_id(self.id),
            X86_GUARD_DISPATCH_PROFILE
                | PE_RESOURCE_CALLS_PROFILE
                | X86_SIMD_PROFILE
                | X86_AVX512_X87_PROFILE
        )
    }

    /// Whether this profile names the image resource a resource-loading
    /// call with constant arguments loads, in a comment on the call's line
    /// (`resource_calls`): row 82 and its twins.
    pub const fn annotates_pe_resource_calls(&self) -> bool {
        matches!(
            base_profile_id(self.id),
            PE_RESOURCE_CALLS_PROFILE | X86_SIMD_PROFILE | X86_AVX512_X87_PROFILE
        )
    }

    /// Whether this profile shows a direct call of a PE32 i386 import thunk
    /// under the import's name and prototype (`pe32_thunks`): row 84 and its
    /// twins, which only PE32 i386 graphs select.
    pub const fn names_pe32_import_thunks(&self) -> bool {
        base_profile_id(self.id) == PE_I386_IMPORT_THUNKS_PROFILE
    }

    /// Whether this profile runs the readability layer.
    pub const fn is_readable(&self) -> bool {
        self.passes.contains(PassSet::READABLE)
    }

    pub const fn has_explicit_call_arguments(&self) -> bool {
        self.passes.contains(PassSet::EXPLICIT_CALL_ARGUMENTS)
    }

    pub const fn has_aarch64_signed_add(&self) -> bool {
        self.passes.contains(PassSet::AARCH64_SIGNED_ADD)
    }

    pub(crate) const fn has_precise_noreturn(&self) -> bool {
        self.passes.contains(PassSet::PRECISE_NORETURN)
    }

    pub(crate) const fn has_objc_arc_contracts(&self) -> bool {
        self.passes.contains(PassSet::OBJC_ARC_CONTRACTS)
    }

    pub(crate) const fn has_terminal_noreturn_abi(&self) -> bool {
        self.passes.contains(PassSet::TERMINAL_NORETURN_ABI)
    }

    pub(crate) const fn has_qualified_abi_header(&self) -> bool {
        self.passes.contains(PassSet::QUALIFIED_ABI_HEADER)
    }

    /// Whether Objective-C message sends are annotated: the Objective-C
    /// message twin (offset 0x200000) of a native row.
    pub(crate) const fn renders_objc_messages(&self) -> bool {
        self.passes.contains(PassSet::OBJC_MESSAGES)
    }

    /// Whether constant addresses print as the strings and data names they
    /// point at: the constant-literal twin (offset 0x400000) of a native row.
    pub const fn renders_constant_literals(&self) -> bool {
        self.passes.contains(PassSet::CONSTANT_LITERALS)
    }

    /// Whether this profile prints library types (`library_types`): the
    /// library-types twins (offset 0x800000).
    pub const fn has_library_types(&self) -> bool {
        self.passes.contains(PassSet::LIBRARY_TYPES)
    }

    /// Whether this profile prints the readable-text layer
    /// (`readable_text`): the readable-text twins (offset 0x1000000).
    pub const fn has_readable_text(&self) -> bool {
        self.passes.contains(PassSet::READABLE_TEXT)
    }

    /// Whether this profile prints types inferred from use
    /// (`inferred_types`): the inferred-types twins (offset 0x2000000).
    pub const fn has_inferred_types(&self) -> bool {
        self.passes.contains(PassSet::INFERRED_TYPES)
    }

    /// Whether this profile prints the readable-structure layer
    /// (`readable_structure`): the readable-structure twins (offset
    /// 0x4000000).
    pub const fn has_readable_structure(&self) -> bool {
        self.passes.contains(PassSet::READABLE_STRUCTURE)
    }

    /// Whether this profile prints the readable-declarations layer
    /// (`readable_declarations`): the readable-declarations twins (offset
    /// 0x8000000).
    pub const fn has_readable_declarations(&self) -> bool {
        self.passes.contains(PassSet::READABLE_DECLARATIONS)
    }

    /// Whether this profile prints the named-types layer: the named-types
    /// twins (offset 0x10000000).
    pub const fn has_named_types(&self) -> bool {
        self.passes.contains(PassSet::NAMED_TYPES)
    }

    /// Whether this profile prints the exact-casts layer: the exact-casts
    /// twins (offset 0x20000000).
    pub const fn has_exact_casts(&self) -> bool {
        self.passes.contains(PassSet::EXACT_CASTS)
    }

    /// Whether this profile prints the struct-types layer: the
    /// struct-types twins (offset 0x40000000).
    pub const fn has_struct_types(&self) -> bool {
        self.passes.contains(PassSet::STRUCT_TYPES)
    }

    /// Whether this profile prints the propagated-types layer: the
    /// propagated-types twins (offset 0x80000000).
    pub const fn has_propagated_types(&self) -> bool {
        self.passes.contains(PassSet::PROPAGATED_TYPES)
    }

    /// Whether this profile prints the callee-types layer: the
    /// callee-types twins (offset `1 << 32`, the first layer above the
    /// former `u32` id).
    pub const fn has_callee_types(&self) -> bool {
        self.passes.contains(PassSet::CALLEE_TYPES)
    }

    /// Whether this profile prints the array-types layer: the array-types
    /// twins (offset `1 << 33`).
    pub const fn has_array_types(&self) -> bool {
        self.passes.contains(PassSet::ARRAY_TYPES)
    }

    /// Whether this profile prints the cast-types layer: the cast-types
    /// twins (offset `1 << 34`).
    pub const fn has_cast_types(&self) -> bool {
        self.passes.contains(PassSet::CAST_TYPES)
    }

    /// Whether this profile prints the names layer: the names twins
    /// (offset `1 << 35`).
    pub const fn has_names(&self) -> bool {
        self.passes.contains(PassSet::NAMES)
    }

    /// Whether this profile prints the return-types layer: the
    /// return-types twins (offset `1 << 36`).
    pub const fn has_return_types(&self) -> bool {
        self.passes.contains(PassSet::RETURN_TYPES)
    }

    /// Whether this profile prints the field-types layer: the field-types
    /// twins (offset `1 << 46`).
    pub const fn has_field_types(&self) -> bool {
        self.passes.contains(PassSet::FIELD_TYPES)
    }

    /// Whether this profile recovers internal-callee arity from complete
    /// callee bodies and cross-register call forwarding (offset `1 << 47`).
    pub const fn has_callee_arity(&self) -> bool {
        self.passes.contains(PassSet::CALLEE_ARITY)
    }

    /// Whether this profile renders length-sliced `(ptr, const_len)` read-only
    /// string literals (offset `1 << 48`).
    pub const fn has_sliced_strings(&self) -> bool {
        self.passes.contains(PassSet::SLICED_STRINGS)
    }

    /// Whether this profile merges repeated 4-to-7 line exit epilogues and
    /// enables `clean_loops` across all functions (offset `1 << 49`).
    pub const fn has_merged_exits(&self) -> bool {
        self.passes.contains(PassSet::MERGED_EXITS)
    }

    /// Whether this profile prints per-variable storage comments on
    /// declarations (offset `1 << 50`).
    pub const fn has_var_storage(&self) -> bool {
        self.passes.contains(PassSet::VAR_STORAGE)
    }

    /// Whether this profile recovers Go floating-point ABI parameters and
    /// arguments, Go zero-arg runtime stubs, and `NoReturn`/prefix callee
    /// arity (offset `1 << 51`).
    pub const fn has_extended_abi_arity(&self) -> bool {
        self.passes.contains(PassSet::EXTENDED_ABI_ARITY)
    }

    /// Whether this profile prints the use-types layer: the use-types
    /// twins (offset `1 << 37`).
    pub const fn has_use_types(&self) -> bool {
        self.passes.contains(PassSet::USE_TYPES)
    }

    /// Whether this profile recovers additions from mixed
    /// Boolean-arithmetic: the twins at offset `1 << 38`.
    pub(crate) const fn has_mba_add(&self) -> bool {
        self.passes.contains(PassSet::MBA_ADD)
    }

    /// Whether an AArch64 return shows the floating-point value the
    /// function leaves in V0: the twins at offset `1 << 52`.
    pub(crate) const fn has_aapcs64_float_results(&self) -> bool {
        self.passes.contains(PassSet::AAPCS64_FLOAT_RESULTS)
    }

    /// Whether a recorded run keeps every answer and the three text
    /// corrections apply: the twins at offset `1 << 53`.
    pub(crate) const fn has_recorded_answers(&self) -> bool {
        self.passes.contains(PassSet::RECORDED_ANSWERS)
    }

    /// Whether callee arity is proved against the text and the shown-arity
    /// corrections apply: the twins at offset `1 << 54`.
    pub(crate) const fn has_shown_arity(&self) -> bool {
        self.passes.contains(PassSet::SHOWN_ARITY)
    }

    /// Whether the shown-arity layer's proofs are strict
    /// (`PassSet::STRICT_SHOWN_ARITY`): the twins at offset `1 << 55`.
    pub(crate) const fn has_strict_shown_arity(&self) -> bool {
        self.passes.contains(PassSet::STRICT_SHOWN_ARITY)
    }

    /// Whether unknown bits nothing reads leave the text
    /// (`PassSet::UNREAD_UNKNOWN_BITS`): the twins at offset `1 << 56`.
    pub(crate) const fn has_unread_unknown_bits(&self) -> bool {
        self.passes.contains(PassSet::UNREAD_UNKNOWN_BITS)
    }

    /// Whether this profile applies the callee-preserved-registers layer
    /// (`PassSet::CALLEE_PRESERVED_REGS`): the twins at offset `1 << 57`.
    pub(crate) const fn has_callee_preserved_regs(&self) -> bool {
        self.passes.contains(PassSet::CALLEE_PRESERVED_REGS)
    }

    /// Whether this profile applies the callee-saved table-bases layer
    /// (`PassSet::CALLEE_SAVED_TABLE_BASES`): the twins at offset `1 << 58`.
    pub(crate) const fn has_callee_saved_table_bases(&self) -> bool {
        self.passes.contains(PassSet::CALLEE_SAVED_TABLE_BASES)
    }

    /// Whether this profile proves callees under the strict rules
    /// (`PassSet::STRICT_CALLEE_PROOFS`): the twins at offset `1 << 59`.
    pub(crate) const fn has_strict_callee_proofs(&self) -> bool {
        self.passes.contains(PassSet::STRICT_CALLEE_PROOFS)
    }

    /// Whether this profile reads indirect jumps further as tail calls
    /// (`PassSet::INDIRECT_TAIL_TARGETS`): the twins at offset `1 << 60`.
    pub(crate) const fn has_indirect_tail_targets(&self) -> bool {
        self.passes.contains(PassSet::INDIRECT_TAIL_TARGETS)
    }

    /// Whether this profile resolves jumps the image's static data decides
    /// (`PassSet::STATIC_JUMP_TARGETS`): the twins at offset `1 << 61`.
    pub(crate) const fn has_static_jump_targets(&self) -> bool {
        self.passes.contains(PassSet::STATIC_JUMP_TARGETS)
    }

    pub(crate) const fn has_strict_tables(&self) -> bool {
        self.passes.contains(PassSet::STRICT_TABLES)
    }

    pub(crate) const fn has_argument_evidence(&self) -> bool {
        self.passes.contains(PassSet::ARGUMENT_EVIDENCE)
    }

    pub(crate) const fn has_go_inputs(&self) -> bool {
        self.passes.contains(PassSet::GO_INPUTS)
    }

    pub(crate) const fn has_go_spills(&self) -> bool {
        self.passes.contains(PassSet::GO_SPILLS)
    }

    pub(crate) const fn has_call_proofs(&self) -> bool {
        self.passes.contains(PassSet::CALL_PROOFS)
    }

    pub(crate) const fn has_go_tail_inputs(&self) -> bool {
        self.passes.contains(PassSet::GO_TAIL_INPUTS)
    }

    pub(crate) const fn has_go_frames(&self) -> bool {
        self.passes.contains(PassSet::GO_FRAMES)
    }

    pub(crate) const fn has_padded_spills(&self) -> bool {
        self.passes.contains(PassSet::PADDED_SPILLS)
    }

    // The pass mask is full. This refinement uses the existing profile
    // generation so that neither the mask nor its wire format grows.
    pub(crate) const fn has_aligned_restarts(&self) -> bool {
        row_offset(self.id) >= ALIGNED_RESTART_ROWS
    }

    pub(crate) const fn has_flat_traces(&self) -> bool {
        row_offset(self.id) >= FLAT_TRACE_ROWS
    }

    pub(crate) const fn has_frame_provenance(&self) -> bool {
        row_offset(self.id) >= FRAME_PROVENANCE_ROWS
    }

    pub(crate) const fn has_frame_bounds(&self) -> bool {
        row_offset(self.id) >= FRAME_BOUNDS_ROWS
    }

    pub(crate) const fn has_input_proofs(&self) -> bool {
        self.passes.contains(PassSet::INPUT_PROOFS)
    }

    /// The callee log tags of preserved-register answers this profile
    /// records: 1 to 4 under bit 57, 5 to 10 under bit 58, 11 to 16 under
    /// bit 59, none below.
    pub(crate) const fn preserved_rules(&self) -> Option<crate::callee_effects::PreservedRules> {
        if self.has_strict_callee_proofs() {
            Some(crate::callee_effects::PreservedRules::Strict)
        } else if self.has_callee_saved_table_bases() {
            Some(crate::callee_effects::PreservedRules::Entry)
        } else if self.has_callee_preserved_regs() {
            Some(crate::callee_effects::PreservedRules::LowestBlock)
        } else {
            None
        }
    }

    /// Whether the library-types layer may type a pointer the text steps
    /// by a constant, with the emitter printing the step in the pointer's
    /// elements (or through `char*`) because C scales it: the use-types
    /// twins. An earlier profile leaves such a pointer an integer, so an
    /// artifact stored under it keeps its text.
    pub const fn scales_typed_pointer_steps(&self) -> bool {
        self.has_use_types() || base_profile_id(self.id) == SYSTEM_FLOAT_VALUES_PROFILE
    }

    /// Whether this profile shows a value left in the second integer
    /// return register as the second half of a pair result: the twins at
    /// offset `1 << 39`.
    pub(crate) const fn has_pair_results(&self) -> bool {
        self.passes.contains(PassSet::PAIR_RESULTS)
    }

    /// Whether this profile prints valid C where the meaning is known: the
    /// twins at offset `1 << 40`.
    pub(crate) const fn has_valid_c(&self) -> bool {
        self.passes.contains(PassSet::VALID_C)
    }

    /// Whether this profile lays control flow out as source code writes it:
    /// the twins at offset `1 << 41`.
    pub(crate) const fn has_source_structure(&self) -> bool {
        self.passes.contains(PassSet::SOURCE_STRUCTURE)
    }

    /// Whether this profile prints returns where an unoptimized frame has
    /// them: the twins at offset `1 << 42`.
    pub(crate) const fn has_source_returns(&self) -> bool {
        self.passes.contains(PassSet::SOURCE_RETURNS)
    }

    /// Whether this profile prints the switches of unoptimized code: the
    /// twins at offset `1 << 43`.
    pub(crate) const fn has_unoptimized_switches(&self) -> bool {
        self.passes.contains(PassSet::UNOPTIMIZED_SWITCHES)
    }

    /// Whether this profile recovers additions from XOR and carry terms:
    /// the twins at offset `1 << 44`.
    pub(crate) const fn has_mba_carry_add(&self) -> bool {
        self.passes.contains(PassSet::MBA_CARRY_ADD)
    }

    /// Whether this profile reads a load once where a reader is written
    /// out to a temporary: the twins at offset `1 << 45`.
    pub(crate) const fn has_loads_read_once(&self) -> bool {
        self.passes.contains(PassSet::LOADS_READ_ONCE)
    }
}

/// Pruned SSA document schema stored in the manifest's `ssa` slot.
pub const PRUNED_SSA_SCHEMA_VERSION: u32 = 9;
/// Pseudocode schema of the native pipeline's listing.
pub const NATIVE_DECOMPILATION_SCHEMA_VERSION: u32 = 11;
pub const CALL_SITE_DECOMPILATION_SCHEMA_VERSION: u32 = 12;
/// First profile served by the native pipeline. Before its release it
/// shared IR schema 32 with legacy profile 35; it lifts with IR schema 33,
/// which no legacy profile uses.
pub const NATIVE_HIR_PROFILE: ProfileId = 36;
pub const AARCH64_PAC_LR_PROFILE: ProfileId = 37;
pub const MIPS_I_PROFILE: ProfileId = 38;
pub const MIPS_O32_PROFILE: ProfileId = 39;
pub const GO_PANIC_RECOVERY_PROFILE: ProfileId = 40;
pub const AARCH64_DIT_PROFILE: ProfileId = 41;
pub const MACHO_CLEANUP_PROFILE: ProfileId = 42;
pub const MACHO_CLEANUP_DIT_PROFILE: ProfileId = 43;
pub const MACHO_CLEANUP_MEMORY_PROFILE: ProfileId = 44;
pub const MACHO_CLEANUP_MEMORY_DIT_PROFILE: ProfileId = 45;
pub const MACHO_CLEANUP_BRANCH_PROFILE: ProfileId = 46;
pub const MACHO_CLEANUP_BRANCH_DIT_PROFILE: ProfileId = 47;
pub const MIPS_HI_LO_PROFILE: ProfileId = 48;
pub const PPU_CONDITION_PROFILE: ProfileId = 49;
pub const SPU_LOCAL_STORE_PROFILE: ProfileId = 50;
pub const R5900_CONDITIONAL_MOVE_PROFILE: ProfileId = 51;
pub const R5900_FLOAT_MEMORY_PROFILE: ProfileId = 52;
pub const R5900_QUADWORD_MEMORY_PROFILE: ProfileId = 53;
const MACHO_ARC_PROFILE: ProfileId = 54;
const MACHO_ARC_DIT_PROFILE: ProfileId = 55;
const MACHO_ARC_CLEANUP_PROFILE: ProfileId = 56;
const MACHO_ARC_CLEANUP_DIT_PROFILE: ProfileId = 57;
pub const AARCH64_VECTOR_COMPARE_ADD_PROFILE: ProfileId = 58;
pub const MACHO_VECTOR_COMPARE_ADD_PROFILE: ProfileId = 59;
pub const MACHO_DARWIN_STACK_CHECK_PROFILE: ProfileId = 60;
const MACHO_ARC_DARWIN_STACK_CHECK_PROFILE: ProfileId = 61;
pub const MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE: ProfileId = 62;
const MACHO_DARWIN_STACK_CHECK_X12_PROFILE: ProfileId = 63;
const MACHO_ARC_DARWIN_STACK_CHECK_X12_PROFILE: ProfileId = 64;
pub const MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE: ProfileId = 65;
pub const AARCH64_AES_PROFILE: ProfileId = 66;
pub const MACHO_AARCH64_AES_PROFILE: ProfileId = 67;
pub const AARCH64_AES_DISPATCH_PROFILE: ProfileId = 68;
pub const X86_VEX_EXTRACT_PROFILE: ProfileId = 69;
/// The dispatcher of `current()` (readable, call-site evidence) from IR
/// schema 47: the profile the x86 VEX dispatcher selects, or its system twin
/// when the graph has an A64 instruction schema 47 lifts.
pub const AARCH64_SYSTEM_DISPATCH_PROFILE: ProfileId = 70;
/// The same over the Mach-O dispatcher of sweep profile v93 (sweep v96).
pub const MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE: ProfileId = 71;
/// The dispatcher of `current()` from IR schema 48, and the profile it
/// selects for a PE32+ x86-64 graph with an SSE2 packed conversion that
/// schema 48 lifts: the selection of row 70 otherwise.
pub const X86_PACKED_CONVERT_PROFILE: ProfileId = 72;
/// The dispatcher of `current()` for sweep profile v114, and the profile
/// it selects for a PE32+ x86-64 graph with a continuation that only an
/// exception reaches (`pe_catch::has_continuations`): the selection of row
/// 72 otherwise. It lifts with IR schema 48 and reports floating-point
/// results like row 72.
pub const PE_CATCH_CONTINUATION_PROFILE: ProfileId = 73;
/// The dispatcher of sweep profile v115, and the profile it selects for the
/// PE32+ x86-64 graphs that row 72's rule picks (a packed conversion, or an
/// instruction that names XMM0 to XMM3 first) and that selected the plain
/// native row, the VEX row, row 72 or row 73: the selection of row 73
/// otherwise. It renders everything row 73 does, and shows the
/// floating-point arguments and return values (XMM0 to XMM3) a Microsoft
/// x64 function passes; only what is still left out is reported. Same IR
/// schema (48) as row 72.
pub const X86_FLOAT_VALUES_PROFILE: ProfileId = 74;
/// The dispatcher of `current()` from sweep profile v116, and the profile
/// it selects for a PE32+ x86-64 graph with a call (`graph_has_pe_x64_call`):
/// the selection of row 74 otherwise. It renders everything row 74 does
/// (exception continuations and floating-point values included), and a
/// carried return register whose value is a load is shown whatever came
/// before the load in memory. It lifts with IR schema 48.
pub const X86_CARRIED_LOAD_PROFILE: ProfileId = 75;
/// Rows 76 to 78 were never assigned. Their twins are also invalid.
const UNASSIGNED_ROWS: [ProfileId; 3] = [76, 77, 78];
/// The dispatcher of `current()` from sweep profile v120, and the profile
/// it selects for a PE32 i386 graph whose selection is the plain native
/// row: 32-bit x86 calls modeled under their conventions (IR schema 49,
/// `crate::x86_32_abi`). Every other graph keeps row 80's selection (rows
/// 73 to 75 and 80 never select an i386 graph).
pub const I386_ABI_PROFILE: ProfileId = 79;
/// The dispatcher of `current()` from sweep profile v121, and the profile
/// it selects for a PE or ELF AArch64 graph with an instruction IR schema 60
/// lifts (`crate::ir::graph_has_aarch64_pe_gaps`): row 75's selection
/// otherwise (rows 73 to 75 select only PE32+ x86-64 graphs, so an AArch64
/// graph's selection under them is row 72's).
pub const AARCH64_PE_GAPS_PROFILE: ProfileId = 80;
/// The dispatcher of `current()` from sweep profile v122, and the profile
/// it selects where row 75 is selected (a PE32+ x86-64 graph with a call):
/// row 79's selection otherwise. It renders everything row 75 does
/// (exception continuations, floating-point values, carried loads), and
/// shows a Control Flow Guard dispatch whose target no table names as a
/// call through the target, `(*target)(args)` with a note naming the
/// dispatcher, instead of a call of the dispatcher with `rax=target`. It
/// lifts with IR schema 48 like row 75.
pub const X86_GUARD_DISPATCH_PROFILE: ProfileId = 81;
/// The dispatcher of `current()` from sweep profile v123, and the profile
/// it selects for a PE32+ x86-64 graph that calls a resource loader through
/// an import slot (`resource_calls::graph_calls_resource_loader`): row 81's
/// selection otherwise. It does what rows 73 to 75 and 81 do and names the
/// resource a call with constant arguments loads.
pub const PE_RESOURCE_CALLS_PROFILE: ProfileId = 82;
/// System V AMD64 and AAPCS64 floating-point arguments and results.
pub const SYSTEM_FLOAT_VALUES_PROFILE: ProfileId = 83;
/// The dispatcher of `current()` from IR schema 50, and the profile it
/// selects for any x86-64 graph (PE, ELF or Mach-O) with a SIMD or AVX
/// instruction that schema 50 lifts (`graph_has_x86_simd`): row 83's
/// selection otherwise. It keeps every PE x64 feature of rows 72 to 82 on PE
/// graphs and lifts x86-64 vector instructions as Intel intrinsics.
pub const X86_SIMD_PROFILE: ProfileId = 86;
/// The dispatcher of `current()` from IR schema 62 (sweep profile v142), and
/// the profile it selects for a PE or ELF AArch64 graph with an instruction
/// IR schema 62 lifts or bounds (`graph_has_aarch64_bounded_opaque`): row 86's
/// selection otherwise. Every x86-64 graph and every AArch64 graph without a
/// schema-62-only instruction keeps its earlier selection byte for byte.
pub const AARCH64_BOUNDED_OPAQUE_PROFILE: ProfileId = 87;
/// x86-64 graphs with an EVEX AVX-512 integer or basic x87 FPU instruction
/// that IR schema 51 lifts (`graph_has_x86_avx512_or_x87`): row 87's
/// dispatcher, and the profile selected for those x86-64 graphs.
pub const X86_AVX512_X87_PROFILE: ProfileId = 88;
/// The dispatcher of `current()` from sweep profile v128, and the profile it
/// selects for a PE32 i386 graph with a direct call whose earlier selection
/// is row 79: it shows a direct call of a 32-bit import thunk (`jmp dword
/// ptr [slot]`) under the import's name and with its declared prototype
/// (`pe32_thunks`, row 84, tester report H6). Every other graph
/// keeps row 88's selection byte for byte.
pub const PE_I386_IMPORT_THUNKS_PROFILE: ProfileId = 84;
/// The dispatcher of `current()` after row 84, and the profile it selects
/// for an ARM32 graph whose selection is the plain native row: the
/// selection of row 84 otherwise. IR schema 61 lifts ARM32 register calls
/// and branches and Thumb table branches (`arm32_indirect_ir`), and the
/// frame slots of the function are named by their offset from the stack
/// pointer at entry (`local_8`) as on x86 and AArch64. Every other
/// architecture lifts under schema 61 as under schema 60.
pub const ARM32_INDIRECT_PROFILE: ProfileId = 85;
/// Native ids are below 0x1000; a twin's id is its native row's id plus the
/// offsets of what it adds. Call-site evidence (0x1000), readability
/// (0x2000), and explicit call arguments (0x8000) apply to all native rows.
/// System twins (0x4000) are available for rows 36 to 68. Signed AArch64
/// addition condition recovery (0x10000) excludes the x86-only row 69.
/// Precise no-return labels (0x20000) apply to all native rows.
const CALL_SITE_PROFILE_OFFSET: ProfileId = 0x1000;
const READABLE_PROFILE_OFFSET: ProfileId = 0x2000;
const SYSTEM_PROFILE_OFFSET: ProfileId = 0x4000;
const EXPLICIT_CALL_ARGUMENTS_PROFILE_OFFSET: ProfileId = 0x8000;
const AARCH64_SIGNED_ADD_PROFILE_OFFSET: ProfileId = 0x10000;
const PRECISE_NORETURN_PROFILE_OFFSET: ProfileId = 0x20000;
const OBJC_ARC_CONTRACTS_PROFILE_OFFSET: ProfileId = 0x40000;
const TERMINAL_NORETURN_ABI_PROFILE_OFFSET: ProfileId = 0x80000;
const QUALIFIED_ABI_HEADER_PROFILE_OFFSET: ProfileId = 0x100000;
/// Objective-C message annotations (`objc_messages`, sweep profile v117):
/// a twin of every row `TWINS` holds. `current()` adds it, and the
/// selection keeps it only for a Mach-O graph.
const OBJC_MESSAGES_PROFILE_OFFSET: ProfileId = 0x200000;
/// Constant addresses printed as strings and data names (`literals`), from
/// the sweep semantic key after the qualified-header key: a twin of every
/// row, for every format.
const CONSTANT_LITERALS_PROFILE_OFFSET: ProfileId = 0x400000;
/// Library types (`library_types`), from the sweep semantic key after the
/// constant-literal key: a twin of every row, for every format.
const LIBRARY_TYPES_PROFILE_OFFSET: ProfileId = 0x800000;
/// The readable-text layer (`readable_text`), from the sweep semantic key
/// after the library-types key: a twin of every row, for every format.
const READABLE_TEXT_PROFILE_OFFSET: ProfileId = 0x1000000;
/// Types inferred from use (`inferred_types`), from the sweep semantic key
/// after the readable-text key: a twin of every row, for every format.
const INFERRED_TYPES_PROFILE_OFFSET: ProfileId = 0x2000000;
/// The readable-structure layer (`readable_structure`), from the sweep
/// semantic key after the inferred-types key: a twin of every row, for every
/// format, applied over the inferred-types layer.
const READABLE_STRUCTURE_PROFILE_OFFSET: ProfileId = 0x4000000;
/// The readable-declarations layer (`readable_declarations`), from the
/// sweep semantic key after the readable-structure key: a twin of every
/// row, for every format, applied over the readable-structure layer.
const READABLE_DECLARATIONS_PROFILE_OFFSET: ProfileId = 0x8000000;
/// The named-types layer (`PassSet::NAMED_TYPES`), from the sweep semantic
/// key after the readable-declarations key: a twin of every row, for every
/// format, applied over the readable-declarations layer.
const NAMED_TYPES_PROFILE_OFFSET: ProfileId = 0x10000000;
/// The exact-casts layer (`PassSet::EXACT_CASTS`), from the sweep semantic
/// key after the named-types key: a twin of every row, for every format,
/// applied over the named-types layer.
const EXACT_CASTS_PROFILE_OFFSET: ProfileId = 0x20000000;
/// The struct-types layer (`PassSet::STRUCT_TYPES`), from the sweep semantic
/// key after the exact-casts key: a twin of every row, for every format,
/// applied last, over the exact-casts layer.
const STRUCT_TYPES_PROFILE_OFFSET: ProfileId = 0x40000000;
/// The propagated-types layer (`PassSet::PROPAGATED_TYPES`), from the sweep
/// semantic key after the struct-types key: a twin of every row, for every
/// format, applied last, over the struct-types layer.
///
/// This was the last free bit of the former `u32` id. Layers after it take
/// bits 32 and up of the `u64` id (`ProfileId`, `NEXT_LAYER_OFFSETS`).
const PROPAGATED_TYPES_PROFILE_OFFSET: ProfileId = 0x80000000;
/// The callee-types layer (`PassSet::CALLEE_TYPES`), from the sweep
/// semantic key after the propagated-types key: a twin of every row, for
/// every format, applied last, over the propagated-types layer. The first
/// layer above the former `u32` id (bit 32).
const CALLEE_TYPES_PROFILE_OFFSET: ProfileId = 1 << 32;
/// The array-types layer (`PassSet::ARRAY_TYPES`), from the sweep semantic
/// key after the callee-types key: a twin of every row, for every format,
/// applied last, over the callee-types layer (bit 33).
const ARRAY_TYPES_PROFILE_OFFSET: ProfileId = 1 << 33;
/// The cast-types layer (`PassSet::CAST_TYPES`), from the sweep semantic
/// key after the array-types key: a twin of every row, for every format,
/// applied last, over the array-types layer (bit 34).
const CAST_TYPES_PROFILE_OFFSET: ProfileId = 1 << 34;
/// The names layer (`PassSet::NAMES`), from the sweep semantic key after
/// the cast-types key: a twin of every row, for every format, applied
/// last, over the cast-types layer (bit 35).
const NAMES_PROFILE_OFFSET: ProfileId = 1 << 35;
/// The return-types layer (`PassSet::RETURN_TYPES`), from the sweep
/// semantic key after the names key: a twin of every row, for every
/// format, applied last, over the names layer (bit 36).
const RETURN_TYPES_PROFILE_OFFSET: ProfileId = 1 << 36;
/// The field-types layer (`PassSet::FIELD_TYPES`), from the sweep semantic
/// key after the return-types key: a twin of every row, for every format,
/// applied over the return-types layer (bit 46).
const FIELD_TYPES_PROFILE_OFFSET: ProfileId = 1 << 46;
/// The callee-arity layer (`PassSet::CALLEE_ARITY`), from the sweep semantic
/// key after the field-types key: a twin of every row, for every format,
/// applied over the field-types layer (bit 47).
const CALLEE_ARITY_PROFILE_OFFSET: ProfileId = 1 << 47;
/// The sliced-strings layer (`PassSet::SLICED_STRINGS`), from the sweep
/// semantic key after the callee-arity key: a twin of every row, for every
/// format, applied over the callee-arity layer (bit 48).
const SLICED_STRINGS_PROFILE_OFFSET: ProfileId = 1 << 48;
/// The merged-exits layer (`PassSet::MERGED_EXITS`), from the sweep semantic
/// key after the sliced-strings key: a twin of every row, for every format,
/// applied last, over the sliced-strings layer (bit 49).
const MERGED_EXITS_PROFILE_OFFSET: ProfileId = 1 << 49;
/// The variable-storage comment layer (`PassSet::VAR_STORAGE`), from the sweep
/// semantic key after the merged-exits key: a twin of every row, for every
/// format, applied over the merged-exits layer (bit 50).
const VAR_STORAGE_PROFILE_OFFSET: ProfileId = 1 << 50;
/// The extended Go ABI and noreturn callee-arity layer
/// (`PassSet::EXTENDED_ABI_ARITY`), from the sweep semantic key after the
/// variable-storage key: a twin of every row, for every format, applied over
/// the variable-storage layer (bit 51).
const EXTENDED_ABI_ARITY_PROFILE_OFFSET: ProfileId = 1 << 51;
/// The use-types layer (`PassSet::USE_TYPES`), from the sweep semantic key
/// after the extended-ABI-arity key: a twin of every row, for every format,
/// applied over the extended-ABI-arity layer (bit 37).
const USE_TYPES_PROFILE_OFFSET: ProfileId = 1 << 37;
/// The mixed Boolean-arithmetic layer (`PassSet::MBA_ADD`), from the sweep
/// semantic key after the use-types key: a twin of every row, for every
/// format, applied over the use-types layer (bit 38).
const MBA_ADD_PROFILE_OFFSET: ProfileId = 1 << 38;
/// The AAPCS64 floating-point results layer
/// (`PassSet::AAPCS64_FLOAT_RESULTS`), from the sweep semantic key after the
/// mixed Boolean-arithmetic key: a twin of every row, for every format,
/// applied last, over the mixed Boolean-arithmetic layer (bit 52).
const AAPCS64_FLOAT_RESULTS_PROFILE_OFFSET: ProfileId = 1 << 52;
/// The recorded-answers layer (`PassSet::RECORDED_ANSWERS`), from the sweep
/// semantic key after the AAPCS64 floating-point results key: a twin of
/// every row, for every format, applied last, over the AAPCS64
/// floating-point results layer (bit 53).
const RECORDED_ANSWERS_PROFILE_OFFSET: ProfileId = 1 << 53;
/// The shown-arity layer (`PassSet::SHOWN_ARITY`), from the sweep semantic
/// key after the recorded-answers key: a twin of every row, for every
/// format, applied last, over the recorded-answers layer (bit 54).
const SHOWN_ARITY_PROFILE_OFFSET: ProfileId = 1 << 54;
/// The strict shown-arity layer (`PassSet::STRICT_SHOWN_ARITY`), from the
/// sweep semantic key after the shown-arity key: a twin of every row, for
/// every format, applied last, over the shown-arity layer (bit 55).
const STRICT_SHOWN_ARITY_PROFILE_OFFSET: ProfileId = 1 << 55;
/// The unread-unknown-bits layer (`PassSet::UNREAD_UNKNOWN_BITS`), from the
/// sweep semantic key after the strict shown-arity key: a twin of every
/// row, for every format, applied last, over the strict shown-arity layer
/// (bit 56).
const UNREAD_UNKNOWN_BITS_PROFILE_OFFSET: ProfileId = 1 << 56;
/// The callee-preserved-registers layer (`PassSet::CALLEE_PRESERVED_REGS`),
/// from the sweep semantic key after the unread-unknown-bits key: a twin of
/// every row, for every format, applied last, over the unread-unknown-bits
/// layer (bit 57).
const CALLEE_PRESERVED_REGS_PROFILE_OFFSET: ProfileId = 1 << 57;
/// The callee-saved table-bases layer (`PassSet::CALLEE_SAVED_TABLE_BASES`),
/// from the sweep semantic key after the callee-preserved-registers key: a
/// twin of every row, for every format, applied last, over the
/// callee-preserved-registers layer (bit 58).
const CALLEE_SAVED_TABLE_BASES_PROFILE_OFFSET: ProfileId = 1 << 58;
/// The strict callee proofs layer (`PassSet::STRICT_CALLEE_PROOFS`), from
/// the sweep semantic key after the callee-saved table-bases key: a twin of
/// every row, for every format, applied last, over the callee-saved
/// table-bases layer (bit 59).
const STRICT_CALLEE_PROOFS_PROFILE_OFFSET: ProfileId = 1 << 59;
/// The indirect-tail-targets layer (`PassSet::INDIRECT_TAIL_TARGETS`), from
/// the sweep semantic key after the strict callee proofs key: a twin of
/// every row, for every format, applied last, over the strict callee proofs
/// layer (bit 60).
const INDIRECT_TAIL_TARGETS_PROFILE_OFFSET: ProfileId = 1 << 60;
/// The static-jump-targets layer (`PassSet::STATIC_JUMP_TARGETS`), from the
/// sweep semantic key after the indirect-tail-targets key: a twin of every
/// row, for every format, applied last, over the indirect-tail-targets
/// layer (bit 61).
const STATIC_JUMP_TARGETS_PROFILE_OFFSET: ProfileId = 1 << 61;
/// The pair-results layer (`PassSet::PAIR_RESULTS`), from the sweep
/// semantic key after the mixed Boolean-arithmetic key: a twin of every
/// row, for every format, applied last, over the mixed Boolean-arithmetic
/// layer (bit 39).
const PAIR_RESULTS_PROFILE_OFFSET: ProfileId = 1 << 39;
/// The valid-C layer (`PassSet::VALID_C`), from the sweep semantic key
/// after the pair-results key: a twin of every row, for every format,
/// applied last, over the pair-results layer (bit 40).
const VALID_C_PROFILE_OFFSET: ProfileId = 1 << 40;
/// The source-structure layer (`PassSet::SOURCE_STRUCTURE`), from the
/// sweep semantic key after the valid-C key: a twin of every row, for
/// every format, applied last, over the valid-C layer (bit 41).
const SOURCE_STRUCTURE_PROFILE_OFFSET: ProfileId = 1 << 41;
/// The source-returns layer (`PassSet::SOURCE_RETURNS`), from the sweep
/// semantic key after the source-structure key: a twin of every row, for
/// every format, applied last, over the source-structure layer (bit 42).
const SOURCE_RETURNS_PROFILE_OFFSET: ProfileId = 1 << 42;
/// The unoptimized-switches layer (`PassSet::UNOPTIMIZED_SWITCHES`), from
/// the sweep semantic key after the source-returns key: a twin of every
/// row, for every format, applied last, over the source-returns layer (bit
/// 43).
const UNOPTIMIZED_SWITCHES_PROFILE_OFFSET: ProfileId = 1 << 43;
/// The XOR-and-carry addition layer (`PassSet::MBA_CARRY_ADD`), from the
/// sweep semantic key after the unoptimized-switches key: a twin of every
/// row, for every format, applied last, over the unoptimized-switches layer
/// (bit 44).
const MBA_CARRY_ADD_PROFILE_OFFSET: ProfileId = 1 << 44;
/// The loads-read-once layer (`PassSet::LOADS_READ_ONCE`), from the sweep
/// semantic key after the XOR-and-carry addition key: a twin of every row,
/// for every format, applied last, over the XOR-and-carry addition layer
/// (bit 45).
const LOADS_READ_ONCE_PROFILE_OFFSET: ProfileId = 1 << 45;
const STRICT_TABLES_PROFILE_OFFSET: ProfileId = 1 << 62;
const ARGUMENT_EVIDENCE_PROFILE_OFFSET: ProfileId = 1 << 63;
/// The high word is full. See `GO_INPUT_ROWS` for the next generation.
const NEXT_LAYER_OFFSETS: ProfileId = CALLEE_TYPES_PROFILE_OFFSET
    | ARRAY_TYPES_PROFILE_OFFSET
    | CAST_TYPES_PROFILE_OFFSET
    | NAMES_PROFILE_OFFSET
    | RETURN_TYPES_PROFILE_OFFSET
    | FIELD_TYPES_PROFILE_OFFSET
    | CALLEE_ARITY_PROFILE_OFFSET
    | SLICED_STRINGS_PROFILE_OFFSET
    | MERGED_EXITS_PROFILE_OFFSET
    | VAR_STORAGE_PROFILE_OFFSET
    | EXTENDED_ABI_ARITY_PROFILE_OFFSET
    | USE_TYPES_PROFILE_OFFSET
    | MBA_ADD_PROFILE_OFFSET
    | AAPCS64_FLOAT_RESULTS_PROFILE_OFFSET
    | RECORDED_ANSWERS_PROFILE_OFFSET
    | SHOWN_ARITY_PROFILE_OFFSET
    | STRICT_SHOWN_ARITY_PROFILE_OFFSET
    | UNREAD_UNKNOWN_BITS_PROFILE_OFFSET
    | CALLEE_PRESERVED_REGS_PROFILE_OFFSET
    | CALLEE_SAVED_TABLE_BASES_PROFILE_OFFSET
    | STRICT_CALLEE_PROOFS_PROFILE_OFFSET
    | INDIRECT_TAIL_TARGETS_PROFILE_OFFSET
    | STATIC_JUMP_TARGETS_PROFILE_OFFSET
    | PAIR_RESULTS_PROFILE_OFFSET
    | VALID_C_PROFILE_OFFSET
    | SOURCE_STRUCTURE_PROFILE_OFFSET
    | SOURCE_RETURNS_PROFILE_OFFSET
    | UNOPTIMIZED_SWITCHES_PROFILE_OFFSET
    | MBA_CARRY_ADD_PROFILE_OFFSET
    | LOADS_READ_ONCE_PROFILE_OFFSET
    | STRICT_TABLES_PROFILE_OFFSET
    | ARGUMENT_EVIDENCE_PROFILE_OFFSET;
/// The twin offsets whose rows are made on first use (`lazy_twin`) rather
/// than stored in `TWINS`, which each of them would double. Each applies to
/// every row of the table, in any combination, and its bit is the id's own:
/// a lazy twin's id is its table row's id plus its lazy offsets.
const LAZY_OFFSETS: ProfileId = OBJC_MESSAGES_PROFILE_OFFSET
    | CONSTANT_LITERALS_PROFILE_OFFSET
    | LIBRARY_TYPES_PROFILE_OFFSET
    | READABLE_TEXT_PROFILE_OFFSET
    | INFERRED_TYPES_PROFILE_OFFSET
    | READABLE_STRUCTURE_PROFILE_OFFSET
    | READABLE_DECLARATIONS_PROFILE_OFFSET
    | NAMED_TYPES_PROFILE_OFFSET
    | EXACT_CASTS_PROFILE_OFFSET
    | STRUCT_TYPES_PROFILE_OFFSET
    | PROPAGATED_TYPES_PROFILE_OFFSET
    | NEXT_LAYER_OFFSETS;
/// The lazy layers `for_graph` peels and restores as they are: every one but
/// the Objective-C messages layer, which only a Mach-O graph keeps.
const PLAIN_LAYER_OFFSETS: ProfileId = LAZY_OFFSETS & !OBJC_MESSAGES_PROFILE_OFFSET;
/// Every twin offset.
const TWIN_OFFSETS: ProfileId = TABLE_OFFSETS | LAZY_OFFSETS;
/// The offsets `TWINS` holds every combination of.
const TABLE_OFFSETS: ProfileId = CALL_SITE_PROFILE_OFFSET
    | READABLE_PROFILE_OFFSET
    | SYSTEM_PROFILE_OFFSET
    | EXPLICIT_CALL_ARGUMENTS_PROFILE_OFFSET
    | AARCH64_SIGNED_ADD_PROFILE_OFFSET
    | PRECISE_NORETURN_PROFILE_OFFSET
    | OBJC_ARC_CONTRACTS_PROFILE_OFFSET
    | TERMINAL_NORETURN_ABI_PROFILE_OFFSET
    | QUALIFIED_ABI_HEADER_PROFILE_OFFSET;
const TWIN_COMBINATIONS: usize = (TABLE_OFFSETS >> 12) as usize + 1;
/// The highest native row with twins.
const LAST_TWIN_ROW: ProfileId = X86_AVX512_X87_PROFILE;
/// Rows 136 to 188 mirror 36 to 88, including their holes. Only profiles
/// with the preceding argument layer can select them. No extra static table.
const GO_INPUT_ROWS: ProfileId = 100;
const GO_SPILL_ROWS: ProfileId = 200;
const CALL_PROOF_ROWS: ProfileId = 300;
const GO_TAIL_ROWS: ProfileId = 400;
const INPUT_PROOF_ROWS: ProfileId = 500;
const GO_FRAME_ROWS: ProfileId = 600;
const PADDED_SPILL_ROWS: ProfileId = 700;
const ALIGNED_RESTART_ROWS: ProfileId = 800;
const FLAT_TRACE_ROWS: ProfileId = 900;
const FRAME_PROVENANCE_ROWS: ProfileId = 1000;
const FRAME_BOUNDS_ROWS: ProfileId = 1100;
const _: () = assert!(LAST_TWIN_ROW < NATIVE_HIR_PROFILE + GO_INPUT_ROWS);

const fn row_offset(id: ProfileId) -> ProfileId {
    let row = id & !TWIN_OFFSETS;
    // Each generation preserves the original row numbers and holes.
    let offset = row / 100 * 100;
    if id & ARGUMENT_EVIDENCE_PROFILE_OFFSET != 0
        && offset <= FRAME_BOUNDS_ROWS
        && row >= NATIVE_HIR_PROFILE + offset
        && row <= LAST_TWIN_ROW + offset
    {
        offset
    } else {
        0
    }
}
/// Native rows with twins: 36 to `LAST_TWIN_ROW`, without the unassigned
/// ids.
const TWIN_ROWS: usize = (LAST_TWIN_ROW - NATIVE_HIR_PROFILE + 1) as usize;

/// Whether `base` is one of `UNASSIGNED_ROWS`.
const fn is_unassigned_row(base: ProfileId) -> bool {
    let mut index = 0;
    while index < UNASSIGNED_ROWS.len() {
        if UNASSIGNED_ROWS[index] == base {
            return true;
        }
        index += 1;
    }
    false
}

/// Whether `base` (an id without twin offsets) is a native row with twins.
const fn is_twin_row(base: ProfileId) -> bool {
    base >= NATIVE_HIR_PROFILE && base <= LAST_TWIN_ROW && !is_unassigned_row(base)
}

const LEGACY_COUNT: usize = (IR_SCHEMA_VERSION - LEGACY_IR_SCHEMA_VERSION + 1) as usize;

const fn legacy_row(ir_schema: u32) -> SemanticProfile {
    SemanticProfile {
        id: semantic_profile_for_ir(ir_schema),
        ir_schema,
        ssa_schema: SSA_SCHEMA_VERSION,
        decompilation_schema: DECOMPILATION_SCHEMA_VERSION,
        passes: PassSet::LEGACY,
        proto_db: None,
    }
}

/// One row per supported IR schema, in IR schema order.
static LEGACY: [SemanticProfile; LEGACY_COUNT] = {
    let mut rows = [legacy_row(LEGACY_IR_SCHEMA_VERSION); LEGACY_COUNT];
    let mut index = 0;
    while index < LEGACY_COUNT {
        rows[index] = legacy_row(LEGACY_IR_SCHEMA_VERSION + index as u32);
        index += 1;
    }
    rows
};

/// Profiles of the native pipeline, in id order. One row is added per
/// landing; a shipped row is never edited.
///
/// Profile 36: pruned SSA, simplification, branch conditions, call
/// recovery and the C-like emitter. Its `ssa` slot holds the provenance
/// document (SSA schema 9), not the SSA values.
static NATIVE: [SemanticProfile; 33] = [
    native_row(NATIVE_HIR_PROFILE, NATIVE_COVERAGE_IR_SCHEMA_VERSION),
    native_row(AARCH64_PAC_LR_PROFILE, AARCH64_PAC_LR_IR_SCHEMA_VERSION),
    native_row(MIPS_I_PROFILE, MIPS_I_IR_SCHEMA_VERSION),
    native_row(MIPS_O32_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(GO_PANIC_RECOVERY_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(AARCH64_DIT_PROFILE, AARCH64_DIT_IR_SCHEMA_VERSION),
    native_row(MACHO_CLEANUP_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(MACHO_CLEANUP_DIT_PROFILE, AARCH64_DIT_IR_SCHEMA_VERSION),
    native_row(MACHO_CLEANUP_MEMORY_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(
        MACHO_CLEANUP_MEMORY_DIT_PROFILE,
        AARCH64_DIT_IR_SCHEMA_VERSION,
    ),
    native_row(MACHO_CLEANUP_BRANCH_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(
        MACHO_CLEANUP_BRANCH_DIT_PROFILE,
        AARCH64_DIT_IR_SCHEMA_VERSION,
    ),
    native_row(MIPS_HI_LO_PROFILE, MIPS_HI_LO_IR_SCHEMA_VERSION),
    native_row(PPU_CONDITION_PROFILE, PPU_CONDITION_IR_SCHEMA_VERSION),
    native_row(SPU_LOCAL_STORE_PROFILE, SPU_LOCAL_STORE_IR_SCHEMA_VERSION),
    native_row(
        R5900_CONDITIONAL_MOVE_PROFILE,
        R5900_CONDITIONAL_MOVE_IR_SCHEMA_VERSION,
    ),
    native_row(
        R5900_FLOAT_MEMORY_PROFILE,
        R5900_FLOAT_MEMORY_IR_SCHEMA_VERSION,
    ),
    native_row(
        R5900_QUADWORD_MEMORY_PROFILE,
        R5900_QUADWORD_MEMORY_IR_SCHEMA_VERSION,
    ),
    native_row(MACHO_ARC_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(MACHO_ARC_DIT_PROFILE, AARCH64_DIT_IR_SCHEMA_VERSION),
    native_row(MACHO_ARC_CLEANUP_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(MACHO_ARC_CLEANUP_DIT_PROFILE, AARCH64_DIT_IR_SCHEMA_VERSION),
    native_row(
        AARCH64_VECTOR_COMPARE_ADD_PROFILE,
        AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_VECTOR_COMPARE_ADD_PROFILE,
        AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION,
    ),
    native_row(MACHO_DARWIN_STACK_CHECK_PROFILE, MIPS_O32_IR_SCHEMA_VERSION),
    native_row(
        MACHO_ARC_DARWIN_STACK_CHECK_PROFILE,
        MIPS_O32_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE,
        AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_DARWIN_STACK_CHECK_X12_PROFILE,
        MIPS_O32_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_ARC_DARWIN_STACK_CHECK_X12_PROFILE,
        MIPS_O32_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE,
        AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION,
    ),
    native_row(AARCH64_AES_PROFILE, AARCH64_AES_IR_SCHEMA_VERSION),
    native_row(MACHO_AARCH64_AES_PROFILE, AARCH64_AES_IR_SCHEMA_VERSION),
    native_row(AARCH64_AES_DISPATCH_PROFILE, AARCH64_AES_IR_SCHEMA_VERSION),
];

const fn native_row(id: ProfileId, ir_schema: u32) -> SemanticProfile {
    SemanticProfile {
        id,
        ir_schema,
        ssa_schema: PRUNED_SSA_SCHEMA_VERSION,
        decompilation_schema: NATIVE_DECOMPILATION_SCHEMA_VERSION,
        passes: PassSet::PRUNED_SSA
            .union(PassSet::SIMPLIFY)
            .union(PassSet::CONDITIONS)
            .union(PassSet::CALLS)
            .union(PassSet::EMIT),
        proto_db: None,
    }
}

static X86_VEX_EXTRACT: SemanticProfile =
    native_row(X86_VEX_EXTRACT_PROFILE, X86_VEX_EXTRACT_IR_SCHEMA_VERSION);

/// Dispatch rows after the x86 VEX dispatcher, in id order.
static SYSTEM_DISPATCH: [SemanticProfile; 2] = [
    native_row(
        AARCH64_SYSTEM_DISPATCH_PROFILE,
        AARCH64_SYSTEM_IR_SCHEMA_VERSION,
    ),
    native_row(
        MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE,
        AARCH64_SYSTEM_IR_SCHEMA_VERSION,
    ),
];

static X86_PACKED_CONVERT: SemanticProfile = native_row(
    X86_PACKED_CONVERT_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static PE_CATCH_CONTINUATION: SemanticProfile = native_row(
    PE_CATCH_CONTINUATION_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static X86_FLOAT_VALUES: SemanticProfile = native_row(
    X86_FLOAT_VALUES_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static X86_CARRIED_LOAD: SemanticProfile = native_row(
    X86_CARRIED_LOAD_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static I386_ABI: SemanticProfile = native_row(I386_ABI_PROFILE, I386_ABI_IR_SCHEMA_VERSION);

static X86_GUARD_DISPATCH: SemanticProfile = native_row(
    X86_GUARD_DISPATCH_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static PE_RESOURCE_CALLS: SemanticProfile = native_row(
    PE_RESOURCE_CALLS_PROFILE,
    X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
);

static X86_SIMD: SemanticProfile = native_row(X86_SIMD_PROFILE, X86_SIMD_IR_SCHEMA_VERSION);

static AARCH64_BOUNDED_OPAQUE: SemanticProfile = native_row(
    AARCH64_BOUNDED_OPAQUE_PROFILE,
    AARCH64_BOUNDED_OPAQUE_IR_SCHEMA_VERSION,
);

static X86_AVX512_X87: SemanticProfile =
    native_row(X86_AVX512_X87_PROFILE, X86_AVX512_X87_IR_SCHEMA_VERSION);

static AARCH64_PE_GAPS: SemanticProfile =
    native_row(AARCH64_PE_GAPS_PROFILE, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);

static SYSTEM_FLOAT_VALUES: SemanticProfile = native_row(
    SYSTEM_FLOAT_VALUES_PROFILE,
    AARCH64_PE_GAPS_IR_SCHEMA_VERSION,
);

/// Row 84 lifts a PE32 i386 graph as row 79 does.
static PE_I386_IMPORT_THUNKS: SemanticProfile = native_row(
    PE_I386_IMPORT_THUNKS_PROFILE,
    AARCH64_PE_GAPS_IR_SCHEMA_VERSION,
);
static ARM32_INDIRECT: SemanticProfile =
    native_row(ARM32_INDIRECT_PROFILE, ARM32_INDIRECT_IR_SCHEMA_VERSION);

/// The native row of an id below 0x1000 with twins: 36 to `LAST_TWIN_ROW`.
/// The slots of the unassigned ids hold row 75 and are never served.
const fn twin_base(index: usize) -> SemanticProfile {
    if index == (ARM32_INDIRECT_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return ARM32_INDIRECT;
    }
    if index == (SYSTEM_FLOAT_VALUES_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return SYSTEM_FLOAT_VALUES;
    }
    if index == (AARCH64_PE_GAPS_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return AARCH64_PE_GAPS;
    }
    if index == (I386_ABI_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return I386_ABI;
    }
    if index == (X86_GUARD_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return X86_GUARD_DISPATCH;
    }
    if index == (PE_RESOURCE_CALLS_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return PE_RESOURCE_CALLS;
    }
    if index == (X86_SIMD_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return X86_SIMD;
    }
    if index == (AARCH64_BOUNDED_OPAQUE_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return AARCH64_BOUNDED_OPAQUE;
    }
    if index == (X86_AVX512_X87_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return X86_AVX512_X87;
    }
    if index == (PE_I386_IMPORT_THUNKS_PROFILE - NATIVE_HIR_PROFILE) as usize {
        return PE_I386_IMPORT_THUNKS;
    }
    if index < NATIVE.len() {
        NATIVE[index]
    } else if index == NATIVE.len() {
        X86_VEX_EXTRACT
    } else if index <= NATIVE.len() + SYSTEM_DISPATCH.len() {
        SYSTEM_DISPATCH[index - NATIVE.len() - 1]
    } else if index == NATIVE.len() + SYSTEM_DISPATCH.len() + 1 {
        X86_PACKED_CONVERT
    } else if index == NATIVE.len() + SYSTEM_DISPATCH.len() + 2 {
        PE_CATCH_CONTINUATION
    } else if index == NATIVE.len() + SYSTEM_DISPATCH.len() + 3 {
        X86_FLOAT_VALUES
    } else {
        X86_CARRIED_LOAD
    }
}

/// A native row with the twin offsets in `flags` (a multiple of 0x1000)
/// applied: call-site evidence changes the pseudocode schema, readable changes
/// the layout, system lifts with IR schema 47, and explicit arguments mark
/// uncertainty at calls. The signed-add twin adds an AArch64 condition rewrite.
const fn twin_row(base: SemanticProfile, flags: ProfileId) -> SemanticProfile {
    let mut row = base;
    row.id = base.id + flags;
    if flags & CALL_SITE_PROFILE_OFFSET != 0 {
        row.decompilation_schema = CALL_SITE_DECOMPILATION_SCHEMA_VERSION;
    }
    if flags & READABLE_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::READABLE);
    }
    if flags & SYSTEM_PROFILE_OFFSET != 0 {
        row.ir_schema = AARCH64_SYSTEM_IR_SCHEMA_VERSION;
    }
    if flags & EXPLICIT_CALL_ARGUMENTS_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::EXPLICIT_CALL_ARGUMENTS);
    }
    if flags & AARCH64_SIGNED_ADD_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::AARCH64_SIGNED_ADD);
    }
    if flags & PRECISE_NORETURN_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::PRECISE_NORETURN);
    }
    if flags & OBJC_ARC_CONTRACTS_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::OBJC_ARC_CONTRACTS);
    }
    if flags & TERMINAL_NORETURN_ABI_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::TERMINAL_NORETURN_ABI);
    }
    if flags & QUALIFIED_ABI_HEADER_PROFILE_OFFSET != 0 {
        row.passes = row.passes.union(PassSet::QUALIFIED_ABI_HEADER);
    }
    row
}

/// Every combination of the twin offsets for each native row 36 to 75, in
/// that order. Rows 69 to 75 have no system twin (69 is x86-only, 70 and
/// 71 are system dispatchers already, 72 dispatches over 70, 73 over 72, 74
/// over 73 and 75 over 74).
/// Row 69 also has no signed-add twin.
static TWINS: [[SemanticProfile; TWIN_ROWS]; TWIN_COMBINATIONS] = {
    let mut table = [[twin_base(0); TWIN_ROWS]; TWIN_COMBINATIONS];
    let mut flags = 0;
    while flags < TWIN_COMBINATIONS {
        let mut index = 0;
        while index < TWIN_ROWS {
            table[flags][index] = twin_row(twin_base(index), (flags as ProfileId) << 12);
            index += 1;
        }
        flags += 1;
    }
    table
};

fn twin_slot(id: ProfileId) -> Option<&'static SemanticProfile> {
    if id & LAZY_OFFSETS != 0 {
        return twin_slot((id & !LAZY_OFFSETS) - row_offset(id)).map(|row| lazy_twin(row, id));
    }
    let base = id & !TABLE_OFFSETS;
    let flags = id & TABLE_OFFSETS;
    if !is_twin_row(base)
        || id & !(TABLE_OFFSETS | 0xfff) != 0
        || (flags & SYSTEM_PROFILE_OFFSET != 0 && base > AARCH64_AES_DISPATCH_PROFILE)
        || (flags & AARCH64_SIGNED_ADD_PROFILE_OFFSET != 0 && base == X86_VEX_EXTRACT_PROFILE)
    {
        return None;
    }
    Some(&TWINS[(flags >> 12) as usize][(base - NATIVE_HIR_PROFILE) as usize])
}

/// The twin of the table row `row` with the lazy offsets `lazy` added (a
/// nonzero subset of `LAZY_OFFSETS`): the row with each offset's pass. Made
/// once per id and kept for the process, so at most one per table row and
/// combination.
fn lazy_twin(row: &'static SemanticProfile, id: ProfileId) -> &'static SemanticProfile {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static MADE: OnceLock<Mutex<HashMap<ProfileId, &'static SemanticProfile>>> = OnceLock::new();
    let lazy = id & LAZY_OFFSETS;
    debug_assert!(lazy != 0 && row.id + row_offset(id) == id & !LAZY_OFFSETS);
    // A function asks for some twenty twins as its profile is put together:
    // each thread remembers the ones it was given, and takes the lock only
    // for one it has not seen. The twin is the same reference either way.
    const MAX_REMEMBERED: usize = 4096;
    thread_local! {
        static SEEN: std::cell::RefCell<super::id_hash::IdMap<ProfileId, &'static SemanticProfile>> =
            std::cell::RefCell::default();
    }
    if let Some(twin) = SEEN.with(|seen| seen.borrow().get(&id).copied()) {
        return twin;
    }
    let twin = lazy_twin_shared(row, lazy, id, &MADE);
    SEEN.with(|seen| {
        let mut seen = seen.borrow_mut();
        if seen.len() < MAX_REMEMBERED {
            seen.insert(id, twin);
        }
    });
    twin
}

/// [`lazy_twin`]'s twin from the table every thread shares, made on first
/// use.
fn lazy_twin_shared(
    row: &'static SemanticProfile,
    lazy: ProfileId,
    id: ProfileId,
    made: &std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<ProfileId, &'static SemanticProfile>>,
    >,
) -> &'static SemanticProfile {
    let mut made = made
        .get_or_init(std::sync::Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *made.entry(id).or_insert_with(|| {
        let mut twin = *row;
        twin.id = id;
        if lazy & OBJC_MESSAGES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::OBJC_MESSAGES);
        }
        if lazy & CONSTANT_LITERALS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CONSTANT_LITERALS);
        }
        if lazy & LIBRARY_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::LIBRARY_TYPES);
        }
        if lazy & READABLE_TEXT_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::READABLE_TEXT);
        }
        if lazy & INFERRED_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::INFERRED_TYPES);
        }
        if lazy & READABLE_STRUCTURE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::READABLE_STRUCTURE);
        }
        if lazy & READABLE_DECLARATIONS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::READABLE_DECLARATIONS);
        }
        if lazy & NAMED_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::NAMED_TYPES);
        }
        if lazy & EXACT_CASTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::EXACT_CASTS);
        }
        if lazy & STRUCT_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::STRUCT_TYPES);
        }
        if lazy & PROPAGATED_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::PROPAGATED_TYPES);
        }
        if lazy & CALLEE_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CALLEE_TYPES);
        }
        if lazy & ARRAY_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARRAY_TYPES);
        }
        if lazy & CAST_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CAST_TYPES);
        }
        if lazy & NAMES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::NAMES);
        }
        if lazy & RETURN_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::RETURN_TYPES);
        }
        if lazy & FIELD_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::FIELD_TYPES);
        }
        if lazy & CALLEE_ARITY_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CALLEE_ARITY);
        }
        if lazy & SLICED_STRINGS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SLICED_STRINGS);
        }
        if lazy & MERGED_EXITS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::MERGED_EXITS);
        }
        if lazy & VAR_STORAGE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::VAR_STORAGE);
        }
        if lazy & EXTENDED_ABI_ARITY_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::EXTENDED_ABI_ARITY);
        }
        if lazy & USE_TYPES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::USE_TYPES);
        }
        if lazy & MBA_ADD_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::MBA_ADD);
        }
        if lazy & AAPCS64_FLOAT_RESULTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::AAPCS64_FLOAT_RESULTS);
        }
        if lazy & RECORDED_ANSWERS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::RECORDED_ANSWERS);
        }
        if lazy & SHOWN_ARITY_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SHOWN_ARITY);
        }
        if lazy & STRICT_SHOWN_ARITY_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::STRICT_SHOWN_ARITY);
        }
        if lazy & UNREAD_UNKNOWN_BITS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::UNREAD_UNKNOWN_BITS);
        }
        if lazy & CALLEE_PRESERVED_REGS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CALLEE_PRESERVED_REGS);
        }
        if lazy & CALLEE_SAVED_TABLE_BASES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::CALLEE_SAVED_TABLE_BASES);
        }
        if lazy & STRICT_CALLEE_PROOFS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::STRICT_CALLEE_PROOFS);
        }
        if lazy & INDIRECT_TAIL_TARGETS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::INDIRECT_TAIL_TARGETS);
        }
        if lazy & STATIC_JUMP_TARGETS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::STATIC_JUMP_TARGETS);
        }
        if lazy & PAIR_RESULTS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::PAIR_RESULTS);
        }
        if lazy & VALID_C_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::VALID_C);
        }
        if lazy & SOURCE_STRUCTURE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SOURCE_STRUCTURE);
        }
        if lazy & SOURCE_RETURNS_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::SOURCE_RETURNS);
        }
        if lazy & UNOPTIMIZED_SWITCHES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::UNOPTIMIZED_SWITCHES);
        }
        if lazy & MBA_CARRY_ADD_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::MBA_CARRY_ADD);
        }
        if lazy & STRICT_TABLES_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::STRICT_TABLES);
        }
        if lazy & ARGUMENT_EVIDENCE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::ARGUMENT_EVIDENCE);
        }
        if row_offset(id) >= GO_INPUT_ROWS {
            twin.passes = twin.passes.union(PassSet::GO_INPUTS);
        }
        if row_offset(id) >= GO_SPILL_ROWS {
            twin.passes = twin.passes.union(PassSet::GO_SPILLS);
        }
        if row_offset(id) >= CALL_PROOF_ROWS {
            twin.passes = twin.passes.union(PassSet::CALL_PROOFS);
        }
        if row_offset(id) >= GO_TAIL_ROWS {
            twin.passes = twin.passes.union(PassSet::GO_TAIL_INPUTS);
        }
        if row_offset(id) >= INPUT_PROOF_ROWS {
            twin.passes = twin.passes.union(PassSet::INPUT_PROOFS);
        }
        if row_offset(id) >= GO_FRAME_ROWS {
            twin.passes = twin.passes.union(PassSet::GO_FRAMES);
        }
        if row_offset(id) >= PADDED_SPILL_ROWS {
            twin.passes = twin.passes.union(PassSet::PADDED_SPILLS);
        }
        if lazy & LOADS_READ_ONCE_PROFILE_OFFSET != 0 {
            twin.passes = twin.passes.union(PassSet::LOADS_READ_ONCE);
        }
        Box::leak(Box::new(twin))
    })
}

/// The profile with twin offsets added or removed, when that profile exists;
/// otherwise the profile as it is.
fn with_offsets(
    profile_: &'static SemanticProfile,
    add: ProfileId,
    remove: ProfileId,
) -> &'static SemanticProfile {
    if twin_slot(profile_.id).is_none() {
        return profile_;
    }
    let mut id = (profile_.id | add) & !remove;
    if remove & ARGUMENT_EVIDENCE_PROFILE_OFFSET != 0 {
        id -= row_offset(profile_.id);
    }
    twin_slot(id).unwrap_or(profile_)
}

/// Restore the same generation after dispatch selected a different row.
fn restore_layers(
    base: &'static SemanticProfile,
    requested: &SemanticProfile,
    layers: ProfileId,
) -> &'static SemanticProfile {
    twin_slot((base.id | layers) + row_offset(requested.id)).unwrap_or(base)
}

/// The id with every twin offset removed: the native row whose lift and
/// passes decide which features a profile has.
pub(crate) const fn base_profile_id(id: ProfileId) -> ProfileId {
    let base = (id & !TWIN_OFFSETS) - row_offset(id);
    if is_twin_row(base) { base } else { id }
}

/// The id with only the call-site-evidence offset removed.
pub(crate) const fn evidence_base_id(id: ProfileId) -> ProfileId {
    if base_profile_id(id) != id || (id >= NATIVE_HIR_PROFILE && id <= 0xfff) {
        id & !CALL_SITE_PROFILE_OFFSET
    } else {
        id
    }
}

/// Whether the profile is a system twin (IR schema 47) of a native row.
pub(crate) const fn is_system_twin(id: ProfileId) -> bool {
    base_profile_id(id) != id && id & SYSTEM_PROFILE_OFFSET != 0
}

pub(crate) fn with_call_site_evidence(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CALL_SITE_PROFILE_OFFSET, 0)
}

/// The readable twin of a native profile; any other profile as it is.
pub(crate) fn with_readable(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, READABLE_PROFILE_OFFSET, 0)
}

/// The profile a readable twin was made from.
pub(crate) fn without_readable(profile_: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(profile_, 0, READABLE_PROFILE_OFFSET)
}

/// The twin for current call-argument presentation.
pub(crate) fn with_explicit_call_arguments(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, EXPLICIT_CALL_ARGUMENTS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_explicit_call_arguments(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, EXPLICIT_CALL_ARGUMENTS_PROFILE_OFFSET)
}

/// Enable signed-add recovery on a dispatcher or a selected native profile.
pub(crate) fn with_aarch64_signed_add(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, AARCH64_SIGNED_ADD_PROFILE_OFFSET, 0)
}

pub(crate) fn with_precise_noreturn(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, PRECISE_NORETURN_PROFILE_OFFSET, 0)
}

/// A separately keyed version of ARC import signatures. Older profile IDs
/// retain their saved output and callee-source digest.
pub(crate) fn with_objc_arc_contracts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, OBJC_ARC_CONTRACTS_PROFILE_OFFSET, 0)
}

fn without_objc_arc_contracts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, OBJC_ARC_CONTRACTS_PROFILE_OFFSET)
}

pub(crate) fn with_terminal_noreturn_abi(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, TERMINAL_NORETURN_ABI_PROFILE_OFFSET, 0)
}

fn without_terminal_noreturn_abi(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, TERMINAL_NORETURN_ABI_PROFILE_OFFSET)
}

pub(crate) fn with_qualified_abi_header(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, QUALIFIED_ABI_HEADER_PROFILE_OFFSET, 0)
}

fn without_qualified_abi_header(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, QUALIFIED_ABI_HEADER_PROFILE_OFFSET)
}

/// The Objective-C message twin of a native profile (sweep profile v117).
pub(crate) fn with_objc_messages(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, OBJC_MESSAGES_PROFILE_OFFSET, 0)
}

fn without_objc_messages(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, OBJC_MESSAGES_PROFILE_OFFSET)
}

/// The constant-literal twin of a native profile (`literals`); any other
/// profile as it is.
pub(crate) fn with_constant_literals(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CONSTANT_LITERALS_PROFILE_OFFSET, 0)
}

/// The profile a constant-literal twin was made from.
#[cfg(test)]
pub(crate) fn without_constant_literals(
    profile_: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(profile_, 0, CONSTANT_LITERALS_PROFILE_OFFSET)
}

/// The library-types twin of a native profile; any other profile as it is.
pub(crate) fn with_library_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, LIBRARY_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_library_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, LIBRARY_TYPES_PROFILE_OFFSET)
}

/// The readable-text twin of a native profile; any other profile as it is.
pub(crate) fn with_readable_text(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, READABLE_TEXT_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_readable_text(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, READABLE_TEXT_PROFILE_OFFSET)
}

/// The inferred-types twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_inferred_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, INFERRED_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_inferred_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, INFERRED_TYPES_PROFILE_OFFSET)
}

/// The readable-structure twin of a native profile; any other profile as
/// it is.
pub(crate) fn with_readable_structure(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, READABLE_STRUCTURE_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_readable_structure(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, READABLE_STRUCTURE_PROFILE_OFFSET)
}

/// The readable-declarations twin of a native profile; any other profile
/// as it is.
pub(crate) fn with_readable_declarations(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, READABLE_DECLARATIONS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_readable_declarations(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, READABLE_DECLARATIONS_PROFILE_OFFSET)
}

/// The named-types twin of a native profile; any other profile as it is.
pub(crate) fn with_named_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, NAMED_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_named_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, NAMED_TYPES_PROFILE_OFFSET)
}

/// The exact-casts twin of a native profile; any other profile as it is.
pub(crate) fn with_exact_casts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, EXACT_CASTS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_exact_casts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, EXACT_CASTS_PROFILE_OFFSET)
}

/// The struct-types twin of a native profile; any other profile as it is.
pub(crate) fn with_struct_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, STRUCT_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_struct_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, STRUCT_TYPES_PROFILE_OFFSET)
}

/// The propagated-types twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_propagated_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, PROPAGATED_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_propagated_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, PROPAGATED_TYPES_PROFILE_OFFSET)
}

/// The callee-types twin of a native profile; any other profile as it is.
pub(crate) fn with_callee_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CALLEE_TYPES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_callee_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, CALLEE_TYPES_PROFILE_OFFSET)
}

/// The array-types twin of a native profile; any other profile as it is.
pub(crate) fn with_array_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, ARRAY_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_array_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, ARRAY_TYPES_PROFILE_OFFSET)
}

/// The cast-types twin of a native profile; any other profile as it is.
pub(crate) fn with_cast_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CAST_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_cast_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, CAST_TYPES_PROFILE_OFFSET)
}

/// The names twin of a native profile; any other profile as it is.
pub(crate) fn with_names(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, NAMES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_names(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, NAMES_PROFILE_OFFSET)
}

/// The return-types twin of a native profile; any other profile as it is.
pub(crate) fn with_return_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, RETURN_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_return_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, RETURN_TYPES_PROFILE_OFFSET)
}

/// The field-types twin of a native profile; any other profile as it is.
pub(crate) fn with_field_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, FIELD_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_field_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, FIELD_TYPES_PROFILE_OFFSET)
}

/// The callee-arity twin of a native profile; any other profile as it is.
pub(crate) fn with_callee_arity(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, CALLEE_ARITY_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_callee_arity(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, CALLEE_ARITY_PROFILE_OFFSET)
}

/// The sliced-strings twin of a native profile; any other profile as it is.
pub(crate) fn with_sliced_strings(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SLICED_STRINGS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_sliced_strings(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, SLICED_STRINGS_PROFILE_OFFSET)
}

/// The merged-exits twin of a native profile; any other profile as it is.
pub(crate) fn with_merged_exits(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, MERGED_EXITS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_merged_exits(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, MERGED_EXITS_PROFILE_OFFSET)
}

/// The variable-storage twin of a native profile; any other profile as it is.
pub(crate) fn with_var_storage(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, VAR_STORAGE_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_var_storage(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, VAR_STORAGE_PROFILE_OFFSET)
}

/// The extended Go ABI and noreturn callee-arity twin of a native profile; any
/// other profile as it is.
pub(crate) fn with_extended_abi_arity(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, EXTENDED_ABI_ARITY_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_extended_abi_arity(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, EXTENDED_ABI_ARITY_PROFILE_OFFSET)
}

/// The use-types twin of a native profile; any other profile as it is.
pub(crate) fn with_use_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, USE_TYPES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_use_types(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, USE_TYPES_PROFILE_OFFSET)
}

/// The mixed Boolean-arithmetic twin of a native profile; any other
/// profile as it is.
pub(crate) fn with_mba_add(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, MBA_ADD_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_mba_add(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, MBA_ADD_PROFILE_OFFSET)
}

/// The AAPCS64 floating-point results twin of a native profile; any other
/// profile as it is.
pub(crate) fn with_aapcs64_float_results(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, AAPCS64_FLOAT_RESULTS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_aapcs64_float_results(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, AAPCS64_FLOAT_RESULTS_PROFILE_OFFSET)
}

/// The recorded-answers twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_recorded_answers(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, RECORDED_ANSWERS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_recorded_answers(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, RECORDED_ANSWERS_PROFILE_OFFSET)
}

/// The shown-arity twin of a native profile; any other profile as it is.
pub(crate) fn with_shown_arity(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SHOWN_ARITY_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_shown_arity(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, SHOWN_ARITY_PROFILE_OFFSET)
}

/// The strict shown-arity twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_strict_shown_arity(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, STRICT_SHOWN_ARITY_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_strict_shown_arity(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, STRICT_SHOWN_ARITY_PROFILE_OFFSET)
}

/// The unread-unknown-bits twin of a native profile; any other profile as
/// it is.
pub(crate) fn with_unread_unknown_bits(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, UNREAD_UNKNOWN_BITS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_unread_unknown_bits(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, UNREAD_UNKNOWN_BITS_PROFILE_OFFSET)
}

/// The callee-preserved-registers twin of a native profile; any other profile
/// as it is.
pub(crate) fn with_callee_preserved_regs(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, CALLEE_PRESERVED_REGS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_callee_preserved_regs(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, CALLEE_PRESERVED_REGS_PROFILE_OFFSET)
}

/// The callee-saved table-bases twin of a native profile; any other profile
/// as it is.
pub(crate) fn with_callee_saved_table_bases(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, CALLEE_SAVED_TABLE_BASES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_callee_saved_table_bases(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, CALLEE_SAVED_TABLE_BASES_PROFILE_OFFSET)
}

/// The strict callee proofs twin of a native profile; any other profile as
/// it is.
pub(crate) fn with_strict_callee_proofs(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, STRICT_CALLEE_PROOFS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_strict_callee_proofs(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, STRICT_CALLEE_PROOFS_PROFILE_OFFSET)
}

/// The indirect-tail-targets twin of a native profile; any other profile as
/// it is.
pub(crate) fn with_indirect_tail_targets(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, INDIRECT_TAIL_TARGETS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_indirect_tail_targets(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, INDIRECT_TAIL_TARGETS_PROFILE_OFFSET)
}

/// The static-jump-targets twin of a native profile; any other profile as
/// it is.
pub(crate) fn with_static_jump_targets(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, STATIC_JUMP_TARGETS_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_static_jump_targets(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, STATIC_JUMP_TARGETS_PROFILE_OFFSET)
}

/// The pair-results twin of a native profile; any other profile as it is.
pub(crate) fn with_pair_results(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, PAIR_RESULTS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_pair_results(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, PAIR_RESULTS_PROFILE_OFFSET)
}

/// The valid-C twin of a native profile; any other profile as it is.
pub(crate) fn with_valid_c(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, VALID_C_PROFILE_OFFSET, 0)
}

pub(crate) fn without_valid_c(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, VALID_C_PROFILE_OFFSET)
}

/// The source-structure twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_source_structure(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SOURCE_STRUCTURE_PROFILE_OFFSET, 0)
}

pub(crate) fn without_source_structure(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, SOURCE_STRUCTURE_PROFILE_OFFSET)
}

/// The source-returns twin of a native profile; any other profile as it is.
pub(crate) fn with_source_returns(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, SOURCE_RETURNS_PROFILE_OFFSET, 0)
}

pub(crate) fn without_source_returns(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, SOURCE_RETURNS_PROFILE_OFFSET)
}

/// The unoptimized-switches twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_unoptimized_switches(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, UNOPTIMIZED_SWITCHES_PROFILE_OFFSET, 0)
}

pub(crate) fn without_unoptimized_switches(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, UNOPTIMIZED_SWITCHES_PROFILE_OFFSET)
}

/// The XOR-and-carry addition twin of a native profile; any other profile
/// as it is.
pub(crate) fn with_mba_carry_add(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, MBA_CARRY_ADD_PROFILE_OFFSET, 0)
}

pub(crate) fn without_mba_carry_add(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, MBA_CARRY_ADD_PROFILE_OFFSET)
}

/// The loads-read-once twin of a native profile; any other profile as it
/// is.
pub(crate) fn with_loads_read_once(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, LOADS_READ_ONCE_PROFILE_OFFSET, 0)
}

pub(crate) fn without_loads_read_once(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, LOADS_READ_ONCE_PROFILE_OFFSET)
}

/// The Objective-C message twin of a selection for a Mach-O graph, the
/// only format whose calls the annotation reads; any other graph keeps the
/// selection, and so the bytes, of its earlier profile.
pub(crate) fn with_objc_messages_for_graph(
    selected: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if graph.format == "macho" {
        with_objc_messages(selected)
    } else {
        selected
    }
}

pub(crate) fn graph_has_terminal_call(graph: &crate::analysis::FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.successors.is_empty()
            && block.instructions.last().is_some_and(|instruction| {
                // MIPS call effects may be lifted alongside the delay
                // slot. The emitter checks the actual effect in both cases.
                matches!(
                    instruction.flow.as_str(),
                    "call" | "indirect_call" | crate::analysis::MIPS_SLOT_END
                )
            })
    })
}

fn without_precise_noreturn(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, PRECISE_NORETURN_PROFILE_OFFSET)
}

pub(crate) fn with_precise_noreturn_for_graph(
    selected: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if graph_has_terminal_call(graph) {
        with_precise_noreturn(selected)
    } else {
        selected
    }
}

/// Only the current dispatch rows choose a base at query time. All other
/// signed-add rows describe a concrete selection and replay it as saved.
fn signed_add_dispatch_base(
    requested: &'static SemanticProfile,
) -> Option<&'static SemanticProfile> {
    matches!(
        base_profile_id(requested.id),
        AARCH64_SYSTEM_DISPATCH_PROFILE
            | MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE
            | X86_PACKED_CONVERT_PROFILE
            | PE_CATCH_CONTINUATION_PROFILE
            | X86_FLOAT_VALUES_PROFILE
            | X86_CARRIED_LOAD_PROFILE
            | AARCH64_PE_GAPS_PROFILE
            | I386_ABI_PROFILE
            | X86_GUARD_DISPATCH_PROFILE
            | PE_RESOURCE_CALLS_PROFILE
            | X86_SIMD_PROFILE
            | AARCH64_BOUNDED_OPAQUE_PROFILE
            | X86_AVX512_X87_PROFILE
            | SYSTEM_FLOAT_VALUES_PROFILE
            | PE_I386_IMPORT_THUNKS_PROFILE
            | ARM32_INDIRECT_PROFILE
    )
    .then(|| with_offsets(requested, 0, AARCH64_SIGNED_ADD_PROFILE_OFFSET))
}

/// The same profile without call-site evidence.
fn without_call_site_evidence(
    requested: &'static SemanticProfile,
) -> Option<&'static SemanticProfile> {
    profile(evidence_base_id(requested.id))
}

/// Look a profile up by id.
pub fn profile(id: ProfileId) -> Option<&'static SemanticProfile> {
    if let Some(row) = twin_slot(id) {
        return Some(row);
    }
    LEGACY.iter().find(|profile| profile.id == id)
}

/// `current()`'s dispatcher without call-site evidence or readability (IR
/// schema 48, sweep profile v116).
pub(crate) fn x86_carried_load() -> &'static SemanticProfile {
    &TWINS[0][(X86_CARRIED_LOAD_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// The dispatcher of `current()` for sweep profile v114, without call-site
/// evidence or readability (IR schema 48).
pub(crate) fn pe_catch_continuation() -> &'static SemanticProfile {
    &TWINS[0][(PE_CATCH_CONTINUATION_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 73 for a PE32+ x86-64 graph that selected the plain native row, the
/// VEX extraction row or row 72 and has a continuation that only an
/// exception reaches; otherwise the profile itself, so any other function
/// keeps the bytes of its earlier profile. Row 73 lifts with IR schema 48,
/// which lifts everything the schemas of those rows do, and reports
/// floating-point results as row 72 does.
pub(crate) fn with_pe_catch_continuation(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native() || base == x86_vex_extract() || base == x86_packed_convert())
        && super::pe_catch::has_continuations(graph)
    {
        pe_catch_continuation()
    } else {
        base
    }
}

/// Whether a PE32+ x86-64 graph has a call: a call instruction, or a block
/// that leaves the function by a jump (a tail call). Only a call can find
/// a carried return register. The detached blocks of a continuation that
/// only an exception reaches count when it is rendered
/// (`pe_catch::has_continuations`): its routine is decompiled under the
/// function's profile, so a call there is shown as row 75 shows it.
pub(crate) fn graph_has_pe_x64_call(graph: &crate::analysis::FunctionGraph) -> bool {
    let has_call = |block: &crate::analysis::Block| {
        block
            .instructions
            .iter()
            .any(|record| matches!(record.flow.as_str(), "call" | "indirect_call"))
            || (block.successors.is_empty()
                && block.instructions.last().is_some_and(|record| {
                    matches!(record.flow.as_str(), "branch" | "indirect_branch")
                }))
    };
    graph.architecture == "x86_64"
        && graph.format == "pe"
        && (graph.blocks.iter().any(has_call)
            || (super::pe_catch::has_continuations(graph)
                && graph
                    .exception_cleanup
                    .iter()
                    .flat_map(|cleanup| &cleanup.blocks)
                    .any(has_call)))
}

/// `current()`'s dispatcher without call-site evidence or readability (IR
/// schema 51).
pub(crate) fn x86_avx512_x87() -> &'static SemanticProfile {
    &TWINS[0][(X86_AVX512_X87_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 88 for an x86-64 graph (any format) that selected an x86-64 native row
/// (plain native, VEX extract, rows 72 to 82 and 86) and has an EVEX AVX-512 integer
/// or basic x87 instruction IR schema 51 lifts (`graph_has_x86_avx512_or_x87`);
/// otherwise the profile itself, so any other function keeps its earlier bytes.
pub(crate) fn with_x86_avx512_x87(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native()
        || base == system_float_values()
        || base == x86_vex_extract()
        || base == x86_packed_convert()
        || base == pe_catch_continuation()
        || base == x86_float_values()
        || base == x86_carried_load()
        || base == x86_guard_dispatch()
        || base == pe_resource_calls()
        || base == x86_simd())
        && graph_has_x86_avx512_or_x87(graph)
    {
        x86_avx512_x87()
    } else {
        base
    }
}

/// `current()`'s dispatcher without call-site evidence or readability, and
/// the profile row 84 selects for PE32 i386 graphs with a direct call.
pub(crate) fn pe_i386_import_thunks() -> &'static SemanticProfile {
    &TWINS[0][(PE_I386_IMPORT_THUNKS_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 84 for a PE32 i386 graph with a direct call whose earlier selection
/// is row 79 (`i386_abi`); otherwise the profile itself, so any other
/// function keeps the bytes of its earlier profile.
pub(crate) fn with_pe_i386_import_thunks(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    let direct_call = || {
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|record| record.flow == "call")
    };
    if base == i386_abi() && graph.format == "pe" && graph.architecture == "i386" && direct_call() {
        pe_i386_import_thunks()
    } else {
        base
    }
}

/// The dispatcher of sweep profile v142 without call-site evidence or
/// readability (IR schema 62).
pub(crate) fn aarch64_bounded_opaque() -> &'static SemanticProfile {
    &TWINS[0][(AARCH64_BOUNDED_OPAQUE_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 87 for a PE or ELF AArch64 graph whose selection is a plain AArch64
/// row (native, compare-add, AES, PE gaps, or a system twin of one) and that
/// has an instruction IR schema 62 lifts or bounds (`MRS`/`MSR` on
/// `FPCR`/`FPSR`/`NZCV`, or conservative `BoundedOpaque`); otherwise the
/// selection itself, so every other function keeps its earlier bytes.
pub(crate) fn with_aarch64_bounded_opaque(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    let eligible = matches!(
        base_profile_id(base.id),
        MIPS_O32_PROFILE
            | SYSTEM_FLOAT_VALUES_PROFILE
            | AARCH64_VECTOR_COMPARE_ADD_PROFILE
            | AARCH64_AES_PROFILE
            | AARCH64_PE_GAPS_PROFILE
    ) && base.id & !(SYSTEM_PROFILE_OFFSET | 0xfff) == 0;
    if eligible
        && graph.format != "macho"
        && graph_has_aarch64_bounded_opaque(graph, base.ir_schema)
    {
        aarch64_bounded_opaque()
    } else {
        base
    }
}

/// The dispatcher of sweep profiles v138 to v141 without call-site evidence
/// or readability (IR schema 50).
pub(crate) fn x86_simd() -> &'static SemanticProfile {
    &TWINS[0][(X86_SIMD_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 86 for an x86-64 graph (any format) that selected an x86-64 native row
/// (plain native, VEX extract, or rows 72 to 82) and has an instruction IR
/// schema 50 lifts (`graph_has_x86_simd`); otherwise the profile itself, so
/// any other function keeps the bytes of its earlier profile.
pub(crate) fn with_x86_simd(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native()
        || base == system_float_values()
        || base == x86_vex_extract()
        || base == x86_packed_convert()
        || base == pe_catch_continuation()
        || base == x86_float_values()
        || base == x86_carried_load()
        || base == x86_guard_dispatch()
        || base == pe_resource_calls())
        && graph_has_x86_simd(graph)
    {
        x86_simd()
    } else {
        base
    }
}

/// The dispatcher of sweep profile v123 without call-site evidence or
/// readability (IR schema 48).
pub(crate) fn pe_resource_calls() -> &'static SemanticProfile {
    &TWINS[0][(PE_RESOURCE_CALLS_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 82 for a PE32+ x86-64 graph that selected the plain native row, the
/// VEX extraction row or one of rows 72 to 75 and 81, and calls a resource
/// loader through an import slot; otherwise the profile itself, so any
/// other function keeps the bytes of its earlier profile. Row 82 does what
/// those rows do (IR schema 48) and adds the resource notes.
pub(crate) fn with_pe_resource_calls(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native()
        || base == system_float_values()
        || base == x86_vex_extract()
        || base == x86_packed_convert()
        || base == pe_catch_continuation()
        || base == x86_float_values()
        || base == x86_carried_load()
        || base == x86_guard_dispatch())
        && super::resource_calls::graph_calls_resource_loader(graph)
    {
        pe_resource_calls()
    } else {
        base
    }
}

/// The dispatcher of sweep profile v122 without call-site evidence or
/// readability (IR schema 48).
pub(crate) fn x86_guard_dispatch() -> &'static SemanticProfile {
    &TWINS[0][(X86_GUARD_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// `current()`'s dispatcher after row 82, without call-site evidence or
/// readability (IR schema 60, floating-point return values of the System V
/// AMD64 and AAPCS64 conventions rendered).
pub(crate) fn system_float_values() -> &'static SemanticProfile {
    &TWINS[0][(SYSTEM_FLOAT_VALUES_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// `current()`'s dispatcher after row 84, without call-site evidence or
/// readability (IR schema 61, ARM32 register transfers and frame names).
pub(crate) fn arm32_indirect() -> &'static SemanticProfile {
    &TWINS[0][(ARM32_INDIRECT_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Whether `graph` is one an ARM32 lift reads: a graph of the `arm`
/// architecture with a verified code mode, of a format `ir` lifts ARM32
/// code for (ELF, raw firmware, and a Thumb Mach-O of the ARMv7 schema).
fn is_arm32_graph(graph: &crate::analysis::FunctionGraph) -> bool {
    graph.architecture == "arm"
        && graph.arm_mode.is_some()
        && (matches!(graph.format.as_str(), "elf" | "raw_firmware")
            || graph.format == "macho"
                && graph.schema_version == crate::analysis::MACHO_ARMV7_THUMB_SCHEMA
                && graph.arm_mode == Some(crate::arm32::ArmMode::Thumb))
}

/// Row 85 for an ARM32 graph whose earlier selection is the plain native
/// row; otherwise the profile itself, so any other function keeps the
/// bytes of its earlier profile (a Go ARM32 graph keeps its recovery row).
pub(crate) fn with_arm32_indirect(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base == native() && is_arm32_graph(graph) {
        arm32_indirect()
    } else {
        base
    }
}

/// Row 83 for a System V AMD64 or AAPCS64 graph whose earlier selection is
/// a plain row of its format and architecture; otherwise the profile
/// itself, so any other function keeps the bytes of its earlier profile.
/// The rows the earlier selection can be are those whose lift and passes
/// row 83's schema 60 includes. PE32+ x86-64 graphs keep their Microsoft
/// x64 selection (rows 72 to 82), and a Mach-O AArch64 graph keeps an ARC
/// or cleanup row's selection and its document.
pub(crate) fn with_system_float_values(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    let base_id = base_profile_id(base.id);
    let plain = if graph.architecture == "x86_64" {
        // Not PE: a PE32+ x86-64 graph is Microsoft x64 and rows 72 to 82
        // already render or report its floating-point values.
        graph.format != "pe" && base_id == MIPS_O32_PROFILE
    } else if crate::aarch64::is_aarch64(&graph.architecture) {
        // A Go panic-recovery function keeps row 40: its document is stored
        // only under that row (`decomp_store`), so replacing it would lose
        // the recovery document.
        matches!(
            base_id,
            MIPS_O32_PROFILE
                | AARCH64_DIT_PROFILE
                | AARCH64_VECTOR_COMPARE_ADD_PROFILE
                | AARCH64_AES_PROFILE
                | AARCH64_PE_GAPS_PROFILE
        )
    } else {
        false
    };
    if plain { system_float_values() } else { base }
}

/// Row 81 where row 75 was selected (a PE32+ x86-64 graph with a call);
/// otherwise the profile itself, so any other function keeps the bytes of
/// its earlier profile.
pub(crate) fn with_x86_guard_dispatch(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base == x86_carried_load() && graph_has_pe_x64_call(graph) {
        x86_guard_dispatch()
    } else {
        base
    }
}

/// The dispatcher of sweep profile v120 without call-site evidence or
/// readability (IR schema 49).
pub(crate) fn i386_abi() -> &'static SemanticProfile {
    &TWINS[0][(I386_ABI_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 79 for a PE i386 graph that selected the plain native row;
/// otherwise the profile itself, so any other function keeps the bytes of
/// its earlier profile. IR schema 49 lifts everything the native row's
/// schema does, and models the calls of PE i386 graphs only.
pub(crate) fn with_i386_abi(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base == native() && graph.format == "pe" && graph.architecture == "i386" {
        i386_abi()
    } else {
        base
    }
}

/// The dispatcher of sweep profile v121 without call-site evidence or
/// readability (IR schema 60).
pub(crate) fn aarch64_pe_gaps() -> &'static SemanticProfile {
    &TWINS[0][(AARCH64_PE_GAPS_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 80 for a PE or ELF AArch64 graph whose selection is the plain native
/// row, the AdvSIMD compare-add or AES row, or a system twin of one, and
/// that has an instruction IR schema 60 lifts and that selection leaves
/// opaque; otherwise the selection itself, so every other function keeps the
/// bytes of its earlier profile. Schema 60 lifts everything those rows do.
/// Mach-O graphs keep their selection.
pub(crate) fn with_aarch64_pe_gaps(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    let plain = matches!(
        base_profile_id(base.id),
        MIPS_O32_PROFILE | AARCH64_VECTOR_COMPARE_ADD_PROFILE | AARCH64_AES_PROFILE
    ) && base.id & !(SYSTEM_PROFILE_OFFSET | 0xfff) == 0;
    if plain && graph.format != "macho" && graph_has_aarch64_pe_gaps(graph, base.ir_schema) {
        aarch64_pe_gaps()
    } else {
        base
    }
}

/// The dispatcher of sweep profile v115 without call-site evidence or
/// readability (IR schema 48, floating-point arguments and return values
/// rendered).
pub(crate) fn x86_float_values() -> &'static SemanticProfile {
    &TWINS[0][(X86_FLOAT_VALUES_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 74 for a PE32+ x86-64 graph that selected the plain native row, the
/// VEX extraction row, row 72 or row 73 and that row 72's rule picks (a
/// packed conversion, or an instruction that names XMM0 to XMM3 first);
/// otherwise the profile itself, so any other function keeps the bytes of
/// its earlier profile. Row 74 renders exception continuations as row 73
/// does.
pub(crate) fn with_x86_float_values(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native()
        || base == system_float_values()
        || base == x86_vex_extract()
        || base == x86_packed_convert()
        || base == pe_catch_continuation())
        && with_x86_packed_convert(native(), graph) == x86_packed_convert()
    {
        x86_float_values()
    } else {
        base
    }
}

/// Row 75 for a PE32+ x86-64 graph that selected the plain native row, the
/// VEX extraction row or rows 72 to 74 and has a call; otherwise the
/// profile itself, so any other function keeps the bytes of its earlier
/// profile. Row 75 lifts with IR schema 48, which lifts everything the
/// schemas of those rows do, renders exception continuations as row 73
/// does and floating-point values as row 74 does.
pub(crate) fn with_x86_carried_load(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native()
        || base == system_float_values()
        || base == x86_vex_extract()
        || base == x86_packed_convert()
        || base == pe_catch_continuation()
        || base == x86_float_values())
        && graph_has_pe_x64_call(graph)
    {
        x86_carried_load()
    } else {
        base
    }
}

/// The dispatcher of `current()` before sweep profile v114, without
/// call-site evidence or readability (IR schema 48).
pub(crate) fn x86_packed_convert() -> &'static SemanticProfile {
    &TWINS[0][(X86_PACKED_CONVERT_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// Row 72 for a PE32+ x86-64 graph that selected the plain native row or
/// the VEX extraction row and has a packed conversion IR schema 48 lifts,
/// or an instruction that names XMM0 to XMM3 first (the row reports a
/// floating-point return value or call argument its text does not show);
/// otherwise the profile itself, so any other function keeps the bytes of
/// its earlier profile. Schema 48 lifts everything schema 46 does.
pub(crate) fn with_x86_packed_convert(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if (base == native() || base == x86_vex_extract())
        && (graph_has_x86_packed_convert(graph) || graph_has_x86_xmm_argument_write(graph))
    {
        x86_packed_convert()
    } else {
        base
    }
}

/// The dispatcher of `current()` before IR schema 48, without call-site
/// evidence or readability.
pub(crate) fn aarch64_system_dispatch() -> &'static SemanticProfile {
    &TWINS[0][(AARCH64_SYSTEM_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// The Mach-O dispatcher of sweep profile v96, without readability.
pub(crate) fn macho_aarch64_system_dispatch() -> &'static SemanticProfile {
    &TWINS[0][(MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// The system twin of a selected native profile when the graph has an A64
/// instruction that IR schema 47 lifts and the profile's own schema leaves
/// opaque; otherwise the profile itself, so a function without one keeps
/// the bytes of its earlier profile. Call-site evidence and readability
/// carry over.
pub(crate) fn with_aarch64_system(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if is_system_twin(base.id)
        || base_profile_id(base.id) > AARCH64_AES_DISPATCH_PROFILE
        || !graph_has_aarch64_system(graph, base.ir_schema)
    {
        return base;
    }
    with_offsets(base, SYSTEM_PROFILE_OFFSET, 0)
}

/// The legacy profile of an IR schema. An unsupported schema maps to the
/// row of the current IR schema, as `semantic_profile_for_ir` does; callers
/// reject unsupported schemas before any artifact is matched.
pub fn legacy_for_ir(ir_schema: u32) -> &'static SemanticProfile {
    let index = if supports_schema(ir_schema) && ir_schema <= IR_SCHEMA_VERSION {
        (ir_schema - LEGACY_IR_SCHEMA_VERSION) as usize
    } else {
        LEGACY_COUNT - 1
    };
    &LEGACY[index]
}

/// The dispatcher for new semantic artifacts, with call-site evidence,
/// explicit call argument uncertainty, signed AArch64 addition conditions,
/// and synthetic no-fallthrough labels.
pub fn current() -> &'static SemanticProfile {
    let frames = with_go_frames(with_input_proofs(with_go_tail_inputs(with_call_proofs(
        with_go_spills(with_go_inputs(with_argument_evidence(
            before_argument_evidence(),
        ))),
    ))));
    with_frame_bounds(with_frame_provenance(with_flat_traces(
        with_aligned_restarts(with_padded_spills(frames)),
    )))
}

pub(crate) fn with_frame_bounds(base: &'static SemanticProfile) -> &'static SemanticProfile {
    if !base.has_frame_provenance() || base.has_frame_bounds() {
        return base;
    }
    twin_slot(base.id - FRAME_PROVENANCE_ROWS + FRAME_BOUNDS_ROWS).unwrap_or(base)
}

pub(crate) fn with_frame_provenance(base: &'static SemanticProfile) -> &'static SemanticProfile {
    if !base.has_flat_traces() || base.has_frame_provenance() {
        return base;
    }
    twin_slot(base.id - FLAT_TRACE_ROWS + FRAME_PROVENANCE_ROWS).unwrap_or(base)
}

pub(crate) fn with_flat_traces(base: &'static SemanticProfile) -> &'static SemanticProfile {
    if !base.has_aligned_restarts() || base.has_flat_traces() {
        return base;
    }
    twin_slot(base.id - ALIGNED_RESTART_ROWS + FLAT_TRACE_ROWS).unwrap_or(base)
}

pub(crate) fn with_aligned_restarts(base: &'static SemanticProfile) -> &'static SemanticProfile {
    if !base.has_padded_spills() || base.has_aligned_restarts() {
        return base;
    }
    twin_slot(base.id - PADDED_SPILL_ROWS + ALIGNED_RESTART_ROWS).unwrap_or(base)
}

pub(crate) fn with_padded_spills(base: &'static SemanticProfile) -> &'static SemanticProfile {
    if !base.has_go_frames() || base.has_padded_spills() {
        return base;
    }
    twin_slot(base.id - GO_FRAME_ROWS + PADDED_SPILL_ROWS).unwrap_or(base)
}

pub(crate) fn with_go_frames(base: &'static SemanticProfile) -> &'static SemanticProfile {
    if !base.has_input_proofs() || base.has_go_frames() {
        return base;
    }
    twin_slot(base.id - INPUT_PROOF_ROWS + GO_FRAME_ROWS).unwrap_or(base)
}

pub(crate) fn with_input_proofs(base: &'static SemanticProfile) -> &'static SemanticProfile {
    if !base.has_go_tail_inputs() || base.has_input_proofs() {
        return base;
    }
    twin_slot(base.id - GO_TAIL_ROWS + INPUT_PROOF_ROWS).unwrap_or(base)
}

pub(crate) fn with_go_tail_inputs(base: &'static SemanticProfile) -> &'static SemanticProfile {
    if !base.has_call_proofs() || base.has_go_tail_inputs() {
        return base;
    }
    twin_slot(base.id - CALL_PROOF_ROWS + GO_TAIL_ROWS).unwrap_or(base)
}

pub(crate) fn with_call_proofs(base: &'static SemanticProfile) -> &'static SemanticProfile {
    if !base.has_go_spills() || base.has_call_proofs() {
        return base;
    }
    twin_slot(base.id - GO_SPILL_ROWS + CALL_PROOF_ROWS).unwrap_or(base)
}

pub(crate) fn with_go_spills(base: &'static SemanticProfile) -> &'static SemanticProfile {
    if !base.has_go_inputs() || base.has_go_spills() {
        return base;
    }
    twin_slot(base.id - GO_INPUT_ROWS + GO_SPILL_ROWS).unwrap_or(base)
}

pub(crate) fn with_go_inputs(base: &'static SemanticProfile) -> &'static SemanticProfile {
    if !base.has_argument_evidence() || base.has_go_inputs() {
        return base;
    }
    twin_slot(base.id + GO_INPUT_ROWS).unwrap_or(base)
}

pub(crate) fn with_argument_evidence(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, ARGUMENT_EVIDENCE_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_argument_evidence(
    base: &'static SemanticProfile,
) -> &'static SemanticProfile {
    with_offsets(base, 0, ARGUMENT_EVIDENCE_PROFILE_OFFSET)
}

pub(crate) fn before_argument_evidence() -> &'static SemanticProfile {
    with_strict_tables(before_strict_tables())
}

pub(crate) fn with_strict_tables(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, STRICT_TABLES_PROFILE_OFFSET, 0)
}

#[cfg(test)]
pub(crate) fn without_strict_tables(base: &'static SemanticProfile) -> &'static SemanticProfile {
    with_offsets(base, 0, STRICT_TABLES_PROFILE_OFFSET)
}

pub(crate) fn before_strict_tables() -> &'static SemanticProfile {
    with_loads_read_once(before_loads_read_once())
}

/// The dispatcher of `current()` before the loads-read-once layer: the
/// XOR-and-carry addition twin of the one before.
pub(crate) fn before_loads_read_once() -> &'static SemanticProfile {
    with_mba_carry_add(before_mba_carry_add())
}

/// The dispatcher of `current()` before the XOR-and-carry addition layer:
/// the unoptimized-switches twin of the one before.
pub(crate) fn before_mba_carry_add() -> &'static SemanticProfile {
    with_unoptimized_switches(before_unoptimized_switches())
}

/// The dispatcher of `current()` before the unoptimized-switches layer: the
/// source-returns twin of the one before.
pub(crate) fn before_unoptimized_switches() -> &'static SemanticProfile {
    with_source_returns(before_source_returns())
}

/// The dispatcher of `current()` before the source-returns layer: the
/// source-structure twin of the one before.
pub(crate) fn before_source_returns() -> &'static SemanticProfile {
    with_source_structure(before_source_structure())
}

/// The dispatcher of `current()` before the source-structure layer: the
/// valid-C twin of the one before.
pub(crate) fn before_source_structure() -> &'static SemanticProfile {
    with_valid_c(before_valid_c())
}

/// The dispatcher of `current()` before the valid-C layer: the pair-results
/// twin of the one before.
pub(crate) fn before_valid_c() -> &'static SemanticProfile {
    with_pair_results(before_pair_results())
}

/// The dispatcher of `current()` before the pair-results layer: the mixed
/// Boolean-arithmetic twin of the one before.
pub(crate) fn before_pair_results() -> &'static SemanticProfile {
    with_static_jump_targets(before_static_jump_targets())
}

/// The dispatcher of `current()` before the static-jump-targets layer: the
/// indirect-tail-targets twin of the one before.
pub(crate) fn before_static_jump_targets() -> &'static SemanticProfile {
    with_indirect_tail_targets(before_indirect_tail_targets())
}

/// The dispatcher of `current()` before the indirect-tail-targets layer:
/// the strict callee proofs twin of the one before.
pub(crate) fn before_indirect_tail_targets() -> &'static SemanticProfile {
    with_strict_callee_proofs(before_strict_callee_proofs())
}

/// The dispatcher of `current()` before the strict callee proofs layer: the
/// callee-saved table-bases twin of the one before.
pub(crate) fn before_strict_callee_proofs() -> &'static SemanticProfile {
    with_callee_saved_table_bases(before_callee_saved_table_bases())
}

/// The dispatcher of `current()` before the callee-saved table-bases layer:
/// the callee-preserved-registers twin of the one before.
pub(crate) fn before_callee_saved_table_bases() -> &'static SemanticProfile {
    with_callee_preserved_regs(before_callee_preserved_regs())
}

/// The dispatcher of `current()` before the callee-preserved-registers layer:
/// the unread-unknown-bits twin of the one before.
pub(crate) fn before_callee_preserved_regs() -> &'static SemanticProfile {
    with_unread_unknown_bits(before_unread_unknown_bits())
}

/// The dispatcher of `current()` before the unread-unknown-bits layer: the
/// strict shown-arity twin of the one before.
pub(crate) fn before_unread_unknown_bits() -> &'static SemanticProfile {
    with_strict_shown_arity(before_strict_shown_arity())
}

/// The dispatcher of `current()` before the strict shown-arity layer: the
/// shown-arity twin of the one before.
pub(crate) fn before_strict_shown_arity() -> &'static SemanticProfile {
    with_shown_arity(before_shown_arity())
}

/// The dispatcher of `current()` before the shown-arity layer: the
/// recorded-answers twin of the one before.
pub(crate) fn before_shown_arity() -> &'static SemanticProfile {
    with_recorded_answers(before_recorded_answers())
}

/// The dispatcher of `current()` before the recorded-answers layer: the
/// AAPCS64 floating-point results twin of the one before.
pub(crate) fn before_recorded_answers() -> &'static SemanticProfile {
    with_aapcs64_float_results(before_aapcs64_float_results())
}

/// The dispatcher of `current()` before the AAPCS64 floating-point results
/// layer: the mixed Boolean-arithmetic twin of the one before.
pub(crate) fn before_aapcs64_float_results() -> &'static SemanticProfile {
    with_mba_add(before_mba_add())
}

/// The dispatcher of `current()` before the mixed Boolean-arithmetic
/// layer: the use-types twin of the one before.
pub(crate) fn before_mba_add() -> &'static SemanticProfile {
    with_use_types(before_use_types())
}

/// The dispatcher of `current()` before the use-types layer: the extended
/// Go ABI and noreturn callee-arity twin of the one before.
pub(crate) fn before_use_types() -> &'static SemanticProfile {
    with_extended_abi_arity(before_extended_abi_arity())
}

/// The tests of the use-types layer compare it with the text below it as
/// the layers the layer was written over print it: return types, without
/// the later layers, whose own rules (frame structures, data symbol
/// names, storage comments) would already change that text.
#[cfg(test)]
pub(crate) fn before_use_types_alone() -> &'static SemanticProfile {
    without_extended_abi_arity(without_var_storage(without_merged_exits(
        without_sliced_strings(without_callee_arity(
            without_field_types(before_use_types()),
        )),
    )))
}

/// The use-types and mixed Boolean-arithmetic layers over
/// [`before_use_types_alone`]: the text those layers' own tests read.
#[cfg(test)]
pub(crate) fn current_alone() -> &'static SemanticProfile {
    with_mba_add(with_use_types(before_use_types_alone()))
}

/// The dispatcher of `current()` before the extended Go ABI and noreturn
/// callee-arity layer: the variable-storage twin of the one before.
pub(crate) fn before_extended_abi_arity() -> &'static SemanticProfile {
    with_var_storage(before_var_storage())
}

/// The dispatcher of `current()` before the variable-storage layer: the
/// merged-exits twin of the one before.
pub(crate) fn before_var_storage() -> &'static SemanticProfile {
    with_merged_exits(before_merged_exits())
}

/// The dispatcher of `current()` before the merged-exits layer: the
/// sliced-strings twin of the one before.
pub(crate) fn before_merged_exits() -> &'static SemanticProfile {
    with_sliced_strings(before_sliced_strings())
}

/// The dispatcher of `current()` before the sliced-strings layer: the
/// callee-arity twin of the one before.
pub(crate) fn before_sliced_strings() -> &'static SemanticProfile {
    with_callee_arity(before_callee_arity())
}

/// The dispatcher of `current()` before the callee-arity layer: the
/// field-types twin of the one before.
pub(crate) fn before_callee_arity() -> &'static SemanticProfile {
    with_field_types(before_field_types())
}

/// The dispatcher of `current()` before the field-types layer: the
/// return-types twin of the one before.
pub(crate) fn before_field_types() -> &'static SemanticProfile {
    with_return_types(before_return_types())
}

/// The dispatcher of `current()` before the return-types layer: the names
/// twin of the one before.
pub(crate) fn before_return_types() -> &'static SemanticProfile {
    with_names(before_names())
}

/// The dispatcher of `current()` before the names layer: the cast-types
/// twin of the one before.
pub(crate) fn before_names() -> &'static SemanticProfile {
    with_cast_types(before_cast_types())
}

/// The dispatcher of `current()` before the cast-types layer: the
/// array-types twin of the one before.
pub(crate) fn before_cast_types() -> &'static SemanticProfile {
    with_array_types(before_array_types())
}

/// The dispatcher of `current()` before the array-types layer: the
/// callee-types twin of the one before, the first id above 32 bits.
pub(crate) fn before_array_types() -> &'static SemanticProfile {
    with_callee_types(before_callee_types())
}

/// The dispatcher of `current()` before the callee-types layer: the
/// propagated-types twin of the one before. The last id of the former
/// `u32` scheme.
pub(crate) fn before_callee_types() -> &'static SemanticProfile {
    with_propagated_types(before_propagated_types())
}

/// The dispatcher of `current()` before the propagated-types layer: the
/// struct-types twin of the one before.
pub(crate) fn before_propagated_types() -> &'static SemanticProfile {
    with_struct_types(before_struct_types())
}

/// The dispatcher of `current()` before the struct-types layer: the
/// exact-casts twin of the one before.
pub(crate) fn before_struct_types() -> &'static SemanticProfile {
    with_exact_casts(before_exact_casts())
}

/// The dispatcher of `current()` before the exact-casts layer: the
/// named-types twin of the one before.
pub(crate) fn before_exact_casts() -> &'static SemanticProfile {
    with_named_types(before_named_types())
}

/// The dispatcher of `current()` before the named-types layer: the
/// readable-declarations twin of the one before.
pub(crate) fn before_named_types() -> &'static SemanticProfile {
    with_readable_declarations(before_readable_declarations())
}

/// The dispatcher of `current()` before the readable-declarations layer:
/// the readable-structure twin of the one before.
pub(crate) fn before_readable_declarations() -> &'static SemanticProfile {
    with_readable_structure(before_readable_structure())
}

/// The dispatcher of `current()` before the readable-structure layer: the
/// inferred-types twin of the one before.
pub(crate) fn before_readable_structure() -> &'static SemanticProfile {
    with_inferred_types(before_inferred_types())
}

/// The dispatcher of `current()` before types inferred from use: the
/// readable-text twin of the one before.
pub(crate) fn before_inferred_types() -> &'static SemanticProfile {
    with_readable_text(before_readable_text())
}

/// The dispatcher of `current()` before the readable-text layer: the
/// library-types twin of the one before.
pub(crate) fn before_readable_text() -> &'static SemanticProfile {
    with_library_types(before_library_types())
}

/// The dispatcher of `current()` before library types: the constant-literal
/// twin of the one before.
pub(crate) fn before_library_types() -> &'static SemanticProfile {
    with_constant_literals(before_constant_literals())
}

/// The dispatcher of `current()` before constant literals: the Objective-C
/// message twin of the one before.
pub fn before_constant_literals() -> &'static SemanticProfile {
    with_objc_messages(before_objc_messages())
}

/// The dispatcher of `current()` before Objective-C message annotations.
pub(crate) fn before_objc_messages() -> &'static SemanticProfile {
    with_qualified_abi_header(with_terminal_noreturn_abi(with_objc_arc_contracts(
        with_precise_noreturn(with_aarch64_signed_add(with_explicit_call_arguments(
            with_readable(with_call_site_evidence(arm32_indirect())),
        ))),
    )))
}

/// The dispatcher new artifacts were generated under before the
/// readability layer: the call-site-evidence twin of `X86_VEX_EXTRACT`.
pub fn before_readable() -> &'static SemanticProfile {
    with_call_site_evidence(x86_vex_extract())
}

pub(crate) fn x86_vex_extract() -> &'static SemanticProfile {
    &X86_VEX_EXTRACT
}

pub(crate) fn with_x86_vex_extract(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if base == native() && graph_has_x86_vex_extract(graph) {
        x86_vex_extract()
    } else {
        base
    }
}

/// The requested sweep profile chooses the inherited IR44 branches or
/// one of two verified IR36 call contracts. Its key stores IR44.
pub(crate) fn macho_darwin_stack_check_dispatch() -> &'static SemanticProfile {
    &NATIVE[(MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn macho_darwin_stack_check_x12_dispatch() -> &'static SemanticProfile {
    &NATIVE[(MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn aarch64_aes_dispatch() -> &'static SemanticProfile {
    &NATIVE[(AARCH64_AES_DISPATCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

fn with_aarch64_aes(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if let Some(variant) = aarch64_aes_variant(base)
        && graph_has_aarch64_aes(graph)
    {
        return variant;
    }
    base
}

fn aarch64_aes_variant(base: &'static SemanticProfile) -> Option<&'static SemanticProfile> {
    let id = match base.id {
        AARCH64_VECTOR_COMPARE_ADD_PROFILE => AARCH64_AES_PROFILE,
        MACHO_VECTOR_COMPARE_ADD_PROFILE => MACHO_AARCH64_AES_PROFILE,
        _ => return None,
    };
    profile(id)
}

/// Reuse the established AES eligibility rules without switching other previews
/// to newer profiles. The graph is already bounded by the preview instruction limit.
pub(crate) fn with_preview_aarch64_aes(
    prior: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
    callees: &dyn super::calls::CalleeSource,
) -> &'static SemanticProfile {
    if prior == native() && graph_has_aarch64_aes(graph) {
        let base = for_graph_with_callees(macho_darwin_stack_check_x12_dispatch(), graph, callees);
        if let Some(variant) = aarch64_aes_variant(base) {
            return variant;
        }
    }
    prior
}

pub(crate) fn macho_vector_compare_add() -> &'static SemanticProfile {
    &NATIVE[(MACHO_VECTOR_COMPARE_ADD_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn aarch64_vector_compare_add() -> &'static SemanticProfile {
    &NATIVE[(AARCH64_VECTOR_COMPARE_ADD_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn r5900_conditional_move() -> &'static SemanticProfile {
    &NATIVE[(R5900_CONDITIONAL_MOVE_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn r5900_float_memory() -> &'static SemanticProfile {
    &NATIVE[(R5900_FLOAT_MEMORY_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn r5900_quadword_memory() -> &'static SemanticProfile {
    &NATIVE[(R5900_QUADWORD_MEMORY_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn spu_local_store() -> &'static SemanticProfile {
    &NATIVE[(SPU_LOCAL_STORE_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn ppu_condition() -> &'static SemanticProfile {
    &NATIVE[(PPU_CONDITION_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn pre_ppu_condition() -> &'static SemanticProfile {
    &NATIVE[(MIPS_HI_LO_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

/// The native pipeline without detached recovery documents.
pub fn native() -> &'static SemanticProfile {
    &NATIVE[(MIPS_O32_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn go_recovery() -> &'static SemanticProfile {
    &NATIVE[(GO_PANIC_RECOVERY_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn aarch64_dit() -> &'static SemanticProfile {
    &NATIVE[(AARCH64_DIT_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

#[cfg(test)]
pub(crate) fn macho_cleanup() -> &'static SemanticProfile {
    &NATIVE[(MACHO_CLEANUP_BRANCH_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn macho_cleanup_branch_dit() -> &'static SemanticProfile {
    &NATIVE[(MACHO_CLEANUP_BRANCH_DIT_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) fn macho_arc() -> &'static SemanticProfile {
    &NATIVE[(MACHO_ARC_CLEANUP_DIT_PROFILE - NATIVE_HIR_PROFILE) as usize]
}

pub(crate) const fn has_objc_arc_register_profile(id: ProfileId) -> bool {
    matches!(
        base_profile_id(id),
        MACHO_ARC_PROFILE
            | MACHO_ARC_DIT_PROFILE
            | MACHO_ARC_CLEANUP_PROFILE
            | MACHO_ARC_CLEANUP_DIT_PROFILE
            | MACHO_ARC_DARWIN_STACK_CHECK_PROFILE
            | MACHO_ARC_DARWIN_STACK_CHECK_X12_PROFILE
    )
}

/// The four ARC profiles retain the ordinary graph's DIT and cleanup behavior.
pub(crate) fn arc_variant(profile: &'static SemanticProfile) -> Option<&'static SemanticProfile> {
    let id = match profile.id {
        MIPS_O32_PROFILE => MACHO_ARC_PROFILE,
        AARCH64_DIT_PROFILE => MACHO_ARC_DIT_PROFILE,
        MACHO_CLEANUP_BRANCH_PROFILE => MACHO_ARC_CLEANUP_PROFILE,
        MACHO_CLEANUP_BRANCH_DIT_PROFILE => MACHO_ARC_CLEANUP_DIT_PROFILE,
        _ => return None,
    };
    Some(&NATIVE[(id - NATIVE_HIR_PROFILE) as usize])
}

pub(crate) const fn has_darwin_stack_check(id: ProfileId) -> bool {
    matches!(
        base_profile_id(id),
        MACHO_DARWIN_STACK_CHECK_PROFILE | MACHO_ARC_DARWIN_STACK_CHECK_PROFILE
    ) || keeps_darwin_stack_check_x12(id)
}

pub(crate) const fn keeps_darwin_stack_check_x12(id: ProfileId) -> bool {
    matches!(
        base_profile_id(id),
        MACHO_DARWIN_STACK_CHECK_X12_PROFILE | MACHO_ARC_DARWIN_STACK_CHECK_X12_PROFILE
    )
}

pub(crate) const fn uses_darwin_stack_check_sources(id: ProfileId) -> bool {
    has_darwin_stack_check(id)
        || matches!(
            base_profile_id(id),
            MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE
                | MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE
                | AARCH64_AES_DISPATCH_PROFILE
                | X86_VEX_EXTRACT_PROFILE
                | AARCH64_SYSTEM_DISPATCH_PROFILE
                | MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE
                | X86_PACKED_CONVERT_PROFILE
                | PE_CATCH_CONTINUATION_PROFILE
                | X86_FLOAT_VALUES_PROFILE
                | X86_CARRIED_LOAD_PROFILE
                | AARCH64_PE_GAPS_PROFILE
                | I386_ABI_PROFILE
                | X86_GUARD_DISPATCH_PROFILE
                | PE_RESOURCE_CALLS_PROFILE
                | X86_SIMD_PROFILE
                | AARCH64_BOUNDED_OPAQUE_PROFILE
                | X86_AVX512_X87_PROFILE
                | SYSTEM_FLOAT_VALUES_PROFILE
                | PE_I386_IMPORT_THUNKS_PROFILE
                | ARM32_INDIRECT_PROFILE
        )
}

pub(crate) fn darwin_stack_check_variant(
    requested: &'static SemanticProfile,
    base: &'static SemanticProfile,
) -> Option<&'static SemanticProfile> {
    let id = match (base_profile_id(requested.id), base_profile_id(base.id)) {
        (MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE, MIPS_O32_PROFILE) => {
            MACHO_DARWIN_STACK_CHECK_PROFILE
        }
        (MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE, MACHO_ARC_PROFILE) => {
            MACHO_ARC_DARWIN_STACK_CHECK_PROFILE
        }
        (
            MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE
            | AARCH64_AES_DISPATCH_PROFILE
            | AARCH64_SYSTEM_DISPATCH_PROFILE
            | MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE
            | X86_PACKED_CONVERT_PROFILE
            | PE_CATCH_CONTINUATION_PROFILE
            | X86_FLOAT_VALUES_PROFILE
            | X86_CARRIED_LOAD_PROFILE
            | AARCH64_PE_GAPS_PROFILE
            | I386_ABI_PROFILE
            | X86_GUARD_DISPATCH_PROFILE
            | PE_RESOURCE_CALLS_PROFILE
            | X86_SIMD_PROFILE
            | AARCH64_BOUNDED_OPAQUE_PROFILE
            | X86_AVX512_X87_PROFILE
            | PE_I386_IMPORT_THUNKS_PROFILE
            | X86_VEX_EXTRACT_PROFILE,
            MIPS_O32_PROFILE,
        ) => MACHO_DARWIN_STACK_CHECK_X12_PROFILE,
        (
            MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE
            | AARCH64_AES_DISPATCH_PROFILE
            | AARCH64_SYSTEM_DISPATCH_PROFILE
            | MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE
            | X86_PACKED_CONVERT_PROFILE
            | PE_CATCH_CONTINUATION_PROFILE
            | X86_FLOAT_VALUES_PROFILE
            | X86_CARRIED_LOAD_PROFILE
            | AARCH64_PE_GAPS_PROFILE
            | I386_ABI_PROFILE
            | X86_GUARD_DISPATCH_PROFILE
            | PE_RESOURCE_CALLS_PROFILE
            | X86_SIMD_PROFILE
            | AARCH64_BOUNDED_OPAQUE_PROFILE
            | X86_AVX512_X87_PROFILE
            | PE_I386_IMPORT_THUNKS_PROFILE
            | X86_VEX_EXTRACT_PROFILE,
            MACHO_ARC_PROFILE,
        ) => MACHO_ARC_DARWIN_STACK_CHECK_X12_PROFILE,
        _ => return None,
    };
    let variant = profile(id)?;
    let variant = if requested.has_call_site_evidence() || base.has_call_site_evidence() {
        with_call_site_evidence(variant)
    } else {
        variant
    };
    Some(if requested.is_readable() || base.is_readable() {
        with_readable(variant)
    } else {
        variant
    })
}

pub(crate) fn has_darwin_stack_check_candidates(graph: &crate::analysis::FunctionGraph) -> bool {
    super::darwin_stack_check::candidates(graph)
        .next()
        .is_some()
}

pub(crate) fn has_macho_callee_candidates(graph: &crate::analysis::FunctionGraph) -> bool {
    has_macho_arc_call_candidates(graph) || has_darwin_stack_check_candidates(graph)
}

fn with_darwin_stack_check(
    requested: &'static SemanticProfile,
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
    callees: &dyn super::calls::CalleeSource,
) -> &'static SemanticProfile {
    if let Some(variant) = darwin_stack_check_variant(requested, base)
        && super::darwin_stack_check::candidates(graph)
            .any(|(_, slot)| callees.darwin_stack_check_slot(slot))
    {
        variant
    } else {
        base
    }
}

pub(crate) fn for_graph_with_callees(
    requested: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
    callees: &dyn super::calls::CalleeSource,
) -> &'static SemanticProfile {
    // Every lazy layer but the Objective-C messages one is a twin of what
    // the profile below it selects: peel them all at once and put them back,
    // instead of one recursive step per layer.
    let layers = requested.id & PLAIN_LAYER_OFFSETS;
    let below = with_offsets(requested, 0, layers);
    if below.id != requested.id {
        return restore_layers(
            for_graph_with_callees(below, graph, callees),
            requested,
            layers,
        );
    }
    if requested.renders_objc_messages() {
        let base = for_graph_with_callees(without_objc_messages(requested), graph, callees);
        return with_objc_messages_for_graph(base, graph);
    }
    if requested.has_qualified_abi_header() {
        return with_qualified_abi_header(for_graph_with_callees(
            without_qualified_abi_header(requested),
            graph,
            callees,
        ));
    }
    if requested.has_terminal_noreturn_abi() {
        return with_terminal_noreturn_abi(for_graph_with_callees(
            without_terminal_noreturn_abi(requested),
            graph,
            callees,
        ));
    }
    if requested.has_objc_arc_contracts() {
        return with_objc_arc_contracts(for_graph_with_callees(
            without_objc_arc_contracts(requested),
            graph,
            callees,
        ));
    }
    if requested.has_precise_noreturn() {
        let base = for_graph_with_callees(without_precise_noreturn(requested), graph, callees);
        return with_precise_noreturn_for_graph(base, graph);
    }
    if requested.has_aarch64_signed_add() {
        return signed_add_dispatch_base(requested).map_or(requested, |prior| {
            with_aarch64_signed_add_for_graph(for_graph_with_callees(prior, graph, callees), graph)
        });
    }
    if requested.has_explicit_call_arguments() {
        return with_explicit_call_arguments(for_graph_with_callees(
            without_explicit_call_arguments(requested),
            graph,
            callees,
        ));
    }
    if requested.is_readable() {
        return with_readable(for_graph_with_callees(
            without_readable(requested),
            graph,
            callees,
        ));
    }
    if requested.has_call_site_evidence() {
        if let Some(base) = without_call_site_evidence(requested) {
            return with_call_site_evidence(for_graph_with_callees(base, graph, callees));
        }
        return requested;
    }
    if requested == arm32_indirect() {
        let base = for_graph_with_callees(pe_i386_import_thunks(), graph, callees);
        return with_arm32_indirect(base, graph);
    }
    if requested == pe_i386_import_thunks() {
        let base = for_graph_with_callees(x86_avx512_x87(), graph, callees);
        return with_pe_i386_import_thunks(base, graph);
    }
    if requested == x86_avx512_x87() {
        let base = for_graph_with_callees(aarch64_bounded_opaque(), graph, callees);
        return with_x86_avx512_x87(base, graph);
    }
    if requested == aarch64_bounded_opaque() {
        let base = for_graph_with_callees(x86_simd(), graph, callees);
        return with_aarch64_bounded_opaque(base, graph);
    }
    if requested == x86_simd() {
        let base = for_graph_with_callees(system_float_values(), graph, callees);
        return with_x86_simd(base, graph);
    }
    if requested == system_float_values() {
        let base = for_graph_with_callees(pe_resource_calls(), graph, callees);
        return with_system_float_values(base, graph);
    }
    if requested == pe_resource_calls() {
        let base = for_graph_with_callees(x86_guard_dispatch(), graph, callees);
        return with_pe_resource_calls(base, graph);
    }
    if requested == x86_guard_dispatch() {
        let base = for_graph_with_callees(i386_abi(), graph, callees);
        return with_x86_guard_dispatch(base, graph);
    }
    if requested == i386_abi() {
        let base = for_graph_with_callees(aarch64_pe_gaps(), graph, callees);
        return with_i386_abi(base, graph);
    }
    if requested == aarch64_pe_gaps() {
        let base = for_graph_with_callees(x86_carried_load(), graph, callees);
        return with_aarch64_pe_gaps(base, graph);
    }
    if requested == x86_carried_load() {
        let base = for_graph_with_callees(x86_float_values(), graph, callees);
        return with_x86_carried_load(base, graph);
    }
    if requested == x86_float_values() {
        let base = for_graph_with_callees(pe_catch_continuation(), graph, callees);
        return with_x86_float_values(base, graph);
    }
    if requested == pe_catch_continuation() {
        let base = for_graph_with_callees(x86_packed_convert(), graph, callees);
        return with_pe_catch_continuation(base, graph);
    }
    if requested == x86_packed_convert() {
        let base = for_graph_with_callees(aarch64_system_dispatch(), graph, callees);
        return with_x86_packed_convert(base, graph);
    }
    if requested == aarch64_system_dispatch() {
        let base = for_graph_with_callees(x86_vex_extract(), graph, callees);
        return with_aarch64_system(base, graph);
    }
    if requested == macho_aarch64_system_dispatch() {
        let base = for_graph_with_callees(macho_darwin_stack_check_x12_dispatch(), graph, callees);
        return with_aarch64_system(base, graph);
    }
    if requested == x86_vex_extract() {
        let base = for_graph_with_callees(aarch64_aes_dispatch(), graph, callees);
        return with_x86_vex_extract(base, graph);
    }
    if requested == aarch64_aes_dispatch() {
        let base = for_graph_with_callees(macho_darwin_stack_check_x12_dispatch(), graph, callees);
        return with_aarch64_aes(base, graph);
    }
    if matches!(
        requested.id,
        MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE | MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE
    ) {
        let base = for_graph_with_callees(macho_vector_compare_add(), graph, callees);
        return with_darwin_stack_check(requested, base, graph, callees);
    }
    let base = if requested.id == MACHO_ARC_CLEANUP_DIT_PROFILE {
        for_graph(pre_ppu_condition(), graph)
    } else {
        for_graph(requested, graph)
    };
    if matches!(
        requested.id,
        R5900_QUADWORD_MEMORY_PROFILE
            | MACHO_ARC_CLEANUP_DIT_PROFILE
            | AARCH64_VECTOR_COMPARE_ADD_PROFILE
            | MACHO_VECTOR_COMPARE_ADD_PROFILE
    ) {
        return with_macho_arc(base, graph, callees);
    }
    base
}

pub(crate) fn with_macho_arc(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
    callees: &dyn super::calls::CalleeSource,
) -> &'static SemanticProfile {
    if has_macho_arc_call_candidates(graph)
        && let Some(variant) = arc_variant(base)
        && graph
            .call_targets
            .iter()
            .any(|&target| callees.objc_arc_register(target).is_some())
    {
        variant
    } else {
        base
    }
}

pub(crate) fn has_macho_arc_call_candidates(graph: &crate::analysis::FunctionGraph) -> bool {
    graph.format == "macho" && graph.architecture == "aarch64" && !graph.call_targets.is_empty()
}

pub(crate) const fn has_macho_cleanup_profile(id: ProfileId) -> bool {
    macho_cleanup_schema(id).is_some()
}

pub(crate) const fn macho_cleanup_schema(id: ProfileId) -> Option<u32> {
    match base_profile_id(id) {
        MACHO_CLEANUP_PROFILE | MACHO_CLEANUP_DIT_PROFILE => Some(1),
        MACHO_CLEANUP_MEMORY_PROFILE | MACHO_CLEANUP_MEMORY_DIT_PROFILE => Some(2),
        MACHO_CLEANUP_BRANCH_PROFILE
        | MACHO_CLEANUP_BRANCH_DIT_PROFILE
        | MACHO_ARC_CLEANUP_PROFILE
        | MACHO_ARC_CLEANUP_DIT_PROFILE => Some(3),
        _ => None,
    }
}

pub(crate) fn ordinary_for_macho_cleanup(id: ProfileId) -> Option<&'static SemanticProfile> {
    let ordinary = match base_profile_id(id) {
        MACHO_CLEANUP_PROFILE | MACHO_CLEANUP_MEMORY_PROFILE | MACHO_CLEANUP_BRANCH_PROFILE => {
            Some(native())
        }
        MACHO_CLEANUP_DIT_PROFILE
        | MACHO_CLEANUP_MEMORY_DIT_PROFILE
        | MACHO_CLEANUP_BRANCH_DIT_PROFILE => Some(aarch64_dit()),
        MACHO_ARC_CLEANUP_PROFILE => profile(MACHO_ARC_PROFILE),
        MACHO_ARC_CLEANUP_DIT_PROFILE => profile(MACHO_ARC_DIT_PROFILE),
        _ => None,
    }?;
    Some(if id & AARCH64_SIGNED_ADD_PROFILE_OFFSET != 0 {
        with_offsets(
            ordinary,
            id & (AARCH64_SIGNED_ADD_PROFILE_OFFSET | SYSTEM_PROFILE_OFFSET),
            0,
        )
    } else {
        ordinary
    })
}

/// The profile whose pipeline gave the ordinary IR, SSA and HIR documents of
/// a Go panic recovery or Mach-O cleanup artifact: its ordinary row
/// (`native()` for Go recovery, [`ordinary_for_macho_cleanup`] for a cleanup
/// row) with every twin offset of `profile`, so a derived document is built
/// again under every layer it was written with. Any other profile as it is.
pub(crate) fn ordinary_with_layers(profile_: &'static SemanticProfile) -> &'static SemanticProfile {
    let ordinary = if base_profile_id(profile_.id) == GO_PANIC_RECOVERY_PROFILE {
        native()
    } else {
        match ordinary_for_macho_cleanup(profile_.id) {
            Some(ordinary) => ordinary,
            None => return profile_,
        }
    };
    restore_layers(ordinary, profile_, profile_.id & TWIN_OFFSETS)
}

pub(crate) fn graph_has_macho_cleanup(graph: &crate::analysis::FunctionGraph) -> bool {
    graph.architecture == "aarch64"
        && graph.format == "macho"
        && graph.status == crate::analysis::AnalysisStatus::Partial
        && graph.exception_cleanup.as_ref().is_some_and(|cleanup| {
            let evidence = &cleanup.evidence;
            evidence.lsda_address.is_some()
                && evidence.lsda_file_offset.is_some()
                && evidence.pe_scope_table.is_none()
                && evidence.go_recovery.is_none()
                && evidence
                    .call_sites
                    .iter()
                    .any(|row| row.action.is_none() && row.landing_pad.is_some())
        })
}

pub(crate) const fn has_go_recovery_profile(id: ProfileId) -> bool {
    matches!(
        base_profile_id(id),
        GO_PANIC_RECOVERY_PROFILE | AARCH64_DIT_PROFILE
    )
}

pub(crate) fn graph_has_go_recovery(graph: &crate::analysis::FunctionGraph) -> bool {
    graph
        .exception_cleanup
        .as_ref()
        .is_some_and(|cleanup| cleanup.evidence.go_recovery.is_some())
}

/// Use the new profile only for graphs whose original bytes include both a
/// flag-setting ADD immediate and a signed NZCV consumer. The rewrite still
/// requires the HIR def-use chain to connect the pair.
pub(crate) fn with_aarch64_signed_add_for_graph(
    base: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    if !crate::aarch64::is_aarch64(&graph.architecture) {
        return base;
    }
    let mut add = false;
    let mut condition = false;
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        if record.size != 4
            || !record.address.is_multiple_of(4)
            || record.flow == "invalid"
            || record.bytes.byte_len() != 4
            || !matches!(
                record.bytes.as_str().as_bytes()[7],
                b'1' | b'4' | b'a' | b'A' | b'e' | b'E'
            )
        {
            continue;
        }
        let mut bytes = [0; 4];
        if decode_hex_into(&record.bytes, &mut bytes) != Some(4) {
            continue;
        }
        let word = u32::from_le_bytes(bytes);
        add |= word & 0x7f80_0000 == 0x3100_0000;
        condition |= if word & 0xff00_0010 == 0x5400_0000 {
            matches!(word & 15, 10..=13) // B.cond
        } else {
            (word & 0x3fe0_0800 == 0x1a80_0000 // CSEL family
                || word & 0xff20_0c00 == 0x1e20_0c00) // FCSEL
                && matches!((word >> 12) & 15, 10..=13)
        };
        if add && condition {
            return with_aarch64_signed_add(base);
        }
    }
    base
}

pub(crate) fn for_graph(
    requested: &'static SemanticProfile,
    graph: &crate::analysis::FunctionGraph,
) -> &'static SemanticProfile {
    // Every lazy layer but the Objective-C messages one is a twin of what
    // the profile below it selects: peel them all at once and put them back,
    // instead of one recursive step per layer.
    let layers = requested.id & PLAIN_LAYER_OFFSETS;
    let below = with_offsets(requested, 0, layers);
    if below.id != requested.id {
        return restore_layers(for_graph(below, graph), requested, layers);
    }
    if requested.renders_objc_messages() {
        let base = for_graph(without_objc_messages(requested), graph);
        return with_objc_messages_for_graph(base, graph);
    }
    if requested.has_qualified_abi_header() {
        return with_qualified_abi_header(for_graph(
            without_qualified_abi_header(requested),
            graph,
        ));
    }
    if requested.has_terminal_noreturn_abi() {
        return with_terminal_noreturn_abi(for_graph(
            without_terminal_noreturn_abi(requested),
            graph,
        ));
    }
    if requested.has_objc_arc_contracts() {
        return with_objc_arc_contracts(for_graph(without_objc_arc_contracts(requested), graph));
    }
    if requested.has_precise_noreturn() {
        let base = for_graph(without_precise_noreturn(requested), graph);
        return with_precise_noreturn_for_graph(base, graph);
    }
    if requested.has_aarch64_signed_add() {
        return signed_add_dispatch_base(requested).map_or(requested, |prior| {
            with_aarch64_signed_add_for_graph(for_graph(prior, graph), graph)
        });
    }
    if requested.has_explicit_call_arguments() {
        return with_explicit_call_arguments(for_graph(
            without_explicit_call_arguments(requested),
            graph,
        ));
    }
    if requested.is_readable() {
        return with_readable(for_graph(without_readable(requested), graph));
    }
    if requested.has_call_site_evidence() {
        if let Some(base) = without_call_site_evidence(requested) {
            return with_call_site_evidence(for_graph(base, graph));
        }
        return requested;
    }
    match requested.id {
        ARM32_INDIRECT_PROFILE => {
            let base = for_graph(pe_i386_import_thunks(), graph);
            with_arm32_indirect(base, graph)
        }
        PE_I386_IMPORT_THUNKS_PROFILE => {
            let base = for_graph(x86_avx512_x87(), graph);
            with_pe_i386_import_thunks(base, graph)
        }
        X86_AVX512_X87_PROFILE => {
            let base = for_graph(aarch64_bounded_opaque(), graph);
            with_x86_avx512_x87(base, graph)
        }
        AARCH64_BOUNDED_OPAQUE_PROFILE => {
            let base = for_graph(x86_simd(), graph);
            with_aarch64_bounded_opaque(base, graph)
        }
        X86_SIMD_PROFILE => {
            let base = for_graph(system_float_values(), graph);
            with_x86_simd(base, graph)
        }
        SYSTEM_FLOAT_VALUES_PROFILE => {
            let base = for_graph(pe_resource_calls(), graph);
            with_system_float_values(base, graph)
        }
        PE_RESOURCE_CALLS_PROFILE => {
            let base = for_graph(x86_guard_dispatch(), graph);
            with_pe_resource_calls(base, graph)
        }
        X86_GUARD_DISPATCH_PROFILE => {
            let base = for_graph(i386_abi(), graph);
            with_x86_guard_dispatch(base, graph)
        }
        I386_ABI_PROFILE => {
            let base = for_graph(aarch64_pe_gaps(), graph);
            with_i386_abi(base, graph)
        }
        AARCH64_PE_GAPS_PROFILE => {
            let base = for_graph(x86_carried_load(), graph);
            with_aarch64_pe_gaps(base, graph)
        }
        X86_CARRIED_LOAD_PROFILE => {
            let base = for_graph(x86_float_values(), graph);
            with_x86_carried_load(base, graph)
        }
        X86_FLOAT_VALUES_PROFILE => {
            let base = for_graph(pe_catch_continuation(), graph);
            with_x86_float_values(base, graph)
        }
        PE_CATCH_CONTINUATION_PROFILE => {
            let base = for_graph(x86_packed_convert(), graph);
            with_pe_catch_continuation(base, graph)
        }
        X86_PACKED_CONVERT_PROFILE => {
            let base = for_graph(aarch64_system_dispatch(), graph);
            with_x86_packed_convert(base, graph)
        }
        AARCH64_SYSTEM_DISPATCH_PROFILE => {
            let base = for_graph(x86_vex_extract(), graph);
            with_aarch64_system(base, graph)
        }
        MACHO_AARCH64_SYSTEM_DISPATCH_PROFILE => {
            let base = for_graph(macho_darwin_stack_check_x12_dispatch(), graph);
            with_aarch64_system(base, graph)
        }
        X86_VEX_EXTRACT_PROFILE => {
            let base = for_graph(aarch64_aes_dispatch(), graph);
            with_x86_vex_extract(base, graph)
        }
        AARCH64_AES_DISPATCH_PROFILE => {
            let base = for_graph(macho_darwin_stack_check_x12_dispatch(), graph);
            with_aarch64_aes(base, graph)
        }
        MACHO_DARWIN_STACK_CHECK_DISPATCH_PROFILE
        | MACHO_DARWIN_STACK_CHECK_X12_DISPATCH_PROFILE => {
            for_graph(macho_vector_compare_add(), graph)
        }
        MACHO_VECTOR_COMPARE_ADD_PROFILE => {
            let prior = for_graph(aarch64_vector_compare_add(), graph);
            // Call-bearing Mach-O graphs keep their ARC-aware profile
            // selection, even when this reader has no callee witness.
            if prior == native()
                && graph.format == "macho"
                && graph.call_targets.is_empty()
                && graph.exception_cleanup.is_none()
                && graph_has_aarch64_vector_compare_add(graph)
                && graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.instructions)
                    .all(|instruction| {
                        !matches!(instruction.flow.as_str(), "call" | "indirect_call")
                    })
            {
                return requested;
            }
            prior
        }
        AARCH64_VECTOR_COMPARE_ADD_PROFILE => {
            let prior = for_graph(r5900_quadword_memory(), graph);
            if prior == native()
                && graph.format == "elf"
                && graph_has_aarch64_vector_compare_add(graph)
            {
                return requested;
            }
            prior
        }
        R5900_CONDITIONAL_MOVE_PROFILE
        | R5900_FLOAT_MEMORY_PROFILE
        | R5900_QUADWORD_MEMORY_PROFILE
            if graph.architecture == crate::mips::R5900_ARCHITECTURE =>
        {
            requested
        }
        R5900_CONDITIONAL_MOVE_PROFILE
        | R5900_FLOAT_MEMORY_PROFILE
        | R5900_QUADWORD_MEMORY_PROFILE => for_graph(spu_local_store(), graph),
        SPU_LOCAL_STORE_PROFILE if graph.architecture == "cell_spu" => requested,
        SPU_LOCAL_STORE_PROFILE => for_graph(ppu_condition(), graph),
        PPU_CONDITION_PROFILE if graph.architecture == "cell_ppu" => requested,
        PPU_CONDITION_PROFILE => for_graph(pre_ppu_condition(), graph),
        MIPS_HI_LO_PROFILE if graph_has_mips_hi_lo(graph) => requested,
        MIPS_HI_LO_PROFILE => for_graph(macho_cleanup_branch_dit(), graph),
        MACHO_CLEANUP_DIT_PROFILE
        | MACHO_CLEANUP_MEMORY_DIT_PROFILE
        | MACHO_CLEANUP_BRANCH_DIT_PROFILE => {
            if !graph_has_macho_cleanup(graph) {
                return for_graph(aarch64_dit(), graph);
            }
            if graph_has_modeled_dit(graph) {
                return requested;
            }
            // Each cleanup schema ships a pair of adjacent profile IDs.
            &NATIVE[(requested.id - 1 - NATIVE_HIR_PROFILE) as usize]
        }
        AARCH64_DIT_PROFILE if graph_has_modeled_dit(graph) => requested,
        AARCH64_DIT_PROFILE | GO_PANIC_RECOVERY_PROFILE if graph_has_go_recovery(graph) => {
            go_recovery()
        }
        AARCH64_DIT_PROFILE | GO_PANIC_RECOVERY_PROFILE => native(),
        _ => requested,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomp_store::SEMANTIC_PROFILE;

    /// The lazy offsets of the former `u32` id: every bit from 0x200000 to
    /// 0x80000000.
    const U32_LAZY_OFFSETS: ProfileId = 0xffe0_0000;

    /// The id `before_callee_types()` served with row 82 (the former `u32`
    /// ceiling) and now with row 86. Saved pins, sweep keys and cache names
    /// carry the row 82 id; widening the id must not move it.
    const CURRENT_U32_ID: ProfileId = 0xffff_b052;
    const SIMD_U32_ID: ProfileId = 0xffff_b056;
    const AARCH64_BOUNDED_U32_ID: ProfileId = 0xffff_b057;
    const X86_AVX512_X87_U32_ID: ProfileId = 0xffff_b058;
    const ARM32_INDIRECT_U32_ID: ProfileId = 0xffff_b055;

    #[test]
    fn every_u32_id_keeps_its_profile_and_its_persisted_digits() {
        assert_eq!(LAZY_OFFSETS & 0xffff_ffff, U32_LAZY_OFFSETS);
        assert_eq!(before_callee_types().id, ARM32_INDIRECT_U32_ID);
        assert_eq!(
            profile(X86_AVX512_X87_U32_ID).map(|p| p.id),
            Some(X86_AVX512_X87_U32_ID)
        );
        assert_eq!(
            profile(AARCH64_BOUNDED_U32_ID).map(|p| p.id),
            Some(AARCH64_BOUNDED_U32_ID)
        );
        assert_eq!(
            base_profile_id(before_callee_types().id),
            ARM32_INDIRECT_PROFILE
        );
        assert_eq!(profile(SIMD_U32_ID).map(|p| p.id), Some(SIMD_U32_ID));
        assert_eq!(profile(CURRENT_U32_ID).map(|p| p.id), Some(CURRENT_U32_ID));
        let mut ids: Vec<ProfileId> = LEGACY.iter().map(|row| row.id).collect();
        let lazy_bits: Vec<ProfileId> = (21..32).map(|bit| 1 << bit).collect();
        let current_lazy = before_callee_types().id & LAZY_OFFSETS;
        for base in 0..=0xfff {
            for flags in 0..TWIN_COMBINATIONS as ProfileId {
                let table = base + (flags << 12);
                if twin_slot(table).is_none() {
                    continue;
                }
                ids.push(table);
                ids.push(table | U32_LAZY_OFFSETS);
                ids.push(table | current_lazy);
                ids.extend(lazy_bits.iter().map(|bit| table | bit));
            }
        }
        assert!(ids.len() > 100_000, "{}", ids.len());
        for id in ids {
            let narrow = u32::try_from(id).expect("every former id fits in 32 bits");
            let profile_ = profile(id).unwrap_or_else(|| panic!("{id:#x}"));
            assert_eq!(profile_.id, id);
            // The manifest, the sweep key, its digest and the cache name
            // write the id as decimal digits: the same for both widths.
            assert_eq!(
                serde_json::to_string(&id).unwrap(),
                serde_json::to_string(&narrow).unwrap()
            );
            assert_eq!(
                serde_json::from_str::<ProfileId>(&narrow.to_string()).unwrap(),
                id
            );
            assert_eq!(format!("{id}"), format!("{narrow}"));
            // Stripping the twin offsets reads only the low 32 bits.
            let base = base_profile_id(id);
            assert!(base <= 0xfff, "{id:#x}");
            assert_eq!(profile(base).map(|row| row.id), Some(base));
            // No id of the former scheme has a layer above 32 bits.
            assert_eq!(profile_.id & !0xffff_ffff, 0);
        }
    }

    #[test]
    fn a_layer_above_32_bits_is_a_twin_like_the_layers_below() {
        // The callee-types layer is the first above the former `u32` id.
        let current = before_callee_types();
        let probe = with_callee_types(current);
        assert_eq!(probe, before_array_types());
        assert_eq!(
            super::before_use_types(),
            with_extended_abi_arity(with_var_storage(with_merged_exits(with_sliced_strings(
                with_callee_arity(with_field_types(with_return_types(with_names(
                    with_cast_types(with_array_types(probe))
                ))))
            ))))
        );
        assert_eq!(
            before_strict_tables(),
            with_loads_read_once(with_mba_carry_add(before_mba_carry_add()))
        );
        assert_eq!(probe.id, current.id | CALLEE_TYPES_PROFILE_OFFSET);
        assert!(probe.id > ProfileId::from(u32::MAX));
        // The layer adds its pass and nothing else.
        assert_eq!(
            (
                probe.ir_schema,
                probe.ssa_schema,
                probe.decompilation_schema
            ),
            (
                current.ir_schema,
                current.ssa_schema,
                current.decompilation_schema
            )
        );
        assert_eq!(probe.passes, current.passes.union(PassSet::CALLEE_TYPES));
        assert!(probe.has_callee_types() && !current.has_callee_types());
        assert_eq!(profile(probe.id), Some(probe));
        assert_eq!(base_profile_id(probe.id), base_profile_id(current.id));
        assert_eq!(
            evidence_base_id(probe.id),
            evidence_base_id(current.id) | CALLEE_TYPES_PROFILE_OFFSET
        );
        assert_eq!(without_callee_types(probe), current);
        // It composes with every other twin offset of the row.
        assert_eq!(
            without_propagated_types(probe).id,
            without_propagated_types(current).id | CALLEE_TYPES_PROFILE_OFFSET
        );
        // Its id is written and read back as plain digits.
        let text = serde_json::to_string(&probe.id).unwrap();
        assert_eq!(text, (current.id + (1 << 32)).to_string());
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(probe));
        // A layer without a base row is not a profile.
        assert_eq!(profile(1 << 63), None);
        assert_eq!(profile(1 << 32), None);
        assert_eq!(profile(1 << 33), None);
        assert_eq!(profile(1 << 34), None);
        assert_eq!(profile(1 << 35), None);
        assert_eq!(profile(1 << 36), None);
        assert_eq!(profile(1 << 46), None);
        assert_eq!(profile(1 << 47), None);
        assert_eq!(profile(1 << 48), None);
        assert_eq!(profile(1 << 49), None);
        assert_eq!(profile(1 << 50), None);
        assert_eq!(profile(1 << 51), None);
        assert_eq!(profile(1 << 37), None);
        assert_eq!(profile(1 << 38), None);
        assert_eq!(profile(1 << 52), None);
        assert_eq!(profile(1 << 53), None);
        assert_eq!(profile(1 << 54), None);
        assert_eq!(profile(1 << 55), None);
        assert_eq!(profile(1 << 56), None);
        assert_eq!(profile(1 << 57), None);
        assert_eq!(profile(1 << 58), None);
        assert_eq!(profile(1 << 59), None);
        assert_eq!(profile(1 << 60), None);
        assert_eq!(profile(1 << 61), None);
        assert_eq!(profile(1 << 39), None);
        assert_eq!(profile(1 << 40), None);
        assert_eq!(profile(1 << 41), None);
        assert_eq!(profile(1 << 42), None);
        assert_eq!(profile(1 << 43), None);
        assert_eq!(profile(1 << 44), None);
        assert_eq!(profile(1 << 45), None);
    }

    #[test]
    fn the_names_layer_is_bit_35_over_cast_types() {
        let before = before_names();
        let now = with_names(before);
        assert_eq!(now, before_return_types());
        assert_eq!(
            before_use_types(),
            with_extended_abi_arity(with_var_storage(with_merged_exits(with_sliced_strings(
                with_callee_arity(with_field_types(with_return_types(now)))
            ))))
        );
        assert_eq!(now.id, before.id | NAMES_PROFILE_OFFSET);
        assert_eq!(before.id, 0x7_ffff_b055);
        assert_eq!(now.id, 0xf_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::NAMES));
        assert!(now.has_names() && !before.has_names());
        assert!(now.has_cast_types() && now.has_array_types() && now.has_callee_types());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_names(now), before);
        // It composes with the layers below it, and leaves their ids.
        assert_eq!(
            without_cast_types(now).id,
            before_cast_types().id | NAMES_PROFILE_OFFSET
        );
        assert!(without_cast_types(now).has_names());
        assert!(!without_cast_types(now).has_cast_types());
        assert_eq!(
            without_array_types(now).id,
            before_array_types().id | CAST_TYPES_PROFILE_OFFSET | NAMES_PROFILE_OFFSET
        );
        assert!(without_array_types(now).has_names());
        assert!(!without_array_types(now).has_array_types());
        assert_eq!(with_array_types(before_array_types()).id, 0x3_ffff_b055);
        // The names twin over array types alone keeps its id.
        let names_over_arrays = with_names(before_cast_types());
        assert_eq!(names_over_arrays.id, 0xb_ffff_b055);
        assert_eq!(profile(0xb_ffff_b055), Some(names_over_arrays));
        assert!(names_over_arrays.has_names() && !names_over_arrays.has_cast_types());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(text, "68719456341");
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_return_types_layer_is_bit_36_over_names() {
        let before = before_return_types();
        let now = with_return_types(before);
        assert_eq!(now, before_field_types());
        assert_eq!(
            before_use_types(),
            with_extended_abi_arity(with_var_storage(with_merged_exits(with_sliced_strings(
                with_callee_arity(with_field_types(now))
            ))))
        );
        assert_eq!(now.id, before.id | RETURN_TYPES_PROFILE_OFFSET);
        assert_eq!(before.id, 0xf_ffff_b055);
        assert_eq!(now.id, 0x1f_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::RETURN_TYPES));
        assert!(now.has_return_types() && !before.has_return_types());
        assert!(now.has_names() && now.has_cast_types() && now.has_array_types());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_return_types(now), before);
        // It composes with the layers below it, and leaves their ids.
        assert_eq!(
            without_names(now).id,
            before_names().id | RETURN_TYPES_PROFILE_OFFSET
        );
        assert!(without_names(now).has_return_types());
        assert!(!without_names(now).has_names());
        // The return-types twin over array types alone keeps its id.
        let returns_over_arrays = with_return_types(before_cast_types());
        assert_eq!(returns_over_arrays.id, 0x13_ffff_b055);
        assert_eq!(profile(0x13_ffff_b055), Some(returns_over_arrays));
        assert!(!returns_over_arrays.has_names() && !returns_over_arrays.has_cast_types());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(text, "137438933077");
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_field_types_layer_is_bit_46_over_return_types() {
        let before = before_field_types();
        let now = with_field_types(before);
        assert_eq!(now, before_callee_arity());
        assert_eq!(
            before_use_types(),
            with_extended_abi_arity(with_var_storage(with_merged_exits(with_sliced_strings(
                with_callee_arity(now)
            ))))
        );
        assert_eq!(now.id, before.id | FIELD_TYPES_PROFILE_OFFSET);
        assert_eq!(before.id, 0x1f_ffff_b055);
        assert_eq!(now.id, 0x401f_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::FIELD_TYPES));
        assert!(now.has_field_types() && !before.has_field_types());
        assert!(now.has_return_types() && now.has_struct_types() && now.has_array_types());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_field_types(now), before);
        // It composes with the layers below it, and leaves their ids.
        assert_eq!(
            without_return_types(now).id,
            before_return_types().id | FIELD_TYPES_PROFILE_OFFSET
        );
        assert!(without_return_types(now).has_field_types());
        assert!(!without_return_types(now).has_return_types());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(text, "70506183110741");
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_callee_arity_layer_is_bit_47_over_field_types() {
        let before = before_callee_arity();
        let now = with_callee_arity(before);
        assert_eq!(now, before_sliced_strings());
        assert_eq!(
            before_use_types(),
            with_extended_abi_arity(with_var_storage(with_merged_exits(with_sliced_strings(
                now
            ))))
        );
        assert_eq!(now.id, before.id | CALLEE_ARITY_PROFILE_OFFSET);
        assert_eq!(before.id, 0x401f_ffff_b055);
        assert_eq!(now.id, 0xc01f_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::CALLEE_ARITY));
        assert!(now.has_callee_arity() && !before.has_callee_arity());
        assert!(now.has_field_types() && now.has_return_types());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_callee_arity(now), before);
        assert_eq!(
            without_field_types(now).id,
            before_field_types().id | CALLEE_ARITY_PROFILE_OFFSET
        );
        assert!(without_field_types(now).has_callee_arity());
        assert!(!without_field_types(now).has_field_types());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_sliced_strings_layer_is_bit_48_over_callee_arity() {
        let before = before_sliced_strings();
        let now = with_sliced_strings(before);
        assert_eq!(now, before_merged_exits());
        assert_eq!(
            before_use_types(),
            with_extended_abi_arity(with_var_storage(with_merged_exits(now)))
        );
        assert_eq!(now.id, before.id | SLICED_STRINGS_PROFILE_OFFSET);
        assert_eq!(before.id, 0xc01f_ffff_b055);
        assert_eq!(now.id, 0x1_c01f_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::SLICED_STRINGS));
        assert!(now.has_sliced_strings() && !before.has_sliced_strings());
        assert!(now.has_callee_arity() && now.has_field_types());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_sliced_strings(now), before);
        assert_eq!(
            without_callee_arity(now).id,
            before_callee_arity().id | SLICED_STRINGS_PROFILE_OFFSET
        );
        assert!(without_callee_arity(now).has_sliced_strings());
        assert!(!without_callee_arity(now).has_callee_arity());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_merged_exits_layer_is_bit_49_over_sliced_strings() {
        let before = before_merged_exits();
        let now = with_merged_exits(before);
        assert_eq!(now, before_var_storage());
        assert_eq!(
            before_use_types(),
            with_extended_abi_arity(with_var_storage(now))
        );
        assert_eq!(now.id, before.id | MERGED_EXITS_PROFILE_OFFSET);
        assert_eq!(before.id, 0x1_c01f_ffff_b055);
        assert_eq!(now.id, 0x3_c01f_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::MERGED_EXITS));
        assert!(now.has_merged_exits() && !before.has_merged_exits());
        assert!(now.has_sliced_strings() && now.has_callee_arity());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_merged_exits(now), before);
        assert_eq!(
            without_sliced_strings(now).id,
            before_sliced_strings().id | MERGED_EXITS_PROFILE_OFFSET
        );
        assert!(without_sliced_strings(now).has_merged_exits());
        assert!(!without_sliced_strings(now).has_sliced_strings());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_var_storage_layer_is_bit_50_over_merged_exits() {
        let before = before_var_storage();
        let now = with_var_storage(before);
        assert_eq!(now, before_extended_abi_arity());
        assert_eq!(before_use_types(), with_extended_abi_arity(now));
        assert_eq!(now.id, before.id | VAR_STORAGE_PROFILE_OFFSET);
        assert_eq!(before.id, 0x3_c01f_ffff_b055);
        assert_eq!(now.id, 0x7_c01f_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::VAR_STORAGE));
        assert!(now.has_var_storage() && !before.has_var_storage());
        assert!(now.has_merged_exits() && now.has_sliced_strings());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_var_storage(now), before);
        assert_eq!(
            without_merged_exits(now).id,
            before_merged_exits().id | VAR_STORAGE_PROFILE_OFFSET
        );
        assert!(without_merged_exits(now).has_var_storage());
        assert!(!without_merged_exits(now).has_merged_exits());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_use_types_and_mba_add_layers_are_bits_37_and_38() {
        let before = before_use_types();
        let middle = with_use_types(before);
        let now = with_mba_add(middle);
        assert_eq!(middle, before_mba_add());
        assert_eq!(now, before_aapcs64_float_results());
        assert_eq!(middle.id, before.id | USE_TYPES_PROFILE_OFFSET);
        assert_eq!(now.id, middle.id | MBA_ADD_PROFILE_OFFSET);
        assert_eq!(middle.passes, before.passes.union(PassSet::USE_TYPES));
        assert_eq!(now.passes, middle.passes.union(PassSet::MBA_ADD));
        assert!(middle.has_use_types() && !middle.has_mba_add());
        assert!(now.has_use_types() && now.has_mba_add());
        assert!(!before.has_use_types() && !before.scales_typed_pointer_steps());
        assert!(middle.scales_typed_pointer_steps());
        assert_eq!(without_mba_add(now), middle);
        assert_eq!(without_use_types(middle), before);
        // Each layer is a twin of every row, whatever the row selects.
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(base_profile_id(now.id), base_profile_id(before.id));
    }

    #[test]
    fn the_aapcs64_float_results_layer_is_bit_52_over_mba_add() {
        let before = before_aapcs64_float_results();
        let now = before_recorded_answers();
        assert_eq!(now, with_aapcs64_float_results(before));
        assert_eq!(now.id, before.id | AAPCS64_FLOAT_RESULTS_PROFILE_OFFSET);
        assert_eq!(
            now.passes,
            before.passes.union(PassSet::AAPCS64_FLOAT_RESULTS)
        );
        assert!(now.has_mba_add() && now.has_aapcs64_float_results());
        assert!(before.has_mba_add() && !before.has_aapcs64_float_results());
        assert_eq!(without_aapcs64_float_results(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(base_profile_id(now.id), base_profile_id(before.id));
    }

    #[test]
    fn the_recorded_answers_layer_is_bit_53_over_aapcs64_float_results() {
        let before = before_recorded_answers();
        let now = before_shown_arity();
        assert_eq!(now, with_recorded_answers(before));
        assert_eq!(now.id, before.id | RECORDED_ANSWERS_PROFILE_OFFSET);
        assert_eq!(now.passes, before.passes.union(PassSet::RECORDED_ANSWERS));
        assert!(now.has_aapcs64_float_results() && now.has_recorded_answers());
        assert!(before.has_aapcs64_float_results() && !before.has_recorded_answers());
        assert_eq!(without_recorded_answers(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(base_profile_id(now.id), base_profile_id(before.id));
    }

    #[test]
    fn the_shown_arity_layer_is_bit_54_over_recorded_answers() {
        let before = before_shown_arity();
        let now = before_strict_shown_arity();
        assert_eq!(now, with_shown_arity(before));
        assert_eq!(now.id, before.id | SHOWN_ARITY_PROFILE_OFFSET);
        assert_eq!(now.passes, before.passes.union(PassSet::SHOWN_ARITY));
        assert!(now.has_recorded_answers() && now.has_shown_arity());
        assert!(before.has_recorded_answers() && !before.has_shown_arity());
        assert_eq!(without_shown_arity(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(base_profile_id(now.id), base_profile_id(before.id));
    }

    #[test]
    fn the_static_jump_targets_layer_is_bit_61_over_indirect_tail_targets() {
        let before = before_static_jump_targets();
        let now = before_pair_results();
        assert_eq!(now, with_static_jump_targets(before));
        assert_eq!(now.id, before.id | STATIC_JUMP_TARGETS_PROFILE_OFFSET);
        assert_eq!(
            now.passes,
            before.passes.union(PassSet::STATIC_JUMP_TARGETS)
        );
        assert!(now.has_indirect_tail_targets() && now.has_static_jump_targets());
        assert!(before.has_indirect_tail_targets() && !before.has_static_jump_targets());
        assert_eq!(without_static_jump_targets(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(base_profile_id(now.id), base_profile_id(before.id));
    }

    #[test]
    fn the_indirect_tail_targets_layer_is_bit_60_over_strict_callee_proofs() {
        let before = before_indirect_tail_targets();
        let now = before_static_jump_targets();
        assert_eq!(now, with_indirect_tail_targets(before));
        assert_eq!(now.id, before.id | INDIRECT_TAIL_TARGETS_PROFILE_OFFSET);
        assert_eq!(
            now.passes,
            before.passes.union(PassSet::INDIRECT_TAIL_TARGETS)
        );
        assert!(now.has_strict_callee_proofs() && now.has_indirect_tail_targets());
        assert!(before.has_strict_callee_proofs() && !before.has_indirect_tail_targets());
        assert_eq!(without_indirect_tail_targets(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(base_profile_id(now.id), base_profile_id(before.id));
    }

    #[test]
    fn the_strict_callee_proofs_layer_is_bit_59_over_callee_saved_table_bases() {
        let before = before_strict_callee_proofs();
        let now = before_indirect_tail_targets();
        assert_eq!(now, with_strict_callee_proofs(before));
        assert_eq!(now.id, before.id | STRICT_CALLEE_PROOFS_PROFILE_OFFSET);
        assert_eq!(
            now.passes,
            before.passes.union(PassSet::STRICT_CALLEE_PROOFS)
        );
        assert!(now.has_callee_saved_table_bases() && now.has_strict_callee_proofs());
        assert!(before.has_callee_saved_table_bases() && !before.has_strict_callee_proofs());
        assert_eq!(without_strict_callee_proofs(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(base_profile_id(now.id), base_profile_id(before.id));
    }

    #[test]
    fn the_callee_saved_table_bases_layer_is_bit_58_over_callee_preserved_regs() {
        let before = before_callee_saved_table_bases();
        let now = before_strict_callee_proofs();
        assert_eq!(now, with_callee_saved_table_bases(before));
        assert_eq!(now.id, before.id | CALLEE_SAVED_TABLE_BASES_PROFILE_OFFSET);
        assert_eq!(
            now.passes,
            before.passes.union(PassSet::CALLEE_SAVED_TABLE_BASES)
        );
        assert!(now.has_callee_preserved_regs() && now.has_callee_saved_table_bases());
        assert!(before.has_callee_preserved_regs() && !before.has_callee_saved_table_bases());
        assert_eq!(without_callee_saved_table_bases(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(base_profile_id(now.id), base_profile_id(before.id));
    }

    #[test]
    fn the_callee_preserved_regs_layer_is_bit_57_over_unread_unknown_bits() {
        let before = before_callee_preserved_regs();
        let now = before_callee_saved_table_bases();
        assert_eq!(now, with_callee_preserved_regs(before));
        assert_eq!(now.id, before.id | CALLEE_PRESERVED_REGS_PROFILE_OFFSET);
        assert_eq!(
            now.passes,
            before.passes.union(PassSet::CALLEE_PRESERVED_REGS)
        );
        assert!(now.has_unread_unknown_bits() && now.has_callee_preserved_regs());
        assert!(before.has_unread_unknown_bits() && !before.has_callee_preserved_regs());
        assert_eq!(without_callee_preserved_regs(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(base_profile_id(now.id), base_profile_id(before.id));
    }

    #[test]
    fn the_unread_unknown_bits_layer_is_bit_56_over_strict_shown_arity() {
        let before = before_unread_unknown_bits();
        let now = before_callee_preserved_regs();
        assert_eq!(now, with_unread_unknown_bits(before));
        assert_eq!(now.id, before.id | UNREAD_UNKNOWN_BITS_PROFILE_OFFSET);
        assert_eq!(
            now.passes,
            before.passes.union(PassSet::UNREAD_UNKNOWN_BITS)
        );
        assert!(now.has_strict_shown_arity() && now.has_unread_unknown_bits());
        assert!(before.has_strict_shown_arity() && !before.has_unread_unknown_bits());
        assert_eq!(without_unread_unknown_bits(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(base_profile_id(now.id), base_profile_id(before.id));
    }

    #[test]
    fn the_strict_shown_arity_layer_is_bit_55_over_shown_arity() {
        let before = before_strict_shown_arity();
        let now = before_unread_unknown_bits();
        assert_eq!(now, with_strict_shown_arity(before));
        assert_eq!(now.id, before.id | STRICT_SHOWN_ARITY_PROFILE_OFFSET);
        assert_eq!(now.passes, before.passes.union(PassSet::STRICT_SHOWN_ARITY));
        assert!(now.has_shown_arity() && now.has_strict_shown_arity());
        assert!(before.has_shown_arity() && !before.has_strict_shown_arity());
        assert_eq!(without_strict_shown_arity(now), before);
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(base_profile_id(now.id), base_profile_id(before.id));
    }

    #[test]
    fn the_extended_abi_arity_layer_is_bit_51_over_var_storage() {
        let before = before_extended_abi_arity();
        let now = with_extended_abi_arity(before);
        assert_eq!(now, before_use_types());
        assert_eq!(now.id, before.id | EXTENDED_ABI_ARITY_PROFILE_OFFSET);
        assert_eq!(before.id, 0x7_c01f_ffff_b055);
        assert_eq!(now.id, 0xf_c01f_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::EXTENDED_ABI_ARITY));
        assert!(now.has_extended_abi_arity() && !before.has_extended_abi_arity());
        assert!(now.has_var_storage() && now.has_callee_arity());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_extended_abi_arity(now), before);
        assert_eq!(
            without_var_storage(now).id,
            before_var_storage().id | EXTENDED_ABI_ARITY_PROFILE_OFFSET
        );
        assert!(without_var_storage(now).has_extended_abi_arity());
        assert!(!without_var_storage(now).has_var_storage());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_array_types_layer_is_bit_33_over_callee_types() {
        let before = before_array_types();
        let now = with_array_types(before);
        assert_eq!(now, before_cast_types());
        assert_eq!(now.id, before.id | ARRAY_TYPES_PROFILE_OFFSET);
        assert_eq!(now.id, 0x3_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::ARRAY_TYPES));
        assert!(now.has_array_types() && !before.has_array_types());
        assert!(now.has_callee_types());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_array_types(now), before);
        // It composes with the callee-types layer below it.
        assert_eq!(
            without_callee_types(now).id,
            before_callee_types().id | ARRAY_TYPES_PROFILE_OFFSET
        );
        assert!(!without_callee_types(now).has_callee_types());
        assert!(without_callee_types(now).has_array_types());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn the_cast_types_layer_is_bit_34_over_array_types() {
        let before = before_cast_types();
        let now = with_cast_types(before);
        assert_eq!(now, before_names());
        assert_eq!(
            before_use_types(),
            with_extended_abi_arity(with_var_storage(with_merged_exits(with_sliced_strings(
                with_callee_arity(with_field_types(with_return_types(with_names(now))))
            ))))
        );
        assert_eq!(now.id, before.id | CAST_TYPES_PROFILE_OFFSET);
        assert_eq!(now.id, 0x7_ffff_b055);
        assert_eq!(now.passes, before.passes.union(PassSet::CAST_TYPES));
        assert!(now.has_cast_types() && !before.has_cast_types());
        assert!(now.has_array_types() && now.has_callee_types());
        assert_eq!(profile(now.id), Some(now));
        assert_eq!(without_cast_types(now), before);
        // The ids below it keep their numbers and their passes.
        assert_eq!(before.id, 0x3_ffff_b055);
        assert!(!before_array_types().has_cast_types());
        // It composes with the array-types layer below it.
        assert_eq!(
            without_array_types(now).id,
            before_array_types().id | CAST_TYPES_PROFILE_OFFSET
        );
        assert!(!without_array_types(now).has_array_types());
        assert!(without_array_types(now).has_cast_types());
        let text = serde_json::to_string(&now.id).unwrap();
        assert_eq!(profile(serde_json::from_str(&text).unwrap()), Some(now));
    }

    #[test]
    fn legacy_rows_wrap_the_one_to_one_map_unchanged() {
        // The numbers below are the published v18..v45 pairs: IR schema 7 is
        // semantic profile 10 and every later schema adds one.
        let mut seen = 0;
        for ir_schema in 0..=IR_SCHEMA_VERSION + 4 {
            // Schema 33 is lifted by the native profile only.
            if !supports_schema(ir_schema) || ir_schema > IR_SCHEMA_VERSION {
                continue;
            }
            seen += 1;
            let row = legacy_for_ir(ir_schema);
            assert_eq!(row.ir_schema, ir_schema);
            assert_eq!(row.id, u64::from(ir_schema) + 3);
            assert_eq!(row.id, semantic_profile_for_ir(ir_schema));
            assert_eq!(row.ssa_schema, 8);
            assert_eq!(row.decompilation_schema, 10);
            assert!(row.is_legacy());
            assert_eq!(row.proto_db, None);
            assert_eq!(profile(row.id), Some(row));
        }
        assert_eq!(seen, LEGACY_COUNT);
        assert_eq!(seen, 26);
        // The legacy profile of the current IR schema is still 35; it is
        // no longer the profile new artifacts are generated under.
        assert_eq!(legacy_for_ir(IR_SCHEMA_VERSION).id, SEMANTIC_PROFILE);
        assert_eq!(legacy_for_ir(IR_SCHEMA_VERSION).id, 35);
        assert_eq!(legacy_for_ir(IR_SCHEMA_VERSION).ir_schema, 32);
    }

    #[test]
    fn native_profiles_share_the_ir_schema() {
        let native = native();
        assert_eq!(native.id, MIPS_O32_PROFILE);
        assert_eq!(native.ir_schema, 36);
        let historical = profile(NATIVE_HIR_PROFILE).expect("historical native profile");
        assert_eq!(historical.ir_schema, 33);
        assert_eq!(historical.ssa_schema, 9);
        assert_eq!(historical.decompilation_schema, 11);
        assert!(supports_schema(33));
        assert!(supports_schema(34));
        assert_eq!(legacy_for_ir(33).ir_schema, 32);
        assert_eq!(native.ssa_schema, 9);
        assert_eq!(native.decompilation_schema, 11);
        assert!(!native.is_legacy());
        assert!(native.passes.contains(PassSet::PRUNED_SSA));
        assert!(native.passes.contains(PassSet::SIMPLIFY));
        assert!(native.passes.contains(PassSet::CONDITIONS));
        assert!(native.passes.contains(PassSet::CALLS));
        assert!(native.passes.contains(PassSet::EMIT));
        let pac_lr = profile(AARCH64_PAC_LR_PROFILE).expect("historical PAC-LR profile");
        assert_eq!(pac_lr.ir_schema, 34);
        assert_eq!(profile(MIPS_I_PROFILE).unwrap().ir_schema, 35);
        assert_eq!(profile(MIPS_O32_PROFILE), Some(native));
        assert_eq!(profile(9), None);
        assert_eq!(
            base_profile_id(before_readable().id),
            X86_VEX_EXTRACT_PROFILE
        );
        assert_eq!(base_profile_id(current().id), ARM32_INDIRECT_PROFILE);
        assert!(current().is_readable() && current().has_call_site_evidence());
        assert_eq!(profile(74), Some(x86_float_values()));
        let arc = arc_variant(native).unwrap();
        let old_stack_arc = darwin_stack_check_variant(macho_darwin_stack_check_dispatch(), arc)
            .expect("historical ARC stack-check variant");
        let new_stack_arc = darwin_stack_check_variant(before_readable(), arc)
            .expect("current ARC stack-check variant");
        assert_eq!(old_stack_arc.id, 61);
        assert_eq!(new_stack_arc, with_call_site_evidence(profile(64).unwrap()));
        assert_eq!(old_stack_arc.ir_schema, new_stack_arc.ir_schema);
        assert!(has_objc_arc_register_profile(new_stack_arc.id));
        assert!(!keeps_darwin_stack_check_x12(old_stack_arc.id));
        assert!(keeps_darwin_stack_check_x12(new_stack_arc.id));
        assert_eq!(profile(58), Some(aarch64_vector_compare_add()));
        assert_eq!(profile(57), Some(macho_arc()));
        assert_eq!(macho_arc().ir_schema, 37);
        assert_eq!(profile(53), Some(r5900_quadword_memory()));
        assert_eq!(r5900_quadword_memory().ir_schema, 43);
        assert_eq!(ppu_condition().id, PPU_CONDITION_PROFILE);
        assert_eq!(ppu_condition().ir_schema, 39);
        assert_eq!(pre_ppu_condition().id, MIPS_HI_LO_PROFILE);
        assert_eq!(profile(AARCH64_DIT_PROFILE), Some(aarch64_dit()));
        assert_eq!(
            profile(MACHO_CLEANUP_BRANCH_DIT_PROFILE),
            Some(macho_cleanup_branch_dit())
        );
        assert_eq!(profile(MACHO_CLEANUP_BRANCH_PROFILE), Some(macho_cleanup()));
        assert_eq!(macho_cleanup().ir_schema, native.ir_schema);
        assert_eq!(profile(GO_PANIC_RECOVERY_PROFILE), Some(go_recovery()));
        assert_eq!(macho_cleanup_branch_dit().ir_schema, 37);
        assert_eq!(macho_darwin_stack_check_x12_dispatch().ir_schema, 44);
        assert_eq!(aarch64_aes_dispatch().ir_schema, 45);
        assert_eq!(before_readable().ir_schema, 46);
        assert_eq!(current().ir_schema, ARM32_INDIRECT_IR_SCHEMA_VERSION);
        assert_eq!(x86_avx512_x87().ir_schema, 51);
        assert_eq!(go_recovery().ir_schema, native.ir_schema);
        assert_eq!(before_readable().ssa_schema, native.ssa_schema);
        assert_eq!(
            before_readable().decompilation_schema,
            CALL_SITE_DECOMPILATION_SCHEMA_VERSION
        );
        assert_eq!(profile(before_readable().id), Some(before_readable()));
        // Profile ids are unique across both tables.
        let mut ids: Vec<_> = LEGACY
            .iter()
            .chain(NATIVE.iter())
            .chain(std::iter::once(x86_vex_extract()))
            .chain(SYSTEM_DISPATCH.iter())
            .chain(std::iter::once(x86_packed_convert()))
            .chain(std::iter::once(pe_catch_continuation()))
            .chain(std::iter::once(x86_float_values()))
            .chain(std::iter::once(x86_carried_load()))
            .chain(std::iter::once(aarch64_pe_gaps()))
            .chain(std::iter::once(i386_abi()))
            .chain(std::iter::once(x86_guard_dispatch()))
            .chain(std::iter::once(pe_resource_calls()))
            .chain(std::iter::once(system_float_values()))
            .chain(std::iter::once(x86_simd()))
            .chain(std::iter::once(aarch64_bounded_opaque()))
            .chain(std::iter::once(x86_avx512_x87()))
            .chain(std::iter::once(pe_i386_import_thunks()))
            .chain(std::iter::once(arm32_indirect()))
            .map(|p| p.id)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), LEGACY_COUNT + NATIVE.len() + 17);
    }

    #[test]
    fn readable_twins_keep_their_bases_and_dispatch_like_them() {
        let before = before_readable();
        assert!(!before.is_readable());
        assert_eq!(
            before.id,
            CALL_SITE_PROFILE_OFFSET + X86_VEX_EXTRACT_PROFILE
        );
        // The readable twin of the evidence dispatcher keeps its published
        // id 0x3045, as do the older twins of row 70.
        let now = with_readable(before);
        assert!(now.is_readable() && now.has_call_site_evidence());
        assert_eq!(now.id, READABLE_PROFILE_OFFSET + before.id);
        assert_eq!(now.id, 0x3045);
        let previous = without_precise_noreturn(without_objc_arc_contracts(
            without_terminal_noreturn_abi(without_qualified_abi_header(before_objc_messages())),
        ));
        let prior = signed_add_dispatch_base(previous).unwrap();
        assert_eq!(without_explicit_call_arguments(prior).id, 0x3055);
        assert_eq!(prior.id, 0xb055);
        assert_eq!(previous.id, 0x1_b055);
        // The twins of row 70, the dispatcher before IR schema 48, keep
        // their published ids, and so do those of row 72, the dispatcher
        // before sweep profile v114, and of row 73, the dispatcher of v114.
        for id in [0x3049, 0xb049, 0x1b049] {
            let row = profile(id).expect("published twin of row 73");
            assert_eq!(base_profile_id(row.id), PE_CATCH_CONTINUATION_PROFILE);
            assert_eq!(row.ir_schema, 48);
            assert!(row.renders_pe_catch_continuations());
            assert!(row.reports_unrendered_xmm_results());
            assert!(!row.carries_registers_through_loads());
        }
        for id in [0x304b, 0xb04b, 0x1b04b] {
            let row = profile(id).expect("twin of row 75");
            assert_eq!(base_profile_id(row.id), X86_CARRIED_LOAD_PROFILE);
            assert!(row.renders_pe_catch_continuations());
            assert!(row.carries_registers_through_loads());
        }
        for id in [0x3046, 0xb046, 0x1b046] {
            let row = profile(id).expect("published twin of row 70");
            assert_eq!(base_profile_id(row.id), AARCH64_SYSTEM_DISPATCH_PROFILE);
            assert_eq!(row.ir_schema, 47);
        }
        for id in [0x3048, 0xb048, 0x1b048] {
            let row = profile(id).expect("twin of row 72");
            assert_eq!(base_profile_id(row.id), X86_PACKED_CONVERT_PROFILE);
            assert_eq!(row.ir_schema, 48);
            assert!(!row.renders_pe_catch_continuations());
            assert!(!row.carries_registers_through_loads());
        }
        // The published dispatcher before the lazy twins keeps its id.
        assert_eq!(before_objc_messages().id, 0x1f_b055);
        assert_eq!(
            current().id,
            FRAME_BOUNDS_ROWS
                + ARGUMENT_EVIDENCE_PROFILE_OFFSET
                + STRICT_TABLES_PROFILE_OFFSET
                + LOADS_READ_ONCE_PROFILE_OFFSET
                + MBA_CARRY_ADD_PROFILE_OFFSET
                + UNOPTIMIZED_SWITCHES_PROFILE_OFFSET
                + SOURCE_RETURNS_PROFILE_OFFSET
                + SOURCE_STRUCTURE_PROFILE_OFFSET
                + VALID_C_PROFILE_OFFSET
                + PAIR_RESULTS_PROFILE_OFFSET
                + STATIC_JUMP_TARGETS_PROFILE_OFFSET
                + INDIRECT_TAIL_TARGETS_PROFILE_OFFSET
                + STRICT_CALLEE_PROOFS_PROFILE_OFFSET
                + CALLEE_SAVED_TABLE_BASES_PROFILE_OFFSET
                + CALLEE_PRESERVED_REGS_PROFILE_OFFSET
                + UNREAD_UNKNOWN_BITS_PROFILE_OFFSET
                + STRICT_SHOWN_ARITY_PROFILE_OFFSET
                + SHOWN_ARITY_PROFILE_OFFSET
                + RECORDED_ANSWERS_PROFILE_OFFSET
                + AAPCS64_FLOAT_RESULTS_PROFILE_OFFSET
                + MBA_ADD_PROFILE_OFFSET
                + USE_TYPES_PROFILE_OFFSET
                + EXTENDED_ABI_ARITY_PROFILE_OFFSET
                + VAR_STORAGE_PROFILE_OFFSET
                + MERGED_EXITS_PROFILE_OFFSET
                + SLICED_STRINGS_PROFILE_OFFSET
                + CALLEE_ARITY_PROFILE_OFFSET
                + FIELD_TYPES_PROFILE_OFFSET
                + RETURN_TYPES_PROFILE_OFFSET
                + NAMES_PROFILE_OFFSET
                + CAST_TYPES_PROFILE_OFFSET
                + ARRAY_TYPES_PROFILE_OFFSET
                + CALLEE_TYPES_PROFILE_OFFSET
                + PROPAGATED_TYPES_PROFILE_OFFSET
                + STRUCT_TYPES_PROFILE_OFFSET
                + EXACT_CASTS_PROFILE_OFFSET
                + NAMED_TYPES_PROFILE_OFFSET
                + READABLE_DECLARATIONS_PROFILE_OFFSET
                + READABLE_STRUCTURE_PROFILE_OFFSET
                + INFERRED_TYPES_PROFILE_OFFSET
                + READABLE_TEXT_PROFILE_OFFSET
                + LIBRARY_TYPES_PROFILE_OFFSET
                + CONSTANT_LITERALS_PROFILE_OFFSET
                + OBJC_MESSAGES_PROFILE_OFFSET
                + QUALIFIED_ABI_HEADER_PROFILE_OFFSET
                + TERMINAL_NORETURN_ABI_PROFILE_OFFSET
                + OBJC_ARC_CONTRACTS_PROFILE_OFFSET
                + PRECISE_NORETURN_PROFILE_OFFSET
                + previous.id
        );
        assert!(current().has_qualified_abi_header());
        assert!(current().has_objc_arc_contracts());
        assert!(current().has_terminal_noreturn_abi());
        assert!(current().has_explicit_call_arguments());
        assert!(current().has_precise_noreturn());
        assert_eq!(without_readable(now), before);
        assert_eq!(base_profile_id(now.id), X86_VEX_EXTRACT_PROFILE);
        assert_eq!(
            evidence_base_id(now.id),
            READABLE_PROFILE_OFFSET + X86_VEX_EXTRACT_PROFILE
        );
        for base in NATIVE
            .iter()
            .chain(std::iter::once(x86_vex_extract()))
            .chain(TWINS[1][..NATIVE.len() + 1].iter())
        {
            let twin = with_readable(base);
            assert!(twin.is_readable());
            assert_eq!(profile(twin.id), Some(twin));
            assert_eq!(without_readable(twin), base);
            assert_eq!(base_profile_id(twin.id), base_profile_id(base.id));
            assert_eq!(
                (twin.ir_schema, twin.ssa_schema, twin.decompilation_schema),
                (base.ir_schema, base.ssa_schema, base.decompilation_schema)
            );
            assert_eq!(twin.passes, base.passes.union(PassSet::READABLE));
            assert!(!base.is_readable());
        }
        // Legacy profiles have no twin.
        assert_eq!(with_readable(legacy_for_ir(32)), legacy_for_ir(32));
        // A twin dispatches as its base does, per graph.
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.architecture = "x86_64".to_owned();
        graph.format = "pe".to_owned();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        assert_eq!(
            for_graph(now, &graph),
            with_readable(for_graph(before, &graph))
        );
        graph.format = "elf".to_owned();
        assert_eq!(
            for_graph(now, &graph),
            with_readable(for_graph(before, &graph))
        );
    }

    #[test]
    fn aarch64_signed_add_dispatch_requires_original_add_and_condition_bytes() {
        use super::super::calls::NoCallees;

        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        let add = &mut graph.blocks[0].instructions[0];
        add.bytes = crate::analysis::RecordBytes::from_hex("1F1C00B1").unwrap(); // cmn x0, #7 (ADDS XZR, X0, #7)
        add.flow = "next".into();
        add.text = "unrelated disassembly".to_owned();
        let mut cond = add.clone();
        cond.address += 4;
        cond.bytes = crate::analysis::RecordBytes::from_hex("20b18a9a").unwrap(); // csel x0, x9, x10, lt

        for request in [
            current(),
            with_aarch64_signed_add(macho_aarch64_system_dispatch()),
        ] {
            let prior = signed_add_dispatch_base(request).unwrap();
            let old = for_graph(prior, &graph);
            assert_eq!(for_graph(request, &graph), old);
            graph.blocks[0].instructions.push(cond.clone());
            let selected = for_graph(request, &graph);
            assert_eq!(
                for_graph_with_callees(request, &graph, &NoCallees),
                selected
            );
            assert_eq!(selected, with_aarch64_signed_add(old));
            assert_eq!(selected.id, old.id + AARCH64_SIGNED_ADD_PROFILE_OFFSET);
            assert_eq!(profile(selected.id), Some(selected));
            assert_eq!(for_graph(prior, &graph), old);

            let last = graph.blocks[0].instructions.last_mut().unwrap();
            last.bytes = crate::analysis::RecordBytes::from_hex("0b000054").unwrap(); // b.lt with an immediate target
            assert_eq!(for_graph(request, &graph), selected);
            graph.blocks[0].instructions.last_mut().unwrap().flow = "invalid".into();
            assert_eq!(for_graph(request, &graph), old);
            let last = graph.blocks[0].instructions.last_mut().unwrap();
            last.flow = "next".into();
            last.bytes = crate::analysis::RecordBytes::from_hex("20218a9a").unwrap(); // csel x0, x9, x10, hs
            assert_eq!(for_graph(request, &graph), old);
            graph.blocks[0].instructions.last_mut().unwrap().bytes =
                crate::analysis::RecordBytes::from_hex("b18a9a").unwrap();
            assert_eq!(for_graph(request, &graph), old);
            *graph.blocks[0].instructions.last_mut().unwrap() = cond.clone();
            graph.architecture = "x86_64".to_owned();
            assert_eq!(for_graph(request, &graph), for_graph(prior, &graph));
            graph.architecture = "aarch64".to_owned();
            graph.blocks[0].instructions.pop();
            // A twin whose base is a dispatcher is re-evaluated from the
            // graph: without the original condition bytes the signed-add
            // pass is dropped (row 83's selection, which current() names).
            // A twin of an already-selected native row is returned as it
            // is; its base is outside the dispatchers this pass revisits.
            let expected = if signed_add_dispatch_base(selected).is_some() {
                old
            } else {
                selected
            };
            assert_eq!(for_graph(selected, &graph), expected);
            assert_eq!(
                for_graph_with_callees(selected, &graph, &NoCallees),
                expected
            );
        }
        assert_eq!(
            with_aarch64_signed_add(x86_vex_extract()),
            x86_vex_extract()
        );
        assert_eq!(
            with_aarch64_signed_add(legacy_for_ir(32)),
            legacy_for_ir(32)
        );
    }

    #[test]
    fn vex_extract_dispatch_keeps_frozen_profiles_and_checks_original_bytes() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.architecture = "x86_64".to_owned();
        graph.format = "pe".to_owned();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        let instructions = &mut graph.blocks[0].instructions;
        instructions.truncate(1);
        instructions[0].size = 4;
        instructions[0].bytes = crate::analysis::RecordBytes::from_hex("C5F97EC0").unwrap();
        instructions[0].flow = "next".into();
        instructions[0].text = "unrelated disassembly".to_owned();
        assert_eq!(
            for_graph(before_readable(), &graph),
            with_call_site_evidence(x86_vex_extract())
        );
        assert_eq!(for_graph(pre_ppu_condition(), &graph), native());

        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("c5f97e00").unwrap(); // memory destination
        assert_eq!(
            for_graph(before_readable(), &graph),
            with_call_site_evidence(native())
        );
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("c5f97ec0").unwrap();
        graph.format = "elf".to_owned();
        assert_eq!(
            for_graph(before_readable(), &graph),
            with_call_site_evidence(native())
        );
    }

    #[test]
    fn carried_load_dispatch_takes_pe_x64_graphs_with_a_call_and_keeps_earlier_rows() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.architecture = "x86_64".to_owned();
        graph.format = "pe".to_owned();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        let instructions = &mut graph.blocks[0].instructions;
        instructions.truncate(1);
        instructions[0].size = 5;
        instructions[0].bytes = crate::analysis::RecordBytes::from_hex("E800000000").unwrap(); // call rel32
        instructions[0].flow = "call".into();
        graph.blocks[0].successors.clear();

        let row = x86_carried_load();
        assert_eq!(row.id, 75);
        assert_eq!(row.ir_schema, 48);
        assert!(row.carries_registers_through_loads());
        assert!(row.reports_unrendered_xmm_results());
        assert_eq!(profile(75), Some(row));
        assert!(graph_has_pe_x64_call(&graph));
        let selected = for_graph(current(), &graph);
        // Today's dispatcher gives row 81, which keeps row 75's rendering.
        assert_eq!(base_profile_id(selected.id), X86_GUARD_DISPATCH_PROFILE);
        assert!(selected.carries_registers_through_loads() && selected.dispatches_guard_targets());
        assert_eq!(for_graph(x86_carried_load(), &graph), x86_carried_load());
        assert!(!x86_carried_load().dispatches_guard_targets());
        assert!(selected.is_readable() && selected.has_call_site_evidence());
        assert_eq!(profile(selected.id), Some(selected));
        assert_eq!(for_graph(selected, &graph), selected);
        let callees = super::super::calls::NoCallees;
        assert_eq!(
            base_profile_id(for_graph_with_callees(current(), &graph, &callees).id),
            X86_GUARD_DISPATCH_PROFILE
        );
        assert_eq!(
            for_graph_with_callees(x86_carried_load(), &graph, &callees),
            x86_carried_load()
        );
        // Rows 73 and 72 and every earlier dispatcher keep what they
        // selected.
        for earlier in [
            pe_catch_continuation(),
            x86_packed_convert(),
            aarch64_system_dispatch(),
            x86_vex_extract(),
        ] {
            assert_eq!(for_graph(earlier, &graph), native(), "{}", earlier.id);
            assert!(!for_graph(earlier, &graph).carries_registers_through_loads());
        }
        // Without a call, or outside PE32+ x86-64, row 73's selection.
        let mut leaf = graph.clone();
        leaf.blocks[0].instructions[0].flow = "next".into();
        assert!(!graph_has_pe_x64_call(&leaf));
        assert_eq!(for_graph(x86_carried_load(), &leaf), native());
        let mut elf = graph.clone();
        elf.format = "elf".to_owned();
        assert!(!graph_has_pe_x64_call(&elf));
        assert_eq!(for_graph(x86_carried_load(), &elf), native());
    }

    #[test]
    fn float_values_dispatch_selects_row_74_where_row_72_was_selected() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.architecture = "x86_64".to_owned();
        graph.format = "pe".to_owned();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        let instructions = &mut graph.blocks[0].instructions;
        instructions.truncate(1);
        instructions[0].size = 4;
        instructions[0].flow = "next".into();
        instructions[0].text = String::new();

        let row = x86_float_values();
        assert_eq!(row.id, 74);
        assert_eq!(profile(74), Some(row));
        // The lift, the SSA document and the pseudocode schema of row 72:
        // what differs is what the pipeline observes and shows.
        let before = x86_packed_convert();
        assert_eq!(
            (
                row.ir_schema,
                row.ssa_schema,
                row.decompilation_schema,
                row.passes
            ),
            (
                before.ir_schema,
                before.ssa_schema,
                before.decompilation_schema,
                before.passes
            )
        );
        assert!(row.renders_xmm_values() && row.reports_unrendered_xmm_results());
        assert!(row.renders_pe_catch_continuations());
        assert!(!row.carries_registers_through_loads());
        assert!(before.reports_unrendered_xmm_results() && !before.renders_xmm_values());
        assert!(!pe_catch_continuation().renders_xmm_values());
        assert!(x86_carried_load().renders_xmm_values());
        assert!(!native().renders_xmm_values());
        assert!(!aarch64_system_dispatch().renders_xmm_values());
        assert!(with_readable(with_call_site_evidence(row)).renders_xmm_values());
        // Row 74 has the twins row 72 has, and no system twin.
        assert_eq!(with_readable(row).id, READABLE_PROFILE_OFFSET + 74);
        assert_eq!(profile(SYSTEM_PROFILE_OFFSET + 74), None);

        let callees = super::super::calls::NoCallees;
        for (bytes, selected) in [
            ("f30fe6c8", true),  // cvtdq2pd xmm1, xmm0
            ("f20f2ac1", true),  // cvtsi2sd xmm0, ecx
            ("f30f5ac8", true),  // cvtss2sd xmm1, xmm0
            ("f20f2ae1", false), // cvtsi2sd xmm4, ecx
            ("f30f1101", false), // movss [rcx], xmm0
            ("8d041190", false), // lea eax, [rcx+rdx]; nop
        ] {
            graph.blocks[0].instructions[0].bytes =
                crate::analysis::RecordBytes::from_hex(bytes).unwrap();
            // Row 74 exactly where the earlier dispatcher gives row 72.
            assert_eq!(for_graph(before, &graph) == before, selected, "{bytes}");
            let expected = if selected { row } else { native() };
            assert_eq!(for_graph(row, &graph), expected, "{bytes}");
            assert_eq!(for_graph_with_callees(row, &graph, &callees), expected);
            assert_eq!(with_x86_float_values(native(), &graph), expected);
            assert_eq!(
                for_graph(with_readable(row), &graph),
                with_readable(expected),
                "{bytes}"
            );
            // Without a call, row 75 (today's dispatcher) selects row 74.
            let chosen = for_graph(current(), &graph);
            assert_eq!(chosen.renders_xmm_values(), selected, "{bytes}");
            assert_eq!(base_profile_id(chosen.id) == 74, selected, "{bytes}");
            assert_eq!(profile(chosen.id), Some(chosen));
            assert_eq!(for_graph(chosen, &graph), chosen);
            // The dispatchers of sweep profiles v113 and v114 keep their
            // selection.
            for earlier in [before, pe_catch_continuation()] {
                let earlier = for_graph(with_readable(with_call_site_evidence(earlier)), &graph);
                assert!(!earlier.renders_xmm_values(), "{bytes}");
                assert_eq!(earlier.reports_unrendered_xmm_results(), selected);
            }
        }
        // Other formats keep their earlier profile.
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("f20f2ac1").unwrap();
        graph.format = "elf".to_owned();
        assert_eq!(for_graph(row, &graph), native());
        assert!(!for_graph(current(), &graph).renders_xmm_values());
    }

    #[test]
    fn constant_literal_twins_select_like_their_base_and_keep_its_bytes() {
        let earlier = before_constant_literals();
        let literal = before_library_types();
        assert!(!earlier.renders_constant_literals());
        assert!(literal.renders_constant_literals() && current().renders_constant_literals());
        assert_eq!(literal.id, earlier.id | CONSTANT_LITERALS_PROFILE_OFFSET);
        assert_eq!(without_constant_literals(literal), earlier);
        assert_eq!(profile(literal.id), Some(literal));
        assert_eq!(base_profile_id(literal.id), base_profile_id(earlier.id));
        // The other offsets apply under the twin as they do without it.
        assert_eq!(
            without_readable(literal),
            with_constant_literals(without_readable(earlier))
        );
        // Every selection is the earlier one with the twin added.
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        for (format, architecture) in [("elf", "x86_64"), ("pe", "x86_64"), ("macho", "aarch64")] {
            graph.format = format.to_owned();
            graph.architecture = architecture.to_owned();
            let selected = for_graph(literal, &graph);
            assert_eq!(selected, with_constant_literals(for_graph(earlier, &graph)));
            assert!(selected.renders_constant_literals());
            assert_eq!(profile(selected.id), Some(selected));
            // And the library-types twin of that, then today's readable
            // text over it.
            let typed = for_graph(before_readable_text(), &graph);
            assert_eq!(typed, with_library_types(selected));
            assert!(typed.has_library_types() && typed.renders_constant_literals());
            assert_eq!(profile(typed.id), Some(typed));
            let readable = for_graph(before_inferred_types(), &graph);
            assert_eq!(readable, with_readable_text(typed));
            assert!(readable.has_readable_text() && !typed.has_readable_text());
            assert_eq!(profile(readable.id), Some(readable));
            // Types inferred from use over the readable text.
            let inferred = for_graph(before_readable_structure(), &graph);
            assert_eq!(inferred, with_inferred_types(readable));
            assert!(inferred.has_inferred_types() && !readable.has_inferred_types());
            assert_eq!(profile(inferred.id), Some(inferred));
            // The readable-structure twin of that.
            let structured = for_graph(before_readable_declarations(), &graph);
            assert_eq!(structured, with_readable_structure(inferred));
            assert!(structured.has_readable_structure() && !inferred.has_readable_structure());
            assert!(structured.has_inferred_types());
            assert_eq!(profile(structured.id), Some(structured));
            // The readable-declarations twin of that.
            let declared = for_graph(before_named_types(), &graph);
            assert_eq!(declared, with_readable_declarations(structured));
            assert!(
                declared.has_readable_declarations() && !structured.has_readable_declarations()
            );
            assert!(declared.has_readable_structure() && declared.has_inferred_types());
            assert_eq!(profile(declared.id), Some(declared));
            // The named-types twin of that.
            let named = for_graph(before_exact_casts(), &graph);
            assert_eq!(named, with_named_types(declared));
            assert!(named.has_named_types() && !declared.has_named_types());
            assert!(named.has_readable_declarations() && named.has_readable_structure());
            assert_eq!(profile(named.id), Some(named));
            // The exact-casts twin of that.
            let cast = for_graph(before_struct_types(), &graph);
            assert_eq!(cast, with_exact_casts(named));
            assert!(cast.has_exact_casts() && !named.has_exact_casts());
            assert!(cast.has_named_types() && cast.has_readable_declarations());
            assert_eq!(profile(cast.id), Some(cast));
            // The struct-types twin of that.
            let structs = for_graph(before_propagated_types(), &graph);
            assert_eq!(structs, with_struct_types(cast));
            assert!(structs.has_struct_types() && !cast.has_struct_types());
            assert!(structs.has_exact_casts() && structs.has_named_types());
            assert_eq!(profile(structs.id), Some(structs));
            // The propagated-types twin of that.
            let propagated = for_graph(before_callee_types(), &graph);
            assert_eq!(propagated, with_propagated_types(structs));
            assert!(propagated.has_propagated_types() && !structs.has_propagated_types());
            assert!(propagated.has_struct_types() && propagated.has_exact_casts());
            assert_eq!(profile(propagated.id), Some(propagated));
            // The callee-types twin of that.
            let callee = for_graph(before_array_types(), &graph);
            assert_eq!(callee, with_callee_types(propagated));
            assert!(callee.has_callee_types() && !propagated.has_callee_types());
            assert!(callee.has_propagated_types() && callee.has_struct_types());
            assert_eq!(profile(callee.id), Some(callee));
            // The array-types twin of that.
            let arrays = for_graph(before_cast_types(), &graph);
            assert_eq!(arrays, with_array_types(callee));
            assert!(arrays.has_array_types() && !callee.has_array_types());
            assert_eq!(profile(arrays.id), Some(arrays));
            // The cast-types twin of that.
            let casts = for_graph(before_names(), &graph);
            assert_eq!(casts, with_cast_types(arrays));
            assert!(casts.has_cast_types() && !arrays.has_cast_types());
            assert_eq!(profile(casts.id), Some(casts));
            // The names twin of that.
            let names = for_graph(before_return_types(), &graph);
            assert_eq!(names, with_names(casts));
            assert!(names.has_names() && !casts.has_names());
            assert_eq!(profile(names.id), Some(names));
            // The return-types twin of that.
            let returns = for_graph(before_field_types(), &graph);
            assert_eq!(returns, with_return_types(names));
            assert!(returns.has_return_types() && !names.has_return_types());
            assert_eq!(profile(returns.id), Some(returns));
            // The field-types twin of that.
            let fields = for_graph(before_callee_arity(), &graph);
            assert_eq!(fields, with_field_types(returns));
            assert!(fields.has_field_types() && !returns.has_field_types());
            assert_eq!(profile(fields.id), Some(fields));
            // The callee-arity twin of that.
            let arity = for_graph(before_sliced_strings(), &graph);
            assert_eq!(arity, with_callee_arity(fields));
            assert!(arity.has_callee_arity() && !fields.has_callee_arity());
            assert_eq!(profile(arity.id), Some(arity));
            // The sliced-strings twin of that.
            let sliced = for_graph(before_merged_exits(), &graph);
            assert_eq!(sliced, with_sliced_strings(arity));
            assert!(sliced.has_sliced_strings() && !arity.has_sliced_strings());
            assert_eq!(profile(sliced.id), Some(sliced));
            // The merged-exits twin of that.
            let merged = for_graph(before_var_storage(), &graph);
            assert_eq!(merged, with_merged_exits(sliced));
            assert!(merged.has_merged_exits() && !sliced.has_merged_exits());
            assert_eq!(profile(merged.id), Some(merged));
            // The variable-storage twin of that.
            let storage = for_graph(before_extended_abi_arity(), &graph);
            assert_eq!(storage, with_var_storage(merged));
            assert!(storage.has_var_storage() && !merged.has_var_storage());
            assert_eq!(profile(storage.id), Some(storage));
            // And today's: the extended Go ABI and noreturn callee-arity twin.
            let now = for_graph(before_use_types(), &graph);
            assert_eq!(now, with_extended_abi_arity(storage));
            assert!(now.has_extended_abi_arity() && !storage.has_extended_abi_arity());
            // The pair-results twin of that.
            let prior = for_graph(before_pair_results(), &graph);
            let pairs = for_graph(before_valid_c(), &graph);
            assert_eq!(pairs, with_pair_results(prior));
            assert!(pairs.has_pair_results() && !prior.has_pair_results());
            assert_eq!(profile(pairs.id), Some(pairs));
            // The valid-C twin of that.
            let valid = for_graph(before_source_structure(), &graph);
            assert_eq!(valid, with_valid_c(pairs));
            assert!(valid.has_valid_c() && !pairs.has_valid_c());
            assert_eq!(profile(valid.id), Some(valid));
            // The source-structure twin of that.
            let structure = for_graph(before_source_returns(), &graph);
            assert_eq!(structure, with_source_structure(valid));
            assert!(structure.has_source_structure() && !valid.has_source_structure());
            assert_eq!(profile(structure.id), Some(structure));
            // The source-returns twin of that.
            let returns = for_graph(before_unoptimized_switches(), &graph);
            assert_eq!(returns, with_source_returns(structure));
            assert!(returns.has_source_returns() && !structure.has_source_returns());
            assert_eq!(profile(returns.id), Some(returns));
            // The unoptimized-switches twin of that.
            let switches = for_graph(before_mba_carry_add(), &graph);
            assert_eq!(switches, with_unoptimized_switches(returns));
            assert!(switches.has_unoptimized_switches() && !returns.has_unoptimized_switches());
            assert_eq!(profile(switches.id), Some(switches));
            // The XOR-and-carry addition twin of that.
            let carry = for_graph(before_loads_read_once(), &graph);
            assert_eq!(carry, with_mba_carry_add(switches));
            assert!(carry.has_mba_carry_add() && !switches.has_mba_carry_add());
            assert_eq!(profile(carry.id), Some(carry));
            let now = for_graph(current(), &graph);
            let tables = with_strict_tables(with_loads_read_once(carry));
            assert_eq!(
                now,
                with_frame_bounds(with_frame_provenance(with_flat_traces(
                    with_aligned_restarts(with_padded_spills(with_go_frames(with_input_proofs(
                        with_go_tail_inputs(with_call_proofs(with_go_spills(with_go_inputs(
                            with_argument_evidence(tables)
                        ))))
                    ))))
                )))
            );
            assert!(now.has_argument_evidence() && !tables.has_argument_evidence());
            assert!(now.has_strict_tables() && !carry.has_strict_tables());
            assert!(now.has_loads_read_once() && !carry.has_loads_read_once());
            assert_eq!(profile(now.id), Some(now));
        }
        // Legacy rows have no twin; an unknown id stays unknown.
        assert_eq!(with_constant_literals(legacy_for_ir(32)), legacy_for_ir(32));
        assert_eq!(profile(CONSTANT_LITERALS_PROFILE_OFFSET | 0x20), None);
    }

    #[test]
    fn go_input_rows_round_trip_without_aliasing_prior_layers() {
        for row in NATIVE_HIR_PROFILE..=LAST_TWIN_ROW {
            let old = row | LAZY_OFFSETS;
            let new = old + GO_INPUT_ROWS;
            if let Some(prior) = profile(old) {
                let next = with_go_inputs(prior);
                assert_eq!(profile(new), Some(next));
                assert_eq!(base_profile_id(next.id), row);
                assert!(next.has_go_inputs() && !prior.has_go_inputs());
                let spills = with_go_spills(next);
                let proofs = with_call_proofs(spills);
                let tails = with_go_tail_inputs(proofs);
                let inputs = with_input_proofs(tails);
                let frames = with_go_frames(inputs);
                let padded = with_padded_spills(frames);
                let aligned = with_aligned_restarts(padded);
                let flat = with_flat_traces(aligned);
                let checked = with_frame_provenance(flat);
                let bounded = with_frame_bounds(checked);
                assert_eq!(profile(old + FRAME_BOUNDS_ROWS), Some(bounded));
                assert_eq!(base_profile_id(bounded.id), row);
                assert!(bounded.has_frame_bounds() && !checked.has_frame_bounds());
                assert_eq!(profile(old + FRAME_PROVENANCE_ROWS), Some(checked));
                assert_eq!(base_profile_id(checked.id), row);
                assert!(checked.has_frame_provenance() && !flat.has_frame_provenance());
                assert_eq!(profile(old + FLAT_TRACE_ROWS), Some(flat));
                assert_eq!(base_profile_id(flat.id), row);
                assert!(flat.has_flat_traces() && !aligned.has_flat_traces());
                assert_eq!(profile(old + ALIGNED_RESTART_ROWS), Some(aligned));
                assert_eq!(base_profile_id(aligned.id), row);
                assert!(aligned.has_aligned_restarts() && !padded.has_aligned_restarts());
                assert_eq!(profile(old + PADDED_SPILL_ROWS), Some(padded));
                assert_eq!(base_profile_id(padded.id), row);
                assert!(padded.has_padded_spills() && !frames.has_padded_spills());
                assert_eq!(profile(old + GO_FRAME_ROWS), Some(frames));
                assert_eq!(base_profile_id(frames.id), row);
                assert!(frames.has_go_frames() && !inputs.has_go_frames());
                assert_eq!(profile(old + INPUT_PROOF_ROWS), Some(inputs));
                assert_eq!(base_profile_id(inputs.id), row);
                assert!(inputs.has_input_proofs() && !tails.has_input_proofs());
                assert_eq!(profile(old + GO_TAIL_ROWS), Some(tails));
                assert_eq!(base_profile_id(tails.id), row);
                assert!(tails.has_go_tail_inputs() && !proofs.has_go_tail_inputs());
                assert_eq!(profile(old + CALL_PROOF_ROWS), Some(proofs));
                assert_eq!(base_profile_id(proofs.id), row);
                assert!(proofs.has_call_proofs() && !spills.has_call_proofs());
                assert_eq!(profile(old + GO_SPILL_ROWS), Some(spills));
                assert_eq!(base_profile_id(spills.id), row);
                assert!(spills.has_go_spills() && spills.has_go_inputs() && !next.has_go_spills());
                assert_eq!(
                    ordinary_with_layers(spills),
                    with_go_spills(ordinary_with_layers(next))
                );
                assert_eq!(
                    ordinary_with_layers(next),
                    with_go_inputs(ordinary_with_layers(prior))
                );
            } else {
                assert!(profile(new).is_none());
                assert!(profile(old + GO_SPILL_ROWS).is_none());
                assert!(profile(old + CALL_PROOF_ROWS).is_none());
                assert!(profile(old + GO_TAIL_ROWS).is_none());
                assert!(profile(old + INPUT_PROOF_ROWS).is_none());
                assert!(profile(old + GO_FRAME_ROWS).is_none());
                assert!(profile(old + PADDED_SPILL_ROWS).is_none());
                assert!(profile(old + ALIGNED_RESTART_ROWS).is_none());
                assert!(profile(old + FLAT_TRACE_ROWS).is_none());
                assert!(profile(old + FRAME_PROVENANCE_ROWS).is_none());
                assert!(profile(old + FRAME_BOUNDS_ROWS).is_none());
            }
        }
    }

    /// The lazy twins (Objective-C messages, constant literals, ...) each
    /// have their own id bit above the table's, compose in any order, keep
    /// every table row's id and bytes when absent, and are found by id.
    #[test]
    fn lazy_twin_offsets_are_distinct_and_compose_over_every_table_row() {
        let offsets = [
            OBJC_MESSAGES_PROFILE_OFFSET,
            CONSTANT_LITERALS_PROFILE_OFFSET,
            LIBRARY_TYPES_PROFILE_OFFSET,
            READABLE_TEXT_PROFILE_OFFSET,
            INFERRED_TYPES_PROFILE_OFFSET,
            READABLE_STRUCTURE_PROFILE_OFFSET,
            READABLE_DECLARATIONS_PROFILE_OFFSET,
            NAMED_TYPES_PROFILE_OFFSET,
            EXACT_CASTS_PROFILE_OFFSET,
            STRUCT_TYPES_PROFILE_OFFSET,
            PROPAGATED_TYPES_PROFILE_OFFSET,
            // The first layer above the former 32-bit id.
            CALLEE_TYPES_PROFILE_OFFSET,
            ARRAY_TYPES_PROFILE_OFFSET,
            CAST_TYPES_PROFILE_OFFSET,
            NAMES_PROFILE_OFFSET,
            RETURN_TYPES_PROFILE_OFFSET,
            FIELD_TYPES_PROFILE_OFFSET,
            CALLEE_ARITY_PROFILE_OFFSET,
            SLICED_STRINGS_PROFILE_OFFSET,
            MERGED_EXITS_PROFILE_OFFSET,
            VAR_STORAGE_PROFILE_OFFSET,
            EXTENDED_ABI_ARITY_PROFILE_OFFSET,
            USE_TYPES_PROFILE_OFFSET,
            MBA_ADD_PROFILE_OFFSET,
            AAPCS64_FLOAT_RESULTS_PROFILE_OFFSET,
            RECORDED_ANSWERS_PROFILE_OFFSET,
            SHOWN_ARITY_PROFILE_OFFSET,
            STRICT_SHOWN_ARITY_PROFILE_OFFSET,
            UNREAD_UNKNOWN_BITS_PROFILE_OFFSET,
            CALLEE_PRESERVED_REGS_PROFILE_OFFSET,
            CALLEE_SAVED_TABLE_BASES_PROFILE_OFFSET,
            STRICT_CALLEE_PROOFS_PROFILE_OFFSET,
            INDIRECT_TAIL_TARGETS_PROFILE_OFFSET,
            STATIC_JUMP_TARGETS_PROFILE_OFFSET,
            PAIR_RESULTS_PROFILE_OFFSET,
            VALID_C_PROFILE_OFFSET,
            SOURCE_STRUCTURE_PROFILE_OFFSET,
            SOURCE_RETURNS_PROFILE_OFFSET,
            UNOPTIMIZED_SWITCHES_PROFILE_OFFSET,
            MBA_CARRY_ADD_PROFILE_OFFSET,
            LOADS_READ_ONCE_PROFILE_OFFSET,
            STRICT_TABLES_PROFILE_OFFSET,
            ARGUMENT_EVIDENCE_PROFILE_OFFSET,
        ];
        let mut seen = 0;
        for offset in offsets {
            assert_eq!(offset.count_ones(), 1);
            assert_eq!(offset & (TABLE_OFFSETS | 0xfff), 0);
            assert_eq!(seen & offset, 0);
            seen |= offset;
        }
        assert_eq!(seen, LAZY_OFFSETS);
        // Exercise every single offset, every pair, every cumulative prefix,
        // every leave-one-out mask, and the full union without leaking 2^N
        // heap allocations per table row.
        let mut combinations: Vec<ProfileId> = Vec::new();
        let mut prefix = 0;
        for (i, &offset) in offsets.iter().enumerate() {
            combinations.push(offset);
            prefix |= offset;
            combinations.push(prefix);
            combinations.push(LAZY_OFFSETS & !offset);
            for &other in &offsets[i + 1..] {
                combinations.push(offset | other);
            }
        }
        combinations.sort_unstable();
        combinations.dedup();
        for row in TWINS[0].iter().chain(TWINS[TWIN_COMBINATIONS - 1].iter()) {
            if twin_slot(row.id) != Some(row) {
                continue;
            }
            for &lazy in &combinations {
                let twin = profile(row.id | lazy).expect("lazy twin");
                assert_eq!(twin.id, row.id | lazy);
                assert_eq!(base_profile_id(twin.id), base_profile_id(row.id));
                assert_eq!(
                    (twin.ir_schema, twin.ssa_schema, twin.decompilation_schema),
                    (row.ir_schema, row.ssa_schema, row.decompilation_schema)
                );
                assert_eq!(
                    twin.renders_objc_messages(),
                    lazy & OBJC_MESSAGES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.renders_constant_literals(),
                    lazy & CONSTANT_LITERALS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_library_types(),
                    lazy & LIBRARY_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_readable_text(),
                    lazy & READABLE_TEXT_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_inferred_types(),
                    lazy & INFERRED_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_readable_structure(),
                    lazy & READABLE_STRUCTURE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_readable_declarations(),
                    lazy & READABLE_DECLARATIONS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_named_types(),
                    lazy & NAMED_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_exact_casts(),
                    lazy & EXACT_CASTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_struct_types(),
                    lazy & STRUCT_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_propagated_types(),
                    lazy & PROPAGATED_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_callee_types(),
                    lazy & CALLEE_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_array_types(),
                    lazy & ARRAY_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(twin.has_cast_types(), lazy & CAST_TYPES_PROFILE_OFFSET != 0);
                assert_eq!(twin.has_names(), lazy & NAMES_PROFILE_OFFSET != 0);
                assert_eq!(
                    twin.has_return_types(),
                    lazy & RETURN_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_field_types(),
                    lazy & FIELD_TYPES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_callee_arity(),
                    lazy & CALLEE_ARITY_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_sliced_strings(),
                    lazy & SLICED_STRINGS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_merged_exits(),
                    lazy & MERGED_EXITS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_var_storage(),
                    lazy & VAR_STORAGE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_extended_abi_arity(),
                    lazy & EXTENDED_ABI_ARITY_PROFILE_OFFSET != 0
                );
                assert_eq!(twin.has_use_types(), lazy & USE_TYPES_PROFILE_OFFSET != 0);
                assert_eq!(twin.has_mba_add(), lazy & MBA_ADD_PROFILE_OFFSET != 0);
                assert_eq!(
                    twin.has_aapcs64_float_results(),
                    lazy & AAPCS64_FLOAT_RESULTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_recorded_answers(),
                    lazy & RECORDED_ANSWERS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_shown_arity(),
                    lazy & SHOWN_ARITY_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_strict_shown_arity(),
                    lazy & STRICT_SHOWN_ARITY_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_unread_unknown_bits(),
                    lazy & UNREAD_UNKNOWN_BITS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_callee_preserved_regs(),
                    lazy & CALLEE_PRESERVED_REGS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_callee_saved_table_bases(),
                    lazy & CALLEE_SAVED_TABLE_BASES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_strict_callee_proofs(),
                    lazy & STRICT_CALLEE_PROOFS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_indirect_tail_targets(),
                    lazy & INDIRECT_TAIL_TARGETS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_static_jump_targets(),
                    lazy & STATIC_JUMP_TARGETS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_pair_results(),
                    lazy & PAIR_RESULTS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::PAIR_RESULTS),
                    lazy & PAIR_RESULTS_PROFILE_OFFSET != 0
                );
                assert_eq!(twin.has_valid_c(), lazy & VALID_C_PROFILE_OFFSET != 0);
                assert_eq!(
                    twin.passes.contains(PassSet::VALID_C),
                    lazy & VALID_C_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_source_structure(),
                    lazy & SOURCE_STRUCTURE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::SOURCE_STRUCTURE),
                    lazy & SOURCE_STRUCTURE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_source_returns(),
                    lazy & SOURCE_RETURNS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::SOURCE_RETURNS),
                    lazy & SOURCE_RETURNS_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_unoptimized_switches(),
                    lazy & UNOPTIMIZED_SWITCHES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::UNOPTIMIZED_SWITCHES),
                    lazy & UNOPTIMIZED_SWITCHES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_mba_carry_add(),
                    lazy & MBA_CARRY_ADD_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::MBA_CARRY_ADD),
                    lazy & MBA_CARRY_ADD_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_loads_read_once(),
                    lazy & LOADS_READ_ONCE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.passes.contains(PassSet::LOADS_READ_ONCE),
                    lazy & LOADS_READ_ONCE_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_strict_tables(),
                    lazy & STRICT_TABLES_PROFILE_OFFSET != 0
                );
                assert_eq!(
                    twin.has_argument_evidence(),
                    lazy & ARGUMENT_EVIDENCE_PROFILE_OFFSET != 0
                );
                assert_eq!(with_offsets(twin, 0, lazy), row);
                assert_eq!(with_offsets(row, lazy, 0), twin);
            }
        }
        // The dispatch order is fixed, but adding the same layers in another order gives the same id.
        assert_eq!(
            before_use_types(),
            with_extended_abi_arity(with_var_storage(with_merged_exits(with_sliced_strings(
                with_callee_arity(with_field_types(with_return_types(with_names(
                    with_cast_types(with_array_types(with_callee_types(with_propagated_types(
                        with_struct_types(with_exact_casts(with_named_types(
                            with_readable_declarations(with_readable_structure(
                                with_inferred_types(with_readable_text(with_library_types(
                                    with_constant_literals(with_objc_messages(
                                        before_objc_messages()
                                    ))
                                )))
                            ))
                        )))
                    ))))
                ))))
            ))))
        );
        assert_eq!(
            with_objc_messages(with_constant_literals(with_library_types(
                with_readable_text(with_inferred_types(with_readable_structure(
                    with_readable_declarations(with_named_types(with_exact_casts(
                        with_struct_types(with_propagated_types(with_callee_types(
                            with_array_types(with_cast_types(with_names(with_return_types(
                                with_field_types(with_callee_arity(with_sliced_strings(
                                    with_merged_exits(with_var_storage(with_extended_abi_arity(
                                        before_objc_messages()
                                    )))
                                )))
                            ))))
                        )))
                    )))
                )))
            ))),
            before_use_types()
        );
        assert_eq!(before_objc_messages().id, 0x1f_b055);
        assert_eq!(before_readable_text().id, 0xff_b055);
        assert_eq!(before_inferred_types().id, 0x1ff_b055);
        assert_eq!(before_readable_structure().id, 0x3ff_b055);
        assert_eq!(before_readable_declarations().id, 0x7ff_b055);
        assert_eq!(before_named_types().id, 0xfff_b055);
        assert_eq!(before_exact_casts().id, 0x1fff_b055);
        assert_eq!(before_struct_types().id, 0x3fff_b055);
        assert_eq!(before_propagated_types().id, 0x7fff_b055);
        assert_eq!(before_callee_types().id, 0xffff_b055);
        assert_eq!(before_array_types().id, 0x1_ffff_b055);
        assert_eq!(before_cast_types().id, 0x3_ffff_b055);
        assert_eq!(before_names().id, 0x7_ffff_b055);
        assert_eq!(before_return_types().id, 0xf_ffff_b055);
        assert_eq!(before_field_types().id, 0x1f_ffff_b055);
        assert_eq!(before_callee_arity().id, 0x401f_ffff_b055);
        assert_eq!(before_sliced_strings().id, 0xc01f_ffff_b055);
        assert_eq!(before_merged_exits().id, 0x1_c01f_ffff_b055);
        assert_eq!(before_var_storage().id, 0x3_c01f_ffff_b055);
        assert_eq!(before_extended_abi_arity().id, 0x7_c01f_ffff_b055);
        assert_eq!(before_use_types().id, 0xf_c01f_ffff_b055);
        assert_eq!(before_mba_add().id, 0xf_c03f_ffff_b055);
        assert_eq!(before_aapcs64_float_results().id, 0xf_c07f_ffff_b055);
        assert_eq!(before_recorded_answers().id, 0x1f_c07f_ffff_b055);
        assert_eq!(before_shown_arity().id, 0x3f_c07f_ffff_b055);
        assert_eq!(before_strict_shown_arity().id, 0x7f_c07f_ffff_b055);
        assert_eq!(before_unread_unknown_bits().id, 0xff_c07f_ffff_b055);
        assert_eq!(before_callee_preserved_regs().id, 0x1ff_c07f_ffff_b055);
        assert_eq!(before_callee_saved_table_bases().id, 0x3ff_c07f_ffff_b055);
        assert_eq!(before_strict_callee_proofs().id, 0x7ff_c07f_ffff_b055);
        assert_eq!(before_indirect_tail_targets().id, 0xfff_c07f_ffff_b055);
        assert_eq!(before_static_jump_targets().id, 0x1fff_c07f_ffff_b055);
        assert_eq!(before_pair_results().id, 0x3fff_c07f_ffff_b055);
        assert_eq!(before_strict_tables().id, 0x3fff_ffff_ffff_b055);
        assert_eq!(before_argument_evidence().id, 0x7fff_ffff_ffff_b055);
        let prior = with_argument_evidence(before_argument_evidence());
        assert_eq!(prior.id, 0xffff_ffff_ffff_b055);
        assert_eq!(profile(prior.id), Some(prior));
        assert_eq!(with_go_inputs(prior).id, 0xffff_ffff_ffff_b0b9);
        assert_eq!(
            with_go_spills(with_go_inputs(prior)).id,
            0xffff_ffff_ffff_b11d
        );
        assert_eq!(
            with_call_proofs(with_go_spills(with_go_inputs(prior))).id,
            0xffff_ffff_ffff_b181
        );
        assert_eq!(
            with_go_tail_inputs(with_call_proofs(with_go_spills(with_go_inputs(prior)))).id,
            0xffff_ffff_ffff_b1e5
        );
        assert_eq!(
            profile(0xffff_ffff_ffff_b2ad).map(with_padded_spills),
            profile(0xffff_ffff_ffff_b311)
        );
        assert_eq!(
            profile(0xffff_ffff_ffff_b311).map(with_aligned_restarts),
            profile(0xffff_ffff_ffff_b375)
        );
        assert_eq!(
            profile(0xffff_ffff_ffff_b375).map(with_flat_traces),
            profile(0xffff_ffff_ffff_b3d9)
        );
        assert_eq!(
            profile(0xffff_ffff_ffff_b3d9).map(with_frame_provenance),
            profile(0xffff_ffff_ffff_b43d)
        );
        assert_eq!(
            profile(0xffff_ffff_ffff_b43d).map(with_frame_bounds),
            Some(current())
        );
        assert_eq!(current().id, 0xffff_ffff_ffff_b4a1);
        assert_eq!(
            without_argument_evidence(current()),
            before_argument_evidence()
        );
        assert_eq!(
            without_strict_tables(before_argument_evidence()),
            before_strict_tables()
        );
        assert_eq!(
            without_readable_text(before_inferred_types()),
            before_readable_text()
        );
        assert_eq!(
            without_inferred_types(before_readable_structure()),
            before_inferred_types()
        );
        assert_eq!(
            without_readable_structure(before_readable_declarations()),
            before_readable_structure()
        );
        assert_eq!(
            without_readable_declarations(before_named_types()),
            before_readable_declarations()
        );
        assert_eq!(
            without_named_types(before_exact_casts()),
            before_named_types()
        );
        assert_eq!(
            without_exact_casts(before_struct_types()),
            before_exact_casts()
        );
        assert_eq!(
            without_struct_types(before_propagated_types()),
            before_struct_types()
        );
        assert_eq!(
            without_propagated_types(before_callee_types()),
            before_propagated_types()
        );
        assert_eq!(
            without_callee_types(before_array_types()),
            before_callee_types()
        );
        assert_eq!(
            without_array_types(before_cast_types()),
            before_array_types()
        );
        assert_eq!(without_cast_types(before_names()), before_cast_types());
        assert_eq!(without_names(before_return_types()), before_names());
        assert_eq!(
            without_return_types(before_field_types()),
            before_return_types()
        );
        assert_eq!(
            without_field_types(before_callee_arity()),
            before_field_types()
        );
        assert_eq!(
            without_callee_arity(before_sliced_strings()),
            before_callee_arity()
        );
        assert_eq!(
            without_sliced_strings(before_merged_exits()),
            before_sliced_strings()
        );
        assert_eq!(
            without_merged_exits(before_var_storage()),
            before_merged_exits()
        );
        assert_eq!(
            without_var_storage(before_extended_abi_arity()),
            before_var_storage()
        );
        assert_eq!(
            without_extended_abi_arity(before_use_types()),
            before_extended_abi_arity()
        );
        assert_eq!(without_use_types(before_mba_add()), before_use_types());
        assert_eq!(
            without_mba_add(before_aapcs64_float_results()),
            before_mba_add()
        );
        assert_eq!(
            without_aapcs64_float_results(before_recorded_answers()),
            before_aapcs64_float_results()
        );
        assert_eq!(
            without_recorded_answers(before_shown_arity()),
            before_recorded_answers()
        );
        assert_eq!(
            without_shown_arity(before_strict_shown_arity()),
            before_shown_arity()
        );
        assert_eq!(
            without_strict_shown_arity(before_unread_unknown_bits()),
            before_strict_shown_arity()
        );
        assert_eq!(
            without_unread_unknown_bits(before_callee_preserved_regs()),
            before_unread_unknown_bits()
        );
        assert_eq!(
            without_callee_preserved_regs(before_callee_saved_table_bases()),
            before_callee_preserved_regs()
        );
        assert_eq!(
            without_callee_saved_table_bases(before_strict_callee_proofs()),
            before_callee_saved_table_bases()
        );
        assert_eq!(
            without_strict_callee_proofs(before_indirect_tail_targets()),
            before_strict_callee_proofs()
        );
        assert_eq!(
            without_indirect_tail_targets(before_static_jump_targets()),
            before_indirect_tail_targets()
        );
        assert_eq!(
            without_static_jump_targets(before_pair_results()),
            before_static_jump_targets()
        );
        assert_eq!(
            without_pair_results(before_valid_c()),
            before_pair_results()
        );
        assert_eq!(without_valid_c(before_source_structure()), before_valid_c());
        assert_eq!(
            without_source_structure(before_source_returns()),
            before_source_structure()
        );
        assert_eq!(
            without_source_returns(before_unoptimized_switches()),
            before_source_returns()
        );
        assert_eq!(
            without_unoptimized_switches(before_mba_carry_add()),
            before_unoptimized_switches()
        );
        assert_eq!(
            without_mba_carry_add(before_loads_read_once()),
            before_mba_carry_add()
        );
        assert_eq!(
            without_loads_read_once(before_strict_tables()),
            before_loads_read_once()
        );
    }

    #[test]
    fn i386_dispatch_selects_row_79_for_pe_i386_graphs_only() {
        let mut graph = crate::x86_32_abi::tests::graph(vec![crate::x86_32_abi::tests::block(
            0x401000,
            &[0xc3],
            &[],
        )]);
        let row = i386_abi();
        assert_eq!(row.id, I386_ABI_PROFILE);
        assert_eq!(row.ir_schema, 49);
        assert_eq!(profile(I386_ABI_PROFILE), Some(row));
        assert_eq!(for_graph(row, &graph), row);
        let selected = for_graph(current(), &graph);
        assert_eq!(base_profile_id(selected.id), I386_ABI_PROFILE);
        assert_eq!(profile(selected.id), Some(selected));
        assert_eq!(for_graph(selected, &graph), selected);
        let callees = super::super::calls::NoCallees;
        assert_eq!(for_graph_with_callees(row, &graph, &callees), row);
        // Every earlier dispatcher keeps the selection it made before: rows
        // 73 to 75 and 80 never select an i386 graph.
        for earlier in [
            aarch64_pe_gaps(),
            x86_carried_load(),
            x86_float_values(),
            pe_catch_continuation(),
            x86_packed_convert(),
            native(),
        ] {
            assert_eq!(for_graph(earlier, &graph), native(), "{}", earlier.id);
        }
        // Other formats and architectures keep row 80's selection.
        graph.format = "elf".to_owned();
        assert_eq!(for_graph(row, &graph), for_graph(aarch64_pe_gaps(), &graph));
        graph.format = "pe".to_owned();
        graph.architecture = "x86_64".to_owned();
        assert_eq!(for_graph(row, &graph), for_graph(aarch64_pe_gaps(), &graph));
    }

    /// Row 85 is selected only for an ARM32 graph whose selection is the
    /// plain native row; every other graph keeps row 84's selection, and
    /// row 84 and earlier keep the native row for an ARM32 graph, so the
    /// artifacts stored under them keep their bytes.
    #[test]
    fn row_84_selects_pe_i386_graphs_with_a_direct_call() {
        use crate::x86_32_abi::tests::{block, graph};
        let row = pe_i386_import_thunks();
        assert_eq!(row.id, PE_I386_IMPORT_THUNKS_PROFILE);
        assert_eq!(row.ir_schema, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);
        assert_eq!(profile(PE_I386_IMPORT_THUNKS_PROFILE), Some(row));
        assert!(row.names_pe32_import_thunks());
        assert!(with_readable(with_call_site_evidence(row)).names_pe32_import_thunks());
        // The dispatcher after it (row 85) selects it for such a graph.
        assert!(!current().names_pe32_import_thunks());
        for earlier in [
            system_float_values(),
            pe_resource_calls(),
            i386_abi(),
            native(),
        ] {
            assert!(!earlier.names_pe32_import_thunks(), "{}", earlier.id);
        }
        // call 0x401010; ret
        let mut calls = graph(vec![block(0x401000, &[0xe8, 0x0b, 0, 0, 0, 0xc3], &[])]);
        let selected = for_graph(current(), &calls);
        assert_eq!(base_profile_id(selected.id), PE_I386_IMPORT_THUNKS_PROFILE);
        assert_eq!(profile(selected.id), Some(selected));
        assert_eq!(for_graph(selected, &calls), selected);
        assert_eq!(for_graph(row, &calls), row);
        let callees = super::super::calls::NoCallees;
        assert_eq!(for_graph_with_callees(row, &calls, &callees), row);
        // Row 83 and earlier keep row 79 for it.
        assert_eq!(for_graph(system_float_values(), &calls), i386_abi());
        // A graph without a direct call keeps row 79.
        let ret = graph(vec![block(0x401000, &[0xc3], &[])]);
        assert_eq!(for_graph(row, &ret), i386_abi());
        // Another format or architecture keeps row 83's selection.
        calls.format = "elf".to_owned();
        assert_eq!(
            for_graph(row, &calls),
            for_graph(system_float_values(), &calls)
        );
        calls.format = "pe".to_owned();
        calls.architecture = "x86_64".to_owned();
        assert_eq!(
            for_graph(row, &calls),
            for_graph(system_float_values(), &calls)
        );
    }

    #[test]
    fn row_85_selects_arm32_graphs_and_earlier_rows_keep_the_native_row() {
        let row = arm32_indirect();
        assert_eq!(row.id, ARM32_INDIRECT_PROFILE);
        assert_eq!(row.ir_schema, ARM32_INDIRECT_IR_SCHEMA_VERSION);
        assert_eq!(profile(ARM32_INDIRECT_PROFILE), Some(row));
        assert!(row.names_arm32_frame());
        assert!(with_readable(with_call_site_evidence(row)).names_arm32_frame());
        assert!(current().names_arm32_frame());
        for earlier in [
            pe_i386_import_thunks(),
            system_float_values(),
            i386_abi(),
            native(),
        ] {
            assert!(!earlier.names_arm32_frame(), "{}", earlier.id);
        }
        // bx lr, in a Thumb graph.
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.architecture = "arm".to_owned();
        graph.arm_mode = Some(crate::arm32::ArmMode::Thumb);
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("7047").unwrap();
        graph.blocks[0].instructions[0].size = 2;
        let callees = super::super::calls::NoCallees;
        for format in ["elf", "raw_firmware"] {
            graph.format = format.to_owned();
            let selected = for_graph(current(), &graph);
            assert_eq!(base_profile_id(selected.id), ARM32_INDIRECT_PROFILE);
            assert_eq!(profile(selected.id), Some(selected));
            assert_eq!(for_graph(selected, &graph), selected);
            assert_eq!(
                for_graph_with_callees(current(), &graph, &callees),
                selected
            );
            assert_eq!(for_graph(row, &graph), row);
            assert_eq!(for_graph_with_callees(row, &graph, &callees), row);
            // Row 84, the dispatcher before it, keeps the native row.
            assert_eq!(for_graph(pe_i386_import_thunks(), &graph), native());
            assert_eq!(
                for_graph_with_callees(pe_i386_import_thunks(), &graph, &callees),
                native()
            );
        }
        // A Mach-O ARM32 graph is lifted only as Thumb of the ARMv7 schema.
        graph.format = "macho".to_owned();
        assert_eq!(for_graph(row, &graph), native());
        graph.schema_version = crate::analysis::MACHO_ARMV7_THUMB_SCHEMA;
        assert_eq!(for_graph(row, &graph), row);
        graph.arm_mode = Some(crate::arm32::ArmMode::Arm);
        assert_eq!(for_graph(row, &graph), native());
        // A graph without a verified mode, or of another architecture,
        // keeps row 84's selection.
        graph.format = "elf".to_owned();
        graph.arm_mode = None;
        assert_eq!(
            for_graph(row, &graph),
            for_graph(pe_i386_import_thunks(), &graph)
        );
        graph.arm_mode = Some(crate::arm32::ArmMode::Arm);
        assert_eq!(for_graph(row, &graph), row);
        let previous =
            profile(current().id - ARM32_INDIRECT_PROFILE + PE_I386_IMPORT_THUNKS_PROFILE).unwrap();
        assert_eq!(base_profile_id(previous.id), PE_I386_IMPORT_THUNKS_PROFILE);
        assert!(!previous.names_arm32_frame());
        for architecture in ["aarch64", "x86_64", "i386", "mipsel"] {
            graph.architecture = architecture.to_owned();
            graph.arm_mode = None;
            assert_eq!(
                for_graph(row, &graph),
                for_graph(pe_i386_import_thunks(), &graph),
                "{architecture}"
            );
            // current() selects for it what the same twin of row 84
            // selects: the published dispatcher before row 85.
            assert_eq!(
                for_graph(current(), &graph),
                for_graph(previous, &graph),
                "{architecture}"
            );
        }
    }

    /// Row 80 layers over row 75: a graph without an instruction schema 60
    /// lifts gets row 75's selection, whatever its format. Ids 76 to 78
    /// name no profile.
    #[test]
    fn row_80_dispatches_over_row_75_and_unassigned_ids_have_no_profile() {
        for id in UNASSIGNED_ROWS {
            for flags in [0, READABLE_PROFILE_OFFSET, 0x1fb000, LAZY_OFFSETS] {
                assert_eq!(profile(id | flags), None, "{:#x}", id | flags);
                assert_eq!(base_profile_id(id | flags), id | flags);
            }
        }
        let row = aarch64_pe_gaps();
        assert_eq!((row.id, row.ir_schema), (80, 60));
        assert_eq!(profile(80), Some(row));
        assert_eq!(profile(SYSTEM_PROFILE_OFFSET + 80), None);
        assert!(!row.renders_xmm_values() && !row.carries_registers_through_loads());
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        for (format, architecture, bytes, flow) in [
            ("pe", "x86_64", "E800000000", "call"),
            ("pe", "x86_64", "f20f2ac1", "next"),
            ("pe", "aarch64", "1f2003d5", "next"),
            ("elf", "aarch64", "238c206e", "next"),
            ("macho", "aarch64", "238c206e", "next"),
        ] {
            graph.format = format.to_owned();
            graph.architecture = architecture.to_owned();
            graph.blocks.truncate(1);
            graph.blocks[0].instructions.truncate(1);
            let instruction = &mut graph.blocks[0].instructions[0];
            instruction.size = (bytes.len() / 2) as u32;
            instruction.bytes = crate::analysis::RecordBytes::from_hex(bytes).unwrap();
            instruction.flow = flow.to_owned().into();
            let callees = super::super::calls::NoCallees;
            assert_eq!(
                for_graph(row, &graph),
                for_graph(x86_carried_load(), &graph),
                "{format} {bytes}"
            );
            assert_eq!(
                for_graph_with_callees(row, &graph, &callees),
                for_graph_with_callees(x86_carried_load(), &graph, &callees),
            );
            let chosen = for_graph(current(), &graph);
            assert_eq!(profile(chosen.id), Some(chosen));
            assert_ne!(base_profile_id(chosen.id), AARCH64_PE_GAPS_PROFILE);
        }
    }

    #[test]
    fn rows_73_to_75_have_every_twin_and_layer_in_order() {
        assert_eq!(with_readable(pe_catch_continuation()).id, 0x2049);
        assert_eq!(with_readable(x86_float_values()).id, 0x204a);
        // Rows 73 to 75 resolve in every twin slot they have: every
        // combination of offsets but the system twin.
        for (row, catch, xmm, carried) in [
            (PE_CATCH_CONTINUATION_PROFILE, true, false, false),
            (X86_FLOAT_VALUES_PROFILE, true, true, false),
            (X86_CARRIED_LOAD_PROFILE, true, true, true),
        ] {
            for flags in 0..TWIN_COMBINATIONS as ProfileId {
                let id = row + (flags << 12);
                let slot = twin_slot(id);
                if id & SYSTEM_PROFILE_OFFSET != 0 {
                    assert_eq!(slot, None, "{id:#x}");
                    continue;
                }
                let slot = slot.unwrap_or_else(|| panic!("twin {id:#x}"));
                assert_eq!(slot.id, id);
                assert_eq!(profile(id), Some(slot));
                assert_eq!(base_profile_id(id), row);
                assert_eq!(slot.ir_schema, 48);
                assert_eq!(slot.renders_pe_catch_continuations(), catch, "{id:#x}");
                assert_eq!(slot.renders_xmm_values(), xmm, "{id:#x}");
                assert_eq!(slot.carries_registers_through_loads(), carried, "{id:#x}");
                assert!(slot.reports_unrendered_xmm_results());
                assert!(uses_darwin_stack_check_sources(id));
            }
        }
        // The predicates that held for rows 72 and 73 hold for 74 and 75.
        for row in [
            pe_catch_continuation(),
            x86_float_values(),
            x86_carried_load(),
        ] {
            assert!(signed_add_dispatch_base(with_aarch64_signed_add(row)).is_some());
            assert_eq!(
                darwin_stack_check_variant(row, native()).map(|p| p.id),
                darwin_stack_check_variant(x86_packed_convert(), native()).map(|p| p.id)
            );
            assert_eq!(
                darwin_stack_check_variant(row, macho_arc()).map(|p| p.id),
                darwin_stack_check_variant(x86_packed_convert(), macho_arc()).map(|p| p.id)
            );
        }
    }

    #[test]
    fn packed_convert_dispatch_keeps_frozen_profiles_and_checks_original_bytes() {
        use crate::ir::{Effect, LiftStatus, X86FloatOp, lift_function_for_schema};
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.architecture = "x86_64".to_owned();
        graph.format = "pe".to_owned();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        let instructions = &mut graph.blocks[0].instructions;
        instructions.truncate(1);
        instructions[0].size = 4;
        instructions[0].bytes = crate::analysis::RecordBytes::from_hex("F30FE6C8").unwrap(); // cvtdq2pd xmm1, xmm0
        instructions[0].flow = "next".into();
        instructions[0].text = "unrelated disassembly".to_owned();

        // The dispatcher of sweep profile v113 selects row 72 and today's
        // row 74; every earlier dispatcher keeps the profile it selected
        // before.
        let row = x86_packed_convert();
        assert_eq!(row.id, 72);
        assert_eq!(row.ir_schema, 48);
        assert_eq!(profile(72), Some(row));
        assert_eq!(for_graph(row, &graph), row);
        let selected = for_graph(current(), &graph);
        assert_eq!(base_profile_id(selected.id), X86_FLOAT_VALUES_PROFILE);
        assert_eq!(selected.ir_schema, 48);
        assert!(selected.is_readable() && selected.has_call_site_evidence());
        assert!(!selected.has_aarch64_signed_add());
        assert_eq!(profile(selected.id), Some(selected));
        assert_eq!(for_graph(selected, &graph), selected);
        assert_eq!(for_graph(with_readable(row), &graph), with_readable(row));
        for earlier in [
            aarch64_system_dispatch(),
            x86_vex_extract(),
            aarch64_aes_dispatch(),
            pre_ppu_condition(),
        ] {
            assert_eq!(for_graph(earlier, &graph), native(), "{}", earlier.id);
            assert_eq!(
                for_graph(with_readable(earlier), &graph),
                with_readable(native()),
                "{}",
                earlier.id
            );
        }
        assert_eq!(
            for_graph(before_readable(), &graph),
            with_call_site_evidence(native())
        );
        let callees = super::super::calls::NoCallees;
        assert_eq!(for_graph_with_callees(row, &graph, &callees), row);
        assert_eq!(
            for_graph_with_callees(aarch64_system_dispatch(), &graph, &callees),
            native()
        );

        // The lift: opaque under every earlier schema, exact under 48.
        let lifted = |schema| {
            let ir = lift_function_for_schema(&graph, schema);
            let instruction = ir.blocks[0].instructions[0].clone();
            (instruction.status, instruction.effects)
        };
        for schema in [native().ir_schema, 46, 47] {
            let (status, effects) = lifted(schema);
            assert_eq!(status, LiftStatus::Opaque, "schema {schema}");
            assert!(
                matches!(effects.as_slice(), [Effect::BoundedOpaque { registers, .. }]
                    if registers.len() == 1 && registers[0] == "xmm1"),
                "schema {schema}: {effects:?}"
            );
        }
        let (status, effects) = lifted(48);
        assert_eq!(status, LiftStatus::Exact);
        assert!(matches!(
            effects.as_slice(),
            [Effect::X86Float {
                op: X86FloatOp::PackedFromSigned,
                bits: 64,
                integer_bits: Some(32),
                ..
            }]
        ));

        // A graph with a VEX extraction and a packed conversion moves from
        // row 69 to row 72, which lifts both.
        let mut both = graph.clone();
        let mut extract = both.blocks[0].instructions[0].clone();
        extract.address += 4;
        extract.bytes = crate::analysis::RecordBytes::from_hex("c5f97ec0").unwrap(); // vmovd eax, xmm0
        both.blocks[0].instructions.push(extract);
        assert_eq!(for_graph(x86_vex_extract(), &both), x86_vex_extract());
        assert_eq!(for_graph(row, &both), row);
        let ir = lift_function_for_schema(&both, 48);
        assert!(
            ir.blocks[0]
                .instructions
                .iter()
                .all(|instruction| instruction.status == LiftStatus::Exact)
        );

        // No packed conversion: the earlier selection, unchanged.
        for bytes in [
            "f30f5ae5", // cvtss2sd xmm4, xmm5: lifted since schema 33
            "c5fae6e5", // vcvtdq2pd xmm4, xmm5: VEX, not lifted
            "0f2ac800", // cvtpi2ps xmm1, mm0 and a stray byte: does not decode whole
            "0f58c890", // addps xmm1, xmm0; the record is one byte too long
        ] {
            graph.blocks[0].instructions[0].bytes =
                crate::analysis::RecordBytes::from_hex(bytes).unwrap();
            assert_eq!(for_graph(row, &graph), native(), "{bytes}");
            assert_eq!(
                for_graph(with_readable(row), &graph),
                for_graph(with_readable(aarch64_system_dispatch()), &graph),
                "{bytes}"
            );
        }
        // An instruction that names XMM0 to XMM3 first selects the row
        // too: it reports a floating-point result the text does not show.
        for (bytes, selected) in [
            ("f20f2ac1", true),  // cvtsi2sd xmm0, ecx
            ("f30f5ac8", true),  // cvtss2sd xmm1, xmm0
            ("c5fae6c8", true),  // vcvtdq2pd xmm1, xmm0
            ("c5fc28d9", true),  // vmovaps ymm3, ymm1
            ("f20f2ae1", false), // cvtsi2sd xmm4, ecx
            ("f20f2cc8", false), // cvttsd2si ecx, xmm0
            ("f30f1101", false), // movss [rcx], xmm0
        ] {
            graph.blocks[0].instructions[0].bytes =
                crate::analysis::RecordBytes::from_hex(bytes).unwrap();
            let expected = if selected { row } else { native() };
            assert_eq!(for_graph(row, &graph), expected, "{bytes}");
            assert_eq!(for_graph(aarch64_system_dispatch(), &graph), native());
            let chosen = for_graph(current(), &graph);
            assert_eq!(chosen.reports_unrendered_xmm_results(), selected, "{bytes}");
        }
        assert!(!native().reports_unrendered_xmm_results());
        assert!(!x86_vex_extract().reports_unrendered_xmm_results());
        assert!(!aarch64_system_dispatch().reports_unrendered_xmm_results());
        assert!(with_readable(row).reports_unrendered_xmm_results());
        assert!(!with_readable(row).renders_xmm_values());
        // Other formats and architectures keep their earlier profile.
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("f30fe6c8").unwrap();
        assert_eq!(for_graph(row, &graph), row);
        graph.format = "elf".to_owned();
        assert_eq!(for_graph(row, &graph), native());
        graph.format = "pe".to_owned();
        graph.blocks[0].instructions[0].flow = "invalid".into();
        assert_eq!(for_graph(row, &graph), native());
    }

    #[test]
    fn aarch64_vector_dispatch_requires_ordinary_elf_and_valid_original_bytes() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.blocks.truncate(1);
        graph.blocks[0].instructions.truncate(1);
        graph.format = "elf".to_owned();
        let select =
            |graph: &crate::analysis::FunctionGraph| for_graph(aarch64_vector_compare_add(), graph);
        let instruction = &mut graph.blocks[0].instructions[0];
        instruction.address = 0x1000;
        instruction.size = 4;
        instruction.flow = "next".into();
        instruction.text = "unrelated disassembly".to_owned();
        instruction.bytes = crate::analysis::RecordBytes::from_hex("238c206E").unwrap(); // register CMEQ
        assert_eq!(select(&graph), aarch64_vector_compare_add());
        assert_eq!(for_graph(pre_ppu_condition(), &graph), native());

        graph.format = "macho".to_owned();
        assert_eq!(select(&graph), native());
        graph.format = "elf".to_owned();
        graph.architecture = "aarch64_ilp32".to_owned();
        assert_eq!(select(&graph), native());
        graph.architecture = "aarch64".to_owned();

        graph.blocks[0].instructions[0].flow = "invalid".into();
        assert_eq!(select(&graph), native());
        graph.blocks[0].instructions[0].flow = "next".into();
        graph.blocks[0].instructions[0].address = 0x1001;
        assert_eq!(select(&graph), native());
        graph.blocks[0].instructions[0].address = 0x1000;
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("c58ce72e").unwrap(); // reserved 1D
        assert_eq!(select(&graph), native());
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("a0423bd5").unwrap(); // DIT
        assert_eq!(select(&graph), aarch64_dit());
    }

    #[test]
    fn aarch64_aes_dispatch_keeps_older_profile_selection() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        graph.blocks[0].instructions.truncate(1);
        let instruction = &mut graph.blocks[0].instructions[0];
        instruction.address = 0x1000;
        instruction.size = 4;
        instruction.flow = "next".into();
        instruction.bytes = crate::analysis::RecordBytes::from_hex("238c206e").unwrap();
        let mut aes = instruction.clone();
        aes.address = 0x1004;
        aes.bytes = crate::analysis::RecordBytes::from_hex("4048284e").unwrap();
        graph.blocks[0].instructions.push(aes);
        for (format, old_id, new_id) in [
            (
                "elf",
                AARCH64_VECTOR_COMPARE_ADD_PROFILE,
                AARCH64_AES_PROFILE,
            ),
            (
                "macho",
                MACHO_VECTOR_COMPARE_ADD_PROFILE,
                MACHO_AARCH64_AES_PROFILE,
            ),
        ] {
            graph.format = format.to_owned();
            assert_eq!(
                for_graph(macho_darwin_stack_check_x12_dispatch(), &graph).id,
                old_id
            );
            let selected = for_graph(before_readable(), &graph);
            assert_eq!(base_profile_id(selected.id), new_id);
            assert!(selected.has_call_site_evidence());
            assert_eq!(selected.ir_schema, AARCH64_AES_IR_SCHEMA_VERSION);
        }
        graph.call_targets.push(0x2000);
        assert_eq!(
            for_graph(aarch64_aes_dispatch(), &graph),
            for_graph(macho_darwin_stack_check_x12_dispatch(), &graph)
        );
        graph.call_targets.clear();
        graph.blocks[0].instructions[1].flow = "invalid".into();
        assert_eq!(
            for_graph(aarch64_aes_dispatch(), &graph).id,
            MACHO_VECTOR_COMPARE_ADD_PROFILE
        );
    }

    #[test]
    fn macho_vector_dispatch_preserves_call_dit_and_cleanup_profiles() {
        use crate::decompile::calls::{CalleeSource, ObjcArcRegister};

        struct ArcImport;
        impl CalleeSource for ArcImport {
            fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
                (address == 0x9000)
                    .then(|| ObjcArcRegister::from_symbol("_objc_retain_x2"))
                    .flatten()
            }
        }

        let mut graph = super::super::macho_cleanup::tests::fixture();
        let cleanup = graph.exception_cleanup.take();
        graph.call_targets.clear();
        let instruction = &mut graph.blocks[0].instructions[0];
        instruction.bytes = crate::analysis::RecordBytes::from_hex("238c206e").unwrap(); // register CMEQ
        instruction.flow = "next".into();
        // The dispatcher `current()` used before IR schema 47; `current()`
        // selects the same profile, or its system twin when schema 47 lifts
        // an instruction the selected profile's schema leaves opaque.
        let selected = |graph: &crate::analysis::FunctionGraph| {
            let earlier = for_graph_with_callees(before_readable(), graph, &ArcImport);
            let now = without_readable(for_graph_with_callees(current(), graph, &ArcImport));
            // current() selects row 83 over a plain AArch64 selection (the
            // native row, the DIT row, the vector compare-add row); its
            // schema 60 includes the earlier lift. Every other selection,
            // such as an ARC or cleanup row, is kept.
            let plain = matches!(
                base_profile_id(earlier.id),
                MIPS_O32_PROFILE
                    | AARCH64_DIT_PROFILE
                    | AARCH64_VECTOR_COMPARE_ADD_PROFILE
                    | AARCH64_AES_PROFILE
                    | AARCH64_PE_GAPS_PROFILE
            );
            if plain {
                assert_eq!(
                    base_profile_id(now.id),
                    SYSTEM_FLOAT_VALUES_PROFILE,
                    "{}",
                    graph.format
                );
                assert_eq!(now.ir_schema, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);
            } else {
                assert_eq!(base_profile_id(now.id), base_profile_id(earlier.id));
                assert_eq!(
                    is_system_twin(now.id),
                    earlier.ir_schema < AARCH64_VECTOR_COMPARE_ADD_IR_SCHEMA_VERSION
                );
            }
            earlier
        };
        let archived = |graph: &crate::analysis::FunctionGraph| {
            for_graph_with_callees(macho_arc(), graph, &ArcImport)
        };
        assert_eq!(
            selected(&graph),
            with_call_site_evidence(macho_vector_compare_add())
        );
        assert_eq!(archived(&graph), native());

        let mut indirect_call = graph.blocks[0].instructions[0].clone();
        indirect_call.address += 4;
        indirect_call.bytes = crate::analysis::RecordBytes::from_hex("00003fd6").unwrap(); // blr x0
        indirect_call.flow = "indirect_call".into();
        graph.blocks[0].instructions.push(indirect_call);
        assert_eq!(selected(&graph), with_call_site_evidence(native()));
        graph.blocks[0].instructions.pop();

        graph.call_targets.push(0x9000);
        assert_eq!(archived(&graph).id, MACHO_ARC_PROFILE);
        assert_eq!(selected(&graph), with_call_site_evidence(archived(&graph)));
        graph.exception_cleanup = cleanup;
        assert_eq!(archived(&graph).id, MACHO_ARC_CLEANUP_PROFILE);
        assert_eq!(selected(&graph), with_call_site_evidence(archived(&graph)));

        let mut dit = graph.blocks[0].instructions[0].clone();
        dit.address += 4;
        dit.bytes = crate::analysis::RecordBytes::from_hex("a0423bd5").unwrap(); // MRS X0, DIT
        graph.blocks[0].instructions.push(dit);
        assert_eq!(archived(&graph), macho_arc());
        assert_eq!(selected(&graph), with_call_site_evidence(archived(&graph)));

        graph.call_targets.clear();
        graph.exception_cleanup = None;
        assert_eq!(archived(&graph), aarch64_dit());
        // current() selects row 83 over the plain AArch64 DIT row (its
        // schema 60 lifts the DIT read), so the system twin of the earlier
        // selection is not what it keeps.
        let now = without_readable(for_graph_with_callees(current(), &graph, &ArcImport));
        assert_eq!(base_profile_id(now.id), SYSTEM_FLOAT_VALUES_PROFILE);
        assert_eq!(now.ir_schema, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);
        assert!(now.has_call_site_evidence());
    }

    #[test]
    fn macho_cleanup_dispatch_preserves_the_requested_document_schema() {
        assert_eq!(macho_cleanup_schema(native().id), None);
        for (schema, without_dit, with_dit) in [
            (1, MACHO_CLEANUP_PROFILE, MACHO_CLEANUP_DIT_PROFILE),
            (
                2,
                MACHO_CLEANUP_MEMORY_PROFILE,
                MACHO_CLEANUP_MEMORY_DIT_PROFILE,
            ),
            (
                3,
                MACHO_CLEANUP_BRANCH_PROFILE,
                MACHO_CLEANUP_BRANCH_DIT_PROFILE,
            ),
        ] {
            let without_dit = profile(without_dit).unwrap();
            let with_dit = profile(with_dit).unwrap();
            assert_eq!(macho_cleanup_schema(without_dit.id), Some(schema));
            assert_eq!(macho_cleanup_schema(with_dit.id), Some(schema));
            assert_eq!(ordinary_for_macho_cleanup(without_dit.id), Some(native()));
            assert_eq!(ordinary_for_macho_cleanup(with_dit.id), Some(aarch64_dit()));
            assert_eq!(without_dit.ir_schema, native().ir_schema);
            assert_eq!(with_dit.ir_schema, aarch64_dit().ir_schema);

            let mut graph = super::super::macho_cleanup::tests::fixture();
            assert_eq!(for_graph(with_dit, &graph), without_dit);
            assert_eq!(for_graph(without_dit, &graph), without_dit);

            let cleanup = graph.exception_cleanup.take();
            assert_eq!(for_graph(with_dit, &graph), native());
            let instruction = &mut graph.blocks[0].instructions[0];
            instruction.bytes = crate::analysis::RecordBytes::from_hex("a0423bd5").unwrap(); // MRS X0, DIT
            instruction.flow = "next".into();
            assert_eq!(for_graph(with_dit, &graph), aarch64_dit());

            graph.exception_cleanup = cleanup;
            assert_eq!(for_graph(with_dit, &graph), with_dit);
        }
    }

    #[test]
    fn aarch64_system_twins_keep_the_base_behaviour_and_lift_with_schema_47() {
        let mut graph = super::super::macho_cleanup::tests::fixture();
        graph.exception_cleanup = None;
        graph.call_targets.clear();
        graph.blocks.truncate(1);
        graph.blocks[0].instructions.truncate(1);
        let instruction = &mut graph.blocks[0].instructions[0];
        instruction.address = 0x1000;
        instruction.size = 4;
        instruction.flow = "next".into();
        instruction.bytes = crate::analysis::RecordBytes::from_hex("238c206e").unwrap(); // register CMEQ
        for format in ["elf", "macho"] {
            graph.format = format.to_owned();
            let selected = without_readable(for_graph(before_objc_messages(), &graph));
            if format == "elf" {
                // Row 83 supersedes the dispatcher's earlier selection for a
                // plain AArch64 ELF graph; its schema 60 lifts the system
                // instruction the earlier row left opaque.
                assert_eq!(base_profile_id(selected.id), SYSTEM_FLOAT_VALUES_PROFILE);
                assert_eq!(selected.ir_schema, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);
            } else {
                // Without a system instruction: the earlier selection,
                // unchanged.
                assert_eq!(
                    selected,
                    with_qualified_abi_header(with_terminal_noreturn_abi(with_objc_arc_contracts(
                        with_explicit_call_arguments(for_graph(
                            with_call_site_evidence(x86_vex_extract()),
                            &graph,
                        ))
                    )))
                );
            }
            assert_eq!(
                for_graph(macho_aarch64_system_dispatch(), &graph),
                for_graph(macho_darwin_stack_check_x12_dispatch(), &graph)
            );
        }
        let mut mrs = graph.blocks[0].instructions[0].clone();
        mrs.address = 0x1004;
        mrs.bytes = crate::analysis::RecordBytes::from_hex("81d038d5").unwrap(); // mrs x1, tpidr_el1
        graph.blocks[0].instructions.push(mrs);
        for format in ["elf", "macho"] {
            graph.format = format.to_owned();
            let earlier = for_graph(with_call_site_evidence(x86_vex_extract()), &graph);
            let selected = without_readable(for_graph(before_objc_messages(), &graph));
            assert_ne!(selected, earlier);
            assert!(selected.has_call_site_evidence());
            assert_eq!(
                selected.passes,
                earlier
                    .passes
                    .union(PassSet::EXPLICIT_CALL_ARGUMENTS)
                    .union(PassSet::OBJC_ARC_CONTRACTS)
                    .union(PassSet::TERMINAL_NORETURN_ABI)
                    .union(PassSet::QUALIFIED_ABI_HEADER)
            );
            assert_eq!(profile(selected.id), Some(selected));
            assert_eq!(with_call_site_evidence(selected), selected);
            let plain = without_call_site_evidence(selected).expect("plain twin");
            assert!(!plain.has_call_site_evidence());
            assert_eq!(with_call_site_evidence(plain), selected);
            // A twin is terminal: selecting again keeps it.
            assert_eq!(for_graph(selected, &graph), selected);
            if format == "elf" {
                // Row 83 supersedes the system twin and lifts the system
                // instruction with schema 60.
                assert_eq!(selected.ir_schema, AARCH64_PE_GAPS_IR_SCHEMA_VERSION);
                assert_eq!(base_profile_id(selected.id), SYSTEM_FLOAT_VALUES_PROFILE);
                assert!(!is_system_twin(plain.id));
            } else {
                // The Mach-O graph keeps its cleanup selection and its
                // schema 47 system twin.
                assert_eq!(selected.ir_schema, AARCH64_SYSTEM_IR_SCHEMA_VERSION);
                assert_eq!(base_profile_id(selected.id), base_profile_id(earlier.id));
                assert!(is_system_twin(plain.id));
            }
            let macho = for_graph(macho_aarch64_system_dispatch(), &graph);
            assert_eq!(
                base_profile_id(macho.id),
                for_graph(macho_darwin_stack_check_x12_dispatch(), &graph).id
            );
            assert_eq!(macho.ir_schema, AARCH64_SYSTEM_IR_SCHEMA_VERSION);
        }
        // An undecodable record, or another architecture, keeps the base.
        graph.blocks[0].instructions[1].flow = "invalid".into();
        assert_eq!(
            without_readable(for_graph(before_objc_messages(), &graph)),
            with_qualified_abi_header(with_terminal_noreturn_abi(with_objc_arc_contracts(
                with_explicit_call_arguments(for_graph(
                    with_call_site_evidence(x86_vex_extract()),
                    &graph,
                ))
            )))
        );
        graph.blocks[0].instructions[1].flow = "next".into();
        graph.architecture = "x86_64".to_owned();
        assert!(!is_system_twin(
            without_readable(for_graph(before_objc_messages(), &graph)).id
        ));
        // Every twin id is unique and round-trips.
        for row in NATIVE.iter() {
            let twin = &TWINS[4][(row.id - NATIVE_HIR_PROFILE) as usize];
            assert_eq!(twin.id, row.id + 0x4000);
            let readable = with_readable(with_call_site_evidence(twin));
            assert_eq!(readable.id, row.id + 0x7000);
            assert!(readable.is_readable() && is_system_twin(readable.id));
            assert_eq!(without_readable(readable), with_call_site_evidence(twin));
            assert_eq!(base_profile_id(twin.id), row.id);
            assert_eq!(profile(twin.id), Some(twin));
            let evidence = with_call_site_evidence(twin);
            assert_eq!(base_profile_id(evidence.id), row.id);
            assert_eq!(profile(evidence.id), Some(evidence));
            assert_eq!(evidence.ir_schema, AARCH64_SYSTEM_IR_SCHEMA_VERSION);
        }
    }
}
