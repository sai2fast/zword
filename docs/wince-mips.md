# Windows CE MIPS

PE32 images with machine R4000 (0x0166) and subsystem Windows CE GUI (9)
use the little-endian MIPS32 decoder and delay-slot traversal. Integer and
pointer arguments use the O32 model. The lifter leaves the incoming value
of t9 unknown. Floating-point arguments and aggregate passing need separate
validation.

Discovery reads the PE exception directory as 20-byte records containing
absolute virtual addresses. It checks instruction alignment, executable
file-backed spans and prologue ends. These records seed function starts.
They do not restrict traversal to the recorded end address.

Run `cargo test --locked --test wince_mips` for synthetic PE32 fixtures.
No vendor SDK or application binaries are required.

## Indirect transfers and lifting

A call through the import address table keeps its slot identity when all
observed paths agree. Other pointer loads can describe the origin of an
indirect call without assigning a target. The analysis accounts for register
writes in delay slots and invalidates volatile facts across calls.

The inline switch reader checks signed byte and halfword offsets, guards,
mapped table bytes and control flow into the dispatch. The renderer evaluates
each index against the recorded bytes. Tables whose bound depends on the
caller retain an explicit assumption and partial status in general analysis.

Paired unaligned loads and stores model ordinary memory. Device side effects,
concurrent modifications and fault ordering are outside this model.
Checked word division preserves the explicit trap paths. An unchecked
exceptional divisor still requires a diagnostic.
