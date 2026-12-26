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
