# DOS MZ programs

Zword opens plain DOS `.exe` programs (an MZ header with no NE, LE, LX or PE
part) as an image. It follows their real-mode 16-bit code from the entry
point, through near and far calls, and prints pseudocode with the same 16-bit
lift as [NE modules](ne-16bit.md).

## Addresses

The program is placed at paragraph `0x1000`, and `segment:offset` is the
address `(segment << 16) | offset`:

> `1234:0010` is `0x12340010`

Ghidra loads DOS programs at the same paragraph, so `segment:offset` pairs
match when it splits the segments at the same bases. The image reports format
`mz` and architecture `x86_16`.

## Code and data

An MZ header names no segments. It lists the places that hold a segment number
the DOS loader adjusts, and Zword infers the segments from those numbers:

1. Each relocated segment number, and the entry's CS, is a segment base. A
   segment runs to the end of the paragraph the next base starts in, at most
   64 KiB. Linkers pack segments without padding, so neighbours can share up to
   15 bytes.
2. The entry's segment is code. A segment that a relocated far call or jump in
   a code segment leads to is code too.
3. A far call to a jump slot does not count: a `jmp far`, or zero bytes, in the
   segment the startup code loads first into `ds` or `ss`. Programs fill in
   such slots when they load an overlay. The functions behind an empty slot are
   unknown. A slot whose jump is relocated is followed to its target. The call
   keeps the address of the slot in both cases.
4. Every other segment is data. It is mapped, but not executable.

A data table is therefore never decoded as a function because its bytes look
like instructions, and `--assume-entry` refuses an address inside it.

## Control flow

- **Far calls and jumps** with a relocated pointer go to their target. The
  target is a function start, and `xrefs` lists the call.
- **Switches.** Two Borland C forms are recovered. The dense one compares `bx`
  with the highest case and jumps through `cs:[bx + table]`. The sparse one
  searches a list of case values with `loop` and jumps through the targets
  after it. The number of rows comes from the code, never from a guess, and the
  table and all targets must lie in the code segment. Pseudocode shows a dense
  switch as `switch`. A sparse one keeps its case bodies under labels, and the
  graph's table evidence holds its case values (`index_remap`).
- **Interrupts** return to the next instruction, except `int 20h`, `int 27h`
  and the `int 21h` functions 4Ch and 31h, which end the program, and
  `int 34h` to `3Fh`, which the floating-point emulator and overlay managers
  follow with data. Their effects are not modelled.

## Strings and data

`find-string` (MCP `find_string`) finds text and the functions that use it, and
`xrefs` lists the uses of a data address. 16-bit code names data by an offset
in a segment, so Zword reports an address only where the code joins the two:

- a memory operand at a fixed offset, such as `mov ax, [1234h]`
- a far pointer that is pushed, such as `push ds; push 1234h`
- the pointer in `ds:dx` of a DOS service (`int 21h`) that takes one, where the
  code loads `ah` and `dx` with numbers
- a far pointer set in two registers or two neighbouring words of memory by
  consecutive instructions

The segment comes from a relocated segment number, or from `ds`. Zword takes
the program's data segment from the first load of `ds` at the entry point, or
else from the most frequent one, and assumes that `ds` holds it at the start of
each function. All of these references are inferred:

- A function that runs with its caller's `ds`, as assembly routines can, gets
  addresses in the wrong segment.
- Other near pointers (`push 1234h` alone) are not reported, because they look like
  any other number. Neither are far pointers stored in data, such as tables of
  strings. A string with no function listed can therefore be in use.
- Text in the characters of an old code page is split at each character
  outside ASCII. Search for a part without one.

## `.COM` programs

A `.COM` file is a bare copy of memory without a header or signature, so Zword
cannot recognize one, and `inspect` reports it as `unknown`. `zword wrap-com`
(MCP `wrap_com_program`) writes it as an MZ program that starts the same way,
to analyze in its place:

> offset `0100` of the program is `0x0ff00100`

- Code and data share one segment, which is executable. Discovery follows the
  code from the entry point, but `--assume-entry` cannot refuse an address in
  data.
- File offsets are those of the MZ file, 32 bytes more than in the `.COM` file.
- A packed `.COM` program shows its unpacker only. `unpack-dos` does not support
  the `.COM` variants of the packers.
- A file with an MZ header is refused, whatever its name. DOS runs it as an
  `.EXE` program too, so open it directly.

## Packed programs

A packed program holds only its unpacker as code. `inspect` then reports the
packer in `dos_packer`, and `zword unpack-dos` (MCP `unpack_dos_program`)
writes the original program as a new MZ file, to analyze in its place:

| Packer | Supported | Refused |
| --- | --- | --- |
| EXEPACK | headers of 16 and 18 bytes | other header sizes are not recognized |
| PKLITE | 1.00 to 1.15, small and large programs | extra compression, 1.20 and later |

The data is decoded directly and no code of the program runs. The decoded
program must agree with what the packer stored about it: for PKLITE the
original header, with its image size, relocation count and registers, and for
EXEPACK the sizes. Otherwise the program is refused.

Data after the packed program image, such as overlays, is not copied.
`trailing_bytes` gives its size.

## Limits

- A segment that only pointers lead to stays data, and its code is not
  analysed. A function in a code segment that only a pointer reaches is not a
  start; use `--assume-entry`.
- A far call in the first paragraph of a data segment, shared with the code
  segment before it, has no target: the bytes could be either.
- Switches of other compilers stay unresolved, such as the Microsoft C form
  (`shl ax, 1; xchg ax, bx; jmp cs:[bx + table]`). The function is `partial`.
- A program with one segment for code and data has no boundary between them.
- Programs packed with anything but the variants under
  [Packed programs](#packed-programs), such as LZEXE or DIET, show their
  unpacker only. An image with fewer than four relocations carries a warning.
- Overlays and other data after the program image are not mapped. A warning
  gives their size.
- LE programs such as those of DOS/4GW, and device drivers without an MZ header
  (`.SYS`), are not supported.
- `retf`, string instructions and the other forms listed for
  [NE](ne-16bit.md#lifting) are explicit unsupported effects, so most functions
  that are called far are `partial`.

## Usage

```bash
zword inspect PROGRAM.EXE                 # segments, code and data
zword unpack-dos PROGRAM.EXE              # the original of a packed program
zword wrap-com PROGRAM.COM                # an MZ program from a .COM file
zword decompile --entry PROGRAM.EXE       # the entry point
zword decompile PROGRAM.EXE 0x12340010    # 1234:0010
zword xrefs PROGRAM.EXE 0x12340010        # its callers
zword find-string PROGRAM.EXE .DAT        # file names and their users
```
