# DOS programs

Zword opens plain DOS programs: `.EXE` files with an MZ header and no newer one behind it, and, if you say so, `.COM` files. It finds their functions, prints pseudocode for 16-bit code, and names the DOS services they call. This is a first version. Most functions that call something are `partial`, and the text says at each place what is not known.

It was tried on 124 programs of FreeDOS and other free software, among them output of Open Watcom, Turbo C and C++, Turbo Pascal, and programs written in assembly. 34 are packed and were refused with the name of the packer. The other 90 opened, with about 9,600 functions: 376 are `complete` and all others `partial`, most of them because they call something. No program took more than 4 seconds or 62 MB. 116 of the `complete` functions and 75 of the `partial` ones were read against the machine code, a few of the longest partial ones only at their beginning; six functions were also compared with their source. The reading found three mistakes, which are fixed. Two of the 116 `complete` functions had the first one: a `return;` that did not say that AX stays as the function received it. The other two were in `partial` texts: the name of an unknown value where two paths meet, and the start of a function that saves registers before `push bp`.

## Use

```sh
zword inspect game.exe                 # header, segments, where each one comes from
zword unpack-dos game.exe              # the original of a packed program
zword functions game.exe
zword decompile game.exe 0x10000000    # one function
zword find-string game.exe "Hello"
zword sweep-export game.exe --output game.tsv
```

An `.EXE` file needs no options. A `.COM` file has no header, so nothing in it says what it is, and Zword never guesses it. Declare it, then use the `binary_id` of the answer like a file:

```sh
zword firmware select tool.com --arch com
```

Over MCP it is `apple_firmware` with `operation: "select"` and `arch: "com"`. A `.COM` file is one segment of 64 KiB, is entered at offset 0x100, and holds at most 65,278 bytes. A file that starts with `MZ` is refused here, because DOS follows that header whatever the file is called.

## Addresses

A DOS address is a segment and an offset. Zword writes both as one number:

> `segment:offset` is the address `(segment << 16) | offset`

The segment is that of the load image plus 0x1000: segment 0 of the file is 0x1000, and an entry at `0000:0000` is the address 0x10000000. DOS picks the real load segment only when it runs the program, so 0x1000 is Zword's choice. It keeps addresses apart from plain 16-bit numbers. A constant that a relocation turns into a segment is shown with this choice in it, and the text says so.

A `.COM` file follows the same rule. Its first byte is at 0x0ff00100, the entry.

The same byte has many `segment:offset` names. Zword knows a segment from the entry (CS), the stack (SS) and the words that the relocation table names, and gives every function one address: the one in the segment it is called in.

## What is read

- **Header:** every field that places the program, the relocation table and the entry. A damaged header is refused with the reason.
- **Far calls and jumps** whose segment a relocation patches. If none does, the target is not known, and the text says so.
- **Calls:** near and far, and `push cs` with a near call to a function that returns far. Where all returns of the called function take the same number of bytes off the stack, the caller goes on from there, and the text says so. A call of the next instruction, with which code finds its own address, is shown as the push it is.
- **Returns:** Zword follows the stack of each function. A return where the top of the stack is not known to be the return address is not shown as a return.
- **Arithmetic:** as a 286 or later processor does it: an 8086 pushes another value for `push sp` and does not cut shift counts to 5 bits. `mul`, `imul`, `div`, `idiv`, rotates, shifts, `loop`, `loope`, `loopne` and `jcxz`. A function that divides is `partial`: a divisor of 0, or a quotient that does not fit, raises interrupt 0, and the text only says so.
- **String instructions:** one without a repeat prefix is a plain load, store or comparison where the function itself set the direction flag. Every other one is shown as one operation, such as `__rep_movsb(…)`, with the registers it takes.
- **Jump slots:** programs with overlays call through far jumps in their data segment, which they fill in at run time. A far call to such a slot (`jmp far`, or zero bytes, in the segment the startup code loads first into DS or SS) does not make that segment code. If a relocation patches the slot's jump, its target is a function. The functions behind an empty slot are unknown. The call keeps the address of the slot in both cases.
- **`switch` tables** of Borland C, in both of its forms. The dense one compares `bx` with the highest case and jumps through `cs:[bx + table]`; it is shown as `switch`. The sparse one searches a list of case values with `loop`; its case bodies are shown under labels, and the graph's table evidence holds the values (`index_remap`). The number of rows comes from the code, never from a guess, and the table and all targets must lie in the code segment.
- **DOS services:** `int 21h` has the name of its service where AH is a proven constant: `__int_21h_open(…)`. Three services and `int 20h` end the program, and a function ends there.

## Strings and data

`find-string` lists the functions that use a string, and `xrefs` the uses of a data address. 16-bit code names data by an offset in a segment, so Zword reports an address only where the code joins the two:

- a memory operand at a fixed offset, such as `mov ax, [1234h]`
- a far pointer that is pushed, such as `push ds; push 1234h`
- the pointer in `ds:dx` of a DOS service (`int 21h`) that takes one, where the code loads AH and DX with numbers
- a far pointer set in two registers or two neighbouring words of memory by consecutive instructions

The segment comes from a relocated segment number, or from DS. Zword takes the program's data segment from the first load of DS at the entry, or else from the most frequent one, and assumes that DS holds it at the start of each function. In a `.COM` program it is the only segment. All of these references are inferred:

- A function that runs with its caller's DS, as assembly routines can, gets addresses in the wrong segment.
- Other near pointers (`push 1234h` alone) are not reported, because they look like any other number. Neither are far pointers stored in data, such as tables of strings. A string with no function listed can therefore be in use.
- Text in the characters of an old code page is split at each character outside ASCII. Search for a part without one.

## Results and calls

DOS has no common calling convention. A function is shown without parameters: what it reads from the stack reads as `*(uint16_t*)(sp + 2)`, counted from SP at the entry, and a register it reads before it sets it has the register's name. Zword shows AX as the result of a function that sets it. Every return of such a function then says what AX holds there: `return ax;` where it is as the function received it, and `return unknown_ax_10002fdd;` where a call left it. A value that the function leaves in another register is named behind the return; the function is then `partial`, because nothing says whether the caller reads it. It is also `partial` if it returns with the flags of a comparison, or a carry or direction flag it set, that nothing in it reads. Flags that other arithmetic leaves are not mentioned.

A function can be `complete` although it stores through a pointer: such a store is taken not to reach the return address or a register the function saved. Where it goes into the stack segment, the function is `partial` and says so.

A call is taken to change every register but BP, SP and SS, the flags and all memory. So a function with a call is always `partial`, and the text states what was assumed. After a documented service of DOS only AX, the registers the service returns something in, the flags and memory count as changed.

A register nobody knows the value of has the name of the place that left it so, such as `unknown_ax_10002fdd` behind the call at that address. Where paths with different unknown values meet, the name lists the places: `unknown_ax_10002fdd_or_10002ffa`.

## Refused or only named

| File or code | Answer |
| --- | --- |
| Packed with UPX, EXEPACK, PKLITE, LZEXE or DIET | refused, with the name of the packer: the program's own code is there only after it unpacked itself. Unpack it first; for EXEPACK and PKLITE, [Zword can](#packed-programs) |
| Bytes after the load image: overlays, another program, the program behind a DOS extender | named in the warnings, not read |
| `int 34h` to `int 3dh` | calls of a floating-point emulator, whose operands follow the interrupt. The function ends there, `partial` |
| `int 3fh` | the overlay manager. The function ends there, `partial` |
| PE, NE, LE and LX files | not plain DOS programs. They are recognized as before, and their DOS stub is not analysed |

## Packed programs

`inspect` reports a packer Zword can undo in `dos_packer`, and `zword unpack-dos` (MCP `unpack_dos_program`) writes the original program as a new MZ file, to analyze in its place:

| Packer | Supported | Refused |
| --- | --- | --- |
| EXEPACK | headers of 16 and 18 bytes | other header sizes |
| PKLITE | 1.00 to 1.15, small and large programs | extra compression, 1.20 and later |

The data is decoded directly and no code of the program runs. The decoded program must agree with what the packer stored about it: for PKLITE the original header, with its image size, relocation count and registers, and for EXEPACK the sizes. Otherwise it is refused. Packed `.COM` programs are not supported.

Data after the packed program image, such as overlays, is not copied. `trailing_bytes` gives its size.

## Limits

- The first string of a segment also lists the places that load the segment.
- Functions are found from the entry, by calls and jumps, and by the usual start of a function. One that only a table or a pointer leads to can be missing.
- In a file whose near calls lead to more than 32,768 different places, which no real program has, the called places are not listed as functions, and a warning says so. One can still be analyzed by its address.
- `switch` tables of other compilers are not resolved, such as the Microsoft C form (`shl ax, 1; xchg ax, bx; jmp cs:[bx + table]`).
- A `ret` in the entry function of an `.EXE` is shown as a return, although DOS leaves no address there. In a `.COM` file it ends the program.
- Calls show no arguments, and the result of a call is not followed into the caller.
- Named, but not translated: access to I/O ports, `cli` and `sti`, decimal arithmetic, the flags as a word (`pushf`, `popf`, `lahf`), `iret`, x87 instructions and 32-bit registers.
- Other packers are not recognized. The code found is then that of the unpacker.
