@ Functions whose R0 at the return is left over, and what follows their calls.
@ Each `x` is called by `c_x` alone. After the calls of the `u_` functions
@ nobody can take a result; one thing stands against that of each `n_` one.
@ See README.md.
        .syntax unified
        .cpu cortex-m4
        .thumb
#ifdef __ARM_PCS_VFP
        .eabi_attribute Tag_ABI_VFP_args, 1
#endif
        .text
        .macro FN name
        .globl \name
        .type \name, %function
        .thumb_func
        .p2align 2
\name:
        .endm
        .macro END name
        .size \name, .-\name
        .endm
@ void x(unsigned *p, unsigned v) { p[1] = v; }
        .macro LEAVES name
FN \name
        adds r0, #4
        str r1, [r0]
        bx lr
END \name
        .endm
@ The caller of a function, up to and with the call.
        .macro CALLS name
FN c_\name
        push {r4, lr}
        mov r4, r0
        bl \name
        .endm
        .macro GONE
        movs r0, #0
        movs r1, #0
        movs r2, #0
        .endm
        .macro BACK name
        str r0, [r4]
        pop {r4, pc}
END c_\name
        .endm
@ A function with that body and a caller that overwrites the registers.
        .macro UNREAD name
LEAVES \name
CALLS \name
        GONE
BACK \name
        .endm

@ In front, so that no address ends in the small numbers the code uses.
FN other
        str r1, [r0]
        bx lr
END other
        .p2align 6

UNREAD u_plain
LEAVES u_paths
CALLS u_paths
        cbz r4, 1f
        movs r0, #1
        ldr r1, [r4]
        b 2f
1:      movs r1, #0
        movs r0, #3
2:      str r1, [r4]
BACK u_paths
UNREAD u_twice
FN c2_u_twice
        push {r4, lr}
        bl u_twice
        GONE
        pop {r4, pc}
END c2_u_twice
@ It jumps to its own start.
FN u_loop
        adds r0, #4
        str r1, [r0]
        subs r1, #1
        bne u_loop
        bx lr
END u_loop
CALLS u_loop
        GONE
BACK u_loop

@ What the caller does.
LEAVES n_uncalled
LEAVES n_r0
CALLS n_r0
        str r0, [r4]
        GONE
BACK n_r0
LEAVES n_r1
CALLS n_r1
        movs r0, #0
        str r1, [r4]
        GONE
BACK n_r1
LEAVES n_r2
CALLS n_r2
        str r2, [r4]
        GONE
BACK n_r2
LEAVES n_r3
CALLS n_r3
        movs r0, #0
        movs r1, #0
        str r3, [r4]
BACK n_r3
LEAVES n_r1_kept
CALLS n_r1_kept
        movs r0, #0
BACK n_r1_kept
LEAVES n_if
CALLS n_if
        movs r1, #0
        cmp r4, #0
        it ne
        movne r0, r4
BACK n_if
LEAVES n_path
CALLS n_path
        cbz r4, 1f
        GONE
1:      movs r1, #0
        pop {r4, pc}
END c_n_path
LEAVES n_return
CALLS n_return
        pop {r4, pc}
END c_n_return
LEAVES n_call
CALLS n_call
        bl other
        GONE
BACK n_call
LEAVES n_r2_call
CALLS n_r2_call
        movs r0, #0
        movs r1, #0
        bl other
BACK n_r2_call
LEAVES n_jump
CALLS n_jump
        bx r4
END c_n_jump
LEAVES n_svc
CALLS n_svc
        svc #0
        GONE
BACK n_svc
LEAVES n_bkpt
CALLS n_bkpt
        bkpt #0xab
        GONE
BACK n_bkpt
LEAVES n_forever
CALLS n_forever
1:      b 1b
END c_n_forever
UNREAD n_second
FN c2_n_second
        push {r4, lr}
        bl n_second
        str r0, [r4]
        pop {r4, pc}
END c2_n_second
LEAVES n_many
CALLS n_many
        GONE
        .rept 64
        bl n_many
        GONE
        .endr
BACK n_many

@ Other ways into the function.
UNREAD n_tail
FN t_n_tail
        movs r1, #1
        b n_tail
END t_n_tail
FN f_n_fall
        movs r1, #1
        nop
        .globl n_fall
        .type n_fall, %function
        .thumb_func
n_fall:
        adds r0, #4
        str r1, [r0]
        bx lr
        .size n_fall, .-n_fall
CALLS n_fall
        GONE
BACK n_fall
UNREAD n_word
UNREAD n_odd_word
UNREAD n_distance
UNREAD n_offset
UNREAD n_offset31
UNREAD n_movw
FN takes
        movw r0, #:lower16:n_movw
        movt r0, #:upper16:n_movw
        bx lr
END takes
UNREAD n_bytes
FN takes_bytes
        movs r0, #:upper8_15:n_bytes
        lsls r0, r0, #8
        adds r0, #:lower0_7:n_bytes
        bx lr
END takes_bytes
@ A call that stands in data, with halfwords after it that would be code.
        .p2align 2
FN n_table
        adds r0, #4
        str r1, [r0]
        bx lr
        nop
END n_table
        .short 0xf7ff, 0xfffa           @ bl n_table
        .short 0x2000, 0x2100, 0x2200   @ movs r0, #0, r1, r2
        .short 0x4770                   @ bx lr
CALLS n_table
        GONE
BACK n_table

@ What the body does.
FN n_made
        str r1, [r0]
        movs r0, #5
        bx lr
END n_made
CALLS n_made
        GONE
BACK n_made
FN n_made_r1
        adds r0, #4
        str r1, [r0]
        movs r1, #0
        bx lr
END n_made_r1
CALLS n_made_r1
        GONE
BACK n_made_r1
FN gives
        movs r0, #7
        bx lr
END gives
FN n_ends
        adds r0, #4
        str r1, [r0]
        b gives
END n_ends
CALLS n_ends
        GONE
BACK n_ends
@ With the hard-float convention its result may be in S0.
FN h_calls
        push {r4, lr}
        adds r4, r0, #4
        bl other
        str r4, [r4]
        mov r0, r4
        str r0, [r0]
        pop {r4, pc}
END h_calls
CALLS h_calls
        GONE
BACK h_calls
#ifdef __ARM_PCS_VFP
FN n_s0
        vldr s0, [r0]
        adds r0, #4
        str r1, [r0]
        bx lr
END n_s0
CALLS n_s0
        GONE
BACK n_s0
FN n_s0_used
        vldr s0, [r0]
        vstr s0, [r0, #8]
        adds r0, #4
        str r1, [r0]
        bx lr
END n_s0_used
CALLS n_s0_used
        GONE
BACK n_s0_used
LEAVES n_s0_read
CALLS n_s0_read
        GONE
        vstr s0, [r4]
BACK n_s0_read
#endif

FN takes_near
        adr r0, n_near
        bx lr
END takes_near
UNREAD n_near
@ As code this word would be `adr r0, u_near`.
        .p2align 2
        .word 0xa000
UNREAD u_near

        .data
        .p2align 2
        .word n_word
        .byte 0
        .4byte n_odd_word
@ The distance from the word itself, and from the start of a table.
        .p2align 2
        .word n_distance - .
offsets:
        .word 6, other - offsets, n_offset - offsets
        .reloc ., R_ARM_PREL31, n_offset31
        .word 12
