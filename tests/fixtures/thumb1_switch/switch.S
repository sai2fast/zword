@ unsigned f(unsigned x) in ARMv6-M code, with a switch in each form GCC has
@ for a core without TBB and TBH:
@     switch (x) {
@     case 0: case 3: return 0x10;
@     case 1: return 0x11;
@     case 2: return 0x12;
@     default: return 0x7f;
@     }
@ See README.md.
        .syntax unified
        .arch armv6s-m
        .thumb
        .text
        .macro FN name
        .globl \name
        .type \name, %function
        .thumb_func
        .p2align 2
\name:
        push {r4, lr}
        .endm
        .macro END name
        .size \name, .-\name
        .endm
        .macro CASES
1:      movs r0, #0x10
        pop {r4, pc}
2:      movs r0, #0x11
        pop {r4, pc}
3:      movs r0, #0x12
        pop {r4, pc}
        .endm
        .macro DEFAULT
9:      movs r0, #0x7f
        pop {r4, pc}
        .endm
        .macro FAR value    @ `B` does not reach the end of the function
        movs r0, #\value
        bl 8f
        .endm

@ Calls of the libgcc routines: rows relative to the table behind the call.
FN s_uqi                 @ unsigned bytes, in halfwords
        cmp r0, #3
        bhi 9f
        bl __gnu_thumb1_case_uqi
0:      .byte (1f-0b)/2, (2f-0b)/2, (3f-0b)/2, (1f-0b)/2
        CASES
        DEFAULT
END s_uqi
FN s_sqi                 @ signed bytes: the cases stand before the table
        b 8f
        CASES
8:      cmp r0, #3
        bhi 9f
        bl __gnu_thumb1_case_sqi
0:      .byte (1b-0b)/2, (2b-0b)/2, (3b-0b)/2, (1b-0b)/2
        DEFAULT
END s_sqi
FN s_uhi                 @ unsigned halfwords, too far for a byte
        cmp r0, #3
        bls 8f
        DEFAULT
8:      bl __gnu_thumb1_case_uhi
0:      .hword (1f-0b)/2, (2f-0b)/2, (3f-0b)/2, (1f-0b)/2
        .space 600
        CASES
END s_uhi
FN s_shi                 @ signed halfwords
        b 8f
        CASES
        .space 300
8:      cmp r0, #4       @ BCS: the bound is no row
        bcs 9f
        bl __gnu_thumb1_case_shi
0:      .hword (1b-0b)/2, (2b-0b)/2, (3b-0b)/2, (1b-0b)/2
        DEFAULT
END s_shi
FN s_si                  @ words, in bytes, from the next word boundary on
        cmp r0, #3
        bhi 9f
        bl __gnu_thumb1_case_si
        .p2align 2
0:      .word 1f-0b, 2f-0b, 3f-0b, 1f-0b
        CASES
        DEFAULT
END s_si
FN s_biased              @ case 97 to 100
        subs r0, #97
        cmp r0, #3
        bhi 9f
        bl __gnu_thumb1_case_uqi
0:      .byte (1f-0b)/2, (2f-0b)/2, (3f-0b)/2, (1f-0b)/2
        CASES
        DEFAULT
END s_biased

@ Jumps through a table of addresses.
FN s_pc                  @ as with -O2
        cmp r0, #3
        bhi 9f
        ldr r3, =0f
        lsls r0, r0, #2
        ldr r3, [r3, r0]
        mov pc, r3
        CASES
        DEFAULT
        .p2align 2
0:      .word 1b, 2b, 3b, 1b
        .ltorg
END s_pc
FN s_pc_sum              @ as with -O0
        cmp r0, #3
        bhi 9f
        lsls r2, r0, #2
        ldr r3, =0f
        adds r3, r2, r3
        ldr r3, [r3, #0]
        mov pc, r3
        CASES
        DEFAULT
        .p2align 2
0:      .word 1b, 2b, 3b, 1b
        .ltorg
END s_pc_sum

@ No switch.
FN n_unbounded           @ nothing says how many rows there are
        bl __gnu_thumb1_case_uqi
0:      .byte (1f-0b)/2, (2f-0b)/2, (3f-0b)/2, (1f-0b)/2
        CASES
END n_unbounded
FN n_other               @ another register is compared
        cmp r1, #3
        bhi 9f
        bl __gnu_thumb1_case_uqi
0:      .byte (1f-0b)/2, (2f-0b)/2, (3f-0b)/2, (1f-0b)/2
        CASES
        DEFAULT
END n_other
FN n_uxtb                @ R0 is another value again
        cmp r0, #3
        bhi 9f
        uxtb r0, r1
        bl __gnu_thumb1_case_uqi
0:      .byte (1f-0b)/2, (2f-0b)/2, (3f-0b)/2, (1f-0b)/2
        CASES
        DEFAULT
END n_uxtb
FN n_blx                 @ R0 is what the call returns
        cmp r0, #3
        bhi 9f
        blx r3
        bl __gnu_thumb1_case_uqi
0:      .byte (1f-0b)/2, (2f-0b)/2, (3f-0b)/2, (1f-0b)/2
        CASES
        DEFAULT
END n_blx
FN far_switch            @ jumps further than 2 KiB, as GCC writes them
        sub sp, #8
        cmp r0, #3
        bhi 9f
        bl __gnu_thumb1_case_uqi
0:      .byte (1f-0b)/2, (2f-0b)/2, (3f-0b)/2, (1f-0b)/2
1:      FAR 0x10
2:      FAR 0x11
3:      FAR 0x12
9:      FAR 0x7f
        .space 2100
8:      add sp, #8
        pop {r4, pc}
END far_switch
FN far_if                @ the same without a switch
        sub sp, #8
        cmp r0, #3
        bhi 9f
        FAR 0x10
9:      FAR 0x7f
        .space 2100
8:      add sp, #8
        pop {r4, pc}
END far_if
FN n_far                 @ a call of a function further than 2 KiB away
        bl far_switch
        adds r0, #1
        pop {r4, pc}
END n_far
FN n_call                @ a call of another function returns
        cmp r0, #3
        bhi 9f
        bl s_uqi
        adds r0, #1
        pop {r4, pc}
        DEFAULT
END n_call
