@ f(p, a, b, c) in Thumb-2 code: p points at the middle of a buffer of words.
@ Every function stores what it computes, so that its stores say all it did.
@ See README.md.
        .syntax unified
        .arch armv7e-m
        .fpu fpv4-sp-d16
        .thumb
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

@ Register forms.
FN r_uxth                @ 16-bit extension
        cmp r1, #0
        it ne
        uxthne r3, r2
        str r3, [r0]
        bx lr
END r_uxth
FN r_sxtb
        cmp r1, r2
        it lt
        sxtblt r3, r2
        str r3, [r0]
        bx lr
END r_sxtb
FN r_ubfx                @ 32-bit bit field
        cmp r1, #0
        it mi
        ubfxmi r3, r2, #4, #9
        str r3, [r0]
        bx lr
END r_ubfx
FN r_crc                 @ one step of a CRC: the branch-free bit loop
        lsls r1, r1, #1
        it cs
        eorcs r1, r1, r2, lsl #3
        str r1, [r0]
        bx lr
END r_crc
FN r_crc16               @ the same over 16 bits, both arms and an extension
        tst r1, #1
        ite ne
        eorne r3, r2, r1, lsr #1
        lsreq r3, r1, #1
        uxth r3, r3
        strh r3, [r0]
        bx lr
END r_crc16
FN r_teq                 @ a flag writer under a condition, then its reader
        cmp r1, #0
        it ne
        teqne r2, r3
        ite eq
        moveq r1, #1
        movne r1, #2
        str r1, [r0]
        bx lr
END r_teq
FN r_mvns                @ the flags of a 32-bit ALU form in a slot
        cmp r1, #0
        it ne
        mvnsne r3, r2
        it mi
        movmi r2, #5
        str r3, [r0]
        str r2, [r0, #4]
        bx lr
END r_mvns

@ Memory forms. A failed condition reads and writes nothing.
FN m_ldr
        str r2, [r0]
        cmp r1, #0
        it ne
        ldrne r3, [r0]
        str r3, [r0, #8]
        bx lr
END m_ldr
FN m_ldr_null            @ p is NULL when a == 0: the load must not run
        cmp r1, #0
        it eq
        moveq r0, #0
        cmp r0, #0
        it ne
        ldrne r0, [r0, #4]
        bx lr
END m_ldr_null
FN m_str
        cmp r1, #0
        it ne
        strne r2, [r0, #4]
        bx lr
END m_str
FN m_strh_post           @ 32-bit form with write-back
        cmp r1, r2
        it cs
        strhcs r3, [r0], #8
        str r2, [r0, #4]
        bx lr
END m_strh_post
FN m_ite                 @ both arms store
        cmp r1, r2
        ite gt
        strgt r3, [r0]
        strle r2, [r0, #4]
        bx lr
END m_ite
FN m_itte                @ a register write between two stores
        cmp r1, r2
        itte hi
        strhi r3, [r0]
        addhi r3, r3, #1
        strls r2, [r0, #4]
        str r3, [r0, #8]
        bx lr
END m_itte
FN m_itet
        cmp r1, r2
        itet ge
        strge r3, [r0]
        strblt r2, [r0, #4]
        strge r1, [r0, #8]
        bx lr
END m_itet
FN m_flags               @ the compare changes the condition of the last slot
        cmp r1, #0
        itt ne
        cmpne r2, r3
        strne r2, [r0]
        str r3, [r0, #4]
        bx lr
END m_flags
FN m_strd
        cmp r1, #0
        it ne
        strdne r2, r3, [r0, #8]
        bx lr
END m_strd
FN m_vfp
        cmp r1, #0
        itt ne
        vldrne s15, [r0, #4]
        vstrne s15, [r0, #12]
        bx lr
END m_vfp
FN m_two                 @ two blocks on one condition
        cmp r1, r2
        itt lt
        strlt r3, [r0]
        addlt r3, r3, #1
        ite lt
        strlt r1, [r0, #4]
        strge r2, [r0, #8]
        str r3, [r0, #12]
        bx lr
END m_two

@ Returns.
FN t_bx
        cmp r1, #0
        it eq
        bxeq lr
        str r2, [r0]
        bx lr
END t_bx
FN t_store_bx            @ a store and the return behind it
        cmp r1, r2
        itt lt
        strlt r3, [r0]
        bxlt lr
        str r2, [r0, #4]
        bx lr
END t_store_bx
FN t_pop
        push {r4, lr}
        mov r4, r2
        cmp r1, #0
        it eq
        popeq {r4, pc}
        str r4, [r0]
        pop {r4, pc}
END t_pop

@ More register forms, and a call.
FN r_adc                 @ the carry of the compare is a value
        cmp r1, r2
        it cs
        adccs r3, r3, r2
        str r3, [r0]
        bx lr
END r_adc
FN r_tst                 @ a 16-bit compare writes the flags in a slot
        cmp r1, #0
        it ne
        tstne r2, r3
        ite eq
        moveq r1, #1
        movne r1, #2
        str r1, [r0]
        bx lr
END r_tst
FN r_adds                @ a 16-bit addition does not
        cmp r1, #0
        itt ne
        addne r3, r3, r2
        subne r2, r2, #1
        ite eq
        moveq r1, #1
        movne r1, #2
        str r3, [r0]
        str r2, [r0, #4]
        str r1, [r0, #8]
        bx lr
END r_adds
FN r_umull               @ two results
        cmp r1, #0
        it ne
        umullne r2, r3, r2, r3
        str r2, [r0]
        str r3, [r0, #4]
        bx lr
END r_umull
FN c_bl
        push {r4, lr}
        mov r4, r0
        cmp r1, #0
        it ne
        blne m_str
        movs r1, #1
        str r1, [r4, #8]
        pop {r4, pc}
END c_bl

@ A branch to the code pointer a register holds.
FN b_tail
        mov r0, r1
        bx r2
END b_tail
FN b_guarded             @ if (a == 0) return; the return is an earlier one's
        cmp r1, #0
        it eq
        bxeq lr
        bx r2
END b_guarded
FN b_frame               @ not with the stack of the entry
        push {r4, lr}
        bx r2
END b_frame
FN b_end
        bx lr
END b_end
FN b_label               @ goto *p, as GCC has it
        ldr r2, [r0]
        orr r2, r2, #1
        bx r2
END b_label
FN b_label_far           @ the same with the ORR in another block
        orr r2, r2, #1
        cbz r1, 1f
        bx r2
1:      bx lr
END b_label_far
FN b_bit                 @ the ORR is of another value
        ldr r2, [r0]
        orr r2, r2, #1
        str r2, [r0]
        mov r2, r3
        bx r2
END b_bit
FN t_far                 @ no return of its own, and the next one is a function
        cmp r1, #0
        itt ne
        strne r2, [r0]
        bxne lr
        str r3, [r0]
        bx r2
END t_far
FN t_leaf
        bx lr
END t_leaf
        .section .note.GNU-stack,"",%progbits
