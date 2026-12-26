/* Functions that end in a call of free on one path. free is the import. */
void free(void *);

struct box {
    void *owned;
    int length;
};

__attribute__((noinline)) int measure(struct box *b) {
    b->length += 1;
    return b->length * 3;
}

/* No result: one path returns behind measure, the other jumps to free. */
__attribute__((noinline)) void drop_box(struct box *b) {
    measure(b);
    if (b->owned) free(b->owned);
}

/* A result kept over the call of free, and written for the return. */
__attribute__((noinline)) int close_box(struct box *b) {
    int length = measure(b);
    if (b->owned) free(b->owned);
    return length;
}

/* A constant for the return on the path without free. */
__attribute__((noinline)) int try_close(struct box *b) {
    if (!b->owned) return 0;
    free(b->owned);
    return 1;
}

/* A source with undefined behaviour, which the caller reads all the same:
 * nothing is taken from it. */
__attribute__((noinline, naked)) int read_all_the_same(struct box *b) {
    __asm__("stp x20, x19, [sp, #-32]!\n"
            "stp x29, x30, [sp, #16]\n"
            "mov x19, x0\n"
            "bl _measure\n"
            "ldr x8, [x19]\n"
            "ldp x29, x30, [sp, #16]\n"
            "ldp x20, x19, [sp], #32\n"
            "cbz x8, 1f\n"
            "mov x0, x8\n"
            "b _free\n"
            "1: ret\n");
}

int main(int argc, char **argv) {
    struct box b = {0, argc};
    (void)argv;
    drop_box(&b);
    return close_box(&b) + try_close(&b) + read_all_the_same(&b);
}
