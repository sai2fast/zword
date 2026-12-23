/* Functions whose one return hides what the paths to it leave in X0. */

/* The first path returns X0 as it came, the other the last divisor. */
__attribute__((noinline)) int gcd(int a, int b) {
    while (b) {
        int t = a % b;
        a = b;
        b = t;
    }
    return a;
}

struct node {
    struct node *next;
    int seen;
};

/* No result: the cursor lives in X0, and the caller reads nothing. */
__attribute__((noinline)) void mark(struct node *n) {
    while (n) {
        n->seen = 1;
        n = n->next;
    }
}

int main(int argc, char **argv) {
    struct node last = {0, 0}, first = {&last, 0};
    (void)argv;
    mark(&first);
    return gcd(argc + first.seen, 36) + last.seen;
}
