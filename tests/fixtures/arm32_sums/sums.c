#include <stdint.h>

uint32_t low_sum(uint64_t a, uint64_t b) {
    uint64_t sum = a + b;
    return sum;
}

uint64_t whole_sum(uint64_t a, uint64_t b) {
    return a + b;
}

uint64_t sum_or_error(uint64_t a, uint64_t b, int error) {
    if (error)
        return UINT64_MAX;
    return a + b;
}

volatile uint64_t ticks;

__attribute__((noinline)) uint64_t now(void) {
    return ticks;
}

uint32_t low_elapsed(uint64_t start) {
    uint64_t elapsed = now() - start;
    return elapsed;
}

uint64_t whole_elapsed(uint64_t start) {
    return now() - start;
}
