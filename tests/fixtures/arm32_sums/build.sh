#!/bin/sh
# Rebuild the files (GNU Tools for STM32 14.3.1: GCC 14.3.1, Binutils 2.44;
# Clang 22.1.8). See README.md.
set -eu
cd "$(dirname "$0")"
link() {
    arm-none-eabi-ld --build-id=none -Ttext=0x10000 -e whole_sum -z noexecstack -o "$1" sums.o
    rm sums.o
}
arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -O2 -c sums.c -o sums.o
link gcc-m3.elf
arm-none-eabi-gcc -mcpu=cortex-m0 -mthumb -O2 -c sums.c -o sums.o
link gcc-m0.elf
clang --target=arm-none-eabi -mcpu=arm7tdmi -marm -Og -ffreestanding -c sums.c -o sums.o
link clang-a32.elf
