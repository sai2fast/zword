#!/bin/sh
# Rebuild hard.elf and soft.elf (GNU Tools for STM32 14.3.1: GCC 14.3.1, Binutils
# 2.44). See README.md.
set -eu
cd "$(dirname "$0")"
for abi in hard soft; do
    arm-none-eabi-gcc -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=$abi -c calls.S -o calls.o
    arm-none-eabi-ld --build-id=none -Ttext=0x10000 -Tdata=0x20000000 -e other -z noexecstack \
        -o $abi.elf calls.o
done
rm calls.o
