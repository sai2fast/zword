#!/bin/sh
# Rebuild switch.elf (GNU Tools for STM32 14.3.1: GCC 14.3.1, Binutils 2.44). See
# README.md.
set -eu
cd "$(dirname "$0")"
arm-none-eabi-gcc -mcpu=cortex-m0 -c switch.S -o switch.o
arm-none-eabi-gcc -mcpu=cortex-m0 -nostdlib -Wl,--build-id=none,-Ttext=0x10000 \
    -Wl,-e,s_uqi,-z,noexecstack -o switch.elf switch.o -lgcc
rm switch.o
