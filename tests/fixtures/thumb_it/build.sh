#!/bin/sh
# Rebuild forms.elf (GNU Tools for STM32 14.3.1: GCC 14.3.1, Binutils 2.44). See
# README.md.
set -eu
cd "$(dirname "$0")"
arm-none-eabi-gcc -mthumb -c forms.S -o forms.o
arm-none-eabi-ld --build-id=none -Ttext=0x10000 -e r_uxth -z noexecstack -o forms.elf forms.o
rm forms.o
