# drjit-core patch for NVIDIA driver 535 (sionna48)

**Status:** built and tested 2026-12-19, see `RESULTS.md`. Finding: the official drjit 1.5.0 core also runs on driver 570 and 580, so the patch is only needed for driver 535 (no host keeps it now); the patched core is carried as a backward-compatible build (glibc 2.17).

## Why

On sionna48 (2x RTX 4090 48 GB, driver 535.309), every trace under drjit 1.5.0 aborts:

    New backend is missing implementation for PTX intrinsic optix.ptx.copysign.f32

The OptiX compiler in driver 535 does not implement the PTX instruction `copysign`. drjit 1.5.0 emits it for every single- and double-precision `dr.copysign`; drjit 1.3.1 (sionna-rt 2.0.1) does not, so 2.0.1 runs there. Drivers 570 and newer are fine (gpu24 runs 580.178, local 610.88).

## What

`0001-drjit-core-copysign-bitwise.patch` changes one case in drjit-core `src/cuda_eval.cpp`: `copysign` is always emitted as two `and` and one `or` on the bit pattern, the form drjit already used for half precision. The result has the same bits as the `copysign` instruction (magnitude of the first argument, sign of the second). The LLVM backend is untouched.

Base: drjit v1.5.0, submodule `ext/drjit-core` at `3b96411288b9938889045308654ba37d4ef24b71`.

## How it is used

Only `libdrjit-core.so` is rebuilt and replaced, in sionna48's own `sionna_weber` env. drjit's Python extension and mitsuba reach drjit-core through its C API, so they stay the official wheels (mitsuba 3.9.1, drjit 1.5.0). The original library is kept next to it as `libdrjit-core.so.orig`.

This is a stopgap for one host. Upgrading sionna48's driver to 580 removes the need for it.
