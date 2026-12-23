# drjit for NVIDIA drivers 535 to 559

With these drivers every trace under drjit 1.5.0 ends with

    New backend is missing implementation for PTX intrinsic optix.ptx.copysign.f32

because their OptiX compiler lacks the instruction `copysign`, which drjit 1.5.0 writes and earlier versions did not. **Drivers from 570 on do not need the patch**, so update the driver if you can.

`0001-drjit-core-copysign-bitwise.patch` changes one case in `src/cuda_eval.cpp` of drjit-core: the sign is copied with two `and` and one `or` on the bits, as drjit already does in half precision. The result has the same bits.

## Build and use

1. Check out drjit v1.5.0 with its submodules (`ext/drjit-core` at `3b96411`) and apply the patch in `ext/drjit-core`.
2. Build only the core: `cmake -DCMAKE_BUILD_TYPE=Release -DDRJIT_ENABLE_PYTHON=OFF -DDRJIT_NATIVE_FLAGS=-march=haswell`, then `ninja drjit-core`. The default `-march=native` gives a library that crashes on other processors.
3. Put `libdrjit-core.so` over the one in `site-packages/drjit/`, and keep the original. Mitsuba and the Python part of drjit stay as they are.

The official library also exports six symbols of its static C++ library, which mitsuba imports. If mitsuba does not load, link `eh_call.o` and `string-inst.o` of the compiler's `libstdc++.a` into the core. For old systems, build against glibc 2.17.

## Tests

With drivers 570 and 580, diffracted fields of the patched and the official library agree within -146 dB, which is rounding. The patched one writes no `copysign` any more. It has not been run on a driver of 535 to 559, as no computer with one was left when it was finished.
