# drjit-core copysign patch: build and test record (2026-12-19/20)

Worker run, no code written. Source: drjit v1.5.0 (671cbb2), `ext/drjit-core` at 3b96411288b9938889045308654ba37d4ef24b71, patch `0001-drjit-core-copysign-bitwise.patch` applied with `git apply` (LF, clean).

## Build (final = "build2", backward compatible)

Only `libdrjit-core.so` is built (`ninja drjit-core`, `-DDRJIT_ENABLE_PYTHON=OFF`); `libnanothread.so`, `_drjit_ext`, mitsuba stay the official wheels.

- Toolchain: conda-forge `gxx_linux-64` (gcc 16.2.0) with `sysroot_linux-64=2.17`, cmake 4.5.1, ninja; env `drjit_build_env` on gpu24 (deleted after the build; package list in `logs/toolchain_conda_env.txt`).
- Flags (`logs/cmake_flags.txt`): Release, `DRJIT_NATIVE_FLAGS=-march=haswell` (the PyPI baseline; the default `-march=native` would emit AVX-512 on gpu24's Zen 4 and crash on EPYC 7763 hosts), `DRJIT_ENABLE_LEAK_WARNINGS=OFF` (as in PyPI wheels), RUNPATH `$ORIGIN`, `-static-libstdc++ -static-libgcc`, `-Wl,--enable-new-dtags`, `-Wl,--exclude-libs,libstdc++.a`.
- Two libstdc++ members (`eh_call.o`, `string-inst.o`, extracted from the build toolchain's `libstdc++.a`) are linked into the core explicitly. Reason: the official wheel's core exports `__cxa_call_terminate` and five `std::__cxx11::basic_string<char>` members from its static libstdc++, and `_drjit_ext`, `libdrjit-extra`, `libmitsuba` and the mitsuba variant modules import them as unversioned symbols from the core (`logs/symbols_needed_from_core_bundled_libstdcxx.txt`). Without them: `ImportError: undefined symbol: __cxa_call_terminate`.
- Result: needs at most GLIBC_2.17 (official: 2.27), loads on Ubuntu 20.04 (glibc 2.31, gpu48) and 22.04 (gpu24, sionna48). A first build with the distro toolchain (Ubuntu 22.04, gcc 11) needed GLIBC_2.34 and failed to load on gpu48; it was replaced.
- Files: `dist/libdrjit-core.v1.5.0.unpatched.so`, `dist/libdrjit-core.v1.5.0.patched.so`, sha256 in `dist/SHA256SUMS.txt` (the `.so` files themselves are not tracked).
- Symbol check (`logs/symbol_comparison.txt`): same SONAME `libdrjit-core.so`; the set of exported `jit_*` symbols is identical to the official core (29); the 6 libstdc++ symbols above are present; the remaining exported-symbol differences are libstdc++ template instantiations (`logs/symbols_all_diff_patched_vs_official.txt`).

## PTX (gpu24, drjit log level Trace, smoke scene, 35 kernels)

`logs/ptx_copysign_check.txt`: official and own-unpatched cores emit 33 `copysign.f32` instructions; the patched core emits 0 and 33 `and.b32 ..., 0x7fffffff`. The trace of the patched core is in `logs/ptx_trace_patched.log.gz`.

## A/B on driver 580 (gpu24; env `sionna_weber_dc`, a clone of `sionna_weber`; only `libdrjit-core.so` swapped)

Results in `campus_rt/results/sionna_weber/F/{gpu24_official,gpu24_unpatched,gpu24_patched}`, comparison in `campus_rt/results/sionna_weber/F/F_core_comparison.txt`.

Same wheels everywhere (sionna-rt 2.2.1+weber.1 sha d8c74a55..., mitsuba 3.9.1, drjit 1.5.0), only the core differs. Smoke (street canyon, depth 3): 104 valid paths in every run. Stage-0 (`tests/test_stage0.py`): 6/6 with all three cores on gpu24.

| comparison (gpu24) | C1 corner field NMSE | C2 90 deg wedge (metal, brick; a, b; V, H) worst field NMSE | W7 panel corr. min / |dP| p95 |
|---|---|---|---|
| official vs own unpatched | -146.9 dB | -146.4 dB | 0.9944 / 0.046 dB (first run), 0.9999 / 0.024 dB (rerun) |
| official vs own patched | -147.5 dB | -146.7 dB | 0.9996 / 0.025 dB |
| official vs official (rerun, run-to-run noise) | | | 0.9996 / 0.016 dB |

-146 dB is float32 rounding (the amplitude curves are not bit-identical but agree to about 6 digits); the NMSE of each wedge case against the UTD reference is unchanged to the printed 0.01 dB. W7 is a Monte-Carlo job whose path tables fill through atomics, so two runs of the same core differ at the 1e-3 correlation level; the patched core is inside that noise. W7 outputs: `campus_rt/results/sionna_weber/F/F_W7_core_compare.md` (runs in the order official rerun, unpatched, unpatched rerun, patched, each against the first official run).

## Other hosts, with the official core and with the patched core

Driver versions: gpu48 570.133.07 (Ubuntu 20.04, glibc 2.31), sionna48 580.196.11 (Ubuntu 22.04, after the owner's upgrade from 535.309), gpu24 580.178.04. Lean env `sionna_weber` (weber.1 wheel, pytest, pyyaml; torch added on sionna48 only). Driver 535 itself could not be tested (no host keeps it); the original failure is in `weber/env/smoke/sionna48_*_full.log`.

- gpu48 (driver 570): the OFFICIAL core runs (smoke 104 paths, wedges fine), so 570 does not need the patch; with the patched core identical. Stage-0: 2 passed, 4 failed only for `ModuleNotFoundError: torch` (lean env, by instruction). Env removed afterwards; `weber/env/gpu48_sionna_weber.txt` and freezes kept.
- sionna48 (driver 580): official and patched both run; stage-0 6/6 with torch for both cores; W7 (official core) corr. min 0.9999, |dP| p95 0.011 dB against gpu24 official (`F_W7_sionna48_vs_gpu24.md`).
- Wedge fields (C1, C2) of all seven runs (gpu24 x3, gpu48 x2, sionna48 x2) against gpu24 official: -146.0 dB or better (`campus_rt/results/sionna_weber/F/F_core_comparison.txt`).
- Shared `eiwmac` envs on gpu24, gpu48, sionna48: conda and pip freezes identical before and after (`weber/env/freeze_before`, `freeze_after`).

## Use

Copy `dist/libdrjit-core.v1.5.0.patched.so` over `site-packages/drjit/libdrjit-core.so` of a drjit 1.5.0 env (keep the official one as `.orig`). On sionna48 the lean env `sionna_weber` currently runs the official core; `~/drjit_cores/{official,patched}.so` hold both.
