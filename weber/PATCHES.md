# sionna-rt 2.2.1+weber.1

A build of [NVlabs/sionna-rt](https://github.com/NVlabs/sionna-rt) for the campus ray tracing of eiw_mac (`campus_rt`): the release v2.2.1 plus two open upstream fixes for edge diffraction. Branch `weber/2.2.1`, tag `v2.2.1-weber.1`; the wheel is built from the tag (`weber/dist/`, checksum in `SHA256SUMS`). Nothing here is pushed anywhere.

## Why

`campus_rt` used sionna-rt 2.0.1 because it matched a float64 UTD reference for a metal corner (−43 dB NMSE) while 2.2.0 did not (−20 dB, up to 8 dB at the reflection boundary; campus_rt LESSONS 38). 2.0.1 still lacks the dielectric-wedge fix merged in 2.1.0 (PR #68), and both versions drop diffracted paths behind wedges wider than 90 degrees (issue #89), which includes every prism trunk. This build keeps 2.2.1 and adds the two fixes.

## Patches (cherry-picked unchanged, both applied cleanly on v2.2.1)

| Upstream | Commit here (original) | Files | What it fixes |
|---|---|---|---|
| [PR #97](https://github.com/NVlabs/sionna-rt/pull/97), issues #84, #85 | 26ee0b0 (5e5affd) | `radio_materials/radio_material.py`, `test/unit/test_path_solver.py` | The wedge diffraction matrix is assembled in the Kouyoumjian–Pathak form M = −[(d1 + d2) I − R_0 d4 − R_n d3]: restores the cancellation of the geometric-optics jump at the reflection boundary, the soft/hard assignment for perfect conductors, and removes the R_n = −I override for wide exterior angles that broke TX/RX reciprocity |
| [PR #90](https://github.com/NVlabs/sionna-rt/pull/90), issue #89 | c9ca6de (2ea3a81) | `path_solvers/sb_candidate_generator.py`, `path_solvers/image_method.py` | Diffraction points are pushed out of the wedge along the bisector of its face normals and not offset again along a face normal, so rays spawned behind a wedge wider than 90 degrees no longer start inside the object |
| version | 15aeaf9 | `pyproject.toml`, `src/sionna/rt/__init__.py`, `.gitignore` | `2.2.1+weber.1` (PEP 440 local label; `importlib.metadata.version("sionna-rt")` and every campus_rt run record it) |

Known limitation left by #97: for dielectric wedges both Fresnel coefficients are still evaluated at the incident ray's angle to each face (`|ki · n0|`, `|ki · nn|`), whereas Luebbers' heuristic evaluates R_n at the diffracted ray's angle; a second, smaller TX/RX asymmetry for lossy wedges.

Candidate next build: branch `weber/2.2.1-pr103` = this build + [PR #103](https://github.com/NVlabs/sionna-rt/pull/103) (`path_solvers/paths.py`; packing without path-count-dependent CUDA specialisation). Same channels (correlation ≥ 0.9985, path powers within 2.5e-4 dB), 6 % shorter EX1 run on gpu24 (475 against 505 s). Not tagged, no wheel.

Not included (each could be a later build with its own check): PR #76 (collision-resolving candidate de-duplication; it also changes the hash-table constant that `campus_rt/rtlib/solver.py` sets), PR #77, #95, #98, #99, #102 (unused features).

## Requirements

mitsuba 3.9.1 and drjit 1.5.0 (pinned by v2.2.1). drjit 1.5 needs an NVIDIA driver whose OptiX compiler implements the PTX intrinsic `copysign.f32`: driver 535.309 (sionna48) aborts at the first trace (`New backend is missing implementation for PTX intrinsic optix.ptx.copysign.f32`), for upstream 2.2.1 as well; drivers 580.178 (gpu24) and 610.88 (local Windows) work. gpu48 (570.133) was not used.

## Environments

`sionna_weber` (this wheel) and `sionna_221` (upstream 2.2.1 from PyPI, the control) on local Windows and gpu24, Python 3.12, with pyyaml and torch (rtlib needs both; none in local sionna_221). The shared `eiwmac` envs are untouched (freezes before and after in `env/`).

## Validation

Recorded in `campus_rt/results/sionna_weber/` (canonical diffraction, transmission and absorber checks, trunk facets, scene comparison against 2.0.1, cost, convergence). Summary in that folder's README.
