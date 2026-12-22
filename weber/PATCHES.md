# What the build changes

sionna-rt-weber is the release v2.2.1 of [NVlabs/sionna-rt](https://github.com/NVlabs/sionna-rt) with three upstream fixes that are not merged yet, and with path tracking.

| Build | Tag | Adds | State |
|---|---|---|---|
| weber.3 | `v2.2.1-weber.3` (f52c39b) | path tracking: `PathSolver.evaluate_chains` ([below](#weber3-path-tracking)) | current, used for all runs; wheel and bundle in the [release](https://github.com/Weber-PKU/sionna-rt-weber/releases/tag/v2.2.1-weber.3) |
| weber.2 | `v2.2.1-weber.2` (a141263) | PR #103, faster path packing | build it from the tag |
| weber.1 | `v2.2.1-weber.1` (15aeaf9) | PRs #97 and #90, correct edge diffraction | build it from the tag |

Wheels are built from the tags, with checksums in `wheels_SHA256SUMS.txt`. The sections up to weber.3 were written for weber.2 and hold for weber.3 as well, whose default solver is unchanged.

## Why

`campus_rt` used sionna-rt 2.0.1 because it matched a float64 UTD reference for a metal corner (−43 dB NMSE) while 2.2.0 did not (−20 dB, up to 8 dB at the reflection boundary; campus_rt LESSONS 38). 2.0.1 still lacks the dielectric-wedge fix merged in 2.1.0 (PR #68), and both versions drop diffracted paths behind wedges wider than 90 degrees (issue #89), which includes every prism trunk. This build keeps 2.2.1 and adds the two fixes.

## Patches (cherry-picked unchanged, both applied cleanly on v2.2.1)

| Upstream | Commit here (original) | Files | What it fixes |
|---|---|---|---|
| [PR #97](https://github.com/NVlabs/sionna-rt/pull/97), issues #84, #85 | 26ee0b0 (5e5affd) | `radio_materials/radio_material.py`, `test/unit/test_path_solver.py` | The wedge diffraction matrix is assembled in the Kouyoumjian–Pathak form M = −[(d1 + d2) I − R_0 d4 − R_n d3]: restores the cancellation of the geometric-optics jump at the reflection boundary, the soft/hard assignment for perfect conductors, and removes the R_n = −I override for wide exterior angles that broke TX/RX reciprocity |
| [PR #90](https://github.com/NVlabs/sionna-rt/pull/90), issue #89 | c9ca6de (2ea3a81) | `path_solvers/sb_candidate_generator.py`, `path_solvers/image_method.py` | Diffraction points are pushed out of the wedge along the bisector of its face normals and not offset again along a face normal, so rays spawned behind a wedge wider than 90 degrees no longer start inside the object |
| version | 15aeaf9 | `pyproject.toml`, `src/sionna/rt/__init__.py`, `.gitignore` | `2.2.1+weber.1` (PEP 440 local label; `importlib.metadata.version("sionna-rt")` and every campus_rt run record it) |
| [PR #103](https://github.com/NVlabs/sionna-rt/pull/103), issue #81 (weber.2) | d120c31 | `path_solvers/paths.py`, a new unit test | Path packing without path-count-dependent CUDA specialisation: fewer kernel compilations, 6 % shorter EX1 run on gpu24 (475 against 505 s), GPU peak back to 2.0.1's level; same channels (W9 against weber.1: correlation min 0.9999) |
| version | a141263 | `pyproject.toml`, `src/sionna/rt/__init__.py` | `2.2.1+weber.2` (the first weber.2 tag, 885a1ed, stored CRLF line endings and was re-made; same content as the wheel) |

Known limitation left by #97: for dielectric wedges both Fresnel coefficients are still evaluated at the incident ray's angle to each face (`|ki · n0|`, `|ki · nn|`), whereas Luebbers' heuristic evaluates R_n at the diffracted ray's angle; a second, smaller TX/RX asymmetry for lossy wedges.

Not included (each could be a later build with its own check): PR #76 (collision-resolving candidate de-duplication; it also changes the hash-table constant that `campus_rt/rtlib/solver.py` sets), PR #77, #95, #98, #99, #102 (unused features).

## Requirements

mitsuba 3.9.1 and drjit 1.5.0 (pinned by v2.2.1), and an NVIDIA driver of 535 or newer (drjit 1.5 needs the OptiX 8.0 interface; it refuses 560-565 itself).

- **Driver 570 or newer: the official drjit wheel.** Measured on 570.133 (gpu48), 580.178 (gpu24), 580.196 (sionna48) and 610.88 (local Windows).
- **Driver 535-559: the patched drjit-core** in `weber/drjit/` (copysign emitted as bit operations, same bits). The OptiX compiler of these drivers lacks the PTX instruction `copysign.f32`, so the official core aborts at the first trace (`New backend is missing implementation for PTX intrinsic optix.ptx.copysign.f32`; seen on sionna48 with 535.309 before its upgrade). The patched core matches the official one on 570 and 580 (wedge fields to −146 dB, W7 within run-to-run noise); on 535 itself it is untested, as no host keeps that driver.

## Environments

`sionna_weber` (the weber.2 wheel since 2026-12-19) on local Windows, gpu24 and sionna48, and `sionna_221` (upstream 2.2.1 from PyPI, the control) on local Windows and gpu24; Python 3.12, with pyyaml and torch (rtlib needs both; none in local sionna_221). gpu48 has no env yet (a temporary one passed the checks and was removed). The shared `eiwmac` envs are untouched (freezes before and after in `env/`).

## Validation

Recorded in `campus_rt/results/sionna_weber/` (canonical diffraction, transmission and absorber checks, trunk facets, scene comparison against 2.0.1, cost, convergence). Summary in that folder's README.

## weber.3: path tracking

How it works is explained in [TRACKING.md](TRACKING.md). `rtflow/tests/test_evaluate_chains.py` checks it against ray launches in Sionna's own street scene.

Tag `v2.2.1-weber.3` = f52c39b (2026-12-20), branch `weber/2.2.1-track` (worktree `eiw_mac/sionna_rt_weber_track`), six commits on top of tag `v2.2.1-weber.2`; release bundle `release/v2.2.1-weber.3/` (README there). It adds path tracking for the campus snapshot world ([design notes](../rtflow/docs/history/PATH_TRACKING.md)):
- `PathSolver.evaluate_chains`: solves given interaction chains (types, objects, primitives, local edge of a diffraction) on the current scene with the image method and the field calculator, without rays or hash tables; line of sight tested directly, reflection planes from the current triangles, wedges rebuilt and turned toward the incident ray, invalid chains dropped before the field calculator, input chain of every output path returned;
- `ImageMethod`: opt-in `candidates`, `strict_objects`, `orient_wedges` (defaults keep the weber.2 code path);
- `Paths.buffer_rows`: path slot and oriented diffracting wedge of every buffer row.
Wheel built from the tag on sionna48 (`weber/dist/`; the pilot's installed wheel, built from the Windows working tree, differs only in CRLF line endings of 84 files). Installed in the sionna48 venv `~/venvs/sionna_weber3` and the local `C:/Users/Weber/venvs/sionna_weber3`, layered on the `sionna_weber` conda env (whose weber.2 stays); a full env clone failed (conda terms-of-service prompt, 4.8 GB free disk). Checks: campus_rt `results/campus_pku/v04/world_sim/path_tracking/RESULTS.md`, LESSONS 56-61; code reviews by Sol and Neon in the same folder. Known: strict object checks reject valid refraction chains where faces coincide; the double return of diffraction paths (one per face labelling) is fixed by canonical face labelling (8258ce6, f52c39b); paths crossing a body edge switch in one step (no diffraction around agents, campus_rt T4).
