# sionna-rt-weber

A build of [NVlabs/sionna-rt](https://github.com/NVlabs/sionna-rt) 2.2.1 for ray tracing moving scenes at 1 ms, together with **rtflow**, the complete set of tools we built around it. The tools take a 3D model of a place and produce checked channels. They are open; the scenes we simulate are not. Runs open in the companion **[RT viewer](https://github.com/Weber-PKU/rt_viewer)** ([v1.0.0](https://github.com/Weber-PKU/rt_viewer/releases/tag/v1.0.0)).

## Key features

1. **Path tracking at every millisecond.** Upstream Sionna can only launch rays again at each instant. Paths then come and go with the sampling, and launching every 1 ms is far too slow. Here, ray launches every 10 ms only *discover* interaction chains. The new `PathSolver.evaluate_chains` re-solves every known chain on the scene as it is at each millisecond.
   - It reproduces the launch: unreproduced power median 1e-7, delay error ≤ 2.7 ps.
   - Solving a station's whole pool takes 0.05–0.14 s; a launch for four stations takes about 19 s.
   - In an 8 s campus pilot, 90 of 256,000 one-millisecond steps changed by more than 3 dB. → [How path tracking works](weber/TRACKING.md)
2. **Correct edge diffraction.** It includes three upstream fixes that are not yet merged (PRs [#97](https://github.com/NVlabs/sionna-rt/pull/97), [#90](https://github.com/NVlabs/sionna-rt/pull/90), [#103](https://github.com/NVlabs/sionna-rt/pull/103)).
   - On a metal corner the field matches a float64 reference to −42 dB NMSE, against −19.5 dB for upstream 2.2.1.
   - Behind wedges wider than 90°, such as the edges of a tree trunk, it finds every diffracted path in our tests (e.g. 120 of 120 receivers at 120°); upstream finds none.
   - A 12-sided trunk is within 0.13 dB of the exact cylinder. → [What the build changes](weber/PATCHES.md)
3. **Trace once, synthesise any antenna.** Runs trace single-element V/H ports and store every path. Any panel, polarisation, orientation, frequency grid and time instant is applied offline, without tracing again. The viewer and the export script give the same channel, bit for bit. → [Simulation flow](rtflow/docs/SIMULATION_FLOW.md)
4. **Reproducible diffuse scattering.** Diffuse scattering is random in Sionna. Here each launch's scatterer set is stored and re-solved exactly at export time. On the machine that made a run, the re-solve is exact. → [Run format](rtflow/docs/RUN_FORMAT_4.md)
5. **An unattended pipeline that checks itself.**
   - Runs resume by themselves after a crash.
   - Acceptance checks re-solve sampled ticks from scratch; the pilot matched its store to −68 dB.
   - Every block carries a checksum.
   - Each run becomes a self-contained viewer project recording the engine, tool and site versions. → [Running a tracked world](rtflow/docs/TRACK_PIPELINE.md)

Also included:
- **No silently lost paths:** `GuardedTracer` sizes Sionna's buffers so no path is dropped, and removes the duplicates Sionna returns.
- **Moving worlds:** pedestrians, cyclists and cars on collision-free trajectories, with sourced body and vehicle materials.
- **Sourced parameters:** every recommended parameter cites a 3GPP or ITU source or our own lessons.

## Guides

- **→ [The recommended simulation flow](rtflow/docs/SIMULATION_FLOW.md)**: from a 3D model to checked channels; still scenes in three passes, moving scenes with tracking
- **→ [Recommended simulation parameters](rtflow/docs/PARAMETERS.md)**: every setting we run, each with its source
- **→ [How path tracking works](weber/TRACKING.md)**: the idea, the API and a runnable demo
- **→ [Running a tracked world, step by step](rtflow/docs/TRACK_PIPELINE.md)**: unattended run, checks, packing, fetching and export
- **→ [The tools (rtflow) and how to set up a site](rtflow/README.md)**: what each module and tool does
- **→ [Run formats](rtflow/docs/RUN_FORMAT_4.md)**: what a stored run contains ([still](rtflow/docs/RUN_FORMAT.md), [with transmission](rtflow/docs/RUN_FORMAT_2.md), [snapshots](rtflow/docs/RUN_FORMAT_3.md), [tracked](rtflow/docs/RUN_FORMAT_4.md))
- **→ [Lessons learned](rtflow/docs/LESSONS.md)**: what each round of simulation work taught us, and on what evidence
- **→ [What the build changes, and how it was validated](weber/PATCHES.md)**: patches, driver rule and checks
- **→ [RT viewer](https://github.com/Weber-PKU/rt_viewer)** (v1.0.0): open a run, play a tracked world at 1 ms, check its health, export channels

## Builds

| Tag | What it is |
|---|---|
| [`v2.2.1-weber.3`](https://github.com/Weber-PKU/sionna-rt-weber/releases/tag/v2.2.1-weber.3) | weber.2 + path tracking (latest; wheel and bundle in the release) |
| `v2.2.1-weber.2` | 2.2.1 + PRs #97, #90, #103 |
| `v2.2.1-weber.1` | 2.2.1 + PRs #97, #90 |

Only the latest build has a release. Older builds can be built from their tags: `pip wheel --no-deps .` in a checkout of the tag.

Install into its own environment. It needs Python 3.12, mitsuba 3.9.1, drjit 1.5.0 and an NVIDIA driver of 570 or newer; driver 535–559 works with the patched drjit core in the release bundle.

```bash
pip install --no-deps sionna_rt-2.2.1+weber.3-py3-none-any.whl
```

## Where things are

| Path or branch | Content |
|---|---|
| `weber/main` (this page) | the engine (weber.3 source in `src/`), the tools in [`rtflow/`](rtflow/), and the records in [`weber/`](weber/): patch notes, the tracking guide and demo, checksums. Maintained here from now on |
| `weber/2.2.1` | the records before 2026-12-20 (kept as they were) |
| `weber/2.2.1-track` | the code of weber.3 as tagged |
| `weber/2.2.1-pr103` | the code of weber.2 |
| `pr90`, `pr97`, `pr103` | the upstream pull requests as merged here |
| `main` | upstream `main`, for comparison |

Upstream's README: [README_upstream.md](README_upstream.md). License: Apache-2.0, as upstream.
