# sionna-rt-weber

A build of [NVlabs/sionna-rt](https://github.com/NVlabs/sionna-rt) 2.2.1 for ray tracing moving scenes at 1 ms. It adds two things to upstream:

1. **Correct edge diffraction.** It includes three upstream pull requests that are not yet merged:
   - [#97](https://github.com/NVlabs/sionna-rt/pull/97): the wedge diffraction matrix in Kouyoumjian–Pathak form;
   - [#90](https://github.com/NVlabs/sionna-rt/pull/90): diffraction behind wedges wider than 90°;
   - [#103](https://github.com/NVlabs/sionna-rt/pull/103): faster path packing.

   On a metal corner, the field matches a float64 reference to −42 dB NMSE; upstream 2.2.1 reaches −19.5 dB.
2. **Path tracking** (weber.3). `PathSolver.evaluate_chains` re-solves known interaction chains on the scene as it is now, without launching rays. The channel of a moving scene then becomes continuous over time, and computing it at every millisecond becomes affordable.

It also ships **rtflow**, the complete set of tools we built around the engine. They take a 3D model of a place and produce checked channels, for still scenes (three ray-tracing passes) and for moving worlds (path tracking at 1 ms). The tools are open; the scenes we simulate are not.

## Guides

- **→ [The recommended simulation flow](rtflow/docs/SIMULATION_FLOW.md)**: from a 3D model to checked channels; still scenes in three passes, moving scenes with tracking
- **→ [Recommended simulation parameters](rtflow/docs/PARAMETERS.md)**: every setting we run, each with its source
- **→ [How path tracking works](weber/TRACKING.md)**: the idea, the API and a runnable demo
- **→ [Running a tracked world, step by step](rtflow/docs/TRACK_PIPELINE.md)**: unattended run, checks, packing, fetching and export
- **→ [The tools (rtflow) and how to set up a site](rtflow/README.md)**: what each module and tool does
- **→ [Run formats](rtflow/docs/RUN_FORMAT_4.md)**: what a stored run contains ([still](rtflow/docs/RUN_FORMAT.md), [with transmission](rtflow/docs/RUN_FORMAT_2.md), [snapshots](rtflow/docs/RUN_FORMAT_3.md), [tracked](rtflow/docs/RUN_FORMAT_4.md))
- **→ [Lessons learned](rtflow/docs/LESSONS.md)**: what each round of simulation work taught us, and on what evidence
- **→ [What the build changes, and how it was validated](weber/PATCHES.md)**: patches, driver rule and checks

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
