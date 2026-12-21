# sionna-rt-weber

A build of [NVlabs/sionna-rt](https://github.com/NVlabs/sionna-rt) 2.2.1 for ray tracing moving scenes at 1 ms. It adds two things to upstream:

1. **Correct edge diffraction.** It includes three upstream pull requests that are not yet merged:
   - [#97](https://github.com/NVlabs/sionna-rt/pull/97): the wedge diffraction matrix in Kouyoumjian–Pathak form;
   - [#90](https://github.com/NVlabs/sionna-rt/pull/90): diffraction behind wedges wider than 90°;
   - [#103](https://github.com/NVlabs/sionna-rt/pull/103): faster path packing.

   On a metal corner, the field matches a float64 reference to −42 dB NMSE; upstream 2.2.1 reaches −19.5 dB.
2. **Path tracking** (weber.3). `PathSolver.evaluate_chains` re-solves known interaction chains on the scene as it is now, without launching rays. The channel of a moving scene then becomes continuous over time, and computing it at every millisecond becomes affordable.

**→ [How path tracking works, and the recommended simulation flow](weber/TRACKING.md)**

## Builds

| Tag | What it is |
|---|---|
| [`v2.2.1-weber.3`](../../releases/tag/v2.2.1-weber.3) | weber.2 + path tracking (latest; wheel and bundle in the release) |
| `v2.2.1-weber.2` | 2.2.1 + PRs #97, #90, #103 |
| `v2.2.1-weber.1` | 2.2.1 + PRs #97, #90 |

Only the latest build has a release. Older builds can be built from their tags: `pip wheel --no-deps .` in a checkout of the tag.

Install into its own environment. It needs Python 3.12, mitsuba 3.9.1, drjit 1.5.0 and an NVIDIA driver of 570 or newer; driver 535–559 works with the patched drjit core in the release bundle.

```bash
pip install --no-deps sionna_rt-2.2.1+weber.3-py3-none-any.whl
```

## Where things are

| Branch | Content |
|---|---|
| `weber/2.2.1` (this page) | the records: patch notes ([`weber/PATCHES.md`](weber/PATCHES.md)), the tracking guide and demo, checksums |
| `weber/2.2.1-track` | the code of weber.3 |
| `weber/2.2.1-pr103` | the code of weber.2 |
| `pr90`, `pr97`, `pr103` | the upstream pull requests as merged here |
| `main` | upstream `main`, for comparison |

Upstream's README: [README_upstream.md](README_upstream.md). License: Apache-2.0, as upstream.
