# What this build changes in Sionna RT

The ray tracer in this repository is [NVlabs/sionna-rt](https://github.com/NVlabs/sionna-rt) 2.2.1 with three fixes that upstream has not merged yet, and with functions for following paths through time. The simulation engine built on it is in `src/sionna/rt/sim` and has its own [manual](../doc/source/simulation/index.md).

| Build | Adds |
|---|---|
| weber.1 | correct diffraction at edges: [PR #97](https://github.com/NVlabs/sionna-rt/pull/97) and [PR #90](https://github.com/NVlabs/sionna-rt/pull/90) |
| weber.2 | fewer kernel compilations and less memory: [PR #103](https://github.com/NVlabs/sionna-rt/pull/103) |
| weber.3 | known chains of interactions solved without rays: `PathSolver.evaluate_chains` |
| weber.4 | launches that lose no path to a full table, and the simulation engine |
| weber.5 | in the simulation engine: antennas of single elements, sites with three sectors, materials for six bands; the ray tracer is that of weber.4 |
| weber.6 | in the simulation engine: changed materials are checked for their limits, and the viewer can edit them |

Each build has a tag, `v2.2.1-weber.<n>`. Checksums of the wheels are in [`wheels_SHA256SUMS.txt`](wheels_SHA256SUMS.txt).

## Diffraction (weber.1)

**PR #97** (issues #84, #85) puts the diffraction matrix of a wedge together in the form of Kouyoumjian and Pathak. Without it, the field jumps by up to 8 dB where the reflection ends, and soft and hard polarisation are swapped for perfect conductors. File: `radio_materials/radio_material.py`.

**PR #90** (issue #89) moves the diffraction point out of the wedge along the bisector of its faces. Without it, no path is found behind an edge wider than 90 degrees, because the ray starts inside the object. Every edge of a tree trunk is of that kind. Files: `path_solvers/sb_candidate_generator.py`, `path_solvers/image_method.py`.

| Test | Upstream 2.2.1 | This build |
|---|---|---|
| Metal corner against a reference in double precision (NMSE) | -19.5 dB | -42 dB |
| Receivers behind an edge of 120 degrees that get their path | 0 of 120 | 120 of 120 |
| Trunk with 12 sides against the exact cylinder | – | within 0.4 dB |

*What remains:* for lossy walls, both reflection coefficients are taken at the angle of the arriving wave. Swapping station and user therefore changes the diffracted field a little. Tests against exact solutions are in [`test/sim/physics`](../test/sim/physics).

## Packing of paths (weber.2)

PR #103 (issue #81) no longer compiles a new kernel for every number of paths. A run with many launches took 6 % less time, with the same channels.

## Solving known chains (weber.3)

A path is fully told by its chain: which triangles it is reflected by and which edge it bends around, in order. `PathSolver.evaluate_chains` computes the paths of given chains on the scene as it is at that moment. It launches no rays. [How it works](../doc/source/simulation/how_it_works.md) shows what this is good for.

- **The chains** come from an ordinary launch: `paths.interactions`, `paths.objects` and `paths.primitives`. A chain that diffracts also names the edge of its triangle.
- **`paths.buffer_rows()`** tells which chain each path belongs to.
- **Diffuse reflections** are given as fixed points with the probability of the launch that found them.
- **Two chains can give one path**, when a reflection point slides from one triangle of a wall to the next. Count paths by the chain they were solved with, or the path counts twice.
- **Object numbers differ between processes.** Store object names.

[`examples/tracking_demo.py`](examples/tracking_demo.py) shows it in 100 lines: a user walks past a moving car, and solved chains are compared with a fresh launch at every step.

`ImageMethod` has three new switches for this (`candidates`, `strict_objects`, `orient_wedges`). Left alone, the solver works as before.

## Launching without loss (weber.4)

Upstream recognises candidates it already has by counters in a table. Two candidates that share a counter are taken for one, so paths get lost unless the table is nearly empty. Here the table holds the whole 64-bit key of every candidate, and no candidate is lost to a collision at four places per path. `Paths.num_candidates` tells how many there were, so a caller sees whether the buffer was large enough. File: `path_solvers/hash_set.py`.

## Requirements

Python 3.12, mitsuba 3.9.1, drjit 1.5.0 and an NVIDIA driver of version 570 or later. For drivers 535 to 559 there is a [patch of drjit](drjit/README.md).

## Left out

Upstream's open PRs #76, #77, #95, #98, #99 and #102 are not included. #76 solves the same problem as weber.4 in another way; the others add functions we do not use.
