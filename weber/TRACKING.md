# Path tracking in sionna-rt-weber (weber.3)

A ray tracer finds paths by launching rays at random directions. In a moving scene, ray launching has two problems:

- **A path comes and goes with the sampling.** Long and grazing paths are found only when a ray happens to pass near the receiver. In our campus scene, a 1 mm move dropped a path carrying 4.9 % of the link's power.
- **Launching at every millisecond is too slow.** One launch of 2.56e8 rays takes about 19 s for four base stations.

A path, however, is fully determined by its **interaction chain**: which objects and triangles it reflects on, and which edge it diffracts on. Given the chain, the image method places the reflection points, the edge equation places the diffraction point, and one ray test per segment checks occlusion. So weber.3 splits the work in two:

- **Ray launching discovers chains, occasionally.**
- **`PathSolver.evaluate_chains` solves every known chain, at every time step,** on the scene as it is at that moment: devices and objects moved, triangles updated. It uses Sionna's own image method and field calculator, with no rays and no hash tables.

A path then appears or disappears only when the geometry says so: a blocker crosses it, or a reflection point leaves its wall. Solving a station's whole pool takes 0.05–0.14 s, so every chain can be solved at every 1 ms.

```mermaid
flowchart LR
    L["Ray launch<br/>every 10 ms"] -->|new chains| P[("Chain pool<br/>per station")]
    P --> E["evaluate_chains<br/>every 1 ms"]
    W["Moving world<br/>(poses at t)"] --> E
    E --> S["Stored paths<br/>a, τ, f_D, angles"]
    S --> C["Check<br/>re-solve samples"]
    S --> X["Export<br/>channels H(t, f)"]
```

## Try it

[`examples/tracking_demo.py`](examples/tracking_demo.py) runs in Sionna's street-canyon scene. A receiver walks 1 m in 1 cm steps while a car drives by. Rays are launched every 10 steps; every step re-solves the pool and is compared with a fresh launch:

```bash
python tracking_demo.py          # add --cpu without a GPU
```

```
step  70  rx x=10.70 m  pool   7 chains  tracked vs fresh launch   -96.3 dB
100 steps: tracked vs fresh launch NMSE median -104.6 dB, worst -79.5 dB
```

The demo also shows the one thing a caller must handle itself. When an object moves, a reflection point can slide onto a neighbouring triangle. A later launch then finds a second chain for the same path, and both chains solve to it. Key the solved paths by their solved chain, as `path_table` does, so that each path counts once. Without that, the car's reflection is counted twice and the error is −18 dB.

## The API

```python
paths = solver.evaluate_chains(
    scene, src_indices, tgt_indices,        # [N] transmitter and receiver of every chain
    types, shapes, primitives,              # [N, D] interaction type, object_id, triangle per depth
    wedge_local_edges=None,                 # [N] edge 0/1/2 of the diffraction triangle, if a chain diffracts
    vertices=None, probs=None,              # diffuse chains: fixed scatterer points, launch probabilities
    samples_per_src=1, diffraction=True, strict_objects=True)
rows = paths.buffer_rows()                  # input chain, path slot and oriented wedge of every output path
```

- **Chains come from a launch.** Use `paths.interactions`, `paths.objects` and `paths.primitives` of a regular `PathSolver` call. For a diffraction, the local edge is recovered from the stored diffraction point: it is the triangle edge nearest to the point.
- **Object ids differ between processes.** To store chains, store object names, and map them back to `object_id` in each process.
- **Diffuse reflections** are tracked as fixed scatterer points. The launch that finds a point keeps its probability. Re-solving tests occlusion and same-side geometry, then solves the specular rest of the path.
- **The default solver is untouched.** `PathSolver.__call__` gives the same results as weber.2; all new code is opt-in.

## The recommended flow for a moving world

This is the flow our campus simulation uses. It is written up in [`tracking/TRACK_PIPELINE.md`](../rtflow/docs/TRACK_PIPELINE.md); the file format is in [`tracking/RUN_FORMAT_4.md`](../rtflow/docs/RUN_FORMAT_4.md). The tools it names (`track_run.py`, `track_check.py`, `track_export.py`, `pipeline.sh`) are in [`rtflow/`](../rtflow/README.md).

1. **Discover.** Launch rays every 10 ms, 200 ms ahead of the solve, so that a path is known before it appears. Each chain is kept for 1 s after it was last found.
2. **Solve every 1 ms.** Solve each station's pool on the posed world and store every valid path: coefficient, delay, Doppler and angles.
3. **Diffuse.** Launch diffuse every 20 ms and store the scatterer set. Keep a preview of the strongest diffuse paths every 100 ms; re-solve the full set when exporting.
4. **Monitor while running.** At each discovery, check how much power the newly found chains would have added earlier (store gap). This flags paths found late.
5. **Check after the run.** Re-solve sampled ticks from scratch and compare with the store (NMSE ≤ −45 dB). Also check that every block is complete and that the step-to-step continuity is reasonable.
6. **Export** channels for any antenna array and frequency grid from the stored paths.

## What it has been tested on

- **Re-solving reproduces the launch.** Over 11 campus runs and about 3,900 snapshot ticks:
  - unreproduced power: median 1e-7, p95 1.1e-4;
  - delay error ≤ 2.7e-12 s; Doppler error ≤ 0.23 Hz.
  - Sionna's box and wedge scenes reproduce exactly.
  - Details: [`tracking/PATH_TRACKING_RESULTS.md`](../rtflow/docs/PATH_TRACKING_RESULTS.md).
- **8 s campus pilot.** 100 pedestrians, cyclists and cars; 4 stations × 8 UEs; solved at every 1 ms. It ran 8.0 h on one GPU and stored 1.60 GB.
  - The store matches a fresh solve within −68 dB.
  - Of 256,000 steps, 90 change by more than 3 dB.

All numbers rest on one world and one seed.

## Limits

- Paths still switch on and off in one step where the geometry has hard edges. There is no diffraction around moving bodies, so a person's body edge cuts a path within 1 ms. A real body edge fades it over several centimetres.
- Paths that need many interactions are found by launching only now and then. Tracking keeps such a path once it is found, but cannot find it sooner.
- Strict object checks reject a valid refraction chain where two faces coincide.

Design notes: [`tracking/PATH_TRACKING.md`](../rtflow/docs/PATH_TRACKING.md). Patch notes: [`PATCHES.md`](PATCHES.md).
