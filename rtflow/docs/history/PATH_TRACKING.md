# Path tracking across snapshots (plan, rev 1, 2026-12-20)

> A record of December 2026, not kept up to date. The present flow is in [SIMULATION_FLOW.md](../SIMULATION_FLOW.md). Files it names under `results/` belong to our site, which is not public.

New feature of our Sionna RT build (`sionna_rt_weber`, tag weber.3) and of the snapshot world (item 66). Draft and
reviews: `results/campus_pku/v04/world_sim/path_tracking/` (`draft_v0.md`, `review_Sol.md` by Sol xhigh,
`review_Neon.md` by Neon high). Status: approved by the owner (2026-12-20); implemented and tested in the test round (engine branch `weber/2.2.1-track`, commit 5b7a56f; campus_rt `rtlib/track.py`, `tools/track_eval.py`, `tools/track_analyse.py`). Results: `results/campus_pku/v04/world_sim/path_tracking/RESULTS.md`, LESSONS 56-61.

## Summary

Ray launching keeps its job of finding paths. A new engine entry, `PathSolver.evaluate_chains`, re-solves a given list
of interaction chains on the current geometry with Sionna's own image method and field calculator, without rays and
without hash tables. Every chain found for a link anywhere in its pool is evaluated on a 10 ms grid. Whether a path
exists at a given time then depends only on geometry, so the remaining appearances and disappearances are real
events, located to 10 ms. Interpolation to 1 ms only bridges 10 ms gaps and pairs paths by chain identity.

## Why

In WT1 the shadowed walks lose 15-55 % of first-pass power to unpaired paths between 100 ms snapshots and 4-15 % at
25 ms (`t2/table_hermite_linear.md`, column "unpaired"); a 1 mm move dropped a path with 4.9 % of the power
(`WT1A/flicker_N.json`). A chain is found only when a launched ray passes near the receiver, so long and grazing chains
come and go with sampling. Their geometry, however, is fully determined once the chain is known: the image method
places the reflection points, the edge equation places the diffraction point, and occlusion is one ray test per
segment. Re-solving known chains therefore removes the sampling dropouts while ray count still sets completeness.

## Engine change (weber.3)

The default `PathSolver.__call__` stays bitwise identical to weber.2; everything below is opt-in.

1. **Chain export.** `Paths` gains lazy chain descriptors: per depth the interaction type, object and primitive, and
   for diffraction the wedge as (primitive, local edge) valid for that primitive plus the undirected edge
   (object, min vertex, max vertex). Today the wedge record is lost (`local_edge` is stale after `swap_faces`).
2. **`PathSolver.evaluate_chains(scene, chains, ...)`.** Builds a `PathsBuffer` from the chains, runs `ImageMethod`,
   drops invalid chains, runs `FieldCalculator`, and returns `Paths` plus, for every output path, the index of its
   input chain. Four fixes the reviews found in plain injection:
   - reflection planes come from a vertex of the current triangle (the image method reads planes from the buffer
     vertices, which start at zero);
   - LOS is tested directly as the launcher does (through the image method it corrupts `k_tx`);
   - wedges are rebuilt from the current mesh and oriented toward the incident ray (`ImageMethod` never swaps faces,
     so about half of the rebuilt wedges would be rejected);
   - a hit must be on the requested object: refraction today accepts any surface, so a shelter chain could turn into a
     transmission through a wall or a body; reflection keeps Sionna's coplanar slide only within the same object.
   `probs = 1` and `samples_per_src = 1` are exact for these interactions (they enter only the diffuse term).
3. **Scope.** First pass (LOS, specular, lit-region diffraction, depth 6) and third pass (thin-sheet transmission).
   The diffuse pass keeps scatterer-key matching (HANDOFF section 8, to-do 2).

## World side (campus_rt)

- **Chain sidecar** per snapshot with stable object ids (name rank, LESSONS 53), scene and pass provenance, checksums;
  the run format moves to `campus_rt.rt_run/4`. Agent meshes keep their topology, so their primitive and edge ids are
  stable; chains on parked agents are filtered out.
- **Pool** per link: the union of chains discovered over the whole episode for short test worlds, a sliding window
  for long worlds; ±1, ±2, ±5 snapshots and the whole episode are compared in the timing tests. Pool misses are
  counted apart from geometric failures.
- **`tools/world_track.py`** evaluates each station's pool on the 10 ms grid; static-geometry spans batch all ticks in
  one call. De-duplication runs after evaluation (two coplanar triangles can yield the same path).
- **`rtlib/interp.py`** pairs by chain key; gates stay as checks, and the coefficient-step gate (LESSONS 54) stays for
  any interval that is not refined.

## Validation

- **V0 equivalence.** weber.3 with the feature off equals weber.2 bitwise on the T0/T1 fixtures. Replaying the chains
  the launcher found at a tick reproduces its coefficients, delays, directions and Doppler to float32 tolerance (not
  bitwise: the plane point differs). Keys exported in one process give the same paths in another.
- **V1 no false paths.** Synthetic fixtures: plate, rotating plate (forces a face swap), coplanar split wall, parallel
  plane 4 mm off a wall, welded collinear eave, wedge across its lit/shadow boundary, shelter beside a brick wall, LOS
  toggle, moving-object Doppler. A float64 checker (occlusion, reflection law, Keller cone, allowed sheets) audits a
  sample of recovered paths, and multi-seed high-ray traces corroborate them.
- **V2 continuity.** Flicker N/S (target: unpaired near 0, worst correlation > 0.999) and the WT1 shadow, corner,
  crossing and shelter windows at 25/50/100/200 ms, before and after. Truth at held-out ticks comes from multi-seed
  discovery plus deterministic evaluation, because the old single-seed 5 ms truth carries the same dropouts.
  Targets stay median <= -25 dB, p95 <= -15 dB.
- **V3 time.** Per stage (scene update, discovery, pool, image method, fields, I/O) cold and warm, peak memory, pool
  sizes; overall wall time per simulated second at matched error, against 0.18 s/link discovery. Also tested: whether
  tracking allows fewer rays or sparser discovery.

## Order (each step starts after the previous one is checked)

1. Engine weber.3: export, `evaluate_chains`, four fixes; CPU tests locally on tiny scenes; wheel into a new
   `sionna_weber3` env on sionna48 and gpu24 (existing envs and the PROD preset unchanged).
2. V0 on the servers.
3. V1 fixtures and checker.
4. World side: sidecar, pool, `world_track.py`, keyed interpolation.
5. Fresh discovery with weber.3 on the WT1 windows (old files lack wedge identity), then V2 and V3; LESSONS and
   HANDOFF updated. Sol and Neon review the engine diff before step 2.

## Known limits

A brief reflection from a passing car that no discovery snapshot catches stays missing; discovery spacing (100 ms)
bounds this. Rotation of agents is still not in the Doppler (one translational velocity per part, LESSONS 52).
Evaluation cost on the 10 ms grid, mostly the scene update per tick when agents move, is unmeasured until V3.

## Measured settings (test round, one seed; RESULTS.md)

- Solve the tracked chains every 1 ms wherever the channel is shadowed or a blocker is near (0.05-0.14 s per tick per station); interpolation between solved snapshots holds in line of sight up to 100 ms (pedestrian, open), 20 ms (corner) and 50 ms (cyclist, open).
- Discover (launch) about every 3 cm of motion in shadow and every 7-13 cm in line of sight; a pool of the neighbouring launches suffices.
- Differences from rev 1 as implemented: the run-format change (`campus_rt.rt_run/4`, chain sidecars) is not made yet; the test pooled chains from the stored WT1 paths in one process. Pass 3 is solved without the strict object check (LESSONS 61).
