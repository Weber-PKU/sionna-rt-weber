# Path tracking: test results (2026-12-20, item 66)

> A record of December 2026, not kept up to date. The present flow is in [SIMULATION_FLOW.md](../SIMULATION_FLOW.md). Files it names under `results/` belong to our site, which is not public.

## Summary

The test round confirms that path tracking works. Re-solving the chains that ray launching found, with sionna-rt 2.2.1+weber.3 (`PathSolver.evaluate_chains`), reproduces the launched paths. It costs 0.05–0.14 s per tick for a whole station, so every chain can be solved directly at every 1 ms. Ray launching is then needed only to discover chains.

Tracking removes the sampling dropouts. It cannot remove the model's own on/off switches: high-order reflections that switch on and off in shadow, and line of sight cut by a passing body. These switches set the bounds below.

| Setting | Bound found | Evidence |
|---|---|---|
| Solving the tracked chains | every 1 ms wherever the channel is shadowed or a blocker is near | interpolation from anchors meets p95 ≤ −15 dB in shadow only at ≤ 5 ms (pedestrian), not even at 2 ms (cyclist) |
| Interpolation between solved snapshots (open or corner, line of sight) | up to 100 ms (pedestrian, 13 cm) in the open, up to 20 ms at a corner, up to 50 ms for a cyclist in the open | tables 1 and 3 |
| Discovery (ray launching) | about every 3 cm of motion in shadow (pedestrian 20 ms, cyclist 5–10 ms), every 7–13 cm in line of sight | table 2, pool miss p95 ≤ 1 % |

All numbers rest on one seed and one walk per kind. The runs are the WT1 world runs (PROD first pass, depth 6, 2.56e8 rays): pedestrians at 1.34 m/s, cyclists at 6 m/s, and the scripted standing-car and person-crossing worlds. The shelter run adds the third pass.

The reference channel at a tick solves every chain found anywhere in the run, through the 4 × 8 panel at the 14 RBG centres. It uses the first pass, plus the third pass for the shelter. The diffuse pass is not tracked.

## Method

- **Discovery.** Every launched path of every WT1 snapshot is turned into a chain: types, object, triangle, and for a diffraction the edge recovered from its stored point. Chains are pooled per station.
  - Stored points lie on their named triangles within 2.1e-5 m and on their recovered edges within 8.4e-6 m in all 11 runs. This proves the object-id mapping.
- **Evaluation** (`tools/track_eval.py`). The pool is solved at every 5 ms (WT1T), and at every 1 ms in four runs (`*_g1`).
- **Duplicates.** Two chains that give the same solved path (coplanar triangles, the two face labellings of one edge) are kept once. The analysis counts a path as found when any of its chains is in the pool.
- **Comparison** (`tools/track_analyse.py`). Five methods are compared against the reference at the ticks between anchors:
  - *before:* the WT1A method (launched paths at the anchors, paired by gates);
  - *after:* tracked chains at the anchors, paired by chain, with the coefficient-step gate of LESSONS 54;
  - pools of different discovery spacing;
  - all chains, which bounds the interpolation error alone.

## Equivalence and cost

**Re-solving at a snapshot reproduces the launch** (11 runs, about 3,900 snapshot ticks).
- The launched power left unreproduced has a median of about 1e-7 and a 95th percentile ≤ 1.1e-4. Ten ticks exceed 1 %; these are paths at a visibility boundary.
- The power-weighted coefficient error has a median of about 1e-8. The delay error is ≤ 2.7e-12 s. The Doppler error is ≤ 0.08 Hz, and ≤ 0.23 Hz in the shelter run.
- On Sionna's example scenes (box, wedge) the reproduction is exact. Without refraction, the only mismatches are paths that the launch itself returns twice.

**Cost.**
- One solve of a station's pool takes 0.054–0.135 s at the median: 3k–49k chains, up to 16 links (flicker_S: 44k chains, 16 links, 0.135 s). The first solve compiles in 0.12–0.23 s.
- A 2 s walk solved at every 1 ms took 127–162 s.
- A launch costs 0.18 s per link at 8 receivers per call (t1), i.e. 2.9 s per snapshot for a 16-link station. Re-solving is therefore about 20 times cheaper per tick than launching.

## Table 1: interpolation before and after tracking, NMSE median / p95 (dB), snapshots every 5 ms as reference

(`../WT1TA/tables.md`)

| Run | 10 ms | 20 ms | 50 ms | 100 ms |
|---|---|---|---|---|
| ped_0_open | -28.0/-19.5 → **-44.5/-26.1** | -28.7/-16.5 → **-40.9/-25.4** | -27.0/-16.6 → **-36.2/-21.4** | -25.1/-15.2 → **-32.7/-18.4** |
| ped_2_corner | -29.0/-14.8 → **-40.6/-18.2** | -28.6/-14.7 → **-37.1/-15.8** | -27.0/-9.9 → **-31.6/-11.0** | -23.2/-10.9 → **-25.8/-11.0** |
| ped_4_shadow | -16.5/0.1 → **-25.4/-6.9** | -15.5/-0.4 → **-22.3/-8.0** | -13.2/0.5 → **-16.4/-2.1** | -10.8/-2.7 → **-13.1/-3.7** |
| cyc_0_open | -28.9/-18.6 → **-34.8/-23.4** | -27.7/-18.2 → **-32.6/-21.1** | -24.7/-16.7 → **-27.5/-18.8** | -21.7/-14.6 → **-23.8/-11.2** |
| cyc_2_corner | -24.7/-10.6 → **-30.1/-13.3** | -23.2/-9.2 → **-26.6/-9.4** | -19.7/-3.9 → **-22.7/-3.9** | -16.2/-3.0 → **-17.3/-1.6** |
| cyc_4_shadow | -10.3/-3.9 → **-18.4/-6.8** | -9.2/-1.2 → **-15.6/-4.8** | -8.3/-2.1 → **-11.4/-2.6** | -7.0/0.1 → **-8.5/0.5** |
| agents_standing_car | -17.8/-17.6 → **-59.0/-38.6** | -17.8/-17.7 → **-54.2/-37.1** | -17.8/-17.5 → **-49.6/-31.8** | -17.8/-17.4 → **-43.5/-29.8** |
| agents_person_crossing | -20.5/-5.8 → **-33.1/-9.4** | -20.3/-4.9 → **-25.7/-4.9** | -18.0/1.4 → **-23.6/1.3** | -13.7/7.8 → **-15.5/7.7** |
| shelter (passes 1 + 3) | -38.8/-29.1 → **-54.0/-30.0** | -37.9/-28.5 → **-47.5/-28.7** | -34.7/-24.8 → **-38.2/-24.8** | -32.9/-20.3 → **-33.7/-20.5** |

Tracking gains 5–17 dB in the median at 10 ms and less at 100 ms, where the interpolation itself limits. The standing UE's floor of −17.8 dB before tracking is the power of chains that the launch at that position never finds.

## Table 2: discovery spacing, power share of reference paths missing from the pool, p95 (%)

| Run | 10 ms | 20 ms | 50 ms | 100 ms | 200 ms | 500 ms | 1000 ms |
|---|---|---|---|---|---|---|---|
| ped_0_open | 0.0 | 0.0 | 0.0 | 0.2 | 0.2 | 7.6 | 7.6 |
| ped_2_corner | 0.0 | 0.0 | 0.0 | 0.8 | 5.0 | 5.0 | 12.3 |
| ped_4_shadow | 0.0 | 0.1 | 7.1 | 22.7 | 23.1 | 33.7 | 42.7 |
| cyc_0_open | 0.0 | 0.1 | 3.5 | 7.6 | 5.2 | 5.7 | 10.7 |
| cyc_2_corner | 0.0 | 0.8 | 4.5 | 7.2 | 10.6 | 15.5 | 18.4 |
| cyc_4_shadow | 1.9 | 5.4 | 22.6 | 24.6 | 62.7 | 62.8 | 64.1 |
| agents_standing_car | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.1 | 0.1 |
| agents_person_crossing | 0.9 | 1.4 | 4.4 | 4.3 | 4.3 | 4.5 | 4.5 |
| shelter | 0.0 | 0.0 | 0.0 | 0.0 | 11.8 | 33.6 | 33.6 |

The spacing that matters is the distance moved: about 3 cm in shadow, 7–13 cm in line of sight.

## Table 3: the 1 ms reference (every chain solved at every 1 ms), all chains, with gate, NMSE median / p95 (dB)

| Run | 2 ms | 5 ms | 10 ms | 20 ms |
|---|---|---|---|---|
| ped_2_corner | -59.9/-28.1 | -52.2/-23.9 | -46.9/-20.5 | -40.2/-17.2 |
| ped_4_shadow | -45.6/-18.2 | -37.8/-15.0 | -32.0/-11.9 | -25.0/-9.0 |
| cyc_4_shadow | -28.4/-12.2 | -25.2/-10.7 | -21.4/-7.7 | -17.7/-4.8 |
| agents_person_crossing | -64.7/-25.5 | -48.0/-20.8 | -40.9/-12.0 | -31.3/-4.8 |

Paths valid at only one of two anchors 10 ms apart carry 22–32 % of the power (p95) in shadow and 31 % during the person crossing. In the shadow walks, only 10–24 % of that power has a geometric successor (same types, delay within 5 cm, direction within 3°). The rest is mostly 3–5-bounce reflections that switch on and off, and the line of sight cut by the walking person.

The 1 mm flicker test confirms this. With every chain re-solved, station N link 13 still loses a path carrying 4.9 % of its power after a 1 mm move, so that loss is a switch of the model, not a sampling dropout.

## Open points

1. **Diffraction duplicates: resolved (2026-12-20, LESSONS 60).** Two mechanisms: one chain solved twice, and one edge labelled from either face (both labellings give the same field to −103 dB). Fixed in rtlib and in the engine; see the second round below. Launched channels traced before the fix carry the copies, and so do the WT1T tracked solutions.
2. **Strict object check.** It rejects valid refraction chains in Sionna's street canyon (3.3 % of the power). Neon traces this to a receiver inside a building whose floor face coincides with the ground. The third pass is therefore solved without the strict check, keeping only paths refracted by allowed objects.
3. **Diffuse pass.** Tracked on a fixed scatterer set; see the second round below.
4. **Discovery cost.** At the spacings of table 2, discovery dominates the cost. Fewer rays per launch at denser spacing is untested.
5. **Code reviews.** `review_code_Sol.md` and `review_code_Neon.md`. The fixes made: the pass-3 filter, edge-aware solved keys, equivalence and pairing through aliases. Not yet fixed: zero-depth inputs in the engine, edge keys on a 0.1 mm grid, and the parked-agent filter.

## Second round (2026-12-20, 02:50–07:00 PST, after the owner's go-ahead)

Data: `../WT1D/` (JSON and logs). One seed, one window per kind; first pass from WT1, diffuse pass re-launched with the WT1 pass-2 settings (4e6 rays, discovery every 10 ms).

**Diffuse tracking (LESSONS 62).** Equivalence against the launch at discovery ticks, and interpolation of the diffuse part alone against its 1 ms solution (NMSE median / p95, dB, all chains of the window):

| Run (window) | paths/tick | recall min | missed power median / max | 2 ms | 5 ms | 10 ms | pool miss at 20 ms discovery, p95 |
|---|---|---|---|---|---|---|---|
| pedestrian shadow (0–500 ms) | 5.8 k | 99.84 % | 4.8e-4 / 6.5e-3 | −45.7 / −35.5 | −41.8 / −31.3 | −36.9 / −29.9 | 0.01 % |
| pedestrian corner (0–500) | 107 k | 99.98 % | 8.1e-5 / 5.2e-4 | −49.8 / −39.8 | −47.4 / −37.9 | −42.9 / −35.3 | 0.01 % |
| cyclist shadow (0–500) | 6.2 k | 99.84 % | 4.2e-4 / 6.5e-3 | −36.8 / −30.9 | −33.5 / −26.9 | −30.8 / −24.6 | 0.04 % |
| person crossing (800–1200) | 98 k | 99.87 % | 4.4e-4 / 5.5e-4 | −32.7 / −22.8 | −29.3 / −19.0 | −26.8 / −18.2 | 0.51 % |

Solving costs 0.04 s per tick per link in shadow and 0.36–0.39 s at the corner and near the crossing person (one link per run here). Field error ≤ 7e-9 everywhere. The pool key changed after review 3 (suffix triangles in the key, points-only de-dup); the pedestrian-shadow equivalence is unchanged with it (`ped4_r3.json`).

**First-pass store (LESSONS 63).** 2 s runs, every 1 ms solved (WT1TG `*_g1`, made before the de-dup fixes, so a few copies are included). NMSE of the decoded panel channel against the exact one:

| Run | knots every | median | p95 | worst tick | MB/s per link |
|---|---|---|---|---|---|
| pedestrian shadow | 1 ms | −67.2 | −63.3 | −56.2 | 2.33 |
| | 2 ms | −61.4 | −55.0 | −1.6 | 1.51 |
| cyclist shadow | 1 ms | −66.3 | −62.9 | −56.9 | 4.29 |
| | 2 ms | −59.5 | −25.3 | +3.0 | 2.98 |
| pedestrian corner | 1 ms | −70.4 | −64.2 | −60.5 | 4.89 |
| person crossing (0.4 s) | 1 ms | −73.7 | −67.1 | −64.5 | 0.99 |
| | 2 ms | −73.3 | −66.5 | −17.7 | 0.86 |

Knots every 5 ms are worse still (`*_p1_store_k.json`). The codec round-trips its integer arrays exactly (Sol and Neon, review 3).

**Engine checks.** `tools/check_track_engine.py` (fixed to use the shared solved key): wedge and box reproduce every launched path (field error ≤ 1.4e-12) at the launch point and after moves of 1 cm to 2 m. In the street canyon, 13 of 555 paths of the receiver placed inside a building do not match: transmission through the building bottom and the coincident floor face hits either material on a float tie (same delay, field 3–37 % apart). Campus receivers are outdoors and buildings opaque, so this case does not arise there. Canonical face labelling: `check_canonical_faces.py` (Sionna scenes: identical, no edge there is lit on both faces) and `check_canonical_campus.py` (flicker_S, station S: copies 8–10 → 0 per link; common paths within 4e-5; paths found by one launch only ≤ 9e-5 of the power).

**Code review 3** (`review_code3_Sol.md`, `review_code3_Neon.md`). Fixed: the lit-face test and local frame of canonical labelling (engine f52c39b), launch de-dup separating two edges of one triangle, the diffuse pool key, the empty-launch guard, the 1 mm edge grid (campus_rt 92b2468). Open, minor: the decoder ignores the format id and drops metadata; the store does not yet write the chain table or the diffuse scatterer set; duplicate chain/tick rows and a non-1 ms grid are not refused; the fixed-prefix visibility test uses a 1 mm offset.

