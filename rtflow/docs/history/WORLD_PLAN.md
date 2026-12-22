# Snapshot world: plan (revision 2, 2026-12-19)

> A record of December 2026, not kept up to date. The present flow is in [SIMULATION_FLOW.md](../SIMULATION_FLOW.md). Files it names under `results/` belong to our site, which is not public.

Plan by Research Expert, revised after two independent reviews (Sol and Helium, review_261219 (`results/campus_pku/v04/world_sim/review_261219/README.md`)); revision 1 is commit 9daba2c. **This round is a test round:** it proves every step of the chain (assets, motion, tracing, the three passes, storage, interpolation, continuity, viewer, export to the scheduler) on small cases. Production worlds come after the owner reviews the pilot. Section 9 lists what the owner decides now and what waits.

## 1. Aim

The present work splits the channel data into kinds that each need their own tools: static probe sets (stages 3 and 4), walk trajectories (stage 5), pedestrian and cyclist splits, and run groups per purpose. A world replaces them with one model. It is the PROD scene, the four stations, and agents moving on the roads and sidewalks over time; some agents carry a UE. The world is ray traced at snapshot times, and the channel at 1 ms comes from path-level interpolation between snapshots.

The earlier kinds become special cases. A static probe set is a world with one snapshot and no agents, so stage 4 runs unchanged as the first such world. A validation run is a world with dense snapshots. Stage 5 is replaced by this plan.

## 2. The world

| Agent | Geometry | Motion | Sources |
|---|---|---|---|
| Pedestrian | body about 0.45 × 0.25 × 1.7 m, tissue | 1.34 m/s mean (sd 0.26) along sidewalks, with stops | Weidmann 1993; human blocker 0.3 × 1.7 m, TR 38.901 §7.6.4.2 |
| Standing person | the same body | at crossings, entrances, road edges | |
| Cyclist | seated rider; a simple metal frame and wheels compared with none (test T4) | e-bikes at most 25 km/h (6.9 m/s) | GB 17761-2024; speed distribution to be sourced |
| Vehicle | metal shell about 4.6 × 1.8 × 1.45 m; window treatment under test (T4) | at most 20 km/h (5.6 m/s) on campus | PKU vehicle rules §1.6; vehicle blocker 4.8 × 1.4 m, TR 38.901 §7.6.4.2 |

The speed figures are limits; the generator needs sourced distributions below them. Densities come in three levels set by walkway level of service (HCM: level A above 5.6 m² per person). Agents stay on roads and right next to them (the owner's rule), and their swept volumes stay clear of walls, furniture, trunks and each other. Each agent has a continuous pose (position, heading, velocity) that can be evaluated at any time, so a UE's position at 1 ms needs no interpolation.

A UE's place on its carrier (0.3 m in front of the chest, 1.3 m high) and the orientation of its antenna are separate choices. Pre-training draws the UE orientation uniformly in [−90°, 90°] (LESSONS 13); tying it to the walking direction would change the polarisation statistics. Both, and the carrier's own body, are switches in the tests (decision 1).

The scheduler's episodes (1 s, 1,000 TTIs, 8 UEs of one cell) are cut from a world. For the tests, the serving cell of a UE is the strongest station at the start of the episode and stays fixed for that second; the 8 UEs are drawn among the UEs of that cell.

## 3. One snapshot

Every agent's pose and velocity are set, in one scene-parameter update per snapshot, and each station is traced to all UEs. Sionna adds the Doppler of every moving object a path touches (`field_calculator.py`), so a passing car gives Doppler even to a standing user. Seeds are fixed per world, and the tests compare Sionna's default candidate generator with `PathSolver(deterministic=True)`, which promises repeatable results at some cost in memory.

- **Pass 1** (line of sight, specular reflection, diffraction) and **pass 2** (diffuse, traced at the station's real orientation and polarisation) run at every snapshot.
- **Pass 3** (transmission) runs only when the scene holds objects of a `thin_sheet` library entry. The PROD scene holds none, so pass 3 is recorded as not applicable there, which is different from a pass that ran and found nothing. It is proven on a small glass-shelter world (test T3).
- **People.** Tissue at 3.5 GHz (ε_r about 50, σ about 2.5 S/m; Gabriel 1996) attenuates by about 570 dB/m, so a body transmits nothing; the field behind it arrives by diffraction. A faceted prism with single diffraction cannot give that field close behind the body: near the back, no vertical edge is visible from both the station and the UE, which leaves a cone with no diffracted path (59–63° wide at 0.3 m, 21–23° at 1 m). The tests therefore compare three models of human shadowing: the prism mesh, TR 38.901 blockage model B applied offline to each traced path (screens of 0.3 × 1.7 m), and published FR1 measurements (decision 2). Sionna's `SensingTarget` and `RCSSolver` model targets as absorbers without diffraction and redraw their random parameters with direction, so they serve at most as a reference for vehicle echoes.
- **Vehicles** are closed metal shells. With refraction off, window panes reflect and transmit nothing; whether that or an absorbing cabin is closer is tested against a plate model (T4).

## 4. Interpolation to 1 ms

The channel cannot be interpolated directly: in 100 ms a pedestrian moves 0.13 m (1.6 λ) and the channel decorrelates within about 27 ms. Path delays, coefficients and directions change smoothly while a path exists, so the interpolation works per path between snapshots i and i + 1.

1. **Match.** A path's identity is its pass, its interaction types and objects, and for each interaction a stable surface or edge id: coplanar triangles and collinear edges grouped per connected component, in the object's own frame. Static shapes are merged per material (`merge_shapes=True`), so two buildings on one plane must stay apart. Matching is one-to-one with the predicted delay and directions as a tie-break, and ambiguous cases are flagged. Diffuse paths need a stored scatterer key per path, since today's pack keeps interaction points only for the 2,000 strongest diffuse paths of a link.
2. **Matched paths.** Sionna's coefficient `a` (2 × 2, V/H at both ends) holds no propagation phase, so it is interpolated directly: in log-magnitude and unwrapped phase where it is well above zero, linearly in the complex plane near zeros. The delay follows a cubic Hermite curve through τ_i and τ_{i+1} with slopes −f_D/f_c from the traced Doppler, and the phase −2π(f_c + f)(τ(t) − τ_ref) uses one reference delay per link and world (LESSONS 7). Directions are interpolated on the sphere and the UE orientation is evaluated at each ms before the antenna patterns are applied. Linear delay and the existing Doppler cross-fade (`rtlib.mobility`) are run as baselines.
3. **Unmatched paths** are carried from their own snapshot by their stored Doppler and faded across the interval. Fading is meant for weak arrivals; a strong path that appears or vanishes marks an event.
4. **Events.** The trajectories are known, so a crossing of an agent through a strong path segment can be found geometrically between snapshots; extra snapshots are inserted around such crossings. Fast agents (0.56–0.69 m per 100 ms) can otherwise pass through a ray between two snapshots unseen.
5. **Checks per interval and link.** The Doppler-consistency residual ε = f_c[(τ_{i+1} − τ_i) − Δt(τ'_i + τ'_{i+1})/2] (cycles), weighted by path power, the share of power in unmatched paths, and the mid-interval power. Their thresholds are set from the comparison with dense references (T2, T6), not fixed in advance.

## 5. Format and viewer

A new format `campus_rt.rt_run/3` (world run, documented in `RUN_FORMAT_3.md`) adds to /1 and /2: integer time ticks and the snapshot list; stable ids for stations, UEs, agents, meshes and objects (int32, since pack format 1 stores object ids as uint8); object-local transforms and the pose model; per pass a status (ran, not applicable); per path the traced Doppler, the surface or edge ids and the diffuse scatterer key (pack format 2); the reference delay per link; chunked files per snapshot with checksums and a completion marker, so an interrupted run resumes. Runs of format /1 and /2 stay readable.

The viewer reads /3 and gets a timeline: agents drawn at the snapshot time, that snapshot's rays labelled with it, interpolated channels labelled as such, playback in bounded time windows, the stored Doppler (it recomputes Doppler from the UE velocity today), a transmission class and a filter by pass.

## 6. Cost and storage

Measured (bench_261219 (`results/campus_pku/v04/world_sim/bench_261219/README.md`), local RTX 4070 Ti SUPER, PROD scene, one run each): a first-pass call costs about 1.1 s of ray launching plus about 0.25 s of GPU and 0.3 s of CPU per receiver; the diffuse pass about 0.3 s per receiver; moving 80 objects one at a time 1.4 s per snapshot; with the objects present, the same GPU time. Under the custom build a link costs about 2.1 s alone on one server GPU (EX1, LESSONS 51). A link-snapshot (one UE, one station, both passes) therefore costs about 2 s.

Larger calls are bounded by the hash tables: at 350,000–570,000 candidates per receiver and the 0.2 % occupancy guard, 16 receivers per call need 35–57 GB and more slots than a 32-bit index holds. Batches of 1, 2, 4 and 8 are measured, with and without upstream PR #76 (collision-resolving de-duplication, not in weber.2), which may remove the occupancy limit.

**Test round budget.**

| Test | Link-snapshots | GPU time at 2 s |
|---|---|---|
| T2 interpolation without agents (6 walks of 2 s; 5 ms references for pedestrians, 1 ms for fast cases) | about 7,000 | about 4 h |
| T6 continuity with agents (1 ms reference windows) | about 12,000 | about 7 h |
| T8 pilot world (20 s, 16 UEs, 4 stations, 100 ms) | about 13,000 | about 7 h |

With other tests, about 20–25 GPU-hours, a few hours of wall time on the servers.

**Production outlook (not this round).** A 60 s world with 32 UEs and 4 stations at 100 ms is about 77,000 link-snapshots, 43 GPU-hours at 2 s each. Storage decides more than time: a link-snapshot holds 0.25–1.8 MB of raw paths (16,000–100,000 diffuse paths), up to 140 GB per world-minute. The pilot compares two storage contracts: raw paths for every snapshot with a reduced diffuse pass (traced at a lower rate, since its static scatterers stay put), or the interpolated channel H[t, f, port] for the training data (3,584 bytes per link and ms; 6.9 GB per world-minute for 32 UEs and their serving stations) with raw paths kept on a subset. Coherent merging of diffuse paths is dropped: 0.3 ns already spans one carrier cycle.

## 7. What agents are expected to change at 3.5 GHz

With 10 m poles and a phone at 1.3 m, the line of sight descends 8.7 m over the link, so blockers matter only near the UE: a 1.7 m person blocks it within 2.3 m of the UE on a 50 m link, a 1.45 m car roof within 0.86 m. The expected effects, largest first:

1. the carrier's own body, behind the phone (if modelled);
2. people and cars right next to the UE;
3. Doppler on paths reflected by vehicles and cyclists, up to 2v/λ (130 Hz for a car at 20 km/h, 160 Hz for an e-bike at 25 km/h), which varies even a standing user's channel within a few ms;
4. changing ground and low reflections along the street.

The mean path gain should change little; the time behaviour and the spread of power over directions more. T8 measures this.

## 8. Test chain

Each step starts after the one it depends on has passed and been recorded.

- **T0 · Format and code** (CPU only). `RUN_FORMAT_3.md`; pack format 2 (Doppler, int32 object ids, scatterer keys); `rtlib.synth` and `rtlib.mobility` use the stored Doppler; round trips by stable id (ids above 254; a standing UE receiving a moving car's echo; interrupted writes); a one-snapshot world without agents equals the existing runner on the same build.
- **T1 · Solver mechanics** (existing scene, scripted objects).
  - Doppler of a moving plate, a moving edge and a moving diffuse surface against finite differences of the traced delays, for a moving and a standing UE.
  - Repeatability of the same world with both candidate generators; batch composition and receiver order change no path in either pass; revisiting a pose restores the geometry.
  - Cost: batches of 1–8 with and without PR #76; the whole chain timed per step (solve, retries, de-duplication, packing, disk, synthesis); one batched pose update per snapshot.
- **T2 · Continuity without agents.**
  - Sampling flicker: the same receivers moved by 1 mm, where every unmatched path is sampling noise, then 1 cm and 13 cm for real transitions; ray sets compared across seeds.
  - Diffuse consistency: with a fixed seed, the same scatterers after a move; and how far one moving blocker across a first-bounce ray disturbs the later bounces.
  - Interpolation against dense references (5 ms for pedestrians, 1 ms for cyclist and car speeds; straight walks, corners, shadowed walks; snapshot instants excluded), for Hermite delay, linear delay and the Doppler cross-fade, at intervals of 25, 50, 100 and 200 ms. Measures: NMSE of the 4 × 8 panel channel per ms, mid-interval power, temporal correlation at 5, 10 and 50 ms, the Doppler spectrum. The −25 dB median and −15 dB p95 NMSE targets are provisional; the interval stays provisional until T6.
- **T3 · The three passes on fixtures.** Pass 1 on free space, a plate and a wedge; pass 2 on a diffuse wall with the real station pose; a glass-shelter world (one walker, five snapshots) with all three passes and a solid that must not transmit. Each path belongs to one pass, the sum is right, pass 1 is unchanged by pass 3, and the viewer shows each pass. The slab check (0.011 dB, 0.07°, LESSONS 47) sets the tolerance.
- **T4 · Agent assets** (Astra; library v3 with sourced tissue, vehicle metal and vehicle glass entries first).
  - Bystander shadowing: prism mesh, offline blockage model B and FR1 measurements (for example Januszkiewicz 2018 at 3.6 GHz), over arrival azimuth, elevation, polarisation and distance (0.3, 1 and 2 m).
  - The carrier's own body at the chosen phone position, with the same three.
  - Vehicles: metal only against metal with glass, plate model, Doppler; how often strong paths cross a car. Cyclists with and without the frame and wheels.
- **T5 · World generator** (Astra): speeds, stops and densities against their sources; no collisions over the swept volumes; agents only on roads and next to them; continuous poses.
- **T6 · Continuity with agents** (scripted motion before the generator's crowds): a standing UE with a passing car, a person crossing a strong path, cyclist and car pass-bys, with 1 ms references; event refinement on and off. This fixes the snapshot interval.
- **T7 · One end-to-end episode.** 1,000 TTIs for 8 UEs of one cell, 14 RBGs, 32 ports in the panel's order; round trip; viewer and exporter agree at and between snapshots; the error of the interpolated channel in beam choice, rate and user grouping with fixed actions.
- **T8 · Pilot world** (20 s, 16 UEs, normal density, 4 stations): T6's checks on a real crowd; the same UE trajectories with and without agents (temporal correlation, Doppler spread of standing UEs, blockage events per minute, power); cost and storage per world-second under both storage contracts; the viewer timeline.

## 9. Work split and decisions

- **Astra (Codex, high):** agent meshes and their library entries with sources; the world generator. The owner agreed on 2026-12-19.
- **Research Expert:** format, snapshot runner, interpolation and checks, all tests and their records, the viewer changes.
- **Sonnet worker:** runs the batches on the servers.

Decisions now:

1. The carrier's own body and the UE antenna orientation become switches in the tests and are chosen after T4, or are fixed now.
2. Human shadowing is chosen by comparing the prism, TR 38.901 blockage model B and FR1 measurements in T4 (likely outcome: people by model B, vehicles as meshes), or one model is fixed now.
3. Pass 3 stays a fixture test (the campus scene gets no transmitting objects), or real thin objects (glass shelters, canopies) are surveyed and added to the scene.
4. A candidate build with PR #76 is tested in T1 (production stays on weber.2 until the owner decides), or batches stay at one or two receivers.

Deferred to the pilot: the number of stations per UE in production worlds (the tests trace all four), the storage contract, density levels and their sources.

## 10. Changes from the reviews

| Finding (reviewer) | Change |
|---|---|
| `a` holds no propagation phase; revision 1 removed a carrier phase it does not contain (Sol) | Section 4.2 interpolates `a` directly |
| Moving-object Doppler is lost in the pack, in synthesis, in `rtlib.mobility` and in the viewer (both) | Pack format 2 stores Doppler; T0 tests it; viewer uses it |
| Diffuse paths have no stored identity (Helium) | Scatterer key in pack format 2; T2 diffuse checks |
| Object ids are uint8 (both) | int32 ids in /3 |
| Single-diffraction prisms leave a dead cone behind a body (Helium); 0.3 m is near-field for a prism (Sol) | Section 3, decision 2, T4 three-way comparison |
| 5 ms references alias car and cyclist Doppler (both) | 1 ms references for fast cases; event refinement (section 4.4) |
| A car roof is above a phone held at 1.3 m (Sol) | Section 7 corrected |
| Coherent merging at 0.3 ns spans a carrier cycle (both) | Dropped; storage contracts compared in T8 |
| 16 receivers per call do not fit the hash tables (both) | Batches 1–8; PR #76 candidate (decision 4) |
| PROD has no transmitting objects; the viewer folds refraction into other classes (Helium) | Pass status "not applicable"; T3 shelter world; viewer transmission class |
| UE orientation would depart from pre-training (Helium) | Placement and orientation separated (decision 1) |
| Speed figures lacked sources and disagreed (both) | PKU 20 km/h, GB 17761-2024 25 km/h; distributions to be sourced |
| `PathSolver(deterministic=True)` exists (Helium) | Compared in T1 |
| Thresholds tied to the CSI error do not bound structured error (Sol) | Targets provisional; scheduler-level check in T7 |
| End-to-end export was untested before scaling (Sol) | T7 before the pilot |
