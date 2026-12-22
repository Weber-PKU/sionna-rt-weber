# Generating campus snapshot worlds

Makes worlds of moving pedestrians, cyclists and cars that touch neither each other nor the scene, some of them carrying a user. `python -s $RTFLOW/tools/make_world.py <id>` makes one from `channels/<site>/worlds/<id>.yaml`.

**For another site** you need three things in the site folder:

| File | Holds |
|---|---|
| `channels/<site>/layout_v<k>.yaml` | stations and the user area with its roads. The newest version is used unless the world names a `layout_version` |
| `modeling/<site>/agents/v01/assets.json` and its PLY files | the shapes of the agents: per asset its class, size and parts, each part with a material of the library |
| `channels/<site>/worlds/<id>.yaml` | the world: `scene` (the export variant, such as `rt`), `duration_ms`, `seed`, `ue_mount_m`, and `scripted` agents or a `crowd` |

Agents keep clear of the materials in `obstacles` and stay off those in `no_go`. The defaults are the walls, trunks, windows and metal of our library, and lawns. A world names its own lists when its scene has other materials, because a named material without a mesh stops the generation.

The rest of this page describes our own worlds and the reasons behind their numbers. Paths under `modeling/`, `channels/` and `results/` point into our site, which is not public.

Start with `shelter` for T3 or `person_crossing` for T6. Both put the UE on a clear path to station S before introducing the test object. The three T5 crowds and the 20 s pilot use the same generator and assets (`modeling/campus_pku/agents/v01/README.md`). The local checks (`results/campus_pku/v04/world_sim/assets_v01/README.md`) cover the trajectories and geometry. Channel tests belong to the snapshot runner.

## Reproduce a world

Run from `campus_rt` in the local `sionna_weber` environment. Generation uses NumPy, SciPy and PyYAML. It reads the existing v04 `rt_t12/full` and `rt_t12/simple` PLY exports, plus `rt_shelter/simple` and fixture geometry (`channels/campus_pku/probes_shelter_v1.json`) for the shelter. The v04 builder (`modeling/campus_pku/v04/build.py`) uses `CAMPUS_RT_DIR=rt_t12` and `CAMPUS_TRUNK_SIDES=12` for the trunk variant. [make_fixture_shelter.py](../tools/make_fixture_shelter.py) makes its separate fixture from the original export.

```powershell
python -s modeling/campus_pku/agents/v01/build.py
python -s tools/make_world.py shelter standing_car person_crossing cyclist_pass car_pass
python -s tools/make_world.py crowd_A crowd_B crowd_C pilot
python -s -m worldgen.verify --bind --seeds 30
```

Each world YAML (`channels/campus_pku/worlds/`) writes to the sibling `<world_id>/data/` folder. Only generated data go there. The generator accepts IDs or YAML paths. To customise a crowd, set fields under `crowd` to replace the corresponding top-level fields in crowd_v01.yaml (`channels/campus_pku/worlds/crowd_v01.yaml`), a shared parameter file. Specify a complete mapping when replacing a nested field.

| File | Values and units | Source |
|---|---|---|
| World YAML | Integer seed, duration_ms, scene, default ue_mount_m, scripted list and/or crowd. Scripted class, asset_id, carries_ue, start_ms, optional end_ms, ue_seed and mount override | [WORLD_PLAN §2](../docs/history/WORLD_PLAN.md) and runner agreement, 2026-12-19 PST |
| Waypoints | Each row gives ms since appearance, x and y in metres, speed in m/s, yaw in degrees from +x toward +y. One row with zero speed means stationary. Use equal positions and zero speeds at both ends of a wait | Test inputs. Time knots include both ends, in multiples of 10 ms. XY uses cubic Hermite interpolation with the given velocities. Unwrapped heading uses a monotone cubic between knots. Choose consistent speed and time to avoid overshoot |
| agents.json | IDs start at 0 in separate agent and UE lists. Each UE gives its agent_id and ue_seed. Each agent gives asset, class, mount if applicable, appearance_ms and departure_ms inclusive | Runner agreement. Agents outside their active span are absent |
| traj.npz | time_ms int64 every 10 ms including the final tick. present bool, yaw and yaw_rate float64 in rad and rad/s, all shaped [time, agent] except the time vector. position and velocity float64 add a final xyz axis in m and m/s | Runner agreement. Ignore values where absent |

## Read poses

The evaluator uses NumPy alone. It accepts a time in ms, whole or not, or an array of them, and preserves the input shape before the agent or UE axis. A cubic Hermite polynomial matches both endpoint positions and velocities. Its derivative gives the returned velocity. The same rule applies to unwrapped yaw and yaw rate. The UE adds the rotated mount offset to position and the yaw rate times the offset rotated by a further quarter turn to horizontal velocity.

```python
from worldgen import load_world

w = load_world("person_crossing", policy="random")
pose = w.pose(1000)                # position, velocity, yaw, yaw_rate, present
rx = w.ue([919, 1000, 1081])      # position, velocity, orientation, present
ids, xyz, velocity, angles = w.ue_state(1000)
parts = w.agent_parts()            # absolute PLY paths and material keys
```

The runner can also call `ue_ids()` and `describe()`. The default `random` policy (alias `fixed`) uses the three independent uniform angles in [−π/2, π/2] from `default_rng(1000 + ue_seed)` in [stage3_run.py](../tools/stage3_run.py). The default ue_seed is the UE ID. Policy `heading` uses carrier yaw and zero pitch and roll. Both policies use the same body-frame mount [0.3, 0, 1.3] m measured from the ground origin. This test choice supersedes the 1.5 m static probe height.

## Scripted worlds

All five use seed 0, station S at (8.5, −130, 10) m from layout v2 (`channels/campus_pku/layout_v2.yaml`) and one UE. All participants span the full interval. Coordinates, headings, times and fixed pass speeds are test choices for [T3 and T6](../docs/history/WORLD_PLAN.md). Positive y heads north. YAML gives the exact endpoints.

| ID | Duration | Geometry and source |
|---|---:|---|
| shelter | 400 ms | Walk south at 1.34 m/s on x = 7.75 m toward the open side of the [fixture](../tools/make_fixture_shelter.py). Sample every 100 ms to keep the back panel between S and the phone |
| standing_car | 4 s | Standing UE carrier at (7.75, −78) facing S. A car passes north at 5 m/s at the 3 m lane offset in layout v2 |
| person_crossing | 2 s | Standing carrier at (7.95, −76.7) facing south. Another adult crosses at y = −78 from x = 6.62 to 9.30 m at Weidmann's mean. The direct path crosses the body near 1 s |
| cyclist_pass, car_pass | 4 s each | Same southbound 1.34 m/s walker at x = 7.4. Northbound bicycle at 6 m/s or car at 5 m/s along x = 4.9. Both pass y = −78 at 2 s. The offset puts the pass close to the curb |

## Crowd assumptions and sources

The coordinator approved the following test assumptions for this round. The campus has no measured class mix in the input. Accordingly, the 100 tracks per window set workload, and a separate local count controls pedestrian density. The levels refer to the initial instant. They do not maintain a given density after walkers leave the section.

| Parameter | Value and reason | Source or test assumption |
|---|---|---|
| Windows and seed | 60 s for T5 and 20 s for the B pilot. Seed 261219, NumPy default_rng | T5 brief, [T8](../docs/history/WORLD_PLAN.md), date as test seed |
| Population | 55.90 pedestrians, 18.63 standing people, 18.63 cyclists and 10.35 cars per kilometre of road centreline per window. Rounded over 966 m to 54, 18, 18 and 10 tracks. 5 local, 4 standing and 7 other walking UEs | Test mix for 100 agents and 16 continuously present UEs. layout v2 (`channels/campus_pku/layout_v2.yaml`) clips road IDs 0, 3, 4, 5, 6, 7 to lengths 391, 138, 103, 103, 103, 128 m |
| Local density | West sidewalk, x = −9.4 to −7, y = 150 to 180 m, area 72 m². A, B, C start with 9, 16, 24 walkers, hence 8, 4.5, 3 m²/person | [FHWA-RD-98-107 Table 4](https://highways.dot.gov/sites/fhwa.dot.gov/files/FHWA-RD-98-107.pdf#page=15) recommends HCM bands above 5.6, 3.7–5.6, 2.2–3.7 m²/person. Section and points inside bands are test choices |
| Local flow | Three southbound streams 0.8 m apart, walkers in the central half of equal longitudinal slots, faster ahead | Test placement to avoid overtaking and retain the requested count. No speed adjustment by level |
| Walking | Gaussian 1.34 ± 0.26 m/s | [Weidmann (1993)](https://doi.org/10.3929/ethz-b-000242008), [numeric summary](https://www.nyc.gov/assets/planning/download/pdf/plans/transportation/td_pedlosappendices.pdf#page=13). All classes reject nonpositive speeds |
| E-bike | Gaussian 21.66 ± 5.21 km/h before rejection above 25 km/h | [Beijing observations, Table 2, eb column](https://jst.tsinghuajournals.com/article/2021/4289/20210207.htm). Test transfer to shared roads. The [GB 17761-2024 design limit](https://www.sac.gov.cn/xw/bzhdt/art/2025/art_74da06a2b95640209f1774766a0c6cef.html) sets the simulation cap. Dedicated nonmotor lanes have a separate 15 km/h rule |
| Car | Gaussian 18 ± 4.82424 km/h before rejection above 20 km/h | [UDV 53, Table 6](https://www.udv.de/resource/blob/74778/2eac727326ccaa60973457230f7efbfe/53-e-road-safety-in-traffic-calming-zones-data.pdf#page=17) residential car P15/50/85 = 13/18/23 km/h. Assume symmetry and estimate SD from 5 divided by the Gaussian 85th percentile. [PKU §1.6](https://visitor.pku.edu.cn/visitor/modules/vehiclePermitIndex.html) sets the cap |
| Crossing waits | 4 east-to-west crossings. Wait 1, 2, 3, 4, 5, 6, 8, 12 or 18 s with probabilities 14, 26, 16, 13, 9, 6, 9, 5, 2% | [UMP Gambang study, Fig. 8 and text](https://doi.org/10.1088/1755-1315/1140/1/012023) reports 26% near 2 s, over 80% under 7 s and a longest wait near 18 s. Other bins and incidence are test assumptions. Through traffic makes no stops |
| Crossing motion | Approach up to 2 s, brake and restart over 1 s each, stop at x = 7.4, cross to x ≈ −6.9 at y = ±5.85 or ±6.45, turn 90° over 1.2 s onto the sidewalk. A cubic heading profile starts and ends at zero yaw rate | Test paths through the curb gaps in streets.py (`modeling/campus_pku/v04/streets.py`), near the central junction. Exact start drawn uniformly on available ticks |
| Standing | Cycle among crossing, entrance approach and edge. Uniform rectangle and position within type. Uniform yaw in [−π,π]. Exact rectangles in standing_sites in the profile (`channels/campus_pku/worlds/crowd_v01.yaml`) | Test placement near the junction, Science entrance at y = 46.5 and west approach at y = −17 per streets.py. Entrances use adjacent sidewalks to stay out of plazas |
| Through traffic | Uniform road and direction proposals. Walk on either sidewalk 0.8–3 m from the edge. Drive on the right at half the road half-width. Cycle 0.65 m in from the right edge. End margins 0.5, 2.6, 1 m for walkers, cars, cycles | Layout v2 lanes and 3.5 m sidewalks. Test margins enclose body or vehicle footprints. If the full trip exceeds the segment, non-UE vehicles use 90% of available distance with a 12 s minimum, shortened for shorter worlds. Start time and distance uniform within the remaining room |
| Sampling | At most 2,000 placement trials per ordinary track. Retry 50 routes per speed to limit rejection bias. Positive-speed draw safeguard 10,000 attempts | Implementation choices. Infeasible requests fail explicitly. Rejection changes the distribution of accepted trips |

## Clearance between samples

[check.py](check.py) encloses each cubic centre trajectory in its four Bézier control points. A rotated footprint expands by its corner radius times the largest control-point yaw change from the initial yaw. The same bound covers the phone plus 0.1 m on each side. Testing these boxes for overlap during every common interval therefore covers intermediate times, including brief contacts between ticks. It can reject safe near misses.

| Check | Limit and source |
|---|---|
| Footprints | The manifest (`modeling/campus_pku/agents/v01/assets.json`) gives the local boxes. Ground contact at z = 0 is allowed. Check projected triangle boxes above ground through 1.8 m, above the tallest asset. Include full and simple exports, wing interiors, tree cap projections, lawn and fixture panels |
| Location | Stay in the road and sidewalk union inside layout v2 bounds. Keep UE boxes at least 10 m horizontally from station coordinates per that layout |
| UE | Runner requirement of 0.1 m from all surfaces. A separate body-frame separating-plane test checks the carrier. Numerical allowance 0.1 mm exceeds float32 coordinate rounding at campus scale |
| Speed and workload | Bound centre speed by the maximum norm of the quadratic derivative controls. Allow 10⁻⁸ m/s numerical error. Use the above car and cycle caps. Reject over 50,000 triangles per world per the runner agreement |
