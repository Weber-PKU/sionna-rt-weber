# World run format (`campus_rt.rt_run/3`)

A run of format `campus_rt.rt_run/3` holds one world traced at snapshot times ([WORLD_PLAN.md](history/WORLD_PLAN.md)): the stations, the UEs and, later, the agents, with every pass of every station to every UE present at each snapshot. Runs of formats /1 and /2 ([RUN_FORMAT.md](RUN_FORMAT.md), [RUN_FORMAT_2.md](RUN_FORMAT_2.md)) keep their meaning; a static probe set traced as a world is a /3 run with one snapshot and no agents. Written by `tools/world_run.py`.

## Layout

| File | Content |
|---|---|
| `run.json` | Format id, name, note, site, scene, library version, carrier `frequency_hz`; `world` (kind, UE orientation policy, the world spec); `time` (`tick_s` = 0.001 and the snapshot ticks, integer ms); the pass settings (`pass1`, `pass2`, `pass3`) and `pass_status` per pass (`ran`, `not_requested`, or `not_applicable: <reason>` when the scene binds no object to the transmit entries); `pack_format`, `vertex_top`, `deterministic` (Sionna's deterministic candidate generator), `guard`; system; stations; number of UEs and links; versions, host; `complete` (every snapshot done) |
| `world.json` | The world as traced: kind, orientation policy, and per UE its id, carrier (agent id, or null), and its fixed position (static) or track (moving) |
| `stations.json` | As in /1 |
| `links.json` | One link per station and UE for the whole run: id, station, UE, `tau_ref_s` (the reference delay of the link: the straight distance at the first snapshot over c), used for every snapshot so that the carrier phase stays continuous (LESSONS 7) |
| `objects.json` | Per scene object id: name, library entry, material, `dynamic`, and for agent objects the agent and part |
| `scene/` | The static radio mesh that was traced (as in /1); agent meshes in their local frames under `scene/agents/` once worlds have agents |
| `snapshots/<tick>/` | One folder per snapshot, named by its tick in ms, seven digits |
| `snapshots/<tick>/state.json` | The UEs present (id, position, velocity, antenna orientation) and, once worlds have agents, each agent's pose (position, yaw, velocity, yaw rate) |
| `snapshots/<tick>/raw/<bs>_pass1.npz/.json` | First pass as in /1 (V/H ports at both ends, upright), with every path's triangles, objects (int16) and interaction points, and the traced Doppler. The rows are the UEs present in increasing UE id; the sidecar lists `link_ids`, `ue_ids` and `ue_orientations` |
| `snapshots/<tick>/raw/<bs>_pass2.npz/.json` | Diffuse pass in pack format 2 (below), traced at the station's real orientation with a V port; interaction points of the `vertex_top` strongest paths per link |
| `snapshots/<tick>/raw/<bs>_pass3.npz/.json` | Only when pass 3 ran; as in /2 |
| `snapshots/<tick>/DONE.json` | Written last: the tick, the time spent per station and pass, and the SHA-256 of every file of the folder. A snapshot without it is incomplete; `tools/world_run.py` traces it again from scratch when resumed |

UE ports are traced upright in every pass. The UE antenna orientation is applied offline by `rtlib.synth` (`ue_orientations` from `state.json`); that is exact in every pass, because the receive side is linear in the arriving field (LESSONS 16 concerns the transmit side).

## Pack format 2

Pack format 1 (RUN_FORMAT.md) with three changes, for worlds with moving objects (`rtlib/pathpack.py`):

| Array | Type, shape | Content |
|---|---|---|
| `doppler`, `doppler_step` | int16 [N], float64 | Traced Doppler shift in steps of `doppler_step` Hz (chosen per file so that the largest shift fits); it holds the terms of every moving object a path touches |
| `objects` | uint16 [N, d] | Object ids, 65535 = none |
| `scatter_key` | uint64 [N] | Hash of each path's interaction types, objects and interaction points on a 1 mm grid, the points of moving objects in the object's own frame. The points of a diffuse path come from rays launched at the station, so on static surfaces the key names the same scatterer chain at every snapshot and receiver |

`RawPaths.load` reads formats 1 and 2; format 2 fills `RawPaths.scatter_key`. With `synthesize(..., velocities=v)`, new UE velocities replace only the UE's own Doppler term, v · k_r / λ, and keep the terms of moving objects.

## Checks

`tests/test_world_t0.py` (pack round trips with object ids above 254, scatterer keys under rigid motion, Doppler kept through synthesis, format-1 files still readable) and `tools/check_world_t0.py` (a one-snapshot world against `tools/stage3_run.py` on the same build); results in `results/campus_pku/v04/world_sim/t0/`.
