# Run folder

A run is one folder that holds everything about a simulation: what was asked for, the scene that was traced, and every path that was found. `Run.open(folder)` reads all of it, so this page is for those who want to know what lies underneath or read the files with other tools.

`run.json` names the format, and so does every file that is read by itself:

| `format` | Of |
|---|---|
| `sionna.rt.sim/still/1` | a run of a still scene |
| `sionna.rt.sim/moving/1` | a run of a moving scene |
| `sionna.rt.sim/paths/1`, `.../chains/1`, `.../preview/1` | parts of a moving run |

A change in what a file means gets a new number. Only the formats named here are read.

Units are SI. Times are milliseconds of the simulated time, angles are radians unless a name ends in `_deg`, and the axes are x east, y north, z up in metres. JSON files are strict: an undefined value is `null`. Three passes find the paths, and their numbers appear in many names:

| Pass | Paths | Ports they were traced with |
|---|---|---|
| 1 | line of sight, reflection, diffraction | V and H at both ends, station upright |
| 2 | with at least one diffuse reflection | station: its own polarisation and orientation; user: V and H |
| 3 | through at least one thin object (glass) | V and H at both ends, station upright |

The user is upright in every pass. Real antennas are applied afterwards, by `Run.channel` or an export.

A folder holds one run and is never overwritten. If the same job is started into it again, an unfinished run goes on and a finished one is left as it is. A run of another job is refused. Jobs count as the same when all fields agree that decide the result, so a new `note` does not matter.

## Files of every run

- `job.json`: The job as it was run.
- `run.json`: Name, note, site, scene, the `passes` that were made (such as `[1, 2]`) and the settings of each, carrier (`frequency_hz`), antennas and frequency grid (`system`), stations, number of links, engine version, commit, host, times, `complete`.
- `stations.json`: Per station: name, position, orientation (yaw, pitch, roll), `azimuth_deg`, `downtilt_deg`, the panel, and `traced_ports` with `traced_orientation` per pass. A sector of a site also has the name of the `site` and its number, `sector`.
- `links.json`: Per link: `id`, `station`, `ue` (the user). A still run adds the user's `position`, `ue_orientation`, distances and, if the users file says so, whether there is line of sight. For a user inside also `building`, `floor` and `walls`. A moving run adds `tau_ref_s`, the delay from which the stored delays count.
- `objects.json`: Per object id: name and material. In a moving run also the library entry, and for the parts of moving bodies the body. Ids are ranks of the names, so they mean the same in every run of a scene.
- `scene/`: The radio mesh that was traced: `scene.xml` and its PLY files, bodies under `scene/agents/`.
- `check/`: Written by the check: `check.json`, `SUMMARY.md` and, for a moving run, `series.npz`, the curves over time of every link.
- `propagation/`: What a run with tree crowns (`foliage.json`) or users inside buildings (`buildings.json`) needs to weaken paths the same way when they are solved again. `buildings.json` lists the buildings that hold users, with their walls, boxes `[x0, x1, y0, y1, height]` and floors. What belongs to the k-th of them, counted from 0, is an object of the scene whose name ends in `-house<k>`.

While a run works, its folder also holds `progress.json` (how far it is), `summary.log` (one line per summary) and the state from which it goes on after a stop. A file named `PAUSE` that you create there makes it save its state and end.

## Still scenes

`raw/<station>_pass<n>.npz` holds the paths of one station and pass, `.json` beside it how they were traced. The rows are the station's links in the order of `links.json`. With n links, at most p paths and d interactions, R and T ports at user and station:

| Array | Type, shape | Meaning |
|---|---|---|
| `a` | complex64 [n, R, T, p] | coefficient between two traced ports, without the phase of the delay |
| `tau` | float32 [n, p] | delay in s |
| `k_t`, `k_r` | float32 [n, p, 3] | direction of departure; direction from the user towards the wave |
| `doppler` | float32 [n, p] | Doppler shift in Hz |
| `types` | uint8 [n, p, d] | 0 none, 1 specular, 2 diffuse, 4 transmission, 8 diffraction |
| `valid` | bool [n, p] | whether the slot holds a path |
| `prims` | int64 [n, p, d] | triangle of each interaction, -1 none |
| `objects` | int16 [n, p, d] | object of each interaction, -1 none |
| `vtx_idx` | int32 [n, K] | paths whose points are stored, -1 none |
| `vtx` | float32 [n, K, d, 3] | their points in m |

`metrics.json` and `H.npy` are results computed from the paths. `H.npy` is the channel of the run's antennas at the centres of the resource block groups. `metrics.json` holds, per link, the path gain, spreads, K factor and numbers of paths of all passes together, for a vertical isotropic antenna at the station, and a few figures of the panel's channel. The diffuse pass was traced with the station's own ports: of a station with 45 degree elements the mean of both slants stands in for the vertical one, which is near and not equal, and of a station with horizontal elements only, the pass is left out. What does not exist is `null`: every figure of a user without paths, and the K factor without a direct path or with nothing beside it. `Run.figures` computes the same figures for unpolarised antennas and for the passes you name, so its numbers differ by up to a few dB. `meta.json` records how long each part took.

**Packed diffuse pass.** One link has about 100,000 diffuse paths against a few thousand others, so pass 2 is packed: the array `pack_version` is present, links follow one another without padding (`offsets`), paths are sorted by delay, and values are rounded far below what a channel can resolve. `RawPaths.load` returns the arrays above in either case. The channel from the packed file differs from the original by -50 dB in the worst of 240 links.

| Array | Type | Content |
|---|---|---|
| `shape`, `offsets` | int64 | [n, R, T, d]; link i has the rows `offsets[i]` to `offsets[i + 1]` |
| `a_scale` | float32 [n] | largest magnitude of each link |
| `a_mag`, `a_phase` | uint16 [N, R, T] | magnitude in 0.003 dB steps over 200 dB (0: zero), phase in 1/65536 turns |
| `tau_delta` | uint32 [N] | delay in 0.1 ps, as differences within each link |
| `k_t`, `k_r` | int16 [N, 2] | directions on an octahedron, exact to 3e-4 rad |
| `types`, `objects` | uint8, uint16 [N, d] | as above; objects 65535: none |
| `kept_power_share` | float32 [n] | share of the power kept, 1 unless paths were dropped |

## Moving scenes

Paths of passes 1 and 3 are identified by their *chain*: the interactions, objects and triangles in order. A chain table says what each chain is, the blocks hold its solution at every step. The diffuse pass has too many paths for that. Its table keeps the scatterers, from which any instant can be solved again, and a preview keeps the strongest paths.

- `world.json`, `world/agents.json`, `world/traj.npz`: Who is in the scene and where, at any time. A person inside has a `building` and a `floor` in `agents.json`.
- `chains/<station>_pass<n>.npz`: The chain table: one row per chain.
- `paths/<station>/<start>.npz`: The solutions of one station in one block of `block_ms`, named by its first millisecond.
- `preview/<station>/<time>.npz`: Every `preview_ms`, the strongest paths of every pass with their points.
- `monitor.jsonl`: What each launch of rays found that was not known before. Lines with `"check": "from_users"` tell it of the launches from the users of one round.

`run.json` adds `time` (start, stop and all spacings), `ue_ids` (the users with links), `blockage` and `modifiers`, and per block its size and SHA-256.

**Chain table.** With C chains and at most d interactions:

| Array | Type, shape | Meaning |
|---|---|---|
| `ue` | int32 [C] | user of the chain |
| `types`, `objects`, `prims` | [C, d] | interaction types, object ids, triangles |
| `le` | int64 [C] | edge (0 to 2) of the triangle that diffracts, -1 without diffraction |
| `first_ms`, `last_ms` | int64 [C] | first and last launch that found it |
| `found_indptr`, `found_ticks` | [C + 1], [F] | every launch that found chain k: `found_ticks[found_indptr[k]:found_indptr[k + 1]]` |
| `vloc`, `probs`, `dyn` | pass 2 only | scatter points (on a body: in its frame), sampling probabilities, whether it touches a body |

*Which chains are solved at time t:* those that a launch in [t - `keep_ms`, D] found, where D is the first launch at or after t + `lookahead_ms`, or the last of the run. For diffuse chains on still surfaces also `first_ms` <= t + `keep_ms` must hold, and a diffuse chain on a moving body counts only if the launch at or just before t found it. `solved.py` applies these rules.

**Blocks.** Steps are counted from time 0: step k is the time k times `solve_ms`. For pass n and link l the arrays are named `p<n>_l<l>_<field>`, one row per chain and step, sorted by chain and then step, and stored as differences along each chain:

| Field | Content |
|---|---|
| `chain`, `iv` | the chains of the block; from which step to which each was present |
| `kn_chain`, `kn_tick` | chain and step |
| `kn_lm`, `kn_ph` | logarithm of the magnitude and phase, 16 bits each (magnitude 0: exactly zero) |
| `kn_tau` | delay in 1e-14 s from `tau_ref_s` |
| `kn_fd` | Doppler shift in 0.01 Hz |
| `kn_kt`, `kn_kr` | directions on an octahedron, 2 x 16 bits |

The channel from the stored values differs from the exact one by -56 dB at worst.

**Preview.** Per pass n: `p<n>_link`, `p<n>_chain`, `p<n>_a`, `p<n>_tau`, `p<n>_k_t`, `p<n>_k_r`, `p<n>_points`, `p<n>_types`, `p<n>_objects`, and `kept_power_share`, the share of each link's power that the kept paths carry.

**Monitor.** One JSON object per line. `new_share_max` and `new_share_median` are the shares of a link's power on chains that no earlier launch had found. Lines with `"check": "store_gap"` tell which of them were missing at a time that had already been solved, and name the links above `miss_alarm`. Lines with `"check": "launch_vs_solved"` compare what a launch found with what was solved at the same time.

A pass that a finished run should hold and does not is an error for `Run` and for an export. Its paths are never taken for none.

## The check

`python -m sionna.rt.sim check <run>` writes `check/check.json` and `check/SUMMARY.md`. The run passes when each of these does:

| Kind | Check | It passes when |
|---|---|---|
| still | files, geometry, objects | the run is finished, no file is missing, the tables agree, every object is listed, and the length of every path is its delay times the speed of light, within 0.01 % |
| still | channel | `H.npy` equals the channel of the stored paths within -40 dB |
| still | figures | `metrics.json` belongs to these links and to as many paths as are stored |
| moving | complete, integrity | no block, chain table or preview is missing, and each block has the size and checksum that `run.json` recorded |
| moving | decode | every block can be read, its times and chains belong to it, and all values are finite |
| moving | monitor | paths that were found too late to be stored are rare |
| moving | resolve (GPU) | paths solved again at 16 sampled links and times agree within -45 dB, and nothing above 1e-4 of a link's power is solved but not stored |
| moving | diffuse (GPU) | four previews, solved again, agree within -45 dB |

*continuity* is for information: how often the power of a link changes by more than 1, 3 and 10 dB from one step to the next, and where most. A body that steps into a path does this, so look at the worst one before you suspect a fault. `--no-gpu` leaves out the two checks that solve paths again.
