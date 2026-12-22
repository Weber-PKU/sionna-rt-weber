# RT run format (`campus_rt.rt_run/1`)

Every Sionna RT simulation that later tools or the viewer read is stored as one self-contained folder, `rt_runs/<site>/<group>/<run>/`. A group holds runs over the same links (the same user positions and stations), so that they can be compared link by link. Example: `rt_runs/campus_pku/v04_example/` with `t6_dry`, `t12_dry` and `t12_live`.

## Files

| File | Content |
|---|---|
| `run.json` | Format id, name, note, site; scene (version, detail, clutter, export variant `rt_dir`); material library version and overrides; both solver passes (`TraceConfig` fields); vertex budget; carrier `frequency_hz` (every pass sidecar has the same carrier); system (panel, UE element, frequency grid); stations and number of links; code version, sionna-rt version, host, run time, GPU peak, creation time |
| `stations.json` | Per station: name, position (m), orientation (yaw, pitch, roll; rad), azimuth and downtilt (deg), the real panel, the ports traced in each pass |
| `links.json` | Per link: id, station, user position, user orientation (rad), geometric line of sight, 2D distance, road; for moving users also `traj` (walk id) and `step` (order in the walk) |
| `objects.json` | Per scene object id: name and bound material (ε_r, σ, slab thickness, S, K_x, pattern, α_R) |
| `scene/` | The radio mesh that was traced: `scene.xml` and one PLY per material entry |
| `raw/<bs>_pass1.npz/.json` | First pass (line of sight, specular reflection, diffraction), traced with V/H ports at both ends; interaction points of every path |
| `raw/<bs>_pass2.npz/.json` | Diffuse pass, traced at the station's real orientation with the station's polarisation (`traced_ports.pass2`; V before 2026-12-21, ±45° by default since), in pack format 1 (below); interaction points of the `vertex_top` strongest paths per link |
| `metrics.json`, `H.npy` | Per-link metrics and the 4 × 8 panel channel at the 14 RBG centres (t = 0); caches that can be recomputed from `raw/`. Both in increasing link id; `H.npy` is complex64 [links, 14, 32], the 32 ports in the element order of the panel `rtlib.devices.PANEL_4x8_V` |
| `meta.json` | The job and run record written by `tools/stage3_run.py` |

The rows of `raw/<bs>_pass<k>` follow the order of that station's links in `links.json` (increasing id; `tools/stage3_run.py` sorts each station's probes before tracing), and every sidecar keeps `rx_positions`, so a reader can check the alignment. Index files are strict JSON: undefined values are `null`, never `NaN`. Pack readers refuse a `pack_version` other than 1.

## Arrays in `raw/<bs>_pass<k>.npz`

n links, p path slots (padded to the longest link), d interactions at most, R and T receive and transmit ports.

| Array | Type, shape | Meaning |
|---|---|---|
| `a` | complex64 [n, R, T, p] | Path coefficient between each pair of traced ports |
| `tau` | float32 [n, p] | Delay (s) |
| `k_t`, `k_r` | float32 [n, p, 3] | Departure direction; direction from the user towards the incoming wave |
| `doppler` | float32 [n, p] | Doppler shift (Hz) for the stored user velocity (zero for static users) |
| `types` | uint8 [n, p, d] | Sionna interaction type: 0 none, 1 specular, 2 diffuse, 4 refraction, 8 diffraction |
| `valid` | bool [n, p] | Valid path slots |
| `prims` | int64 [n, p, d] | Triangle of each interaction (−1 none) |
| `objects` | int16 [n, p, d] | Scene object of each interaction (−1 none; see `objects.json`) |
| `vtx_idx`, `vtx` | int32 [n, K], float32 [n, K, d, 3] | Path slots that carry interaction points (−1 none) and the points (m) |

`rtlib.rawpaths.RawPaths.load` reads these files and returns these arrays whatever the file's form.

## Packed diffuse passes (pack format 1)

A diffuse pass holds about 100,000 paths per link, one for every sampled surface hit that reaches the user, against about 2,700 in the first pass. Diffuse files are therefore stored in pack format 1 (`rtlib/pathpack.py`), recognised by the array `pack_version`. Every path is kept, and each field is quantised far below what the channel resolves:

| Array | Type, shape | Content |
|---|---|---|
| `shape`, `offsets` | [n, R, T, d], int64 [n + 1] | Dimensions; the paths of link i are rows `offsets[i]` to `offsets[i+1]`, sorted by delay |
| `a_scale` | float32 [n] | Largest coefficient magnitude of each link |
| `a_mag`, `a_phase` | uint16 [N, R, T] | Magnitude in 0.003 dB steps over 200 dB below `a_scale` (0 = zero), phase in 2π/65536 steps |
| `tau_delta` | uint32 [N] | Delay in steps of 0.1 ps, as differences within each link |
| `k_t`, `k_r` | int16 [N, 2] | Octahedral unit vectors (error at most 3.1e-4 rad) |
| `types`, `objects` | uint8 [N, d] | Interaction types; object ids (255 = none) |
| `kept_power_share` | float32 [n] | Share of each link's power that was kept (1 without pruning) |
| `vtx_idx`, `vtx` | int32 [n, K], float32 [n, K, d, 3] | Interaction points, indexed in the packed order |

Doppler shifts are not stored; they follow from `k_r` and the receiver velocities in the sidecar json. Triangle indices are dropped (they only serve path unions at trace time).

Measured on the 240 links of `v04_example/t12_live` (`results/campus_pku/v04/sim_check/storage/`): the first pass takes 0.29 MB per link with all interaction points; the diffuse pass took 4.2 MB per link (14.5 times the first pass) and takes 1.55 MB packed (5.4 times), 15 bytes per path. Synthesising the 4 × 8 panel channel from the packed and the original files differs by −50 dB (NMSE of the diffuse part, worst link) and changes the eType II loss by at most 0.01 dB. Dropping the weakest paths is not done: a cut by omni power ignores the element pattern, which weighs paths by up to 30 dB, so even 0.01 % of the power removed this way distorted some links by −23 dB.

## What follows from a run without tracing again

- Any base-station panel (rows, columns, spacing, element pattern, polarization) and orientation for the first pass. For the diffuse pass, the array geometry and element gain, but not the polarization or orientation it was traced with (LESSONS 16).
- Any user element pattern and orientation, any baseband frequency grid around the carrier, and the time evolution by Doppler for a given user velocity (valid over about 0.25 m).
- The split by path class (line of sight, specular, diffraction, diffuse), by number of interactions and by material, and every metric.

New positions, stations, materials or solver settings need a new run.

## Producing and checking a run

Write the job with `"run_format": 1` (see the `EX1` batch in `tools/stage3_jobs.py`) and run `tools/stage3_run.py <job.json> <run_dir>`. Then `tools/check_run.py <run_dir>` checks the files and that every stored path's length equals c·τ. Older runs with padded diffuse files are converted by `tools/pack_run.py <run_dir>`, which replaces a file only after the channel from the packed file matches the original within −40 dB on every link.
