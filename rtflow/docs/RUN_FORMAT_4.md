# Tracked world run format (`campus_rt.rt_run/4` and `/5`)

A tracked run holds one world window with every path solved at a fixed step. **`/5` is `/4` with two additions**: the step may be a fraction of a millisecond, and moving bodies may shade paths instead of cutting them. The runner writes `/5` since 2026-12-22; readers read both.

- Times are milliseconds of the world. `time.solve_ms` is the step (1 in every `/4` run); it divides `discovery_ms`. The stored solutions are counted: step k is the time k · `solve_ms` (`rtlib.clock`), so in a run solved every 1 ms step and millisecond are the same number. File names, discoveries and previews stay whole milliseconds.
- `blockage` in `run.json`: `cut` (the only behaviour of `/4`) or `knife_edge` (`rtlib/blockage.py`). With `knife_edge` the stored coefficients of paths that touch no body include the shading, and every second discovery is launched without the bodies.

A run of format `campus_rt.rt_run/4` holds one world window with every path tracked at 1 ms ([PATH_TRACKING.md](history/PATH_TRACKING.md), LESSONS 56–63). Formats /1 to /3 keep their meaning. Written by `tools/track_run.py` (sionna-rt 2.2.1+weber.3), read by `rtlib.trackrun.TrackRun`.

What a run stores, and why:

- **First pass** (line of sight, specular, diffraction), and the **third pass** where a scene transmits: the chain of every path found (its identity), and its solution at every 1 ms tick. Sparser knots break at the switches (LESSONS 63), and every stored value is lossless to quantisation (worst −56 dB on the panel channel).
- **Diffuse pass**: the fixed scatterer set of the episode (one random realisation, LESSONS 62). Per-ms diffuse paths are too many to store; an export re-solves them. A 100 ms preview keeps the strongest paths for viewing.
- Everything a solve needs is kept (scene, world, chains, engine version), so any tick can be solved again and checked against the store.

## Layout

| File | Content |
|---|---|
| `run.json` | Format id, name, note, site, scene, library version, carrier; `world` (kind, UE orientation policy, spec); `time` (`start_ms`, `stop_ms`, `solve_ms`, `discovery_ms`, `diffuse_discovery_ms`, `lookahead_ms`, `keep_ms`, `block_ms`, `preview_ms`); `blockage`; pass settings and `pass_status` (`tracked`, `scatterers`, `not_requested`, `not_applicable`); guard; `preview_top`; `miss_alarm`; system; stations; UEs; links; `sionna_rt`, host, `code_version` (commit of the tools, rtflow), `site_version` (commit of the site folder; runs from 2026-12-20 22:00 PST on); at the end `complete`, `blocks` (SHA-256, bytes, rows and chains per link), time per stage, GPU peak |
| `world.json`, `world/agents.json`, `world/traj.npz` | The world as in /3 (generated worlds copy their data) |
| `stations.json`, `objects.json`, `scene/` | As in /3; object ids are stable (rank of the object name), agent objects listed with their agent and part |
| `links.json` | One link per station and UE: id, station, UE, `tau_ref_s` (distance at the UE's first tick in the window over c; the delay reference of the store and of synthesis) |
| `chains/<bs>_pass<n>.npz` | Chain table of a station and pass (below). Row k is chain k of that station and pass |
| `paths/<bs>/<start>.npz` | All solutions of one station over one block (`block_ms`, file named by its first tick, seven digits) |
| `preview/<bs>/<tick>.npz` | Every `preview_ms`: the `preview_top` strongest paths per link of every pass, with interaction points |
| `monitor.jsonl` | One line per discovery, station and pass (below) |
| `state/` | Resume state (`checkpoint.pkl`, `pools.npz` with stable object ids), written at every block end and deleted when the run completes; not part of the result |
| `progress.json` | While running: ticks done, seconds over all sessions, estimate of the rest; deleted when the run completes |
| `check/` | Written by `tools/track_check.py` after the run: `check.json`, `SUMMARY.md`, and `series.npz`, curves over time of every link (power by class, delay and angular spreads, K factor, Doppler, power switched, channel gain of the run's antennas; `rtlib/curves.py`) |

## Chain tables (`chains/<bs>_pass<n>.npz`, `format` = `campus_rt.rt_run/4:chains/1`)

| Array | Type, shape | Meaning |
|---|---|---|
| `ue` | int32 [C] | UE of the chain (with the station, its link) |
| `types` | uint8 [C, d] | Interaction types per depth (0 none, 1 specular, 2 diffuse, 4 refraction, 8 diffraction) |
| `objects` | int32 [C, d] | Stable object id per depth (−1 none) |
| `prims` | int32 [C, d] | Triangle per depth (−1 none) |
| `le` | int64 [C] | Local edge (0–2) of the diffraction triangle; −1 without diffraction. Diffuse: a key hash, not meaningful |
| `first_ms`, `last_ms`, `found_count` | [C] | First and last discovery that found the chain, and how many did |
| `found_indptr`, `found_ticks` | int64 [C+1], int32 [F] | Every discovery tick that found chain k: `found_ticks[found_indptr[k]:found_indptr[k+1]]` (added 2026-12-20; runs before it lack them). With them a reader rebuilds the set solved at any tick (below) |
| `vloc`, `probs`, `dyn`, `samples_per_src` | diffuse only | Fixed points up to the last diffuse reflection (float32 [C, d, 3]; agent objects in the agent's frame, otherwise world frame; zero after), launch sampling probabilities, whether the chain touches an agent, rays per source |

Discovery runs `lookahead_ms` (200 ms) ahead of solving, so a chain found at D is solved from D − `lookahead_ms` on: paths that one launch misses (small moving body facets, LESSONS 64) are filled in from any later launch within that span. A chain is solved at tick t while its UE is present and the last discovery that found it, among the discoveries made before t was solved, is no earlier than t − `keep_ms`. Tick t is solved after the discovery D_t = the first discovery tick ≥ t + `lookahead_ms` (or the last of the window), so the solved set at t is: the chains with a found tick in [t − `keep_ms`, D_t].

The diffuse pass is solved (preview, export) at tick t over: chains on static objects with `first_ms` ≤ t + `keep_ms` and a found tick in [t − `keep_ms`, D_t]; chains touching an agent (`dyn`) only if found by the diffuse launch at ⌊t / `diffuse_discovery_ms`⌋ · `diffuse_discovery_ms`.

## Blocks of solutions (`paths/<bs>/<start>.npz`, `format` = `campus_rt.rt_run/<4 or 5>:paths_block/1`)

Arrays `start_ms`, `stop_ms`, `station`, and per pass n and link l the arrays `p<n>_l<l>_<field>` of `rtlib.trackstore` (`encode` then `delta_encode`, every solution a knot): `chain` and `iv` (the chains and their on-intervals in this block), and per knot, sorted by chain then tick and delta-coded along each chain, `kn_chain`, `kn_tick` (the step), `kn_lm` (16-bit log-magnitude, 0 = exact zero), `kn_ph` (16-bit phase, signed steps), `kn_tau` (steps of 1e-14 s from `tau_ref_s`), `kn_fd` (0.01 Hz), `kn_kt`, `kn_kr` (octahedral directions, 2 × int16). Integers are narrowed to the smallest type that holds them. `TrackRun.paths_at(link, t_ms)` returns the paths of a link at a time with their chain-table rows, and refuses a time between two solutions.

Coefficients are the ports of the traced arrays: first and third pass V/H at both ends, traced upright (orientation 0) at the station and at the UE; diffuse pass at the station's real orientation with the ports of its real polarization (`traced_ports.pass2`: V in runs before 2026-12-21, ±45° by default since), V/H upright at the UE. `stations.json` states this as `traced_orientation` per pass (runs from 2026-12-20 on; earlier runs follow the same rule without the field). The panel, UE pattern and orientation are applied on export (`rtlib.synth`), as in /3.

## Preview (`preview/<bs>/<tick>.npz`, `format` = `campus_rt.rt_run/4:preview/1`)

Per pass n present: `p<n>_link`, `p<n>_chain`, `p<n>_a`, `p<n>_tau`, `p<n>_k_t`, `p<n>_k_r`, `p<n>_points` (float32 [P, d, 3], world frame at that tick), `p<n>_types`, `p<n>_objects` (stable ids); `kept_power_share` (JSON: per pass and link, the power share of the kept paths). Pass 2 coefficients are for the diffuse ports (`traced_ports.pass2` at the station's real orientation, V/H at the UE).

## Monitor (`monitor.jsonl`)

- Discovery lines (`pass`, `chains`, `new_share_max`, `new_share_median`): the power share, per link, of launched paths whose chain no earlier discovery had found (information; most are real switch-ons or paths found late, which the lookahead places correctly).
- `check` = `store_gap` (the alarm): the chains new at a discovery D, solved at D − `lookahead_ms` − `discovery_ms`, the latest tick D no longer reaches. Those valid there were found too late, so the store lacks them at that tick. `share_max`, `share_median`: their power over the link's stored power plus theirs; `alarm`: links above `miss_alarm`.
- `check` = `launch_vs_solved` (`missed_share_max`, `missed_share_median`): at each discovery tick, the power share of launched paths that the solution of the pool does not contain. It stays near zero except where the launcher accepts a reflection point just outside its triangle (float32 at a facet edge of a 12-sided trunk; exact float64 geometry rejects it, as the solver does).
