# Tracked-world pipeline: from a job file to a checked viewer project

How to produce one tracked world run (`campus_rt.rt_run/4`, [RUN_FORMAT_4.md](RUN_FORMAT_4.md)) without anyone watching it, and how to check, fetch, open and export it. The pipeline runs on one GPU of a server; everything after the fetch runs locally. Settings and their evidence are in [PATH_TRACKING.md](PATH_TRACKING.md), [PARAMETERS.md](PARAMETERS.md) and [LESSONS.md](LESSONS.md) 56–67.

The tools live in `rtflow/` of sionna-rt-weber and run from inside a site folder (one holding `.rtsite`: scene, worlds, job files; see [../README.md](../README.md)). Below, `$RTFLOW` is the rtflow folder: on a server `~/rtflow`, locally your checkout's `rtflow/`; the site is `~/campus_rt` on a server.

## 1. Steps

| Step | Where | What | Tool |
|---|---|---|---|
| Job | local | Write `jobs/track/<name>.json` in the site (below); commit | editor |
| Sync | local → server | Tools to `~/rtflow`, site and scene to `~/<site name>` | `$RTFLOW/scripts/sync_server.sh <host> v04` (from the site) |
| Run | server | Discover and solve the window; resumes by itself after a crash | `$RTFLOW/scripts/pipeline.sh` → `tools/track_run.py` |
| Check | server (GPU) | Acceptance checks, `check/SUMMARY.md` | `tools/track_check.py` |
| Pack | server | Make the run folder a self-contained viewer project | `tools/pack_project.py` |
| Fetch | server → local | Copy the project to `../rt_projects/<name>/` next to the site (`RT_PROJECTS` overrides) | `$RTFLOW/scripts/fetch_project.sh` |
| Look, export | local (or server) | Open the project in the viewer; Run panel → Export (section 1a) | `rt_viewer/start_viewer.cmd`, `tools/track_export.py` |

Start (from the site folder on the server, `~/campus_rt`; projects on the large disk when the SSD is short):

```bash
cd ~/campus_rt && setsid nohup bash ~/rtflow/scripts/pipeline.sh jobs/track/<name>.json /data1/weber/rt_projects 1 > /dev/null 2>&1 < /dev/null &
```

Arguments: job file, projects root, GPU index (default 1), attempts (default 6). The pipeline writes `<root>/<name>/STATUS` (one line), `pipeline.log`, `job.json` and the run at `runs/<site>/<name>/`. `STATUS` moves through `RUNNING`, `RETRYING ...`, `CHECKING`, `PACKING`, and ends with `DONE check pass`, `DONE check FAIL ...` or `FAILED ...`. Progress while running: `runs/<site>/<name>/progress.json` (ticks done, seconds, estimate of the rest; rewritten at every block end).

Fetch (local, Git Bash, from the site folder): `$RTFLOW/scripts/fetch_project.sh sionna48 /data1/weber/rt_projects/<name>`. It copies the project to `../rt_projects/<name>/` (for campus_rt: `eiw_mac/rt_projects/<name>/`) and compares the block checksums after the copy.

## 1a. Export

Open the project in the viewer, Run panel → Export: links, ticks (from, to, every), RBG or PRB centres, antennas from the current Parameters (or the run's system), diffuse pass, optional per-ms path tables. Output goes to `<project>/exports/<time>_<name>/`: `H_link<id>.npy` complex64 [tick, frequency, port] (port order UE slant, station slant, panel element), `paths_link<id>.npz`, `export.json` (everything resolved).

| Diffuse | How | Where it runs |
|---|---|---|
| leave out, preview | the viewer's own synthesis from the stored paths (preview: nearest 100 ms preview) | the viewer process, any computer |
| full | `$RTFLOW/tools/track_export.py`: re-solves the diffuse pass from the scatterer set at each tick, synthesises every pass with `rtlib.synth` (bit-identical to the viewer for the stored passes; test in rt_viewer `tests/test_track.py`) | locally: the viewer starts it in `C:/Users/Weber/venvs/sionna_weber3` (venv on the `sionna_weber` conda env with sionna-rt 2.2.1+weber.3 from `sionna_rt_weber_track`; `RTV_WEBER3_PYTHON`, `RTV_RTFLOW` (tools), `RTV_CAMPUS_RT` (site) override); on a server: the panel's "Server commands" button writes the commands (spec, run, `scp` back) |

The full export needs the run's discovery ticks in the chain tables (runs from 2026-12-20 12:00 PST on) and a site folder whose scene and world equal the run's copies (the script compares them and refuses otherwise). Cost: about 0.5 s per link and tick for a station with about 1 M scatterers (pilot_8s, link 23, sionna48; 4.25 s before the selection was vectorised on 2026-12-20, same H bit for bit), plus about 15 s to load the scene and the chain tables. A local re-solve on a different GPU found 2,346 of 2,348 preview paths at −62 dB; on the server that made the run it is exact.

## 2. The job file

As `jobs/track/pilot_8s.json`. Fields of `tools/track_run.py` (its docstring lists them all); the ones that decide cost and coverage:

| Field | Production value | Why |
|---|---|---|
| `world` | `{"kind": "generated", "id": <world>, "ue_orientation": "random"}` | worlds from `worldgen` (`channels/campus_pku/worlds/`) |
| `window` | `{start_ms, stop_ms}`, start on a 100 ms tick | |
| `stations`, `ues` | default all; `ues` picks UE ids of the world | other carriers stay in the world as bodies |
| `pass1.samples_per_src` | 2.56e8 | fewer rays miss far more power (LESSONS 65) |
| `vary_seed` | true | one seed misses the same paths at every discovery (LESSONS 65) |
| `discovery_ms`, `lookahead_ms` | 10, 200 | LESSONS 61, 64 |
| `diffuse_discovery_ms` | 20 | diffuse pool complete at 20 ms (LESSONS 62) |
| `block_ms` | 500 | a crash loses at most one block; bigger blocks code slightly better |
| `preview_ms`, `preview_diffuse_share` | 100, 0.9995 of the link's total power (100–5000 paths) | the viewer's diffuse picture; exports re-solve the full set |
| `guard.batch` | 8 | 8 receivers per launch; 9–16 UEs cost a second launch per station |

## 3. Cost (sionna48, one A6000-class GPU, measured 2026-12-20)

Per world second with 4 stations: about 1.46 h for 16 UEs (pilot_s256: 1,578 s for 300 ms), dominated by the first-pass launches (40 %) and the 1 ms solves (16 %). With 8 UEs the launches take one call per station instead of two. Storage per link and world second: about 5.8 MB of per-ms paths; diffuse preview +17 %; chain tables grow slowly. Measured numbers of each run are in its `check/SUMMARY.md` and `PROVENANCE.json`.

## 4. Acceptance

`tools/track_check.py` writes `check/check.json` and `check/SUMMARY.md`; the verdict is pass when every check passes:

| Check | Criterion |
|---|---|
| complete | run.json `complete`; every block, chain table and preview file of the window exists |
| integrity | every block's SHA-256 and size equal those in run.json |
| decode | every block decodes for every link and pass; ticks inside the block; chains of the link's UE; finite values |
| monitor | no duplicated monitor lines (resume cuts the file back); `store_gap` alarms on at most 10 % of link checks (measured 4.8–5.6 %: brief reflections off moving people, accepted by the owner for the pilot; more means a regression) |
| resolve | at 16 sampled (link, tick): stored paths equal a fresh solve from the chain table (NMSE ≤ −45 dB; quantisation gives about −56 dB), and the solved set rebuilt from the chain table holds no valid unstored chain (≤ 1e-4 of the power) |
| diffuse | at 4 preview ticks: preview diffuse paths equal a fresh solve from the scatterer set (≤ −45 dB, none missing) |
| continuity | information: 1 ms power steps (> 1, 3, 10 dB) and the worst one; real blockage switches cause some |

An agent accepting a run reads `CHECK.md`, opens the worst continuity step in the viewer, and looks at a few links by eye (paths follow the moving people; nothing flickers).

## 5. When something goes wrong

- **Crash or reboot during the run**: the pipeline retries up to 6 times; each attempt resumes from `state/` at the last block end. After a reboot, start the same command again: it resumes too.
- **Disk full**: `track_run` stops with an error; free space (or move the root to `/data1`) and start the command again.
- **`STATUS` FAILED at packing**: run `python -s $RTFLOW/tools/pack_project.py <project> <job>` by hand (from the site).
- **Check FAIL**: read `check/check.json`; the run is kept either way.
