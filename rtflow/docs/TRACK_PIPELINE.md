# Tracked-world pipeline: from a job file to a checked viewer project

How to produce one tracked world run (`campus_rt.rt_run/5`, [RUN_FORMAT_4.md](RUN_FORMAT_4.md)) without anyone watching it, and how to check, fetch, open and export it. The pipeline runs on one GPU of a server; everything after the fetch runs locally. Settings and their evidence are in [PARAMETERS.md](PARAMETERS.md) and [LESSONS.md](LESSONS.md) 56–72.

The tools live in `rtflow/` of sionna-rt-weber and run from inside a site folder (one holding `.rtsite`: scene, worlds, job files; see [../README.md](../README.md)). Below, `$RTFLOW` is the rtflow folder: on a server `~/rtflow`, locally your checkout's `rtflow/`. `<site name>` is the `name` in `.rtsite`, which is also the site's folder on a server.

## 1. Steps

| Step | Where | What | Tool |
|---|---|---|---|
| Job | local | Write `jobs/track/<name>.json` with the production settings, change what you need (section 2), commit. It says what the run will take and what is risky | the viewer's New simulation page, or `tools/job.py tracked <name> --world <id> --window <start> <stop> --server <host>` |
| Sync | local → server | Tools to `~/rtflow`, site and scene to `~/<site name>` | `$RTFLOW/scripts/sync_server.sh <host> [scene version]` (from the site) |
| Run | server | Discover and solve the window; resumes by itself after a crash | `$RTFLOW/scripts/pipeline.sh` → `tools/track_run.py` |
| Check | server (GPU) | Acceptance checks, `check/SUMMARY.md` | `tools/track_check.py` |
| Pack | server | Make the run folder a self-contained viewer project and check it | `tools/pack_project.py`, `tools/check_project.py` |
| Fetch | server → local | Copy the project to `../rt_projects/<name>/` next to the site (`RT_PROJECTS` overrides) | `$RTFLOW/scripts/fetch_project.sh` |
| Look, export | local (or server) | Open the project in the viewer; Export view (section 1a) | `rt_viewer/start_viewer.cmd`, `tools/track_export.py` |

Start on the server, from the site folder. `<projects root>` is a folder on a disk with room:

```bash
cd ~/<site name> && setsid nohup bash ~/rtflow/scripts/pipeline.sh jobs/track/<name>.json <projects root> 0 > /dev/null 2>&1 < /dev/null &
```

Arguments: job file, projects root, GPU index (default 0), attempts (default 6). The pipeline writes `<root>/<name>/STATUS` (one line), `pipeline.log`, `job.json` and the run at `runs/<site>/<name>/`. `STATUS` moves through `RUNNING`, `RETRYING ...`, `CHECKING`, `PACKING`, and ends with `DONE check pass`, `DONE check FAIL ...` or `FAILED ...`. Progress while running: `runs/<site>/<name>/progress.json` (ticks done, seconds, estimate of the rest; rewritten at every block end).

Fetch (local, Git Bash, from the site folder): `$RTFLOW/scripts/fetch_project.sh <host> <projects root>/<name>`. It copies the project to `../rt_projects/<name>/` next to the site and checks every file after the copy.

## 1a. Export

Open the project in the viewer, Export: tick links, choose a time range and what to write. The page runs `tools/track_export.py`, or gives the commands that run it on the server that made the project. What an export holds: [EXPORT_FORMAT.md](EXPORT_FORMAT.md).

The full diffuse pass needs a GPU, sionna-rt 2.2.1+weber.3, and a run with discovery ticks in its chain tables (runs from 2026-12-20 12:00 PST on). It is solved again from the run's own scene, world and scatterers, for any station polarization and orientation; no site folder is needed. Cost: about 0.5 s per link and tick for a station with about 1 M scatterers, plus under a minute to load. Without it: about 2 ms per link and tick with 64 × 2 ports. On the GPU type that made the run the result is exact; another type found 2,346 of 2,348 preview paths at −62 dB.

## 2. The job file

`tools/job.py` writes it, and [`rtlib/jobspec.py`](../rtlib/jobspec.py) describes every field. A field that is left out takes the production value. A misspelt field or a missing file stops the job before it starts. The fields that decide cost and coverage:

| Field | Production value | Why |
|---|---|---|
| `world` | `{"kind": "generated", "id": <world>, "ue_orientation": "random"}` | worlds from `worldgen` (`channels/<site>/worlds/`) |
| `window` | `{start_ms, stop_ms}`, start on a 100 ms tick | |
| `stations`, `ues` | default all; `ues` picks UE ids of the world | other carriers stay in the world as bodies |
| `pass1.samples_per_src` | 2.56e8 | fewer rays miss far more power (LESSONS 65) |
| `vary_seed` | true | one seed misses the same paths at every discovery (LESSONS 65) |
| `solve_ms` | 1 | the time step of the CSI: every known path is solved this often, exactly. Take the finest step you will need (LESSONS 69) |
| `discovery_ms`, `lookahead_ms` | 10, 200; `discovery_ms` recommended 5–10, risky above 20 | how often rays look for new paths (LESSONS 58, 64, 70) |
| `launch_max`, `launch_new_share` | 1, 0.03 | up to this many launches per discovery while one still finds a larger share of a link's power anew (LESSONS 70) |
| `blockage` | `cut` | or `knife_edge`: moving bodies weaken the paths near them (LESSONS 71) |
| `diffuse_discovery_ms` | 20 | diffuse pool complete at 20 ms (LESSONS 62) |
| `block_ms` | 500 | a crash loses at most one block; bigger blocks code slightly better |
| `preview_ms`, `preview_diffuse_share` | 100, 0.999 of the link's total power (100–5000 paths) | the viewer's diffuse picture; exports re-solve the full set |
| `guard.batch` | 8 | 8 receivers per launch; 9–16 UEs cost a second launch per station |

## 3. Cost

`tools/job.py` says what a job will take, and so does the viewer's New simulation page (`rtlib/estimate.py`: counts of launches, solutions and previews times what each took). With 4 stations and 8 users on one RTX 4090, one world second takes about 45 minutes: 70 % of it launching rays for the main paths, 10 % solving them every 1 ms, 10 % diffuse paths, the rest starting and checking. Up to 8 users share one launch per station; 9 to 16 need a second. Storage per link and world second: about 4.5 MB of paths at 1 ms (6.7 MB at 0.5 ms), plus about 2.3 MB for previews and chain tables. Measured numbers of each run are in its `check/SUMMARY.md` and `PROVENANCE.json`.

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
| continuity | information: power steps from one solution to the next (> 1, 3, 10 dB) and the worst one; real blockage switches cause some |

An agent accepting a run reads `CHECK.md`, opens the worst continuity step in the viewer, and looks at a few links by eye (paths follow the moving people; nothing flickers).

## 5. When something goes wrong

- **`STATUS` is FAILED at once**: the job has a mistake; `pipeline.log` names it. `tools/job.py check <job>` finds it before you send it.
- **Crash or reboot during the run**: the pipeline retries up to 6 times; each attempt resumes from `state/` at the last block end. After a reboot, start the same command again: it resumes too.
- **Disk full**: `track_run` stops with an error; free space, or choose another projects root, and start the command again.
- **`STATUS` FAILED at packing**: run `python -s $RTFLOW/tools/pack_project.py <project> <job>` by hand (from the site).
- **Check FAIL**: read `check/check.json`; the run is kept either way.
