# rtflow: the simulation tools

`rtflow` holds the tools around sionna-rt-weber that make a 3D model of a place into checked channels. They cover:
- binding materials and placing base stations;
- tracing still scenes in three passes;
- tracking paths through moving worlds;
- packing, checking and exporting the results.

Start with [the simulation flow](docs/SIMULATION_FLOW.md). All documents are listed in [docs/README.md](docs/README.md).

## Setup

```bash
export RTFLOW=/path/to/sionna-rt-weber/rtflow        # the tools; generated queue files call $RTFLOW/tools/...
cd /path/to/my_site                                   # a site folder: holds .rtsite, the scene, layouts, worlds, jobs
python -s $RTFLOW/tools/audit_env.py                  # versions of sionna-rt, mitsuba, drjit, and rtlib internals
```

The tools are scripts. They put `rtflow/` on their import path and read site files relative to the site folder, which they find by its `.rtsite` marker (or `RT_SITE_ROOT`); see [`rtlib/paths.py`](rtlib/paths.py). Their own data travels with them: the material library in `radio_materials/` and the docs in `docs/`. A site holds only what is unique to a place: the scene, layouts, worlds, job files, runs and results.

To look at runs, use the [RT viewer](https://github.com/Weber-PKU/rt_viewer) (v1.8.0 or newer goes with this version of rtflow, and the viewer checks that the two fit). It opens a site folder through its `.rtviewer` manifest, or a packed project from `pack_project.py`. A site's `.rtsite` tells the tools where to *make* runs; a `.rtviewer` tells the viewer where to *read* them.

Requirements: the environment of [docs/PARAMETERS.md](docs/PARAMETERS.md) (Python 3.12, sionna-rt 2.2.1+weber.3, mitsuba 3.9.1, drjit 1.5.0), plus numpy, pyyaml and torch. A GPU is needed for tracing, re-solving and the physics checks. Storage formats, synthesis and the CPU tests run anywhere.

## Contents

| Folder | What |
|---|---|
| [`rtlib/`](rtlib/) | the library: scene and material loading, guarded tracing, raw-path storage, synthesis, metrics, path tracking, run formats |
| [`worldgen/`](worldgen/) | moving worlds: pedestrians, cyclists and cars with collision-free swept volumes |
| [`tools/`](tools/) | command-line tools (below) |
| [`scripts/`](scripts/) | `pipeline.sh` (unattended: check the job, run, check the run, pack, check the project; tracked and static), `sync_server.sh` (tools and site to a server), `fetch_project.sh` (project back, checksums verified) |
| [`radio_materials/`](radio_materials/) | the material library (`library_v<k>.yaml`, sources per entry), glazing fits, role tables |
| [`tests/`](tests/) | CPU tests (`test_jobspec`, `test_export`, `test_trackrun`, `test_steps`, `test_synth`, `test_world_interp`, `test_world_replay`, `test_world_t0`) and GPU tests (`test_evaluate_chains` in Sionna's own scenes, `test_stage0` in our site) |
| [`docs/`](docs/) | flow, runbooks, parameters, formats, lessons ([index](docs/README.md)) |

### rtlib

| Module | Does |
|---|---|
| `paths` | where the code is and where the site is |
| `scene`, `materials` | load an exported scene and bind library materials; slab physics; mesh audit |
| `layout`, `devices` | base-station layouts and user areas; antenna arrays and orientations |
| `solver` | `GuardedTracer`: one station per call, receivers in batches, no silently dropped path, duplicates removed |
| `rawpaths`, `pathpack` | paths of one transmitter to many receivers, free of the array geometry; compact packing of diffuse passes |
| `transmission` | the third pass through thin sheets |
| `synth`, `metrics` | channel synthesis for any array, frequency grid and time; propagation and panel metrics |
| `world`, `agents`, `mobility`, `interp` | worlds, agent meshes posed per snapshot, time evolution, path-level interpolation |
| `jobspec`, `estimate` | the job file: production settings, every field, what is wrong with a job and what is risky; hours and disk it will take |
| `exportspec`, `exportlock` | what an export of a tracked run may ask for, checked in one place; one writer per export folder |
| `track`, `diffuse_track`, `trackrun`, `trackstore`, `clock` | path tracking: chains, pools, `evaluate_chains`, diffuse scatterer sets, the tracked-run format and its time step |
| `blockage` | moving bodies that shade a path instead of cutting it (3GPP TR 38.901, blockage model B) |
| `curves` | curves over time of every link, stored with a run |
| `umi_ref` | the 3GPP TR 38.901 UMi reference used to check realism |

### tools

| Group | Tools |
|---|---|
| Jobs | `job` (write a job with the production settings, check one, say what it takes; the RT viewer's New simulation page runs it) |
| Prepare a site | `write_roles`, `make_probes`, `make_links`, `make_world`, `make_trajectories`, `make_fixture_shelter`, `plot_layout` |
| Still scenes | `stage3_run`, `check_run`, `pack_run`, `compare_runs`, `stage3_aggregate` |
| Moving scenes | `track_run`, `track_check`, `track_export`, `track_common`, `compare_track_runs`, `world_run`, `world_jobs` |
| Projects | `pack_project`, `check_project` (both kinds, [PROJECT.md](docs/PROJECT.md)) |
| Engine and physics checks | `check_wedge`, `check_wedge_sweep`, `check_wedge_faces`, `check_cylinder`, `check_cylinder_sweep`, `check_slab`, `check_absorber`, `check_pass3`, `check_track_engine`, `check_canonical_faces`, `check_canonical_campus`, `check_diff_dups`, `check_t1_doppler`, `check_t1_repeat`, `check_world_t0`, `audit_env` |
| Studies behind the settings | `stage3_jobs` (the batches of the solver study), `stage1_materials`, `stage2_scene_check`, `stage3_b3`, `stage3_b4`, `stage4_analysis`, `stage4_umi`, `stage5_validate`, `study_pack`, `t2_interp`, `track_eval`, `track_analyse`, `track_diffuse`, `track_store_test`, `visualize_snapshots` |

Every tool's docstring gives its usage. The study tools reproduce the analyses behind [docs/LESSONS.md](docs/LESSONS.md). They name files of our own site, which is not public, and are kept as records. The tools of the other groups work on any site.

## Formats

Run folders keep the format ids under which they were written (`campus_rt.rt_run/1` to `/5`), so earlier runs stay readable:
- [`RUN_FORMAT.md`](docs/RUN_FORMAT.md): still scene, passes 1–2;
- [`RUN_FORMAT_2.md`](docs/RUN_FORMAT_2.md): still scene with a third pass;
- [`RUN_FORMAT_3.md`](docs/RUN_FORMAT_3.md): world snapshots;
- [`RUN_FORMAT_4.md`](docs/RUN_FORMAT_4.md): tracked world (`/5`: at any time step).

A change in the meaning or layout of a run file needs a new format id.

## Maintenance

This folder is the only home of the tools; sites hold no code. Rules:
- Change tools here, commit them, and sync them to servers with `scripts/sync_server.sh`.
- Every run records the tools' commit (`code_version`) and the site's commit (`site_version`).
- A change that the RT viewer must follow raises `INTERFACE` in `rtlib/exportspec.py`, together with `NEEDS` in the viewer.
- Add a lesson to `docs/LESSONS.md` when a round of work changes a setting.
