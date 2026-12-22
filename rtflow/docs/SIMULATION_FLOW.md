# The recommended simulation flow

How we turn a 3D model of a place into verified ray-traced channels, for still scenes and for scenes in motion. The settings named here, and why each was chosen, are in [PARAMETERS.md](PARAMETERS.md).

The flow rests on one choice: **trace once, synthesise many times.** Each run traces single-element ports and stores every path: coefficient, delay, angles, Doppler and interaction chain. The antenna array, polarisation, orientation, frequency grid and time instants are all applied offline afterwards, without tracing again. A run is checked before it is used, and it is stored as a self-contained folder that the [RT viewer](https://github.com/Weber-PKU/rt_viewer) opens.

```mermaid
flowchart LR
    S["Site<br/>scene, layout"] --> M["Materials<br/>bound at load"]
    M --> L["Links<br/>or a moving world"]
    L --> T1["Still scene<br/>three passes"]
    L --> T2["Moving scene<br/>path tracking"]
    T1 --> C["Check<br/>and pack"]
    T2 --> C
    C --> X["Synthesise / export<br/>H(t, f, antennas)"]
    C --> V["Viewer"]
```

## 0. Install and set up a site

1. Make an environment with Python 3.12, mitsuba 3.9.1, drjit 1.5.0, pyyaml, numpy and torch. Install the wheel of the [latest release](https://github.com/Weber-PKU/sionna-rt-weber/releases/latest) with `pip install --no-deps`. Check the driver rule in [PARAMETERS.md](PARAMETERS.md).
2. Clone this repository. Below, `$RTFLOW` is its `rtflow/` folder. The tools are plain scripts: run them with `python -s $RTFLOW/tools/<tool>.py`; they add `rtflow/` to their import path themselves.
3. Make a **site folder** for your place, with a `.rtsite` file at its top, for example

   ```json
   {"site": "my_site", "name": "my_site_rt", "scene": {"version": "v01", "detail": "simple", "clutter": true, "rt_dir": "rt"}}
   ```

   `name` is the folder's name on a server, and `scene` is the export that new layouts, worlds and jobs use. Without it the newest version is taken. The tools find the site from the current directory (or `RT_SITE_ROOT`) and expect this layout:

   | Path in the site | Holds |
   |---|---|
   | `modeling/<site>/<version>/<variant>/<detail>/<site>.xml` | the radio-mesh export: Mitsuba XML and one PLY per material |
   | `modeling/<site>/<version>/site.json` | optional: the buildings as rectangles, so that no user is placed inside one (`rtlib.paths.site_footprints`) |
   | `channels/<site>/layout_v<k>.yaml` | base stations, user area |
   | `channels/<site>/*.json`, `channels/<site>/worlds/` | probes and links; moving worlds |
   | `jobs/` | job files (JSON), one per run |
   | `rt_runs/`, `results/` | runs and analyses |

   Our own site is not public. Its folder follows exactly this layout.

## 1. Scene

Build the scene in Blender (or any tool) and export a radio mesh in which every surface carries a material *role* (wall, window, road, trunk, …). A good radio mesh is not a good visual mesh:
- remove features near or below a wavelength, and let the scattering coefficient stand for the relief;
- weld building shells so that corners and eaves form two-face edges, since Sionna diffracts only on those;
- model trunks as 12-sided prisms.

The XML only needs placeholder materials named `placeholder-<entry>`. `python -s $RTFLOW/tools/write_roles.py 3` writes the table that says which library entry each role uses (`radio_materials/roles_v3.json`).

## 2. Materials

`rtlib.scene.load_campus(version, detail, clutter, library_version, rt_dir=...)` loads the export of the current site and binds each placeholder to its library entry (`rtlib.materials.bind_materials`). Because binding happens at load time, a material study needs no new export. The library is versioned in [`radio_materials/`](../radio_materials/); each entry states its source.

## 3. Base stations and users

Write the layout (`channels/<site>/layout_v<k>.yaml`: station positions, heights, aim distance, user area). Then draw users from it, either as probes (a subset per station) or as links (every user point to every station):

```bash
python -s $RTFLOW/tools/make_probes.py 1 channels/<site>/probes_v1.json 60     # 60 probes per station
python -s $RTFLOW/tools/make_links.py 1 channels/<site>/links_v1.json sidewalk  # every point x every station
```

For a moving scene, generate a world instead: pedestrians, cyclists and cars on the user area, from `channels/<site>/worlds/<id>.yaml`. Some of them carry UEs.

```bash
python -s $RTFLOW/tools/make_world.py <id>            # add --replay for an HTML replay of the world
```

## 4a. Still scenes: three passes

A job file names the scene, the material library, the users and the settings of each pass. `tools/job.py static` writes one with our production settings, and `scripts/pipeline.sh` runs it, checks it and packs it into a project. Every command is in [STATIC_PIPELINE.md](STATIC_PIPELINE.md).

The mechanisms are traced in separate passes. Sionna switches refraction for the whole scene at once, and diffuse scattering depends on the polarisation of the incident field:

- **Pass 1: line of sight, specular reflection, diffraction.** Traced with V/H ports at both ends and the station upright. The fields are linear in these ports, so any panel, polarisation and orientation can be synthesised later.
- **Pass 2: diffuse scattering.** Traced at the station's real orientation, keeping only paths that include a diffuse reflection, so nothing is counted twice. The panel's size and element pattern may change offline, but not its polarisation or orientation.
- **Pass 3 (optional): transmission through real thin sheets** such as glass shelters. Refraction is on, and a path is kept only if every refraction is on an allowed sheet. Keep it off when the scene has no such sheets.

Every launch goes through `GuardedTracer`. It splits receiver batches and grows the buffers until no path is silently dropped, and it removes duplicate paths. The run folder (`campus_rt.rt_run/1`, or `/2` with a third pass; [RUN_FORMAT.md](RUN_FORMAT.md), [RUN_FORMAT_2.md](RUN_FORMAT_2.md)) holds the scene copy, the stations and links, and the paths of every pass. The diffuse pass is packed but complete. `check_run.py` verifies indices, row alignment, object ids and the path lengths against the delays.

## 4b. Moving scenes: path tracking

Two intervals set the pace. Every 10 ms (`discovery_ms`) rays are launched to find interaction chains that are not known yet. Every 1 ms (`solve_ms`, the time step of the channel) `PathSolver.evaluate_chains` solves every known chain for the positions of that moment. Which values are recommended and which are risky is in [PARAMETERS.md](PARAMETERS.md#moving-scenes-path-tracking). How and why is in [TRACKING.md](../../weber/TRACKING.md). `tools/job.py tracked` writes the job, and the same `scripts/pipeline.sh` runs, checks and packs it. Every command is in [TRACK_PIPELINE.md](TRACK_PIPELINE.md).

The result is a viewer project (`campus_rt.rt_run/5`, [RUN_FORMAT_4.md](RUN_FORMAT_4.md)). It contains every first- and third-pass path at every step, the diffuse scatterer set with a 100 ms preview, curves over time of every link, a check report, and its provenance.

## 5. Channels

`rtlib.synth.synthesize` turns stored paths into channels for any array that the traced ports span. It applies Jones-vector port weights and the synthetic-array phases, uses each pass's traced orientation, and evaluates any frequency grid and time instants. The viewer uses the same synthesis.
- **In the viewer:** the Export view writes channels of still and tracked runs.
- **From a script:** `tools/track_export.py` exports tracked runs and can solve the full diffuse pass again for any antenna, which needs a GPU. For still runs, call `rtlib.synth.synthesize` on the run folder.

An exported channel has the axes `[tick, frequency, user port, station port]`. The files are described in [EXPORT_FORMAT.md](EXPORT_FORMAT.md).

## 6. Check and compare

- **Physics checks of the engine:** `check_wedge_sweep.py`, `check_cylinder_sweep.py`, `check_slab.py`, `check_absorber.py`, `check_pass3.py`, and `check_track_engine.py` for tracking.
- **Comparing two settings or versions:** `compare_runs.py` and `compare_track_runs.py`, probe by probe (paired differences with bootstrap intervals), never by unlinked medians (L36).
- **Before changing a solver or material setting,** read [LESSONS.md](LESSONS.md). Each lesson records what a round of simulation work showed, and on what evidence.
