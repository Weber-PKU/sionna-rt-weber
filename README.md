# sionna-rt-weber

Radio channels from a 3D model of a place: for users who stand still, and for people, cyclists and cars that move. This is a build of [NVlabs/sionna-rt](https://github.com/NVlabs/sionna-rt) 2.2.1 with a complete simulation engine, `sionna.rt.sim`. You describe what you want in a job file, run it on one GPU or several, and get every propagation path. Antennas, frequencies and time steps are chosen afterwards, without tracing again.

**[Read the manual](doc/source/simulation/index.md)**, begin with a [first result in five minutes](doc/source/simulation/start.md), or work on screen with the **[RT viewer](https://github.com/Weber-PKU/rt_viewer)**.

https://github.com/user-attachments/assets/06b0ad4c-65eb-434c-8db0-804e51b207b6

*What the engine and the viewer do, in 100 seconds with sound. In full quality: [1080p, 46 MB](https://github.com/Weber-PKU/rt_viewer/releases/download/v2.1.1/rt_viewer_film.mp4).*

![A path is followed by solving, not by searching](doc/source/simulation/figures/launch_and_solve.png)

*Left: one reflection at three moments. Its point slides along the wall, and is computed rather than searched. Right: rays are launched every 10 ms to find new paths; every known path is solved every 1 ms.*

## Key features

- **Paths followed every millisecond.** Rays look for new paths every 10 ms; every known path is computed exactly at each 1 ms step, so no path flickers as rays happen to hit or miss. → [How it works](doc/source/simulation/how_it_works.md)
- **Diffraction you can trust.** Errors of Sionna RT at edges are fixed and checked against exact solutions. → [The table below](#fixed-in-the-ray-tracer)
- **Trace once, choose antennas later.** Any panel, polarisation, orientation and frequency grid is put on afterwards, at the station and at the user, down to single elements, without tracing again. → [Antennas](doc/source/simulation/antennas.md)
- **Sites and bands.** Stations with one or three sectors, and material values for 2.6, 3.5, 4.9, 7, 15 and 28 GHz, each with its source; the last two are rough. → [Materials by band](doc/source/simulation/materials.md)
- **Users where they really are:** in the street, on a floor of a building, in a car, among trees and moving people. Every material value has a source. → [Propagation](doc/source/simulation/propagation.md)
- **Made for long runs.** Several GPUs, going on after a crash, and a check of every finished run against a fresh solution. → [On a server](doc/source/simulation/server.md)
- **All of it on screen.** Set up, run, inspect and export in the RT viewer. → [Work on screen](#work-on-screen-the-rt-viewer)

### Fixed in the ray tracer

| In Sionna RT 2.2.1 | In this build | Fix |
|---|---|---|
| The diffracted field is wrong at edges, with jumps of up to 8 dB | Error at a metal corner -42 dB instead of -19.5 dB | [PR #97](https://github.com/NVlabs/sionna-rt/pull/97) |
| No diffracted path behind edges wider than 90°, such as those of a tree trunk | Found for 120 of 120 test receivers instead of none | [PR #90](https://github.com/NVlabs/sionna-rt/pull/90) |
| Paths can get lost without a warning, up to 1.4 % of them in our test | None is lost to table collisions, and a launch that did not fit its buffer is repeated | this build |
| GPU code is compiled again when the number of paths changes | Not any more; a run with many launches took 6 % less time | [PR #103](https://github.com/NVlabs/sionna-rt/pull/103) |

The pull requests are the work of their authors and were not merged upstream when this build was made. Details and tests: [What this build changes](weber/PATCHES.md).

The release comes with [a full example](doc/source/simulation/moving.md#a-full-example-the-campus): a campus with trees, and with people, bicycles and cars on the move. The manual also shows how to set up [a place of your own](doc/source/simulation/site.md).

## Work on screen: the RT viewer

The [RT viewer](https://github.com/Weber-PKU/rt_viewer) is the graphical side of this engine: a local web page that sets up simulations, runs them and shows what they found. The engine does the work, so the same simulations also run by command line and from Python.

![A user on the third floor of a building, with the paths that reach them and the channel they make](https://raw.githubusercontent.com/Weber-PKU/rt_viewer/v2.0.1/screenshots/indoors.png)

- **Set up and run.** Place stations and users on a map, in the street, on a floor or in a car. See time and disk before you start, then run on this computer or on a server, and watch, pause, resume and fetch.
- **Look into a result.** See the paths of a link at any millisecond, with its channel, delays, angles and polarisation. Change the antennas or switch a mechanism off, and all of it follows.
- **See the place.** The same moment in daylight, with trees, people and cars.
- **Export** channels for the links and times you choose.

![Setting up a simulation: a station is moved on the map, and the estimate follows](https://raw.githubusercontent.com/Weber-PKU/rt_viewer/v2.0.1/screenshots/simulation.png)

Clone it next to this repository and start it; its [front page](https://github.com/Weber-PKU/rt_viewer#start) shows how. Version 2.4.0 or later goes with this build.

## Install

### With an AI agent

Copy this to a coding agent that can use the terminal of your computer, such as Claude Code, Codex or Cursor. It ends with a small simulation of our campus, open in your browser.

```text
Set up sionna-rt-weber and its RT viewer on this computer, and go on until I can see a simulation in my browser.

1. Check that there is an NVIDIA GPU with driver 570 or later, about 10 GB of free GPU memory and 20 GB of free disk, and Python 3.12. If something is missing, tell me what, and stop.
2. Make a new folder. Put into it, side by side: a clone of https://github.com/Weber-PKU/sionna-rt-weber, a clone of https://github.com/Weber-PKU/rt_viewer, and the unpacked campus_pku_v05.zip from the latest release of sionna-rt-weber.
3. Make a Python environment inside this folder. Install into it the clone of sionna-rt-weber (from its folder, not from PyPI), PyTorch with CUDA, and pyyaml.
4. Simulate a small piece of the campus. In campus_pku_v05, copy the job jobs/track/demo.json under a new name, inside the file as well. Keep only station J and the window from 3040 to 3140 ms. Start it with "python -m sionna.rt.sim start <job> --projects ../rt_projects" and follow it with "python -m sionna.rt.sim status ../rt_projects". It takes a few minutes. "python -m sionna.rt.sim doctor <project>" says in one word whether the result is sound.
5. Start the viewer: server.py in rt_viewer, with "--projects-root ../rt_projects --open". Before that, set RTV_ENGINE_PYTHON to the Python of the environment, so that the page can simulate too.

At the end, tell me the address of the page, how to start it again tomorrow, and three things to try in it.
If a step fails, read the README of both repositories and the manual in sionna-rt-weber/doc/source/simulation. Do not change their code. Ask me before you install or change anything outside the new folder.
```

For the time after that, [`skills/sionna-rt-simulate`](skills/sionna-rt-simulate/SKILL.md) teaches an agent to write jobs, run them and read the results, and the viewer writes a page with which an agent can supervise a long run.

### By hand

You need Python 3.12 and an NVIDIA GPU with driver 570 or later ([older drivers](weber/drjit/README.md)).

```bash
git clone https://github.com/Weber-PKU/sionna-rt-weber
cd sionna-rt-weber
pip install . torch pyyaml
python -m sionna.rt.sim --help
```

Then four users in a street that comes with Sionna:

```python
from sionna.rt.sim import Job, Simulation

job = Job.new_still("first", scene={"file": "simple_street_canyon"},
                    users=[[-10, 0, 1.5], [10, 3, 1.5], [22, -30, 1.5], [-25, 40, 1.5]],
                    stations=[{"name": "A", "position": [-33, 11, 32],
                               "azimuth_deg": 0, "downtilt_deg": 20}])
run = Simulation(job).run("first")
H = run.channel(link=0)              # [frequency, user port, station port]
```

Use an environment of its own, because this package takes the place of `sionna-rt`. Everything of upstream still works; see [its README](README_upstream.md).

To look at the run in the viewer, make it a project first: `python -m sionna.rt.sim pack first_project --run first`.

## Where things are

| Folder | Content |
|---|---|
| [`src/sionna/rt/sim/`](src/sionna/rt/sim/) | the simulation engine; everything else in `src/` is Sionna RT with [our changes](weber/PATCHES.md) |
| [`doc/source/simulation/`](doc/source/simulation/index.md) | the manual |
| [`test/sim/`](test/sim/) | its tests; those in `physics/` compare with exact solutions |
| [`scripts/`](doc/source/simulation/server.md) | shell scripts that run jobs on a server |
| [`skills/`](skills/sionna-rt-simulate/SKILL.md) | for AI agents: how to simulate, and how to install Sionna RT |
| [`weber/`](weber/PATCHES.md) | what differs from upstream, with a demo of path tracking |

| Branch or tag | Content |
|---|---|
| `weber/main` | this page |
| `v2.2.1-weber.<n>` | the builds; `pip wheel --no-deps .` makes a wheel from any of them |
| `main` | upstream, for comparison |

License: Apache-2.0, as upstream. Building outlines in the pictures: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL.
