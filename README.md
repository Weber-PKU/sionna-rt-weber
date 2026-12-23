# sionna-rt-weber

Radio channels from a 3D model of a place: for users who stand still, and for people, cyclists and cars that move. This is a build of [NVlabs/sionna-rt](https://github.com/NVlabs/sionna-rt) 2.2.1 with a complete simulation engine, `sionna.rt.sim`. You describe what you want in a job file, run it on one GPU or several, and get every propagation path. Antennas, frequencies and time steps are chosen afterwards, without tracing again.

**[Read the manual](doc/source/simulation/index.md)**, or begin with a [first result in five minutes](doc/source/simulation/start.md).

![A path is followed by solving, not by searching](doc/source/simulation/figures/launch_and_solve.png)

*Left: one reflection at three moments. Its point slides along the wall, and is computed rather than searched. Right: rays are launched every 10 ms to find new paths; every known path is solved every 1 ms.*

## What it does

- **It follows paths through time.** Launching rays at every millisecond would be too slow, and paths would flicker as rays happen to hit or miss. Here rays only discover paths; from then on each one is computed exactly at every step. → [How it works](doc/source/simulation/how_it_works.md)
- **It diffracts correctly.** At a metal corner the field agrees with theory within -42 dB, against -19.5 dB in upstream 2.2.1. Behind the edges of a tree trunk upstream finds no path at all. → [What this build changes](weber/PATCHES.md)
- **It lets you choose antennas later.** Paths are traced between ideal antennas, and any panel, polarisation, orientation and frequency grid is put on afterwards. → [Export](doc/source/simulation/export.md)
- **It checks itself.** A job is checked before it starts, a run goes on by itself after a crash, and samples of a finished run are solved again and compared with what was stored. A command called the doctor says at any time, in one word, whether all is well. → [On a server](doc/source/simulation/server.md)
- **It reaches users where they are:** in the street, on a floor of a building, in a car. Walls, windows, tree crowns, glass shelters and moving bodies stand in the way, with a source for every material value. → [Propagation](doc/source/simulation/propagation.md)

The release comes with [a full example](doc/source/simulation/moving.md#a-full-example-the-campus): a campus with trees, and with people, bicycles and cars on the move. The manual also shows how to set up [a place of your own](doc/source/simulation/site.md).

## Install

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

Runs can be looked at in the [RT viewer](https://github.com/Weber-PKU/rt_viewer).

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

License: Apache-2.0, as upstream.
