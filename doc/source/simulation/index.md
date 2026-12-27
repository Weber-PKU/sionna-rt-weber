# Simulation

`sionna.rt.sim` turns a 3D scene into radio channels: for users who stand still, and for people, cyclists and cars that move. You describe what you want in a job, run it on one GPU or several, and get a folder with every propagation path. Antennas, frequencies and time steps are chosen afterwards, without tracing again.

```python
from sionna.rt.sim import Simulation

run = Simulation("my_job.json").run("my_run")
H = run.channel(link=0)                 # [frequency, user port, station port]

# another panel, the same paths
H = run.channel(link=0, bs={"num_rows": 8, "num_cols": 8})
```

## Where to start

| You want | Read |
|---|---|
| a first result in five minutes | [Start](start.md) |
| channels of users at fixed places | [A still scene](still.md) |
| channels that change as things move | [A moving scene](moving.md) |
| to do all this on screen instead | the [RT viewer](https://github.com/Weber-PKU/rt_viewer) |
| to understand what it does, and what to trust | [How it works](how_it_works.md) |

## When you know your way

| Question | Page |
|---|---|
| Which settings, and which are risky? | [Parameters](parameters.md) |
| How do walls, glass, trees and bodies act on a path? | [Propagation](propagation.md) |
| What are walls, ground, glass and trees made of at 2.6 to 28 GHz, and how is it known? | [Materials by band](materials.md) |
| How do I put users into buildings and cars, or add a car of my own? | [Assets](assets.md) |
| How do I simulate a place of my own? | [A site](site.md) |
| How do I run it on a server with nobody watching? | [Server](server.md) |
| How do I hand it to an AI agent? | [Server](server.md#let-an-ai-agent-supervise-it) |
| What can a job file hold? | [Job file](job_file.md) |
| What is in a run, a project, an export? | [Run](run_format.md), [Project](project.md), [Export](export.md) |
| Which antennas can I put on, at stations and users? | [Antennas](antennas.md) |
| Which commands and functions are there? | [Command line](command_line.md), [Reference](reference.md) |
| What did we learn the hard way? | [Lessons](lessons.md) |
| How is it built, and how do I build on it? | [For developers](developing.md) |

Runs, projects and exports can be looked at in the [RT viewer](https://github.com/Weber-PKU/rt_viewer).

## Is my installation right?

Thirteen tests compare the ray tracer with exact solutions: diffraction at corners, scattering at a cylinder, transmission through panes, and our channels against Sionna's own. They take about 15 s on a GPU. Run them once on every new computer, card or driver.

```bash
python -m pytest test/sim/physics
```

```{toctree}
:hidden:
:maxdepth: 1

start
still
moving
how_it_works
parameters
propagation
materials
assets
site
server
job_file
run_format
project
antennas
export
command_line
reference
lessons
developing
```
