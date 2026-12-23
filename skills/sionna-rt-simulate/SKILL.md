---
name: sionna-rt-simulate
description: Use for making, checking, running, supervising, or reading a radio channel simulation with sionna.rt.sim, for users at fixed places or moving scenes, on this computer or a server. Excludes installation (see sionna-rt-install) and work on the ray tracer itself.
metadata:
  author: "sionna-rt-weber"
  tags: [sionna-rt, ray-tracing, wireless, simulation, gpu]
---

# Simulate radio channels with sionna.rt.sim

A *job* is a JSON file that says what to simulate. Running it gives a *run*, a folder with every propagation path. Packed with its job and a reader, a run becomes a *project*, which opens on any computer. One command, the *doctor*, says at every stage whether all is well.

`scripts/sim` below is the wrapper in this repository; `python -m sionna.rt.sim` is the same. Every command explains itself with `--help`.

## You were given a page called "Supervise this simulation"

Follow it, and nothing else here. It is complete.

## 1. Know what is wanted

Ask what you cannot find out, in one go: which place (a scene of Sionna, or a site folder, the one with `.rtsite`), users at fixed points or moving, which stations, how long, and what the result is for. Take every other setting from the defaults. They were measured, and `doc/source/simulation/parameters.md` gives the reasons.

## 2. Write the job

Run these in the site folder. A scene of Sionna needs none.

```bash
scripts/sim options                                             # what the site has: stations, files of users, worlds
scripts/sim new still NAME --users channels/SITE/links_v2.json  # or: new moving NAME --world WORLD --window 0 1000
scripts/sim fields pass1                                        # what the fields of a job mean
scripts/sim check JOB.json
```

`new` writes to `jobs/static/` or `jobs/track/` and prints the time and the disk it will take. `--set field=value` changes a field. `check` names every mistake: correct those, and tell the person about the lines that begin with *careful*. If the job takes more than a few minutes, wait until the person agrees.

Users inside buildings need `"buildings": {}` in the job, and users in cars the third pass with `vehicle_film_glass`; `assets.md` shows both, and `check` says what is missing.

Try a new job in small first: one instant with `Simulation("JOB.json").instant(0)` in Python, or a window of 100 ms.

## 3. Run it

- **On a server, or for more than a few minutes:** `scripts/sim brief JOB.json --server NAME --gpu N` prints a page with every command, from the copy to the report. Follow that page. On the computer with the card itself, use `--here`.
- **A small job, here:** `scripts/sim start JOB.json --gpu N` asks the doctor, and then runs, checks and packs in the background. `scripts/sim status` tells how far it is.
- **Under way:** `scripts/sim pause`, `resume` and `stop` take the folder of the project. Use them only for your own job, and only if the person wants it.

## 4. Act on the doctor's word

`scripts/sim doctor PATH` takes a job, a run or a project. The first word is the verdict, and after `->` stands what to do. `--json` gives the same to a program.

| Word | What you do |
|---|---|
| READY | start |
| RUNNING | wait as long as it says, and write to nobody |
| SOUND | use the result, and report |
| ATTENTION | do what it says, once; tell the person if the same point comes three times |
| FAILED | do what it says, mostly: `scripts/sim resume PROJECT`, which goes on where it was; after the third time stop and report |

## 5. Read the result

```python
from sionna.rt.sim import Run

run = Run.open("PROJECT/runs/SITE/NAME")
run.links                                    # who is connected to which station
run.paths(link=0)                            # one row per path; a moving run also takes t_ms=
run.channel(link=0)                          # [frequency, user port, station port]
run.figures(0)["path_gain_db"]
```

Other antennas and frequencies need no new run (`doc/source/simulation/still.md`). Files for other programs and training data: `scripts/sim export` (`export.md`). Two runs are compared with `scripts/sim compare`, never file by file, since launches are random.

## Rules

- Other people use the same computers. Never stop, slow down or remove anything that is not your job.
- Never delete a run or a project, and never write into a run by hand.
- Do not change a job, a scene or the engine to make a warning go away. Say what is odd, with the numbers.
- A run whose check failed is not a result. Report it.
- Copy numbers from the files and the doctor. Do not estimate them.

## More

`doc/source/simulation/index.md` is the manual: `still.md` and `moving.md` are tutorials, `site.md` makes a place of your own, `propagation.md` treats walls, glass, trees and bodies, `assets.md` buildings and cars, `server.md` long runs, `lessons.md` the evidence.
