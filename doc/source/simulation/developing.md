# For developers: how the parts fit together

This page is for whoever changes the engine or builds on it, as the [RT viewer](https://github.com/Weber-PKU/rt_viewer) does. It says what each part does, where a rule has its one place, and what the engine promises to other programs.

## Six parts

A job goes in at the top, stored paths come out at the bottom, and each part knows only what it needs.

| Part of `sionna.rt.sim` | Does | Needs a GPU |
|---|---|---|
| `api.py`, `cli.py` | the two ways in: `Simulation` in Python, `python -m sionna.rt.sim` in a shell | – |
| `data/` | the job, the files of a run, the reader, channels from paths, exports, checks, projects | no |
| `world/` | the scene, and who moves in it: people, cyclists, cars, users | to load a scene |
| `propagation/` | materials, and what weakens a path on its way: leaves, bodies, glass | to load a scene |
| `engine/` | launches rays, solves known chains at every instant, runs the job | yes |
| `supervise/` | the doctor, who judges a job, a run or a project in one word, and the page for an AI agent | no |
| `steer/` | start, pause, resume and stop a run in the background, and the state of all of them | no |

The ray tracing itself is in `sionna/rt/path_solvers`. [What this build changes](../../../weber/PATCHES.md) there is a list of its own.

Three rules keep the parts apart:

- **`data/` works as a folder of its own.** It imports nothing from the other parts, needs only NumPy to be read, and loads torch and Mitsuba inside the functions that use them. That is why a project can carry a copy as `rtlib/`.
- **Settings are read through `Job` only.** `job["pass1.max_depth"]` gives any field, with its default where the file leaves it out. Defaults, limits and advice stand in one table, `data/fields.py`; the check, the pages of this manual and the viewer read it too.
- **There is one version of every format.** `data/formats.py` names them. A run of another version is refused with a sentence, not guessed at.

## Adding something that weakens paths

Leaves are a *path modifier*: an object that looks at the corners of every path and returns a factor. Rain, scaffolding or a hedge could be another.

```python
class MyModifier:
    name = "hedge"

    def describe(self) -> dict:
        """What run.json records under "modifiers"."""

    def factor(self, points, count, t_ms) -> np.ndarray:
        """The factor [P] on the amplitude of every path, real, from 0 to 1.2.

        points [P, S + 1, 3]: the corners from station to user, in metres;
        of path p the first count[p] + 1 are used."""
```

`make_modifiers(job, scene, world)` in `propagation/__init__.py` decides which ones a job gets. The engine multiplies their factors and applies them once, in every pass and at every instant. The loss of outer walls is a modifier too, `propagation/walls.py`. It comes with something that no other has: the building of a user must be out of the scene while that user's rays are launched and chains solved. `Stage.rooms(positions)` sorts the users by building, and `Stage.open_house(k)` lifts building k out and puts the one before back. Whoever launches or solves goes through the rooms one by one. The buildings that hold users become objects of their own when the stage is made (`world/houses.py`, `split_scene`), and nothing else in the scene changes.

Whatever a modifier needs is copied into the run folder, under `propagation/`, and `modifiers_of_run(folder, scene)` makes it again from there, so that a check or an export years later weakens the paths as the run did.

## What a running simulation tells others

A program that watches a run needs three files in its folder:

- **`progress.json`** is replaced after a step, at most every five seconds, and never half written. `bytes` is counted at a summary only. `work`, from 0 to 1, is for a progress bar: the share of all steps that is done, each kind weighed by the time it takes. It moves from the first launch on and never falls while the run works. `done_ms` counts solved time, and stays at 0 while the first launches run ahead. It holds `state` (starting, running, pausing, paused, stopped, done, failed), `stage`, `work`, `done_ms` of `total_ms`, `elapsed_s`, `left_s`, `bytes`, `warnings`, `updated`, `sessions` and `cards`.
- **`summary.log`** gets one line at a time, every five minutes unless the job says otherwise (`progress_s`), and one at once when something goes wrong.
- **`PAUSE`** is yours to create. The run saves its state within one instant and ends with exit code 75. The same command goes on from there.

A folder holds one run. While a process writes, it holds the lock `run.lock`; a second one gets exit code 3. `holder()` in `data/exportlock.py` tells who holds a lock without taking it, so it may be asked at any time (on macOS it takes a free lock for a moment, which writers wait out). A finished run of the same job is left as it is, and a run of another job is refused.

Whether all this is as it should be is not for every program to work out. `python -m sionna.rt.sim doctor <folder> --json` says it: a `verdict`, `points` with their `state` (ok, look, wrong), what each one `says` and what to `do`, then `next`, `progress` and `links`. It only reads, and may be asked at any time.

## Steering runs from another program

`sim start`, `pause`, `resume`, `stop`, `status` and `cards` all take `--json`. The same functions are in `sionna.rt.sim.steer`. They load neither Sionna nor Dr.Jit.

The four that change something answer with one object:

```text
{"ok": true, "did": "start", "project": "/home/me/rt_projects/demo", "says": "started on card 0; 8 users, ...", "code": 0, "doctor": {...}}
```

`says` is a sentence for people, also where `ok` is false. `code` is the exit code of the command: 0 done, 1 refused, 3 a run is under way there already. `doctor` is what the doctor said before a start, with `may_start`. A start is refused unless it says READY, or ATTENTION for something that only slows the job down. With `--anyway` a job also starts where the doctor advises to wait for memory on the card, but never on FAILED.

`status --json` gives `{"projects": [...]}` for one project or for a folder of them. It takes a third of a second, so it may be asked every few seconds:

| Key | Meaning |
|---|---|
| `name`, `folder`, `kind` | the project, or a bare run |
| `state` | `starting`, `running`, `pausing`, `retrying`, `checking`, `packing`, `judging` while it works; `paused`, `stopped`, `failed`, `done`; `unreadable` if its files are damaged |
| `can` | which of `pause`, `resume` and `stop` make sense now |
| `verdict`, `headline`, `points`, `next`, `progress` | as the doctor gives them. Of a finished project `verdict` is what it said when it was packed, or null |
| `cards`, `bytes`, `warnings`, `started` | cards in use, size so far, warnings of the run, time of the last start |
| `summary` | the last five lines of `summary.log` |

`cards --json` gives `{"cards": [...]}` with `index`, `name`, `total` and `free` in bytes, `busy` from 0 to 1, `programs`, and under `runs` the projects at work on the card.

A pipeline is a process of its own that holds `pipeline.lock` in the project. Whoever starts it holds `start.lock` from the first file it writes until the pipeline is at work, so two starts cannot mix, and a pipeline that is not at work within 20 s is ended. Every step, the run included, is a child that ends with it. To end one, `stop` opens a handle on the process, looks whether it still holds its lock, and only then uses the handle.

## One run on several cards

The steps of a run take effect one after the other, in an order that the job alone decides. What a step needs from a card are *tasks*: launch from station A at 40 ms, solve all known chains at 27 ms. The result of a task depends on the job and on the chains known at that step, and on nothing else. So tasks can be done anywhere and ahead of their turn, as long as their results are taken in the order of the steps.

`engine/crew.py` does this. With one card the process itself does every task (`Alone`). With several, each card gets a process (`Crew`) that loads the scene, keeps a copy of the chains, and answers tasks over a pipe. The first process keeps the state of the run, takes the results in order, and is the only one that writes. It needs no card and loads no scene: the names and materials of the objects come from the process of the first card (`Stage.about`, `Stage.on_paper`). A checkpoint therefore knows nothing about cards.

| Rule | Why |
|---|---|
| Launches from stations are handed out ahead of time. Solutions, and launches from users, wait until every launch before them is in. | A station's launch needs no known chains. A solution uses all of them, and which users launch depends on what was found. |
| An instant is one task for all stations. | A call of the solver costs as much as the chains of one station, whatever its size (L72). |
| Everything between processes names objects by their stable ids. | Sionna numbers them anew in every process (L53). |
| The chains of a launch are sorted before they are numbered. | Rays end in any order. Where two chains give one path, the lower number is kept. |
| The processes of the cards end with the first one. | A run that was killed must leave the cards free. |

A new kind of step is a generator in `moving.py` or `still.py`. It yields the list of its tasks, gets their results, and then takes effect. Before the first `yield` it must change nothing.

## Trying one instant from another program

`python -m sionna.rt.sim trial --serve` keeps a scene loaded and answers questions about single instants, one JSON object per line in, and out one line per stage and one with the answer:

```text
{"id": 1, "job": {...}, "t_ms": 1200, "rays": 64000000, "links": [["A", 0], ["A", 3]]}
{"id": 1, "stage": "loading the scene"}
{"id": 1, "stage": "tracing from station A (1 of 1)"}
{"id": 1, "ok": true, "seconds": 2.1, "run": "/tmp/.../trial_00001", "missing_share": 0.004, "warnings": []}
```

A line with a `stage` says in words what is done now. The first request also starts Python, loads the scene and compiles, which takes about a minute. The first one after a mechanism was switched compiles again. The line with `ok` is the answer. To give up a request, end the process and start another one.

`run` is a folder with that instant as a still run. `missing_share` is the largest share of a link's power that a second launch from the station still added, after those from the users. In a moving scene a user is named by its number in the world, in a still one by its place among the users that `describe` lists. `rays` is at most 256 million and bounds every pass. A request that cannot be answered gets `"ok": false` and an `error` in plain words. After ten minutes without a request the process ends and frees the card.

## Commands made for programs

`options`, `describe` and `save` speak JSON, so that a page can offer everything a job can hold without knowing a single rule:

- `options` lists what the site has to offer (stations, worlds, files of users, scenes, `buildings` with their boxes and floors, `cars` with size and loss) and, under `fields`, every field with its kind, default, limits, recommended range, and a sentence each on what it does and what goes wrong. `interface` is a number that rises when an answer changes its shape.
- `describe` takes a job and returns its mistakes, its risks, the time and disk it will take, and what it means once resolved: stations, users, number of links, the folder of the meshes, the `buildings` with their walls, `wall_db` with the loss of each kind of wall at the carrier, and who is `indoors`, in a moving scene at the start of its window. `--gpu 0,1` gives the time on two cards.
- `save` checks a job and puts it in its place.

## The realistic view of a scene

A site may hold a second, finely modelled version of its scene for the eye, in `modeling/<site>/<version>/visual/`. Packing a project takes it along. No ray ever meets it.

- `scene.json` lists the files with their sizes and checksums, the direction of the sun, the credit to show, and every tree with its place, scale and crown. `radio: true` marks the trees that also stand in the radio scene. Leaf losses come from another file, `crowns.json` beside the radio meshes, made from the same list of trees.
- `buildings.glb` and `ground.glb`; `trees/<model>_<0|1|2>.glb` for near, middle and far; `agents/<class>.glb` for the bodies, with the origin on the ground, facing +x.
- glTF has y up. `axes.gltf_to_scene` turns it back. For a tree apply its scale, then its yaw, then its position.
- A pedestrian stands upright with arms and legs apart, because the viewer makes it walk. Wheels are nodes named `wheel_*` with their origin at the axle. Materials named `tint_*` may get another colour for every body.

## Tests

| What | How | Time |
|---|---|---|
| Upstream's own tests, and those of our changes to its files | `python -m pytest test/unit` | 5 min on a GPU |
| The simulation, without the slow ones | `python -m pytest test/sim -m "not slow"` | 1 min |
| Everything, with runs that are killed and go on | `python -m pytest test/sim` | 5 min on a GPU |

Launches are not repeatable to the last bit, so two runs are compared by what they found: `python -m sionna.rt.sim compare`. Known chains solved again must agree to rounding.
