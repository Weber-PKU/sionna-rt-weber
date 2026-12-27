# Reference

The text of this page comes from the code. Everything in the first part is imported from one place:

```python
from sionna.rt.sim import Job, Run, Simulation
```

## Simulate

<!-- generated: api Simulation estimate risks run instant -->
### Simulation

`from sionna.rt.sim import Simulation`

```text
Simulation(job: Job | dict | str | Path)

What a job will do and take, trying it at one instant, and running it.
```

```text
Simulation.estimate(cards: int = 1) -> dict

Hours and disk on so many graphics cards, and which steps take them.
```

```text
Simulation.risks() -> list[str]

Settings that run but give a result to be careful with, a sentence each.
```

```text
Simulation.run(folder, cards: list[int] | None = None) -> Run

Run the job into `folder` and open the result.

A run of the same job that was stopped there goes on where it was; a finished one is opened at once, so a script
that runs and then analyses can be started again. A folder with a run of another job is refused. The run takes
the time that estimate() says; summary.log in the folder tells how far it is.

cards: graphics cards by the numbers of nvidia-smi, for example [0, 1]; the result does not depend on them. Left out,
it is the one that this process uses.
```

```text
Simulation.instant(t_ms: float = 0, links: list | None = None, rays: int = 64000000) -> Run

One instant of the job as a still run, in a few seconds; the scene stays loaded for the next call.

links: [[station, user], ...], by default all of them. The run lies in a temporary folder: use it before this
Simulation is gone. run.info["missing_share"] tells what share of a link's power one launch misses, at worst.
```
<!-- end -->

<!-- generated: api Job new_still new_moving load save mistakes risks stations links estimate fitted trace guard system -->
### Job

`from sionna.rt.sim import Job`

```text
Job(given: dict, root: Path | str | None = None)

A job file. `fields` holds it as written.
```

```text
Job.new_still(name: str, users: str | list, scene: dict, root=None, **more) -> Job

A still scene with the production settings. users: a users file of the site, or points [[x, y, z], ...].
```

```text
Job.new_moving(name: str, world: str | dict, start_ms: int, stop_ms: int, scene: dict, root=None, **more) -> Job

A moving scene with the production settings. world: the id of a world of the site, or a whole "world" object.
```

```text
Job.load(path, root=None) -> Job

Read a job file; JobError names what is wrong with it.
```

```text
Job.save(path=None, overwrite: bool = False) -> Path

Check the job and write it to `path`, by default to its place in the site. A file that is there already is an error, even
if another process made it this very moment; overwrite=True replaces it.
```

```text
Job.mistakes(files: bool = True) -> list[str]

Everything that is wrong with the job; an empty list: it can run. files=False looks at the job alone, not at this
engine and the files of the site.
```

```text
Job.risks() -> list[str]

Settings that will run but give a result to be careful with.
```

```text
Job.stations() -> list[dict]

The stations that transmit: [{name, position, orientation, azimuth_deg, downtilt_deg}], orientation in rad. One with sectors stands here as
one station for each of them, <name>-1 and so on, with its name as `site` and the number as `sector`.
```

```text
Job.links() -> list[dict]

The links of a still scene, one per station and user, by increasing id: {id, station, ue, position, ue_orientation,
d2d_m, d3d_m} and what the users file says of them (class, road, los, ...). A user in a building that the job opens also
has its building, floor and walls (the kind).
```

```text
Job.estimate(cards: int = 1) -> dict

Hours and disk the job will take on so many graphics cards (estimate.py).
```

```text
Job.fitted() -> Job

The job with the times that must be multiples of discovery_ms moved up to the next one that is, and, where the run does not
begin at 0, to one that its start is a multiple of.
```

```text
Job.trace(number: int) -> TraceConfig | None

The launch settings of a pass (1, 2 or 3), None if the job does not make it.
```

```text
Job.guard() -> GuardConfig

The settings that catch a launch with too few paths.
```

```text
Job.system() -> dict

Carrier, frequency grid and antennas: {carrier_hz, num_prb, scs_hz, rbg_size, panel, ue}.
```
<!-- end -->

## Read a run

<!-- generated: api Run open link paths channel figures curves users names antennas complete -->
### Run

`from sionna.rt.sim import Run`

```text
Run(folder, info: dict)

What every run offers. Open one with Run.open(folder).
```

```text
Run.open(folder) -> Run

The run in `folder`.
```

```text
Run.link(link: int) -> dict

What the run knows of one link: its station, user, position and the like, as in `links`.
```

```text
Run.paths(link: int, t_ms=None, passes: tuple | None = None) -> Paths

Every path of a link at the time t_ms (by default the first stored).

passes: by default 1 and 3, whose coefficients are between V and H ports at both ends. The diffuse pass (2) was traced
for the station's own polarisation and orientation; ask for it alone, or with the others if both agree. A
moving run keeps only its strongest diffuse paths, every preview_ms, without Doppler shift; the nearest are returned.
```

```text
Run.channel(link: int, t_ms=None, *, bs: ArraySpec | Antenna | dict | None = None, ue: ArraySpec | Antenna | dict | None = None, freq='rbg', bs_orientation=None, ue_orientation=None, passes: tuple | None = None, tau_ref: str = 'absolute', device: str = 'numpy') -> np.ndarray

The channel [frequency, user port, station port] of a link at t_ms, or [time, ...] for a list of times.

bs, ue            antennas: an ArraySpec, the fields that differ from the run's, such as {"num_rows": 2, "num_cols": 2}, or
                  elements: an Antenna, or a dictionary {"elements": [...], "unit": "m"} (antenna.py, presets.py)
freq              frequencies in Hz from the carrier, or "rbg" or "prb" for the centres of the run's own grid
bs_orientation, ue_orientation   yaw, pitch, roll in rad instead of the station's and the user's own; or orientation_deg in bs, ue
passes            the passes that make the channel, by default all. The stored diffuse paths (2; in a moving run the
                  strongest) hold only for the polarisation and orientation the station was traced with; for others
                  leave them out with passes=(1, 3)
tau_ref           "absolute" keeps the delay of every path, "los" counts from the straight distance
device            "numpy", or "cpu" or "cuda" for torch
```

```text
Run.figures(link: int, t_ms=None, passes: tuple | None = None) -> dict

Path gain, delay and angle spreads, K factor and numbers of paths of a link, for isotropic antennas
(metrics.propagation_metrics); passes as in paths().
```

```text
Run.curves() -> dict

Curves over time of every link [link, step], as curves.py describes them. The check of a moving run writes them.
```

```text
Run.users(t_ms, station: str | None = None) -> Users

Where the users are at t_ms. In a still scene a link may give its user another antenna orientation than the
user's other links do; name the station then.
```

```text
Run.names(objects) -> np.ndarray

Names of the objects with the given ids ("" for -1). They mean the same in every run of a scene; ids do not.
```

```text
Run.antennas() -> tuple[ArraySpec, ArraySpec]

The station's panel and the user's antenna the run was made for.
```

```text
Run.complete

The run came to its end.
```
<!-- end -->

<!-- generated: api Paths power keep join -->
### Paths

`from sionna.rt.sim import Paths`

```text
Paths

The paths of one link at one time, one row per path.
```

```text
Paths.power() -> np.ndarray

[P] power summed over the ports of both ends.
```

```text
Paths.keep(which) -> Paths

The paths chosen by a mask or an index array.
```

```text
Paths.join(parts: list[Paths]) -> Paths

The paths of several passes in one table. A column that one of them lacks is left out.
```
<!-- end -->

<!-- generated: api ArraySpec element to_dict from_dict -->
### ArraySpec

`from sionna.rt.sim import ArraySpec`

```text
ArraySpec

ArraySpec(num_rows: 'int' = 1, num_cols: 'int' = 1, vertical_spacing: 'float' = 0.5, horizontal_spacing: 'float' = 0.5, pattern: 'str' = 'iso', polarization: 'str' = 'V')
```

```text
ArraySpec.element() -> ArraySpec

The single element (all slants) of this array.
```

```text
ArraySpec.to_dict() -> dict

The settings as a dictionary, as job and run files hold them.
```

```text
ArraySpec.from_dict(d: dict) -> ArraySpec

The antenna that to_dict() described.
```
<!-- end -->

## What follows a run

<!-- generated: api check_run -->
### check_run

`from sionna.rt.sim import check_run`

```text
check_run(folder, gpu: bool = True, samples: int = 16, diffuse_samples: int = 4, out=None) -> dict

Check a run and write the result (into out, by default <run>/check). gpu=False leaves out the checks that solve paths
again; samples and diffuse_samples say at how many links and times, and at how many previews, they do.
```
<!-- end -->

<!-- generated: api compare_runs -->
### compare_runs

`from sionna.rt.sim import compare_runs`

```text
compare_runs(run_a, run_b, links=None, times=None, passes=(1, 3), channel: bool = True, samples: int = 8, device: str = 'numpy', unfinished: bool = False) -> RunDifference

Compare two runs (Run objects or folders) of the same stations and users.

links, times   link ids of run_a and times in ms (by default all links, and `samples` times spread over the run)
passes         the passes to compare; the diffuse one (2) is compared alone
channel        compare the channel too, of the same passes for the run's own antennas
unfinished     take runs that did not come to their end, as far as both go; they are refused otherwise
```
<!-- end -->

<!-- generated: api export_run -->
### export_run

`from sionna.rt.sim import export_run`

```text
export_run(folder, request: dict, out) -> dict

Export a run into the folder `out`, or go on with an export that was interrupted there. Returns the record
(export.json). ExportError: the request cannot be carried out; Busy: another process is writing `out`.
```
<!-- end -->

<!-- generated: api pack_project -->
### pack_project

`from sionna.rt.sim import pack_project`

```text
pack_project(project, job=None, run=None) -> dict

Make `project` a standard project, or renew what packing writes. Returns its record (PROVENANCE.json).

job   the job file that made the run; by default the one that the run keeps, or the project's own job.json
run   a finished run to copy in first; by default the project already holds it at runs/<site>/<name>/

A project holds one run for good: another run, or a job that did not make this one, is refused before anything is touched.
All that is new is prepared in <project>/.packing and checked there. Only then it takes the place of what was there before.
```
<!-- end -->

## Watch a run

What `doctor` and `brief` do on the [command line](command_line.md). [On a server](server.md) shows how to use them.

<!-- generated: api supervise.judge -->
### judge

`from sionna.rt.sim.supervise import judge`

```text
judge(path, gpu=0, projects='~/rt_projects', trying: bool = False) -> Report

The report on `path`: a job file, a project, or the folder of a run.

gpu        the card on which a job is to run, as nvidia-smi counts, or a list of them
projects   the folder in which the project of a job will be made
trying     also run the physics tests of this installation (a job only)
```
<!-- end -->

The report has `verdict`, `points`, `next`, `progress` and `links`; `text()` prints it, and `to_dict()` is what `--json` gives.

## Steer a run

The same as `sim start`, `pause`, `resume`, `stop`, `status` and `cards`. The first four answer with `{ok, did, project, says, code, doctor}`: whether it was done, and in a sentence what happened or why not. The work itself is done by other processes, so a script that starts a run may end.

<!-- generated: api steer.start -->
### start

`from sionna.rt.sim.steer import start`

```text
start(job, cards=(0,), projects='~/rt_projects', tries: int = 6, anyway: bool = False) -> dict

Start a job file with nobody watching: run, check, pack, judge. The project is made at <projects>/<name of the job>/; if it holds
a part of this very job already, that goes on. The doctor is asked first, and nothing is written if it objects.

cards    graphics cards by the numbers of nvidia-smi
tries    how often the run is started again in all if it breaks
anyway   start although the doctor says ATTENTION and advises to wait; what it calls FAILED never starts
```
<!-- end -->

<!-- generated: api steer.pause -->
### pause

`from sionna.rt.sim.steer import pause`

```text
pause(project) -> dict

Ask a run to save its state after the step at hand and to free the card. status() says when it has.
```
<!-- end -->

<!-- generated: api steer.resume -->
### resume

`from sionna.rt.sim.steer import resume`

```text
resume(project, cards=None, anyway: bool = False) -> dict

Go on with a project that was paused, stopped or cut off, from its last checkpoint. cards: other ones than before. A pause that
was asked for and has not come yet is called off.
```
<!-- end -->

<!-- generated: api steer.stop -->
### stop

`from sionna.rt.sim.steer import stop`

```text
stop(project) -> dict

End the processes of a project or a bare run now. What the last checkpoint holds stays, and resume() goes on from there.
```
<!-- end -->

<!-- generated: api steer.status -->
### status

`from sionna.rt.sim.steer import status`

```text
status(folder='~/rt_projects') -> list[dict]

One record per project or run: of `folder` itself if it is one, else of every one in it.

name, folder, kind ("project" or "run")
state       starting, running, pausing, retrying, checking, packing, judging; paused, stopped, failed; done; or unreadable
can         what may be done now: "pause", "resume", "stop"
verdict     the doctor's word; None of a finished project that was not judged here
headline, points, next, progress       as in `sim doctor --json`; progress also of a finished run
cards       the graphics cards it was given, None if nobody said which
bytes       what the run keeps so far
warnings    of the run
summary     the last lines of its summary.log
started     when its pipeline was started last
```
<!-- end -->

<!-- generated: api steer.cards -->
### cards

`from sionna.rt.sim.steer import cards`

```text
cards(projects='~/rt_projects') -> list[dict]

Every card as nvidia-smi knows it: index, uuid, name, driver, total and free (bytes), busy (share of the time it works), programs
([{pid, bytes}]); and `runs`, the projects in this folder that are at work on it ([{name, folder, state}]).
```
<!-- end -->

<!-- generated: api supervise.brief -->
### brief

`from sionna.rt.sim.supervise import brief`

```text
brief(job_file, server: str | None = None, gpu=0, projects: str = '~/rt_projects', here: bool = False, remote: str = '') -> str

The page for an AI agent that is to see the job in `job_file` through, in Markdown.

server     the computer that runs it, as ssh knows it; or here=True: this one
gpu        the card, as nvidia-smi counts, or a list of them
projects   the folder for the project, on the computer that runs it
remote     the folder on the server that holds the engine and the site, if it is not the home (REMOTE of scripts/sync_server.sh)
```
<!-- end -->

## Underneath

Functions for those who build on the engine. Launching rays, solving paths, worlds and materials are described in the packages `sionna.rt.sim.engine`, `sionna.rt.sim.world` and `sionna.rt.sim.propagation`.

<!-- generated: api metrics.propagation_metrics -->
### propagation_metrics

`from sionna.rt.sim.data.metrics import propagation_metrics`

```text
propagation_metrics(raw: RawPaths) -> dict

The figures of every user, arrays [n], from the paths of one trace. A figure that has no value is NaN: gain, spreads
and shares of a user without paths, the K factor without a direct path or with nothing else.
```
<!-- end -->

<!-- generated: api metrics.layer_gain -->
### layer_gain

`from sionna.rt.sim.data.metrics import layer_gain`

```text
layer_gain(H: np.ndarray) -> np.ndarray

Gain [...] of one layer sent over every station port and received along the user's strongest direction, per
frequency, averaged over frequency: the largest eigenvalue of H H^h for H [..., F, user port, station port].
```
<!-- end -->

<!-- generated: api compare.compare_paths -->
### compare_paths

`from sionna.rt.sim.data.compare import compare_paths`

```text
compare_paths(a: Paths, b: Paths, by_chain: bool = False) -> PathDifference

How far two path tables of one link at one time agree; by_chain as in match_paths().
```
<!-- end -->

<!-- generated: api compare.same_as_repeat -->
### same_as_repeat

`from sionna.rt.sim.data.compare import same_as_repeat`

```text
same_as_repeat(new: RunDifference, repeat: RunDifference) -> list[str]

What makes `new` (the old run against one by new code) differ by more than `repeat` (the old run against another by
old code) does; an empty list means the new code gives the same result. Medians and 95 % points are compared; the worst
case of a few links is chance.
```
<!-- end -->

<!-- generated: api export.try_export -->
### try_export

`from sionna.rt.sim.data.export import try_export`

```text
try_export(folder, request: dict, out) -> dict

What a whole export would take, from a small piece of it; written to out/test.json and returned:
    load_s        starting: libraries, scene, kernels
    link_tick_s   {station: seconds per link and time}
    decode_s      seconds per link and block of the store
    path_bytes    size of the path tables per link and time, None without tables
    sample        {link, tick, db}: one channel to look at
The piece is one batch of times in the middle, for two stations and two of their links (with a diffuse pass that is
solved again: all links, which share its cost). It is computed twice, and the second time counts.
```
<!-- end -->

<!-- generated: api project.project_problems -->
### project_problems

`from sionna.rt.sim.data.project import project_problems`

```text
project_problems(project, quick: bool = False) -> list[str]

What is wrong with a project: files of the layout, the manifest, the records of the run, every file against the size and
SHA-256 written when it was packed (quick: sizes only), and the exports. Nothing in the project is run, its reader included.
```
<!-- end -->

<!-- generated: api synth.synthesize -->
### synthesize

`from sionna.rt.sim.data.synth import synthesize`

```text
synthesize(raw: RawPaths, bs_array, bs_orientation, ue_array, freqs_bb, times=(0.0,), ue_orientations=None, tau_ref=None, velocities=None, device: str = 'cuda')

synthesize_rows() for every user of a RawPaths: H [n, time, frequency, port].

ue_orientations   [n, 3]; by default those stored in raw.meta["rx_orientations"]
velocities        [n, 3] m/s, instead of those the paths were traced with. Only the user's own share of the Doppler shift
                  is replaced, v . k_r / lambda; that of moving bodies stays
```
<!-- end -->

<!-- generated: api synth.synthesize_rows -->
### synthesize_rows

`from sionna.rt.sim.data.synth import synthesize_rows`

```text
synthesize_rows(link, a, tau, fd, k_t, k_r, n: int, *, frequency_hz: float, traced_tx: ArraySpec, traced_tx_orientation, traced_rx: ArraySpec, bs_array, bs_orientation, ue_array, ue_orientations, freqs_bb, times=(0.0,), tau_ref=None, device: str = 'cuda', diffuse: bool = False)

Channels H [n, time, frequency, port] (complex64) of n links from paths given one per row.

link              [V] link of each path, 0 to n - 1, in ascending order
a, tau, fd        [V, R, T] coefficients of the traced ports, [V] delays in s, [V] Doppler shifts in Hz
k_t, k_r          [V, 3] departure directions, and directions from the user towards the incoming wave
traced_tx, traced_tx_orientation, traced_rx    the ports of the trace; the user's were upright
bs_array, bs_orientation, ue_array, ue_orientations [n, 3]    the real antennas, each an ArraySpec or an Antenna
freqs_bb          frequencies in Hz relative to the carrier; times: s, for the Doppler shifts
tau_ref           [n] reference delay of each link in s (0 by default)
device            "numpy" returns an array, "cpu" or "cuda" a torch tensor
diffuse           the paths are diffuse: they hold for the station's traced polarisation only
Ports: the user's first, then the station's; within each, slant and then element, as in Sionna.
```
<!-- end -->
