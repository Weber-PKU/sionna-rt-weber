# On a server, with nobody watching

Long runs belong on a machine with a good GPU. Two scripts bring the engine and your site there and fetch the result. In between, `sim start` runs a job from check to finished project, and the doctor says at any time whether all is well. The scripts need `ssh` access to a Linux server with an NVIDIA GPU. On Windows run them in Git Bash.

`sim start` and the commands for a run under way also work on your own computer, with Linux or Windows. Then leave out the copying and everything about `ssh`.

`<repo>` is your copy of this repository, `<host>` the server as ssh knows it. Every command starts in the [site folder](site.md) (`cd my_site`), except where it says *on the server*.

## Once: prepare the server

```bash
ssh <host>
python3.12 -m venv ~/venvs/sionna_weber3
~/venvs/sionna_weber3/bin/pip install mitsuba==3.9.1 drjit==1.5.0 torch pyyaml scipy matplotlib ipywidgets pythreejs importlib_resources sionna-rt==2.2.1
```

The scripts use the engine you copy there, not the installed `sionna-rt`. A Python in another place is given with `PY=<path>`. The driver must be 570 or newer.

## 1. Copy the engine and the site

```bash
bash <repo>/scripts/sync_server.sh <host>
```

This copies what is committed in both repositories: the engine to `~/sionna-rt-weber/`, the site to `~/<name in .rtsite>/`, and the radio meshes of the current scene. Repeat it after you changed something. While a run is at work there it copies only the site if the engine is the same, and refuses if it is another one: wait, or keep the new engine in a folder of its own with `REMOTE=<folder>` before the command.

## 2. Start a job

First copy the job file, and ask the *doctor* whether it can start there:

```bash
scp jobs/static/my_run.json <host>:<site name>/jobs/static/
ssh <host> "cd ~/<site name> && ~/sionna-rt-weber/scripts/sim doctor jobs/static/my_run.json --gpu 0"
```

`scripts/sim` stands for `python -m sionna.rt.sim` with the right Python. The doctor looks at the job, the packages, the graphics card and the disk, and at the folder of the project. If it says READY, start:

```bash
ssh <host> "cd ~/<site name> && ~/sionna-rt-weber/scripts/sim start jobs/static/my_run.json --gpu 0"
```

The command asks the doctor once more and returns as soon as the job is under way, which then goes on without you. If the doctor objects, nothing is started, and the answer says why. In the background a *pipeline* runs the job, checks the run, packs it into a [project](project.md) in `~/rt_projects` (`--projects` names another folder) and lets the doctor judge the result. If a run breaks, it is started again and goes on where it was, up to six times.

## 3. Ask the doctor how it is

```bash
ssh <host> "~/sionna-rt-weber/scripts/sim doctor ~/rt_projects/my_run"
```

```text
RUNNING  project demo: 64% done, 1 h 36 min used, about 44 min left
  ok    process   1865618 writes it
  ok    sign      the last sign of life is 4 s old
  ok    speed     2 h 20 min in all; 2 h 11 min were expected
  ok    disk      110.0 GB free; about 5.9 GB are still to come
Next: Wait, and ask again in 10 minutes.
```

The first word is the verdict:

| Verdict | Meaning | Exit code |
|---|---|---|
| READY | a job that can start here now | 0 |
| RUNNING | under way, and as it should be | 0 |
| SOUND | finished, complete, and every check passed | 0 |
| ATTENTION | it goes on, or could, but someone should look | 2 |
| FAILED | it stopped, it is broken, or a check failed | 1 |

Whatever is not in order comes next, each point with what to do about it. The doctor itself changes nothing, so you can ask at any time. It takes a job file, a project or a run folder, on the server or here. Of a finished run it also lists every link: how much of the time it has paths and line of sight, and its path gain. `--json` gives all of this to a program, and `--try` runs the tests against exact solutions before a first job (20 s).

A run that was killed, or cut off by a restart of the computer, is FAILED. `sim resume` goes on where it was.

## Several cards

`--gpu 0,1` lets one run work on two cards, or on more. The result is the same, bit for bit, so choose by what is free. A moving run shares its launches and its instants among them. A still run gives each card one station after the other, so more cards than stations are of no use. A run that was paused or stopped may go on with other cards, and with more or fewer: `sim resume <project> --gpu 1`.

If one of the cards runs out of memory or fails, the whole run ends, and the message names the card. The pipeline then starts it again from the last checkpoint, as after any other break.

## Pause, stop and go on

These commands take the folder of the project and are given on the computer that runs it:

| Command | What it does |
|---|---|
| `sim pause <project>` | The run saves its state after the step at hand, ends, and frees the card. |
| `sim resume <project>` | It goes on from the last checkpoint. `--gpu 1` moves it to another card, `--gpu 0,1` to two. A pause that has not come yet is called off. |
| `sim stop <project>` | It ends now. The work since the last checkpoint is lost, at most about five minutes of it (`checkpoint_s`). |
| `sim status` | One line for every project in `~/rt_projects`: how far it is, on which card, and what it warns of. |
| `sim cards` | Free memory and load of every card, and which of your runs are on it. |

`stop` ends only the processes of this project. It finds them by the lock they hold on its folder, so it never takes another program for them.

A pipeline writes three files into the project. `STATUS` holds one line: `RUNNING`, `RETRYING`, `CHECKING`, `PACKING`, `JUDGING`, `PAUSED`, `STOPPED`, `FAILED`, or `DONE` with the doctor's word. `DOCTOR.md` is its report at the end, and `pipeline.log` has everything.

## 4. Fetch the result

```bash
bash <repo>/scripts/fetch_project.sh <host> rt_projects/my_run
```

The project goes to `../rt_projects/my_run/` beside the site folder (`RT_PROJECTS` names another place). There the doctor looks at it once more and compares every file with its checksum.

## Let an AI agent supervise it

An agent with a shell can do all of this for you. `brief` prints the page it needs, filled in for one job:

```bash
bash <repo>/scripts/sim brief jobs/static/my_run.json --server <host> --gpu 0
```

Give the page to the agent as its task. It holds every command from the first copy to the last look at the fetched project, says what to do on each word of the doctor, and ends with a report to you. It also sets limits: the agent changes neither the job nor the engine, deletes nothing, and leaves the programs of other people alone. Read it first; it is one page.

An agent that is to write the job as well finds the way in [`skills/sionna-rt-simulate`](https://github.com/Weber-PKU/sionna-rt-weber/blob/weber/main/skills/sionna-rt-simulate/SKILL.md).
