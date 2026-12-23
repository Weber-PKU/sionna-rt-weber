# Command line

```bash
python -m sionna.rt.sim <command>
```

Commands that trace no rays also run on a computer without Mitsuba and without a GPU, straight from a copy of this repository:

```bash
python <repository>/src/sionna/rt/sim/cli.py <command>
```

Jobs, scenes and worlds belong to a [site](site.md). Run the commands from inside its folder, or set `RT_SITE_ROOT`. A job on one of Sionna's scenes needs no site.

| Exit code | Meaning |
|---|---|
| 0 | done, or passed |
| 1 | refused, or not passed; the reason is printed |
| 2 | `doctor` only: somebody should look |
| 3 | another process is at work on this folder |
| 75 | a run was paused; the same command goes on |

<!-- generated: commands -->
## new

```text
usage: sim new [-h] [--scene SCENE] [--users USERS] [--points POINTS] [--world WORLD]
               [--window START_MS STOP_MS] [--set FIELD=VALUE] [--out OUT] [--overwrite]
               {still,moving} name

Write a new job file with every production setting. Edit the file, or set fields here:

  sim new still first --scene simple_street_canyon --points '[[-10, 0, 1.5]]' --out first.json \
      --set 'stations=[{"name": "A", "position": [-33, 11, 32], "azimuth_deg": 0, "downtilt_deg": 20}]'
  sim new still square --users channels/x/links.json --set part='[0, 100]'
  sim new moving crowd --world crowd_A --window 0 2000 --set solve_ms=0.5

positional arguments:
  {still,moving}
  name                  names the run and its project

options:
  -h, --help            show this help message and exit
  --scene SCENE         a scene of Sionna or an XML file [the current scene of the site]
  --users USERS         still: file with the users, relative to the site folder
  --points POINTS       still: users placed by hand, as JSON: [[x, y, z], ...]
  --world WORLD         moving: id of a world of the site
  --window START_MS STOP_MS
                        moving: the simulated time [0 1000]
  --set FIELD=VALUE     set any field, for example pass1.max_depth=5; may be repeated
  --out OUT             where to write the file [jobs/static/ or jobs/track/ of the site]
  --overwrite           replace the job file if it is there
```

## fields

```text
usage: sim fields [-h] [--all] [prefix]

Explain the fields of a job file. 

positional arguments:
  prefix      only fields that begin with this, for example pass1 or solve_ms

options:
  -h, --help  show this help message and exit
  --all       show the rarely changed ones too
```

## options

```text
usage: sim options [-h]

What this site offers for a new job, as JSON. 

options:
  -h, --help  show this help message and exit
```

## describe

```text
usage: sim describe [-h] [--fit] [--gpu N[,N]] job

What a job means: mistakes, risks, hours and disk, stations and users, as JSON. 

positional arguments:
  job          job file, or - for stdin

options:
  -h, --help   show this help message and exit
  --fit        first move the spacings that depend on discovery_ms to values that fit it
  --gpu N[,N]  graphics cards that share the work, for the time it takes [0]
```

## save

```text
usage: sim save [-h] [--fit] [--overwrite] job

Check a job and put it in its place in the site. 

positional arguments:
  job          job file, or - for stdin

options:
  -h, --help   show this help message and exit
  --fit        first move the spacings that depend on discovery_ms to values that fit it
  --overwrite  replace the job file if it is there
```

## users

```text
usage: sim users [-h] [--out OUT] [--on {sidewalk,road} [{sidewalk,road} ...]] [--strongest N] [--drop N]
                 [--indoor SHARE] [--seed SEED]

Place users on the streets of a site and write a users file. By default every point of the sidewalks with every station. Needs a GPU.

options:
  -h, --help            show this help message and exit
  --out OUT             file, relative to the site folder [channels/<site>/links_v1.json]
  --on {sidewalk,road} [{sidewalk,road} ...]
                        where users may be [sidewalk]
  --strongest N         instead: N users per station, drawn from those it serves best
  --drop N              instead: N users at random, as 3GPP TR 38.901 drops them, a part of them inside
                        buildings; needs no GPU
  --indoor SHARE        with --drop: the share of users inside buildings [0.8]
  --seed SEED           with --drop: another number gives other users [0]
```

## world

```text
usage: sim world [-h] [--add BODY] [--from WORLD] [--replay] world

Make a world of moving people and cars for a site. It is described in channels/<site>/worlds/<world>.yaml.

positional arguments:
  world         its id, or the path of the YAML file

options:
  -h, --help    show this help message and exit
  --add BODY    write the YAML file first, with this body in it, as JSON; may be repeated. A user on a
                floor: '{"class": "standing", "asset_id": "adult", "carries_ue": true, "building": "hall",
                "floor": 3, "at": [12, 7]}'. A user in a car: '{"class": "car", "asset_id": "suv",
                "carries_ue": true, "at": [3, -40], "heading_deg": 90, "speed_mps": 8}'
  --from WORLD  with everything that this world has
  --replay      also write a page that shows it from above
```

## run

```text
usage: sim run [-h] [--gpu N[,N]] job out

Run a job on the graphics cards of this computer. If the folder holds an unfinished run of the same job, it goes on; a finished one is left as it is, and a run of another job is refused. To pause a run, create a file named PAUSE in its folder.

positional arguments:
  job          job file
  out          run folder

options:
  -h, --help   show this help message and exit
  --gpu N[,N]  graphics cards, as nvidia-smi counts [the first of CUDA_VISIBLE_DEVICES, else the first there
               is]
```

## start

```text
usage: sim start [-h] [--gpu N[,N]] [--projects FOLDER] [--tries N] [--anyway] [--json] job

Start a job with nobody watching: run, check, pack, judge. It asks the doctor, starts the work in the background, and returns at once. The work goes on when you log out. The project is made at FOLDER/<name of the job>/; if it holds a part of this job already, that goes on. Exit code 1: the doctor objects, and nothing was started; 3: it is under way already.

positional arguments:
  job                job file

options:
  -h, --help         show this help message and exit
  --gpu N[,N]        graphics cards, as nvidia-smi counts [0]
  --projects FOLDER  the folder in which the project is made [~/rt_projects]
  --tries N          start the run at most this often if it breaks [6]
  --anyway           start although the doctor says ATTENTION and advises to wait
  --json             the answer as JSON
```

## pause

```text
usage: sim pause [-h] [--json] project

Let a run save its state and free the card. It ends after the step at hand; `sim status` says when. `sim resume` goes on from there, or calls the pause off if it has not come yet.

positional arguments:
  project     project or run folder

options:
  -h, --help  show this help message and exit
  --json      the answer as JSON
```

## resume

```text
usage: sim resume [-h] [--gpu N[,N]] [--anyway] [--json] project

Go on with a project that was paused, stopped or cut off. It asks the doctor and goes on from the last checkpoint, in the background.

positional arguments:
  project      project folder

options:
  -h, --help   show this help message and exit
  --gpu N[,N]  other graphics cards than before
  --anyway     although the doctor says ATTENTION and advises to wait
  --json       the answer as JSON
```

## stop

```text
usage: sim stop [-h] [--json] project

End a run now. Only its own processes are ended. What the last checkpoint holds stays, and `sim resume` goes on from there.

positional arguments:
  project     project or run folder

options:
  -h, --help  show this help message and exit
  --json      the answer as JSON
```

## status

```text
usage: sim status [-h] [--json] [folder]

How a project is, or every project in a folder. Fast, and without a look at all files: the doctor is the one who looks at everything.

positional arguments:
  folder      project, run, or folder of projects [~/rt_projects]

options:
  -h, --help  show this help message and exit
  --json      the answer as JSON
```

## cards

```text
usage: sim cards [-h] [--projects FOLDER] [--json]

The graphics cards of this computer: free memory, load, and which runs are on them. 

options:
  -h, --help         show this help message and exit
  --projects FOLDER  where to look for runs [~/rt_projects]
  --json             the answer as JSON
```

## check

```text
usage: sim check [-h] [--same-as JOB] [--no-gpu] [--series] [--samples SAMPLES]
                 [--diffuse-samples DIFFUSE_SAMPLES] [--quick]
                 path [path ...]

Check a job file, a finished run or a project. It looks at what it is given. The result of a run goes to its folder check/.

positional arguments:
  path

options:
  -h, --help            show this help message and exit
  --same-as JOB         job: also compare it with this job file; they must give the same result
  --no-gpu              run: leave out what solves paths again
  --series              run: only write its curves over time
  --samples SAMPLES     run: links and times that are solved again [16]
  --diffuse-samples DIFFUSE_SAMPLES
                        run: previews that are solved again [4]
  --quick               project: compare the sizes of files only, not their SHA-256
```

## doctor

```text
usage: sim doctor [-h] [--json] [--gpu N[,N]] [--projects FOLDER] [--try] path

Say whether all is well with a job, a project or a run, and what to do next. It says one word and changes nothing:

  READY      exit code 0   a job that can start here now
  RUNNING    exit code 0   under way, and as it should be
  SOUND      exit code 0   finished, complete, and every check passed
  ATTENTION  exit code 2   it goes on, or could, but someone should look
  FAILED     exit code 1   it stopped, it is broken, or a check failed

positional arguments:
  path               job file, project folder or run folder

options:
  -h, --help         show this help message and exit
  --json             the same as JSON: {verdict, what, points: [{what, state, says, do}], next, may_start,
                     progress, links}
  --gpu N[,N]        job: the cards it is to run on, as nvidia-smi counts [0]
  --projects FOLDER  job: the folder in which its project will be made [~/rt_projects]
  --try              job: also run the physics tests of this installation on that card
```

## brief

```text
usage: sim brief [-h] [--server NAME] [--here] [--gpu N[,N]] [--projects FOLDER] [--remote FOLDER] job

Print a page for an AI agent that is to start a job, watch it and bring back the result. Every command on it is complete. Give the page to the agent as its task.

positional arguments:
  job                job file

options:
  -h, --help         show this help message and exit
  --server NAME      the computer that is to run it, as ssh knows it
  --here             instead: this computer runs it
  --gpu N[,N]        the cards, as nvidia-smi counts [0]
  --projects FOLDER  folder for the project on that computer [~/rt_projects]
  --remote FOLDER    folder on the server for the engine and the site, below the home [the home itself]
```

## pack

```text
usage: sim pack [-h] [--run RUN] [--public FOLDER] project [job]

Make a finished run a project: a folder that can be viewed, checked and exported from anywhere. Packing again renews all but the run, code/ and exports/.

positional arguments:
  project          project folder
  job              job file that made the run [the project's job.json, or the one in the run]

options:
  -h, --help       show this help message and exit
  --run RUN        run folder to copy in first
  --public FOLDER  instead, copy the project to this folder without names of computers and people and
                   without places of files
```

## export

```text
usage: sim export [-h] [--test] run request out

Write channels and paths of a run into files. The request is a JSON file, for example {"links": [0], "t0_ms": 0, "t1_ms": 100}.

positional arguments:
  run         folder of a run, or of the project that holds it
  request     request file
  out         folder for the export; a stopped export is continued

options:
  -h, --help  show this help message and exit
  --test      do a small piece only and write test.json: what the whole would take
```

## compare

```text
usage: sim compare [-h] [--repeat REPEAT] [--unfinished] [--samples SAMPLES]
                   [--passes {1,2,3} [{1,2,3} ...]] [--device {numpy,cpu,cuda}]
                   reference run

How far two runs of the same links agree. 

positional arguments:
  reference             folder of a run, or of the project that holds it
  run                   the same for the run that is compared with it

options:
  -h, --help            show this help message and exit
  --repeat REPEAT       another run of the reference's code: is the run no further from the reference than
                        this one? (exit code 1: it is)
  --unfinished          also take runs that did not come to their end, as far as both go
  --samples SAMPLES     times compared [8]
  --passes {1,2,3} [{1,2,3} ...]
                        1 reflections and diffraction, 2 diffuse, 3 transmission [1 3]
  --device {numpy,cpu,cuda}
                        where channels are computed [numpy]
```

## trial

```text
usage: sim trial [-h] --serve

Serve single instants to the viewer. Reads one request per line on stdin and answers with one line each.

options:
  -h, --help  show this help message and exit
  --serve
```
<!-- end -->
