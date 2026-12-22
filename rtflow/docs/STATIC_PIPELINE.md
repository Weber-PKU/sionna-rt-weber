# Static runs: from a job file to a checked project

How to trace users at fixed positions, unattended, and get a project the [RT viewer](https://github.com/Weber-PKU/rt_viewer) opens. For a moving world see [TRACK_PIPELINE.md](TRACK_PIPELINE.md). The site must be set up first ([SIMULATION_FLOW.md](SIMULATION_FLOW.md), section 0).

`$RTFLOW` is the `rtflow/` folder of this repository. Every command runs from the site folder.

## Steps

```bash
# here: choose the users, write the job, send tools and site to the server
python -s $RTFLOW/tools/make_links.py 1 channels/<site>/links_v1.json sidewalk
python -s $RTFLOW/tools/job.py static my_run --users channels/<site>/links_v1.json --every 100 --server <host>
git add -A && git commit -m "job my_run"
$RTFLOW/scripts/sync_server.sh <host>

# on the server: run, check and pack
cd ~/<site name> && setsid nohup bash ~/rtflow/scripts/pipeline.sh jobs/static/my_run.json ~/rt_projects 0 > /dev/null 2>&1 < /dev/null &
cat ~/rt_projects/my_run/STATUS

# here: bring the project back and check it again
$RTFLOW/scripts/fetch_project.sh <host> <projects folder on the server>/my_run
```

`STATUS` moves through `RUNNING`, `CHECKING` and `PACKING` and ends with `DONE check pass`, `DONE check FAIL` or `FAILED`. A mistake in the job ends it at once, before the GPU is used. The reason is in `pipeline.log`.

## The job file

`tools/job.py` writes every production setting into the file, so the file says what will run. These are the fields worth changing.

| Field | Meaning |
|---|---|
| `probes` | the users: a file from `make_links.py` (every user point to every station) or `make_probes.py` (users of their strongest station) |
| `part` `[k, n]`, `bs`, `max_probes_per_bs` | a part of the users: every n-th from the k-th, some stations, at most so many per station |
| `system` | carrier, frequency grid and antennas. The diffuse pass is traced for the station's polarisation and holds for that one only |
| `pass3` | adds transmission through thin sheets such as glass shelters. It needs `transmit_entries`, the materials that may transmit |

All fields are described in [`rtlib/jobspec.py`](../rtlib/jobspec.py), and `tools/job.py check <file>` names every mistake in a file. The settings and their reasons are in [PARAMETERS.md](PARAMETERS.md).

## The check

`tools/check_run.py` verifies that the index files agree, that the length of every path equals its delay times the speed of light, that every object is listed, and that the stored channel equals the one computed again from the paths (within −40 dB).

## Cost

`static_32`, 32 links from 4 stations with production settings, took 223 s and 14 GB of GPU memory on one 24 GB card and holds 50 MB.
