# Tutorial: a moving scene

A person walks through a street while a cyclist comes the other way, and you follow both channels every millisecond. You learn how time is set up, how to stop and continue a run, and how to read curves over time. If you have not run anything yet, do [Start](start.md) first.

## Simulate

A moving scene needs a *world*, which says where everybody is at any time. The simplest one is a list of straight walks:

<!-- sample: walk.py -->
```python
import numpy as np
from sionna.rt.sim import Job, Simulation

# positions in metres, speeds in metres per second
walks = [{"ue": 0, "start": [-20, 6, 1.5], "end": [20, 6, 1.5], "speed": 1.4},
         {"ue": 1, "start": [20, -6, 1.5], "end": [-20, -6, 1.5], "speed": 5}]
job = Job.new_moving(
    "walk",
    world={"kind": "tracks", "ue_orientation": "heading", "tracks": walks},
    start_ms=0, stop_ms=300,
    scene={"file": "simple_street_canyon_with_cars"},
    stations=[{"name": "A", "position": [-33, 11, 32],
               "azimuth_deg": 0, "downtilt_deg": 20}])
job.save("walk.json", overwrite=True)                  # for later steps
run = Simulation(job).run("walk")

for link in run.links:
    # [time, frequency, user port, station port]
    H = run.channel(link["id"], t_ms=range(0, 300))
    h = 20 * np.log10(abs(H[:, 0, 0, 0]))
    print(f"user {link['ue']}, one antenna and one frequency: "
          f"{h.min():.0f} to {h.max():.0f} dB")
```

<!-- output: walk.py -->
```text
user 0, one antenna and one frequency: -118 to -91 dB
user 1, one antenna and one frequency: -82 to -76 dB
```

Two times decide most of what you get, and what it costs. Give them to `Job.new_moving` as `solve_ms=0.5`, for example:

- `solve_ms` (1): the time step of the channel. Every known path is computed anew this often. Take the finest step you will need; an export can take a coarser one, not a finer one.
- `discovery_ms` (10): how often rays look for paths that are not known yet. This takes most of the time.

## Stop it, go on, start the script again

While it runs, `walk/summary.log` tells how far it is and how long it will still take. A run can be stopped at any moment, by Ctrl-C or a power cut. Start the same script again and it goes on where it was. To stop it cleanly, create an empty file named `PAUSE` in its folder.

Once the run is finished, the same script opens it at once and simulates nothing. So you can go on writing below the line that runs the job. A folder that holds the run of another job is refused: after you changed the job, give it a new folder.

## Try one instant before a long run

`instant` finds and solves the paths at a single time, in seconds. The scene stays loaded, so the next instant comes sooner:

<!-- sample: try.py -->
```python
from sionna.rt.sim import Simulation

simulation = Simulation("walk.json")
print(f"the whole run takes about {simulation.estimate()['seconds']:.0f} s")
for t in (0, 150):
    now = simulation.instant(t)
    gains = [round(now.figures(l["id"])["path_gain_db"], 1) for l in now.links]
    print(f"at {t} ms: path gain {gains} dB")
print(f"one launch misses {now.info['missing_share']:.0e} of a link's power")
```

<!-- output: try.py -->
```text
the whole run takes about 57 s
at 0 ms: path gain [-87.8, -77.7] dB
at 150 ms: path gain [-87.5, -77.6] dB
one launch misses 0e+00 of a link's power
```

`missing_share` is the largest share of a link's power that only the last launch from a station found, so it tells what one more launch would still bring.

## Check it, and look at it over time

The check of a moving run solves paths at sampled times again and compares them with what was stored. It also writes curves over time:

<!-- sample: curves.py -->
```python
import numpy as np
from sionna.rt.sim import Run, check_run

if __name__ == "__main__":
    print("check:", check_run("walk")["verdict"])
    run = Run.open("walk")
    c = run.curves()                                   # arrays [link, step]
    for k, link in enumerate(run.links):
        gain = 10 * np.log10(c["power_v"][k])
        print(f"user {link['ue']}: path gain {gain.min():.1f} to {gain.max():.1f} dB, "
              f"{c['count'][k].mean():.0f} paths, "
              f"Doppler shift up to {np.nanmax(c['doppler_hz'][k]):.0f} Hz")
```

The line `if __name__ == "__main__":` is there because the check of a run with several stations starts one process for each. On Windows every process reads the script again, and without this line it would start the check again as well. In a notebook, use the command under [The same from the shell](#the-same-from-the-shell).

<!-- output: curves.py -->
```text
check: pass
user 0: path gain -87.3 to -86.8 dB, 110 paths, Doppler shift up to 16 Hz
user 1: path gain -77.7 to -77.5 dB, 136 paths, Doppler shift up to 49 Hz
```

![Path gain and channel of both users over time](figures/walk.png)

*Both users during 300 ms. Top: the path gain, the sum of the powers of all paths. Bottom: the channel of one antenna at one frequency.*

The path gain hardly moves, since nobody gets far in 300 ms. The channel of a single antenna does. Every path grows longer or shorter at its own pace, so the waves add up at one moment and cancel at the next. The walking user has no line of sight and fades by up to 28 dB. The cyclist's strong direct path only ripples, but faster.

## Export a training dataset

The layout `dataset` cuts the run into episodes and writes one file for PyTorch:

<!-- sample: dataset.py -->
```python
import torch
from sionna.rt.sim import export_run

request = {"layout": "dataset", "episode_ms": 100, "split": "train", "device": "cpu"}
export_run("walk", request, "walk_dataset")
data = torch.load("walk_dataset/train.pt")
print(data["H"].shape, "= [episode, time, user, frequency, station port]")
print("km/h:", data["user_speed_kmh"][0].tolist())
```

<!-- output: dataset.py -->
```text
torch.Size([3, 100, 2, 14, 64]) = [episode, time, user, frequency, station port]
km/h: [5.039999961853027, 18.0]
```

## The same from the shell

<!-- sample -->
```bash
python -m sionna.rt.sim check walk.json
python -m sionna.rt.sim run walk.json walk
python -m sionna.rt.sim check walk
```

<!-- output -->
```text
walk.json: OK
[05:01] walk  store  100% (300 / 300 ms)  33 s used, finished  0.00 GB  no warnings
walk: pass (complete pass, integrity pass, decode pass, continuity info, monitor pass, resolve pass, diffuse info); see walk/check/SUMMARY.md
```

The folder `walk` already held this run, so `run` had nothing left to do.

## A world with people and cars

Straight walks have no bodies: nobody blocks anybody. For a place of your own, `python -m sionna.rt.sim world <name>` generates pedestrians, cyclists and cars that keep clear of each other and of the walls. Some of them carry users, and all of them reflect and block. See [A site](site.md).

Moving bodies need two decisions:

- `blockage`: `cut` ends a path that a body crosses; `knife_edge` lets it fade as the body approaches, and takes 1.8 times as long to solve.
- `user_launches`: users launch rays too, twice every 100 ms by default. People and cars near a user often hide their edges from the station, and these launches find them. Set 4 if links in the shadow are what you study.

`Simulation(job).estimate()` says how long a job will take before you start it. One second with 4 stations and 8 users takes about 25 minutes on one RTX 4090.

## A full example: the campus

The [release v2.2.1-weber.4](https://github.com/Weber-PKU/sionna-rt-weber/releases/tag/v2.2.1-weber.4) comes with a real place: `campus_pku_v05.zip` (18 MB) is the [site folder](site.md) of a university campus with its trees, stations, moving people and cars, and jobs.

```bash
curl -LO https://github.com/Weber-PKU/sionna-rt-weber/releases/download/v2.2.1-weber.4/campus_pku_v05.zip
python -m zipfile -e campus_pku_v05.zip .
```

The job `jobs/track/demo.json` describes eight seconds on it. Five users stand, walk, cycle, sit in a car and walk on the third floor of a building, and three stations serve them, over 15 links in all.

**Simulate a piece of it.** The whole job takes about three hours on one RTX 4090, its first 200 ms a few minutes. Trees in leaf, car windows and a building with its walls are part of the job (`foliage`, `pass3` and `buildings`, see [Propagation](propagation.md)):

<!-- campus sample: piece.py -->
```python
import os
from sionna.rt.sim import Job, Simulation

os.chdir("campus_pku_v05")                             # jobs name files of the site
fields = Job.load("jobs/track/demo.json").fields
fields["name"], fields["window"]["stop_ms"] = "piece", 200
run = Simulation(fields).run("runs/piece")
print(len(run.links), "links,", len(run.times_ms), "instants")
print(len(run.paths(0, t_ms=100)), "paths of link 0 at 100 ms")
```

<!-- campus output: piece.py -->
```text
15 links, 201 instants
3106 paths of link 0 at 100 ms
```

**Terms.** The outlines of buildings and streets come from [OpenStreetMap](https://www.openstreetmap.org/copyright), © OpenStreetMap contributors, under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Everything that contains them, such as the meshes, stations and links, is passed on under the same license. A picture or film of the scene must say: "Contains information from OpenStreetMap, which is made available under the Open Database License." Our own files are under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) (scripts) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (models of trees and bodies, and the paths of the example). `NOTICE.md` in the folder of the scene has the details.
