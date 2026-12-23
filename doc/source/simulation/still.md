# Tutorial: a still scene

Twenty-five users in the centre of Munich, from the job to files that other programs can read. You learn to read paths, to see what a setting changes, to check a run, and to pack and export it. The scene comes with Sionna. If you have not run anything yet, do [Start](start.md) first.

## Simulate and look at the paths

<!-- sample: munich.py -->
```python
import numpy as np
from sionna.rt.sim import Job, Simulation

users = [[x, y, 1.5] for x in range(20, 81, 15) for y in range(60, 121, 15)]
station = {"name": "A", "position": [8.5, 21, 27],
           "azimuth_deg": 60, "downtilt_deg": 10}
job = Job.new_still("munich", scene={"file": "munich"},
                    users=users, stations=[station])
job.save("munich.json", overwrite=True)                # for later steps
run = Simulation(job).run("munich")

# a user without any path has the gain NaN
gain = np.array([run.figures(l["id"])["path_gain_db"] for l in run.links])
print(f"path gain from {np.nanmin(gain):.0f} to {np.nanmax(gain):.0f} dB, "
      f"{np.isnan(gain).sum()} user without any path")

best = run.links[int(np.nanargmax(gain))]["id"]
p = run.paths(best)                                    # one row per path
strongest = p.keep(np.argsort(-p.power())[:3])
print("delays (ns)", np.round(strongest.tau * 1e9, 1))
print("interactions", (strongest.types != 0).sum(1))
print("reflected by", run.names(strongest.objects)[1][:2])
```

<!-- output: munich.py -->
```text
path gain from -83 to -76 dB, 1 user without any path
delays (ns) [160.1 165.6 400.9]
interactions [0 1 1]
reflected by ['ground' '']
```

One user has no path at all. It stands inside a building.

## What does a setting change?

How much do we lose if paths may bounce only twice instead of six times? Run the job again with one field changed, and compare:

<!-- sample: short.py -->
```python
from sionna.rt.sim import Job, Simulation, compare_runs

fields = Job.load("munich.json").fields
fields["name"], fields["pass1"]["max_depth"] = "short", 2
Simulation(fields).run("short")
print(compare_runs("munich", "short").text())
```

<!-- output: short.py -->
```text
short (b) against munich (a): 24 links at 1 time
                                                  median        95 %       worst
power that only a found (share)                  0.00295     0.00517     0.00605
power that only b found (share)                        0    4.27e-16    4.44e-16
path gain, b against a (dB, magnitude)           0.00892      0.0188        0.02
channel, b against a (NMSE, dB)                      -26         -21       -19.9
left out: 0 links and times without a path in one of the runs, 1 in both
```

The first line is the power of paths that only the run with six interactions found, as a share of each link's power. The channel then differs by -26 dB in the median, where 0 dB would mean that nothing is left of the original. That is little, because these users see the station. In the shadow of buildings, paths with five interactions can carry a third of the power. The user without a path is counted apart.

Rays are launched at random, so two runs of the same job differ a little as well. Before you trust a small difference, compare with such a second run.

## When a job has a mistake

A simulation checks its job before anything is computed, and names every mistake. `risks()` tells what will run but gives a result to be careful with:

<!-- sample: wrong.py -->
```python
from sionna.rt.sim import Job, JobError, Simulation

fields = Job.load("munich.json").fields
fields["pass1"]["max_dept"] = 3
try:
    Simulation(fields)
except JobError as mistakes:
    print(mistakes)

fields = Job.load("munich.json").fields
fields["pass1"]["max_depth"] = 3
print(Simulation(fields).risks())
```

<!-- output: wrong.py -->
```text
the job munich cannot run:
  - A job has no field max_dept here; did you mean max_depth? [pass1.max_dept]
['Bounces along a path, at most: 3. Links in the shadow of buildings lose paths they depend on. Recommended: 5 to 6. [pass1.max_depth]']
```

[Job file](job_file.md) lists all fields, and [Parameters](parameters.md) tells which ones matter.

## Check it, export it, keep it

<!-- sample: after.py -->
```python
from sionna.rt.sim import check_run, export_run, pack_project

print("check:", check_run("munich")["verdict"])

request = {"links": "all", "freq": "prb", "paths": True, "device": "cpu"}
export = export_run("munich", request, "munich_export")
print("export:", export["status"], export["shape"])

pack_project("projects/munich", run="munich")
```

<!-- output: after.py -->
```text
check: pass
export: done [1, 106, 2, 64]
```

**Check.** The check looks at the physics, not only at the files: the length of every path must equal its delay times the speed of light, and the stored channel must be the one that follows from the paths. The details are in `munich/check/SUMMARY.md`.

**Export.** `munich_export/H_link0.npy` holds the channel of link 0 at all 106 resource blocks, and `export.json` says exactly what the files contain. In the request, everything you leave out has a default. [Export](export.md) describes it, with a layout for training data among others.

**Keep.** A project is one folder with the run, the job, the reader and a description of the files. It opens in the [RT viewer](https://github.com/Weber-PKU/rt_viewer) and works without this repository.

## The same from the shell

Every step has a command. `check` takes a job, a run or a project:

<!-- sample -->
```bash
python -m sionna.rt.sim check munich.json
python -m sionna.rt.sim run munich.json again
python -m sionna.rt.sim check again
python -m sionna.rt.sim compare munich again
echo '{"links": [0], "device": "cpu"}' > request.json
python -m sionna.rt.sim export again request.json again_export
python -m sionna.rt.sim check projects/munich
```

<!-- output -->
```text
munich.json: OK
[05:03] munich  station  100% (1 / 1 stations)  15 s used, finished  0.01 GB  no warnings
munich: pass (files, geometry, objects pass, channel pass, figures pass); see again/check/SUMMARY.md
munich (b) against munich (a): 24 links at 1 time
                                                  median        95 %       worst
power that only a found (share)                        0    3.16e-16    3.33e-16
power that only b found (share)                        0    3.16e-16    3.33e-16
path gain, b against a (dB, magnitude)          7.04e-10    3.82e-08    8.66e-07
channel, b against a (NMSE, dB)                     -117       -92.3       -79.7
left out: 0 links and times without a path in one of the runs, 1 in both
again_export: done, 1 s, 0 MiB
munich: OK
```

## Next

- [Parameters](parameters.md) tells which settings matter and why.
- The scenes of Sionna have smooth walls. Diffuse scattering, glass and trees need a scene with our materials: see [Propagation](propagation.md) and [A site](site.md).
