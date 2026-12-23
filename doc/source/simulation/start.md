# Start: a first result in five minutes

You will simulate four users in a street that comes with Sionna, and look at their channels. You need a computer with an NVIDIA GPU (2 GB of its memory are enough) and Python 3.12.

## 1. Install

```bash
git clone https://github.com/Weber-PKU/sionna-rt-weber
cd sionna-rt-weber
pip install . torch pyyaml
```

## 2. Simulate

Save this as `first.py` in an empty folder and run it with `python first.py`:

<!-- sample: first.py -->
```python
from sionna.rt.sim import Job, Simulation

job = Job.new_still(
    "first",
    # a scene of Sionna
    scene={"file": "simple_street_canyon"},
    # on a roof; positions are in metres
    stations=[{"name": "A", "position": [-33, 11, 32],
               "azimuth_deg": 0, "downtilt_deg": 20}],
    users=[[-10, 0, 1.5], [10, 3, 1.5], [22, -30, 1.5], [-25, 40, 1.5]])

run = Simulation(job).run("first")

for link in run.links:
    f = run.figures(link["id"])
    where = "line of sight" if f["has_los"] else "in the shadow"
    print(f"user {link['ue']}: {f['n_paths']} paths, "
          f"path gain {f['path_gain_db']:.1f} dB, "
          f"delay spread {f['ds_ns']:.0f} ns, {where}")

H = run.channel(link=0)
print("channel", H.shape, "= [frequency, user port, station port]")
```

After a few seconds it prints

<!-- output: first.py -->
```text
user 0: 126 paths, path gain -74.6 dB, delay spread 3 ns, line of sight
user 1: 127 paths, path gain -76.8 dB, delay spread 8 ns, line of sight
user 2: 120 paths, path gain -109.8 dB, delay spread 45 ns, in the shadow
user 3: 117 paths, path gain -85.2 dB, delay spread 8 ns, in the shadow
channel (14, 2, 64) = [frequency, user port, station port]
```

A `Job` says what to simulate. Everything you did not say has been filled in with recommended values: a carrier of 3.5 GHz, a panel of 4 x 8 cross-polarised antennas, 256 million rays. `Simulation(job).run("first")` traces the paths and keeps them in the folder `first`.

Two of the users stand in the shadow of the houses. Waves reach them by reflection, and by diffraction at the edges of walls.

## 3. Other antennas, the same paths

The run stores paths, and antennas are put on when you ask for a channel. So a second script can open the folder and try another antenna, without a new simulation:

<!-- sample: antennas.py -->
```python
import numpy as np
from sionna.rt.sim import Run

run = Run.open("first")
power = lambda channel: (abs(channel) ** 2).sum(-1).mean()

panel = run.channel(link=0)
one = run.channel(link=0, bs={"num_rows": 1, "num_cols": 1})
gain = 10 * np.log10(power(panel) / power(one))
print(f"the panel of 32 antenna pairs gains {gain:.1f} dB over a single pair")
```

<!-- output: antennas.py -->
```text
the panel of 32 antenna pairs gains 15.1 dB over a single pair
```

In the same way you can choose other frequencies (`freq=`), another orientation (`bs_orientation=`) or other polarisations.

## 4. The same from the shell

`new` writes a job file, and `run` simulates it. The result is the same kind of folder:

<!-- sample -->
```bash
python -m sionna.rt.sim new still second --scene simple_street_canyon --out second.json \
    --points '[[-10, 0, 1.5], [10, 3, 1.5]]' \
    --set 'stations=[{"name": "A", "position": [-33, 11, 32], "azimuth_deg": 0, "downtilt_deg": 20}]'
python -m sionna.rt.sim run second.json second
```

<!-- output -->
```text
wrote second.json
2 users, 1 station: about 18 s on one RTX 4090 (48 GB), 0.00 GB
[05:02] second  station  100% (1 / 1 stations)  3 s used, finished  0.00 GB  no warnings
```

Open `second.json` to see every setting. `python -m sionna.rt.sim --help` lists the commands.

## Where to go next

- [A still scene](still.md): more users, checking a run, comparing settings, exporting.
- [A moving scene](moving.md): the channel while people walk.
- [How it works](how_it_works.md): what the passes and rays are about.
