# A site: simulating a place of your own

A *site* is a folder that holds one place: its 3D scene, its stations, the people and cars that move through it, and the jobs. This page builds a small one, a street between two houses, and simulates it standing still and moving. Your own place has the same files, with a better scene in them.

## The files

| Path in the site folder | Holds |
|---|---|
| `.rtsite` | the name of the site and its current scene |
| `modeling/<site>/<version>/<variant>/<detail>/<site>.xml` | the scene for the ray tracer, with one PLY mesh per material |
| `modeling/<site>/<version>/site.json` | optional: the outlines of the buildings. Nobody is placed inside one by mistake, and a job can put users on their floors |
| `channels/<site>/layout_v<k>.yaml` | stations, roads and sidewalks |
| `channels/<site>/worlds/<world>.yaml` | who moves, for moving scenes |
| `jobs/static/`, `jobs/track/` | job files |

Every command finds the site from the folder you are in, or from `RT_SITE_ROOT`.

## Make the scene

Usually a scene is modelled in Blender and exported. Here a script writes it, so that you see everything a scene needs: closed meshes in metres, one file per material, and an XML file that names each material `placeholder-<entry>`, where the entry is one of the material library.

<!-- sample: make_site.py -->
```python
import json
from pathlib import Path

import numpy as np
from sionna.rt.sim.world.mesh import write_ply


def box(x0, x1, y0, y1, z0, z1):
    corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return corners, faces


def together(*meshes):
    before = np.cumsum([0] + [len(corners) for corners, _ in meshes])
    return np.concatenate([c for c, _ in meshes]), np.concatenate([f + n for (_, f), n in zip(meshes, before)])


houses = [[12, 24, -60, 40, 15], [-24, -12, -30, 60, 12]]                    # x from, to, y from, to, height
meshes = {"brick_wall": together(*(box(x0, x1, y0, y1, 0, h) for x0, x1, y0, y1, h in houses)),
          "asphalt_road": box(-80, 80, -80, 80, -0.5, 0)}

site = Path("street")
for detail in ("simple", "full"):                                          # this scene has one level of detail
    folder = site / "modeling/street/v01/rt" / detail
    folder.mkdir(parents=True)
    xml = '<scene version="2.1.0">\n'
    for entry, mesh in meshes.items():
        write_ply(folder / f"{entry}.ply", *mesh)
        xml += (f'<bsdf type="itu-radio-material" id="mat-placeholder-{entry}"><string name="type" value="concrete"/></bsdf>\n'
                f'<shape type="ply" id="street-{entry}"><string name="filename" value="{entry}.ply"/>'
                f'<boolean name="face_normals" value="true"/><ref id="mat-placeholder-{entry}" name="bsdf"/></shape>\n')
    (folder / "street.xml").write_text(xml + "</scene>\n")

(site / "modeling/street/v01/site.json").write_text(json.dumps({"wings": [[f"house {k}", "brick", [h]] for k, h in enumerate(houses)]}))
(site / ".rtsite").write_text(json.dumps({"site": "street", "scene": {"version": "v01"}}))
(site / "channels/street/worlds").mkdir(parents=True)
(site / "channels/street/layout_v1.yaml").write_text("""\
version: 1
height_m: 10                       # of the stations
aim_distance_m: 55                 # they point at the ground this far away
min_ue_distance_2d_m: 10
ue_height_m: 1.5
base_stations:
  - {name: A, position: [7, 60], azimuth_deg: -90}
  - {name: B, position: [-7, -60], azimuth_deg: 90}
user_area:
  roads: [[0, 0, 12, 140]]         # centre x, centre y, extent in x, extent in y
  sidewalk_width_m: 3
  modelled_area: {x: [-24, 24], y: [-65, 65]}
  building_margin_m: 0.5
  step_m: 2
""")
(site / "channels/street/worlds/meeting.yaml").write_text("""\
seed: 1
duration_ms: 2000
scene: rt
scene_version: v01
obstacles: [brick_wall]
no_go: []
scripted:                          # waypoints: ms, x, y, speed in m/s, direction in degrees
  - {class: pedestrian, asset_id: adult, carries_ue: true, waypoints: [[0, 7.5, 10, 1.4, -90], [2000, 7.5, 7.2, 1.4, -90]]}
  - {class: pedestrian, asset_id: adult, carries_ue: false, waypoints: [[0, 8.3, -4, 1.4, 90], [2000, 8.3, -1.2, 1.4, 90]]}
  - {class: car, asset_id: saloon, carries_ue: true, waypoints: [[0, 3, -30, 5, 90], [2000, 3, -20, 5, 90]]}
""")
```

What makes a scene good for ray tracing is not what makes it look good. Leave out what is smaller than about a wavelength, close every building, and let walls and roofs share their edges, because waves bend only around edges that two faces share. [Parameters](parameters.md#scene-and-system) lists the rules and [Lessons](lessons.md) the reasons.

## Place users and simulate them

`users` puts a user every 2 m on the sidewalks and pairs each with every station. A job takes a part of them, here every tenth:

<!-- sample -->
```bash
cd street
python -m sionna.rt.sim users
python -m sionna.rt.sim new still standing --users channels/street/links_v1.json --set 'part=[0, 10]'
python -m sionna.rt.sim run jobs/static/standing.json runs/standing
```

<!-- output -->
```text
wrote street/channels/street/links_v1.json: 232 links of 2 stations
wrote street/jobs/static/standing.json
12 users, 2 stations: about 43 s on one RTX 4090 (48 GB), 0.04 GB
[05:01] standing  station  100% (2 / 2 stations)  12 s used, finished  0.04 GB  no warnings
```

Stations need not be those of the layout. In a job, `stations` may move one or add a new one, for example to compare places for it: `"stations": ["A", {"name": "B", "position": [-7, -40, 12]}]`. `check` refuses a station or a user inside a building or below the ground.

## Let them move

The world `meeting` was described in the script: a walking user, somebody who comes the other way, and a car with a user inside. `world` works out where everybody is every 10 ms, and stops if anything touches anything:

<!-- sample -->
```bash
cd street
python -m sionna.rt.sim world meeting --replay
python -m sionna.rt.sim new moving walk --world meeting --window 0 100
python -m sionna.rt.sim run jobs/track/walk.json runs/walk
```

<!-- output -->
```text
meeting: 2000 ms, 2 users, 2 pedestrian, 1 car
wrote street/channels/street/worlds/meeting/data/meeting_261223.html
wrote street/jobs/track/walk.json
2 users, 2 stations: about 56 s on one RTX 4090 (48 GB), 0.01 GB
[05:02] walk  store  100% (100 / 100 ms)  21 s used, finished  0.00 GB  no warnings
```

`--replay` writes a page that shows the world from above. For a busy street, describe a `crowd` instead of single bodies. All settings are in the [notes on worlds](https://github.com/Weber-PKU/sionna-rt-weber/blob/weber/main/src/sionna/rt/sim/world/gen/README.md).

A user in a car needs one more thing. Windows let waves through only in pass 3, so add it to the job, with `vehicle_film_glass` among its `transmit_entries` ([Propagation](propagation.md#glass)).

## Look at it

Runs open in Python as before, and in the [RT viewer](https://github.com/Weber-PKU/rt_viewer) once they are packed into a [project](project.md). For anything longer than a few minutes, continue with [Server](server.md).
