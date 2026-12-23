# Generating worlds

A generated world is a street with people, cyclists and cars that touch neither each other nor the scene. Some of them carry a user. It is described by one YAML file and made in under a second.

```python
from sionna.rt.sim.world.gen.generate import generate
from sionna.rt.sim.world.gen.replay import write_replay

generate("channels/<site>/worlds/<id>.yaml")               # writes <id>/data/agents.json and traj.npz
write_replay("channels/<site>/worlds/<id>/data")           # one HTML page that plays the world
```

A job then names it as `"world": {"kind": "generated", "id": "<id>"}`.

## What a site must have

| File | Holds |
|---|---|
| `channels/<site>/layout_v<k>.yaml` | Stations, roads and sidewalks. The newest version is used unless the world names a `layout_version` |
| `channels/<site>/worlds/<id>.yaml` | The world |
| `modeling/<site>/bodies/assets.json` and PLY files | Bodies of the site's own. Without them the [bodies of the library](../bodies/README.md) are used |

## The description of a world

| Field | Meaning |
|---|---|
| `seed`, `duration_ms` | The same file always gives the same world. The duration is a multiple of 10 ms |
| `scene`, `scene_version` | Export variant of the scene to keep clear of, such as `rt`, and the version that has it (by default the current one of the site) |
| `ue_mount_m` | Where a user's device sits on its carrier, metres forward, left and up from the ground below the carrier's centre. One place for all, or one per class. Left out, the device is in the hand, on the handlebar, or in front of the passenger of a car |
| `scripted` | A list of bodies with a track each: `class` (pedestrian, standing, cyclist or car), `asset_id`, `waypoints`, and optionally `carries_ue`, `ue_seed`, `ue_mount_m`, `start_ms`, `end_ms`. Instead of waypoints, `at` [x, y] with `heading_deg` and `speed_mps` for somebody who stands or goes straight on. `building` and `floor` (1 is the ground floor) put a person inside |
| `speed_limit_kmh` | Speed limits per class, such as `{car: 60}`. Left out, 20 for cars and 25 for cyclists; 60 is the most for cars. A scripted body may have a limit of its own, one number under the same name. In a crowd the speeds themselves follow from `speeds`, so raise `mean` and `cap` there as well |
| `storey_m` | Height of the storeys of all buildings, 3 m if left out. The job must have the same |
| `crowd` | A population for the whole street, with its shared settings in a file named by `profile` |
| `obstacles`, `no_go` | Materials that bodies must not touch, and ground they must stay off. The defaults suit our material library. A material that is named but has no mesh stops the generation |
| `levels`, `meshes`, `fixture` | Which levels of detail to keep clear of, or a list of mesh folders of the scene version instead, extra panels |

A waypoint is `[ms since the body appeared, x, y, speed in m/s, yaw in degrees from +x toward +y]`. One waypoint stands still. Position follows a cubic curve with the given velocities, so choose speeds that fit the distances, or the body overshoots.

## How the check works

Position between two samples (10 ms apart) is a cubic, and a cubic stays inside the box of its four control points. Each body's box is widened by its turned footprint, and a device keeps 0.1 m from every surface. Comparing these boxes covers every moment, including a contact that begins and ends between two samples. The boxes are generous, so a near miss may be refused.

Bodies stay on roads and sidewalks. A user keeps the layout's minimum distance from every station. Cars are limited to 20 km/h and cyclists to 25 km/h unless `speed_limit_kmh` says otherwise. All bodies together may have 50,000 triangles.

## What a crowd is made of

Every body is proposed at random and kept if it touches nothing, up to 2,000 times. This changes the distribution of the accepted trips a little, toward slow and short ones. For that reason one drawn speed serves up to 50 routes before a new one is drawn.

| Setting | Meaning |
|---|---|
| `agents_per_road_km` | Bodies per class and kilometre of road |
| `assets` | The body of each class. For cars also several with their shares, such as `{saloon: 0.6, suv: 0.3, van: 0.1}` |
| `indoor` | `speed_kmh` of the users inside, 3 if left out, 0 to let them stand |
| `ue_counts` | `indoor`: users inside buildings. Building, floor and depth are drawn as in 3GPP TR 38.901. The others are users among the walkers of the section, and per class among the others. Users are present throughout |
| `section_xywh_m`, `streams`, `space_m2`, `level` | A stretch of sidewalk that starts with a given area per person, in parallel streams with the faster walkers ahead |
| `crossings`, `cross_x_m`, `cross_y_m`, `wait`, `approach_ms`, `turn_ms` | People who walk to the kerb, wait, cross and turn onto the other sidewalk |
| `standing_sites` | Rectangles `[x, y, width, depth]` where people stand |
| `speeds` | A normal law per class, cut at 0 and at `cap` |
| `min_active_ms` | The shortest time a body is present |

Walkers keep 0.8 m from the edge of the road, cars drive in the middle of the right lane, and cyclists ride 0.65 m from its right edge.
