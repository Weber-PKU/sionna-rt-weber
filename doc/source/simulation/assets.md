# Assets: walls, cars and other things to reuse

An *asset* is something the engine knows by name and any site can use: a kind of wall, a pane of glass, a car, a person. This page shows how to put users into buildings and cars, lists what there is with its measured loss, and tells how to add to it.

## Put a user on a floor or in a car

In a still scene a user may be given by building and floor instead of a height. The building is one of the outlines in the site's `site.json`, and part of its name is enough. Floor 1 is the ground floor, and storeys are 3 m high unless the job says otherwise.

```python
job = Job.new_still("offices", users=[{"building": "teaching", "floor": 3, "at": [30, 170]}, [8, -40, 1.5]],
                    scene=site_scene(), buildings={"high_loss_share": 0.5})
```

In a moving scene, floors and cars belong to the world. This makes a world with everything that `demo` has and two more users:

```bash
python -m sionna.rt.sim world offices --from demo \
  --add '{"class": "standing", "asset_id": "adult", "carries_ue": true, "building": "teaching", "floor": 3, "at": [30, 170]}' \
  --add '{"class": "car", "asset_id": "suv", "carries_ue": true, "at": [3, -60], "heading_deg": 90, "speed_mps": 5}'
python -m sionna.rt.sim new moving offices --world offices --window 0 200 --set 'buildings={"high_loss_share": 0.5}' \
  --set 'pass3={"max_depth": 5, "samples_per_src": 256000000, "refraction": true, "transmit_entries": ["vehicle_film_glass"]}'
```

Cars drive at most 20 km/h unless told otherwise. For a faster one, give the body `"speed_limit_kmh": 60`, the most there is, or give the world `speed_limit_kmh: {car: 60}`. The lane must be long enough for the whole time, and nobody may stand in it. [Parameters](parameters.md) says which times to change for fast cars.

For many users of a still scene, `python -m sionna.rt.sim users --drop 80 --indoor 0.8 --out channels/<site>/drop.json` draws 80 users, 64 of them inside, by the rule of 3GPP TR 38.901: buildings by the length of their walls, up to 8 storeys, and mostly near a wall. A job takes the file as `probes`. In a moving scene let a [crowd](https://github.com/Weber-PKU/sionna-rt-weber/blob/weber/main/src/sionna/rt/sim/world/gen/README.md) draw them: `ue_counts: {indoor: 13, car: 1, pedestrian: 2}` takes buildings, floors and depths as 3GPP TR 38.901 does, and `assets: {car: {saloon: 0.6, suv: 0.3, van: 0.1}}` the types of car.

## What there is

**Walls of buildings**, set by `buildings` in the job:

| Kind | Made of | Loss at 3.5 GHz | Spread |
|---|---|---|---|
| `low_loss` | 30 % plain glass, 70 % concrete | 12.7 dB | 4.4 dB |
| `high_loss` | 70 % coated glass, 30 % concrete | 27.5 dB | 6.5 dB |

The numbers are those of 3GPP TR 38.901 v19, Tables 7.4.3-1 and 7.4.3-2, and follow the carrier from 0.5 to 100 GHz.

**Cars**, with the loss from outside to the phone of the right front passenger. It was simulated in 504 directions, all around and up to 30 degrees above the horizon:

| Asset | Size (m) | Mean loss | Median | Standard deviation |
|---|---|---|---|---|
| `saloon` | 4.63 x 1.78 x 1.44 | 9.0 dB | 8.4 dB | 4.9 dB |
| `suv` | 4.51 x 1.84 x 1.68 | 9.4 dB | 8.6 dB | 5.2 dB |
| `van` | 4.90 x 1.90 x 1.97 | 7.3 dB | 5.8 dB | 4.3 dB |

The table over direction is in [`loss.json`](https://github.com/Weber-PKU/sionna-rt-weber/blob/weber/main/src/sionna/rt/sim/world/bodies/loss.json). 3GPP TR 38.901 draws one value for each user, with a mean of 9 dB and a standard deviation of 5 dB. Ours follows from the direction instead.

All three have a windscreen that reflects heat, and film on the other windows. Such glass is common but not universal, and it decides most of the loss: with plain glass all round the cars take 2.5 to 2.7 dB (L77). For a car with plain windows, change the material in the job:

```json
"material_overrides": {"vehicle_film_glass": {"model": {"law": [6.5, 0, 0.0325, 0]}}}
```

**People and bicycles**: `adult`, and `bicycle` with its rider. The cars `car_glass`, `car_absorber` and `car_metal` are simple shapes for traffic without users.

Shapes and values are our own work under CC BY 4.0. [bodies/README.md](https://github.com/Weber-PKU/sionna-rt-weber/blob/weber/main/src/sionna/rt/sim/world/bodies/README.md) and the material library name the source of every dimension and property.

## Add a car

A car has two meshes, one for the rays and one for the eye.

1. **The radio mesh.** Add a record to `CARS` in `world/bodies/make.py`: size, sill, windows, pillars, seats, all in metres. `python -s -m sionna.rt.sim.world.bodies.make` writes its parts and checks that solids are closed and that nothing touches. A shape of another kind needs a function of its own that returns `{part: (material, solids)}`.
2. **Its materials.** Take entries of the library, or add one to `propagation/library/`. Every value needs a source. Mark a pane `transmission: thin_sheet` and give it its real thickness.
3. **Its loss.** `python -s -m sionna.rt.sim.world.bodies.measure <name>` simulates it and writes `loss.json`, which takes a minute on a GPU. Compare it with a measurement of such a car if there is one.
4. **The picture mesh.** The viewer draws `visual/agents/<asset>.glb` of the site, or the body of the class where there is none. The origin lies on the ground below the middle of the car, and the front looks along +x.

To keep a car for one site only, put `assets.json`, `loss.json` and the meshes into `modeling/<site>/bodies/` of that site. The folder then replaces the library's, so copy the bodies that you want to keep.

## Add a kind of wall

Kinds of walls are formulas, not meshes. Add the name to `KINDS` in `world/houses.py` and its loss and spread to `propagation/walls.py`. The two of the standard describe a share of glass in a concrete wall, and another share or another pane needs one more line there.
