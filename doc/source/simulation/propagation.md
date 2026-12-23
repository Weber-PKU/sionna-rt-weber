# Propagation: walls, glass, trees and bodies

What a surface or a body does to a wave is set by a few fields of the job and by the material library. This page tells what can be chosen, and what the choice changes. The library itself, and how to add to it, is described in [Assets](assets.md).

## Materials

Scenes of a [site](site.md) name their materials: `brick_wall`, `window_glass`, `asphalt_road`. The library gives each name its electrical properties, its thickness and its roughness, with a source for every value. Because materials are bound when a scene is loaded, a study of materials needs no new scene. `library_version` chooses the version, and `material_overrides` changes single values for one job.

Each entry holds in a range of frequencies. `check` refuses a job whose carrier lies outside. Living wood, for example, was measured from 3.4 to 3.6 GHz, and people and cars are given at 3.5 GHz only. For another band, add an entry with values for it.

Scenes that come with Sionna (`scene.file`) keep the materials of their file. These do not scatter, so a diffuse pass finds nothing there.

## Rough walls

Facades have a scattering coefficient of 0.3. They send 9 % of the reflected power into all directions, and the mirror reflection becomes that much weaker. Pass 2 collects these waves. It matters most for users in the shadow who are seen at a steep angle from the panel (L31).

Many of these waves meet a smooth wall or the ground once more before they reach the user. Upstream Sionna tells such paths apart only by that mirror, so of thousands it keeps one per mirror and user. With `pass2.specular_suffixes`, which new jobs turn on, all of them are kept. A ray leaves a rough point toward a given mirror only by chance, so each path is divided by that chance; without this weight, keeping them all would be wrong. Swapping station and user must give the same power, and it does: within 0.3 % in a scene of floor and wall, and within 11 % with one mirror on our campus. On 32 links there, the diffuse power rose by 1.5 dB in the median. The total power rose by 0.014 dB, and by 0.2 dB at most (L82).

A job that does not name the field has it off, as before. Do not compare the diffuse passes of runs with and without it.

## Glass

In passes 1 and 2 every surface only reflects. Pass 3 adds the paths that go through objects of the materials you name, as the library calls them:

```json
"pass3": {"max_depth": 5, "samples_per_src": 256000000, "refraction": true, "transmit_entries": ["glass_shelter", "vehicle_glass"]}
```

Name only thin sheets that have their real thickness, such as bus shelters and car windows. The walls of our buildings are hollow shells and would let far too much through (L21). A name may belong to the scene or to moving bodies, so car windows work too.

**Users in cars.** Waves enter a car through its windows. The cars of the library, `saloon`, `suv` and `van`, have side windows with a film against the sun, so name `vehicle_film_glass` in `transmit_entries`. One kind of car window in the list opens all panes of every car, each with its own loss: 7 dB for the film, 33 to 36 dB for the windscreen, which reflects heat. `check` warns if users sit in cars and no car window is named. In the mean over all directions these cars take 7 to 9 dB, where 3GPP TR 38.901 says 9 dB (L77).

## Users inside buildings

A job lets waves into the buildings of its site with one field:

```json
"buildings": {"high_loss_share": 0.5}
```

Outer walls come in two kinds, as in 3GPP TR 38.901. At 3.5 GHz, walls with plain glass (`low_loss`) take 12.7 dB and walls with coated glass (`high_loss`) take 27.5 dB. `high_loss_share` says how many of the buildings have the second kind, and `seed` which ones. `walls` names single buildings: `{"North / teaching": "high_loss"}`. Every path to a user inside then loses

- the loss of each outer wall it crosses, which is one wall for most paths,
- 0.5 dB for each metre that the user is behind the nearest outer wall of the floor. A wall is an outer one where no wing of the building has that floor behind it, so also above the roof of a lower wing,
- a value that differs from room to room, with a spread of 4.4 dB behind low-loss and 6.5 dB behind high-loss walls.

The walls are not traced. A ray that has to pass walls, floors and partitions uses up its bounces before it arrives, and of 160 links 22 to 35 found no path at all (L95). Instead, the building is taken out of the scene while rays look for the users inside it, and each path found is weakened afterwards. Everybody else sees the building where it stands. Diffuse paths reach users inside in the same way.

**While a user walks.** Depth and room belong to the place, so they are the same for all stations and all paths. They change smoothly. The value of the room moves by 2 to 3 dB over a metre and is a different one after some 7 m. At a corner of the building nothing jumps, because every path still crosses one wall. At a door the user meets the full loss of the wall within one step: there are no openings in the model. In a building with several wings a path may cross a courtyard, and it gains or loses two walls when the user walks to where that way begins or ends.

**What is left out.** Rooms do not reflect, and a user inside gets no reflections off the user's own building. All paths of a user lose the same, unless some cross more than one wall, so behind the wall the channel keeps the delay spread that it has in the street. Floors take nothing of their own, as the standard counts them in its spread.

**What it costs.** Each building that holds users needs launches of its own. With 16 users, 13 of them inside, users are in 7 buildings of our campus on average, and a run takes about twice as long as with all of them outside. `describe` and the doctor say it for your job. In a still scene, launch several times from the stations as well, with `"seeds": [7, 8, 9, 10]` in `pass1`: one launch misses 7 % of the power of these links in the mean, four miss 1 % (L94).

[Assets](assets.md#put-a-user-on-a-floor-or-in-a-car) shows how to place users on floors.

## Trees

Trunks are part of the radio mesh. Crowns are not: a leaf is about as long as the wave at 3.5 GHz. Instead each crown is an ellipsoid that weakens the paths crossing it:

```json
"foliage": {"model": "crowns", "season": "leaf"}
```

A path loses 1.3 dB per metre inside crowns, or 1.1 dB with bare branches, up to 20 dB. These are averages over measured trees, and single trees differ by a factor of two. The values hold from 0.8 to 7 GHz. What a crown scatters forward is left out, so behind a crown a real channel fades more than the simulated one.

Crowns change much where trees stand in the way. On our campus the strongest station of a user became 1.7 dB weaker in the median and 8.4 dB in the worst tenth, and one user in four got another strongest station (L73). Bare branches take almost as much as leaves, so a winter scene needs `"season": "bare"`, not a scene without crowns (L74). A station must not stand inside a crown (L75).

## People, cyclists and cars

Moving bodies reflect, diffract at their edges and stand in the way. For the last there is a choice:

| `blockage` | A body that crosses a path | Time to solve |
|---|---|---|
| `cut` (default) | ends it within one step | 1 |
| `knife_edge` | weakens it gradually while it approaches (3GPP TR 38.901, blockage model B) | 1.8 |

With `knife_edge`, a person 5 m in front of the user takes about 3 dB from the direct path, and the user's own body 11 dB. It changes levels more than it smooths the channel. Most sudden changes are not blocks at all, but reflections that begin or end as somebody walks (L69, L71).
