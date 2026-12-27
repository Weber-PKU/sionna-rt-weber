# The job file

A job file is a JSON object that says everything about a simulation. It is made with `Job` in Python, with `python -m sionna.rt.sim new`, or on the Simulation page of the [RT viewer](https://github.com/Weber-PKU/rt_viewer). All three write every recommended value into the file, so the file alone says what will run.

A job with a `world` is a moving scene. Any other is a still one.

```json
{
 "name": "first",
 "scene": {"file": "simple_street_canyon"},
 "stations": [{"name": "A", "position": [-33, 11, 32], "azimuth_deg": 0, "downtilt_deg": 20}],
 "points": [[-10, 0, 1.5], [10, 3, 1.5]],
 "pass1": {"max_depth": 6, "samples_per_src": 256000000, "los": true, "specular_reflection": true, "diffraction": true, "refraction": false, "seed": 7}
}
```

`python -m sionna.rt.sim check <file>` names every mistake and says what to do about it: a misspelt field, a value outside its limits, times that do not fit together, a file that does not exist, a station inside a building or below the ground. `describe` also says how long the job will take and how much it will store.

A field that you leave out has its default, the one of the tables below. An unknown field is a mistake.

Messages call a field by its name in plain words, as the Simulation page does, and end with its path in square brackets. The tables below give both.

Paths of files are relative to the [site folder](site.md).

## General

<!-- generated: fields name note site server_alias sionna_rt checkpoint_s progress_s -->
| Field | Default | Values | Meaning |
|---|---|---|---|
| `name` | – |  | **Name.** Names the run and its project folder: letters, digits, - and _. |
| `note` | "" |  | **Note.** What this run is for, in your words. |
| `site` | – |  | **Site.** The site the scene belongs to; left out, the current one. |
| `server_alias` | – |  | **Server.** Name by which ssh knows the machine that runs the job; kept with the project. |
| `sionna_rt` | "2.2.1+weber.6" |  | **Oldest engine.** The oldest engine that may run the job: the same version of Sionna RT, and the same or a later weber number. |
| `checkpoint_s` | 300 | from 10 s | **Time between safe points.** Work that a stop may lose at most, about. |
| `progress_s` | 300 | from 1 s | **Time between summary lines.** How often a run writes down how far it is. |
<!-- end -->

## Scene and materials

Give either `scene.file` or the scene of a site.

<!-- generated: fields scene library_version material_overrides foliage -->
| Field | Default | Values | Meaning |
|---|---|---|---|
| `scene.version` | – |  | **Version of the scene.** Which export of the site's scene to use. |
| `scene.file` | – |  | **Scene file.** A scene of Sionna itself, such as simple_street_canyon, or an XML file, instead of a scene of the site; its surfaces keep their own materials. |
| `scene.detail` | "simple" | "simple", "full" | **Mesh detail.** How finely the scene is drawn. Simple leaves out features near or below a wavelength. |
| `scene.clutter` | true |  | **Street furniture.** Metal posts, signs and the like stand in the scene. |
| `scene.rt_dir` | "rt" |  | **Variant of the meshes.** The folder of the scene that holds the meshes for ray tracing. |
| `library_version` | 4 | 1 to 99 | **Material library.** Version of the library that gives every material its properties. |
| `material_overrides` | – |  | **Changed materials.** Materials of the library that this run takes with other properties, such as {"brick_wall": {"scattering": {"S": 0.4, "K_x": 0.3, "pattern": "lambertian"}}}. A property given here replaces the whole of the library's. |
| `foliage.model` | – | "crowns" (weaken the paths that cross them) | **Tree crowns.** Tree crowns weaken every path that crosses them. |
| `foliage.season` | "leaf" | "leaf" (in leaf), "bare" (bare branches) | **Season of the trees.** Trees in leaf, or bare branches in winter. |
| `foliage.db_per_m` | – | 0 to 10 dB/m | **Loss per metre inside crowns.** Left out, 1.3 in leaf and 1.1 bare up to 7 GHz, and in leaf 1.8 at 15 and 2.7 at 28 GHz. |
| `foliage.max_db` | – | 0 to 60 dB | **Loss in crowns, at most.** The most a path can lose in crowns, however many it crosses. Left out, 20, and 30 above 10 GHz. |
| `foliage.crowns` | – |  | **File with the crowns.** Relative to the site folder, or to the current one where the scene is not the site's; left out, crowns.json beside the scene's radio mesh. |
<!-- end -->

<!-- generated: fields buildings -->
| Field | Default | Values | Meaning |
|---|---|---|---|
| `buildings.high_loss_share` | 0.5 | 0 to 1 | **Buildings with high-loss walls.** The share of the buildings whose outer walls let little through, as with coated glass; at 3.5 GHz 27.5 dB are lost there, and 12.7 dB at the others (3GPP TR 38.901). |
| `buildings.walls` | – |  | **Walls of single buildings.** Buildings by name with the kind of their walls, such as {"North / teaching": "high_loss"}; the kinds are low_loss and high_loss. The share holds for the others. |
| `buildings.seed` | 0 | from 0 | **Draw of the buildings.** Another number gives other buildings high-loss walls, and other differences from room to room. |
| `buildings.storey_m` | 3 | 2.2 to 8 m | **Height of a storey.** The floors of all buildings lie this far apart; 3 m in 3GPP TR 38.901. |
| `buildings.spread` | true |  | **Differences from room to room.** The loss differs from place to place by 4.4 dB (low loss) or 6.5 dB (high loss), as in 3GPP TR 38.901, and is alike within 7 m. |
<!-- end -->

`"buildings": {}` is enough to let waves into the buildings of the site, with all defaults. Without the field they are closed, and `check` refuses users inside. [Propagation](propagation.md#users-inside-buildings) says what the walls do.

`material_overrides` changes entries of the material library for this job alone. The names are those of the library (`src/sionna/rt/sim/propagation/library/`), and `check` refuses others. A property that is given replaces the whole of the library's, so `scattering` needs all its parts.

## Stations and users

Users of a still scene come from a file (`probes`) or are placed by hand (`points`). A point is `[x, y, z]`, or a place on a floor: `{"building": "North / teaching", "floor": 3, "at": [30, 170]}`, with `height_m` above the floor, 1.5 if left out. Users of a moving scene belong to its world.

<!-- generated: fields stations stations_file probes points part max_users world ues -->
| Field | Default | Values | Meaning |
|---|---|---|---|
| `stations` | – |  | **Stations.** Stations that transmit: names of the layout, or {name, position, azimuth_deg, downtilt_deg} for a moved or new one; left out, all of the layout. With "sectors": 3 a station has three panels, the first at azimuth_deg and the others 120 degrees further each, which are stations of their own in the run. |
| `stations_file` | – |  | **Stations file.** File with the stations, instead of the site's own. *Moving scenes only.* |
| `probes` | – |  | **Users file.** File with the users of a still scene. *Still scenes only.* |
| `points` | – |  | **Users placed by hand.** Users placed by hand, [x, y, z] in metres each, or {building, floor, at: [x, y]}, instead of a file; every one is traced to every station. *Still scenes only.* |
| `part` | – |  | **Part of the users.** [k, n]: only every n-th user of each station, from the k-th on. *Still scenes only.* |
| `max_users` | – | from 1 | **Users per station, at most.** Of the users in the file, only so many of each station. *Still scenes only.* |
| `world.kind` | "generated" | "generated", "tracks", "static" | **Movement.** Where the movement comes from: a generated world of the site, or straight tracks given in the job. *Moving scenes only.* |
| `world.id` | – |  | **World.** The world: who moves where. *Moving scenes only.* |
| `world.ue_orientation` | "random" | "random" (any way), "heading" (facing ahead) | **Orientation of the phones.** Drawn once per user, or along their way. It is put on after the tracing and changes no path. *Moving scenes only.* |
| `ues` | – |  | **Users with links.** Users of the world that get links; the others stay in the scene as bodies. Left out, all. *Moving scenes only.* |
<!-- end -->

A world of the kind `tracks` lists straight walks: `{"kind": "tracks", "tracks": [{"ue": 0, "start": [0, 0, 1.5], "end": [20, 0, 1.5], "speed": 1.4}]}`. A user may also have `t0_ms`, the time at which it starts to walk.

## Band and antennas

The antennas are used for the figures and the check of a run. Another choice can be made at any time later, except for one: the diffuse pass is traced for the polarisation and orientation of the station and holds only for them.

<!-- generated: fields system -->
| Field | Default | Values | Meaning |
|---|---|---|---|
| `system.carrier_hz` | 3.5e+09 | 1e+08 to 1e+11 Hz | **Carrier.** Materials have values of their own at 2.6, 3.5, 4.9, 7, 15 and 28 GHz; the last two are rough. Any other carrier takes what lies nearest. |
| `system.num_prb` | 106 | 1 to 275 | **Resource blocks.** Width of the band; 106 at 15 kHz are 20 MHz. |
| `system.scs_hz` | 1.5e+04 | 1.5e+04, 3e+04, 6e+04, 1.2e+05 Hz | **Subcarrier spacing.** A resource block has 12 subcarriers. |
| `system.rbg_size` | 8 | 1 to 32 | **Resource blocks per group.** The grid on which channels are given. |
| `system.panel.num_rows` | 4 | 1 to 64 | **Rows of the panel.** Elements above each other at a station. |
| `system.panel.num_cols` | 8 | 1 to 64 | **Columns of the panel.** Elements side by side at a station. |
| `system.panel.vertical_spacing` | 0.5 | 0.01 to 10 wavelengths | **Row spacing of the panel.** Distance between two rows. |
| `system.panel.horizontal_spacing` | 0.5 | 0.01 to 10 wavelengths | **Column spacing of the panel.** Distance between two columns. |
| `system.panel.pattern` | "tr38901" | "iso", "dipole", "hw_dipole", "tr38901" | **Elements of the panel.** How each element radiates: alike in all directions (iso), as a dipole, or as 3GPP TR 38.901 says. |
| `system.panel.polarization` | "cross" | "V" (vertical), "H" (horizontal), "VH" (vertical and horizontal), "cross" (a pair at 45 degrees either way) | **Polarisation of the panel.** Diffuse paths keep the polarisation and orientation they were traced with; all other paths take any antenna afterwards. |
| `system.ue.pattern` | "iso" | "iso", "dipole", "hw_dipole", "tr38901" | **User's antenna.** How it receives, with the same choices as the elements of the panel. |
| `system.ue.polarization` | "cross" | "V" (vertical), "H" (horizontal), "VH" (vertical and horizontal), "cross" (a pair at 45 degrees either way) | **Polarisation of the user's antenna.** Put on after the tracing, to every path. |
| `system.ue.num_rows` | 1 | 1 to 16 | **Rows of the user's antenna.** Put on after the tracing. One element unless you say otherwise; Explore and Export take any antenna later. |
| `system.ue.num_cols` | 1 | 1 to 16 | **Columns of the user's antenna.** Put on after the tracing. One element unless you say otherwise; Explore and Export take any antenna later. |
| `system.ue.vertical_spacing` | 0.5 | 0.01 to 10 wavelengths | **Row spacing of the user's antenna.** Put on after the tracing. One element unless you say otherwise; Explore and Export take any antenna later. |
| `system.ue.horizontal_spacing` | 0.5 | 0.01 to 10 wavelengths | **Column spacing of the user's antenna.** Put on after the tracing. One element unless you say otherwise; Explore and Export take any antenna later. |
<!-- end -->

## Time

<!-- generated: fields window solve_ms discovery_ms launch_max launch_new_share vary_seed diffuse_discovery_ms lookahead_ms keep_ms block_ms blockage -->
| Field | Default | Values | Meaning |
|---|---|---|---|
| `window.start_ms` | 0 | from 0 ms | **Start.** Where the simulated time begins in the world. *Moving scenes only.* |
| `window.stop_ms` | 1000 | from 1 ms | **End.** Where the simulated time ends. *Moving scenes only.* |
| `solve_ms` | 1 | from 0.05 ms | **Time step.** Time step of the channel: every known path is solved this often. An export can take a coarser step, not a finer one. *Moving scenes only.* |
| `discovery_ms` | 10 | from 1 ms | **Time between launches.** How often rays look for new paths; this decides most of the running time. *Moving scenes only.* |
| `launch_max` | 1 | 1 to 16 | **Launches at one time, at most.** While a launch still finds much that is new, another one with other rays follows it. Up to 4 at one time miss an eighth less power than one, for more than twice the launching time; launches from the users help much more. *Moving scenes only.* |
| `launch_new_share` | 0.03 | 0 to 0.99 | **New power that calls for another launch.** A launch from a station or a user is repeated while it gives some link more than this share of its power through new paths, up to the number of launches allowed. |
| `vary_seed` | true |  | **New rays at every launch.** Send other rays at every launch, so that one finds what another misses. *Moving scenes only.* |
| `diffuse_discovery_ms` | 20 | from 1 ms | **Time between launches for diffuse paths.** How often rays look for surfaces that scatter. *Moving scenes only.* |
| `lookahead_ms` | 200 | from 0 ms | **How far launches run ahead.** Rays look for paths this long before they are solved, so a path that one launch misses is filled in from a later one. *Moving scenes only.* |
| `keep_ms` | 1000 | from 0 ms | **How long a path stays in use.** A path stays in use this long after a launch last found it. *Moving scenes only.* |
| `block_ms` | 500 | from 1 ms | **Simulated time per file.** The run is stored in files of this length. *Moving scenes only.* |
| `blockage` | "cut" | "cut" (block the path at once), "knife_edge" (weaken it gradually) | **People and cars in the way.** Blocked at once, a path ends when a body touches it. Weakened gradually, it fades as the body comes closer, since waves bend around the body (3GPP TR 38.901, model B), and solving takes 1.8 times as long. *Moving scenes only.* |
<!-- end -->

`diffuse_discovery_ms`, `lookahead_ms` and `block_ms` must be multiples of `discovery_ms`, and `preview_ms` one of `diffuse_discovery_ms`. `describe --fit` moves them to values that fit.

## Passes

A job makes the passes that it contains. [How it works](how_it_works.md) explains what each is for.

<!-- generated: fields pass1 -->
| Field | Default | Values | Meaning |
|---|---|---|---|
| `pass1.max_depth` | 6 | 0 to 12 | **Bounces along a path, at most.** Reflections, diffractions and the like along one path at most. |
| `pass1.samples_per_src` | 2.56e+08 | 1000 to 4e+09 rays | **Rays per launch.** Rays per station and launch. |
| `pass1.max_num_paths_per_src` | 1e+06 | from 1000 | **Room for main paths.** Room for candidate paths; the engine enlarges it when it fills. |
| `pass1.los` | true |  | **Line of sight.** The straight path from station to user. It costs no time. |
| `pass1.specular_reflection` | true |  | **Specular reflection.** Mirror-like reflections off walls, ground and bodies. Without them, finding paths takes a third of the time. |
| `pass1.diffuse_reflection` | false |  | **Diffuse scattering, main paths.** Rough walls scatter a part of every wave in all directions. |
| `pass1.refraction` | false |  | **Transmission, main paths.** Paths go through surfaces with the loss of a thin sheet. |
| `pass1.diffraction` | true |  | **Diffraction.** Waves bend around the edges of buildings, and users in the shadow live on these paths. Without them, finding paths takes about 60 % of the time. |
| `pass1.edge_diffraction` | false |  | **Diffraction at free edges, main paths.** Waves bend also around the free edges of single sheets. |
| `pass1.diffraction_lit_region` | true |  | **Diffraction in the light, main paths.** Diffraction also where the edge does not hide the station. |
| `pass1.seed` | 7 | from 0 | **Start of the random rays for main paths.** Another number gives other rays. |
| `pass1.seeds` | – |  | **Several launches, by their random starts.** Launches with these starts of the random rays, whose main paths are put together: [7, 8] launches twice and misses less. *Still scenes only.* |
<!-- end -->

<!-- generated: fields pass2 -->
| Field | Default | Values | Meaning |
|---|---|---|---|
| `pass2.max_depth` | 3 | 0 to 12 | **Bounces along a diffuse path, at most.** Reflections, diffractions and the like along one path at most. |
| `pass2.samples_per_src` | 4e+06 | 1000 to 4e+09 rays | **Rays per launch for diffuse paths.** Rays per station and launch. |
| `pass2.max_num_paths_per_src` | 2e+06 | from 1000 | **Room for diffuse paths.** Room for candidate paths; the engine enlarges it when it fills. |
| `pass2.los` | false |  | **Line of sight, diffuse paths.** The straight path from station to user. |
| `pass2.specular_reflection` | true |  | **Specular reflection, diffuse paths.** Mirror-like reflections off walls, ground and bodies. |
| `pass2.diffuse_reflection` | true |  | **Diffuse scattering.** Rough walls scatter a part of every wave in all directions: it adds little in the open and much in the shadow. It takes about a third of a run. |
| `pass2.refraction` | false |  | **Transmission, diffuse paths.** Paths go through surfaces with the loss of a thin sheet. |
| `pass2.diffraction` | false |  | **Diffraction, diffuse paths.** Waves bend around the edges of buildings. |
| `pass2.edge_diffraction` | false |  | **Diffraction at free edges, diffuse paths.** Waves bend also around the free edges of single sheets. |
| `pass2.diffraction_lit_region` | true |  | **Diffraction in the light, diffuse paths.** Diffraction also where the edge does not hide the station. |
| `pass2.specular_suffixes` | true |  | **Mirrors after the last scattering.** Keep all paths that reach the user over a mirror after their last diffuse reflection, each weighted by the chance to find it. Stores about 40 % more scatterers. |
| `pass2.seed` | 7 | from 0 | **Start of the random rays for diffuse paths.** Another number gives other rays. |
<!-- end -->

<!-- generated: fields pass3 -->
| Field | Default | Values | Meaning |
|---|---|---|---|
| `pass3.max_depth` | 5 | 0 to 12 | **Bounces along a path through glass, at most.** Reflections, diffractions and the like along one path at most. |
| `pass3.samples_per_src` | 2.56e+08 | 1000 to 4e+09 rays | **Rays per launch for paths through glass.** Rays per station and launch. |
| `pass3.max_num_paths_per_src` | 1e+06 | from 1000 | **Room for paths through glass.** Room for candidate paths; the engine enlarges it when it fills. |
| `pass3.los` | true |  | **Line of sight, paths through glass.** The straight path from station to user. |
| `pass3.specular_reflection` | true |  | **Specular reflection, paths through glass.** Mirror-like reflections off walls, ground and bodies. |
| `pass3.diffuse_reflection` | false |  | **Diffuse scattering, paths through glass.** Rough walls scatter a part of every wave in all directions. |
| `pass3.refraction` | true |  | **Transmission through glass.** Paths through thin panes, of bus shelters or vehicles, at the loss of the glass. It makes a run about 30 % longer. |
| `pass3.diffraction` | true |  | **Diffraction, paths through glass.** Waves bend around the edges of buildings. |
| `pass3.edge_diffraction` | false |  | **Diffraction at free edges, paths through glass.** Waves bend also around the free edges of single sheets. |
| `pass3.diffraction_lit_region` | true |  | **Diffraction in the light, paths through glass.** Diffraction also where the edge does not hide the station. |
| `pass3.seed` | 7 | from 0 | **Start of the random rays for paths through glass.** Another number gives other rays. |
| `pass3.transmit_entries` | – | "glass_shelter" (panes of bus shelters), "vehicle_glass" (windows of vehicles), "vehicle_film_glass" (windows of vehicles with a film against the sun) | **Panes that let waves through.** Thin panes that paths may cross, of the scene or of moving vehicles. |
<!-- end -->

## Rarely changed

What is stored for viewing, and when a launch of rays is repeated because it may have lost paths:

<!-- generated: fields preview_ms preview_top preview_diffuse_share preview_diffuse_min preview_diffuse_max diffuse_batch miss_alarm guard vertex_top pack diffraction_sampling_probability -->
| Field | Default | Values | Meaning |
|---|---|---|---|
| `preview_ms` | 100 | from 1 ms | **Time between previews.** How often the strongest paths are kept with their points, for viewing. *Moving scenes only.* |
| `preview_top` | 500 | from 1 | **Paths in a preview.** The strongest paths of a link that a preview keeps, of each kind. *Moving scenes only.* |
| `preview_diffuse_share` | 0.999 | 0 to 1 | **Diffuse power in a preview.** A preview keeps diffuse paths up to this share of a link's power. *Moving scenes only.* |
| `preview_diffuse_min` | 100 | from 0 | **Diffuse paths in a preview, at least.** It keeps at least so many diffuse paths, whatever their power. *Moving scenes only.* |
| `preview_diffuse_max` | 5000 | from 1 | **Diffuse paths in a preview, at most.** It keeps at most so many diffuse paths. *Moving scenes only.* |
| `diffuse_batch` | 4 | 1 to 64 | **Users per launch for diffuse paths.** Fewer users need less GPU memory. *Moving scenes only.* |
| `miss_alarm` | 0.01 | 0 to 1 | **Alarm from this share of late power.** Share of a link's power found too late from which the monitor raises an alarm. *Moving scenes only.* |
| `guard.batch` | 8 | 1 to 64 | **Users per launch.** Users per launch to begin with; fewer need less GPU memory. |
| `guard.max_paths` | 8e+06 | 1000 to 1e+08 | **Candidates per launch, at most.** A launch that finds more is repeated for half of the users at a time. |
| `vertex_top.pass1` | – | from 0 | **Main paths stored with their points.** The strongest main paths of a link that keep their points, for viewing; left out, all. *Still scenes only.* |
| `vertex_top.pass2` | 2000 | from 0 | **Diffuse paths stored with their points.** The strongest diffuse paths of a link that keep their points, for viewing; left out, all. *Still scenes only.* |
| `vertex_top.pass3` | – | from 0 | **Paths through glass stored with their points.** The strongest paths through glass of a link that keep their points, for viewing; left out, all. *Still scenes only.* |
| `pack.pass2` | "compact" | "compact" (compact), null (as they were traced) | **Storage of diffuse paths.** Compact takes a third of the space. *Still scenes only.* |
| `diffraction_sampling_probability` | 0.5 | 0 to 1 | **Rays that go around an edge.** Of the rays that meet an edge, the share that goes on from it as a diffracted wave; the others are reflected. Sionna's own value is 0.2. |
<!-- end -->
