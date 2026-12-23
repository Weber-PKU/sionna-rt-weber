# Parameters: what to choose

The defaults are the settings we use ourselves. They were settled by measurements on one site, a university campus at 3.5 GHz with stations 10 m high, and [Lessons](lessons.md) gives the evidence (cited as L and a number). Another kind of place or band should keep the reasoning and measure the values again.

## The few choices that matter

**Time step of the channel, `solve_ms`.** The channel is exact at every solved instant and unknown in between, because paths switch on and off within a millisecond (L69). Choose the finest step you will use: 1 ms for slots at 15 kHz subcarrier spacing, 0.5 ms at 30 kHz, 0.25 ms at 60 kHz. A finer step costs little. Solving every 0.5 ms instead of every 1 ms adds about a sixth to the time and a quarter to the disk.

**How often rays look for new paths, `discovery_ms`, `user_launches` and `launch_max`.** Launching takes most of the time, so these fields decide what a run costs. One launch from every station every 10 ms and up to two from every user every 100 ms are the defaults, and will do for most studies. Users in line of sight then miss about 1 % of their power. Users in the shadow live on diffracted paths that a launch finds by chance: they miss 7 % in the median, and 20 % in the worst twentieth. Without the launches from the users it would be 20 % and 45 % (L91). If users in the shadow are what you study, set `user_launches` to 4. That is far better spent than on more launches from the stations: `launch_max` 4 more than doubles the launching time and gains less than the first launch from each user.

**Rays for edges, `diffraction_sampling_probability`.** Of the rays that meet an edge, half go on from it as diffracted waves, and the others are reflected. With 0.2, Sionna's own value, links miss twice as much in the median and the run takes just as long. With 0.7, reflections begin to get lost (L90).

**Number of rays, `pass1.samples_per_src`.** Do not save here. A quarter of the rays misses more than ten times the power and saves only a third of the time (L65).

**Interactions along a path, `pass1.max_depth`.** Links in the shadow live on paths with five interactions. Six suffice, and a seventh changed nothing (L26, L29).

**The diffuse pass.** Rough walls scatter a part of every wave. This adds little to a link with line of sight and much to one in the shadow that is seen at a steep angle from the panel (L31). It is one random realisation: its power and statistics converge, its single values do not (L32). Leave it out with `"pass2": null` if you only need the strong paths.

**Fast cars.** Nothing in the engine is tied to a speed, but our defaults were tried on a campus where cars drive at most 20 km/h. At 60 km/h a car moves 17 cm between two launches instead of 6 cm, so paths off it live shorter and are missed more often. `discovery_ms` 5 or less brings it back near what we tested. Diffuse points on the car are held for `diffuse_discovery_ms`, 33 cm at the default of 20. At 3.5 GHz the Doppler shift of a user at 60 km/h is 195 Hz, well within the 500 Hz that a step of 1 ms can tell apart. A wave off another car that comes the other way at 60 km/h reaches 580 Hz, so take `solve_ms` 0.5 where such paths matter. (Calculated, not measured.)

**Buildings and cars.** Users inside need `buildings` in the job. Half of the buildings with high-loss walls is a common assumption, and it decides much: the two kinds differ by 15 dB. A place with many old houses has fewer ([Propagation](propagation.md#users-inside-buildings)).

**Trees and bodies.** In a summer scene with trees, turn `foliage` on, as the viewer does by itself for a scene that comes with crowns. It moved one user in four to another station (L73). `blockage: knife_edge` lets bodies fade a path instead of cutting it (L71). [Propagation](propagation.md) tells more.

## Recommended ranges

`check` and `describe` warn about values in the column *Risky*.

<!-- generated: ranges -->
| Field | Default | Recommended | Risky | Why |
|---|---|---|---|---|
| `solve_ms` | 1 ms | 0.125 to 1 |  | Time step of the channel: every known path is solved this often. An export can take a coarser step, not a finer one. |
| `discovery_ms` | 10 ms | 5 to 10 | above 20 | Paths that are strong for a moment, mostly off moving bodies, are missed or found late. |
| `launch_max` | 1  | 1 to 4 |  | While a launch still finds much that is new, another one with other rays follows it. Up to 4 at one time miss an eighth less power than one, for more than twice the launching time; launches from the users help much more. |
| `user_launches` | 2  | 1 to 4 | below 1 | Links in the shadow then miss about a fifth of their power in the median, and paths near people and trees are missing in the open as well. |
| `vary_seed` | true  |  | false | Every launch then sends the same rays, so what one misses all miss: about half the power of a link in the worst cases. |
| `diffuse_discovery_ms` | 20 ms | 10 to 20 | above 50 | Scatterers on moving bodies are known at a launch only and are held until the next one. |
| `lookahead_ms` | 200 ms | 100 to 300 | below 100 | Short-lived paths off moving bodies are then missing at their beginning. |
| `keep_ms` | 1000 ms | 500 to 2000 | below 200 | Weak paths that few launches hit drop out in between. |
| `checkpoint_s` | 300 s | 60 to 900 |  | Work that a stop may lose at most, about. |
| `progress_s` | 300 s | 60 to 900 |  | How often a run writes down how far it is. |
| `pass1.max_depth` | 6  | 5 to 6 | below 5 | Links in the shadow of buildings lose paths they depend on. |
| `pass1.samples_per_src` | 2.56e+08 rays | 2.56e+08 | below 2.56e+08 | Fewer rays miss much more power and save little time. |
| `pass1.los` | true  |  | false | Links in the open lose their strongest path. |
| `pass1.specular_reflection` | true  |  | false | All reflected paths are missing. |
| `pass1.diffraction` | true  |  | false | Links in the shadow of buildings lose most of their power. |
| `pass2.max_depth` | 3  | 3 | below 2 | Diffuse power is then underestimated. |
| `pass2.samples_per_src` | 4e+06 rays | 4e+06 | below 1e+06 | The diffuse field becomes a few strong samples. |
| `pass2.specular_suffixes` | true  |  | false | About a third of the diffuse power is missing: 1.5 dB in the median, up to 6 dB on single links. |
| `pass3.max_depth` | 5  | 4 to 6 | below 3 | Paths that cross a pane and reflect afterwards are missing. |
| `pass3.samples_per_src` | 2.56e+08 rays | 2.56e+08 | below 2.56e+08 | Fewer rays miss much more power and save little time. |
| `foliage.db_per_m` | – dB/m | 0.9 to 1.8 |  | Measured trees differ by a factor of two, so results that hang on one tree are uncertain by several dB. |
| `foliage.max_db` | 20 dB | 15 to 30 |  | Higher values cut links behind rows of trees that waves around the crowns would keep alive. |
| `buildings.storey_m` | 3 m | 2.8 to 4.5 |  | The floors of all buildings lie this far apart; 3 m in 3GPP TR 38.901. |
| `diffraction_sampling_probability` | 0.5  | 0.5 | below 0.35 | Links in the shadow then miss up to twice as much of their power, and no time is saved. |
<!-- end -->

## Scene and system

| Choice | Value | Why |
|---|---|---|
| Mesh | without features smaller than about a wavelength | the theory of diffraction does not hold for them, and window reveals doubled the delay spread (L27) |
| Buildings | closed shells whose walls and roofs share their edges | waves diffract only at an edge that two faces share (L10, L23) |
| Tree trunks | prisms with 12 sides | within 0.4 dB of a round trunk; 6 sides are far too weak, 24 glint (L46) |
| Lossy walls and ground | 1 m thick | a real wall is not uniform enough to resonate as the slab formula says (L19) |
| Facades | scattering coefficient 0.3 (published: 0.2 to 0.4) | matters less than which random realisation one gets (L33) |
| Stations | 10 m high, tilted by 10.3 degrees | 3GPP TR 38.901, urban microcell |
| Users | 1.5 m high, at least 10 m from a station | the same |
| Band | 106 resource blocks at 15 kHz, 20 MHz | 3GPP TS 38.101-1, table 5.3.2-1 |
| Resource block groups | 8 blocks | 3GPP TS 38.214, table 5.1.2.2.1-1 |

## Time and disk

`describe` counts launches, solutions and previews, and multiplies them by what each took on one RTX 4090. Take the result as good to about a third. Some orders of magnitude, with recommended settings:

| Job | Time | Disk |
|---|---|---|
| 4 users on one of Sionna's scenes | seconds | under 1 MB |
| 32 links of a campus | half a minute | 50 MB |
| 0.2 s, 3 stations, 4 users, 100 moving bodies | 2 minutes | 45 MB |
| 1 s, 4 stations, 8 users, 100 moving bodies | 24 minutes | 320 MB |
| 8 s of the same | 3.5 hours | 2.2 GB |

More than 8 users per station need a second launch each time.
