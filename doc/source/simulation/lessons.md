# Lessons

What measurements taught us, each with the evidence and how much it rests on. The numbers (L5) are cited in the code and in this manual and never change; missing ones concerned our own computers or comparisons of no general use.

Unless a line says otherwise, the evidence comes from one site, a university campus with four stations 10 m high, at 3.5 GHz. *Median* and *worst twentieth* (p95) are taken over links, and NMSE is the error of a channel relative to its energy. The scripts behind the numbers are in the history of this repository, in [`rtflow/tools` at 492f13f](https://github.com/Weber-PKU/sionna-rt-weber/tree/492f13f/rtflow/tools).

## Is the ray tracer right?

**L38, L42 · Upstream Sionna RT 2.2.1 is wrong at edges.** At a metal corner it misses the theory by -20 dB NMSE, with up to 8 dB at the reflection boundary. Behind edges wider than 90 degrees, such as those of a tree trunk, it finds no path at all. This build carries the fixes and reaches -43 to -47 dB, also for lossy walls. *Do not mix versions within one study, and test diffraction after every upgrade.*

**L43, L44 · What remains.** For lossy walls, swapping station and user changes the diffracted field by -9 to -28 dB NMSE, because both reflection coefficients are taken at the angle of the arriving wave. Trace from the station. Behind very flat edges (150 degrees and more) the horizontal polarisation misses the theory by -25 to -37 dB in the light, and not in the shadow.

**L47 · Transmission is exactly the slab formula of ITU-R P.2040,** within 0.011 dB and 0.07 degrees. A pane therefore needs its real thickness, and one material that is right for both reflection and transmission. A material fitted to reflection alone transmitted up to 3.7 dB wrong.

**L52 · Doppler shifts off moving bodies are right,** within 0.003 Hz at 126 Hz for reflection and diffraction. A body has one velocity, so rotation gives none.

**L25, L45, L60 · Some paths come twice.** Sionna returns copies of some reflections and diffractions. They carried at most 1.4 % of the power, but distorted channels by up to +1.5 dB NMSE, because they lay in the beam. The engine removes them. A reference made with `Paths.cfr` must do so first.

**L86 · Compare floating-point values with a tolerance, not on a grid.** Copies were once recognised by rounded values. Two values that differ only by rounding can fall into two cells, and an older run held 590 paths twice at 41 instants. One such pair changed a link by 1 dB for two milliseconds. Copies now count as one path when delay, directions and field agree within 0.5 ps, 3e-4 and 1 %. In 69,594 launched paths, all copies lay well inside these limits and other paths well outside.

**L5 · Paths are lost silently when buffers fill.** All users of a launch share one buffer, and candidates beyond it are dropped. With 1 % of the hash table in use, up to 1.4 % of the paths were missing, and which ones depended on chance. This build compares whole keys instead, so the table loses none, and it counts every candidate, so the engine repeats exactly those launches that did not fit. On our reference job it found every one of the 43,246 chains known before and 23 more. One of these, a diffraction at a pedestrian with 1.9 % of a link's power, had been missed by all 21 launches: two paths that share a place in the table meet there every time, so such a loss does not average out. A launch to 8 users now takes 1.1 s instead of 4.5 s. *Expect single links to differ by up to 1 dB from runs made before weber.4. The new value is the better one.*

**L7 · Keep one reference delay per link.** With `normalize_delays=True`, Sionna resets the phase of a link at every call, and channels of successive instants jump by 2.4 to 2.9 rad. Our channels use absolute delays.

**L3 · Set every mechanism explicitly.** Sionna's solvers have refraction on by default.

## Scene and materials

**L10, L23 · A wave bends only around an edge that two faces of one mesh share.** Roofs in another material than their walls, or faces that meet without sharing corners, diffract nothing. Joining them gave the campus 5.7 km of edges where it had almost none.

**L27 · Leave out what is smaller than a wavelength.** Window reveals of 12 cm doubled the delay spread with line of sight (63 against 36 ns). The theory of diffraction holds for faces much larger than a wavelength, so the finer model was not the better one.

**L8, L9, L21 · Keep refraction off for buildings.** Our buildings are hollow. Going in and out of one costs 13 dB in the model and at least 35 dB in reality.

**L22 · A station at 10 m does not reach enclosed courtyards.** Nearly all points without any path lay in three of them. Decide whether such places belong to your users.

**L19 · Give lossy walls and ground a thickness of 1 m.** The slab formula lets a wall of 24 cm resonate, by 2.5 dB either way within 2 cm. A real wall is not that uniform, and the average over thicknesses is the value of a very thick one.

**L11, L20 · Glass does resonate.** Its reflection goes from -3.8 dB at 12 mm to almost nothing at 17 mm. Take thicknesses from real windows. Double glazing cannot be one slab; fit its reflected power, not its decibels.

**L37, L46 · Model trunks with 12 sides, as living wood.** Living wood reflects 11 dB more than the dry timber of the ITU table. Against an exact cylinder, 12 or 16 sides are within 0.4 dB; 6 are far too weak, and with 24 up to a quarter of the angles glint.

**L49, L50 · A thin object also shadows.** A bus shelter changed links 335 m away, because it stood in their ground reflections.

## Rays, depth and passes

**L17, L65 · Do not save rays.** A quarter of the rays (6.4e7) takes two thirds of the time and leaves 71 % of the links with more than 1 % of their power missing, against 23 % with 2.56e8.

**L26, L29 · Depth 6.** With line of sight, three and more interactions carry under 1 %. In the shadow, for one user in ten, paths with five interactions carried over 35 %. Depth 7 changed nothing.

**L16, L67 · Antennas can be put on afterwards, except for diffuse paths.** Reflection, diffraction and transmission are linear in the field that is sent, diffuse scattering in Sionna is not. A diffuse pass traced for other ports errs by up to 16 %. Every pass must be used with the orientation it was traced with; mixing them up cost -22 dB at a tilt of 10 degrees.

**L83 · Give users two crossed antennas.** One linear antenna can miss a path completely: it takes the squared cosine of the angle between its own direction and that of the arriving field. Two crossed ones took 46 % and 54 % of the strongest reflection of one of our links. *With a single antenna, compare several orientations before you read anything into the power of one link.*

**L48 · Transmission needs a pass of its own.** With refraction on, rays split at every surface, and the other paths are found less completely: for one user only 83 % of the power.

**L24, L28 · Judge the number of rays with other rays.** Two runs with the same seed find the same paths and agree, whatever they both miss.

**L18, L32 · The diffuse pass is one random realisation.** With another seed, its channel correlates at 0.4 to 0.5 with the first. Its power agrees within 0.6 dB. Trust its statistics, not its single values.

**L31, L33, L34 · Diffuse scattering matters in the shadow and at steep angles.** It carried 5 % of the channel of a shadowed user in the median, and 66 % in the worst tenth. The scattering coefficient of facades (0.2 to 0.4 in the literature) changes less than another seed does. Depth 3 is enough.

**L82 · Upstream loses a third of the diffuse power.** Of all diffuse paths that reach a user over the same mirror it keeps only one. Keeping all, each weighted by its chance, adds 1.5 dB of diffuse power in the median and up to 6 dB on single links. The loss showed when links were traced backwards: paths with a mirror before the rough point held 33 % of the diffuse power, those with one after it 0.1 %, although they are the same paths seen from the other end. *Leave `pass2.specular_suffixes` on, and do not mix runs with and without it.* (32 links, two seeds.)

**L89 · To weight a rare path, count the rays until it is found.** One ray in 13,000 meets a mirror of 25 cm that is 10 m away, and paths over it must be divided by that chance. Estimated from the hits among 4096 rays, the weight left 28 % of the power, because most rough points had no hit at all. Counting the rays up to the fourth hit instead gives 100 %, within a scatter of 3 %. *Test a weight where the chance is far below one over the number of trials.*

**L39 · Store it packed, and whole.** Leaving out the weakest 0.01 % of its power distorted some links by -23 dB, because the antenna weighs paths by up to 30 dB.

**L36 · Compare settings user by user.** Medians over 75 users scatter by 1 dB by themselves. The median of the differences does not.

**L30, L55, L68 · Two runs of one job are almost the same, not exactly.** Launches run in parallel, and their order decides which of a few weak paths is lost. Compare channels rather than files, with two runs of the old code as the yardstick: `compare --repeat`. Two still runs of 32 links differed by up to 0.1 % of a link's power, and by -27 dB NMSE in the worst twentieth.

## Moving scenes

**L56 · Solving known chains reproduces a launch, at a twentieth of its cost.** Over 3,900 instants, the launched power that was not reproduced had a median of 1e-7. Delays agreed within 3e-12 s.

**L57, L59, L69 · Channels cannot be interpolated between two solutions.** Paths switch on and off in no time. For the channel in the middle of two solutions 1 ms apart, the error is -54 dB in the median but above -14 dB in one case of a hundred. Solve at the finest step you will use. What switches is mostly reflections off moving bodies (47 % of the changes above 1 %) and reflection points that leave their wall (42 %). Bodies that block a path are 12 %.

**L64, L70 · What launches miss is chance, and it is in the shadow.** This table says what share of a link's power is missing. It was judged by 492 other launches, over 252 links and times of a crowd, with the old share of 0.2 for edges (L90):

| Launches | Time for launching | Median | Mean | Worst twentieth | Worst |
|---|---|---|---|---|---|
| one every 10 ms | 1 | 1.4 % | 3.8 % | 19 % | 29 % |
| one every 10 ms, repeated while it still finds more than 3 % anew (`launch_max` 4) | 1.6 | 1.0 % | 2.7 % | 14 % | 21 % |
| one every 5 ms | 1.76 | 0.9 % | 3.0 % | 16 % | 28 % |

Nearly all of it are paths with one diffraction to users in the shadow. Users in line of sight miss under 1.7 %. *One launch every 10 ms will do for most studies; where links in the shadow matter, launch from the users (L91).* (The numbers of this lesson and of L90 count only what launches from stations can find; L91 has the whole. Earlier versions of this lesson gave smaller numbers. Their judge had been launched in the same directions and was blind to what all launches miss.)

**L91 · Launch from the users as well.** The judge of L64 was made of launches from the stations, and so was blind to what no station launch finds. A launch from the other end finds it. An edge is met only by rays that hit one of the two faces beside it, and the station may see these at a grazing angle. The back edge of a pedestrian's head, 160 m away, gets a handful of 256 million rays, while the user behind this person has it in full view. The chain is turned round and solved from the station, so it gives the station's own path. This table shows the share of a link's power that is missing at the first instant of a crowd:

| Launches in 100 ms | Launching time | All links: median, mean | In the shadow: median, mean, worst twentieth |
|---|---|---|---|
| from every station every 10 ms | 1 | 15 %, 17 % | 20 %, 24 %, 45 % |
| the same, up to 4 at one time (`launch_max` 4) | 2.2 | 13 %, 15 % | 18 %, 20 %, 39 % |
| and 1 from each user (`user_launches` 1) | 1.2 | 2.8 %, 6.2 % | 7.2 %, 10 %, 23 % |
| and up to 2, our default | 1.2 | 2.6 %, 5.5 % | 6.8 %, 8.8 %, 20 % |
| and up to 4 | 1.3 | 2.2 %, 4.8 % | 6.2 %, 7.6 %, 18 % |

Users in line of sight missed 8 % in the mean before and 1 % now. The run stores about 40 % more paths. More than half of what was missing lies on the edges of tree trunks, most of the rest on people and cars. *These are the edges where the model is least certain: a trunk is a prism with 12 sides (L46), and a body a coarse shape. Leave the launches from the users on, compare no run with them to one without, and take single diffracted paths off trunks and people as typical, not as exact.* (64 links of 16 users and 4 stations, 36 of them in the shadow, judged by 72 rounds of launches from stations and users with other rays. Times are from a shared card.)

**L90 · Let half of the rays that meet an edge go around it.** Most of the power that launches miss is diffracted. This table compares how much is missing for four values of `diffraction_sampling_probability`, each with two seeds:

| Share | Median | Mean | Worst twentieth |
|---|---|---|---|
| 0.2, Sionna's own | 1.8 / 1.8 % | 5.6 / 5.5 % | 29 / 28 % |
| 0.35 | 1.4 / 1.2 % | 3.6 / 4.8 % | 18 / 27 % |
| 0.5, our default | 0.9 / 0.9 % | 3.2 / 4.6 % | 18 / 26 % |
| 0.7 | 0.8 / 0.8 % | 2.6 / 4.7 % | 12 / 33 % |

All take the same time. With 0.5 the median is half of what it was. For the worst links the two seeds disagree, so it is only certain that the mean falls, by 16 to 43 %. With 0.7 reflections begin to get lost, 1.0 % of the power on one link. (One launch every 10 ms, 132 links and times of a crowd, judged by 492 other launches and all eight runs.)

**L92 · The number of cards does not change a run, chance does.** Given the same launches, runs on one card and on two were equal in every bit, also after kill -9 and on with other cards. Launches themselves are not repeatable: of 5,900 chains, now and then one is replaced by its neighbour, because two edges a millimetre apart count as one and the first ray decides. One such chain moved the new power of a launch from 2.9 to 3.05 %, over the limit of 3 % for another launch, and so one of two runs made it. *To test a change of the engine bit by bit, give both runs the same launches (`test/sim/engine/replay.py`).*

**L87 · One launch finds a path of 1 % about every other time.** A path over a wall, the road and the edge of a cyclist was found by 14 of 24 launches. What a run holds therefore depends on chance at the level of single weak paths. *Judge a change of settings by many links, not by one path.*

**L65 · Use other rays at every launch.** With one seed all launches miss the same paths: 5 % of the power in the median, against 0.2 %. The seed alone was not enough, though. Until weber.4 it changed what happens where a ray hits, but not the directions in which rays start. With the same directions in every launch, one launch every 10 ms missed 30 % in the worst twentieth and 55 % at worst, instead of 19 % and 29 %. `vary_seed` now turns the directions as well.

**L62 · Diffuse paths can be followed too,** if the points that the first launches hit are kept. Solved again, they give at least 99.8 % of the paths a launch finds.

**L63 · Every solution must be stored.** Keeping every second one and interpolating gave errors up to +3 dB. Rounded to 16 bits, all of them take about 5 MB per link and second.

**L53, L66 · Object numbers change from process to process.** Whatever is stored names objects by their rank in the list of names.

**L61 · Where two faces coincide, do not insist on the named one.** A third-pass path may hit the other; insisting lost 3 % of the power.

**L71 · `knife_edge` shading changes levels more than it removes jumps.** On 200 ms with 32 links, jumps above 1 dB fell from 56 to 38, and the mean path gain changed by more than 1 dB on 9 links.

**L72 · Solve all stations in one call.** A call costs as much as the work for one station, whatever its size. This and comparing paths by hash made solving three times faster.

**L80 · Most alarms about paths found too late were false** (corrects the explanation given in L64, which took them for brief reflections off people). When a reflection point slides onto the next triangle of a wall, a later launch finds a second chain for the same path. The monitor counted it as missing although the path was stored. Of 54 alarms drawn at random from an 8 s run, 4 remain when stored paths are left out: 0.4 % of the checks, not 5 %. The monitor now compares paths instead of chains. In 0.4 s of a dense crowd it raised 13 alarms in 640 checks (2 %), and all were real: diffracted paths, most with a reflection before or after, that carried up to 9 % of a link's power and that no launch had found in time.

## Trees, cars and people

All from one scene and 22 December 2026; the numbers of users are small.

**L73 · Leaves change which station serves a user in one case out of four.** Crowns that take 1.3 dB per metre weakened the strongest station of a user by 1.7 dB in the median and 8.4 dB in the worst tenth; in 19 of 80 cases another station became the strongest. With 0.9 or 1.8 dB per metre it was 16 and 21 cases, so the conclusion does not hang on the value. The delay spread did not change. *Turn `foliage` on for every study of coverage, association or handover in summer.* (16 users, 4 stations, 5 instants.)

**L74 · Bare branches take almost as much as leaves:** 1.1 against 1.3 dB per metre in measurements near 1.6 GHz, and 17 instead of 19 of 80 users at another station. A winter scene with trunks alone is too bright.

**L75 · A station must not stand inside a crown.** Two of ours did, and all their links were weaker. Trim the tree in the model, keep the station.

**L76 · Count a tree with trunk and crown, or not at all.** Our picture had 919 trees and the radio mesh 241 trunks. With all 919 crowns, 59 % of the direct paths crossed one instead of 45 %.

**L77 · The windows decide what a car takes.** 3GPP TR 38.901 gives a loss of 9 dB with a spread of 5 dB. This is the mean loss of our cars, simulated in 504 directions up to 30 degrees above the horizon:

| Windscreen, other windows | Saloon | SUV |
|---|---|---|
| plain glass all round | 2.7 dB | 2.5 dB |
| reflects heat, plain | 5.1 dB | 4.8 dB |
| film all round | 7.6 dB | 7.8 dB |
| reflects heat, film (the library's) | 9.0 dB | 9.4 dB |

Virk and Haneda measured a hatchback from 0.6 to 6 GHz and found about 3 dB with plain windows, 6.6 dB with a film and 21 dB with foil on them. So the 9 dB of the standard are a car with modern glass, not an average over all cars. An earlier model of ours lost 2.2 dB, since it had plain panes, a solid body up to the windows and no seats. The van's 7.3 dB and the others come from properties with a source each; the choice of glass within their range is ours, and it was made knowing the standard's number. *For a study with old cars, give them plain glass.*

**L78 · In a car, 10 cm in the height of the phone change the loss by 1 dB.** Held low over the lap, 30 cm above the hip, it lost 9.0 dB in the saloon, and 7.9 dB when held 10 cm higher. Just below the roof, at 1.26 m, the roof hid it from stations more than 8 degrees up, for a loss of 19 to 25 dB.

**L79 · Diffuse paths may stay out of cars.** They would bring 0.5 % of all power. Only weak links, below about -93 dB, would gain more than a tenth. (12 cars, 4 stations.) To measure this, take the glass out of the car: with refraction and diffuse reflection in one trace, the solver finds a few hundred of a million paths, and those 60 dB too weak.

**L95 · Do not trace rays through the walls of a building. Take the building away and weaken the paths.** Three ways to reach users inside, with 256 million rays per launch, for 160 links of 80 users in all ten buildings of the campus, behind low-loss walls (12.7 dB in the standard):

| | Paths per launch | Power that one launch misses, mean | Links without a path | Loss of the wall, median |
|---|---|---|---|---|
| Real walls with panes, floors and partitions | 8 | 20 % | 35 | 21.4 dB |
| A sheet with the loss of the standard, floors and partitions | 11 | 26 % | 22 | 15.7 dB |
| No building for this user, each path weakened | 1284 | 3 % | 0 | 13.3 dB |

A path through the streets already needs several bounces, and walls, floors and partitions use up those that are left. At each of them most rays are reflected. The third way needs a launch for each building, and it cannot show rooms. (Missed power is measured against two or three launches together, so it is too low for the first two.)

**L93 · The metres inside are the depth of the user, not the way of the path.** 3GPP TR 38.901 adds 0.5 dB per metre inside, with one draw of the metres for each user: 7 m in the median. We first charged every path for its own way through the building. This way is 16 to 22 m in the median, because paths come in at a slant or through a wall farther off, and users inside became 7 to 14 dB too weak. *Take a number of a standard together with the way it is drawn there.* (64 users in ten buildings, 4 stations.)

**L94 · For users inside, rays must start at both ends.** Launches from the station (S) and from the user (U) miss different paths. Share of a link's power that is missing, against five launches of each kind together:

| Launches | Median | Mean | Worst twentieth |
|---|---|---|---|
| 4 S | 7.7 % | 15 % | 70 % |
| 4 U | 7.1 % | 16 % | 49 % |
| 1 S and 2 U, a still run by default | 1.2 % | 7.0 % | 31 % |
| 2 S and 2 U | 0.7 % | 4.0 % | 20 % |
| 4 S and 2 U | 0.3 % | 1.2 % | 5 % |

A moving run launches from the stations every 10 ms and so gathers far more within its 200 ms of looking ahead. *In a still scene with users inside, launch from the stations several times: `"seeds": [7, 8, 9, 10]` in `pass1`. Leave `user_launches` on.* (26 users in nine buildings, 2 stations, 52 links, most of them out of sight.)

## Working with simulations

**L81 · Compare runs path by path only if they use the same mesh files.** A body whose triangles were written in another order has the same shape, but its edges get other names and chance finds other weak paths. In a crowd, that alone changed the channel by -24 dB NMSE for the worst twentieth, and one link in one instant by 1 % of its power. *Before you call a difference a fault, compare the checksums of the meshes.*

**L51 · Measure run times alone on a card.** Three jobs side by side made one build look 3.6 times slower than another. By itself it was 11 % faster.

**L84 · Without an NVIDIA GPU, a process may stop now and then.** On Windows with the CPU backend, 13 of 54 fresh processes ended with `jit_llvm_compile(): could not resolve symbol`, with three versions of LLVM. *Run it again; the results of a process that completes are right. For anything long use a GPU.*

**L88 · A recorded program can answer for another one.** Dr.Jit records the kernels of a function (`dr.freeze`) and runs them again for new arrays. Version 1.5.0 takes the arguments (0, 1, 1) for (0, 1, 0), so a solver went on leaving out diffraction after the setting was changed. Nor does it see what a function reads from elsewhere: after the carrier went from 3.5 to 10 GHz and back, coefficients were wrong by 38 %. This build keeps one recording for every set of constants and compares them itself. After 24 kinds of change its results equal those of a new recording to the last bit. *If you record functions of your own, change every value once and compare with a fresh process.*

**L85 · Measure frame rates of the viewer in a visible window.** A browser slows a hidden tab to 2 frames per second, where the same page reaches 200.

**L41 · Build wheels from files with LF line endings,** or the checksums of the sources differ between computers.

**L40 · The NVIDIA driver must be 570 or newer.** With 535 to 559 every trace ends with `missing implementation for PTX intrinsic optix.ptx.copysign.f32`; a patched library for these drivers is in [`weber/drjit`](https://github.com/Weber-PKU/sionna-rt-weber/blob/weber/main/weber/drjit/README.md).
