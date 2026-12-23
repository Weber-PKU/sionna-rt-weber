# How it works

A radio wave reaches a user on many ways at once: directly, off a wall, around a corner. The simulation finds these *paths*, computes how strong and how late each one arrives, and adds them up to a channel. This page explains how paths are found, how they are followed through time, and what is stored.

## Finding paths: launch rays

From the station, 256 million rays start in all directions. Each bounces through the scene, up to six times, and wherever one passes near a user it has discovered a path. A ray only *finds* the path. Its exact course is then computed from the geometry: the reflection points by mirroring the station at each wall, the diffraction point from the edge.

Rays are launched at random, so a launch misses some paths. Long and grazing ones are hit rarely. That is why the number of rays matters, and why saving rays costs more than it brings ([Parameters](parameters.md)).

Rays also start at the users. An edge is found only by a ray that meets one of the two faces beside it, and the station may see these faces at a grazing angle or from far away. The back edge of a pedestrian's head is an example: of 256 million rays from a station 160 m away, a handful meets the top of the head, while the user behind this person has the edge in full view. So every user launches 64 million rays to all stations as well. A path is the same in both directions. The engine turns what these rays find round and computes it from the station, like every other path. `user_launches` says how many such launches a user may make.

Sionna keeps what the rays find in a buffer of fixed size and silently drops the rest. This build counts everything that was found. If it did not fit, the engine repeats the launch with more room, or for half of the users at a time.

## Following paths: solve chains

When a user walks, launching anew at every millisecond would be far too slow, and paths would flicker as rays happen to hit or miss. But a path is fully told by its *chain*: which walls it is reflected by, and which edge it bends around, in order. Once the chain is known, the path can be computed for any position of the user, the station and the moving bodies, without a single ray. One test per segment tells whether something stands in the way.

![Launching and solving](figures/launch_and_solve.png)

*Left: one chain at three moments. The reflection point slides along the wall, and is computed rather than searched. Right: rays are launched every 10 ms to find chains; every known chain is solved every 1 ms. A path begins and ends at the very millisecond at which the geometry says so.*

So the work is split:

1. **Launch** rays from the stations every `discovery_ms`, and from the users at least every 100 ms, and put every new chain into a pool.
2. **Solve** every chain of the pool at every `solve_ms`. Those that are blocked, or whose reflection point has left its wall, give no path at that moment. They stay in the pool, because they may come back.

Launches run 200 ms ahead of the solutions. A path that one launch misses is then filled in from the beginning if any later launch within that time finds it. What all of them miss stays missing: 1 % of the power in the mean for users in line of sight, and 9 % for users in the shadow (L91). [Parameters](parameters.md) says what can be done about it.

Solving reproduces what a launch finds. Over 3,900 instants of a campus, the power that was launched but not solved had a median of 1e-7 of a link's power, and delays agreed within 3e-12 s. For four stations with eight users each, solving takes 0.1 to 0.25 s per instant, and a launch from every station 5 s.

## Three passes

Not every kind of path can be traced together. A job makes up to three passes:

| Pass | Paths | Why apart |
|---|---|---|
| 1 | line of sight, reflection, diffraction | the main paths |
| 2 | diffuse scattering at rough surfaces | depends on the polarisation of the arriving wave, so it is traced with the station's own antenna polarisation |
| 3 | through thin objects such as glass | a trace lets waves through every surface or through none; this pass keeps only paths through objects that really transmit |

Diffuse scattering is random by nature. Each launch hits some 100,000 points per link, and each point sends a weak wave. In a moving scene the points on still surfaces are kept, so that they stay the same rough wall from one instant to the next. Points on moving bodies move with the body.

## Trace once, choose antennas later

Passes 1 and 3 are traced between ideal antennas with one vertical and one horizontal port. The result for each path is a 2 x 2 matrix, and from it follows the response of any antenna: size of the panel, element pattern, polarisation, orientation. This is exact, because these waves are linear in the field that is sent. `Run.channel` does it in a moment, and an export does it for many links and times.

The diffuse pass is the exception. Its waves depend on the polarisation that was sent, so its paths hold only for the station's polarisation and orientation in the job. The size of the panel may still change.

A channel is the sum over the paths,

$$H(t, f) = \sum_p a_p(t)\, e^{-j 2\pi (f_c + f)\,\tau_p(t)},$$

with the coefficient $a_p$ for the chosen antennas and the delay $\tau_p$. As the delays are exact at every solved instant, the phase of the channel is continuous in time.

## What is stored

A still run stores every path. A moving run stores every path of passes 1 and 3 at every step, the points of the diffuse pass, and a preview of its strongest paths every 100 ms. From the points, an export can compute the complete diffuse pass at any time again. Every run also keeps a copy of its scene, its world and its settings, so it can be checked and used without the place it came from. [Run](run_format.md) describes the files.

## What it does not model

- A body cuts a path within one step unless `blockage` is `knife_edge`. Reflections off bodies always begin and end abruptly.
- A path bends around at most one edge.
- Inside a building there are no rooms: a user there gets the paths of the street, weakened by the walls ([Propagation](propagation.md#users-inside-buildings)).
- Rough surfaces scatter as Sionna's models say, with coefficients from the literature. They were not fitted to measurements at our site.
- A rotating body gives no extra Doppler shift.
