# Recommended simulation parameters

These are the settings we run, outdoors at 3.5 GHz in an urban-microcell layout. Each value carries its source: a standard, a published measurement, or the lesson in [LESSONS.md](LESSONS.md) (cited as L<n>) that settled it. A different site or band should keep the reasoning and re-check the values marked *site*. Another band also needs material values: some entries of the library are measured for 3.4–3.6 GHz only, and a job outside their range is refused.

All numbers rest on one site (a university campus, scene v04) unless a standard is cited.

## Engine

| Setting | Value | Why |
|---|---|---|
| sionna-rt | 2.2.1+weber.3 | upstream 2.2.1 is off by up to 8 dB at reflection boundaries of wedges (L38, L42); PRs #97 and #90 fix it (weber.1); #103 saves memory and time (weber.2) |
| Python, mitsuba, drjit | 3.12, 3.9.1, 1.5.0 | pinned by sionna-rt 2.2.1 |
| NVIDIA driver | 570 or newer; 535–559 with the patched drjit core | drjit 1.5 emits `copysign`, which the OptiX compiler of driver 535 lacks (L40) |
| Mechanisms | set every flag explicitly | `PathSolver` defaults to `refraction=True` (L3) |

## Scene and materials

| Setting | Value | Why |
|---|---|---|
| Mesh detail | `simple`: features near or below a wavelength removed (reveals, mullions, poles, signs); facade relief left to the scattering coefficient | sub-wavelength edges make UTD diffraction invalid and doubled the LOS delay spread (L27) |
| Building shells | welded, roofs in the wall material of their wing | a wedge exists only between two faces of one mesh that share an edge (L10, L23) |
| Interior | hollow shells, refraction off | shells pass 20–50 dB too much when refraction is on (L9, L21); refraction belongs in a separate pass (L48) |
| Tree trunks | 12-sided prisms, live sapwood | 12 sides are within 0.13 dB of the exact cylinder; 6 sides err 5–6 dB and 24 or more sides glint (L37, L46) |
| Material library | [`radio_materials/library_v3.yaml`](../radio_materials/library_v3.yaml): ITU-R P.2040 power laws ε_r = a f^b, σ = c f^d; sources in each entry | ITU-R P.2040-4 Table 3; live wood after Ulaby and El-Rayes (ε_r 15.2, σ 0.91 S/m at 3.5 GHz) |
| Lossy walls and ground | slab thickness 1 m (a half-space) | the coherent slab model makes a real 240 mm wall resonate; with refraction off only reflection matters (L19) |
| Double glazing | single-slab fit to the multilayer reflection (`fits_v1.json`, `tools/stage1_materials.py`) | two panes and a gap cannot be one Sionna slab; fit on reflected power, not dB (L11, L20) |
| Facade scattering coefficient | 0.3 (published range 0.2–0.4) | the realisation of the diffuse pass matters more than this value (L33) |
| People, vehicles | `human_tissue` (muscle, Gabriel 1996), `vehicle_metal`, `vehicle_glass` (library v3) | sources in the library entries |

## System and layout (urban microcell)

| Setting | Value | Source |
|---|---|---|
| Carrier, bandwidth (job field `system`) | 3.5 GHz, 106 PRBs at 15 kHz (19.08 MHz occupied, 20 MHz channel) | 3GPP TS 38.101-1 Table 5.3.2-1 |
| Scheduling grid | RBG size 8 (14 RBGs) | 3GPP TS 38.214 Table 5.1.2.2.1-1, configuration 1 for 73–144 PRBs |
| Base-station panel | 4 × 8, ±45° cross-polarised (64 ports), 0.5 λ spacing, TR 38.901 element pattern. Default since 2026-12-21; earlier jobs meant V at both ends | 3GPP TR 38.901 Table 7.3-1 |
| UE antenna | one ±45° cross-polarised pair (2 ports), isotropic; orientation uniform in [−π/2, π/2]³ per user | *site* (matches our scheduling simulator) |
| Base-station height, UE height, minimum distance | 10 m, 1.5 m, 10 m (2D) | 3GPP TR 38.901 Table 7.4.1-1 (UMi street canyon) |
| Downtilt | 10.3°: aimed at the ground 55 m ahead | the tilt of Sionna's UMi topology (L13) |
| Power and noise | 44 dBm total transmit power, noise figure 9 dB, −174 dBm/Hz. Used for the SNR only; stored paths and exports are path gains | 3GPP TR 38.901 Table 7.8-1 (UMi) |
| User area | roads and sidewalks only | street-level stations cannot reach enclosed courtyards (L22) |

## Static scenes: three passes

Trace each mechanism group separately. Sionna switches refraction for the whole scene, and diffuse scattering depends on the incident polarisation (see [SIMULATION_FLOW.md](SIMULATION_FLOW.md)).

| Setting | Pass 1 (LOS, specular, diffraction) | Pass 2 (diffuse) | Pass 3 (transmission, optional) |
|---|---|---|---|
| `max_depth` | 6 | 3 | 5 |
| `samples_per_src` | 2.56e8 | 4e6 | 2.56e8 |
| `max_num_paths_per_src` | 1e6 | 2e6 | 1e6 |
| mechanisms on | los, specular, diffraction (lit region) | specular, diffuse | los, specular, diffraction, refraction |
| ports, orientation | V/H at both ends, station upright | V at the station's real orientation, V/H at the UE | V/H at both ends, station upright |
| keep | all paths | paths with a diffuse reflection | paths whose every refraction is on an allowed thin sheet |
| why | depth 6 suffices, depth 7 changes nothing; shadowed links need ≥ 5 (L26, L29); 2.56e8 rays because fewer miss far more power (L65) | diffuse power converges by depth 3 (L34); store it whole, never pruned by power (L39) | only real thin sheets (bus shelters); a thin object also shadows far links (L47, L50) |

Every launch goes through `rtlib.solver.GuardedTracer`, because Sionna silently drops paths when its candidate buffer or hash table fills (L5). The tracer starts with 8 receivers per call, enlarges the hash table to 1e8 slots, splits the batch while the buffer is more than half full or the table more than 0.2 % occupied, and removes duplicate paths that Sionna 2.2.x returns (L25, L45).

## Moving scenes: path tracking

| Setting | Value | Why |
|---|---|---|
| Solve: the time step of the channel (`solve_ms`) | every known chain every 1 ms. **Choose the finest CSI step you will need**; an export can take a coarser one, not a finer one | exact at every solved instant whatever the interval; between two of them the channel can only be interpolated, which fails where a path switches (L59, L63, L69) |
| Discovery: first-pass launch (`discovery_ms`) | every 10 ms, 200 ms ahead of the solve, seed varied per launch. **Recommended 5–10 ms, risky above 20 ms** | in a crowd one launch misses short-lived body paths (L64); one seed misses the same paths every time (L65) |
| Launching again (`launch_max`, `launch_new_share`) | off (1). On: up to 4 launches while one still finds more than 3 % of a link's power anew | halves what is missed for a third more launches (L70) |
| Moving bodies (`blockage`) | `cut`: a body ends every path it touches. Or `knife_edge`: it weakens the paths near it | 3GPP TR 38.901 blockage model B; changes levels, removes few jumps (L69, L71) |
| Keep | a chain for 1 s after it was last found | spans the gaps between finds of rarely found chains |
| Diffuse | a launch every 20 ms; the scatterer set is stored, a preview (99.9 % of the link power, 100–5000 paths) every 100 ms; the full set re-solved at export | the diffuse pool is complete at 20 ms (L62) |
| Traced orientation | passes 1 and 3 upright, pass 2 at the real orientation; recorded in `stations.json` | synthesis must use each pass's traced orientation (L67) |
| Object ids | stored as stable ids (rank of the object name) | live ids differ between processes (L53, L66) |
| Acceptance | store vs fresh solve ≤ −45 dB; store-gap alarms on ≤ 10 % of link checks | see [TRACK_PIPELINE.md](TRACK_PIPELINE.md) §4 |

Cost: about 45 minutes per second of world time on one RTX 4090 with 4 stations and 8 users ([TRACK_PIPELINE.md](TRACK_PIPELINE.md) §3); `tools/job.py` estimates every job. (The 8 s pilot, before the speed-up of L72: 8.0 h, 1.60 GB.)
