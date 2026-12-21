# RT run format with a transmission pass (`campus_rt.rt_run/2`)

A run of format `campus_rt.rt_run/2` is a `campus_rt.rt_run/1` run ([RUN_FORMAT.md](RUN_FORMAT.md)) with a third pass: paths that cross thin outdoor objects (glass shelters, canopies, railings) by transmission. Everything in RUN_FORMAT.md holds, with the additions below. Runs without a third pass keep format `/1`, so the meaning of every existing run stays fixed.

## Why a separate pass

Sionna switches refraction on or off for the whole scene, and models it as straight-through transmission through a sheet with a slab thickness (ITU-R P.2040). That suits thin uniform sheets and nothing else in the campus scene: a closed solid such as a trunk is charged two full slabs, and the hollow building shells pass 20–50 dB more than going in and out of a real building (LESSONS 21). The first pass therefore stays without refraction, and the third pass adds only the paths whose every refraction happens on an object of an allowed library entry (`rtlib/transmission.py`).

## Additions

| File | Addition |
|---|---|
| `run.json` | `"format": "campus_rt.rt_run/2"`; `pass3`: the `TraceConfig` fields of the third pass (refraction on) and `transmit_entries`, the library entries whose objects may transmit |
| `stations.json` | `traced_ports.pass3`: V/H isotropic ports, as the first pass |
| `raw/<bs>_pass3.npz/.json` | The kept transmission paths, in the array layout of the first pass (not packed), with all interaction points. The sidecar's `meta.transmission` gives the allowed object ids and how many paths the refraction-on trace held, carried a refraction, and were kept |
| `H.npy`, `metrics.json` | Include the third pass: the channel is the sum of the three passes |

Every path of `raw/<bs>_pass3` has at least one interaction of type 4 (refraction), and every refraction lies on an allowed object; it shares no path with the first pass. Its paths may also reflect or diffract on any object. Paths with both a refraction and a diffuse reflection are not modelled.

## What follows from a run without tracing again

The third pass behaves as the first: refraction is linear in the incident field, so any base-station panel, polarisation and orientation, and any user element and orientation, follow offline (`rtlib.synth`). New transmitting objects or another `transmit_entries` need a new run.

## Checking a run

`tools/check_run.py <run_dir>` reads both formats. For `/2` it also checks that every station has a third pass, that its paths all carry a refraction, and that every refraction lies on an allowed object.

## Validation

`tools/check_slab.py` (Sionna's transmission against the slab model), `tools/check_absorber.py` (absorbing inner shells) and `tools/check_pass3.py` (the third pass on the shelter fixture of `tools/make_fixture_shelter.py`) are recorded in `results/sionna_weber/`.
