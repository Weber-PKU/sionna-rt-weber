# Antennas

Paths are traced between single points that hold a vertical and a horizontal port. The antennas come afterwards, so one run serves any of them, at the stations and at the users, without tracing again. The one exception is [stored diffuse paths](#diffuse-paths-and-the-station).

An antenna is a regular array or a list of elements.

```python
run.channel(link=0, ue={"num_rows": 2, "num_cols": 2, "polarization": "VH"})             # 8 user ports

from sionna.rt.sim.data import presets
phone = presets.build("handheld", {"places": [1, 7, 3, 5]}, carrier_hz=3.5e9)["antenna"]
run.channel(link=0, ue=phone)                                                            # 4 user ports
```

The same descriptions go into [exports](export.md) as `settings.bs` and `settings.ue`.

## An array

`num_rows`, `num_cols`, `vertical_spacing` and `horizontal_spacing` (in wavelengths), `pattern`, `polarization`. What you leave out is as in the run.

## A list of elements

```json
{"unit": "m", "elements": [
  {"position": [0.075, 0.035, 0], "orientation_deg": [25, 0, 90], "pattern": "handheld", "polarization": "V"},
  {"position": [-0.075, 0.035, 0], "orientation_deg": [155, 0, 90], "pattern": "handheld", "polarization": "V", "gain_db": -3}
]}
```

| Field | Meaning | Default |
|---|---|---|
| `position` | x, y, z in the antenna's frame, in `unit`: `"m"` or `"wavelength"` | 0, 0, 0 |
| `orientation_deg` | yaw, pitch, roll against the antenna, as in TR 38.901 | 0, 0, 0 |
| `pattern` | see below | `"iso"` |
| `polarization` | see below | `"V"` |
| `port` | elements with the same number are wired together and share their ports | ports of its own |
| `gain_db`, `phase_deg` | on top of the pattern | 0 |

The antenna looks along +x, y is to its left and z is up. Paths are traced to the point 0, 0, 0, so put the elements around it. `orientation_deg` beside `elements`, or beside rows and columns, turns the antenna as a whole. Without it a station has the orientation of the run, and a user its own at each time.

**Ports** count the first feeds of all elements, then the second ones, each in the order of the list. For an array that is slant, then element, column by column from the top left. Elements that share a port count where the first of them stands. Each enters with the weight 1/√n of TR 38.901. This keeps the sum of the squared weights. The power that a port radiates also depends on where its elements stand: two in phase radiate twice as much at the same place, just as much half a wavelength apart, and 0.79 times as much at 0.75 wavelengths, because nothing here couples them.

| `pattern` | Element | Peak |
|---|---|---|
| `iso` | alike in all directions | 0 dBi |
| `dipole`, `hw_dipole` | short and half-wave dipole, upright | 1.8, 2.2 dBi |
| `monopole` | quarter wave on a wide metal sheet, nothing below | 5.2 dBi |
| `patch` | square patch on a wide metal sheet, nothing behind | 7.0 dBi |
| `tr38901` | station element of TR 38.901, Table 7.3-1 | 8 dBi |
| `handheld` | phone element of TR 38.901, Table 7.3-2 | 5.3 dBi |
| `cos1` to `cos40` | power as cosⁿ from the front, nothing behind | 2(n + 1) as a factor, 10 dBi for n = 4 |

`polarization` is `V`, `H`, `VH` or `cross` (±45°), or `R`, `L` and `RL` for right-handed and left-handed circular waves. For any other slant, turn the element with the third angle. A pattern that you register in Sionna works in `run.channel()`, under a name that is not in this table. If it turns the polarisation, instead of only scaling the field, stored diffuse paths are refused for it at the station.

A [job](job_file.md) names regular arrays and the first patterns only: what it says is where Explore and Export begin.

## Presets

`presets.PRESETS` lists them with their settings, and `presets.build(name, settings, carrier_hz)` returns `antenna`, as above, and `outline`, boxes to draw behind it. `presets.as_elements(antenna, carrier_hz)` turns any antenna into a list, to change single elements. Give it an array with all its fields: what is left out is that of a single element there, not of the run.

| Preset | What |
|---|---|
| `single`, `array`, `line`, `ring` | regular shapes |
| `panels` | several equal panels |
| `subarrays` | elements above each other share a port, with an electrical tilt |
| `handheld` | the phone of TR 38.901: 15 × 7 cm, eight places, optional losses by hands and head |
| `cpe` | a fixed terminal of 20 × 20 cm with nine places |

The phone lies flat with its length along x. Its places, angles and losses are those of Tables A.6-1 and 7.6.14.2-2. The size and places of the fixed terminal are from 3GPP too, its elements are our choice. Elements do not influence each other here, and the losses by hands are the only trace of whoever holds the phone.

## Sites with three sectors

A panel serves what lies in front of it. The 3GPP element sends 30 dB less backwards than forwards, so a user behind a panel gets little, and mostly by reflection. Networks therefore put three panels on a mast. A job does this with one field:

```json
"stations": [{"name": "M", "position": [20, -5, 25], "azimuth_deg": 30, "downtilt_deg": 12, "sectors": 3}]
```

The run then has three stations, `M-1` at 30 degrees, `M-2` at 150 and `M-3` at 270, and `stations.json` says with `site` and `sector` that they belong together. They stand at one point, so the same main paths lead to all three. In a moving scene one launch finds them for all; in a still scene each has its own, with the same rays. Diffuse paths depend on the orientation and are solved for each. In reality the panels hang some decimetres apart; that changes the phases between sectors, not their powers.

Each sector is a cell of its own unless you say otherwise. An [export](export.md) with `join_sectors` writes the three as one station with all their ports.

## Diffuse paths and the station

Diffuse scattering depends on the polarisation that arrives, so stored diffuse paths hold for stations whose elements all have the polarisation and the orientation that were traced. Number, places and patterns of the elements do not matter, and at the user nothing does. Each element's waves scatter on their own here, also where elements of different polarisation share a port.

`channel.mismatched(station, antenna, orientation)` names the elements that do not fit, by polarisation and by orientation. `run.channel()` refuses them unless you leave the diffuse pass out with `passes=(1, 3)`. An export of a moving run with `diffuse: "full"` solves the diffuse paths again, once for each polarisation and orientation among the elements. A still run cannot do that, and circular stations cannot have diffuse paths at all.

## How large an antenna may be

One direction per path holds for all elements only if the wave comes from far enough. The usual limit is 2D²/λ, with D twice the distance from the centre to the outermost element. There, the phase of that element is off by 22.5°. `antenna.far_field_m(aperture_m, wavelength_m)` gives the distance and `antenna.phase_error_deg(aperture_m, wavelength_m, distance_m)` the error. At 3.5 GHz a phone needs 0.6 m, a panel of 4 × 8 needs 2.5 m and one of 8 × 16 needs 12 m.

The distance that counts is that to the centre of the wave. For the line of sight and for flat mirrors it is the length of the whole path, however near the mirror is. For diffraction and diffuse scattering it is at least the way to the nearest such point on the path.
