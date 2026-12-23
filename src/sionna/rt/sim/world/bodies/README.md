# Bodies

The shapes that moving people, cyclists and cars have for the ray tracer. They are simple on purpose, with facets of about a wavelength at 3.5 GHz, and every part is a closed mesh with one material. [assets.json](assets.json) lists each asset with its parts, size and materials. [make.py](make.py) makes the meshes and checks them, and [measure.py](measure.py) measures the loss into the cars, in [loss.json](loss.json). A site can bring its own bodies in `modeling/<site>/bodies/`.

In metres, the origin lies on the ground below the centre of the footprint. Positive x points forward and positive z points up. Place each vertex at `position + Rz(yaw) @ vertex_local`. Sionna's `SceneObject.position` gives the AABB centre, so assigning the ground position directly would sink the object. Each part gets its own name `agent<id>__<name>` and material. Rebuild from local vertices each time because the AABB of an asymmetric part changes under rotation.

| Asset | Parts | Length × width × height (m) | Triangles | Source |
|---|---|---|---:|---|
| adult | body | 0.218 × 0.449 × 1.687 | 44 | GB/T 10000 Table 1, below. Shared by walking and standing people |
| rider | rider | 0.518 × 0.449 × 1.400 | 76 | Seated posture below. Lowest point 0.23 m above ground |
| bicycle | rider, cycle | 1.750 × 0.560 × 1.630 | 416 | Same rider on the bicycle described below |
| saloon, suv, van | shell, windscreen, windows, people of each | see `CARS` in make.py | 288 each | Cars for a user inside, below |
| car_glass | shell, windows | 4.630 × 1.780 × 1.435 | 52 | [Toyota Corolla saloon specifications, p. 32](https://www.toyota.co.uk/content/dam/toyota/nmsc/united-kingdom/brochure-archive/corolla/corolla-oct-21.pdf#page=32) |
| car_absorber | shell, windows, cabin | As above | 64 | Same exterior with an inset absorber |
| car_metal | shell, windows | As above | 52 | Same geometry as car_glass with metal assigned to windows |

## Geometry choices

The sources give dimensions or reference designs. The simplifications are ours.

| Parameter | Value and reason | Source or assumption |
|---|---|---|
| Standing adult | Male age 18–70, P50 chest depth 218 mm, maximum shoulder breadth 449 mm, stature 1687 mm. One elliptical section over the full height | [GB/T 10000-2023](https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=B19DCCA575D9406856ABF87A511EE11F), [Table 1, items 17, 13 and 2](https://gbstandarddownload.icu/view/134586). Selecting these three medians for every adult is a test assumption |
| Cross-section | 12 equal angular steps. Facets span 62–113 mm, at least 0.73 wavelength at 3.5 GHz | Tests with cylinders ([LESSONS](../../../../../../doc/source/simulation/lessons.md) 37 and 46). The step to an ellipse is an assumption |
| Blockage reference | For a ray along x the body spans 0.449 m, along y it spans 0.218 m. The 0.3 m screen falls between them. The body is 13 mm shorter than the 1.7 m screen. The 4.8 × 1.4 m vehicle screen approximates the car in side view | [TR 38.901 §7.6.4.2](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/18.01.00_60/tr_138901v180100p.pdf#page=61) |
| Cycle | Axles at x = ±0.55 m, outer radius 0.325 m, rim half-width and bar half-width 0.023 m, 0.56 m handlebar at 0.99 m, saddle level 0.83 m | The bicycles of our campus scene. Simplified to 16 rim segments, rectangular tubes as solid bars and no spokes. The six bar endpoints follow the frame in bike with small joint gaps and lateral offsets 0 or ±0.052 m to keep separate members disjoint. Exact coordinates are in make.py |
| Rider | Torso uses the adult section from (x,z) = (−0.15, 0.83) to (0.07, 1.63). Leg sections at z = 0.23, 0.59, 0.82, centred at x = −0.07, 0.189, −0.13, lengths 0.12, 0.14, 0.14 and width 0.115 m at y = ±0.14 m | A posture that fits the saddle. A forward lean, two bent legs and 10 mm hip gap keep the same rider clear of the frame in both variants |
| Saloon | Lower shell spans z = 0, 0.28, 0.72 and 0.86 m with length × width 4.25 × 1.64, 4.63 × 1.78 twice, 3.50 × 1.70. Roof spans z = 1.36–1.435 m from 2.10 × 1.48 to 1.94 × 1.42 | Simplified shape within Toyota's exterior dimensions. The body extends to ground to stand in for the wheels. Upper deck shifts back 0.12 m, roof 0.20 m |
| Saloon, SUV and van | Hollow bodies: a closed underbody that reaches the ground, bonnet, boot, doors 0.10 m thick up to the sill, a roof on six pillars, steel frames of the two front seats, and panes as single sheets. Outer sizes are those of common cars of each kind (the Toyota Corolla above, and about those of a VW Tiguan and a VW Transporter). Sills at 0.90, 1.08 and 1.15 m | The saloon from its data sheet, the others rounded. Everything inside is our choice |
| Driver and passenger | The section of the adult from the hip, at 0.52, 0.72 and 0.87 m above the ground, up by 0.80 m | Our choice. People on low, middle and high seats |
| The user's phone | 0.33 m before the hip of the right front passenger and 0.30 m above it: held low, over the lap. `ue_mount_m` of each asset | Our choice; 0.10 m higher the loss is 1 dB less |
| Windows and cabin | A closed tapered volume spans z = 0.861–1.359 m, from 3.48 × 1.69 to 2.10 × 1.48 m. The nested absorber spans z = 0.911–1.309 m, from 3.10 × 1.54 to 1.96 × 1.36 m | Simplified shapes with corresponding deck and roof offsets. The 1 mm seams avoid coincident faces. Closing the window volume encloses the absorber, so it has no direct exposure in passes 1 and 2 |

## Radio properties at 3.5 GHz

The materials are entries of the library. Each uses S = 0 and Kx = 0, a smooth surface, which is an assumption. The Lambertian pattern has zero weight. These objects still occlude rays and their ordinary surfaces reflect. Closed solids have no transmission flag under LESSONS 19 and 47.

| Entry | Relative permittivity, conductivity (S/m), solver thickness | Source and test assumption |
|---|---|---|
| human_tissue | 51.446383, 2.556833, 1 m | [Gabriel et al. (1996)](https://doi.org/10.1088/0031-9155/41/11/003), [muscle row](https://www.mri-q.com/uploads/3/4/5/7/34572113/s_gabriel_1996_phys._med._biol._41_003.pdf). A homogeneous muscle proxy represents water-rich bulk tissue near the plan's values. The 0.218 m nominal depth comes from the chest. Use a lossy half-space |
| vehicle_metal | 1, 10⁷, 1 m | [ITU-R P.2040-4 Table 3](https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.2040-4-202509-I%21%21PDF-E.pdf). Bicycle, car share the conductor. The nominal 6 mm comes from v2 architectural metal and has no effect on the half-space |
| vehicle_glass | 6.5, 0.0325, 4 mm | [Vehicle sample study](https://interferencetechnology.com/significance-dielectric-materials-vehicle-electromagnetic-field-computation/), [Table 1](https://interferencetechnology.com/wp-content/uploads/2009/05/Table1ruddle.jpg). Hold its 3 GHz window values at 3.5 GHz. Use one of the standard tempered thicknesses in the [Saint-Gobain Sekurit manual, p. 14](https://www.motor-talk.de/forum/aktion/Attachment.html?attachmentId=727087#page=14) for every surface, including the usually laminated windscreen |
| vehicle_film_glass | 6.5, 1.6, 4 mm | The pane above with a ceramic film against the sun. The film takes about 7 dB, between 8 dB at 2.5 GHz and 6 dB at 4.5 GHz ([3M bulletin](https://multimedia.3m.com/mws/media/1704860O/electromagnetic-interference.pdf)). Clear films take 0 dB, films with silver 21 to 39 dB |
| vehicle_coated_glass | 1, 33333, 0.01 mm | A windscreen with a layer of silver that [reflects heat](https://www.pilkington.com/en/gbl/automotive-glass/automotive-glass-overview/automotive-product-catalogue/windshields/solar-control-coatings), as a sheet of 3 ohm per square. It lets through -36 dB |
| vehicle_absorber | 1, 0, 1 m for binding only | A placeholder. `build_material` makes Sionna's `AbsorberRadioMaterial` of it |

For reproducibility, the muscle calculation uses angular frequency ω = 2π × 3.5 GHz and sums Δε / [1 + (jωτ)^(1−α)] over the four Gabriel dispersions. Add the high-frequency permittivity 4 to the real part. Subtract ωε₀ times the imaginary part from 0.2 S/m using ε₀ in `propagation/materials.py`. The source tuples (Δε, τ, α) are (50, 7.23 ps, 0.10), (7000, 353.68 ns, 0.10), (1.2 × 10⁶, 318.31 µs, 0.10) and (2.5 × 10⁷, 2.274 ms, 0).
