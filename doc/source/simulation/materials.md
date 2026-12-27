# Materials by band

The material library has values for six bands. This page lists them with their sources, and says how far they can be trusted.

## Choose a carrier

| Band | Trust it for |
|---|---|
| 2.6, 3.5, 4.9 and 7 GHz | The permittivities of all common surfaces are measured or follow from formulas within their range. Scattering was chosen for 3.5 GHz and is kept. |
| 15 and 28 GHz | Comparisons between settings, not the levels of a real place. Scattering, trees, windows and the film on car windows rest on few measurements or none. |
| any other | Formulas are evaluated at your carrier, and tables are read between their bands. Where nothing is known, the value of the nearest frequency is kept. |

`describe`, `save` and the viewer warn when a job takes values from beyond their range, and name the materials. Above 10 GHz they also say how many materials are estimates. The run goes ahead. For values of your own use *Materials* in the viewer, or `material_overrides`:

```json
"material_overrides": {"lawn_ground": {"model": {"law": [15.0, -0.1, 0.035, 1.63]}}}
```

Another carrier needs another run: walls reflect differently, so the paths have other strengths. The movement and the scene stay the same.

## Things to know

- **Windows change most.** A double pane of 6 + 12 + 6 mm reflects by calculation 16 dB less than metal at 2.6 GHz and under 1 dB less at 4.9 GHz, seen from the front. The reflections off its layers cancel at one frequency and add up at another. Real windows have other panes and gaps, so a single facade is uncertain by several dB.
- **A window is one sheet here,** the one that reflects most like the glazing. For clear glass the power it reflects, over all angles, is right within 1 dB at every band, though single angles are several dB off, and more where little is reflected: at 2.6 GHz seen from the front, 20 dB below metal instead of 16. For coated glass it is right within 1.5 dB for vertically polarised waves; for horizontal ones it reflects 2 to 4 dB too little at 4.9, 15 and 28 GHz.
- **People are muscle up to 3.5 GHz and dry skin from 4.9 GHz on.** The wave no longer reaches the muscle there.
- **The mesh stays the same.** Whether [fine details](parameters.md) belong into it depends on the wavelength: 11.5 cm at 2.6 GHz, 8.6 cm at 3.5 GHz, 1.1 cm at 28 GHz.
- **Trees** take 1.3 dB per metre in leaf up to 7 GHz, 1.8 at 15 GHz and 2.7 at 28 GHz. For bare trees above 7 GHz the 1.1 dB of lower bands is kept, which is a guess.
- **Walls of buildings with users inside** follow the formulas of 3GPP TR 38.901, which hold from 0.5 to 100 GHz.

## The values

*e* marks an estimate, *a* an assumption of ours. Everything else is measured or follows from a formula within its range. `window_glass` and `coated_glass` show the sheet that stands for the glazing, and the walls and the ground are thick enough that nothing comes back from behind.

<!-- generated: materials -->
Permittivity, and conductivity in S/m:

| Material | 2.6 GHz | 3.5 GHz | 4.9 GHz | 7 GHz | 15 GHz | 28 GHz | Source |
|---|---|---|---|---|---|---|---|
| `brick_wall` | 3.91 / 0.028 | 3.91 / 0.029 | 3.91 / 0.031 | 3.91 / 0.032 | 3.91 / 0.037 | 3.91 / 0.041 | P2040 |
| `concrete_wall` | 5.24 / 0.098 | 5.24 / 0.12 | 5.24 / 0.16 | 5.24 / 0.21 | 5.24 / 0.38 | 5.24 / 0.63 | P2040 |
| `window_glass` | 2.26 / 0.0032 *e* | 5.99 / 0.0001 *e* | 20 / 0.0001 *e* | 10.9 / 0.0001 *e* | 11.9 / 0.0001 *e* | 4.75 / 0.11 *e* | P2040 |
| `coated_glass` | 1.13 / 6.9e+02 *e* | 1 / 4.8e+02 *e* | 1 / 1.9 *e* | 1.3 / 3.2e+02 *e* | 1 / 3.9 *e* | 1 / 16 *e* | P2040 |
| `architectural_metal` | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | P2040 |
| `street_clutter_metal` | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | P2040 |
| `asphalt_road` | 4.83 / 0.041 | 4.83 / 0.062 | 4.83 / 0.099 | 4.83 / 0.16 | 4.83 / 0.47 | 4.83 / 1.1 | P2040 |
| `concrete_ground` | 5.24 / 0.098 | 5.24 / 0.12 | 5.24 / 0.16 | 5.24 / 0.21 | 5.24 / 0.38 | 5.24 / 0.63 | P2040 |
| `lawn_ground` | 13.6 / 0.17 | 13.2 / 0.27 | 12.8 / 0.47 | 12.3 / 0.83 | 9.25 / 2.9 | 6.53 / 4.4 | P2040, P527 |
| `tree_wood` | 15.8 / 0.7 | 15.2 / 0.91 | 14.4 / 1.3 | 13.5 / 1.9 | 10.7 / 4.4 | 7.99 / 7.2 *e* | ULABY1987 |
| `glass_shelter` | 6.31 / 0.013 | 6.31 / 0.019 | 6.31 / 0.03 | 6.31 / 0.049 | 6.31 / 0.14 | 6.31 / 0.31 | P2040 |
| `human_tissue` | 52.5 / 1.8 | 51.5 / 2.6 | 35.9 / 3 | 34.1 / 4.8 | 26.4 / 14 | 16.6 / 26 *e* | GABRIEL1996 |
| `vehicle_metal` | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | 1 / 1e+07 | P2040 |
| `vehicle_glass` | 6.31 / 0.013 | 6.31 / 0.019 | 6.31 / 0.03 | 6.31 / 0.049 | 6.31 / 0.14 | 6.31 / 0.31 | P2040 |
| `vehicle_film_glass` | 6.31 / 1.7 *e* | 6.31 / 1.7 *e* | 6.31 / 1.7 *e* | 6.31 / 1.7 *e* | 6.31 / 1.8 *e* | 6.31 / 2 *e* | 3M_EMI |
| `vehicle_coated_glass` | 1 / 3.3e+04 *e* | 1 / 3.3e+04 *e* | 1 / 3.3e+04 *e* | 1 / 3.3e+04 *e* | 1 / 3.3e+04 *e* | 1 / 3.3e+04 *e* | LIB_V3 |

Scattering coefficient, for materials that scatter:

| Material | 2.6 GHz | 3.5 GHz | 4.9 GHz | 7 GHz | 15 GHz | 28 GHz | Source |
|---|---|---|---|---|---|---|---|
| `brick_wall` | 0.3 *a* | 0.3 *a* | 0.3 *a* | 0.3 *a* | 0.38 *e* | 0.38 | LIB_V3, NIST_ER2026 |
| `concrete_wall` | 0.3 *a* | 0.3 *a* | 0.3 *a* | 0.3 *a* | 0.25 *e* | 0.25 *e* | LIB_V3, SJTU28_2025 |
| `window_glass` | 0.05 *a* | 0.05 *a* | 0.05 *a* | 0.05 *a* | 0.05 *a* | 0.05 *a* | LIB_V3 |
| `coated_glass` | 0.05 *a* | 0.05 *a* | 0.05 *a* | 0.05 *a* | 0.05 *a* | 0.05 *a* | LIB_V3 |
| `architectural_metal` | 0.1 *a* | 0.1 *a* | 0.1 *a* | 0.1 *a* | 0.1 *a* | 0.1 | LIB_V3, SJTU28_2025 |
| `street_clutter_metal` | 0.5 *a* | 0.5 *a* | 0.5 *a* | 0.5 *a* | 0.5 *a* | 0.5 *a* | LIB_V3 |
| `asphalt_road` | 0.1 *a* | 0.1 *a* | 0.1 *a* | 0.1 *a* | 0.15 *e* | 0.28 *e* | LIB_V3, SARABANDI1997 |
| `concrete_ground` | 0.1 *a* | 0.1 *a* | 0.1 *a* | 0.1 *a* | 0.1 *a* | 0.1 *a* | LIB_V3 |
| `lawn_ground` | 0.3 *a* | 0.3 *a* | 0.3 *a* | 0.3 *a* | 0.3 *a* | 0.3 *a* | LIB_V3 |
| `tree_wood` | 0.4 *a* | 0.4 *a* | 0.4 *a* | 0.4 *a* | 0.4 *a* | 0.4 *a* | LIB_V3 |
| `glass_shelter` | 0.05 *a* | 0.05 *a* | 0.05 *a* | 0.05 *a* | 0.05 *a* | 0.05 *a* | LIB_V3 |

Sources:

- **3M_EMI.** Electromagnetic Interference (EMI), Technical Bulletin, revision A, 2019. test results table (ASTM D4935, 0.1-4.5 GHz), <https://multimedia.3m.com/mws/media/1704860O/electromagnetic-interference.pdf> (read in full).
- **GABRIEL1996.** Compilation of the dielectric properties of body tissues at RF and microwave frequencies, 1996. Report AL/OE-TR-1996-0037, Appendix C table (IFAC-CNR copy), <https://niremf.ifac.cnr.it/docs/DIELECTRIC/AppendixC.html> (the values were read in it).
- **LIB_V3.** Our own choice, with its reasons in library_v3.yaml, 2026. library_v3.yaml (read in full).
- **NIST_ER2026.** Super-resolution experimental validation and polarimetric extension of the effective roughness diffuse scattering models, 2026. arXiv:2605.31267, Table IV, Fig. 7 (preprint), <https://arxiv.org/pdf/2605.31267> (the values were read in it).
- **P2040.** Effects of building materials and structures on radiowave propagation in the range of 1 MHz to 450 GHz, 2025. Rec. P.2040-4 (09/2025), Table 3, eqs 57-59, <https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.2040-4-202509-I!!PDF-E.pdf> (the values were read in it).
- **P527.** Electrical characteristics of the surface of the Earth, 2021. Rec. P.527-6, § 5.1.1, 5.2 (eqs 57-70, Table 2), 5.3 (eqs 71-77), <https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.527-6-202109-I!!PDF-E.pdf> (the values were read in it).
- **SARABANDI1997.** Modeling and measurements of scattering from road surfaces at millimeter-wave frequencies, 1997. IEEE Trans. Antennas Propag. 45(11), measurement section (rms height 0.34 mm, correlation length 4.2 mm), <https://web.eecs.umich.edu/~saraband/KSIEEE/J68IEEETAPNov97SarabandiNashashibi.pdf> (the values were read in it).
- **SJTU28_2025.** Measurement and analysis of scattering from building surfaces at millimeter-wave frequency, 2025. arXiv:2502.00699, Tables I, II (28 GHz), <https://arxiv.org/pdf/2502.00699> (the values were read in it).
- **ULABY1987.** Microwave dielectric spectrum of vegetation - Part II: dual-dispersion model, 1987. IEEE Trans. Geosci. Remote Sens. GE-25(5), <https://doi.org/10.1109/TGRS.1987.289833> (only its abstract was read).
<!-- end -->

## Add a band

1. Give each entry of `propagation/library/library_v<k>.yaml` its value at the band: a new row in its `table`, or nothing where a formula reaches that far.
2. Say in `evidence_v<k>.json` how each value is known, with its source, and add the band to the list `bands`.
3. Run `python -c "from sionna.rt.sim.propagation.materials import write_fits; write_fits(<k>)"`, which fits the windows, and `python doc/generate.py`, which writes this page.

A library that runs were made with does not change. Copy it to the next version first.
