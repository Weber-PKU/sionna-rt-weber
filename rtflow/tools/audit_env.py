"""Audit the Sionna RT environment that the rtflow tools rely on.

Prints a JSON report: package versions, GPUs, solver and material signatures,
the ITU material table, registered antenna patterns and polarizations, the
array element order, the presence of every internal attribute that rtlib uses,
and checksums of the Sionna source files whose internals rtlib depends on.

Usage: python -s $RTFLOW/tools/audit_env.py [--out report.json]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import inspect
import json
import platform
import subprocess
import sys
from pathlib import Path


def version(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import numpy as np
    import mitsuba as mi
    import drjit as dr
    import sionna.rt as rt

    rep = {"python": sys.version.split()[0], "platform": platform.platform(),
           "packages": {p: version(p) for p in ("sionna", "sionna-rt", "mitsuba", "drjit", "torch", "numpy")},
           "mitsuba_variants": list(mi.variants())}
    try:
        rep["gpus"] = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
                                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
    except FileNotFoundError:
        rep["gpus"] = None

    # Public signatures that rtlib calls
    sig = {}
    for name, obj in [("PathSolver.__call__", rt.PathSolver.__call__),
                      ("RadioMapSolver.__call__", rt.RadioMapSolver.__call__),
                      ("Paths.cir", rt.Paths.cir), ("Paths.cfr", rt.Paths.cfr),
                      ("RadioMaterial.__init__", rt.RadioMaterial.__init__),
                      ("ITURadioMaterial.__init__", rt.ITURadioMaterial.__init__),
                      ("PlanarArray.__init__", rt.PlanarArray.__init__),
                      ("Transmitter.__init__", rt.Transmitter.__init__),
                      ("Receiver.__init__", rt.Receiver.__init__),
                      ("load_scene", rt.load_scene)]:
        sig[name] = str(inspect.signature(obj))
    rep["signatures"] = sig
    rep["absorber_material"] = hasattr(rt, "AbsorberRadioMaterial")
    rep["scattering_patterns"] = [n for n in dir(rt) if n.endswith("Pattern") and "Scattering" not in n
                                  and n not in ("AntennaPattern", "PolarizedAntennaPattern")]

    from sionna.rt.radio_materials.itu import ITU_MATERIALS_PROPERTIES
    rep["itu_materials"] = {k: {f"{r[0]}-{r[1]} GHz": list(v) for r, v in d.items()}
                            for k, d in ITU_MATERIALS_PROPERTIES.items()}

    import sionna.rt.antenna_pattern as ap_mod
    rep["antenna_patterns"] = sorted(getattr(ap_mod, "_antenna_pattern_registry", {}).keys()) or None
    rep["polarizations"] = sorted(getattr(ap_mod, "_polarization_registry", {}).keys()) or None
    rep["polarization_models"] = sorted(getattr(ap_mod, "_polarization_model_registry", {}).keys()) or None
    rep["default_polarization_model"] = str(inspect.signature(rt.PlanarArray.__init__).parameters.get(
        "polarization_model").default) if "polarization_model" in inspect.signature(rt.PlanarArray.__init__).parameters else None

    # Element order of the 4 x 8 panel against the 38.901 PanelArray of pre-training
    lam = 299792458.0 / 3.5e9
    arr = rt.PlanarArray(num_rows=4, num_cols=8, vertical_spacing=0.5, horizontal_spacing=0.5,
                         pattern="tr38901", polarization="V")
    pos = arr.positions(lam)
    pos = np.array(pos.numpy() if hasattr(pos, "numpy") else pos)
    pos = pos.T if pos.shape[0] == 3 else pos
    rep["planar_array_first_rows"] = np.round(pos[:5], 4).tolist()
    try:
        from sionna.phy.channel.tr38901 import PanelArray
        pa = PanelArray(num_rows_per_panel=4, num_cols_per_panel=8, polarization="single", polarization_type="V",
                        antenna_pattern="38.901", carrier_frequency=3.5e9, device="cpu")
        q = pa.ant_pos.cpu().numpy()
        rep["panel_array_max_abs_diff_m"] = float(np.abs(pos - q).max())
    except Exception as e:  # noqa: BLE001
        rep["panel_array_max_abs_diff_m"] = f"unavailable: {e}"
    rep["planar_array_has_rotated_positions"] = hasattr(arr, "rotated_positions")

    # Internals used by rtlib (guard, raw-path extraction, offline synthesis)
    from sionna.rt.path_solvers import path_solver, paths, sb_candidate_generator, paths_buffer, field_calculator
    from sionna.rt.radio_materials import radio_material
    solver = rt.PathSolver()
    rep["internals"] = {
        "PathSolver._candidate_generator": hasattr(solver, "_candidate_generator"),
        "PathsBuffer.paths_counter": hasattr(paths_buffer.PathsBuffer, "paths_counter"),
        "Paths._k_tx": "_k_tx" in inspect.getsource(paths.Paths),
        "Paths._k_rx": "_k_rx" in inspect.getsource(paths.Paths),
        "antenna_pattern_to_world_implicit": hasattr(ap_mod, "antenna_pattern_to_world_implicit"),
        "diffuse_gamma_nonlinear": "er_spec_norm" in inspect.getsource(radio_material.RadioMaterial),
        "cir_carrier_phase_uses_normalized_tau": "tau -= min_tau" in inspect.getsource(paths.Paths.cir),
        "MIN_SPEC_COUNT_SIZE": getattr(sb_candidate_generator.SBCandidateGenerator, "MIN_SPEC_COUNT_SIZE", None),
        "DIFFRACTION_SAMPLING_PROBABILITY": getattr(sb_candidate_generator.SBCandidateGenerator,
                                                    "DIFFRACTION_SAMPLING_PROBABILITY", None),
    }
    rep["source_sha256_16"] = {Path(m.__file__).name: sha256(m.__file__)
                               for m in (path_solver, paths, sb_candidate_generator, paths_buffer,
                                         field_calculator, radio_material, ap_mod)}
    txt = json.dumps(rep, indent=1)
    if args.out:
        Path(args.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
