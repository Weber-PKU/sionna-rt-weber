"""Stage-0 checks of rtlib against Sionna RT itself (needs a CUDA GPU and the campus scene).

Run from campus_rt:  python -s -m pytest -q tests/test_stage0.py   (or python -s $RTFLOW/tests/test_stage0.py)
Environment: CAMPUS_RT_SCENE  path of the scene XML (default modeling/campus_pku/v03/rt/campus_pku.xml)
             STAGE0_OUT       JSON file for the measured numbers (default: not written)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # run the tests from inside a site folder (.rtsite)

from rtlib.devices import ISO_V, ISO_VH, PANEL_4x8_V, look_at_orientation, random_ue_orientations  # noqa: E402
from rtlib.rawpaths import RawPaths  # noqa: E402
from rtlib.solver import GuardConfig, GuardedTracer, GuardError, TraceConfig  # noqa: E402
from rtlib.synth import synthesize  # noqa: E402

SCENE = os.environ.get("CAMPUS_RT_SCENE", str(ROOT / "modeling/campus_pku/v03/rt/campus_pku.xml"))
RESULTS: dict = {}

# RBG centres of the pre-training grid (code/eiwmac/channels.py: 106 PRBs, RBGs of 8, 15 kHz)
_prb = [(-106 * 12 / 2 + 12 * p + 5.5) * 15e3 for p in range(106)]
FREQS = np.array([np.mean(_prb[g * 8:min((g + 1) * 8, 106)]) for g in range(14)])

BS_POS = np.array([-9.0, -9.0, 10.0])
BS_ORT = look_at_orientation(BS_POS, [40.0, 40.0, 1.5])
# line-of-sight sidewalk points, a corner and a point behind the west block
RX = np.array([[8.5, 30, 1.5], [8.5, 60, 1.5], [30, 7.5, 1.5], [60, -7.5, 1.5],
               [-8.5, 40, 1.5], [0, -45, 1.5], [-38, 22, 1.5], [-20, 30, 1.5]])
rng = np.random.default_rng(0)
VEL = np.c_[rng.normal(size=(len(RX), 2)), np.zeros(len(RX))]
VEL = 1.4 * VEL / np.linalg.norm(VEL, axis=1, keepdims=True)
ORT = random_ue_orientations(len(RX), rng)
PASS1 = TraceConfig(max_depth=3, samples_per_src=1_000_000, max_num_paths_per_src=1_000_000,
                    los=True, specular_reflection=True, diffuse_reflection=False, refraction=False,
                    diffraction=True, seed=7)
PASS2 = TraceConfig(max_depth=2, samples_per_src=200_000, max_num_paths_per_src=4_000_000,
                    los=False, specular_reflection=True, diffuse_reflection=True, refraction=False,
                    diffraction=False, seed=7)


def _scene(scattering: float = 0.0):
    import sionna.rt as rt
    s = rt.load_scene(SCENE)
    s.frequency = 3.5e9
    if scattering:
        for m in s.radio_materials.values():
            m.scattering_coefficient = scattering
    return s


def _direct_cfr(scene, cfg: TraceConfig, times, synthetic=True, rx=None):
    """Sionna's own CFR with the real 4 x 8 panel and an iso V UE: [n, T, F, 32] (receivers rx, default all)."""
    import sionna.rt as rt
    rx = range(len(RX)) if rx is None else rx
    for nm in list(scene.transmitters) + list(scene.receivers):
        scene.remove(nm)
    scene.tx_array = PANEL_4x8_V.to_sionna()
    scene.rx_array = ISO_V.to_sionna()
    scene.add(rt.Transmitter(name="bs", position=BS_POS.tolist(), orientation=BS_ORT.tolist()))
    for i in rx:
        scene.add(rt.Receiver(name=f"u{i}", position=RX[i].tolist(), orientation=ORT[i].tolist(),
                              velocity=VEL[i].tolist()))
    kw = cfg.solver_kwargs()
    kw["synthetic_array"] = synthetic
    paths = rt.PathSolver()(scene=scene, **kw)
    dt = float(times[1] - times[0]) if len(times) > 1 else 1.0
    h = paths.cfr(frequencies=FREQS.astype(np.float32), sampling_frequency=1.0 / dt, num_time_steps=len(times),
                  normalize_delays=False, out_type="numpy")
    h = np.asarray(h)[:, 0, 0]                                   # [n, 32, T, F]
    for nm in list(scene.transmitters) + list(scene.receivers):
        scene.remove(nm)
    return np.transpose(h, (0, 2, 3, 1))


def _direct_cfr_unique(scene, cfg: TraceConfig, times, rx):
    """Sionna's own per-path coefficients for the real 4 x 8 panel and an iso V UE, each geometric path once:
    [1, T, F, 32]. sionna-rt 2.2.x returns some specular paths twice (same delay, directions, interactions and
    triangles); Paths.cfr then counts them twice, while GuardedTracer keeps one (RawPaths.union). The sum below is
    Paths.cfr(normalize_delays=False) over the unique paths: a e^{-j 2 pi (f_c + f) tau} e^{j 2 pi f_D t}."""
    import sionna.rt as rt
    for nm in list(scene.transmitters) + list(scene.receivers):
        scene.remove(nm)
    scene.tx_array = PANEL_4x8_V.to_sionna()
    scene.rx_array = ISO_V.to_sionna()
    scene.add(rt.Transmitter(name="bs", position=BS_POS.tolist(), orientation=BS_ORT.tolist()))
    scene.add(rt.Receiver(name="u", position=RX[rx].tolist(), orientation=ORT[rx].tolist(), velocity=VEL[rx].tolist()))
    paths = rt.PathSolver()(scene=scene, **cfg.solver_kwargs())
    raw = RawPaths.from_sionna(paths, {"frequency_hz": 3.5e9})
    n_all = int(raw.valid.sum())
    raw = RawPaths.union([raw])
    for nm in list(scene.transmitters) + list(scene.receivers):
        scene.remove(nm)
    v = raw.valid[0]
    a = raw.a[0, 0][:, v]                                            # [32, P]
    tau = raw.tau[0, v].astype(np.float64); fd = raw.doppler[0, v].astype(np.float64)
    ph = np.exp(-2j * np.pi * 3.5e9 * tau)
    H = np.einsum("mp,p,tp,fp->tfm", a, ph, np.exp(2j * np.pi * np.outer(times, fd)),
                  np.exp(-2j * np.pi * np.outer(FREQS, tau)))
    return H[None], n_all - int(v.sum())


def _rel_err(a, b):
    a = np.asarray(a); b = np.asarray(b)
    num = np.linalg.norm((a - b).reshape(len(a), -1), axis=1)
    den = np.linalg.norm(b.reshape(len(b), -1), axis=1)
    return num / np.maximum(den, 1e-30)


def test_orientation_matches_sionna_look_at():
    import sionna.rt as rt
    tx = rt.Transmitter(name="t", position=BS_POS.tolist(), look_at=[40.0, 40.0, 1.5])
    o = np.array([float(tx.orientation.x[0]), float(tx.orientation.y[0]), float(tx.orientation.z[0])])
    RESULTS["orientation_abs_diff_rad"] = float(np.abs(o - BS_ORT).max())
    assert np.allclose(o, BS_ORT, atol=1e-5), (o, BS_ORT)


def test_synthesis_exact_first_pass():
    times = np.arange(5) * 1e-3
    scene = _scene()
    raw = GuardedTracer(scene, PASS1, GuardConfig(batch=1)).trace(
        BS_POS, np.zeros(3), RX, tx_ports=ISO_VH, rx_ports=ISO_VH, rx_velocities=VEL, rx_orientations=np.zeros((len(RX), 3)))
    H = synthesize(raw, PANEL_4x8_V, BS_ORT, ISO_V, FREQS, times, ue_orientations=ORT).cpu().numpy()
    Hcfr = np.concatenate([_direct_cfr(scene, PASS1, times, rx=[i]) for i in range(len(RX))])
    uniq = [_direct_cfr_unique(scene, PASS1, times, i) for i in range(len(RX))]
    Href = np.concatenate([u[0] for u in uniq])
    err = _rel_err(H, Href)
    RESULTS["first_pass"] = {"rel_err_per_rx": err.tolist(), "paths_per_rx": raw.valid.sum(1).tolist(),
                             "rel_err_vs_sionna_cfr_with_duplicates": _rel_err(H, Hcfr).tolist(),
                             "sionna_duplicate_paths_per_rx": [u[1] for u in uniq], "guard": raw.meta["batches"]}
    # Sionna evaluates the carrier phase 2 pi f tau in float32: about 1e-3 rad for a 1 us path at 3.5 GHz.
    # rtlib computes it in float64 from the same float32 delays, so the two differ by up to about 1e-3.
    assert err.max() < 2e-3, err


def test_synthesis_diffuse_pass():
    times = np.arange(3) * 1e-3
    scene = _scene(scattering=0.3)
    tracer = GuardedTracer(scene, PASS2, GuardConfig(batch=len(RX)))
    raw_real = tracer.trace(BS_POS, BS_ORT, RX, tx_ports=ISO_V, rx_ports=ISO_VH, rx_velocities=VEL,
                            rx_orientations=np.zeros((len(RX), 3)))
    raw_vh = tracer.trace(BS_POS, np.zeros(3), RX, tx_ports=ISO_VH, rx_ports=ISO_VH, rx_velocities=VEL,
                          rx_orientations=np.zeros((len(RX), 3)))
    Href = _direct_cfr(scene, PASS2, times)
    Href2 = _direct_cfr(scene, PASS2, times)                      # identical second run: Sionna's own noise
    noise = _rel_err(Href2, Href)
    H_real = synthesize(raw_real, PANEL_4x8_V, BS_ORT, ISO_V, FREQS, times, ue_orientations=ORT).cpu().numpy()
    H_vh = synthesize(raw_vh, PANEL_4x8_V, BS_ORT, ISO_V, FREQS, times, ue_orientations=ORT).cpu().numpy()
    e_real, e_vh = _rel_err(H_real, Href), _rel_err(H_vh, Href)
    p = lambda X: 10 * np.log10((np.abs(X) ** 2).mean(axis=(1, 2, 3)))
    RESULTS["diffuse_pass"] = {"rel_err_traced_at_real_orientation": e_real.tolist(),
                               "rel_err_traced_upright_VH": e_vh.tolist(),
                               "run_to_run_rel_diff_sionna": noise.tolist(),
                               "power_db_ref": p(Href).tolist(), "power_db_upright_VH": p(H_vh).tolist(),
                               "paths_per_rx": raw_real.valid.sum(1).tolist(), "guard": raw_real.meta["batches"]}
    assert e_real.max() <= max(3 * noise.max(), 1e-3), (e_real, noise)


def test_first_pass_is_deterministic():
    scene = _scene()
    tr = GuardedTracer(scene, PASS1, GuardConfig(batch=1))
    r1 = tr.trace(BS_POS, np.zeros(3), RX)
    r2 = tr.trace(BS_POS, np.zeros(3), RX)
    # GPU atomics change the order of the paths, not the set: compare counts, sorted delays and responses
    counts = bool((r1.valid.sum(1) == r2.valid.sum(1)).all())
    dtau = max(float(np.abs(np.sort(r1.tau[i][r1.valid[i]]) - np.sort(r2.tau[i][r2.valid[i]])).max())
               for i in range(len(RX))) if counts else float("inf")
    H1 = synthesize(r1, PANEL_4x8_V, BS_ORT, ISO_V, FREQS, [0.0], ue_orientations=ORT).cpu().numpy()
    H2 = synthesize(r2, PANEL_4x8_V, BS_ORT, ISO_V, FREQS, [0.0], ue_orientations=ORT).cpu().numpy()
    e = _rel_err(H2, H1)
    RESULTS["first_pass_repeat"] = {"same_counts": counts, "max_dtau_s": dtau, "rel_diff": e.tolist()}
    assert counts and dtau < 1e-12 and e.max() < 2e-3   # float32 noise, see test_synthesis_exact_first_pass


def report_synthetic_array_against_elementwise():
    """Stage-3 report, not a stage-0 test: element-wise tracing launches rays from 32 positions, so at an
    unconverged ray count each element finds a different set of paths (LESSONS.md entry 17). Run it with the
    converged configuration to judge the plane-wave approximation."""
    """Element-wise tracing makes each of the 32 elements a source with its own buffer and hash tables, so it is
    run one receiver at a time with a small buffer (1e5) and 2e7 hash slots per source (about 9 GB)."""
    from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
    old = SBCandidateGenerator.MIN_SPEC_COUNT_SIZE
    SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = 20_000_000
    cfg = TraceConfig(**{**PASS1.to_dict(), "max_num_paths_per_src": 100_000})
    times = np.array([0.0])
    scene = _scene()
    try:
        Hs = np.concatenate([_direct_cfr(scene, cfg, times, synthetic=True, rx=[i]) for i in range(len(RX))])
        He = np.concatenate([_direct_cfr(scene, cfg, times, synthetic=False, rx=[i]) for i in range(len(RX))])
    finally:
        SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = old
    corr = [abs(np.vdot(He[i].ravel(), Hs[i].ravel())) / (np.linalg.norm(He[i]) * np.linalg.norm(Hs[i]))
            for i in range(len(RX))]
    dp = (10 * np.log10((np.abs(Hs) ** 2).sum(axis=(1, 2, 3)) / (np.abs(He) ** 2).sum(axis=(1, 2, 3)))).tolist()
    RESULTS["synthetic_vs_elementwise"] = {"corr": corr, "power_diff_db": dp}
    assert min(corr) > 0.999 and max(abs(x) for x in dp) < 0.1, (corr, dp)


def test_phase_continuity_between_traces():
    """A receiver walks 0.14 m in 0.1 s. Trace at the start and at the end; the response extrapolated from the
    first trace by Doppler must match the second when both use the same reference delay."""
    scene = _scene()
    tracer = GuardedTracer(scene, PASS1, GuardConfig(batch=4))
    p0 = RX[:4]
    v = np.tile([0.0, 1.4, 0.0], (4, 1))
    dt = 0.1
    r0 = tracer.trace(BS_POS, np.zeros(3), p0, rx_velocities=v)
    r1 = tracer.trace(BS_POS, np.zeros(3), p0 + v * dt, rx_velocities=v)
    tref = np.array([r0.tau[i][r0.valid[i]].min() for i in range(4)])
    H0 = synthesize(r0, PANEL_4x8_V, BS_ORT, ISO_V, FREQS, [dt], ue_orientations=ORT[:4], tau_ref=tref).cpu().numpy()
    H1 = synthesize(r1, PANEL_4x8_V, BS_ORT, ISO_V, FREQS, [0.0], ue_orientations=ORT[:4], tau_ref=tref).cpu().numpy()
    tref1 = np.array([r1.tau[i][r1.valid[i]].min() for i in range(4)])
    H1n = synthesize(r1, PANEL_4x8_V, BS_ORT, ISO_V, FREQS, [0.0], ue_orientations=ORT[:4], tau_ref=tref1).cpu().numpy()
    c = lambda a, b: np.vdot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b))
    fixed = [c(H0[i], H1[i]) for i in range(4)]
    renorm = [c(H0[i], H1n[i]) for i in range(4)]
    RESULTS["phase_continuity"] = {"fixed_ref_abs": [abs(x) for x in fixed],
                                   "fixed_ref_angle_rad": [float(np.angle(x)) for x in fixed],
                                   "renormalised_angle_rad": [float(np.angle(x)) for x in renorm]}
    # The purpose: no phase jump with a fixed reference delay (per-trace normalisation jumps by 2.4-2.9 rad).
    # |correlation| also reflects paths appearing or vanishing over 0.14 m: >= 0.993 on 2.0.1, 0.965 on 2.2.0 and
    # 0.987 on 2.2.1+weber.1 for the second receiver (campus_rt/results/sionna_weber), hence the looser bound.
    assert max(abs(np.angle(x)) for x in fixed) < 0.2 and min(abs(x) for x in fixed) > 0.95, fixed


def test_guard_splits_and_matches_reference():
    scene = _scene()
    small = TraceConfig(**{**PASS1.to_dict(), "max_num_paths_per_src": 60_000})   # one receiver stores <= 22k
    ref = GuardedTracer(scene, PASS1, GuardConfig(batch=1)).trace(BS_POS, np.zeros(3), RX)
    raw = GuardedTracer(scene, small, GuardConfig(batch=len(RX))).trace(BS_POS, np.zeros(3), RX)
    pw = lambda r: np.sort(np.where(r.valid, r.path_power(), 0), 1)[:, ::-1]
    a, b = pw(ref), pw(raw)
    tot = lambda x: 10 * np.log10(x.sum(1))
    RESULTS["guard"] = {"batches_small_buffer": raw.meta["batches"], "batches_reference": ref.meta["batches"],
                        "paths_ref": ref.valid.sum(1).tolist(), "paths_small": raw.valid.sum(1).tolist(),
                        "total_power_diff_db": (tot(b) - tot(a)).tolist()}
    # The 50 strongest paths per receiver, sorted by power. Sionna returns some paths twice (LESSONS 25, 45) and
    # the tracer keeps one copy; when two copies differ slightly, GPU ordering decides which, so a few entries may
    # differ beyond 4e-3 while path counts and the total power agree.
    rel = np.abs(b[:, :50] - a[:, :50]) / np.maximum(a[:, :50], 1e-300)
    RESULTS["guard"]["top50_rel_dev_max"] = float(rel.max())
    RESULTS["guard"]["top50_share_beyond_4e-3"] = float(np.mean(rel > 4e-3))
    assert len(raw.meta["batches"]) > 1
    assert np.abs(ref.valid.sum(1) - raw.valid.sum(1)).max() <= 1
    assert np.mean(rel > 4e-3) <= 0.02 and np.abs(tot(b) - tot(a)).max() < 0.01
    # A 20-candidate buffer: the guard must either refuse (GuardError) or enlarge the buffer until nothing is lost.
    # 2.0.1 raised; on 2.2.x the candidate counter keeps counting past the buffer, so the guard doubles it to
    # 40960 and the result equals the reference.
    try:
        tiny = GuardedTracer(scene, TraceConfig(**{**PASS1.to_dict(), "max_num_paths_per_src": 20}),
                             GuardConfig(batch=1)).trace(BS_POS, np.zeros(3), RX[:1])
        raised = False
        lossless = (abs(int(tiny.valid.sum()) - int(ref.valid[:1].sum())) <= 1
                    and abs(float(tot(pw(tiny))[0] - tot(a[:1])[0])) < 0.01)
    except GuardError:
        raised, lossless = True, True
    RESULTS["guard"]["tiny_buffer"] = {"raised": raised, "lossless": lossless}
    assert raised or lossless


def _dump():
    out = os.environ.get("STAGE0_OUT")
    if out:
        Path(out).write_text(json.dumps(RESULTS, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def teardown_module(module):  # pytest hook
    _dump()


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {str(e)[:500]}")
    _dump()
    sys.exit(1 if fails else 0)
