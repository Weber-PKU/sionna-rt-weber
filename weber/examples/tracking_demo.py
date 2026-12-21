"""Path tracking with sionna-rt 2.2.1+weber.3, in Sionna's own street-canyon scene.

A receiver walks 1 m in 1 cm steps past a car that drives along the street. Rays are launched only every
`DISCOVER` steps to find interaction chains (types, objects, triangles); every step re-solves the pooled chains
on the moved scene with PathSolver.evaluate_chains (image method, no rays). The tracked channel is compared with a
fresh ray launch at every step.

Run:  python tracking_demo.py            (GPU if available, else CPU: python tracking_demo.py --cpu)
"""
import argparse
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--discover", type=int, default=10, help="launch rays every this many steps")
args = ap.parse_args()

import mitsuba as mi  # noqa: E402
mi.set_variant("llvm_ad_mono_polarized" if args.cpu else "cuda_ad_mono_polarized")
import sionna.rt as rt  # noqa: E402

print("sionna-rt", rt.__version__)
scene = rt.load_scene(rt.scene.simple_street_canyon_with_cars, merge_shapes=False)
scene.frequency = 3.5e9
scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
scene.add(rt.Transmitter("tx", position=[-30.0, 0.0, 10.0]))
rx = rt.Receiver("rx", position=[10.0, -3.0, 1.5], velocity=[1.0, 0.0, 0.0])
scene.add(rx)
car = next(o for n, o in scene.objects.items() if "car" in n)
car_start = np.array(car.position.numpy()).ravel()
car.velocity = [0.0, 6.0, 0.0]

solver = rt.PathSolver()
KW = dict(max_depth=5, los=True, specular_reflection=True, diffuse_reflection=False, refraction=False,
          diffraction=False, synthetic_array=True)
freqs = np.linspace(3.5e9 - 9.54e6, 3.5e9 + 9.54e6, 14)        # 14 RBG centres of a 20 MHz carrier (approx.)


def move(k):
    rx.position = [10.0 + 0.01 * k, -3.0, 1.5]                  # 1 cm per step
    car.position = (car_start + np.array([0.0, 0.06 * k, 0.0])).tolist()   # 6 cm per step


def path_table(paths):
    """{solved chain (types, objects, triangles): (a, tau)} of the valid paths. Two pooled chains can solve to the
    same path (a reflection point that slid onto a coplanar triangle of the same object, e.g. a moving car); keyed by
    the solved chain, each path is counted once."""
    t = np.asarray(paths.interactions.numpy())[:, 0, 0]          # [D, P]
    o = np.asarray(paths.objects.numpy())[:, 0, 0]
    p = np.asarray(paths.primitives.numpy())[:, 0, 0]
    v = np.asarray(paths.valid.numpy())[0, 0]
    a_re, a_im = paths.a
    a = (np.asarray(a_re.numpy()) + 1j * np.asarray(a_im.numpy())).reshape(-1)
    tau = np.asarray(paths.tau.numpy()).reshape(-1)
    o = np.where(t == 0, 0, o); p = np.where(t == 0, 0, p)
    return {(tuple(t[:, j]), tuple(o[:, j]), tuple(p[:, j])): (a[j], tau[j]) for j in np.nonzero(v)[0]}


def cfr(table):
    a = np.array([x[0] for x in table.values()]); tau = np.array([x[1] for x in table.values()])
    return (a[None, :] * np.exp(-2j * np.pi * freqs[:, None] * tau[None, :])).sum(1)


pool, nmse, t_track, t_launch, n_pool = set(), [], [], [], []
for k in range(args.steps + 1):
    move(k)
    tt = time.time(); ref = solver(scene, samples_per_src=10**6, seed=k, **KW); t_launch.append(time.time() - tt)
    if k % args.discover == 0:                                   # discovery: add the chains this launch found
        pool |= set(path_table(ref))
    keys = sorted(pool)
    T = np.array([c[0] for c in keys], np.uint32); O = np.array([c[1] for c in keys], np.uint32)
    P = np.array([c[2] for c in keys], np.uint32)
    tt = time.time()
    trk = solver.evaluate_chains(scene, np.zeros(len(keys), np.uint32), np.zeros(len(keys), np.uint32),
                                 T, O, P, diffraction=False)
    t_track.append(time.time() - tt)
    h_ref, h_trk = cfr(path_table(ref)), cfr(path_table(trk))
    nmse.append(10 * np.log10(np.sum(np.abs(h_trk - h_ref) ** 2) / np.sum(np.abs(h_ref) ** 2)))
    n_pool.append(len(keys))
    if k % 10 == 0:
        print(f"step {k:3d}  rx x={10 + 0.01 * k:.2f} m  pool {len(keys):3d} chains  "
              f"tracked vs fresh launch {nmse[-1]:7.1f} dB  ({t_track[-1] * 1e3:.0f} ms vs {t_launch[-1] * 1e3:.0f} ms)")

nmse = np.array(nmse)
print(f"\n{args.steps} steps: tracked vs fresh launch NMSE median {np.median(nmse):.1f} dB, worst {nmse.max():.1f} dB; "
      f"solve {np.median(t_track[1:]) * 1e3:.0f} ms vs launch {np.median(t_launch[1:]) * 1e3:.0f} ms per step (median)")
