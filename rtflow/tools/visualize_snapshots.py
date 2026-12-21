"""Snapshot figures of the campus channels: rays in the scene and channel heatmaps.

Usage (from the site folder, CUDA): python -s $RTFLOW/tools/visualize_snapshots.py <out_dir>
For a few stage-3 probes (B6: 12-sided trunks, the chosen first and diffuse passes):
  rays_<probe>_<wood>.png      3D render of the 30 strongest traced paths (Sionna's renderer), depth 3, buildings clipped
                               at 12 m; red: base station, green: user; segment colours: grey before the first interaction,
                               light blue after a specular reflection, purple after a diffraction
  top_<probe>_<wood>.png       top view: buildings, trunks, the 25 strongest paths coloured by power
  heat_<probe>_<wood>.png      channel heatmaps of the 4 x 8 panel from the stored raw paths (rtlib.synth):
                               antenna domain (4 x 8, centre PRB), beam domain (2D DFT, 4x oversampled),
                               antenna x frequency (32 x 106 PRBs), time x frequency (one element, 200 ms at 1 ms)
  heat_umi.png                 the same views for one pre-training UMi user (14 RBGs, data/mix train, 3 km/h)
The ray renders are traced again here because the raw-path store keeps no interaction points; the local
sionna-rt (2.2.0) finds the same geometric paths as 2.0.1 (LESSONS 38 concerns diffraction amplitudes, not geometry).
Time evolution: one snapshot carried by Doppler (UE at 1.5 m/s along the road), which holds within about 0.25 m.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
from rtlib.devices import ISO_V, PANEL_4x8_V  # noqa: E402
from rtlib.layout import load_layout  # noqa: E402
from rtlib.rawpaths import RawPaths  # noqa: E402
from rtlib.scene import read_ply  # noqa: E402
from rtlib.synth import synthesize  # noqa: E402

B6 = ROOT / "results/campus_pku/v04/sim_check/stage3/B6"
PROBES = {7: "LOS, main road, 65 m from N", 115: "NLOS, side street, 66 m from J",
          101: "LOS, 29 m from J, most sensitive to trunk wood"}
WOODS = {7: ["dry"], 115: ["dry"], 101: ["dry", "live"]}
RUN = {"dry": "t12_dry", "live": "t12_moist"}
_PRB = np.array([(-106 * 12 / 2 + 12 * p + 5.5) * 15e3 for p in range(106)])
TIMES = np.arange(200) * 1e-3
SPEED = 1.5


def probe_table():
    P = json.loads((ROOT / "channels/campus_pku/probes_v1.json").read_text())
    return {p["id"]: p for p in P["probes"]}, {b["name"]: b for b in P["base_stations"]}


def road_direction(road: str):
    L = load_layout("campus_pku", 2)
    cx, cy, ex, ey = L["user_area"]["roads"][int(road)]
    return np.array([1.0, 0, 0]) if ex >= ey else np.array([0, 1.0, 0])


def load_scene(wood: str):
    from rtlib.materials import bind_materials, load_library, vegetation_permittivity
    from rtlib.scene import load_campus
    scene, _ = load_campus("v04", "simple", True, 1, rt_dir="rt_t12")
    if wood == "live":
        lib = load_library(1)
        e, s = vegetation_permittivity(3.5, 0.5)
        lib["entries"]["tree_wood"] = {**lib["entries"]["tree_wood"], "model": {"law": [e, 0.0, s, 0.0], "validity_ghz": [3.4, 3.6]}}
        bind_materials(scene, lib, {k: k for k in lib["entries"]}, suffix="~live")
    return scene


def trace(scene, bs, pos):
    import sionna.rt as rt
    for n in list(scene.transmitters) + list(scene.receivers):
        scene.remove(n)
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="tr38901", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(rt.Transmitter(name="bs", position=list(map(float, bs["position"])), orientation=list(map(float, bs["orientation"]))))
    scene.add(rt.Receiver(name="ue", position=list(map(float, pos))))
    return rt.PathSolver()(scene, max_depth=3, samples_per_src=20_000_000, max_num_paths_per_src=1_000_000, los=True,
                           specular_reflection=True, diffuse_reflection=False, refraction=False, diffraction=True,
                           edge_diffraction=False, diffraction_lit_region=True, synthetic_array=True, seed=7)


def path_polylines(paths, bs_pos, ue_pos):
    a_re, a_im = paths.a
    a = (np.array(a_re) + 1j * np.array(a_im)).reshape(-1)
    valid = np.array(paths.valid).reshape(-1)
    V = np.array(paths.vertices)                                   # [depth, rx, tx, paths, 3]
    V = V.reshape(V.shape[0], -1, 3)
    it = np.array(paths.interactions).reshape(V.shape[0], -1)
    lines, power = [], []
    for p in np.nonzero(valid)[0]:
        pts = [bs_pos] + [V[d, p] for d in range(V.shape[0]) if it[d, p] != 0] + [ue_pos]
        lines.append(np.array(pts)); power.append(abs(a[p]) ** 2)
    return lines, np.array(power)


def top_view(path_png, lines, power, bs, pos, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection, LineCollection
    rt_dir = ROOT / "modeling/campus_pku/v04/rt_t12/simple"
    fig, ax = plt.subplots(figsize=(8, 7))
    for f in ("brick_wall", "concrete_wall", "window_glass", "coated_glass"):
        V, Fc = read_ply(rt_dir / f"{f}.ply")[:2]
        V, Fc = np.asarray(V), np.asarray(Fc)
        tri = V[Fc]
        nz = np.abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2])
        roof = (nz > 1e-6) & (tri[:, :, 2].min(1) > 2.5)
        ax.add_collection(PolyCollection(tri[roof][:, :, :2], facecolor="0.80", edgecolor="0.80", lw=0.2))
    Vt = np.asarray(read_ply(rt_dir / "tree_wood.ply")[0])
    b = Vt[Vt[:, 2] < 0.01]
    ax.scatter(b[:, 0], b[:, 1], s=1, c="tab:green", label="trunks")
    order = np.argsort(-power)[:25]
    rel = 10 * np.log10(power[order] / power.max())
    cmap = plt.get_cmap("viridis")
    norm = (rel + 40) / 40
    for k in order[::-1]:
        r = 10 * np.log10(power[k] / power.max())
        ax.plot(lines[k][:, 0], lines[k][:, 1], color=cmap(max(0, (r + 40) / 40)), lw=0.6 + 2.0 * max(0, (r + 40) / 40))
    ax.plot(*bs["position"][:2], "r^", ms=10, label=f"base station {bs['name']}")
    ax.plot(*pos[:2], "ko", ms=6, label="user")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-40, 0))
    fig.colorbar(sm, ax=ax, label="path power relative to the strongest (dB)", shrink=0.7)
    allp = np.concatenate([l[:, :2] for l in lines] + [np.array([bs["position"][:2], pos[:2]])])
    lo, hi = allp.min(0) - 25, allp.max(0) + 25
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title(title, fontsize=10); ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(path_png, dpi=140); plt.close(fig)


def render(scene, paths, png, bs, pos, keep=30):
    """Aerial oblique view, buildings clipped at 12 m so that the street is visible; the `keep` strongest paths."""
    import mitsuba as mi
    import sionna.rt as rt
    a_re, a_im = paths.a
    pw = (np.array(a_re) ** 2 + np.array(a_im) ** 2).reshape(-1)     # one transmitter, one receiver
    v = np.array(paths.valid)
    vf = v.reshape(-1)
    thr = np.sort(pw[vf])[-min(keep, int(vf.sum()))]
    paths._valid = mi.TensorXb((vf & (pw >= thr)).reshape(v.shape))
    mid = (np.array(bs["position"]) + np.array(pos)) / 2
    d = np.array(pos) - np.array(bs["position"]); d[2] = 0
    L = max(np.linalg.norm(d), 60.0)
    u = d / max(np.linalg.norm(d), 1e-6)
    side = np.array([-u[1], u[0], 0])
    cam = rt.Camera(position=list(map(float, mid - 0.4 * L * u + 1.4 * L * side + np.array([0, 0, 2.8 * L]))),
                    look_at=list(map(float, mid)))
    scene.render_to_file(camera=cam, filename=str(png), paths=paths, resolution=(1400, 900), num_samples=64,
                         show_devices=True, show_orientations=False, clip_at=12.0, fov=55)
    paths._valid = mi.TensorXb(v)


def heat_views(H):
    """H [T, F, M] with M in Sionna's element order (column by column, top row first)."""
    h0 = H[0, H.shape[1] // 2]                                      # t = 0, centre frequency
    grid = h0.reshape(8, 4).T                                       # [row, column]
    Ht = H[0].reshape(H.shape[1], 8, 4).transpose(0, 2, 1)          # [F, row, column]
    beam = np.abs(np.fft.fftshift(np.fft.fft2(Ht, s=(16, 32)), axes=(1, 2))) ** 2
    return {"ant": 20 * np.log10(np.abs(grid) + 1e-30), "beam": 10 * np.log10(beam.mean(0) + 1e-30),
            "sf": 20 * np.log10(np.abs(H[0]).T + 1e-30), "tf": 20 * np.log10(np.abs(H[:, :, 0]) + 1e-30)}


def heat_png(png, H, title, f_mhz, t_ms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    v = heat_views(H)
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8), gridspec_kw={"width_ratios": [1, 1.4, 1.6, 1.6]})
    def show(a, img, xt, yt, ext=None, asp="auto"):
        m = np.max(img)
        im = a.imshow(img, origin="upper" if ext is None else "lower", extent=ext, aspect=asp, vmin=m - 30, vmax=m, cmap="viridis")
        a.set_xlabel(xt); a.set_ylabel(yt); fig.colorbar(im, ax=a, label="dB", shrink=0.85)
    show(ax[0], v["ant"], "column (horizontal)", "row (vertical, top first)", asp="equal")
    ax[0].set_title("antenna domain, centre frequency", fontsize=9)
    show(ax[1], v["beam"], "horizontal spatial frequency", "vertical spatial frequency", ext=[-0.5, 0.5, -0.5, 0.5])
    ax[1].set_title("beam domain (2D DFT, mean over frequency)", fontsize=9)
    show(ax[2], v["sf"], "frequency (MHz)", "antenna element", ext=[f_mhz[0], f_mhz[-1], 0.5, 32.5])
    ax[2].set_title("antenna x frequency, t = 0", fontsize=9)
    show(ax[3], v["tf"].T, "time (ms)", "frequency (MHz)", ext=[t_ms[0], t_ms[-1], f_mhz[0], f_mhz[-1]])
    ax[3].set_title("time x frequency, element 1", fontsize=9)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(png, dpi=130); plt.close(fig)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    prs, bss = probe_table()
    P = json.loads((ROOT / "channels/campus_pku/probes_v1.json").read_text())
    notes = {}
    for pid, desc in PROBES.items():
        p = prs[pid]; bs = bss[p["bs"]]; pos = np.array(p["position"])
        order = [q["id"] for q in P["probes"] if q["bs"] == p["bs"]]
        k = order.index(pid)
        ue = np.random.default_rng(1000 + pid).uniform(-np.pi / 2, np.pi / 2, 3)
        v = SPEED * road_direction(p["road"])
        for wood in WOODS[pid]:
            tag = f"{pid}_{wood}"
            # heatmaps from the stored production paths (first pass + diffuse pass)
            import os
            Hs = 0
            if os.environ.get("ONLY_RAYS"):
                ps_list = ()
            else:
                ps_list = (1, 2)
            for ps in ps_list:
                r = RawPaths.load(B6 / RUN[wood] / "raw" / f"{p['bs']}_pass{ps}")
                sel = RawPaths(r.a[k:k + 1], r.tau[k:k + 1], r.k_t[k:k + 1], r.k_r[k:k + 1], r.doppler[k:k + 1],
                               r.types[k:k + 1], r.valid[k:k + 1], r.meta, None if r.prims is None else r.prims[k:k + 1])
                sel = sel.masked(sel.valid)                         # drop the padding of the other receivers
                step = max(1, int(2e8 // max(sel.num_paths * len(_PRB) * 16, 1)))
                Hs = Hs + np.concatenate([synthesize(sel, PANEL_4x8_V, np.array(bs["orientation"]), ISO_V, _PRB,
                                                     TIMES[t0:t0 + step], ue_orientations=ue[None],
                                                     velocities=v[None]).cpu().numpy()[0]
                                          for t0 in range(0, len(TIMES), step)], 0)
            if ps_list:
                heat_png(out / f"heat_{tag}.png", Hs, f"probe {pid} ({desc}), {wood} trunks: 4 x 8 panel channel",
                         _PRB / 1e6, TIMES * 1e3)
            # rays
            scene = load_scene(wood)
            paths = trace(scene, bs, pos)
            lines, power = path_polylines(paths, np.array(bs["position"]), pos)
            top_view(out / f"top_{tag}.png", lines, power, bs, pos,
                     f"probe {pid} ({desc}), {wood} trunks: 25 strongest of {len(lines)} paths (depth 3)")
            render(scene, paths, out / f"rays_{tag}.png", bs, pos)
            notes[tag] = {"paths": len(lines), "description": desc}
            print(tag, "done", len(lines), "paths", flush=True)
    if os.environ.get("ONLY_RAYS"):
        return
    # one pre-training UMi user for comparison
    import torch
    from rtlib.metrics import _eiw_code
    d = torch.load(_eiw_code() / "data/mix/train.pt", mmap=True)
    ep = [i for i in range(len(d["scenario"])) if d["scenario"][i] == d["scenarios"].index("umi") and float(d["speed_kmh"][i]) == 3.0][0]
    Hu = d["H"][ep, :200, 0].numpy()                                 # [T, G=14, M]
    rbg = np.array([np.mean(_PRB[g * 8:min((g + 1) * 8, 106)]) for g in range(14)])
    heat_png(out / "heat_umi.png", Hu, f"pre-training UMi (data/mix train, episode {ep}, user 1, 3 km/h): 14 RBGs",
             rbg / 1e6, np.arange(200))
    (out / "notes.json").write_text(json.dumps(notes, indent=1))


if __name__ == "__main__":
    main()
