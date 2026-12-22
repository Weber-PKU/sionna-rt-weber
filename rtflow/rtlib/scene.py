"""Loading campus scenes with the material library, and auditing their radio meshes.

load_campus() loads an exported scene version and binds the library entries by name (the XML materials are
placeholders). audit_mesh() counts, per PLY, the edges that Sionna can use for diffraction: an edge diffracts
only if exactly two faces of the same mesh share it and they are not coplanar (sionna/rt/utils/wedges.py).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .materials import bind_materials, load_library
from .paths import site_id, site_root


def scene_xml(version: str = "v04", detail: str = "simple", clutter: bool = True, site: str | None = None,
              root: Path | None = None, rt_dir: str = "rt") -> Path:
    """modeling/<site>/<version>/<rt_dir>/<detail>/<site>[_noclutter].xml of the site (default: the current site);
    rt_dir names an export variant of the version (e.g. rt_t24: v04 with 24-sided trunks)."""
    root = site_root() if root is None else Path(root)
    site = site_id() if site is None else site
    old = root / f"modeling/{site}/{version}/rt/{site}.xml"          # exports before the detail levels (our versions 1 to 3)
    if old.exists():
        return old
    return root / f"modeling/{site}/{version}/{rt_dir}/{detail}/{site}{'' if clutter else '_noclutter'}.xml"


def load_campus(version: str = "v04", detail: str = "simple", clutter: bool = True, library_version: int = 1,
                frequency_hz: float = 3.5e9, scattering: bool = True, root: Path | None = None, rt_dir: str = "rt",
                xml: Path | None = None):
    """(scene, {object: library entry}) with every surface bound to its library entry. xml: load this file (the copy a
    run keeps in scene/) instead of the site's export; version still names the binding."""
    import sionna.rt as rt
    from .materials import V03_BINDING
    src = Path(xml) if xml is not None else scene_xml(version, detail, clutter, root=root, rt_dir=rt_dir)
    scene = rt.load_scene(str(src), merge_shapes=True)
    scene.frequency = frequency_hz
    lib = load_library(library_version)
    binding = {**V03_BINDING, **{f"placeholder-{e}": e for e in lib["entries"]}}      # both kinds of export; their names differ
    return scene, bind_materials(scene, lib, binding, scattering=scattering)


# ---------------------------------------------------------------------------------------------- mesh audit
def read_ply(path: Path):
    b = Path(path).read_bytes()
    end = b.index(b"end_header") + len(b"end_header\n")
    hdr = b[:end].decode("ascii", errors="replace")
    nv = int(re.search(r"element vertex (\d+)", hdr).group(1))
    nf = int(re.search(r"element face (\d+)", hdr).group(1))
    V = np.frombuffer(b, dtype="<f4", count=nv * 3, offset=end).reshape(nv, 3)
    F = np.frombuffer(b, dtype=np.dtype([("n", "u1"), ("i", "<i4", (3,))]), count=nf, offset=end + nv * 12)
    assert (F["n"] == 3).all()
    return V.astype(np.float64), F["i"].astype(np.int64)


def audit_mesh(folder: Path, flat_deg: float = 5.0) -> dict:
    """Per PLY: triangles, edges with one face (open), two faces (manifold), more (non-manifold), and the
    manifold edges whose faces are not coplanar within flat_deg degrees (candidate diffraction wedges), with
    their total length."""
    out = {}
    for ply in sorted(Path(folder).glob("*.ply")):
        V, F = read_ply(ply)
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        face = np.tile(np.arange(len(F)), 3)
        Es = np.sort(E, 1)
        u, inv, cnt = np.unique(Es, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        man = np.nonzero(cnt == 2)[0]
        order = np.argsort(inv, kind="stable")
        first = np.searchsorted(inv[order], man)
        f0, f1 = face[order[first]], face[order[first + 1]]
        cosang = np.abs(np.einsum("ij,ij->i", n[f0], n[f1]))
        sharp = cosang < np.cos(np.radians(flat_deg))
        L = np.linalg.norm(V[u[man, 0]] - V[u[man, 1]], axis=1)
        out[ply.stem] = {"triangles": int(len(F)), "open": int((cnt == 1).sum()), "manifold": int(len(man)),
                         "non_manifold": int((cnt > 2).sum()), "sharp_wedges": int(sharp.sum()),
                         "sharp_wedge_length_m": float(L[sharp].sum())}
    return out
