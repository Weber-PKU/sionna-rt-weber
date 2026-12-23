"""PLY files of the radio scene and of the agents, and the audit of the edges that can diffract."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

FACE = np.dtype([("n", "u1"), ("i", "<i4", (3,))])
PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "int32": "<i4"}


def read_ply(path) -> tuple[np.ndarray, np.ndarray]:
    """(vertices [V, 3] float64, triangles [F, 3] int64) of a binary PLY that holds positions and triangles only."""
    b = Path(path).read_bytes()
    end = b.index(b"end_header") + len(b"end_header\n")
    header = b[:end].decode("ascii", errors="replace")
    if "binary_little_endian" not in header:
        raise ValueError(f"{path} is not a binary PLY")
    nv = int(re.search(r"element vertex (\d+)", header).group(1))
    nf = int(re.search(r"element face (\d+)", header).group(1))
    V = np.frombuffer(b, dtype="<f4", count=nv * 3, offset=end).reshape(nv, 3)
    F = np.frombuffer(b, dtype=FACE, count=nf, offset=end + nv * 12)
    assert (F["n"] == 3).all(), f"{path}: only triangles are read"
    return V.astype(np.float64), F["i"].astype(np.int64)


def lowest_point(xml) -> float:
    """The least height of all PLY meshes that a scene file places as they are; -inf if it holds anything else, so that nothing can
    be said. Reads the positions only, whatever else the vertices have."""
    from xml.etree import ElementTree
    low = np.inf
    for shape in ElementTree.parse(xml).getroot().iter("shape"):
        file = next((c.get("value") for c in shape if c.get("name") == "filename"), None)
        if shape.get("type") != "ply" or file is None or shape.find("transform") is not None:
            return -np.inf
        with open(Path(xml).parent / file, "rb") as f:
            header = []
            while not header or header[-1] != "end_header":
                header.append(f.readline().decode("ascii", errors="replace").strip())
            first = next(k for k, line in enumerate(header) if line.startswith("element vertex"))
            fields = [line.split()[1:] for line in header[first + 1:next(k for k, line in enumerate(header) if k > first and not line.startswith("property"))]]
            if "format binary_little_endian 1.0" not in header or not {t for t, _ in fields} <= set(PLY_TYPES):
                return -np.inf
            low = min(low, np.fromfile(f, [(name, PLY_TYPES[t]) for t, name in fields], int(header[first].split()[2]))["z"].min())
    return float(low)


def write_ply(path, vertices: np.ndarray, triangles: np.ndarray) -> bytes:
    """Write what read_ply reads; returns the file's bytes."""
    faces = np.empty(len(triangles), FACE)
    faces["n"], faces["i"] = 3, triangles
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\n"
              f"property float z\nelement face {len(triangles)}\nproperty list uchar int vertex_indices\nend_header\n")
    data = header.encode() + np.asarray(vertices, "<f4").tobytes() + faces.tobytes()
    Path(path).write_bytes(data)
    return data


def audit_mesh(folder, flat_deg: float = 5.0) -> dict:
    """Per PLY of a folder: triangles, edges with one face (open), with two (manifold) and with more (non-manifold), and
    the manifold edges whose faces are not coplanar within flat_deg degrees, with their total length. Only those can
    diffract: Sionna makes a wedge of an edge that exactly two faces of one mesh share (sionna/rt/utils/wedges.py)."""
    return {ply.stem: _audit(*read_ply(ply), flat_deg) for ply in sorted(Path(folder).glob("*.ply"))}


def _audit(V: np.ndarray, F: np.ndarray, flat_deg: float) -> dict:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    face = np.tile(np.arange(len(F)), 3)
    edge, inverse, uses = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    shared = np.nonzero(uses == 2)[0]
    order = np.argsort(inverse, kind="stable")
    first = np.searchsorted(inverse[order], shared)
    a, b = face[order[first]], face[order[first + 1]]
    sharp = np.abs(np.einsum("ij,ij->i", n[a], n[b])) < np.cos(np.radians(flat_deg))
    length = np.linalg.norm(V[edge[shared, 0]] - V[edge[shared, 1]], axis=1)
    return {"triangles": int(len(F)), "open": int((uses == 1).sum()), "manifold": int(len(shared)),
            "non_manifold": int((uses > 2).sum()), "sharp_wedges": int(sharp.sum()), "sharp_wedge_length_m": float(length[sharp].sum())}
