"""Guarded ray tracing: one base station per call, receivers in batches, and a check that no path was lost.

Sionna's PathSolver keeps one candidate buffer of max_num_paths_per_src entries per source, shared by all
receivers of the call, and drops candidates silently once it is full; specular chains are also
de-duplicated through two hash tables of max(max_num_paths_per_src, SBCandidateGenerator.MIN_SPEC_COUNT_SIZE)
slots per source, where a collision drops a new chain (about 2 x occupancy of them) and makes the result
depend on the GPU's atomic ordering (LESSONS.md entry 5). One receiver at depth 3 on the v03 mesh already
stores about 19,000 candidates. GuardedTracer enlarges the hash tables without enlarging the buffer (the
class constant, 4 bytes per slot and table), reads the number of stored candidates after every call and
splits the receiver batch (down to one receiver) until

    fill      = stored / max_num_paths_per_src      <= fill_limit
    occupancy = stored / hash table size            <= occupancy_limit

A single receiver that still exceeds the limits raises GuardError. Every call's numbers are kept in
RawPaths.meta['batches'] so that a run can prove it lost nothing.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from .devices import ISO_VH, ArraySpec
from .rawpaths import RawPaths


class GuardError(RuntimeError):
    pass


@dataclass
class TraceConfig:
    """Arguments of sionna.rt.PathSolver, all explicit (defaults differ between versions and solvers)."""
    max_depth: int = 4
    samples_per_src: int = 2_000_000
    max_num_paths_per_src: int = 1_000_000
    los: bool = True
    specular_reflection: bool = True
    diffuse_reflection: bool = False
    refraction: bool = False
    diffraction: bool = True
    edge_diffraction: bool = False
    diffraction_lit_region: bool = True
    seed: int = 1

    def solver_kwargs(self) -> dict:
        d = asdict(self)
        d["synthetic_array"] = True
        return d

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GuardConfig:
    batch: int = 8                  # receivers per call to start with
    fill_limit: float = 0.5         # stored candidates / max_num_paths_per_src
    occupancy_limit: float = 0.002  # stored candidates / hash table slots (false-duplicate drops ~ 2x this)
    table_size: int = 100_000_000   # hash slots per table and source (Sionna's default minimum is 1e6)
    max_table_size: int = 1_000_000_000   # a single receiver may grow the tables up to this (4 bytes x 2 tables each)
    max_paths: int = 8_000_000            # ... and the candidate buffer up to this (about 1.1 kB per candidate)


class GuardedTracer:
    """Trace one transmitter to many receivers with a buffer guard.

    The scene keeps its geometry and materials; this class adds and removes the radio devices it needs and
    sets scene.tx_array / scene.rx_array for each call.
    """

    def __init__(self, scene, cfg: TraceConfig, guard: GuardConfig | None = None, deterministic: bool = False):
        import sionna.rt as rt
        from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator

        self.rt = rt
        self.scene = scene
        self.cfg = cfg
        self.guard = guard or GuardConfig()
        self._set_table(int(self.guard.table_size))
        self.deterministic = bool(deterministic)          # Sionna's deterministic candidate generator (2.2+)
        self.solver = rt.PathSolver(deterministic=True) if deterministic else rt.PathSolver()
        self._stored = None
        inner = self.solver._candidate_generator
        tracer = self

        class _Counting:
            """Pass-through wrapper that records how many candidates the generator stored."""

            def __call__(self, *args, **kwargs):
                buf = inner(*args, **kwargs)
                tracer._stored = int(np.array(buf.paths_counter).reshape(-1)[0])
                return buf

            def __getattr__(self, name):
                return getattr(inner, name)

        self.solver._candidate_generator = _Counting()

    def _set_table(self, slots: int):
        """Sionna reads the class constant at every call: table = max(max_num_paths_per_src, MIN_SPEC_COUNT_SIZE)."""
        from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
        SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = int(slots)
        self.table_size = max(self.cfg.max_num_paths_per_src, int(slots))

    # ------------------------------------------------------------------ devices
    def _clear_devices(self):
        for name in list(self.scene.transmitters):
            self.scene.remove(name)
        for name in list(self.scene.receivers):
            self.scene.remove(name)

    def _add_receivers(self, pos, vel, ort):
        names = []
        for i in range(len(pos)):
            name = f"rx{i}"
            self.scene.add(self.rt.Receiver(name=name, position=[float(v) for v in pos[i]],
                                            orientation=[float(v) for v in ort[i]],
                                            velocity=[float(v) for v in vel[i]]))
            names.append(name)
        return names

    # ------------------------------------------------------------------ tracing
    def trace(self, tx_position, tx_orientation, rx_positions, *, tx_ports: ArraySpec = ISO_VH,
              rx_ports: ArraySpec = ISO_VH, rx_velocities=None, rx_orientations=None, tx_name: str = "bs",
              meta: dict | None = None) -> RawPaths:
        """Trace one transmitter to all receivers; returns RawPaths with receivers in the input order.

        tx_ports / rx_ports: the single-element ports of the trace (ISO_VH for the first pass; the real
        base-station polarization with an isotropic element, e.g. ISO_V, for the diffuse pass).
        """
        rx_positions = np.asarray(rx_positions, float).reshape(-1, 3)
        n = len(rx_positions)
        vel = np.zeros((n, 3)) if rx_velocities is None else np.asarray(rx_velocities, float).reshape(n, 3)
        ort = np.zeros((n, 3)) if rx_orientations is None else np.asarray(rx_orientations, float).reshape(n, 3)
        assert tx_ports.num_rows == tx_ports.num_cols == 1 and rx_ports.num_rows == rx_ports.num_cols == 1, \
            "trace with single-element ports; arrays are synthesised offline"

        self._clear_devices()
        self.scene.tx_array = tx_ports.to_sionna()
        self.scene.rx_array = rx_ports.to_sionna()
        self.scene.add(self.rt.Transmitter(name=tx_name, position=[float(v) for v in tx_position],
                                           orientation=[float(v) for v in tx_orientation]))
        base_meta = {
            "tx": {"name": tx_name, "position": list(map(float, tx_position)),
                   "orientation": list(map(float, tx_orientation)), "ports": tx_ports.to_dict()},
            "rx_ports": rx_ports.to_dict(),
            "frequency_hz": float(self.scene.frequency[0]) if hasattr(self.scene.frequency, "__len__")
            else float(self.scene.frequency),
            "trace": self.cfg.to_dict(),
            "guard_config": asdict(self.guard),
            "hash_table_slots": self.table_size,
            "versions": _versions(),
            **(meta or {}),
        }

        parts = {}
        queue = [(i, min(i + self.guard.batch, n)) for i in range(0, n, self.guard.batch)]
        while queue:
            lo, hi = queue.pop(0)
            names = self._add_receivers(rx_positions[lo:hi], vel[lo:hi], ort[lo:hi])
            t0 = time.time()
            paths = self.solver(scene=self.scene, **self.cfg.solver_kwargs())
            stored = self._stored
            fill = stored / self.cfg.max_num_paths_per_src
            occ = stored / self.table_size
            ok = fill <= self.guard.fill_limit and occ <= self.guard.occupancy_limit
            if ok:
                rp = RawPaths.from_sionna(paths, {
                    **base_meta,
                    "rx_positions": rx_positions[lo:hi].tolist(), "rx_velocities": vel[lo:hi].tolist(),
                    "rx_orientations": ort[lo:hi].tolist(),
                    "guard": {"rx": [lo, hi], "stored": stored, "fill": fill, "occupancy": occ,
                              "table_slots": self.table_size, "max_num_paths_per_src": self.cfg.max_num_paths_per_src,
                              "seconds": time.time() - t0}})
                parts[lo] = rp
            del paths
            for nm in names:
                self.scene.remove(nm)
            if not ok:
                if hi - lo > 1:
                    mid = (lo + hi) // 2
                    queue[:0] = [(lo, mid), (mid, hi)]
                elif fill > self.guard.fill_limit and self.cfg.max_num_paths_per_src < self.guard.max_paths:
                    # one receiver, candidate buffer too full: enlarge it (and with it the table) and solve again
                    from dataclasses import replace
                    self.cfg = replace(self.cfg, max_num_paths_per_src=min(2 * self.cfg.max_num_paths_per_src,
                                                                           self.guard.max_paths))
                    self._set_table(self.table_size)
                    queue.insert(0, (lo, hi))
                elif fill <= self.guard.fill_limit and self.table_size < self.guard.max_table_size:
                    # one receiver, buffer fine, table too full: enlarge the hash tables and solve again
                    need = int(stored / self.guard.occupancy_limit * 1.25)
                    self._set_table(min(max(need, 2 * self.table_size), self.guard.max_table_size))
                    queue.insert(0, (lo, hi))
                else:
                    raise GuardError(f"receiver {lo}: {stored} candidates stored, fill {fill:.3f}, "
                                     f"occupancy {occ:.4f} with {self.table_size:.2e} slots; raise "
                                     f"max_num_paths_per_src or max_table_size")
        self._clear_devices()
        raw = RawPaths.concat([parts[k] for k in sorted(parts)])
        # Sionna returns some paths twice (all with a diffraction; up to 0.23 % of the power on v04): keep one
        n_before = raw.valid.sum(1)
        p_before = np.where(raw.valid, (np.abs(raw.a) ** 2).sum(axis=(1, 2)), 0).sum(1)
        raw = RawPaths.union([raw])
        raw.meta.pop("union_of", None)
        p_after = np.where(raw.valid, (np.abs(raw.a) ** 2).sum(axis=(1, 2)), 0).sum(1)
        share = (p_before - p_after) / np.maximum(p_before, 1e-300)
        raw.meta["duplicates_removed"] = {"per_rx": (n_before - raw.valid.sum(1)).tolist(),
                                          "max_power_share": float(share.max()) if len(share) else 0.0}
        # union() keys on quantised delays and directions and can keep two copies of one chain (LESSONS 60)
        raw, info = raw.drop_chain_duplicates()
        raw.meta["chain_duplicates_removed"] = info
        return raw


def _versions() -> dict:
    import importlib.metadata as md
    out = {}
    for p in ("sionna-rt", "mitsuba", "drjit"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out
