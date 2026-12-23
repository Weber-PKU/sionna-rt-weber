"""What the solving of chains does around the solver of Sionna. No GPU."""
import numpy as np
from sionna.rt.sim.data.copies import kind_of
from sionna.rt.sim.engine.solve import each_path_once


def some_paths(n: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    unit = lambda: (lambda v: (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32))(rng.normal(size=(n, 3)))
    types, objects = np.tile([1, 8, 0], (n, 1)), np.tile([4, 7, -1], (n, 1))
    return {"chain": np.arange(n) * 10, "kind": kind_of(rng.integers(0, 4, n), types, objects),
            "tau": np.float32(rng.uniform(1e-7, 2e-6, n)).astype(np.float64), "k_t": unit(), "k_r": unit(),
            "fd": np.zeros(n), "a": (rng.normal(size=(n, 2, 2)) + 1j * rng.normal(size=(n, 2, 2))).astype(np.complex64)}


def joined(*parts: dict) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def rows(paths: dict, i) -> dict:
    return {k: v[i].copy() for k, v in paths.items()}


def test_a_path_that_two_chains_give_is_kept_once_and_the_other_chain_is_named():
    paths = some_paths(1000)
    copies = rows(paths, slice(None, None, 2))
    copies["chain"] += 1
    once = each_path_once(joined(copies, paths))
    assert np.array_equal(once["chain"], paths["chain"]) and np.array_equal(once["a"], paths["a"])
    assert np.array_equal(once["alias"], np.stack([copies["chain"], paths["chain"][::2]], 1))


def test_a_path_that_many_chains_give_comes_from_the_first_of_them():
    one = some_paths(1)
    many = joined(*[{**one, "chain": np.array([c])} for c in (9, 3, 7, 5, 8, 4, 6)])
    once = each_path_once(many)
    assert once["chain"].tolist() == [3] and sorted(once["alias"].tolist()) == [[c, 3] for c in range(4, 10)]


def test_no_path_at_all():
    assert len(each_path_once(rows(some_paths(1), slice(0, 0)))["alias"]) == 0
