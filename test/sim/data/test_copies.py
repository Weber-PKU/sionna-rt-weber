"""When two rows are the same path. NumPy only."""
import time

import numpy as np
import pytest
from sionna.rt.sim.data.copies import SAME_DIRECTION, first_of_same, kind_of, row_hash

TELLS_APART = ("kind", "tau", "k_t", "k_r", "a")
ULP = 1.2e-13                                         # of a delay near 1 us in single precision


def some_paths(n: int, seed: int = 0, users: int = 4) -> dict:
    rng = np.random.default_rng(seed)
    unit = lambda: (lambda v: (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32))(rng.normal(size=(n, 3)))
    types, objects = np.tile([1, 8, 0], (n, 1)), np.tile([4, 7, -1], (n, 1))
    return {"kind": kind_of(rng.integers(0, users, n), types, objects),
            "tau": np.float32(rng.uniform(1e-7, 2e-6, n)).astype(np.float64), "k_t": unit(), "k_r": unit(),
            "a": (rng.normal(size=(n, 2, 2)) + 1j * rng.normal(size=(n, 2, 2))).astype(np.complex64)}


def joined(*parts: dict) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def rows(paths: dict, i) -> dict:
    return {k: v[i].copy() for k, v in paths.items()}


def first(paths: dict) -> list:
    return first_of_same(*(paths[k] for k in TELLS_APART)).tolist()


def test_copies_that_differ_by_rounding_are_found_at_any_value():
    """Wherever a value lies: on a grid, about one in ten of these pairs would fall into two cells."""
    paths, rng = some_paths(20_000), np.random.default_rng(1)
    copies = rows(paths, slice(None, None, 2))
    copies["tau"] += rng.integers(-2, 3, len(copies["tau"])) * ULP
    copies["k_t"] += rng.uniform(-1.2e-4, 1.2e-4, copies["k_t"].shape).astype(np.float32)
    copies["a"] *= 1 + 1e-4
    assert first(joined(paths, copies)) == [*range(20_000), *range(0, 20_000, 2)]


def test_paths_that_differ_in_one_respect_stay_apart():
    one = some_paths(1)
    changes = {"kind": lambda x: x + np.uint64(1), "tau": lambda x: x + 1e-11, "k_t": lambda x: x + np.float32(1.4e-3),
               "k_r": lambda x: x - np.float32(1.4e-3), "a": lambda x: 1.05 * x}
    for name, change in changes.items():
        other = {**rows(one, slice(None)), name: change(one[name])}
        assert first(joined(one, other)) == [0, 1], name


def test_a_copy_is_found_however_many_other_paths_lie_between():
    """Fifty paths of the same kind have a delay between those of two copies, and other directions."""
    one, between = some_paths(1), some_paths(50, seed=3)
    copy = {**rows(one, slice(None)), "tau": one["tau"] + 3e-13, "k_t": one["k_t"] + np.float32(5e-5)}
    between.update(kind=np.repeat(one["kind"], 50), tau=one["tau"] + np.linspace(0, 3e-13, 50))
    assert first(joined(one, between, copy)) == [*range(51), 0]


@pytest.mark.parametrize("tau", [1e-7, 1e-6, 5e-6, 2e-5])
def test_the_tolerance_of_the_delay_grows_with_the_delay(tau):
    """Two steps of single precision are the same path at every length, and 10 mm are not."""
    one = {**some_paths(1), "tau": np.array([float(np.float32(tau))])}
    step = float(np.spacing(np.float32(tau)))
    assert first(joined(one, {**one, "tau": one["tau"] + 2 * step})) == [0, 0]
    assert first(joined(one, {**one, "tau": one["tau"] + 3.3e-11})) == [0, 1]


def test_a_copy_of_a_copy_is_a_copy_whatever_the_order():
    """Five paths in a row, each within the tolerance of the next one only: all are the first of them."""
    one = some_paths(1)
    chain = joined(*[{**one, "k_t": one["k_t"] + np.float32(0.8 * SAME_DIRECTION * n)} for n in range(5)])
    for order in ([0, 1, 2, 3, 4], [4, 2, 0, 1, 3], [3, 0, 4, 1, 2]):
        assert first(rows(chain, order)) == [0] * 5


def test_nothing_or_one_to_compare():
    assert first(rows(some_paths(1), slice(0, 0))) == [] and first(some_paths(1)) == [0]


def test_a_million_paths_take_seconds():
    """The diffuse pass of a run compares that many."""
    paths, start = some_paths(1_000_000, users=8), time.perf_counter()
    assert first(paths) == list(range(1_000_000))
    assert time.perf_counter() - start < 20


def test_the_kind_of_a_path_is_its_user_and_its_interactions():
    types, objects = np.array([[1, 2], [1, 2], [2, 1], [1, 2]]), np.array([[5, 6], [5, 7], [5, 6], [5, 6]])
    kind = kind_of(np.array([0, 0, 0, 1]), types, objects)
    assert len(set(kind.tolist())) == 4 and kind_of([0], types[:1], objects[:1])[0] == kind[0]


def test_row_hash_is_the_same_in_every_process_and_sees_every_column():
    rows = np.arange(12).reshape(3, 4)
    assert row_hash(rows).tolist() == [7671855062616147039, 6087853411924473163, 4503851774076911328]
    assert len(set(row_hash(np.concatenate([rows, rows[:, ::-1]])).tolist())) == 6


def test_no_path_at_all():
    none = np.zeros((0, 6), int)
    kind = kind_of(np.zeros(0, int), none, none)
    assert kind.shape == (0,)
    assert first_of_same(kind, np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2, 2), complex)).shape == (0,)
