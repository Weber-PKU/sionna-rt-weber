"""The pool of chains: each chain once, what found it, and its growth across a checkpoint. No GPU."""
import numpy as np

from sionna.rt.sim.engine.chains import ChainPool

DEPTH = 3


def found(*chains, ue=0):
    """Chains as a launch brings them; each is a list of triangles, all reflections on object 5."""
    prims = np.array([list(c) + [-1] * (DEPTH - len(c)) for c in chains]).reshape(-1, DEPTH)
    types = (prims >= 0).astype(np.uint8)
    return {"ue": np.full(len(chains), ue), "types": types, "objects": np.where(types, 5, -1), "prims": prims,
            "le": np.full(len(chains), -1)}


def test_a_chain_is_kept_once_with_every_discovery_that_found_it():
    pool = ChainPool(DEPTH)
    assert pool.add(found([1], [1, 2], [1]), 0).tolist() == [0, 1, 0]            # twice in one launch
    assert pool.add(found([1, 2], [3]), 10).tolist() == [1, 2]
    assert pool.add(found([1]), 10).tolist() == [0]                              # a second launch of the same discovery
    start, ms = pool.discoveries()
    assert [ms[a:b].tolist() for a, b in zip(start, start[1:])] == [[0, 10], [0, 10], [10]]
    table = pool.table()
    assert table["first_ms"].tolist() == [0, 0, 10] and table["last_ms"].tolist() == [10, 10, 10]
    assert pool.found_at(10).tolist() == [0, 1, 2] and pool.found_at(0).tolist() == [0, 1] and not len(pool.found_at(5))


def test_a_launch_that_finds_a_chain_twice_at_one_time_logs_it_once():
    pool = ChainPool(DEPTH)
    for _ in range(3):
        pool.add(found([1]), 0)
    assert pool.discoveries()[1].tolist() == [0]


def test_users_and_order_tell_chains_apart():
    pool = ChainPool(DEPTH)
    pool.add(found([1, 2], [2, 1]), 0)
    pool.add(found([1, 2], ue=1), 0)
    assert len(pool) == 3


def test_a_pool_rebuilt_from_its_news_goes_on_as_the_first_one():
    rng, pool, copy = np.random.default_rng(0), ChainPool(DEPTH), ChainPool(DEPTH)
    marks = (0, 0)
    for t in range(0, 400, 10):
        pool.add(found(*rng.integers(0, 40, (60, DEPTH)).tolist()), t)
        if t % 70 == 0:                                                          # a checkpoint now and then
            copy.catch_up(pool.news(*marks))
            marks = (len(pool), len(pool.log))
    copy.catch_up(pool.news(*marks))
    assert len(pool) > 1024                                                      # the columns had to grow
    extra = found([7, 7, 7], [50, 50, 50])
    assert pool.add(extra, 400).tolist() == copy.add(extra, 400).tolist()
    for a, b in ((pool.table(), copy.table()), (dict(enumerate(pool.discoveries())), dict(enumerate(copy.discoveries())))):
        assert all(np.array_equal(a[k], b[k]) for k in a)


def test_news_without_news():
    pool, copy = ChainPool(DEPTH), ChainPool(DEPTH)
    pool.add(found([1]), 0)
    copy.catch_up(pool.news())
    pool.add(found([1]), 10)                                                     # nothing new was found
    copy.catch_up(pool.news(1, 1))
    copy.catch_up(pool.news(1, 2))
    assert len(copy) == 1 and copy.discoveries()[1].tolist() == [0, 10]


def test_views_stay_valid_while_the_pool_grows():
    pool = ChainPool(DEPTH)
    pool.add(found([1]), 0)
    view = pool.table()["prims"]
    pool.add(found(*np.random.default_rng(0).integers(2, 10 ** 6, (5000, DEPTH)).tolist()), 10)
    assert view.tolist() == [[1, -1, -1]]


def test_extra_columns_come_with_a_new_chain_only():
    pool = ChainPool(DEPTH, {"weight": ((), np.float32)})
    pool.add({**found([1]), "weight": [0.5]}, 0)
    pool.add({**found([1], [2]), "weight": [0.7, 0.9]}, 10)
    assert np.allclose(pool.table()["weight"], [0.5, 0.9])
