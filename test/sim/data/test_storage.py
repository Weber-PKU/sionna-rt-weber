"""Storage: rounding of values, packed and plain paths of still scenes, solutions of moving ones, and the operations on RawPaths."""
import numpy as np
import pytest
from small_runs import moving_run, random_paths, still_run, unit

from sionna.rt.sim.data import clock, codec, trackstore
from sionna.rt.sim.data.pathpack import pack, unpack
from sionna.rt.sim.data.rawpaths import DIFFUSE, PATH_CLASSES, RawPaths, path_class
from sionna.rt.sim.data.trackrun import BlockWriter, TrackRun


def raw_paths(seed=0, users=3, slots=40, depth=3) -> RawPaths:
    """Random diffuse paths with triangles, objects and points."""
    rng = np.random.default_rng(seed)
    a, tau, fd, k_t, k_r = random_paths(rng, (users, slots))
    valid = rng.random((users, slots)) < 0.8
    count = rng.integers(1, depth + 1, (users, slots))
    types = np.where(np.arange(depth) < count[..., None], 1, 0).astype(np.uint8)
    types[:, :, 0] = DIFFUSE
    pick = lambda n: np.where(types > 0, rng.integers(0, n, types.shape), -1)
    return RawPaths(np.where(valid[:, None, None], a.transpose(0, 2, 3, 1), 0).astype(np.complex64), np.where(valid, tau, 0).astype(np.float32),
                    k_t.astype(np.float32), k_r.astype(np.float32), fd.astype(np.float32), types, valid, {"frequency_hz": 3.5e9, "rx_positions": [[k, 0, 0] for k in range(users)], "rx_velocities": [[0, 0, 0]] * users},
                    pick(500), pick(200).astype(np.int32), np.where((types > 0)[..., None], rng.normal(size=(*types.shape, 3)), 0).astype(np.float32))


def test_directions_and_coefficients_are_rounded_finely():
    rng = np.random.default_rng(1)
    v = np.r_[unit(rng.normal(size=(5000, 3))), np.eye(3), -np.eye(3)]
    back = codec.decode_directions(codec.encode_directions(v))
    assert np.linalg.norm(back - v, axis=1).max() < 3.1e-4 and np.allclose(np.linalg.norm(back, axis=1), 1)
    a = (rng.normal(size=1000) + 1j * rng.normal(size=1000)) * 10 ** rng.uniform(-9, 0, 1000)
    a[3] = 0
    code = codec.encode_magnitudes(np.log10(np.maximum(np.abs(a), 1e-30)), -30, 2, a == 0), codec.encode_phases(a)
    got = codec.decode_coefficients(*code, -30, 2, 1)
    assert got[3] == 0 and (np.abs(got - a) <= 1.2e-3 * np.abs(a)).all()


def test_packed_paths_come_back(tmp_path):
    raw = raw_paths()
    raw.save(tmp_path / "p", vertex_top=5, pack="compact")
    got = RawPaths.load(tmp_path / "p")
    assert got.meta["pack"] == {"format": 1, "vertex_top": 5}
    for n in range(raw.num_rx):
        slots = np.nonzero(raw.valid[n])[0]
        slots = slots[np.argsort(raw.tau[n, slots], kind="stable")]
        m = len(slots)
        assert got.valid[n].sum() == m and np.allclose(got.tau[n, :m], raw.tau[n, slots], atol=2e-13) and np.array_equal(got.types[n, :m], raw.types[n, slots])
        assert np.array_equal(got.objects[n, :m], raw.objects[n, slots]) and np.abs(got.a[n, ..., :m] - raw.a[n][..., slots]).max() < 1e-3 * np.abs(raw.a[n]).max()
        strongest = set(slots[np.argsort(-raw.path_power()[n, slots])][:5])
        for k in range(m):
            points = got.path_vertices(n, k)
            assert (points is not None) == (slots[k] in strongest)
            if points is not None:
                assert np.array_equal(points, raw.path_vertices(n, slots[k]))


def test_packing_refuses_what_it_cannot_hold(tmp_path):
    raw = raw_paths()
    raw.objects[0, 0, 0], raw.valid[0, 0] = 70_000, True
    with pytest.raises(ValueError, match="object ids below 65535"):
        raw.save(tmp_path / "p", pack="compact")


def test_a_pack_of_another_version_is_refused_and_many_objects_fit():
    raw = raw_paths()
    raw.objects[raw.objects >= 0] += 300                                        # a scene with more objects than 8 bits count
    got = unpack(pack(raw), raw.meta)
    assert got.objects.max() == raw.objects[raw.valid].max() > 300 and (got.objects[got.valid] == -1).any()
    with pytest.raises(ValueError, match="has the format 2; this version reads 1 only"):
        unpack({**pack(raw), "pack_version": np.array(2)}, raw.meta)


def test_paths_as_they_are_come_back_exactly(tmp_path):
    raw = raw_paths()
    raw.save(tmp_path / "p")
    got = RawPaths.load(tmp_path / "p")
    for k in ("a", "tau", "k_t", "k_r", "doppler", "types", "valid", "prims", "objects"):
        assert np.array_equal(getattr(got, k), getattr(raw, k)) and getattr(got, k).dtype == getattr(raw, k).dtype, k


def test_parts_and_sums_of_traces():
    raw, other = raw_paths(0), raw_paths(1, slots=25, depth=2)
    one = raw.select([2])
    assert one.num_rx == 1 and np.array_equal(one.a[0], raw.a[2]) and one.meta["rx_positions"] == [[2, 0, 0]]
    users = RawPaths.concat([raw, other])
    assert users.num_rx == 6 and users.num_paths == 40 and np.array_equal(users.types[3:, :25, :2], other.types) and (users.prims[3:, 25:] == -1).all()
    assert len(users.meta["rx_positions"]) == 6 and users.meta["batches"] == [None, None]
    paths = RawPaths.concat_paths([raw, other])
    assert paths.num_paths == 65 and paths.valid.sum() == raw.valid.sum() + other.valid.sum()
    half = raw.masked(np.arange(40)[None] % 2 == 0)
    assert half.valid.sum() == raw.valid[:, ::2].sum() and half.num_paths <= 20
    twice = RawPaths.union([raw, half])
    assert twice.valid.sum() == raw.valid.sum() and twice.meta["union_of"] == 2


def test_points_stay_with_their_paths(tmp_path):
    raw = raw_paths()
    raw.save(tmp_path / "p", vertex_top=7)
    got = RawPaths.load(tmp_path / "p")
    keep = np.random.default_rng(2).random(got.valid.shape) < 0.5
    part = got.masked(keep)
    for n in range(3):
        old, new = np.nonzero(got.valid[n] & keep[n])[0], np.nonzero(part.valid[n])[0]
        for i, j in zip(old, new):
            p, q = got.path_vertices(n, i), part.path_vertices(n, j)
            assert (p is None) == (q is None) and (p is None or np.array_equal(p, q))


def two_paths(second_tau=1e-6, turned=0.0, field=None, triangle=12) -> RawPaths:
    """One user with two diffracted paths over object 5, alike but for what is given."""
    raw = raw_paths(users=1, slots=2, depth=1)
    raw.valid[:], raw.types[:], raw.objects[:], raw.prims[:] = True, 8, 5, 12
    raw.tau[0], raw.prims[0, 1] = (1e-6, second_tau), triangle
    raw.k_t[0], raw.k_r[0] = [1, 0, 0], [[-1, 0, 0], [-np.cos(turned), np.sin(turned), 0]]
    raw.a[0, :, :, 0] = [[1, 0], [0, 0]]
    raw.a[0, :, :, 1] = raw.a[0, :, :, 0] if field is None else field
    return raw


def test_copies_are_found_by_tolerance_and_not_on_a_grid():
    edge = np.float32(1.0000005e-6)                                             # rounded to 1e-12 s, it and the next number differ
    for raw in (two_paths(), two_paths(np.nextafter(np.float32(1e-6), 1)), two_paths(triangle=13)):
        clean, told = raw.each_once()
        assert told == {"per_rx": [1], "max_power_share": pytest.approx(0.5)} and clean.num_paths == 1
    one, other = two_paths().masked(np.array([[True, False]])), two_paths().masked(np.array([[True, False]]))
    one.tau[:], other.tau[:] = edge, np.nextafter(edge, np.float32(1))
    assert np.round(float(edge) / 1e-12) != np.round(float(other.tau[0, 0]) / 1e-12)
    assert RawPaths.union([one, other]).valid.sum() == 1


def test_two_edges_of_one_triangle_are_two_paths():
    for raw in (two_paths(field=[[0, 0], [0, 1]]), two_paths(1e-6 + 2e-12, turned=3e-3), two_paths(1.001e-6)):
        clean, told = raw.each_once()
        assert told["per_rx"] == [0] and clean is raw


def test_copies_of_each_user_are_counted_apart():
    raw = raw_paths()
    raw.valid[:] = True
    for k in ("a", "tau", "k_t", "k_r", "types", "objects"):                    # slot 1 becomes a copy of slot 0
        x = getattr(raw, k)
        (x[..., 1] if k == "a" else x[:, 1])[...] = x[..., 0] if k == "a" else x[:, 0]
    raw.tau[1, 1] += 1e-9                                                       # but not for user 1
    clean, told = raw.each_once()
    assert told["per_rx"] == [1, 0, 1] and 0 < told["max_power_share"] < 1 and clean.valid.sum() == raw.valid.sum() - 2


@pytest.mark.parametrize("what", ["paths", "block"])
def test_a_crash_while_writing_leaves_the_old_file(tmp_path, monkeypatch, what):
    def broken(file, **arrays):
        file = file if hasattr(file, "write") else open(file, "wb")
        file.write(b"half of")
        raise OSError("no space left on device")
    moving_run(tmp_path / "m")
    raw_paths().save(tmp_path / "p")
    file = tmp_path / "p.npz" if what == "paths" else tmp_path / "m" / "paths" / "A" / "0000100.npz"
    before, names = file.read_bytes(), sorted(f.name for f in file.parent.iterdir())
    monkeypatch.setattr(np, "savez_compressed", broken)
    with pytest.raises(OSError):
        raw_paths(1).save(tmp_path / "p") if what == "paths" else BlockWriter("A", 100, 110).write(file, {})
    assert file.read_bytes() == before and sorted(f.name for f in file.parent.iterdir()) == names


def test_a_time_just_below_a_block_belongs_to_the_block(tmp_path):
    moving_run(tmp_path / "m", solve_ms=0.5)
    store = TrackRun(tmp_path / "m")
    edge = 100 + store.block_ms
    assert store.block_start(edge) == store.block_start(edge - 1e-10) == edge and store.block_start(edge - 0.5) == 100
    link = store.links[0]["id"]
    assert np.array_equal(store.paths_at(link, edge - 1e-10)["tau"], store.paths_at(link, edge)["tau"]) and len(store.paths_at(link, edge)["tau"])


def test_stems_with_dots_keep_their_own_files(tmp_path):
    """A.1_pass1, A.1_pass2 and A.2_pass1 once shared the file A.npz."""
    raws = {stem: raw_paths(k) for k, stem in enumerate(("A.1_pass1", "A.1_pass2", "A.2_pass1"))}
    for stem, raw in raws.items():
        raw.save(tmp_path / stem)
    assert sorted(f.name for f in tmp_path.iterdir()) == sorted(s + e for s in raws for e in (".npz", ".json"))
    for stem, raw in raws.items():
        assert np.array_equal(RawPaths.load(tmp_path / stem).a, raw.a)


def test_passes_of_different_depth_are_read_together(tmp_path):
    moving_run(tmp_path / "m")
    folder = tmp_path / "m"
    chains = dict(np.load(folder / "chains/A_pass1.npz"))
    np.savez(folder / "chains/A_pass3.npz", **{**chains, **{k: chains[k][:, :2] for k in ("types", "objects", "prims")}})
    for f in (folder / "paths/A").iterdir():
        z = dict(np.load(f))
        np.savez(f, **z, **{k.replace("p1_", "p3_"): v for k, v in z.items() if k.startswith("p1_")})
    store = TrackRun(folder)
    both, one, three = store.paths_at(0, 105), store.paths_at(0, 105, (1,)), store.paths_at(0, 105, (3,))
    n = len(one["tau"])
    assert both["types"].shape == (2 * n, 3) and three["types"].shape == (n, 2) and np.array_equal(both["types"][:n], one["types"])
    assert np.array_equal(both["types"][n:, :2], three["types"]) and (both["types"][n:, 2] == 0).all() and (both["objects"][n:, 2] == -1).all() and (both["prims"][n:, 2] == -1).all()


def test_classes_of_paths():
    types = [[0, 0], [1, 1], [1, 8], [4, 1], [4, 8], [2, 8]]
    assert [PATH_CLASSES[k] for k in path_class(types)] == ["los", "specular", "diffraction", "transmission", "diffraction", "diffuse"]


# ------------------------------------------------------------------------------------------------ moving scenes
def test_steps_and_milliseconds():
    assert clock.solve_us({}) == 1000 and clock.solve_us({"solve_ms": 0.125}) == 125
    assert [clock.ms_of(k, 125) for k in (0, 1, 8, 12)] == [0, 0.125, 1, 1.5] and isinstance(clock.ms_of(8, 125), int)
    assert clock.step_of(1.5, 125) == 12 and clock.step_of(7, 1000) == 7
    with pytest.raises(ValueError, match="0.5 ms apart"):
        clock.step_of(1.25, 500)


def test_solutions_come_back_sorted_and_with_their_gaps():
    rng = np.random.default_rng(0)
    pair = rng.choice(30 * 50, 600, replace=False)
    a, tau, fd, k_t, k_r = random_paths(rng, (600,))
    a[7] = 0
    rows = {"tick": pair // 30 + 5000, "chain": pair % 30, "a": a, "tau": tau, "fd": fd, "k_t": k_t, "k_r": k_r}
    got, order = trackstore.decode(trackstore.encode(rows, 1e-6), 1e-6), np.lexsort((rows["tick"], rows["chain"]))
    assert np.array_equal(got["kn_chain"], rows["chain"][order]) and np.array_equal(got["kn_tick"], rows["tick"][order])
    assert np.allclose(got["kn_tau"], tau[order], atol=6e-15, rtol=0) and np.allclose(got["kn_fd"], fd[order], atol=0.0051)
    assert (np.abs(got["kn_a"] - a[order]) <= 1.2e-3 * np.abs(a[order])).all() and np.linalg.norm(got["kn_kr"] - k_r[order], axis=1).max() < 3.1e-4
    present = {(c, t) for c, first, last in got["iv"] for t in range(first, last + 1)}
    assert present == set(zip(rows["chain"].tolist(), rows["tick"].tolist()))


def test_a_block_of_another_format_is_refused(tmp_path):
    moving_run(tmp_path / "m")
    f = tmp_path / "m" / "paths" / "A" / "0000100.npz"
    np.savez(f, **{**np.load(f), "format": np.array("other")})
    with pytest.raises(ValueError, match="the block A/100 has the format .other"):
        TrackRun(tmp_path / "m").paths_at(0, 100)
    still_run(tmp_path / "s")
    with pytest.raises(ValueError, match="this version reads .sionna.rt.sim/moving/1. only"):
        TrackRun(tmp_path / "s")
