"""Tree crowns: the length of a path inside them, and the loss it makes."""
import json

import numpy as np
import pytest

from sionna.rt.sim.propagation import make_modifiers, modifiers_of_run, save_modifiers
from sionna.rt.sim.propagation.foliage import Crowns, read_crowns


class Job(dict):
    """Stands in for sim.data.jobspec.Job: fields by dotted path, None where the job says nothing."""

    def __init__(self, root, **fields):
        super().__init__({"system.carrier_hz": 3.5e9, "scene": {"version": "v01"}, "scene.version": "v01", **fields})
        self.root = root

    def __missing__(self, path):
        return None

    def site(self) -> str:
        return "toy"


def straight(*lines):
    return np.array([[a, b] for a, b in lines], float), np.ones(len(lines), int)


def ball(*centers, r=2.0, **more):
    return Crowns(np.array(centers, float), np.full((len(centers), 3), r), **more)


def test_the_length_inside_a_ball():
    points, count = straight(([-10, 0, 0], [10, 0, 0]), ([-10, 1, 0], [10, 1, 0]), ([-10, 2.1, 0], [10, 2.1, 0]), ([0, 0, 0], [10, 0, 0]))
    assert ball([0, 0, 0]).metres_inside(points, count, "cpu") == pytest.approx([4, 2 * np.sqrt(3), 0, 2])


def test_a_metre_where_crowns_overlap_counts_once():
    points, count = straight(([-10, 0, 0], [20, 0, 0]))
    inside = lambda *c: ball(*c).metres_inside(points, count, "cpu")[0]
    assert inside([0, 0, 0], [3, 0, 0]) == pytest.approx(7)                         # -2 to 2 and 1 to 5
    assert inside([0, 0, 0], [0, 0, 0]) == pytest.approx(4)                         # the same crown twice
    assert inside([0, 0, 0], [8, 0, 0], [3, 0, 0]) == pytest.approx(11)             # and one farther on
    small_in_large = Crowns([[0, 0, 0], [0, 0, 0], [3, 0, 0]], [[4, 4, 4], [1, 1, 1], [2, 2, 2]])
    assert small_in_large.metres_inside(points, count, "cpu")[0] == pytest.approx(9)


def test_many_crowns_and_bent_paths_against_counting_points():
    rng = np.random.default_rng(3)
    crowns = Crowns(rng.uniform([0, 0, 4], [100, 40, 12], (40, 3)), rng.uniform(2, 6, (40, 3)))
    points, count = rng.uniform([0, 0, 0], [100, 40, 20], (30, 5, 3)), rng.integers(1, 5, 30)
    t = (np.arange(20000) + 0.5) / 20000
    counted = np.zeros(30)
    for p in range(30):
        for a, b in zip(points[p, :count[p]], points[p, 1:count[p] + 1]):
            x = a + t[:, None] * (b - a)
            inside = ((((x[:, None] - crowns.center) / crowns.radii) ** 2).sum(-1) < 1).any(1)
            counted[p] += inside.mean() * np.linalg.norm(b - a)
    assert crowns.metres_inside(points, count, "cpu") == pytest.approx(counted, abs=0.05)


def test_the_loss_grows_with_the_length_up_to_the_limit():
    points, count = straight(([-10, 0, 0], [10, 0, 0]), ([-10, 5, 0], [10, 5, 0]))
    db = lambda **k: 20 * np.log10(ball([0, 0, 0], **k).factor(points, count))
    assert db() == pytest.approx([-1.3 * 4, 0]) and db(r=30.0, db_per_m=2.0) == pytest.approx([-20, -20])
    assert db(db_per_m=0.0) == pytest.approx([0, 0]) and len(ball([0, 0, 0]).factor(np.zeros((0, 2, 3)), np.zeros(0, int))) == 0


@pytest.fixture
def site(tmp_path):
    trees = [{"model": "a", "crown": {"center": [k * 10, 0, 6], "radii": [3, 3, 4]}} for k in range(3)] + [{"model": "stump"}]
    trees += [{"model": "a", "radio": False, "crown": {"center": [15, 0, 6], "radii": [9, 9, 9]}}, {**trees[0], "radio": True}]
    folder = tmp_path / "modeling/toy/v01/rt"
    folder.mkdir(parents=True)
    (tmp_path / ".rtsite").write_text(json.dumps({"site": "toy"}))
    (folder / "crowns.json").write_text(json.dumps({"trees": trees}))
    return tmp_path


def test_a_tree_without_a_trunk_in_the_radio_mesh_has_no_crown_there(site):
    center, radii = read_crowns(site / "modeling/toy/v01/rt/crowns.json")
    assert center[:, 0].tolist() == [0, 10, 20, 0] and radii.max() == 4


def test_a_job_takes_the_crowns_of_its_scene_and_a_run_keeps_them(site, monkeypatch):
    monkeypatch.setenv("RT_SITE_ROOT", str(site))
    assert make_modifiers(Job(site)) == []
    crowns, = made = make_modifiers(Job(site, foliage={"model": "crowns", "season": "bare"}))
    assert crowns.describe() == {"name": "foliage", "model": "crowns", "season": "bare", "db_per_m": 1.1, "max_db": 20.0, "crowns": 4,
                                 "source": "modeling/toy/v01/rt/crowns.json"}
    save_modifiers(made, site / "run")
    again, = modifiers_of_run(site / "run")
    points, count = straight(([-10, 1, 5], [40, 1, 5]))
    assert again.describe() == crowns.describe() and np.array_equal(again.factor(points, count), crowns.factor(points, count))
    assert modifiers_of_run(site) == []


@pytest.mark.parametrize("foliage, more, says", [
    ({"model": "itu"}, {}, "needs model"), ({"model": "crowns", "season": "spring"}, {}, "season"), ({"model": "crowns", "leaves": 3}, {}, "does not know leaves"),
    ({"model": "crowns"}, {"scene.file": "munich"}, "needs a file with crowns")])
def test_what_cannot_be_done_is_said(site, foliage, more, says):
    with pytest.raises(ValueError, match=says):
        make_modifiers(Job(site, foliage=foliage, **more))


def test_a_scene_file_or_an_absolute_path_needs_no_site(tmp_path, monkeypatch):
    class Homeless(Job):
        """A job outside any site: asking for its folder is an error, as in sim.data.jobspec."""
        root = property(lambda self: (_ for _ in ()).throw(FileNotFoundError("no site found")), lambda self, value: None)

    file = tmp_path / "crowns.json"
    file.write_text(json.dumps({"trees": [{"crown": {"center": [0, 0, 5], "radii": [2, 2, 3]}}]}))
    monkeypatch.chdir(tmp_path)
    for name, more in (("crowns.json", {"scene.file": "munich"}), (str(file), {"scene.file": "munich"}), (str(file), {})):
        crowns, = make_modifiers(Homeless(None, foliage={"model": "crowns", "crowns": name}, **more))
        assert crowns.center.tolist() == [[0, 0, 5]] and crowns.source.endswith("crowns.json")


@pytest.mark.parametrize("season, ghz, loss, limit", [("leaf", 3.5, 1.3, 20), ("leaf", 7, 1.3, 20), ("leaf", 15, 1.8, 30), ("leaf", 28, 2.7, 30), ("leaf", 60, 2.7, 30), ("bare", 28, 1.1, 30)])
def test_crowns_take_more_at_higher_bands(site, season, ghz, loss, limit):
    made, = make_modifiers(Job(site, foliage={"model": "crowns", "season": season}, **{"system.carrier_hz": ghz * 1e9}))
    assert (made.db_per_m, made.max_db) == (loss, limit)
