"""The loss on the way into a building: the numbers of TR 38.901, and which walls a path crosses."""
import numpy as np
import pytest

from sionna.rt.sim.propagation.walls import SPREAD_DB, Walls, crossed, wall_loss_db
from sionna.rt.sim.world.houses import Houses

HALL = [["hall", "", [[0, 10, 0, 10, 9], [10, 20, 0, 10, 9], [30, 40, 0, 10, 9]]]]             # two wings that touch, and one apart


def way(*points):
    return np.array([points], float), np.array([len(points) - 1])


def test_the_walls_lose_what_the_standard_says():
    assert wall_loss_db("low_loss", 3.5e9) == pytest.approx(12.70, abs=0.01)
    assert wall_loss_db("high_loss", 3.5e9) == pytest.approx(27.50, abs=0.01)
    assert wall_loss_db("low_loss", 28e9) == pytest.approx(5 - 10 * np.log10(0.3 * 10 ** -0.76 + 0.7 * 10 ** -11.7))
    with pytest.raises(ValueError, match="0.5 to 100 GHz"):
        Walls(Houses.of_outlines(HALL), 0.4e9)


@pytest.mark.parametrize("points, walls", [
    ([[-5, 5, 2], [5, 5, 2]], 1), ([[-5, 5, 2], [15, 5, 2]], 1), ([[-5, 5, 2], [35, 5, 2]], 3), ([[-5, 5, 2], [50, 5, 2]], 4), ([[5, 5, 2], [5, 8, 2]], 0),
    ([[-5, 5, 2], [5, 30, 2]], 0), ([[5, 5, 20], [5, 5, 2]], 1), ([[-5, 5, 20], [50, 5, 20]], 0), ([[-5, 5, 2], [-5, -5, 2], [5, 5, 2]], 1),
    ([[5, 30, 2], [5, 5, 2], [5, 30, 2], [15, 5, 2]], 3)])
def test_outer_walls_are_counted_along_the_path(points, walls):
    assert crossed(*way(*points), Houses.of_outlines(HALL)[0].boxes)[0] == walls


@pytest.mark.parametrize("points, walls", [
    ([[-2, 5, 2], [0, 5, 2], [2, 5, 2]], 1), ([[-2, -2, 2], [0, 0, 2], [2, 2, 2]], 1), ([[-2, -2, 2], [2, 2, 2]], 1),            # a vertex on the wall, at a corner, through a corner
    ([[-2, 5, 2], [0, 5, 2], [-2, 6, 2]], 0), ([[-2, 0, 2], [0, 0, 2], [0, -2, 2]], 0), ([[-2, 5, 2], [0, 5, 2], [-3, 6, 2], [2, 5, 2]], 1),       # touched only
    ([[0, 5, 2], [2, 5, 2]], 1), ([[5, 5, 2], [0, 5, 2], [-2, 5, 2]], 1), ([[-2, 5, 2], [10, 5, 2], [15, 5, 2]], 1), ([[-2, 5, 2], [20, 5, 2], [30, 5, 2], [35, 5, 2]], 3),
    ([[25, -5, 2], [20, 0, 2], [15, 5, 2]], 1), ([[5, 5, 12], [5, 5, 9], [5, 5, 4]], 1)])
def test_a_corner_of_the_path_on_the_wall_changes_nothing(points, walls):
    boxes = Houses.of_outlines(HALL)[0].boxes
    assert crossed(*way(*points), boxes)[0] == walls
    several = np.array([points + [[0, 0, 0]] * 3] * 3, float)                                     # beside others, padded
    assert crossed(several, np.full(3, len(points) - 1), boxes).tolist() == [walls] * 3


def test_cutting_a_way_into_pieces_changes_no_count():
    rng, boxes = np.random.default_rng(3), Houses.of_outlines(HALL)[0].boxes
    a, b = (np.column_stack([rng.integers(-10, 51, 4000), rng.integers(-10, 21, 4000), np.full(4000, 2)]).astype(float) for _ in range(2))
    a = a[~((a[:, :1] >= boxes[:, 0]) & (a[:, :1] <= boxes[:, 1]) & (a[:, 1:2] >= boxes[:, 2]) & (a[:, 1:2] <= boxes[:, 3])).any(1)]
    b, share = b[:len(a)], rng.integers(1, 10, (len(a), 1)) / 10
    whole = crossed(np.stack([a, b], 1), np.ones(len(a), int), boxes)
    assert np.array_equal(whole, crossed(np.stack([a, a + share * (b - a), b], 1), np.full(len(a), 2), boxes)) and whole.max() == 4


def test_a_wall_above_a_lower_wing_is_an_outer_one():
    """On a floor that the wing next door does not have there is air behind the wall."""
    step = Houses.of_outlines([["step", "", [[0, 10, 0, 10, 12], [10, 20, 0, 10, 3]]]])[0]
    assert step.depth([[9, 5, 1.5], [9, 5, 4.5], [9, 5, 7.5], [15, 5, 1.5]]) == pytest.approx([5, 1, 1, 5])
    odd = Houses.of_outlines([["odd", "", [[0, 10, 0, 10, 11], [10, 20, 0, 10, 8.5]]]])[0]         # three storeys and two: what is left below a roof belongs to the top one
    assert odd.floor_at([[5, 5, 10.5], [15, 5, 7]]).tolist() == [3, 2] and odd.depth([[9, 5, 10.5], [11, 5, 7]]) == pytest.approx([1, 5])


def test_the_depth_is_that_behind_the_nearest_outer_wall():
    """The wall between two wings that touch is none."""
    hall = Houses.of_outlines(HALL)[0]
    assert hall.depth([[5, 5, 2], [9, 5, 2], [9, 8, 7], [19, 5, 2], [31, 5, 2]]) == pytest.approx([5, 5, 2, 1, 1])
    assert len(hall.outer_walls()) == 6 + 4 and np.abs(hall.outer_walls()[:, 2:4] - hall.outer_walls()[:, :2]).sum() == 60 + 40
    part = Houses.of_outlines([["L", "", [[0, 10, 0, 30, 9], [10, 20, 0, 10, 9]]]])[0]                    # half of a wall is free
    assert sorted(w[:4].tolist() for w in part.outer_walls() if w[0] == w[2] == 10) == [[10, 10, 10, 30]] and part.depth([[8, 5, 1], [8, 20, 1]]) == pytest.approx([5, 2])


def test_a_path_is_weakened_only_if_it_ends_inside():
    walls = Walls(Houses.of_outlines(HALL, 0), 3.5e9, spread=False)
    factor = lambda *points: walls.factor(*way(*points))[0]
    assert factor([-5, 5, 2], [-5, 20, 2]) == factor([-5, 5, 2], [50, 5, 2]) == 1                  # to a user in the street
    assert -20 * np.log10(factor([-5, 5, 2], [5, 5, 2])) == pytest.approx(wall_loss_db("low_loss", 3.5e9) + 2.5)
    assert factor([-5, 5, 2], [9, 5, 2]) == factor([5, -5, 2], [9, 5, 2]) == factor([-5, 5, 2], [5, 5, 2])            # 5 m behind the wall, whatever the way


def test_the_difference_from_room_to_room():
    """It has the spread of the standard, is alike nearby and not farther off, and never jumps on a floor."""
    many = Houses.of_outlines([[f"b{k}", "", [[0, 60, 0, 60, 30]]] for k in range(60)], 0.5)
    walls = Walls(many, 3.5e9, seed=3)
    at = lambda x, z=1.5: np.array([walls.of_the_room(k, np.array([[x, 20.0, z]]))[0] / SPREAD_DB[many[k].kind] for k in range(60)])
    values = np.concatenate([at(x, z) for x in (5, 30, 55) for z in (1.5, 4.5, 7.5)])
    assert abs(values.mean()) < 0.15 and values.std() == pytest.approx(1, abs=0.12)
    alike = lambda d: np.mean([np.mean(at(5, z) * at(5 + d, z)) for z in np.arange(1.5, 30, 3)])
    assert alike(1) > 0.75 and alike(7) == pytest.approx(np.exp(-1), abs=0.15) and abs(alike(40)) < 0.15
    walk = walls.of_the_room(0, np.column_stack([np.arange(1, 50, 0.001), np.full(49000, 20.0), np.full(49000, 1.5)]))
    assert np.abs(np.diff(walk)).max() < 0.02                                                      # dB per millimetre
    assert np.array_equal(Walls(many, 3.5e9, seed=3).of_the_room(5, np.array([[9, 9, 4.0]])), walls.of_the_room(5, np.array([[9, 9, 4.0]])))


def test_a_run_keeps_what_is_needed_to_do_it_again(tmp_path):
    from sionna.rt.sim.propagation import modifiers_of_run, save_modifiers
    walls = Walls(Houses.of_outlines(HALL, 1, storey_m=4), 3.5e9, seed=5)
    save_modifiers([walls], tmp_path)
    again, = modifiers_of_run(tmp_path)
    line = way([-5, 5, 2], [5, 5, 2])
    assert again.describe() == walls.describe() and np.array_equal(again.factor(*line), walls.factor(*line))
