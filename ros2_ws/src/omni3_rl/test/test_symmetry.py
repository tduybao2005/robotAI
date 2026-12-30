import math

import numpy as np
import pytest

from omni3_rl import policy, sim, symmetry

every_move = pytest.mark.parametrize('turn,mirror', symmetry.MOVES)


def moved(degrees, turn, mirror):
    """Hướng của một vật quanh xe sau khi soi gương qua trục bánh 1 rồi xoay `turn` lần 120°."""
    from_wheel_1 = 60 - degrees              # theo chiều kim đồng hồ
    return 60 - ((-from_wheel_1 if mirror else from_wheel_1) + 120 * turn)


def commands(u, turn, mirror):
    """Ba tốc độ bánh sau cùng phép đó: đổi chỗ bánh, soi gương thì đổi cả chiều quay."""
    new = np.empty(3)
    for wheel in range(3):
        new[((-wheel if mirror else wheel) + turn) % 3] = -u[wheel] if mirror else u[wheel]
    return new


@every_move
def test_the_car_really_is_symmetric(robot, turn, mirror):
    u = [0.4, -0.3, 0.1]
    x, y, yaw = sim.drive(robot, u, 0.5)
    x2, y2, yaw2 = sim.drive(robot, commands(u, turn, mirror), 0.5)
    assert math.hypot(x2, y2) == pytest.approx(math.hypot(x, y), rel=1e-3)
    expected = moved(math.degrees(math.atan2(y, x)), turn, mirror)
    difference = math.degrees(math.atan2(y2, x2)) - expected
    assert (difference + 180) % 360 - 180 == pytest.approx(0, abs=0.1)
    assert yaw2 == pytest.approx(-yaw if mirror else yaw, rel=1e-3)


@every_move
def test_the_network_treats_every_side_alike(turn, mirror):
    rng = np.random.default_rng(0)
    rays = np.arange(360) - 179.5            # độ, tránh mép giữa hai hướng
    where = np.rint(moved(rays, turn, mirror) + 179.5).astype(int) % 360

    def decide(weights, ranges, goal, last):
        return policy.decide(weights, ranges, math.radians(rays[0]), math.radians(1), 0.0, 0.125,
                             0.05, math.cos(math.radians(goal)), math.sin(math.radians(goal)), last)

    for _ in range(10):
        weights = symmetry.weights(rng.normal(0, 0.5, symmetry.N_GENES))
        ranges, goal, last = rng.uniform(0.2, 2, 360), rng.uniform(-180, 180), rng.uniform(-1, 1, 3)
        around = np.empty(360)
        around[where] = ranges
        assert decide(weights, around, moved(goal, turn, mirror), commands(last, turn, mirror)) == \
            pytest.approx(commands(decide(weights, ranges, goal, last), turn, mirror))


def test_every_gene_counts():
    each = symmetry.weights(np.eye(symmetry.N_GENES))
    assert each.shape == (symmetry.N_GENES, policy.N_PARAMS) == (119, 699)
    assert np.linalg.matrix_rank(each) == symmetry.N_GENES
