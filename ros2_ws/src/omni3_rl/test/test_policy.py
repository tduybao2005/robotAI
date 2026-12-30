import ast
import math

import numpy as np
import pytest

from omni3_rl import policy, sim

HULL, LIDAR_X, RANGE_MIN = 0.1256, 0.0862, 0.05


def observe(points=(), goal=(2.0, 0.0), velocity=(0.0, 0.0), ranges=None):
    """Mạng thấy gì khi quanh xe có các điểm vật cản cho trước (tọa độ thân xe)."""
    out = np.empty(policy.N_INPUTS)
    if ranges is not None:
        policy.observe(np.array(ranges, float), -math.pi, 2 * math.pi / len(ranges), LIDAR_X, HULL,
                       RANGE_MIN, *goal, *velocity, out)
        return out
    total = np.zeros(policy.N_INPUTS)
    for x, y in points or [(100.0, 0.0)]:
        policy.observe(np.array([math.hypot(x - LIDAR_X, y)]), math.atan2(y, x - LIDAR_X), 0.0,
                       LIDAR_X, HULL, RANGE_MIN, *goal, *velocity, out)
        total = np.concatenate([np.maximum(total, out)[:policy.N_SECTORS], out[policy.N_SECTORS:]])
    return total


def polar(r, deg):
    return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))


def test_size():
    assert (policy.N_INPUTS, policy.N_HIDDEN, policy.N_PARAMS) == (23, 16, 418)


def test_only_needs_math_and_numpy():
    # Chạy được trên Pi 4 không có numba.
    names = set()
    for node in ast.walk(ast.parse(open(policy.__file__).read())):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module)
    assert names == {'math', 'numpy'}


@pytest.mark.parametrize('deg', range(0, 360, 45))
def test_sector_zero_points_at_goal(deg):
    # Lidar lệch tâm 8,6 cm: vật cản ở đúng hướng B nhìn từ TÂM XE phải rơi vào hướng số 0.
    seen = observe([polar(0.4, deg)], goal=polar(2.0, deg))[:policy.N_SECTORS]
    assert seen[0] > 0
    assert (seen[1:] == 0).all()


def test_sectors_go_counterclockwise_from_goal():
    for k in range(policy.N_SECTORS):
        seen = observe([polar(0.5, 30 + 18 * k)], goal=polar(2.0, 30))[:policy.N_SECTORS]
        assert np.flatnonzero(seen).tolist() == [k]


def test_clearance_is_measured_from_hull():
    assert observe([(HULL + 0.5, 0)])[0] == pytest.approx(0.5, abs=0.01)
    assert observe([(HULL + 1.1, 0)])[0] == 0
    assert observe([(HULL - 0.01, 0)])[0] == 1


def test_nearest_obstacle_in_a_sector_wins():
    assert observe([polar(HULL + 0.2, 3), polar(HULL + 0.7, -3)])[0] == pytest.approx(0.8)


@pytest.mark.parametrize('bad', [math.inf, math.nan, 0.0])
def test_no_return_means_free(bad):
    assert (observe(ranges=[bad] * 500)[:policy.N_SECTORS] == 0).all()


def test_minus_inf_means_closer_than_range_min():
    ranges = [math.inf] * 500
    ranges[250] = -math.inf          # thẳng trước mặt
    # Vật ở cách lidar 5 cm, tức cách mép xe chừng 1 cm.
    assert observe(ranges=ranges)[0] == pytest.approx(1 - (LIDAR_X + 0.05 - HULL), abs=1e-6)


def test_distance_saturates_at_one_meter():
    assert observe(goal=(0.3, 0.4))[policy.DISTANCE] == pytest.approx(0.5)
    assert observe(goal=(3.0, 4.0))[policy.DISTANCE] == 1


def test_velocity_is_relative_to_goal_direction():
    seen = observe(goal=(0.0, 2.0), velocity=(0.1, 0.25))
    assert seen[-2:] == pytest.approx([0.5, -0.2])  # dọc về B; ngang, dương là bên trái


def random_case(rng):
    ranges = rng.uniform(0.05, 3, 100)
    ranges[rng.random(100) < 0.1] = rng.choice([math.inf, -math.inf, math.nan, 0.0])
    return (ranges, -math.pi, 2 * math.pi / 100, LIDAR_X, HULL, RANGE_MIN,
            *rng.uniform(-2, 2, 2), *rng.uniform(-0.5, 0.5, 2))


def test_goal_at_robot_position_is_finite():
    rng = np.random.default_rng(0)
    case = (*random_case(rng)[:6], 0.0, 0.0, 0.1, 0.1)
    assert np.isfinite(policy.decide(rng.normal(size=policy.N_PARAMS), *case)).all()


def test_output_speed_never_exceeds_half_mps():
    rng = np.random.default_rng(1)
    speeds = [math.hypot(*policy.decide(rng.normal(0, 10, policy.N_PARAMS), *random_case(rng)))
              for _ in range(1000)]
    assert max(speeds) <= 0.5 + 1e-9
    assert max(speeds) > 0.49


def test_turning_robot_and_world_together_changes_nothing():
    # Xoay vật cản, B và vận tốc quanh tâm xe một góc: lệnh cũng xoay đúng góc đó.
    rng = np.random.default_rng(2)
    n, step = 100, 2 * math.pi / 100
    for turn in (7, 25, 60):
        w, ranges = rng.normal(size=policy.N_PARAMS), rng.uniform(0.2, 1.5, n)
        goal, velocity = rng.uniform(-2, 2, 2), rng.uniform(-0.3, 0.3, 2)
        c, s = math.cos(turn * step), math.sin(turn * step)
        rotate = np.array([[c, -s], [s, c]])
        a = policy.decide(w, ranges, -math.pi, step, 0.0, HULL, RANGE_MIN, *goal, *velocity)
        b = policy.decide(w, np.roll(ranges, turn), -math.pi, step, 0.0, HULL, RANGE_MIN,
                          *(rotate @ goal), *(rotate @ velocity))
        assert b == pytest.approx(rotate @ a, abs=1e-9)


def test_python_and_numba_agree():
    rng = np.random.default_rng(3)
    for _ in range(200):
        w, case = rng.normal(size=policy.N_PARAMS), random_case(rng)
        assert sim.decide(w, *case) == pytest.approx(policy.decide(w, *case), abs=1e-9)


def test_save_and_load(tmp_path):
    w = np.random.default_rng(4).normal(size=policy.N_PARAMS)
    policy.save(tmp_path / 'a.npz', w, {'generation': 7, 'note': 'thử'})
    weights, meta = policy.load(tmp_path / 'a.npz')
    assert np.array_equal(weights, w)
    assert meta == {'generation': 7, 'note': 'thử'}
    policy.save(tmp_path / 'b.npz', np.stack([w, w]), {})   # cả đàn
    assert policy.load(tmp_path / 'b.npz')[0].shape == (2, policy.N_PARAMS)


def test_load_rejects_wrong_size(tmp_path):
    np.savez(tmp_path / 'bad.npz', weights=np.zeros(100))
    with pytest.raises(ValueError, match='418.*100'):
        policy.load(tmp_path / 'bad.npz')


def test_describe_lists_every_input_and_output():
    text = policy.describe()
    for word in ('23', '16', '2', '418', 'Khoảng trống', 'Khoảng cách tới B', 'Vận tốc'):
        assert word in text
