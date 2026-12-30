import ast
import math

import numpy as np
import pytest

from omni3_rl import policy, sim
from omni3_rl.world import DEAD_ZONE

HULL, LIDAR_X, RANGE_MIN = 0.1256, 0.0862, 0.05
SECTORS = slice(0, policy.N_SECTORS)
STILL = (0.0, 0.0, 0.0)


def observe(points=(), goal=(2.0, 0.0), last=STILL, ranges=None):
    """Mạng thấy gì khi quanh xe có các điểm vật cản cho trước (tọa độ thân xe)."""
    out = np.empty(policy.N_INPUTS)
    if ranges is not None:
        policy.observe(np.array(ranges, float), -math.pi, 2 * math.pi / len(ranges), LIDAR_X, HULL,
                       RANGE_MIN, *goal, last, out)
        return out
    total = np.zeros(policy.N_INPUTS)
    for x, y in points or [(100.0, 0.0)]:
        policy.observe(np.array([math.hypot(x - LIDAR_X, y)]), math.atan2(y, x - LIDAR_X), 0.0,
                       LIDAR_X, HULL, RANGE_MIN, *goal, last, out)
        total = np.concatenate([np.maximum(total, out)[SECTORS], out[policy.N_SECTORS:]])
    return total


def polar(r, deg):
    return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))


def test_size():
    assert (policy.N_INPUTS, policy.N_HIDDEN, policy.N_OUTPUTS, policy.N_PARAMS) == (25, 24, 3, 699)


def test_only_needs_math_and_numpy():
    # Chạy được trên máy không có numba.
    names = set()
    for node in ast.walk(ast.parse(open(policy.__file__).read())):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module)
    assert names == {'math', 'numpy'}


@pytest.mark.parametrize('deg,sector', [(60, 0), (-60, 6), (180, 12), (0, 3), (40, 1), (80, 17)])
def test_sectors_start_at_wheel_1_clockwise(deg, sector):
    # Lidar lệch tâm 8,6 cm: hướng tính từ TÂM XE, không phải từ lidar.
    seen = observe([polar(0.4, deg)])[SECTORS]
    assert np.flatnonzero(seen).tolist() == [sector]


def test_clearance_is_measured_from_hull():
    assert observe([(HULL + 0.5, 0)])[3] == pytest.approx(0.5 ** 3, abs=0.01)
    assert observe([(HULL + 1.1, 0)])[3] == 0
    assert observe([(HULL - 0.01, 0)])[3] == 1


def test_input_is_steep_near_an_obstacle():
    # Phải phanh ở 5 cm mà vẫn được đi ở 20 cm: hai số này gần nhau thì mạng không phân biệt nổi.
    near, middle, far = (observe([(HULL + d, 0)])[3] for d in (0.05, 0.20, 0.80))
    assert near - middle > 0.3
    assert far < 0.05


def test_nearest_obstacle_in_a_sector_wins():
    assert observe([polar(HULL + 0.2, 3), polar(HULL + 0.7, -3)])[3] == pytest.approx(0.8 ** 3)


@pytest.mark.parametrize('bad', [math.inf, math.nan, 0.0])
def test_bad_ranges(bad):
    assert (observe(ranges=[bad] * 500)[SECTORS] == 0).all()


def test_minus_inf_means_closer_than_range_min():
    ranges = [math.inf] * 500
    ranges[250] = -math.inf          # thẳng trước lidar
    # Vật ở cách lidar 5 cm, tức cách mép xe chừng 1 cm.
    assert observe(ranges=ranges)[3] == pytest.approx((1 - (LIDAR_X + 0.05 - HULL)) ** 3, abs=1e-6)


def test_distance_saturates_at_one_meter():
    assert observe(goal=(0.3, 0.4))[policy.DISTANCE] == pytest.approx(0.5)
    assert observe(goal=(3.0, 4.0))[policy.DISTANCE] == 1


@pytest.mark.parametrize('deg,sides', [
    (60, (1, -0.5, -0.5)), (-60, (-0.5, 1, -0.5)), (180, (-0.5, -0.5, 1)), (0, (0.5, 0.5, -1))])
def test_goal_towards_each_wheel(deg, sides):
    seen = observe(goal=polar(2.0, deg))
    assert seen[policy.GOAL_SIDE:policy.GOAL_SIDE + 3] == pytest.approx(sides)


def test_last_command_is_an_input():
    assert observe(last=(0.1, -0.2, 0.3))[policy.LAST:].tolist() == [0.1, -0.2, 0.3]


def random_case(rng):
    ranges = rng.uniform(0.05, 3, 100)
    ranges[rng.random(100) < 0.1] = rng.choice([math.inf, -math.inf, math.nan, 0.0])
    return (ranges, -math.pi, 2 * math.pi / 100, LIDAR_X, HULL, RANGE_MIN,
            *rng.uniform(-2, 2, 2), tuple(rng.uniform(-1, 1, 3)))


def test_no_heading_or_position_input(robot):
    # Dời và xoay cả xe lẫn phòng: mạng phải thấy y như cũ, vì nó không biết x, y hay góc xe.
    from omni3_rl.world import gazebo_room, make_room
    room = gazebo_room()
    seen = []
    for quarter in range(4):
        def turn(x, y):
            for _ in range(quarter):
                x, y = -y, x
            return x, y
        shift = (3.0 * quarter, -2.0 * quarter)
        corners = [turn(room.bounds[i], room.bounds[j]) for i in (0, 1) for j in (2, 3)]
        xs, ys = zip(*corners)
        swap = quarter % 2
        moved = make_room(
            (min(xs) + shift[0], max(xs) + shift[0], min(ys) + shift[1], max(ys) + shift[1]),
            [(*np.add(turn(x, y), shift), *((hy, hx) if swap else (hx, hy)))
             for x, y, hx, hy in room.boxes if hx > 0],
            [(*np.add(turn(x, y), shift), r) for x, y, r in room.cyls if r > 0])
        x, y = np.add(turn(0.2, 0.3), shift)
        gx, gy = np.add(turn(1.0, 1.2), shift)
        yaw = 0.4 + quarter * math.pi / 2
        ranges = sim.scan(moved, x, y, yaw, robot)
        c, s = math.cos(yaw), math.sin(yaw)
        out = np.empty(policy.N_INPUTS)
        policy.observe(ranges, -math.pi, 2 * math.pi / 500, LIDAR_X, HULL, RANGE_MIN,
                       c * (gx - x) + s * (gy - y), -s * (gx - x) + c * (gy - y), STILL, out)
        seen.append(out)
    for other in seen[1:]:
        assert other == pytest.approx(seen[0], abs=1e-9)


def test_goal_at_robot_position_is_finite():
    rng = np.random.default_rng(0)
    case = (*random_case(rng)[:6], 0.0, 0.0, STILL)
    assert np.isfinite(policy.decide(rng.normal(size=policy.N_PARAMS), *case)).all()


def test_outputs_stay_in_range():
    rng = np.random.default_rng(1)
    u = np.array([policy.decide(rng.normal(0, 10, policy.N_PARAMS), *random_case(rng))
                  for _ in range(1000)])
    assert u.shape == (1000, 3)
    assert np.abs(u).max() <= 1
    assert (u.max(axis=0) > 0.99).all() and (u.min(axis=0) < -0.99).all()


@pytest.mark.parametrize('raw,sent', [
    ((0.05, -0.03, 0.01), (0.15, -0.09, 0.03)),         # cả ba đều nhỏ: phóng lên, giữ tỉ lệ
    ((0.0, 0.0, -0.002), (0.0, 0.0, -0.15)),
    ((0.05, -0.4, 0.01), (0.05, -0.4, 0.01)),           # có bánh đang quay: để nguyên
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))])
def test_car_never_stands_still_on_small_commands(raw, sent):
    # Cả ba lệnh dưới xung nhỏ nhất thì xe đứng yên, đầu vào không đổi nữa và xe kẹt mãi.
    weights = np.zeros(policy.N_PARAMS)
    weights[-3 * (policy.N_HIDDEN + 1):].reshape(3, -1)[:, -1] = np.arctanh(raw)     # 3 bias
    case = random_case(np.random.default_rng(5))
    assert policy.decide(weights, *case) == pytest.approx(sent, abs=1e-9)
    assert max(sent) == 0 or max(map(abs, sent)) >= DEAD_ZONE[1]


@pytest.mark.parametrize('distance,speed,expected', [
    (0.09, 0.0, True), (0.09, 0.1, True), (0.09, 0.3, False), (0.11, 0.0, False)])
def test_arrived_needs_near_and_slow(distance, speed, expected):
    # 4 tọa độ đo gần nhất, cách nhau 0,1 s, cái cuối là mới nhất; B ở (1, 2).
    track = np.array([[1 + distance + speed * 0.1 * k, 2.0] for k in (3, 2, 1, 0)])
    assert policy.arrived(track, 1.0, 2.0) is expected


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
    np.savez(tmp_path / 'bad.npz', weights=np.zeros(418))
    with pytest.raises(ValueError, match='699.*418'):
        policy.load(tmp_path / 'bad.npz')


def test_describe_lists_every_input_and_output():
    text = policy.describe()
    for word in ('25', '24', '3', '699', '18 hướng', 'Khoảng cách tới B', 'phía bánh', 'vừa gửi',
                 '/omni3/cmd_vel'):
        assert word in text, word
    for word in ('vx', 'vy', 'm/s'):
        assert word not in text, word
