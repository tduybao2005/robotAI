import itertools
import math
from pathlib import Path

import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory

from omni3_rl.world import (
    clearance, difficulty, line_clearance, load_sdf_room, make_room, random_room, sample,
    training_set)

ROOM_SDF = Path(get_package_share_directory('omni3_sim'), 'worlds', 'room.sdf')


def used(rows, size_column):
    return [tuple(r) for r in rows if r[size_column] > 0]


def test_robot_comes_from_urdf(robot):
    assert robot.mass == pytest.approx(1.341, abs=0.001)
    assert robot.izz == pytest.approx(0.00817, abs=5e-5)
    assert robot.wheel_center_radius == pytest.approx(0.10819, abs=1e-5)
    assert (robot.wheel_radius, robot.lidar_x) == pytest.approx((0.029, 0.0862), abs=1e-6)
    assert (robot.max_wheel_speed, robot.max_torque) == pytest.approx((29.32, 0.196))
    assert robot.hull_radius == pytest.approx(0.1256, abs=1e-4)
    assert (robot.range_min, robot.range_max, robot.range_noise) == (0.05, 12.0, 0.01)


def test_room_comes_from_sdf():
    room = load_sdf_room(ROOM_SDF)
    assert room.bounds == pytest.approx([-2, 3, -1.5, 2.5])
    assert (room.boxes.shape, room.cyls.shape) == ((8, 4), (6, 3))
    assert sorted(used(room.boxes, 2)) == [pytest.approx(b) for b in [
        (-1.0, -0.75, 0.15, 0.15), (0.45, 1.75, 0.15, 0.2), (0.75, 0.75, 0.25, 0.1),
        (1.6, -0.9, 0.15, 0.15), (1.8, 1.6, 0.2, 0.2)]]
    assert sorted(used(room.cyls, 2)) == [pytest.approx(c) for c in [
        (-1.2, 1.5, 0.2), (0.65, -0.75, 0.08), (2.35, 0.45, 0.12)]]


def test_rotated_obstacle_is_rejected(tmp_path):
    # Mô phỏng nhẹ chỉ có hộp song song trục; bỏ qua góc xoay thì train sai mà không ai biết.
    text = ROOM_SDF.read_text()
    assert '<pose>1.8 1.6 0.25 0 0 0</pose>' in text
    rotated = tmp_path / 'room.sdf'
    rotated.write_text(text.replace('<pose>1.8 1.6 0.25 0 0 0</pose>',
                                    '<pose>1.8 1.6 0.25 0 0 0.5</pose>'))
    with pytest.raises(ValueError, match='box_big'):
        load_sdf_room(rotated)


def test_clearance_is_signed_distance_to_nearest_obstacle():
    room = load_sdf_room(ROOM_SDF)
    assert clearance(room, 0.0, 0.0) == pytest.approx(math.hypot(0.5, 0.65))  # góc hộp dài
    assert clearance(room, 2.9, 0.5) == pytest.approx(0.1)               # tường
    assert clearance(room, 1.8, 1.3) == pytest.approx(0.1)               # cạnh hộp
    assert clearance(room, 1.5, 1.3) == pytest.approx(math.hypot(0.1, 0.1))  # góc hộp
    assert clearance(room, -1.2, 1.2) == pytest.approx(0.1)              # trụ
    assert clearance(room, 1.8, 1.55) == pytest.approx(-0.15)            # trong hộp
    assert clearance(room, 3.2, 0.5) == pytest.approx(-0.2)              # ngoài tường


def rooms_of(s):
    return [type(load_sdf_room(ROOM_SDF))(*r) for r in zip(s.rooms, s.boxes, s.cyls)]


def test_samples_are_free_and_apart(robot):
    s = sample(np.random.default_rng(1), 1000, robot)
    for room, a, b in zip(rooms_of(s), s.start, s.goal):
        assert clearance(room, a[0], a[1]) >= 0.20
        assert clearance(room, b[0], b[1]) >= 0.20
        assert math.dist(a[:2], b) >= 0.5
    assert s.reachable.all()
    gazebo = np.mean([np.allclose(r, [-2, 3, -1.5, 2.5]) for r in s.rooms])
    assert 0.22 < gazebo < 0.32      # 30% số phòng có vật cản


def test_blocked_goals_are_inside_obstacles_or_walls(robot):
    s = sample(np.random.default_rng(2), 400, robot, blocked_goals=0.5)
    assert 0.4 < np.mean(~s.reachable) < 0.6
    for room, b, reachable in zip(rooms_of(s), s.goal, s.reachable):
        assert (clearance(room, b[0], b[1]) >= 0.20) == reachable
        assert reachable or clearance(room, b[0], b[1]) <= 0


def test_blocked_goals_cover_obstacles_and_walls_equally(robot):
    # Ít đề ngoài tường quá thì mạng không học được: từng đâm tường 88% số lần như vậy.
    s = sample(np.random.default_rng(2), 400, robot, room=load_sdf_room(ROOM_SDF), blocked_goals=1.0)
    x, y = s.goal.T
    outside = (x < -2) | (x > 3) | (y < -1.5) | (y > 2.5)
    assert 0.42 < outside.mean() < 0.58


def test_dynamics_are_randomized_only_on_request(robot):
    d = sample(np.random.default_rng(3), 1000, robot).dyn
    assert (d[:, 0] / robot.mass).min() < 0.85 and (d[:, 0] / robot.mass).max() > 1.25
    assert d[:, 1] / robot.izz == pytest.approx(d[:, 0] / robot.mass)
    assert d.shape == (1000, 10)
    assert 0.5 <= d[:, 2].min() and d[:, 2].max() <= 0.9
    wheels = d[:, 3:6]               # ba bánh nhanh chậm khác nhau, mỗi bánh lệch tối đa 5%
    assert 22.5 * 0.95 <= wheels.min() and wheels.max() <= 29.3 * 1.05
    assert 1.05 < (wheels.max(axis=1) / wheels.min(axis=1)).max() <= 1.05 / 0.95
    assert set(d[:, 7]) == set(range(11))           # lệnh trễ 0-0,1 s
    assert set(d[:, 8]) == set(range(10, 31))       # tọa độ trễ 0,1-0,3 s
    assert 0 <= d[:, 9].min() < 0.01 and 0.14 < d[:, 9].max() <= 0.15
    fixed = sample(np.random.default_rng(3), 10, robot, randomize=False).dyn
    assert (fixed == fixed[0]).all() and fixed[0, 0] == robot.mass


def box_gap(a, b):
    return math.hypot(max(abs(a[0] - b[0]) - a[2] - b[2], 0),
                      max(abs(a[1] - b[1]) - a[3] - b[3], 0))


def test_random_rooms_have_4_to_12_obstacles():
    rng = np.random.default_rng(4)
    counts = []
    for _ in range(300):
        room = random_room(rng)
        x0, x1, y0, y1 = room.bounds
        assert 3 <= x1 - x0 <= 6 and 3 <= y1 - y0 <= 5
        boxes = used(room.boxes, 2)
        cyls = [(x, y, 0, 0, r) for x, y, r in used(room.cyls, 2)]
        for x, y, hx, hy in boxes:
            assert 0.1 <= hx <= 0.3 and 0.1 <= hy <= 0.3
        for c in cyls:
            assert 0.05 <= c[4] <= 0.25
        things = [(*b, 0) for b in boxes] + cyls
        counts.append(len(things))
        assert len(things) <= (x1 - x0) * (y1 - y0) / 1.5
        for x, y, hx, hy, r in things:
            assert min(x - hx - r - x0, x1 - x - hx - r, y - hy - r - y0, y1 - y - hy - r) >= 0.45
        for a, b in itertools.combinations(things, 2):
            assert box_gap(a, b) - a[4] - b[4] >= 0.45
    assert set(counts) == set(range(4, 13))
    fewer = [len(used(r.boxes, 2)) + len(used(r.cyls, 2))
             for r in (random_room(rng, obstacles=(0, 4)) for _ in range(100))]
    assert set(fewer) == set(range(5))


def test_line_clearance():
    room = load_sdf_room(ROOM_SDF)
    assert line_clearance(room, (-0.5, 0.4), (1.5, 0.4)) == pytest.approx(0.25, abs=1e-3)
    assert line_clearance(room, (1.5, 0.4), (-0.5, 0.4)) == pytest.approx(0.25, abs=1e-3)
    assert line_clearance(room, (0.0, 0.75), (1.5, 0.75)) < 0           # xuyên qua hộp dài
    assert line_clearance(room, (0.0, 0.0), (0.0, 0.0)) == clearance(room, 0, 0)


def kinds(s, robot):
    """Từng đề: 'trống' (phòng không vật cản), 'chắn' hay 'thoáng'."""
    out = []
    for room, a, b in zip(rooms_of(s), s.start, s.goal):
        if not used(room.boxes, 2) and not used(room.cyls, 2):
            out.append('trống')
        else:
            blocked = line_clearance(room, a[:2], b) < robot.hull_radius
            out.append('chắn' if blocked else 'thoáng')
    return out


def test_most_lines_are_blocked(robot):
    k = kinds(sample(np.random.default_rng(6), 1000, robot), robot)
    assert (k.count('chắn'), k.count('trống'), k.count('thoáng')) == (700, 100, 200)
    # Làm tròn lên cho đường bị chắn, và chỉ tính trên các đề tới được.
    s = sample(np.random.default_rng(6), 32, robot, blocked_goals=0.15)
    assert (~s.reachable).sum() == 5
    assert [x for x, ok in zip(kinds(s, robot), s.reachable) if ok].count('chắn') == 19
    # Các loại phải trộn đều, không dồn cục theo thứ tự.
    assert len(set(kinds(s, robot)[:8])) > 1


def test_a_given_room_is_always_used(robot):
    empty = make_room((-2, 2, -2, 2), [], [])
    s = sample(np.random.default_rng(7), 20, robot, room=empty)      # không thể bị chắn
    assert set(kinds(s, robot)) == {'trống'}
    s = sample(np.random.default_rng(7), 100, robot, room=load_sdf_room(ROOM_SDF))
    assert kinds(s, robot).count('chắn') == 70


def test_difficulty_grows(robot):
    assert difficulty(0) == dict(obstacles=(0, 4), detours=pytest.approx(0.3))
    assert difficulty(0.2) == dict(obstacles=(2, 8), detours=pytest.approx(0.5))
    for progress in (0.4, 0.7, 1.0):
        assert difficulty(progress) == dict(obstacles=(4, 12), detours=pytest.approx(0.7))
    for progress, blocked in ((0, 0.3), (1, 0.7)):
        s = training_set(np.random.default_rng(8), 200, robot, progress)
        assert (~s.reachable).sum() == 30                # 15% đề có B không tới được
        k = [x for x, ok in zip(kinds(s, robot), s.reachable) if ok]
        assert k.count('chắn') == pytest.approx(170 * blocked, abs=1)


def test_start_yaw_covers_all_directions(robot):
    yaw = sample(np.random.default_rng(9), 1000, robot).start[:, 2]
    counts, _ = np.histogram(yaw, bins=8, range=(-math.pi, math.pi))
    assert counts.sum() == 1000 and counts.min() > 80


def test_same_seed_same_scenarios(robot):
    a, b = (sample(np.random.default_rng(5), 50, robot, blocked_goals=0.1) for _ in range(2))
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
