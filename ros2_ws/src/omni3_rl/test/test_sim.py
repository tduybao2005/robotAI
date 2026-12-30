import dataclasses
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory

from omni3_rl import sim
from omni3_rl.robot_model import load_robot
from omni3_rl.world import load_sdf_room


@pytest.fixture(scope='module')
def robot():
    return load_robot()


@pytest.fixture(scope='module')
def room():
    return load_sdf_room(Path(get_package_share_directory('omni3_sim'), 'worlds', 'room.sdf'))


def test_numba_imports_with_broken_coverage():
    # coverage 7.4 của apt làm `import numba` lỗi, kể cả khi pytest-cov đã nạp nó trước.
    code = ('import coverage, sys\n'
            'from omni3_rl._numba import njit\n'
            'assert sys.modules["coverage"] is coverage\n'
            'print(njit(lambda x: x + 1)(1))')
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == '2'


def test_scan_at_origin(robot, room):
    r = sim.scan(room, 0, 0, 0, robot)
    assert r.shape == (500,)
    for deg, expected in [(0, 2.914), (90, 2.5), (180, 2.086), (-90, 1.5)]:
        i = round((math.radians(deg) + math.pi) / (2 * math.pi / 500)) % 500
        assert r[i] == pytest.approx(expected, abs=0.01)


def test_scan_sees_boxes_and_cylinders(robot, room):
    # Lidar ở ngay dưới hộp to, rồi ngay dưới trụ, nhìn lên (+y).
    assert sim.scan(room, 1.8 - robot.lidar_x, 1.0, 0, robot)[375] == pytest.approx(0.4, abs=1e-6)
    assert sim.scan(room, -1.2 - robot.lidar_x, 1.0, 0, robot)[375] == pytest.approx(0.3, abs=1e-6)
    # Xe quay 90° trái: trước mặt là +y, lidar cũng dời theo.
    assert sim.scan(room, 1.8, 1.0, math.pi / 2, robot)[250] == \
        pytest.approx(0.4 - robot.lidar_x, abs=1e-6)


def test_scan_outside_range_is_infinite(robot, room):
    short = dataclasses.replace(robot, range_max=2.0)
    assert sim.scan(room, 0, 0, 0, short)[250] == math.inf
    # Vật cản gần hơn range_min: Gazebo và driver báo -inf.
    assert sim.scan(room, 3.0 - robot.lidar_x - 0.03, 0, 0, robot)[250] == -math.inf


def test_drives_in_commanded_direction(robot):
    for cmd in [(0.4, 0, 0), (0, 0.4, 0), (-0.3, -0.3, 0), (0, 0, 1.0)]:
        moved = sim.drive(robot, *cmd, 2.0)
        assert moved == pytest.approx([2 * c for c in cmd], abs=0.06)


def test_heavier_robot_accelerates_slower_when_torque_limited(robot):
    weak = dataclasses.replace(robot, max_torque=0.02)
    heavy = dataclasses.replace(weak, mass=2 * weak.mass, izz=2 * weak.izz)
    light_dx = sim.drive(weak, 0.8, 0, 0, 0.3, settle=0)[0]
    heavy_dx = sim.drive(heavy, 0.8, 0, 0, 0.3, settle=0)[0]
    assert heavy_dx == pytest.approx(light_dx / 2, rel=0.05)


def test_speed_capped_by_motor(robot):
    a = sim.drive(robot, 5, 0, 0, 1.0, settle=0)[0]
    b = sim.drive(robot, 5, 0, 0, 2.0, settle=0)[0]
    assert 0.95 <= b - a <= 0.99
