import importlib.util
import math
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'lidar_pose.py'


@pytest.fixture(scope='module')
def lidar_pose():
    spec = importlib.util.spec_from_file_location('lidar_pose', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compose(lidar_pose):
    # Đứng ở (1, 2) quay mặt 90° trái, bước tới 3 rồi quay thêm 90°.
    assert lidar_pose.compose((1, 2, math.pi / 2), (3, 0, math.pi / 2)) == \
        pytest.approx((1, 5, math.pi))


@pytest.mark.parametrize('turn', [0.0, 0.7, -2.5])
def test_car_center_from_lidar_motion(lidar_pose, turn):
    # Xe xoay tại chỗ: lidar lệch tâm chạy theo cung tròn, còn tâm xe phải đứng yên.
    r = 0.0862
    lidar = (r * math.cos(turn) - r, r * math.sin(turn), turn)   # so với chỗ lidar lúc đầu
    assert lidar_pose.car_from_lidar(lidar, (r, 0, 0)) == pytest.approx((0, 0, turn), abs=1e-12)


def test_car_center_when_driving_straight(lidar_pose):
    assert lidar_pose.car_from_lidar((0.5, -0.2, 0), (0.0862, 0, 0)) == pytest.approx((0.5, -0.2, 0))
