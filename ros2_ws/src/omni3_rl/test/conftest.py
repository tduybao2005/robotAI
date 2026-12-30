import sys
from pathlib import Path

# Test chạy trên mã nguồn, không phải bản đã cài.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from omni3_rl import policy  # noqa: E402
from omni3_rl.robot_model import load_robot  # noqa: E402


@pytest.hookimpl(tryfirst=True)
def pytest_ignore_collect(collection_path):
    # Launch test chạy bằng launch_test; plugin launch_testing bắt pytest nạp nó rồi báo lỗi.
    return True if collection_path.name.endswith('.launch.py') else None


@pytest.fixture(scope='session')
def robot():
    return load_robot()


def straight_weights(far=0.45, gain=0.5, brake=1.5):
    w = np.zeros(policy.N_PARAMS)
    side, ahead = policy.GOAL_SIDE, policy.N_HIDDEN * (policy.N_INPUTS + 1)
    for wheel in range(3):
        toward, away = side + (wheel + 1) % 3, side + (wheel + 2) % 3
        for pair, sign in enumerate((1, -1)):
            row = (2 * wheel + pair) * (policy.N_INPUTS + 1)
            w[row + toward], w[row + away] = gain, -gain
            w[row + policy.DISTANCE], w[row + policy.N_INPUTS] = -sign * brake, sign * brake
            w[ahead + wheel * (policy.N_HIDDEN + 1) + 2 * wheel + pair] = \
                np.arctanh(far) / (2 * np.tanh(gain * np.sqrt(3)))
    return w


@pytest.fixture(scope='session')
def straight():
    """Mạng viết tay: đi thẳng tới B, không nhìn vật cản, chậm lại khi tới gần. Chỉ dùng trong test.

    Với g1..g3 là đầu vào "B về phía bánh nào": u1 theo g2-g3, u2 theo g3-g1, u3 theo g1-g2.
    Mỗi bánh dùng hai nơ ron tanh(s+m) + tanh(s-m), m lớn dần khi B gần lại nên tổng nhỏ dần.
    """
    return straight_weights()
