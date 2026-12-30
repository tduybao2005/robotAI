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


@pytest.fixture(scope='session')
def straight():
    """Mạng viết tay: đi thẳng tới B, không nhìn vật cản, chậm lại khi tới gần."""
    w = np.zeros(policy.N_PARAMS)
    w[policy.DISTANCE] = 1.0                                 # nơ ron ẩn 0 = tanh(khoảng cách)
    w[policy.N_HIDDEN * (policy.N_INPUTS + 1)] = 1.5         # ra 0 (dọc hướng về B) = 1.5 × nơ ron 0
    return w
