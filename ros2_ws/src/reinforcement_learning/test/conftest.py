import sys
from pathlib import Path

# Test chạy trên mã nguồn, không phải bản đã cài. omni3_rl thì lấy từ workspace đã source.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from omni3_rl.robot_model import load_robot  # noqa: E402


@pytest.fixture(scope='session')
def robot():
    return load_robot()
