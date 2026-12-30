import importlib.util
import math
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
MAX = 29.32


@pytest.fixture(scope='module')
def gateway():
    spec = importlib.util.spec_from_file_location(
        'wheel_gateway', PKG / 'scripts' / 'wheel_gateway.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_full_scale(gateway):
    assert gateway.wheel_speeds([1, -1, 0.5], MAX, 0.0) == pytest.approx([29.32, -29.32, 14.66])


def test_dead_zone(gateway):
    # Xung nhỏ hơn mức này thì động cơ thật không quay.
    assert gateway.wheel_speeds([0.09, -0.09, -0.1], MAX, 0.1) == pytest.approx([0, 0, -2.932])


@pytest.mark.parametrize('data,wrong', [
    ([1, 0], '2'), ([0.1, 0.2, 0.3, 0.4], '4'), ([], '0'), ([0.5, math.nan, 0], 'nan'),
    ([0, 0, math.inf], 'inf'), ([1.01, 0, 0], '1.01'), ([0, -2, 0], '-2')])
def test_bad_commands(gateway, data, wrong):
    with pytest.raises(ValueError, match=wrong):
        gateway.wheel_speeds(data, MAX, 0.1)


def test_command_expires(gateway):
    # Không có lệnh mới trong 0,5 s thì phải dừng; giờ mô phỏng chạy lùi (reset) cũng vậy.
    assert not gateway.expired(now=10.4, last=10.0, timeout=0.5)
    assert gateway.expired(now=10.51, last=10.0, timeout=0.5)
    assert gateway.expired(now=0.1, last=10.0, timeout=0.5)
    assert gateway.expired(now=10.0, last=None, timeout=0.5)
