import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'scripts'))

from generate_meshes import (  # noqa: E402
    load_params, main, omni_wheel_triangles, plate_triangles)

P = load_params()


def signed_volume(tris):
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    return np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.0


def test_plate_volume_has_three_notches():
    # Thể tích có dấu > 0 cũng chứng minh pháp tuyến hướng ra ngoài.
    assert signed_volume(plate_triangles(P)) == pytest.approx(1.2030e-4, rel=5e-3)


def test_plate_notch_faces_rear():
    v = plate_triangles(P).reshape(-1, 3)
    assert v[:, 0].max() == pytest.approx(0.120, abs=1e-4)     # phía lidar còn nguyên mép tròn
    assert v[:, 0].min() == pytest.approx(-0.11619, abs=1e-4)  # phía bánh sau bị khoét


def test_wheel_size():  # trục bánh là trục x
    v = omni_wheel_triangles(P).reshape(-1, 3)
    assert np.abs(v[:, 0]).max() == pytest.approx(0.014, abs=1e-4)
    assert np.hypot(v[:, 1], v[:, 2]).max() == pytest.approx(0.029, abs=1e-4)


def test_wheel_normals_face_outward():
    # Moay-ơ + 10 con lăn, mỗi mảnh là một khối kín. Mảnh nào lộn mặt thì tổng bị trừ đi.
    hub = np.pi * 0.018**2 * 0.028
    s = np.linspace(-0.013, 0.013, 2001)
    roller = np.mean(np.pi * (np.sqrt(0.029**2 - s**2) - 0.022)**2) * 0.026
    assert signed_volume(omni_wheel_triangles(P)) == pytest.approx(hub + 10 * roller, rel=0.05)


def test_committed_meshes_match_params(tmp_path):
    main(tmp_path)
    for name in ('plate.stl', 'omni_wheel.stl'):
        assert (tmp_path / name).read_bytes() == (PKG / 'meshes' / name).read_bytes(), \
            f'{name} cũ hơn robot_params.yaml: chạy lại scripts/generate_meshes.py'
