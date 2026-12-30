#!/usr/bin/python3
"""Sinh meshes/plate.stl và meshes/omni_wheel.stl từ config/robot_params.yaml.

    python3 scripts/generate_meshes.py

Tấm mica: gốc ở tâm, giữa bề dày, trục x hướng lidar. Bánh: gốc ở tâm, trục bánh là trục x.
"""
from pathlib import Path

import numpy as np
import yaml

PKG = Path(__file__).resolve().parents[1]
NOTCH_ANGLES = np.radians([60.0, 180.0, 300.0])

# Chi tiết hình dạng của bánh omni 58 mm, chỉ để nhìn (không ảnh hưởng động lực học).
HUB_RADIUS = 0.018
ROLLER_AXIS_RADIUS = 0.022   # tâm bánh -> trục con lăn
ROLLER_HALF_LENGTH = 0.013
ROLLERS_PER_ROW = 5


def load_params():
    return yaml.safe_load((PKG / 'config' / 'robot_params.yaml').read_text())


def _fan(poly):
    """Tam giác hóa đa giác lồi (N, 3) bằng quạt từ đỉnh đầu."""
    return np.array([[poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1)])


def _quads(a, b):
    """Dải tứ giác giữa hai vòng khép kín cùng số đỉnh a, b (N, 3)."""
    an, bn = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
    return np.concatenate([np.stack([a, an, bn], axis=1), np.stack([a, bn, b], axis=1)])


def plate_triangles(p):
    radius, t = p['plate']['radius'], p['plate']['thickness']
    half_w = p['notch']['width'] / 2
    outer_x = np.sqrt(radius**2 - half_w**2)
    inner_x = outer_x - p['notch']['depth']

    def corner(theta, x, y):
        c, s = np.cos(theta), np.sin(theta)
        return [c * x - s * y, s * x + c * y]

    # Lục giác qua 6 góc trong của khe, cộng 3 thùy giữa các khe: mảnh nào cũng lồi.
    hexagon = [corner(th, inner_x, side) for th in NOTCH_ANGLES for side in (-half_w, half_w)]
    half_notch = np.arcsin(half_w / radius)
    lobes = []
    for th in NOTCH_ANGLES:
        nxt = th + np.radians(120.0)
        start, stop = th + half_notch, nxt - half_notch
        arc = np.linspace(start, stop, int(np.ceil(np.degrees(stop - start))) + 1)
        lobes.append([corner(th, inner_x, half_w)]
                     + [[radius * np.cos(a), radius * np.sin(a)] for a in arc]
                     + [corner(nxt, inner_x, -half_w)])

    def at(points, z):
        points = np.asarray(points)
        return np.column_stack([points, np.full(len(points), z)])

    tris = []
    for poly in [hexagon] + lobes:
        tris.append(_fan(at(poly, t / 2)))
        tris.append(_fan(at(poly[::-1], -t / 2)))
    outline = [pt for lobe in lobes for pt in lobe]
    tris.append(_quads(at(outline, -t / 2), at(outline, t / 2)))
    return np.concatenate(tris)


def _revolve(axis_pos, radii, segments):
    """Khối tròn xoay kín quanh trục x; axis_pos tăng dần."""
    phi = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    rings = [np.column_stack([np.full(segments, x), r * np.cos(phi), r * np.sin(phi)])
             for x, r in zip(axis_pos, radii)]
    tris = [_quads(rings[i], rings[i + 1]) for i in range(len(rings) - 1)]
    tris += [_fan(rings[-1]), _fan(rings[0][::-1])]
    return np.concatenate(tris)


def omni_wheel_triangles(p):
    radius, width = p['wheel']['radius'], p['wheel']['width']
    tris = [_revolve([-width / 2, width / 2], [HUB_RADIUS] * 2, 48)]

    s = np.linspace(-ROLLER_HALF_LENGTH, ROLLER_HALF_LENGTH, 13)
    roller = _revolve(s, np.sqrt(radius**2 - s**2) - ROLLER_AXIS_RADIUS, 16)
    # Trục con lăn (x) quay về phương tiếp tuyến (y), rồi dời ra bán kính ROLLER_AXIS_RADIUS theo z.
    roller = np.stack([-roller[..., 1], roller[..., 0], roller[..., 2]], axis=-1)
    roller[..., 2] += ROLLER_AXIS_RADIUS

    pitch = 2 * np.pi / ROLLERS_PER_ROW
    for row, x in enumerate((-width / 4, width / 4)):
        for i in range(ROLLERS_PER_ROW):
            a = i * pitch + row * pitch / 2
            c, sn = np.cos(a), np.sin(a)
            rot = np.array([[1, 0, 0], [0, c, -sn], [0, sn, c]])
            tris.append(roller @ rot.T + [x, 0, 0])
    return np.concatenate(tris)


def write_stl(path, tris):
    """STL nhị phân, header cố định để so được từng byte."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    data = np.zeros(len(tris), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
    data['n'], data['v'] = n, tris
    header = b'omni3_description generate_meshes.py'.ljust(80, b'\0')
    Path(path).write_bytes(header + np.uint32(len(tris)).tobytes() + data.tobytes())


def main(out_dir=PKG / 'meshes'):
    p = load_params()
    write_stl(Path(out_dir) / 'plate.stl', plate_triangles(p))
    write_stl(Path(out_dir) / 'omni_wheel.stl', omni_wheel_triangles(p))


if __name__ == '__main__':
    main()
