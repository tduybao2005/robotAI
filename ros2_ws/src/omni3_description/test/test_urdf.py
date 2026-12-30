import itertools
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xacro

PKG = Path(__file__).resolve().parents[1]
XACRO = str(PKG / 'urdf' / 'omni3.urdf.xacro')
sys.path.insert(0, str(PKG / 'scripts'))

from generate_meshes import load_params  # noqa: E402

P = load_params()
URDF = xacro.process_file(XACRO).documentElement
SIDES = ('left', 'rear', 'right')
DRIVERS = ('front', 'rear_left', 'rear_right')
UNDERSIDE = 0.0495  # đáy mica so với sàn

rad = math.radians


def children(node, tag):
    return [c for c in node.childNodes if c.nodeType == c.ELEMENT_NODE and c.tagName == tag]


def floats(text):
    return [float(x) for x in text.split()]


def origin(node):
    found = children(node, 'origin')
    if not found:
        return [0, 0, 0], [0, 0, 0]
    return (floats(found[0].getAttribute('xyz') or '0 0 0'),
            floats(found[0].getAttribute('rpy') or '0 0 0'))


def matrix(xyz, rpy):
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    m = np.eye(4)
    m[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    m[:3, 3] = xyz
    return m


def joint(name):
    node = next(j for j in children(URDF, 'joint') if j.getAttribute('name') == name)
    xyz, rpy = origin(node)
    axis, limit = children(node, 'axis'), children(node, 'limit')
    return SimpleNamespace(
        type=node.getAttribute('type'), xyz=xyz, rpy=rpy,
        axis=floats(axis[0].getAttribute('xyz')) if axis else None,
        effort=float(limit[0].getAttribute('effort')) if limit else None,
        velocity=float(limit[0].getAttribute('velocity')) if limit else None)


def link(name):
    return next(n for n in children(URDF, 'link') if n.getAttribute('name') == name)


def link_names():
    return {n.getAttribute('name') for n in children(URDF, 'link')}


def in_footprint(name):
    """Phép biến đổi base_footprint -> link."""
    m = np.eye(4)
    while name != 'base_footprint':
        j = next(j for j in children(URDF, 'joint')
                 if children(j, 'child')[0].getAttribute('link') == name)
        m = matrix(*origin(j)) @ m
        name = children(j, 'parent')[0].getAttribute('link')
    return m


def box_corners(size, m):
    pts = np.array(list(itertools.product(*[(-s / 2, s / 2) for s in size])))
    return pts @ m[:3, :3].T + m[:3, 3]


def visual_corners(name):
    """Góc của hộp bao mọi visual (hộp, trụ) của link, trong base_footprint."""
    out = []
    for v in children(link(name), 'visual'):
        m = in_footprint(name) @ matrix(*origin(v))
        geom = children(v, 'geometry')[0]
        for b in children(geom, 'box'):
            out.append(box_corners(floats(b.getAttribute('size')), m))
        for c in children(geom, 'cylinder'):
            r, h = float(c.getAttribute('radius')), float(c.getAttribute('length'))
            out.append(box_corners((2 * r, 2 * r, h), m))
    return np.concatenate(out)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


@pytest.mark.parametrize('name,deg', [('left', 60), ('rear', 180), ('right', 300)])
def test_wheel_pose_axis_and_limits(name, deg):
    j = joint(f'wheel_{name}_joint')
    assert j.type == 'continuous'
    assert j.xyz == pytest.approx(
        [0.10819 * math.cos(rad(deg)), 0.10819 * math.sin(rad(deg)), 0], abs=1e-5)
    assert wrap(j.rpy[2] - rad(deg)) == pytest.approx(0, abs=1e-5)
    assert j.axis == [1, 0, 0]
    assert (j.effort, j.velocity) == pytest.approx((0.196, 29.32), abs=1e-2)
    assert f'wheel_{name}_link' in link_names()


def test_wheels_touch_ground():
    assert joint('base_joint').xyz == pytest.approx([0, 0, 0.029], abs=1e-6)
    for name in SIDES:
        assert in_footprint(f'wheel_{name}_link')[2, 3] == pytest.approx(0.029, abs=1e-6)
        geom = children(children(link(f'wheel_{name}_link'), 'collision')[0], 'geometry')[0]
        assert float(children(geom, 'cylinder')[0].getAttribute('radius')) == 0.029


def test_shaft_and_coupling_join_motor_to_wheel():
    # Trục và khớp nối thuộc link bánh nên quay cùng bánh; hai cái cùng trục với động cơ.
    motor_face, bracket_face, wheel_face = 0.085, 0.088, 0.10819 - 0.014
    for name in SIDES:
        m = in_footprint(f'wheel_{name}_link')
        spans = {}
        for v in children(link(f'wheel_{name}_link'), 'visual'):
            xyz, rpy = origin(v)
            for c in children(children(v, 'geometry')[0], 'cylinder'):
                if xyz[1:] == [0, 0]:
                    assert rpy == pytest.approx([0, math.pi / 2, 0])
                    r = np.linalg.norm(m[:2, 3]) + xyz[0]
                    half = float(c.getAttribute('length')) / 2
                    spans[float(c.getAttribute('radius'))] = (r - half, r + half)
        assert set(spans) == {0.002, 0.0065}
        assert spans[0.002] == pytest.approx((motor_face, wheel_face), abs=1e-5)
        start, stop = spans[0.0065]
        assert bracket_face < start < bracket_face + 0.002  # không cọ vào ke L đứng yên
        assert stop == pytest.approx(wheel_face, abs=1e-5)


def test_wheel_contact_is_a_thin_line_at_the_middle():
    # Tiếp xúc trải suốt 28 mm làm tốc độ xoay tại chỗ sai khoảng 11%.
    for name in SIDES:
        node = children(link(f'wheel_{name}_link'), 'collision')[0]
        geom = children(node, 'geometry')[0]
        assert float(children(geom, 'cylinder')[0].getAttribute('length')) == 0.002
        assert origin(node)[0] == [0, 0, 0]


def test_lidar_is_on_x_axis():
    m = in_footprint('lidar_link')
    assert m[:3, 3] == pytest.approx([0.0862, 0, 0.0850], abs=1e-6)
    assert m[:3, :3] == pytest.approx(np.eye(3), abs=1e-9)


@pytest.mark.parametrize('name,gap', [('lidar_link', 0.006), ('pi_link', 0.012)])
def test_outer_edge_sits_inside_the_plate(name, gap):
    # Đo trên xe: mép ngoài lidar cách mép tròn của mica 6 mm, mép ngoài Pi cách 12 mm.
    corners = visual_corners(name)[:, :2]
    center = in_footprint(name)[:2, 3]
    outward = center / np.linalg.norm(center)
    assert 0.120 - (corners @ outward).max() == pytest.approx(gap, abs=1e-5)
    assert np.linalg.norm(corners, axis=1).max() < 0.120


def total_mass(urdf):
    return sum(float(children(i, 'mass')[0].getAttribute('value'))
               for n in children(urdf, 'link') for i in children(n, 'inertial'))


def test_total_mass():
    assert total_mass(URDF) == pytest.approx(1.341, abs=0.001)


def test_center_of_mass_and_inertia():
    # Gộp mọi link về tâm xe bằng định lý dời trục song song.
    mass, moment, izz = 0.0, np.zeros(3), 0.0
    for n in children(URDF, 'link'):
        for i in children(n, 'inertial'):
            m = float(children(i, 'mass')[0].getAttribute('value'))
            pose = in_footprint(n.getAttribute('name')) @ matrix(*origin(i))
            inertia = children(i, 'inertia')[0]
            local = np.diag([float(inertia.getAttribute(k)) for k in ('ixx', 'iyy', 'izz')])
            mass += m
            moment += m * pose[:3, 3]
            izz += (pose[:3, :3] @ local @ pose[:3, :3].T)[2, 2] + m * (pose[:2, 3] @ pose[:2, 3])
    assert moment / mass == pytest.approx([0.0034, 0.0053, 0.0468], abs=2e-4)
    assert izz == pytest.approx(0.00817, abs=5e-5)


def test_battery_is_clear_of_pi_and_lidar_view():
    assert footprint_gap('battery_link', 'pi_link') > 0
    assert footprint_gap('battery_link', 'lidar_link') > 0
    assert visual_corners('battery_link')[:, 2].max() < in_footprint('lidar_link')[2, 3]


def test_measured_total_goes_into_misc_mass():
    weighed = xacro.process_file(XACRO, mappings={'measured_total': '1.500'}).documentElement
    assert total_mass(weighed) == pytest.approx(1.500, abs=1e-6)


def test_measured_total_below_parts_is_an_error(capsys):
    # Cân ra nhẹ hơn tổng linh kiện: báo lỗi, đừng tạo khối lượng âm.
    with pytest.raises((SystemExit, Exception)) as error:
        xacro.process_file(XACRO, mappings={'measured_total': '1.000'})
    assert 'measured_total' in str(error.value) + capsys.readouterr().err


def test_plate_sits_on_brackets():
    plate = children(link('base_link'), 'collision')[0]
    m = in_footprint('base_link') @ matrix(*origin(plate))
    thickness = float(children(children(plate, 'geometry')[0], 'cylinder')[0]
                      .getAttribute('length'))
    assert thickness == 0.0045
    assert m[2, 3] - thickness / 2 == pytest.approx(UNDERSIDE, abs=1e-6)

    visual = children(link('base_link'), 'visual')[0]
    assert origin(visual) == origin(plate)
    for name in SIDES:
        assert visual_corners(f'bracket_{name}_link')[:, 2].max() == \
            pytest.approx(UNDERSIDE, abs=1e-6)


def test_underside_parts():
    for name in SIDES:
        assert {f'bracket_{name}_link', f'motor_{name}_link'} <= link_names()
    for name in DRIVERS:
        r, angle, yaw = P['driver'][name]
        c = visual_corners(f'driver_{name}_link')
        m = in_footprint(f'driver_{name}_link')
        # Tâm và kích thước của hộp bao trong frame của mạch.
        local = (c - m[:3, 3]) @ m[:3, :3]
        center = m[:3, :3] @ ((local.max(axis=0) + local.min(axis=0)) / 2) + m[:3, 3]
        assert center[:2] == pytest.approx(
            [r * math.cos(rad(angle)), r * math.sin(rad(angle))], abs=1e-4)
        assert np.ptp(local, axis=0)[:2] == pytest.approx([0.070, 0.042], abs=1e-6)
        assert wrap(math.atan2(m[1, 0], m[0, 0]) - rad(yaw)) == pytest.approx(0, abs=1e-4)


def test_driver_is_a_thin_board_with_parts():
    # Mạch thật là tấm mỏng có vài linh kiện, không phải khối đặc.
    for name in DRIVERS:
        sizes = [floats(b.getAttribute('size'))
                 for v in children(link(f'driver_{name}_link'), 'visual')
                 for b in children(children(v, 'geometry')[0], 'box')]
        board, *parts = sorted(sizes, key=lambda s: -s[0] * s[1])
        assert board == pytest.approx([0.070, 0.042, 0.0016], abs=1e-6)
        assert parts and sum(s[0] * s[1] for s in parts) < 0.25 * board[0] * board[1]


def test_underside_clearance():
    for name in SIDES:
        assert visual_corners(f'motor_{name}_link')[:, 2].min() == pytest.approx(0.0165, abs=1e-4)
    for name in DRIVERS:
        assert visual_corners(f'driver_{name}_link')[:, 2].min() == pytest.approx(0.0329, abs=1e-4)


def footprint_gap(name_a, name_b):
    """Khe hở giữa hai hình chữ nhật (hình chiếu bằng), theo trục tách; < 0 là giao nhau."""
    a, b = visual_corners(name_a)[:, :2], visual_corners(name_b)[:, :2]
    axes = [in_footprint(n)[:2, i] for n in (name_a, name_b) for i in (0, 1)]
    return max(max((b @ u).min() - (a @ u).max(), (a @ u).min() - (b @ u).max()) for u in axes)


def test_drivers_clear_motors():
    gaps = [footprint_gap(f'driver_{d}_link', f'motor_{m}_link')
            for d in DRIVERS for m in SIDES]
    assert min(gaps) > 0
    assert min(gaps) == pytest.approx(0.0009, abs=2e-4)
