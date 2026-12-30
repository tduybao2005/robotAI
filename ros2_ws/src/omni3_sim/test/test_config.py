import importlib.machinery
import importlib.util
import itertools
import math
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest
import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext
from launch.actions import SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource

PKG = Path(__file__).resolve().parents[1]
GZ = 'http://gazebosim.org/schema'

rad = math.radians


def test_wheel_order():
    # Bánh 1, 2, 3 đếm theo chiều kim đồng hồ nhìn từ trên; bánh 3 đối diện lidar.
    c = yaml.safe_load((PKG / 'config' / 'controllers.yaml').read_text())
    assert c['wheel_velocity_controller']['ros__parameters']['joints'] == [
        'wheel_left_joint', 'wheel_right_joint', 'wheel_rear_joint']


def room_shapes():
    """(tường, vật cản): mỗi vật là (x, y, nửa dài, nửa rộng, bán kính)."""
    walls, things = [], {}
    for model in ET.parse(PKG / 'worlds' / 'room.sdf').getroot().iter('model'):
        geometry = model.find('link/collision/geometry')
        if geometry.find('plane') is not None:
            continue
        x, y = (float(v) for v in model.findtext('pose').split()[:2])
        if geometry.find('box') is not None:
            sx, sy, _ = (float(v) for v in geometry.findtext('box/size').split())
            shape = (x, y, sx / 2, sy / 2, 0.0)
        else:
            shape = (x, y, 0.0, 0.0, float(geometry.findtext('cylinder/radius')))
        if model.get('name').startswith('wall'):
            walls.append(shape)
        else:
            things[model.get('name')] = shape
    return walls, things


def gap(a, b):
    return math.hypot(max(abs(a[0] - b[0]) - a[2] - b[2], 0),
                      max(abs(a[1] - b[1]) - a[3] - b[3], 0)) - a[4] - b[4]


def test_room_has_eight_obstacles():
    walls, things = room_shapes()
    assert len(walls) == 4
    assert set(things) == {'box_big', 'box_small', 'cylinder',
                           'box_long', 'box_mid', 'box_tall', 'post_1', 'post_2'}
    # Xe rộng 0,25 m phải lọt mọi khe, và chỗ xe xuất hiện phải trống.
    gaps = {(a, b): gap(things[a], things[b]) for a, b in itertools.combinations(things, 2)}
    gaps |= {(a, i): gap(things[a], w) for a in things for i, w in enumerate(walls)}
    assert min(gaps.values()) >= 0.45 - 1e-9, min(gaps, key=gaps.get)
    assert min(gap(t, (0, 0, 0, 0, 0)) for t in things.values()) >= 0.8


def test_room_visuals_match_collisions():
    # Lidar thấy visual, bánh xe đụng collision: hai thứ lệch nhau thì xe đâm vật nó không thấy.
    for link in ET.parse(PKG / 'worlds' / 'room.sdf').getroot().iter('link'):
        shapes = [[(e.tag, (e.text or '').strip()) for e in link.find(kind).iter()
                   if e.tag not in (kind, 'material', 'ambient', 'diffuse')]
                  for kind in ('collision', 'visual')]
        assert shapes[0] == shapes[1]


@pytest.fixture(scope='module')
def sdf(tmp_path_factory):
    urdf = tmp_path_factory.mktemp('sdf') / 'omni3.urdf'
    urdf.write_text(xacro.process_file(str(PKG / 'urdf' / 'omni3_sim.urdf.xacro')).toxml())
    out = subprocess.run(['gz', 'sdf', '-p', str(urdf)],
                         capture_output=True, text=True, check=True).stdout
    # `gz sdf -p` giữ thuộc tính gz:... nhưng không phải lúc nào cũng khai báo namespace.
    if 'xmlns:gz' not in out:
        out = out.replace('<sdf ', f'<sdf xmlns:gz="{GZ}" ', 1)
    return ET.fromstring(out)


def test_gazebo_sees_the_full_mass(sdf):
    # Khớp cố định bị gộp khi đổi sang SDF; khối lượng phải còn đủ.
    masses = [float(m.text) for m in sdf.findall('.//link/inertial/mass')]
    assert sum(masses) == pytest.approx(1.341, abs=0.001)


def wheel_ode_friction(sdf, name):
    ode = sdf.find(f".//link[@name='wheel_{name}_link']/collision/surface/friction/ode")
    fdir1 = ode.find('fdir1')
    return SimpleNamespace(
        mu=float(ode.findtext('mu')), mu2=float(ode.findtext('mu2')),
        fdir1=SimpleNamespace(attrib=fdir1.attrib, vector=[float(x) for x in fdir1.text.split()]))


@pytest.mark.parametrize('name,deg', [('left', 60), ('rear', 180), ('right', 300)])
def test_wheel_friction_survives_sdf_conversion(sdf, name, deg):
    ode = wheel_ode_friction(sdf, name)
    assert ode.fdir1.attrib[f'{{{GZ}}}expressed_in'] == 'base_footprint'
    assert ode.fdir1.vector == pytest.approx(
        [math.sin(rad(deg)), -math.cos(rad(deg)), 0], abs=1e-4)
    assert (ode.mu, ode.mu2) == (0.8, 0.0)


@pytest.fixture
def teleop():
    path = str(PKG / 'scripts' / 'teleop')
    loader = importlib.machinery.SourceFileLoader('teleop', path)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader('teleop', loader))
    loader.exec_module(module)
    return module


def test_teleop_keys(teleop):
    assert set(teleop.KEYS) == set('i,JLjl')
    for level in (0.3, 1.0):
        for key in teleop.KEYS:
            driver = teleop.Teleop(level)
            driver.press(key, now=0.0)
            u = driver.command(now=0.0)
            assert len(u) == 3 and all(-1 <= v <= 1 for v in u) and any(u)
    assert teleop.KEYS['i'] == (1, -1, 0) and teleop.KEYS['J'] == (-0.5, -0.5, 1)
    for key, opposite in ('i,', 'JL', 'jl'):
        assert [-v for v in teleop.KEYS[key]] == list(teleop.KEYS[opposite])
    assert len(set(teleop.KEYS['j'])) == len(set(teleop.KEYS['l'])) == 1
    assert teleop.KEYS['l'][0] > 0          # cả ba dương: xoay theo chiều kim đồng hồ


def test_teleop_speed_level(teleop):
    driver = teleop.Teleop()
    assert driver.level == 0.3
    driver.press('q', now=0.0)
    assert driver.level == pytest.approx(0.33)
    driver.press('z', now=0.0)
    assert driver.level == pytest.approx(0.3)
    for _ in range(100):
        driver.press('q', now=0.0)
    assert driver.level == 1.0


def test_teleop_hold_and_release(teleop):
    # Bàn phím chỉ lặp phím sau khoảng 0,5 s: trong lúc đó xe vẫn phải đi đều.
    driver = teleop.Teleop()
    assert driver.command(now=0.0) is None          # chưa bấm gì thì im lặng
    driver.press('i', now=0.0)
    assert driver.command(now=0.55) == pytest.approx([0.3, -0.3, 0])
    driver.press('i', now=0.55)
    assert driver.command(now=1.1) == pytest.approx([0.3, -0.3, 0])
    # Thả phím: gửi lệnh dừng một lúc rồi im lặng, để mạng nơ ron còn lái được.
    assert driver.command(now=1.3) == [0, 0, 0]
    assert driver.command(now=5.0) is None


def test_teleop_other_key_stops_at_once(teleop):
    driver = teleop.Teleop()
    driver.press('i', now=0.0)
    driver.press(' ', now=0.1)
    assert driver.command(now=0.1) == [0, 0, 0]


@pytest.mark.parametrize('user_value,expected', [(None, '127.0.0.1'), ('10.0.0.5', '10.0.0.5')])
def test_gazebo_discovery_stays_on_loopback(monkeypatch, user_value, expected):
    # Máy nhiều card mạng (Wi-Fi, Docker, VPN): khoảng 1/8 lần khởi động, cầu nối không bao giờ
    # tìm thấy Gazebo nên /clock và /scan im lặng. Chỉ dùng loopback thì không bị.
    monkeypatch.setenv('GZ_IP', user_value or '')
    monkeypatch.setenv('GZ_SIM_RESOURCE_PATH', os.environ.get('GZ_SIM_RESOURCE_PATH', ''))
    if user_value is None:
        monkeypatch.delenv('GZ_IP')
    context = LaunchContext()
    launch_file = PythonLaunchDescriptionSource(str(PKG / 'launch' / 'sim.launch.py'))
    for action in launch_file.get_launch_description(context).entities:
        if isinstance(action, SetEnvironmentVariable):
            action.execute(context)
    assert context.environment.get('GZ_IP') == expected
