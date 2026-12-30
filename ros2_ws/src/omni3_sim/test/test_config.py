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


def test_controller_geometry_matches_params():
    c = yaml.safe_load((PKG / 'config' / 'controllers.yaml').read_text())
    c = c['omni_wheel_drive_controller']['ros__parameters']
    p = yaml.safe_load(
        Path(get_package_share_directory('omni3_description'), 'config', 'robot_params.yaml')
        .read_text())
    center = (math.sqrt(p['plate']['radius']**2 - (p['notch']['width'] / 2)**2)
              - p['notch']['depth'] + p['wheel']['gap'] + p['wheel']['width'] / 2)
    assert center == pytest.approx(0.10819, abs=1e-5)
    assert c['robot_radius'] == pytest.approx(center, abs=1e-4)
    assert c['wheel_radius'] == pytest.approx(p['wheel']['radius'], abs=1e-6)
    assert c['wheel_offset'] == pytest.approx(math.pi / 3, abs=1e-6)
    assert c['wheel_names'] == ['wheel_left_joint', 'wheel_rear_joint', 'wheel_right_joint']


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


def test_teleop_uses_sim_time_and_stamped():
    # Lệnh đóng dấu giờ thật có tuổi âm so với giờ mô phỏng nên không bao giờ hết hạn:
    # tắt teleop mà robot vẫn chạy mãi.
    teleop = (PKG / 'scripts' / 'teleop').read_text()
    assert 'use_sim_time:=true' in teleop
    assert 'stamped:=true' in teleop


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
