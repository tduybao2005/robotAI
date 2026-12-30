"""Khối lượng, quán tính và kích thước robot, đọc từ URDF và robot_params.yaml."""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xacro
import yaml
from ament_index_python.packages import get_package_share_directory


@dataclass(frozen=True)
class RobotModel:
    mass: float
    izz: float                  # quanh trục đứng qua tâm xe
    wheel_center_radius: float  # tâm xe -> giữa bánh
    wheel_radius: float
    max_wheel_speed: float      # rad/s
    max_torque: float           # N·m mỗi bánh
    lidar_x: float              # lidar nằm trước tâm xe
    hull_radius: float          # hình tròn nhỏ nhất quanh tâm chứa cả xe
    range_min: float
    range_max: float
    range_noise: float


def _children(node, tag):
    return [c for c in node.childNodes if c.nodeType == c.ELEMENT_NODE and c.tagName == tag]


def _origin(node):
    """(xyz, yaw). Phần nằm ngang của URDF này chỉ có góc yaw."""
    xyz, rpy = '0 0 0', '0 0 0'
    for o in _children(node, 'origin'):
        xyz, rpy = o.getAttribute('xyz') or xyz, o.getAttribute('rpy') or rpy
    return np.array([float(v) for v in xyz.split()]), float(rpy.split()[2])


def _rotate(yaw, xyz):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * xyz[0] - s * xyz[1], s * xyz[0] + c * xyz[1], xyz[2]])


def load_robot():
    share = Path(get_package_share_directory('omni3_description'))
    urdf = xacro.process_file(str(share / 'urdf' / 'omni3.urdf.xacro')).documentElement
    params = yaml.safe_load((share / 'config' / 'robot_params.yaml').read_text())
    joints = {_children(j, 'child')[0].getAttribute('link'): j for j in _children(urdf, 'joint')}

    def in_footprint(link, xyz):
        while link in joints:
            offset, yaw = _origin(joints[link])
            xyz = offset + _rotate(yaw, xyz)
            link = _children(joints[link], 'parent')[0].getAttribute('link')
        return xyz

    mass = izz = 0.0
    for link in _children(urdf, 'link'):
        for inertial in _children(link, 'inertial'):
            m = float(_children(inertial, 'mass')[0].getAttribute('value'))
            x, y, _ = in_footprint(link.getAttribute('name'), _origin(inertial)[0])
            mass += m
            izz += float(_children(inertial, 'inertia')[0].getAttribute('izz')) + m * (x*x + y*y)

    wheel_joint = joints['wheel_left_link']
    limit = _children(wheel_joint, 'limit')[0]
    wheel_center = math.hypot(*_origin(wheel_joint)[0][:2])
    wheel, lidar = params['wheel'], params['lidar']
    return RobotModel(
        mass=mass, izz=izz, wheel_center_radius=wheel_center, wheel_radius=wheel['radius'],
        max_wheel_speed=float(limit.getAttribute('velocity')),
        max_torque=float(limit.getAttribute('effort')),
        lidar_x=float(in_footprint('lidar_link', np.zeros(3))[0]),
        hull_radius=math.hypot(wheel_center + wheel['width'] / 2, wheel['radius']),
        range_min=lidar['range_min'], range_max=lidar['range_max'],
        range_noise=lidar['noise_std'])
