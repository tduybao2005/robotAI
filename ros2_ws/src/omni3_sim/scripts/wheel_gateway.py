#!/usr/bin/env python3
"""Cổng lệnh bánh trong Gazebo: /omni3/cmd_vel [u1, u2, u3] -> tốc độ từng bánh (rad/s).

Đứng vào chỗ của Raspberry Pi trên xe thật: nhận cùng một topic, bỏ lệnh sai, và tự dừng xe khi
quá 0,5 s không có lệnh mới. Không có động học: số thứ i chỉ quay bánh thứ i.
"""
import math
from pathlib import Path

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


def wheel_speeds(data, max_speed, dead_zone):
    """rad/s của 3 bánh. Lệnh sai thì ValueError, không sửa giúp."""
    if len(data) != 3:
        raise ValueError(f'cần đúng 3 số, nhận {len(data)}')
    for u in data:
        if not (math.isfinite(u) and -1 <= u <= 1):
            raise ValueError(f'{u:g} nằm ngoài khoảng -1 tới 1')
    return [0.0 if abs(u) < dead_zone else u * max_speed for u in data]


def expired(now, last, timeout):
    """Giờ mô phỏng có thể chạy lùi khi reset; lúc đó cũng coi là hết hạn."""
    return last is None or not 0 <= now - last <= timeout


class WheelGateway(Node):

    def __init__(self):
        super().__init__('wheel_gateway')
        self.dead_zone = self.declare_parameter('dead_zone', 0.1).value
        self.timeout = self.declare_parameter('timeout', 0.5).value
        params = Path(get_package_share_directory('omni3_description'), 'config',
                      'robot_params.yaml')
        self.max_speed = yaml.safe_load(params.read_text())['motor']['max_velocity']
        self.last = None
        self.wheels = self.create_publisher(
            Float64MultiArray, '/wheel_velocity_controller/commands', 10)
        self.create_subscription(Float64MultiArray, '/omni3/cmd_vel', self.on_command, 10)
        self.create_timer(0.05, self.on_timer)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_command(self, msg):
        try:
            speeds = wheel_speeds(msg.data, self.max_speed, self.dead_zone)
        except ValueError as error:
            self.get_logger().warning(f'Bỏ lệnh /omni3/cmd_vel: {error}',
                                      throttle_duration_sec=1.0)
            return
        self.last = self.now()
        self.wheels.publish(Float64MultiArray(data=speeds))

    def on_timer(self):
        # Bộ điều khiển giữ lệnh cuối mãi mãi nên phải gửi 0 cho nó.
        if expired(self.now(), self.last, self.timeout):
            self.wheels.publish(Float64MultiArray(data=[0.0, 0.0, 0.0]))


def main():
    rclpy.init()
    try:
        rclpy.spin(WheelGateway())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
