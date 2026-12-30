#!/usr/bin/env python3
"""Lái xe tới B bằng mạng nơ ron.

/scan + /omni3/pose_ban_do + /goal_pose -> /omni3/cmd_vel [u1, u2, u3]

    ros2 run omni3_rl go_to_goal.py --ros-args -p model:=runs/s0/champion.npz

Mỗi vòng quét tính lệnh một lần và gửi nguyên những gì mạng trả ra. Đứng yên thì không gửi gì, nên
lúc đó vẫn lái tay được. Đang đi mà mất /scan hay tọa độ quá 0,5 s thì dừng, có lại thì đi tiếp.
"""
import math

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64MultiArray, String

from omni3_rl import policy
from omni3_rl.navigator import ARRIVED, GAVE_UP, MOVING, STOP, Navigator
from omni3_rl.robot_model import load_robot

TOO_OLD = 0.5                     # s


class GoToGoal(Node):

    def __init__(self):
        super().__init__('go_to_goal')
        model = self.declare_parameter('model', '').value
        weights, _ = policy.load(model)
        self.navigator = Navigator(weights, load_robot())
        self.pose = self.pose_at = self.scan_at = self.told = None
        self.commands = self.create_publisher(Float64MultiArray, '/omni3/cmd_vel', 10)
        # Người vào sau vẫn nhận được trạng thái hiện tại.
        self.states = self.create_publisher(
            String, '/omni3/nav_state',
            QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Float64MultiArray, '/omni3/pose_ban_do', self.on_pose, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_goal, 10)
        self.create_timer(0.1, self.on_timer)
        self.tell()
        self.get_logger().info(f'Mạng {model}. Đang chờ B trên /goal_pose.')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def fresh(self, at):
        return at is not None and 0 <= self.now() - at <= TOO_OLD

    def send(self, u):
        self.commands.publish(Float64MultiArray(data=u))

    def tell(self):
        """Báo trạng thái mỗi khi nó đổi."""
        if self.navigator.state != self.told:
            self.told = self.navigator.state
            self.states.publish(String(data=self.told))

    def on_goal(self, msg):
        x, y = msg.pose.position.x, msg.pose.position.y
        if msg.header.frame_id != 'map':
            self.get_logger().warning(
                f'Bỏ B: tọa độ phải ở frame "map", nhận frame "{msg.header.frame_id}"')
        elif not (math.isfinite(x) and math.isfinite(y)):
            self.get_logger().warning(f'Bỏ B: tọa độ ({x}, {y}) không hợp lệ')
        else:
            self.get_logger().info(f'Đi tới B ({x:.2f}, {y:.2f})')
            self.navigator.set_goal(x, y)
            self.tell()

    def on_pose(self, msg):
        if len(msg.data) == 3 and all(map(math.isfinite, msg.data)):
            self.pose, self.pose_at = tuple(msg.data), self.now()

    def on_scan(self, msg):
        self.scan_at = self.now()
        if not self.fresh(self.pose_at):
            return                                     # on_timer lo việc dừng xe
        command = self.navigator.step(self.scan_at, msg.ranges, msg.angle_min, msg.angle_increment,
                                      self.pose)
        if command.u is not None:
            self.send(command.u)
        if command.state != self.told:
            if command.state == ARRIVED:
                self.get_logger().info('Đã tới B')
            elif command.state == GAVE_UP:
                self.get_logger().warning(
                    f'Không tới được B: {policy.STUCK_TIME:g} s không tới gần thêm. Xe dừng.')
            self.tell()

    def on_timer(self):
        lost = [name for name, at in (('/scan', self.scan_at), ('tọa độ lidar', self.pose_at))
                if not self.fresh(at)]
        if lost and self.navigator.state == MOVING:
            self.navigator.halt()
            self.send(STOP)
            self.get_logger().warning(f'Xe dừng, đang chờ {" và ".join(lost)}',
                                      throttle_duration_sec=2.0)


def main():
    rclpy.init()
    try:
        rclpy.spin(GoToGoal())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == '__main__':
    main()
