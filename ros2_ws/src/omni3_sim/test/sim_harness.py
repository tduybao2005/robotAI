"""Chạy mô phỏng headless và đo robot, dùng chung cho các launch test."""
import math
import os
import threading
import time
from dataclasses import dataclass

import launch
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TwistStamped
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_testing.actions import ReadyToTest
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState


def isolate(domain_id):
    """Tách khỏi ROS và Gazebo khác, kể cả máy khác cùng mạng. Gọi trước rclpy.init()."""
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    os.environ['ROS_DOMAIN_ID'] = str(domain_id)
    os.environ['GZ_PARTITION'] = f'omni3_test_{domain_id}_{os.getpid()}'


def leftover_processes(grace=3.0):
    """Tiến trình còn sống thuộc lần chạy này (nhận ra bằng GZ_PARTITION), trừ chính test."""
    marker = f"GZ_PARTITION={os.environ['GZ_PARTITION']}".encode()

    def scan():
        found = []
        for pid in filter(str.isdigit, os.listdir('/proc')):
            try:
                with open(f'/proc/{pid}/environ', 'rb') as f:
                    if int(pid) == os.getpid() or marker not in f.read().split(b'\0'):
                        continue
                with open(f'/proc/{pid}/cmdline', 'rb') as f:
                    found.append(f"{pid} {f.read().replace(bytes(1), b' ').decode()}")
            except OSError:
                pass  # tiến trình vừa thoát, hoặc của người dùng khác
        return found

    deadline = time.monotonic() + grace
    while (found := scan()) and time.monotonic() < deadline:
        time.sleep(0.1)
    return found


def sim_launch():
    path = os.path.join(get_package_share_directory('omni3_sim'), 'launch', 'sim.launch.py')
    return launch.LaunchDescription([
        IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                 launch_arguments={'headless': 'true', 'rviz': 'false'}.items()),
        ReadyToTest(),
    ])


@dataclass
class Pose6:
    t: float
    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float


@dataclass
class Motion:
    vx: float               # trung bình trong thân xe, đo từ vị trí thật, bỏ 1 s đầu
    vy: float
    wz: float
    gt_delta: tuple         # (x, y, yaw) trong hệ tọa độ thân xe lúc bắt đầu
    odom_delta: tuple
    path_length: float
    max_wheel_speed: float


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _pose6(msg):
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    return Pose6(
        msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, p.x, p.y, p.z,
        math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x**2 + q.y**2)),
        math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x)))),
        math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2)))


def _delta(a, b):
    """Dời từ a tới b, viết trong thân xe tại a."""
    dx, dy, c, s = b.x - a.x, b.y - a.y, math.cos(a.yaw), math.sin(a.yaw)
    return c * dx + s * dy, -s * dx + c * dy, wrap(b.yaw - a.yaw)


def _mean_body_velocity(track):
    x = y = yaw = 0.0
    for a, b in zip(track, track[1:]):
        mid = a.yaw + wrap(b.yaw - a.yaw) / 2
        dx, dy = b.x - a.x, b.y - a.y
        x += math.cos(mid) * dx + math.sin(mid) * dy
        y += -math.sin(mid) * dx + math.cos(mid) * dy
        yaw += wrap(b.yaw - a.yaw)
    dt = track[-1].t - track[0].t
    return x / dt, y / dt, yaw / dt


class SimProbe(Node):

    def __init__(self):
        super().__init__('sim_probe', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self._truth, self._odom, self._wheel_speeds = [], [], []
        self.create_subscription(
            Odometry, '/ground_truth/odom', lambda m: self._truth.append(_pose6(m)), 50)
        self.create_subscription(Odometry, '/odom', lambda m: self._odom.append(_pose6(m)), 50)
        self.create_subscription(JointState, '/joint_states', self._on_joints, 50)
        self._cmd = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

    def _on_joints(self, msg):
        if msg.velocity:
            self._wheel_speeds.append(max(abs(v) for v in msg.velocity))

    def close(self):
        self._executor.shutdown()
        self._thread.join(timeout=5)
        self.destroy_node()

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def wait_until(self, condition, what, timeout=60.0):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                raise TimeoutError(f'Chờ quá {timeout} s: {what}')
            time.sleep(0.002)

    def wait_ready(self, timeout=60.0):
        for what, ready in [
                ('/ground_truth/odom', lambda: self._truth),
                ('/joint_states', lambda: self._wheel_speeds),
                ('/odom', lambda: self._odom),
                ('controller nghe /cmd_vel', lambda: self._cmd.get_subscription_count() > 0)]:
            self.wait_until(ready, what, timeout)

    def sleep_sim(self, seconds):
        end = self.now() + seconds
        self.wait_until(lambda: self.now() >= end, f'{seconds} s giờ mô phỏng',
                        timeout=30.0 + 10 * seconds)

    def send(self, vx, vy, wz, stamped=True):
        msg = TwistStamped()
        msg.header.frame_id = 'base_footprint'
        if stamped:
            msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x, msg.twist.linear.y = float(vx), float(vy)
        msg.twist.angular.z = float(wz)
        self._cmd.publish(msg)

    def pose(self):
        """Vị trí thật mới nhất."""
        return self._truth[-1]

    def speed(self, seconds=0.2):
        """Tốc độ thật (m/s) trung bình trong khoảng thời gian tới."""
        a = self.pose()
        self.sleep_sim(seconds)
        b = self.pose()
        return math.hypot(b.x - a.x, b.y - a.y) / (b.t - a.t)

    def drive(self, vx, vy, wz, seconds):
        truth0, odom0 = self._truth[-1], self._odom[-1]
        wheel0 = len(self._wheel_speeds)
        start = self.now()
        while self.now() < start + seconds:
            self.send(vx, vy, wz)
            self.sleep_sim(0.05)
        stop = self.now()
        self.send(0, 0, 0)
        self.sleep_sim(0.7)  # đứng hẳn rồi mới so odom với vị trí thật

        track = [p for p in list(self._truth) if truth0.t <= p.t]
        steady = [p for p in track if start + 1.0 <= p.t <= stop]
        v = _mean_body_velocity(steady)
        return Motion(
            *v, gt_delta=_delta(truth0, self._truth[-1]), odom_delta=_delta(odom0, self._odom[-1]),
            path_length=sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(track, track[1:])),
            max_wheel_speed=max(self._wheel_speeds[wheel0:]))
