"""Xe tự đi tới B trong Gazebo, chỉ bằng /scan, tọa độ từ lidar và mạng đã train.

Bài dài: OMNI3_LEGS=50 launch_test test/test_go_to_goal.launch.py
"""
import math
import os
import sys
import unittest
from pathlib import Path
from typing import NamedTuple

import launch
import launch_testing
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from launch.actions import GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import SetRemap
from launch_testing.actions import ReadyToTest
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64MultiArray, String

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC / 'omni3_rl'), str(SRC / 'omni3_sim' / 'test')]

from sim_harness import SimProbe, isolate, leftover_processes, wrap  # noqa: E402

from omni3_rl.navigator import ARRIVED, GAVE_UP, IDLE, MOVING  # noqa: E402
from omni3_rl.robot_model import load_robot  # noqa: E402
from omni3_rl.world import clearance, gazebo_room  # noqa: E402

isolate(79)

LAUNCH = str(SRC / 'omni3_rl' / 'launch' / 'go_to_goal.launch.py')
LEGS = int(os.environ.get('OMNI3_LEGS', 8))
TIME_LIMIT = 20.0                 # s mô phỏng mỗi lượt, như lúc train
SCAN, POSE = 'scan', 'pose'


def generate_test_description():
    # Test đứng giữa cảm biến và những node dùng nó để ngắt được tín hiệu.
    remaps = [SetRemap(f'{node}:/scan', '/scan_relay')
              for node in ('CLaserOdometry2DNode', 'slam_toolbox', 'go_to_goal')]
    remaps.append(SetRemap('go_to_goal:/omni3/pose_ban_do', '/pose_relay'))
    return launch.LaunchDescription([
        GroupAction([*remaps, IncludeLaunchDescription(
            PythonLaunchDescriptionSource(LAUNCH),
            launch_arguments={'headless': 'true', 'rviz': 'false'}.items())]),
        ReadyToTest()])


class Trip(NamedTuple):
    state: str                    # arrived, gave_up, hoặc moving nếu hết giờ
    seconds: float
    miss: float                   # m, vị trí thật cách B
    gap: float                    # m, mép xe gần vật cản nhất trên đường; âm là va chạm
    turned: float                 # độ, tổng góc xe tự xoay

    @property
    def crashed(self):
        return self.gap <= 0


class NavProbe(SimProbe):

    def __init__(self):
        super().__init__()
        self.room, self.hull_radius = gazebo_room(), load_robot().hull_radius
        self.states, self.commands, self.poses = [], [], 0
        self.relay = {SCAN: True, POSE: True}
        self._goal = self.create_publisher(PoseStamped, '/goal_pose', 10)
        scans = self.create_publisher(LaserScan, '/scan_relay', 10)
        poses = self.create_publisher(Float64MultiArray, '/pose_relay', 10)
        self.create_subscription(
            LaserScan, '/scan', lambda m: self.relay[SCAN] and scans.publish(m), 10)

        def on_pose(msg):
            self.poses += 1
            if self.relay[POSE]:
                poses.publish(msg)
        self.create_subscription(Float64MultiArray, '/omni3/pose_ban_do', on_pose, 10)
        self.create_subscription(
            String, '/omni3/nav_state', lambda m: self.states.append(m.data),
            QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(
            Float64MultiArray, '/omni3/cmd_vel', lambda m: self.commands.append(tuple(m.data)), 10)

    def wait_ready(self, timeout=60.0):
        super().wait_ready(timeout)
        self.wait_until(lambda: self.poses > 5, 'tọa độ từ lidar', timeout)
        self.wait_until(lambda: self.states == [IDLE], 'node go_to_goal', timeout)
        self.wait_until(lambda: self._goal.get_subscription_count() > 0, '/goal_pose', timeout)

    def click(self, x, y, frame='map'):
        """Như bấm 2D Goal Pose. Trả về vị trí trong danh sách trạng thái để đợi kết quả sau đó."""
        seen = len(self.states)
        msg = PoseStamped()
        msg.header.frame_id = frame
        msg.pose.position.x, msg.pose.position.y = float(x), float(y)
        msg.pose.orientation.w = 1.0
        self._goal.publish(msg)
        return seen

    def finish(self, goal, seen, began, limit=TIME_LIMIT):
        """Đợi tới khi xe báo xong hoặc hết giờ, rồi chấm cả lượt bằng vị trí thật."""
        while self.now() < began + limit and self.states[seen:][-1:] not in ([ARRIVED], [GAVE_UP]):
            self.sleep_sim(0.05)
        ended = self.now()
        self.sleep_sim(0.7)                                       # đứng hẳn
        track = [p for p in list(self._truth) if p.t >= began]
        return Trip(self.states[-1], ended - began, math.dist((track[-1].x, track[-1].y), goal),
                    min(clearance(self.room, p.x, p.y) for p in track) - self.hull_radius,
                    math.degrees(sum(abs(wrap(b.yaw - a.yaw)) for a, b in zip(track, track[1:]))))

    def go(self, x, y, limit=TIME_LIMIT):
        began = self.now()
        return self.finish((x, y), self.click(x, y), began, limit)

    def turn_to(self, yaw):
        """Lái tay: xoay tại chỗ. Chỉ được khi node đang đứng yên không gửi gì."""
        end = self.now() + 12
        while abs(error := wrap(yaw - self.pose().yaw)) > 0.05:
            if self.now() > end:
                raise TimeoutError(f'Không xoay được tới {math.degrees(yaw):.0f}°')
            self.send([-math.copysign(0.12, error)] * 3)          # cùng dương: theo kim đồng hồ
            self.sleep_sim(0.02)
        self.send([0, 0, 0])
        self.sleep_sim(0.7)


def random_goals(n):
    """n điểm nối tiếp nhau từ chỗ xe đứng lúc bật, cách vật cản >= 0,25 m."""
    room, rng, points = gazebo_room(), np.random.default_rng(0), [(0.0, 0.0)]
    while len(points) <= n:
        p = rng.uniform(room.bounds[[0, 2]], room.bounds[[1, 3]])
        if clearance(room, *p) >= 0.25 and math.dist(p, points[-1]) >= 0.5:
            points.append(tuple(p))
    return points[1:]


class TestGoToGoal(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.probe = NavProbe()
        cls.probe.wait_ready()

    @classmethod
    def tearDownClass(cls):
        cls.probe.close()
        rclpy.shutdown()

    def assert_arrived(self, trip):
        self.assertEqual(trip.state, ARRIVED, trip)
        self.assertLessEqual(trip.miss, 0.15, trip)
        self.assertFalse(trip.crashed, trip)

    def test_1_reaches_random_points(self):
        print(f'\n{"lượt":>5}{"B":>15}{"kết quả":>10}{"giờ":>8}{"cách B":>9}{"hở":>9}{"xoay":>7}')
        trips = []
        for i, goal in enumerate(random_goals(LEGS)):
            trip = self.probe.go(*goal)
            trips.append(trip)
            print(f'{i + 1:5}  ({goal[0]:5.2f},{goal[1]:5.2f}){trip.state:>10}'
                  f'{trip.seconds:6.1f} s{trip.miss * 100:6.1f} cm{trip.gap * 100:6.1f} cm'
                  f'{trip.turned:6.0f}°', flush=True)
        reached = sum(t.state == ARRIVED and t.miss <= 0.15 and not t.crashed for t in trips)
        crashed = sum(t.crashed for t in trips)
        print(f'tới nơi {reached}/{LEGS}, va chạm {crashed}')
        self.assertGreaterEqual(reached, LEGS - LEGS // 25)       # 8/8; bài dài 48/50
        self.assertLessEqual(crashed, LEGS // 50)                 # 0; bài dài 1

    def test_2_same_trip_from_four_headings(self):
        for heading in (0, 90, 180, 270):
            with self.subTest(heading=heading):
                self.assert_arrived(self.probe.go(-1.5, 0.3))
                self.probe.turn_to(math.radians(heading))
                trip = self.probe.go(2.5, 1.1)
                print(f'xe xoay sẵn {heading}°: {trip}')
                self.assert_arrived(trip)

    def test_3_rejects_goal_in_another_frame(self, proc_output):
        before, sent = self.probe.pose(), len(self.probe.commands)
        seen = self.probe.click(0.0, 0.0, frame='odom')
        proc_output.assertWaitFor('phải ở frame "map", nhận frame "odom"', timeout=5,
                                  stream='stderr')
        self.probe.sleep_sim(1.0)
        after = self.probe.pose()
        self.assertLess(math.hypot(after.x - before.x, after.y - before.y), 0.005)
        self.assertEqual(self.probe.states[seen:], [])
        self.assertEqual(self.probe.commands[sent:], [])          # đứng yên thì không gửi gì

    def assert_stops_without(self, signal):
        """Ngắt tín hiệu giữa đường: xe dừng trong 1 s; có lại thì đi tiếp tới B."""
        self.assert_arrived(self.probe.go(-1.5, 0.3))
        began, goal = self.probe.now(), (0.0, 0.0)
        seen = self.probe.click(*goal)
        self.probe.wait_until(lambda: self.probe.speed(0.1) > 0.15, 'xe bắt đầu chạy', timeout=20.0)
        self.probe.relay[signal] = False
        try:
            self.probe.sleep_sim(1.0)
            self.assertLess(self.probe.speed(), 0.02)
            self.assertEqual(self.probe.states[-1], MOVING)
        finally:
            self.probe.relay[signal] = True
        self.assert_arrived(self.probe.finish(goal, seen, began, limit=TIME_LIMIT + 2))

    def test_4_stops_when_scan_is_lost(self):
        self.assert_stops_without(SCAN)

    def test_5_stops_when_pose_is_lost(self):
        self.assert_stops_without(POSE)

    def test_6_unreachable_goal(self):
        trip = self.probe.go(1.8, 1.6, limit=40.0)                # giữa box_big
        print(f'B giữa box_big: {trip}')
        self.assertEqual(trip.state, GAVE_UP)
        self.assertFalse(trip.crashed, trip)

    def test_7_goal_waits_for_pose(self):
        self.probe.relay[POSE] = False
        try:
            self.probe.sleep_sim(0.7)
            before, began = self.probe.pose(), self.probe.now()
            seen = self.probe.click(-0.5, 0.5)
            self.probe.sleep_sim(1.0)
            after = self.probe.pose()
            self.assertLess(math.hypot(after.x - before.x, after.y - before.y), 0.005)
        finally:
            self.probe.relay[POSE] = True
        self.assert_arrived(self.probe.finish((-0.5, 0.5), seen, began, limit=TIME_LIMIT + 2))


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):

    def test_nothing_outlives_the_launch(self):
        self.assertEqual(leftover_processes(), [])
