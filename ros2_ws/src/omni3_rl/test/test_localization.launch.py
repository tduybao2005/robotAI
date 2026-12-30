"""Tọa độ chỉ từ lidar so với vị trí thật trong Gazebo, và xe chạy nhanh tới đâu thì còn đúng."""
import math
import sys
import unittest
from pathlib import Path

import launch
import launch_testing
import numpy as np
import rclpy
from launch.actions import GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import SetRemap
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64MultiArray

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC / 'omni3_rl'), str(SRC / 'omni3_sim' / 'test')]

from sim_harness import SimProbe, isolate, leftover_processes, sim_launch, wrap  # noqa: E402

from omni3_rl import sim  # noqa: E402

isolate(81)

LOCALIZATION = str(SRC / 'omni3_rl' / 'launch' / 'localization.launch.py')
MAX_ERROR, MAX_TURN_ERROR, MAX_DELAY = 0.05, math.radians(3), 0.3


def generate_test_description():
    # Test đứng giữa /scan và phần định vị để ngắt được tín hiệu.
    localization = GroupAction([
        SetRemap('/scan', '/scan_relay'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(LOCALIZATION),
                                 launch_arguments={'use_sim_time': 'true'}.items())])
    return launch.LaunchDescription([*sim_launch().entities, localization])


class PoseProbe(SimProbe):

    def __init__(self):
        super().__init__()
        self.poses, self.relay = [], True      # poses: (giờ nhận, x, y, yaw)
        self._scan = self.create_publisher(LaserScan, '/scan_relay', 10)
        self.create_subscription(
            LaserScan, '/scan', lambda m: self.relay and self._scan.publish(m), 10)
        self.create_subscription(Float64MultiArray, '/omni3/pose_ban_do',
                                 lambda m: self.poses.append((self.now(), *m.data)), 10)

    def hold(self, u, seconds):
        end = self.now() + seconds
        while self.now() < end:
            self.send(u)
            self.sleep_sim(0.05)

    def standing_error(self):
        """(m, rad) khi xe đã đứng yên, trung bình 1 s."""
        self.send([0, 0, 0])
        self.sleep_sim(1.5)
        seen, truth = len(self.poses), self.pose()
        self.wait_until(lambda: len(self.poses) >= seen + 10, '10 tọa độ mới', timeout=10.0)
        p = np.array(self.poses[seen:])
        return (math.dist(p[:, 1:3].mean(axis=0), (truth.x, truth.y)),
                abs(np.mean([wrap(yaw - truth.yaw) for yaw in p[:, 3]])))

    def moving_error(self, begin, end):
        """(độ trễ, p95 vị trí, p95 góc) của các tọa độ nhận trong khoảng giờ này, sau khi bù trễ."""
        p = np.array([q for q in list(self.poses) if begin <= q[0] <= end])
        truth = np.array([(q.t, q.x, q.y, q.yaw) for q in list(self._truth)
                          if begin - 1 <= q.t <= end])
        truth[:, 3] = np.unwrap(truth[:, 3])
        best = None
        for delay in np.arange(0, 0.6, 0.01):
            x, y, yaw = (np.interp(p[:, 0] - delay, truth[:, 0], truth[:, i]) for i in (1, 2, 3))
            off = np.hypot(p[:, 1] - x, p[:, 2] - y)
            turn = np.abs(np.angle(np.exp(1j * (p[:, 3] - yaw))))
            cost = np.mean(off**2 + (0.1 * turn)**2)
            if best is None or cost < best[0]:
                best = cost, delay, np.percentile(off, 95), np.percentile(turn, 95)
        return best[1:]


class TestLocalization(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.probe = PoseProbe()
        cls.probe.wait_ready()
        cls.probe.wait_until(lambda: cls.probe.poses, 'tọa độ đầu tiên', timeout=30.0)

    @classmethod
    def tearDownClass(cls):
        cls.probe.close()
        rclpy.shutdown()

    def assert_standing(self):
        off, turn = self.probe.standing_error()
        print(f'đứng yên: lệch {off * 1000:.0f} mm, {math.degrees(turn):.2f}°')
        self.assertLessEqual(off, 0.03)
        self.assertLessEqual(math.degrees(turn), 2)

    def test_1_standing_still(self):
        self.assert_standing()

    def test_2_error_by_speed(self):
        rows = []
        for kind, level, seconds in [('đi', 0.3, 3.0), ('đi', 0.5, 3.0), ('đi', 0.7, 2.2),
                                     ('đi', 1.0, 1.5), ('xoay', 0.12, 4.0), ('xoay', 0.2, 4.0),
                                     ('xoay', 0.3, 4.0)]:
            u = [level, -level, 0] if kind == 'đi' else [level] * 3
            begin = self.probe.now()
            for sign in (1, -1) * (2 if kind == 'đi' else 1):
                self.probe.hold([sign * v for v in u], seconds)
                self.probe.hold([0, 0, 0], 0.4)
            errors = self.probe.moving_error(begin, self.probe.now())
            speed = level * 29.32 * 0.029 / (math.sin(math.pi / 3) if kind == 'đi' else 0.10819)
            rows.append((kind, level, speed, *errors))
        print(f'\n{"":6}{"lệnh":>6}{"tốc độ":>14}{"trễ":>9}{"p95 vị trí":>13}{"p95 góc":>10}')
        for kind, level, speed, delay, off, turn in rows:
            unit = 'm/s' if kind == 'đi' else 'rad/s'
            print(f'{kind:6}{level:6.2f}{speed:8.2f} {unit:5}{delay:7.2f} s{off * 100:10.1f} cm'
                  f'{math.degrees(turn):9.1f}°')
        limits = {'đi': sim.SPEED_LIMIT, 'xoay': sim.TURN_LIMIT}
        allowed = [r for r in rows if r[2] <= limits[r[0]] + 0.01]
        self.assertEqual({r[0] for r in allowed}, {'đi', 'xoay'})
        for kind, level, _, delay, off, turn in allowed:
            with self.subTest(kind=kind, level=level):
                self.assertLessEqual(off, MAX_ERROR)
                self.assertLessEqual(turn, MAX_TURN_ERROR)
                self.assertLessEqual(delay, MAX_DELAY)

    def test_3_recovers_after_a_drive(self):
        # Mỗi lệnh rồi lệnh ngược lại, để xe quanh quẩn ở giữa phòng.
        for u in ([0.4, -0.4, 0], [0.4, 0, 0], [-0.25, -0.25, 0.5], [0, 0.4, 0], [0.3, -0.3, 0.15],
                  [0, 0, 0.4], [0.12, 0.12, 0.12], [0.2, -0.45, 0.15]):
            self.probe.hold(u, 3.75)
            self.probe.hold([-v for v in u], 3.75)
        self.assert_standing()

    def test_4_pose_stops_when_scan_stops(self):
        self.probe.relay = False
        try:
            self.probe.sleep_sim(0.5)
            seen = len(self.probe.poses)
            self.probe.sleep_sim(1.0)
            self.assertEqual(len(self.probe.poses), seen)
        finally:
            self.probe.relay = True
        self.probe.wait_until(lambda: len(self.probe.poses) > seen, 'tọa độ trở lại', timeout=10.0)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):

    def test_nothing_outlives_the_launch(self):
        self.assertEqual(leftover_processes(), [])
