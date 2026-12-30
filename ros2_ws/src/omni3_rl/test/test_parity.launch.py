"""Mô phỏng nhẹ phải cho kết quả như Gazebo; lệch thì mạng train ra không dùng được."""
import math
import statistics
import sys
import unittest
from pathlib import Path

import launch_testing
import rclpy
from sensor_msgs.msg import LaserScan

SRC = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SRC / 'omni3_rl'), str(SRC / 'omni3_sim' / 'test')]

from sim_harness import (  # noqa: E402
    SimProbe, _delta, isolate, leftover_processes, sim_launch)

from omni3_rl import sim  # noqa: E402
from omni3_rl.robot_model import load_robot  # noqa: E402
from omni3_rl.world import gazebo_room  # noqa: E402

isolate(80)


def generate_test_description():
    return sim_launch()


class TimedProbe(SimProbe):

    def pulse(self, *cmd, seconds):
        """Như drive(), cho cả xung ngắn; trả về quãng dời và số giây lệnh thật sự có hiệu lực."""
        before, start = self.pose(), self.now()
        while self.now() < start + seconds:
            self.send(*cmd)
            self.sleep_sim(0.05)
        ran = self.now() - start
        self.send(0, 0, 0)
        self.sleep_sim(0.7)
        return _delta(before, self.pose()), ran


class TestParity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.robot = load_robot()
        cls.probe = TimedProbe()
        cls.scans = []
        cls.probe.create_subscription(LaserScan, '/scan', cls.scans.append, 10)
        cls.probe.wait_ready()
        cls.probe.wait_until(lambda: cls.scans, 'bản tin /scan đầu tiên', timeout=20.0)

    @classmethod
    def tearDownClass(cls):
        cls.probe.close()
        rclpy.shutdown()

    def assert_same_scan(self):
        seen = len(self.scans)
        self.probe.wait_until(lambda: len(self.scans) > seen + 1, '/scan mới', timeout=10.0)
        gazebo, p = self.scans[-1], self.probe.pose()
        light = sim.scan(gazebo_room(), p.x, p.y, p.yaw, self.robot, n=len(gazebo.ranges))
        self.assertAlmostEqual(gazebo.angle_min, -math.pi, places=4)
        errors = [abs(a - b) for a, b in zip(gazebo.ranges, light)]
        median = statistics.median(errors)
        close = sum(e <= 0.05 for e in errors) / len(errors)
        print(f'scan tại ({p.x:.2f}, {p.y:.2f}, {p.yaw:.2f}): trung vị lệch {median:.4f} m, '
              f'{close:.1%} tia lệch <= 5 cm')
        self.assertLessEqual(median, 0.02)
        self.assertGreaterEqual(close, 0.95)

    def test_1_scan_matches_gazebo(self):
        self.assert_same_scan()
        self.probe.drive(0.3, 0.2, 0.6, seconds=1.5)  # chỗ khác, xe quay góc khác
        self.assert_same_scan()

    def compare_motion(self, cmd, seconds):
        gazebo, ran = self.probe.pulse(*cmd, seconds=seconds)
        light = sim.drive(self.robot, *cmd, ran)
        error = math.dist(gazebo[:2], light[:2])
        print(f'{cmd} {ran:.3f} s: Gazebo ({gazebo[0]:.4f}, {gazebo[1]:.4f}), '
              f'mô phỏng nhẹ ({light[0]:.4f}, {light[1]:.4f}), lệch {error * 1000:.1f} mm')
        return error, math.hypot(*gazebo[:2])

    def test_2_motion_matches_gazebo(self):
        for cmd in [(0.4, 0, 0), (-0.4, 0, 0), (0, 0.4, 0), (-0.3, -0.3, 0)]:
            with self.subTest(cmd=cmd):
                error, path = self.compare_motion(cmd, 2.0)
                self.assertGreater(path, 0.6)
                self.assertLessEqual(error, 0.01 + 0.05 * path)

    def test_3_short_pulse_matches_gazebo(self):
        # Tăng tốc và phanh chiếm gần hết quãng đường, nên sai khối lượng hay lực là lộ ra.
        for cmd in [(0.5, 0, 0), (0, -0.5, 0), (-0.5, 0, 0)]:
            with self.subTest(cmd=cmd):
                error, _ = self.compare_motion(cmd, 0.5)
                self.assertLessEqual(error, 0.02)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):

    def test_gazebo_does_not_outlive_the_launch(self):
        self.assertEqual(leftover_processes(), [])
