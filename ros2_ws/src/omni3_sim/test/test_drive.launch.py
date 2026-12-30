import math
import sys
import unittest
from pathlib import Path

import launch_testing
import rclpy

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim_harness import (  # noqa: E402
    SimProbe, isolate, leftover_processes, sim_launch, wrap)

isolate(77)


def generate_test_description():
    return sim_launch()


class TestDrive(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.probe = SimProbe()
        cls.probe.wait_ready()

    @classmethod
    def tearDownClass(cls):
        cls.probe.close()
        rclpy.shutdown()

    def assert_upright(self, tilt, height):
        p = self.probe.pose()
        self.assertLess(abs(p.roll), tilt)
        self.assertLess(abs(p.pitch), tilt)
        self.assertLess(abs(p.z), height)

    def test_1_stands_still(self):
        a = self.probe.pose()
        self.probe.sleep_sim(2.0)
        b = self.probe.pose()
        self.assert_upright(tilt=0.01, height=0.003)
        self.assertLess(math.hypot(b.x - a.x, b.y - a.y), 0.005)

    def test_2_moves_in_commanded_direction(self):
        for cmd in [(0.2, 0, 0), (0, 0.2, 0), (-0.14, -0.14, 0), (0, 0, 1.0)]:
            with self.subTest(cmd=cmd):
                m = self.probe.drive(*cmd, seconds=3.0)
                print(f'cmd={cmd} -> {m}')
                self.assertAlmostEqual(m.vx, cmd[0], delta=0.02)
                self.assertAlmostEqual(m.vy, cmd[1], delta=0.02)
                self.assertAlmostEqual(m.wz, cmd[2], delta=0.05)

    def test_3_odom_matches_ground_truth_while_spinning_and_driving(self):
        m = self.probe.drive(0.2, 0, 0.5, seconds=4.0)
        print(m)
        self.assertGreater(m.path_length, 0.6)
        error = math.hypot(m.odom_delta[0] - m.gt_delta[0], m.odom_delta[1] - m.gt_delta[1])
        self.assertLessEqual(error, 0.02 + 0.05 * m.path_length)
        self.assertLessEqual(abs(wrap(m.odom_delta[2] - m.gt_delta[2])), 0.1)

    def test_4_zero_stamp_command_times_out(self):
        self.probe.send(0.2, 0, 0, stamped=False)
        self.probe.sleep_sim(0.3)
        self.assertGreater(self.probe.speed(), 0.1, 'lệnh không dấu giờ phải được nhận')
        self.probe.sleep_sim(1.0)
        self.assertLess(self.probe.speed(), 0.01, 'robot phải tự dừng khi hết lệnh')

    def test_5_overspeed_is_limited_by_motor(self):
        m = self.probe.drive(0, 0, 20.0, seconds=2.0)
        print(m)
        self.assertGreater(m.wz, 6.0, 'robot phải xoay gần hết tốc độ động cơ')
        self.assertLessEqual(m.max_wheel_speed, 29.32 * 1.02)
        self.assert_upright(tilt=0.02, height=0.003)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):

    def test_gazebo_does_not_outlive_the_launch(self):
        self.assertEqual(leftover_processes(), [])
