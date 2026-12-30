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

    def test_2_wheels_push_the_right_way(self):
        # Đi rồi về, để xe không chạm vật cản. Bánh 1 = 60°, bánh 2 = 300°, bánh 3 = 180°.
        for u, (vx, vy, wz) in [([0.5, -0.5, 0], (0.491, 0, 0)), ([-0.5, 0.5, 0], (-0.491, 0, 0)),
                                ([-0.25, -0.25, 0.5], (0, 0.425, 0)),
                                ([0.25, 0.25, -0.5], (0, -0.425, 0)),
                                ([0.3, 0.3, 0.3], (0, 0, -2.36))]:
            with self.subTest(u=u):
                m = self.probe.drive(u, seconds=2.5)
                print(f'u={u} -> {m}')
                self.assertAlmostEqual(m.vx, vx, delta=0.03)
                self.assertAlmostEqual(m.vy, vy, delta=0.03)
                self.assertAlmostEqual(m.wz, wz, delta=0.1)

    def test_3_each_wheel_alone_turns_the_car_clockwise(self):
        for u in ([0.3, 0, 0], [0, 0.3, 0], [0, 0, 0.3]):
            with self.subTest(u=u):
                m = self.probe.drive(u, seconds=2.0)
                print(f'u={u} -> {m}')
                self.assertLess(m.wz, -0.2)

    def cruise(self, seconds=0.5):
        end = self.probe.now() + seconds
        while self.probe.now() < end:
            self.probe.send([0.3, -0.3, 0])
            self.probe.sleep_sim(0.05)

    def test_4_stops_when_commands_stop(self):
        self.cruise()
        self.assertGreater(self.probe.speed(0.1), 0.1, 'xe phải đang chạy')
        self.probe.sleep_sim(0.9)
        self.assertLess(self.probe.speed(), 0.01, 'xe phải tự dừng khi hết lệnh')

    def test_5_bad_command_is_ignored(self):
        self.probe.sleep_sim(1.0)
        before = self.probe.pose()
        for bad in ([0.5, math.nan, 0], [2, 0, 0], [0.5, -0.5]):
            for _ in range(10):
                self.probe.send(bad)
                self.probe.sleep_sim(0.05)
        after = self.probe.pose()
        self.assertLess(math.hypot(after.x - before.x, after.y - before.y), 0.005)
        self.assertLess(abs(wrap(after.yaw - before.yaw)), 0.01)

        # Lệnh sai không được kéo dài lệnh đúng trước đó.
        self.cruise()
        for _ in range(20):
            self.probe.send([2, 0, 0])
            self.probe.sleep_sim(0.05)
        self.assertLess(self.probe.speed(), 0.01)

    def test_6_full_speed_is_limited_by_motor(self):
        m = self.probe.drive([1, 1, 1], seconds=2.0)
        print(m)
        self.assertLess(m.wz, -6.0, 'xe phải xoay gần hết tốc độ động cơ')
        self.assertLessEqual(m.max_wheel_speed, 29.32 * 1.02)
        self.assert_upright(tilt=0.02, height=0.003)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):

    def test_gazebo_does_not_outlive_the_launch(self):
        self.assertEqual(leftover_processes(), [])
