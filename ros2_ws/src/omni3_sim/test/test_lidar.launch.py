import math
import statistics
import sys
import unittest
from pathlib import Path

import launch_testing
import rclpy
from sensor_msgs.msg import LaserScan

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim_harness import SimProbe, isolate, leftover_processes, sim_launch  # noqa: E402

isolate(78)


def generate_test_description():
    return sim_launch()


class TestLidar(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.probe = SimProbe()
        cls.scans = []
        cls.probe.create_subscription(LaserScan, '/scan', cls.scans.append, 10)
        cls.probe.wait_ready()
        cls.probe.wait_until(lambda: cls.scans, 'bản tin /scan đầu tiên', timeout=20.0)

    @classmethod
    def tearDownClass(cls):
        cls.probe.close()
        rclpy.shutdown()

    def fresh_scans(self, count):
        start = len(self.scans)
        self.probe.wait_until(lambda: len(self.scans) >= start + count, f'{count} bản tin /scan',
                              timeout=10.0)
        return self.scans[start:start + count]

    def test_1_scan_matches_c1_spec(self):
        scans = self.fresh_scans(11)
        s = scans[-1]
        self.assertEqual(s.header.frame_id, 'lidar_link')
        self.assertEqual(len(s.ranges), 500)
        self.assertAlmostEqual(s.angle_increment, math.radians(0.72), delta=1e-4)
        self.assertAlmostEqual(s.range_min, 0.05, places=5)
        self.assertAlmostEqual(s.range_max, 12.0, places=5)
        stamps = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for m in scans]
        self.assertAlmostEqual((stamps[-1] - stamps[0]) / 10, 0.1, delta=0.02)

    def test_2_sees_walls_in_the_right_directions(self):
        # Robot ở gốc, yaw 0; lidar ở x = 0.0862. Phòng không đối xứng nên lật hay xoay đều lộ ra.
        s = self.fresh_scans(1)[0]
        for deg, expected in [(0, 2.914), (90, 2.5), (180, 2.086), (-90, 1.5)]:
            with self.subTest(deg=deg):
                i = round((math.radians(deg) - s.angle_min) / s.angle_increment)
                rays = [s.ranges[(i + k) % len(s.ranges)] for k in range(-2, 3)]
                self.assertAlmostEqual(statistics.median(rays), expected, delta=0.04)

    def test_3_does_not_see_itself(self):
        for s in self.fresh_scans(5):
            self.assertGreaterEqual(min(s.ranges), 0.25)

    def test_4_survives_hitting_a_wall(self):
        self.probe.drive([0.235, 0.235, -0.47], seconds=5.0)  # đâm tường y = -1.5
        p = self.probe.pose()
        print(p)
        self.assertLess(p.y, -1.3, 'robot phải chạm tới tường')
        self.assertGreater(p.y, -1.5, 'robot không được xuyên tường')
        self.assertLess(abs(p.roll), 0.1)
        self.assertLess(abs(p.pitch), 0.1)
        self.assertLess(abs(p.z), 0.02)
        back = self.probe.drive([-0.12, -0.12, 0.24], seconds=3.0)
        print(back)
        self.assertGreaterEqual(back.vy, 0.15)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):

    def test_gazebo_does_not_outlive_the_launch(self):
        self.assertEqual(leftover_processes(), [])
