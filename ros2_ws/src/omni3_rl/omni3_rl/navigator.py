"""Đi tới B: hỏi mạng lệnh 3 bánh, biết lúc nào đã tới hay nên bỏ cuộc. Không phụ thuộc ROS."""
import math
from typing import NamedTuple

import numpy as np

from omni3_rl import policy

IDLE, MOVING, ARRIVED, GAVE_UP = 'idle', 'moving', 'arrived', 'gave_up'
STOP = (0.0, 0.0, 0.0)


class Command(NamedTuple):
    u: tuple | None               # None: đang đứng yên, không gửi gì để còn lái tay được
    state: str


class Navigator:

    def __init__(self, weights, robot):
        if weights.ndim != 1:
            raise ValueError(f'Cần một mạng, nhận cả đàn {weights.shape}')
        self.weights, self.robot = weights, robot
        self.goal, self.state = None, IDLE
        self.halt()

    def set_goal(self, x, y):
        """B trong bản đồ. Đang đi thì đổi hướng theo B mới ngay."""
        self.goal, self.state = (x, y), MOVING
        self.best_distance, self.waited = math.inf, 0.0

    def halt(self):
        """Xe đã bị dừng vì mất tín hiệu. Quãng thời gian này không tính vào lúc xét bỏ cuộc."""
        self.last, self.track, self.before = STOP, None, None

    def step(self, now, ranges, angle_min, angle_step, pose):
        """Gọi mỗi vòng quét, kể cả lúc đứng yên. pose là (x, y, góc) của xe trong bản đồ."""
        x, y, yaw = pose
        self.track = np.vstack([self.track[1:], (x, y)] if self.track is not None else [(x, y)] * 4)
        elapsed = 0.0 if self.before is None else max(now - self.before, 0.0)
        self.before = now
        if self.state != MOVING:
            return Command(None, self.state)

        dx, dy = self.goal[0] - x, self.goal[1] - y
        self.waited += elapsed
        if math.hypot(dx, dy) < self.best_distance - policy.STUCK_DISTANCE:
            self.best_distance, self.waited = math.hypot(dx, dy), 0.0
        if policy.arrived(self.track, *self.goal):
            return self._finish(ARRIVED)
        if self.waited >= policy.STUCK_TIME:
            return self._finish(GAVE_UP)

        c, s = math.cos(yaw), math.sin(yaw)
        self.last = tuple(float(u) for u in policy.decide(
            self.weights, ranges, angle_min, angle_step, self.robot.lidar_x, self.robot.hull_radius,
            self.robot.range_min, c * dx + s * dy, -s * dx + c * dy, self.last))
        return Command(self.last, MOVING)

    def _finish(self, state):
        self.last, self.state = STOP, state
        return Command(STOP, state)
