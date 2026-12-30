"""Mô phỏng 2D nhẹ, khớp với Gazebo (test_parity.launch.py), chạy song song bằng numba."""
import math

import numpy as np

from omni3_rl._numba import njit

DT = 0.01                         # bước vật lý, bằng nhịp bộ điều khiển trong Gazebo
GRAVITY = 9.81
WHEEL_ANGLES = (math.pi / 3, math.pi, 5 * math.pi / 3)

# Giá trị khớp với Gazebo; bộ đề ngẫu nhiên hóa quanh chúng.
NOMINAL_FRICTION = 0.8
NOMINAL_GAIN = 0.02               # N·m trên mỗi rad/s sai lệch tốc độ bánh
NOMINAL_DELAY = 1                 # bước
GAIN_RANGE = (0.005, 0.02)


def nominal_dynamics(robot):
    return (robot.mass, robot.izz, NOMINAL_FRICTION, robot.max_wheel_speed, NOMINAL_GAIN,
            NOMINAL_DELAY)


def body_constants(robot):
    return np.array([robot.wheel_center_radius, robot.wheel_radius, robot.max_torque])


@njit
def _step(state, vx_cmd, vy_cmd, wz_cmd, dyn, body):
    """Một bước 10 ms. state: x, y, yaw, rồi vx, vy, wz trong thân xe."""
    mass, izz, friction, max_speed, gain = dyn[0], dyn[1], dyn[2], dyn[3], dyn[4]
    center, radius, max_torque = body[0], body[1], body[2]
    vx, vy, wz = state[3], state[4], state[5]
    grip = friction * mass * GRAVITY / 3
    fx = fy = torque = 0.0
    for angle in WHEEL_ANGLES:
        s, c = math.sin(angle), math.cos(angle)
        target = (s * vx_cmd - c * vy_cmd - center * wz_cmd) / radius
        target = min(max(target, -max_speed), max_speed)
        speed = (s * vx - c * vy - center * wz) / radius
        push = min(max(gain * (target - speed), -max_torque), max_torque) / radius
        push = min(max(push, -grip), grip)
        fx += s * push
        fy -= c * push
        torque -= center * push
    state[3] = vx + (fx / mass + wz * vy) * DT
    state[4] = vy + (fy / mass - wz * vx) * DT
    state[5] = wz + torque / izz * DT
    yaw = state[2] + state[5] * DT / 2
    state[0] += (math.cos(yaw) * state[3] - math.sin(yaw) * state[4]) * DT
    state[1] += (math.sin(yaw) * state[3] + math.cos(yaw) * state[4]) * DT
    state[2] += state[5] * DT


@njit
def _drive(vx, vy, wz, steps, settle_steps, dyn, body):
    state = np.zeros(6)
    delay = int(dyn[5])
    for i in range(steps + settle_steps):
        on = 1.0 if delay <= i < steps + delay else 0.0
        _step(state, on * vx, on * vy, on * wz, dyn, body)
    return state


def drive(robot, vx, vy, wz, seconds, settle=0.7):
    """Chạy lệnh trong `seconds` rồi dừng; trả về (dx, dy, dyaw) trong thân xe lúc đầu."""
    state = _drive(float(vx), float(vy), float(wz), round(seconds / DT), round(settle / DT),
                   np.array(nominal_dynamics(robot), float), body_constants(robot))
    return tuple(state[:3])


# ==================== Lidar ====================

@njit
def _ray(bounds, boxes, cyls, ox, oy, dx, dy):
    """Khoảng cách từ (ox, oy) theo hướng đơn vị (dx, dy) tới vật đầu tiên."""
    dx = dx if abs(dx) > 1e-12 else 1e-12
    dy = dy if abs(dy) > 1e-12 else 1e-12
    best = min(((bounds[1] if dx > 0 else bounds[0]) - ox) / dx,
               ((bounds[3] if dy > 0 else bounds[2]) - oy) / dy)
    for i in range(boxes.shape[0]):
        hx, hy = boxes[i, 2], boxes[i, 3]
        if hx > 0:
            x, y = (boxes[i, 0] - ox) / dx, (boxes[i, 1] - oy) / dy
            near = max(x - hx / abs(dx), y - hy / abs(dy))
            far = min(x + hx / abs(dx), y + hy / abs(dy))
            if 0 <= near <= far and near < best:
                best = near
    for i in range(cyls.shape[0]):
        r = cyls[i, 2]
        if r > 0:
            x, y = cyls[i, 0] - ox, cyls[i, 1] - oy
            along = x * dx + y * dy
            inside = r * r - (x * x + y * y - along * along)
            if inside >= 0:
                near = along - math.sqrt(inside)
                if 0 <= near < best:
                    best = near
    return best


@njit
def _scan(bounds, boxes, cyls, x, y, yaw, lidar_x, range_min, range_max, out):
    """Như LaserScan của Gazebo: tia đầu ở -pi, ngoài tầm là inf, quá gần là -inf."""
    ox, oy = x + lidar_x * math.cos(yaw), y + lidar_x * math.sin(yaw)
    step = 2 * math.pi / out.shape[0]
    for i in range(out.shape[0]):
        a = yaw - math.pi + i * step
        d = _ray(bounds, boxes, cyls, ox, oy, math.cos(a), math.sin(a))
        out[i] = -math.inf if d < range_min else math.inf if d > range_max else d


def scan(room, x, y, yaw, robot, n=500):
    """Một vòng quét không nhiễu khi tâm xe ở (x, y, yaw)."""
    out = np.empty(n)
    _scan(room.bounds, room.boxes, room.cyls, float(x), float(y), float(yaw), robot.lidar_x,
          robot.range_min, robot.range_max, out)
    return out
