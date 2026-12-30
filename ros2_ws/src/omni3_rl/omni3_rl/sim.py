"""Mô phỏng 2D nhẹ, khớp với Gazebo (test_parity.launch.py), chạy song song bằng numba."""
import math
import types
from typing import NamedTuple

import numpy as np

from omni3_rl import policy
from omni3_rl._numba import njit, prange

DT = 0.01                         # bước vật lý, bằng nhịp bộ điều khiển trong Gazebo
GRAVITY = 9.81
WHEEL_ANGLES = (math.pi / 3, math.pi, 5 * math.pi / 3)

# Giá trị khớp với Gazebo; bộ đề ngẫu nhiên hóa quanh chúng.
NOMINAL_FRICTION = 0.8
NOMINAL_GAIN = 0.02               # N·m trên mỗi rad/s sai lệch tốc độ bánh
NOMINAL_DELAY = 1                 # bước
GAIN_RANGE = (0.005, 0.02)

# Tọa độ từ lidar, đo 4 lần bằng test_localization.launch.py. Ở hai mức giới hạn này sai số p95 là
# 3,0 cm và 2,5°, trễ 0,02-0,03 s sau mỗi vòng quét.
SPEED_LIMIT = 0.5                 # m/s
TURN_LIMIT = 2.36                 # rad/s
POSE_DELAY = (0.1, 0.3)           # s; chờ vòng quét kế tiếp đã mất 0,1 s, xe thật còn thêm Wi-Fi
POSE_NOISE = (0.015, 0.022)       # m, rad: một nửa sai số p95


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


# ==================== Hình học và lidar ====================

@njit
def clearance_at(bounds, boxes, cyls, x, y):
    d = min(x - bounds[0], bounds[1] - x, y - bounds[2], bounds[3] - y)
    for i in range(boxes.shape[0]):
        if boxes[i, 2] > 0:
            dx = abs(x - boxes[i, 0]) - boxes[i, 2]
            dy = abs(y - boxes[i, 1]) - boxes[i, 3]
            d = min(d, math.hypot(max(dx, 0.0), max(dy, 0.0)) + min(max(dx, dy), 0.0))
    for i in range(cyls.shape[0]):
        if cyls[i, 2] > 0:
            d = min(d, math.hypot(x - cyls[i, 0], y - cyls[i, 1]) - cyls[i, 2])
    return d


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


# ==================== Chạy cả đàn ====================

ARRIVE_DISTANCE = 0.10
ARRIVE_SPEED = 0.15
CLOSE = 0.04                      # mép xe cách vật cản dưới mức này là "sát"
TRAIN_RAYS = 100                  # 5 tia mỗi hướng, thay cho 500 tia của lidar thật
STEPS_PER_DECISION = round(policy.PERIOD / DT)

RUNNING, ARRIVED, CRASHED = 0, 1, 2


class Result(NamedTuple):
    """Mỗi mảng có dạng [cá thể, đề]."""
    fitness: np.ndarray
    success: np.ndarray
    collision: np.ndarray
    time: np.ndarray


# Biên dịch đúng hàm của policy.py; decide gọi observe nên phải trỏ sang bản đã biên dịch.
decide = njit(types.FunctionType(
    policy.decide.__code__, {**vars(policy), 'observe': njit(policy.observe)}, 'decide'))


@njit
def _episode(weights, bounds, boxes, cyls, start, goal, dyn, noise, body, sensor, poses):
    """Một robot chạy một đề. Ghi vị trí mỗi 0,1 s vào poses nếu poses không rỗng.

    Trả về (trạng thái, giờ kết thúc, d_cuối/d_đầu, tỉ lệ sát vật cản, độ giật).
    """
    lidar_x, hull_radius, range_min, range_max = sensor[0], sensor[1], sensor[2], sensor[3]
    decisions, rays = noise.shape
    state = np.zeros(6)
    state[:3] = start
    ranges = np.empty(rays)
    delay = int(dyn[5])
    old_vx = old_vy = jerk = 0.0
    close = steps = 0
    status = RUNNING
    first_distance = math.hypot(goal[0] - start[0], goal[1] - start[1])
    k = 0
    while True:
        if k < poses.shape[0]:
            poses[k] = state[:3]
        dx, dy = goal[0] - state[0], goal[1] - state[1]
        distance = math.hypot(dx, dy)
        if status == RUNNING and distance < ARRIVE_DISTANCE \
                and math.hypot(state[3], state[4]) < ARRIVE_SPEED:
            status = ARRIVED
        if status != RUNNING or k == decisions:
            break

        _scan(bounds, boxes, cyls, state[0], state[1], state[2], lidar_x, range_min, range_max,
              ranges)
        for i in range(rays):
            ranges[i] += noise[k, i]
        c, s = math.cos(state[2]), math.sin(state[2])
        vx, vy = decide(weights, ranges, -math.pi, 2 * math.pi / rays, lidar_x, hull_radius,
                        range_min, c * dx + s * dy, -s * dx + c * dy, state[3], state[4])
        jerk += math.hypot(vx - old_vx, vy - old_vy)
        for i in range(STEPS_PER_DECISION):
            late = i < delay      # lệnh mới chưa tới bánh
            _step(state, old_vx if late else vx, old_vy if late else vy, 0.0, dyn, body)
            gap = clearance_at(bounds, boxes, cyls, state[0], state[1]) - hull_radius
            steps += 1
            close += gap < CLOSE
            if gap < 0:
                status = CRASHED
                break
        old_vx, old_vy = vx, vy
        k += 1

    for i in range(k + 1, poses.shape[0]):
        poses[i] = state[:3]
    distance = math.hypot(goal[0] - state[0], goal[1] - state[1])
    return (status, steps * DT, distance / first_distance, close / max(steps, 1), jerk / max(k, 1))


@njit
def _score(status, time, remaining, close, jerk, seconds, reachable):
    if not reachable:
        return -1.0 if status == CRASHED else 0.0
    if status == ARRIVED:
        return 2 + (1 - time / seconds) - 0.3 * close - 0.2 * jerk
    if status == CRASHED:
        return -1 + 0.5 * (1 - min(remaining, 1.0))
    return 1 - min(remaining, 1.5) - 0.3 * close


@njit(parallel=True)
def _evaluate(pop, rooms, boxes, cyls, start, goal, dyn, reachable, noise, body, sensor, seconds,
              fitness, status, time):
    people, tasks = fitness.shape
    # Đi theo đề trước, cá thể sau, để việc nặng nhẹ chia đều cho các luồng.
    for job in prange(people * tasks):
        p, s = job % people, job // people
        end, t, remaining, close, jerk = _episode(
            pop[p], rooms[s], boxes[s], cyls[s], start[s], goal[s], dyn[s], noise[s], body, sensor,
            np.empty((0, 3)))
        status[p, s] = end
        time[p, s] = t
        fitness[p, s] = _score(end, t, remaining, close, jerk, seconds, reachable[s])


@njit(parallel=True)
def _trace(pop, bounds, boxes, cyls, start, goal, dyn, noise, body, sensor, poses, status):
    for p in prange(pop.shape[0]):
        status[p] = _episode(pop[p], bounds, boxes, cyls, start, goal, dyn, noise, body, sensor,
                             poses[p])[0]


def _lidar_noise(robot, seed, index, decisions):
    """Nhiễu chỉ phụ thuộc seed và số thứ tự đề: mọi cá thể gặp cùng một nhiễu."""
    rng = np.random.default_rng([seed, index])
    return robot.range_noise * rng.standard_normal((decisions, TRAIN_RAYS), dtype=np.float32)


def _sensor(robot):
    return np.array([robot.lidar_x, robot.hull_radius, robot.range_min, robot.range_max])


def evaluate(pop, scenarios, robot, seconds=20.0, seed=0):
    """Cho mọi cá thể chạy mọi đề. Robot đi xuyên qua nhau nên điểm không phụ thuộc cả đàn."""
    decisions = round(seconds / policy.PERIOD)
    shape = (len(pop), len(scenarios.goal))
    fitness, time, status = np.empty(shape), np.empty(shape), np.empty(shape, np.int64)
    noise = np.stack([_lidar_noise(robot, seed, i, decisions) for i in range(shape[1])])
    _evaluate(np.ascontiguousarray(pop, float), *scenarios, noise, body_constants(robot),
              _sensor(robot), seconds, fitness, status, time)
    return Result(fitness, status == ARRIVED, status == CRASHED, time)


def trace(pop, scenarios, index, robot, seconds=20.0, seed=0):
    """Vị trí từng 0,1 s của mọi cá thể trên một đề: (poses [cá thể, T + 1, 3], trạng thái)."""
    decisions = round(seconds / policy.PERIOD)
    poses, status = np.empty((len(pop), decisions + 1, 3)), np.empty(len(pop), np.int64)
    task = [column[index] for column in scenarios[:-1]]
    _trace(np.ascontiguousarray(pop, float), *task, _lidar_noise(robot, seed, index, decisions),
           body_constants(robot), _sensor(robot), poses, status)
    return poses, status
