"""Mô phỏng 2D nhẹ, khớp với Gazebo (test_parity.launch.py), chạy song song bằng numba."""
import math
import types
from typing import NamedTuple

import numpy as np

from omni3_rl import policy
from omni3_rl._numba import njit, parallel_chunksize, prange

DT = 0.01                         # bước vật lý, bằng nhịp bộ điều khiển trong Gazebo
GRAVITY = 9.81
WHEELS = tuple((math.sin(a), math.cos(a)) for a in policy.WHEEL_ANGLES)

# Giá trị khớp với Gazebo; bộ đề ngẫu nhiên hóa quanh chúng.
NOMINAL_FRICTION = 0.8
NOMINAL_GAIN = 0.02               # N·m trên mỗi rad/s sai lệch tốc độ bánh
NOMINAL_DELAY = 1                 # bước
NOMINAL_DEAD_ZONE = 0.1           # như tham số dead_zone của wheel_gateway
GAIN_RANGE = (0.005, 0.02)

# Tọa độ từ lidar, đo 4 lần bằng test_localization.launch.py. Ở hai mức giới hạn này sai số p95 là
# 3,0 cm và 2,5°, trễ 0,02-0,03 s sau mỗi vòng quét.
SPEED_LIMIT = 0.5                 # m/s
TURN_LIMIT = 2.36                 # rad/s
POSE_DELAY = (0.1, 0.3)           # s; chờ vòng quét kế tiếp đã mất 0,1 s, xe thật còn thêm Wi-Fi
POSE_NOISE = (0.015, 0.022)       # m, rad: một nửa sai số p95; giữ nguyên suốt một lượt
POSE_JITTER = 0.05                # phần của POSE_NOISE rung từng nhịp; xe đứng yên trong Gazebo rung 0,8 mm, 0,06°


def nominal_dynamics(robot):
    """10 số: khối lượng, izz, ma sát, tốc độ tối đa bánh 1/2/3, gain, trễ lệnh, trễ tọa độ (bước
    10 ms), xung nhỏ bánh không quay."""
    return (robot.mass, robot.izz, NOMINAL_FRICTION, *[robot.max_wheel_speed] * 3, NOMINAL_GAIN,
            NOMINAL_DELAY, round(POSE_DELAY[0] / DT), NOMINAL_DEAD_ZONE)


def body_constants(robot):
    return np.array([robot.wheel_center_radius, robot.wheel_radius, robot.max_torque])


@njit
def _step(state, u, dyn, body):
    """Một bước 10 ms. state: x, y, yaw, rồi vx, vy, wz trong thân xe. u: lệnh 3 bánh."""
    mass, izz, friction, gain, dead_zone = dyn[0], dyn[1], dyn[2], dyn[6], dyn[9]
    center, radius, max_torque = body[0], body[1], body[2]
    vx, vy, wz = state[3], state[4], state[5]
    grip = friction * mass * GRAVITY / 3
    fx = fy = torque = 0.0
    for i in range(3):
        s, c = WHEELS[i]
        target = 0.0 if abs(u[i]) < dead_zone else u[i] * dyn[3 + i]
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
def _drive(u, steps, settle_steps, dyn, body):
    state, stop = np.zeros(6), np.zeros(3)
    delay = int(dyn[7])
    for i in range(steps + settle_steps):
        _step(state, u if delay <= i < steps + delay else stop, dyn, body)
    return state


def drive(robot, u, seconds, settle=0.7, dyn=None):
    """Chạy lệnh 3 bánh trong `seconds` rồi dừng; trả về (dx, dy, dyaw) trong thân xe lúc đầu."""
    state = _drive(np.array(u, float), round(seconds / DT), round(settle / DT),
                   np.array(dyn or nominal_dynamics(robot), float), body_constants(robot))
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

CLOSE = 0.04                      # mép xe cách vật cản dưới mức này là "sát"
TRAIN_RAYS = 90                   # 5 tia mỗi hướng, thay cho 500 tia của lidar thật
STEPS_PER_DECISION = round(policy.PERIOD / DT)
HISTORY = 64                      # bước, dài hơn độ trễ tọa độ lớn nhất
MAX_TURN = 2 * math.pi            # lúc train, xe xoay tổng cộng quá một vòng là hỏng lượt

RUNNING, ARRIVED, CRASHED, GAVE_UP = 0, 1, 2, 3


class Result(NamedTuple):
    """Mỗi mảng có dạng [cá thể, đề]."""
    fitness: np.ndarray
    success: np.ndarray
    collision: np.ndarray
    time: np.ndarray
    turned: np.ndarray            # rad, tổng góc xe tự xoay cả lượt
    fast: np.ndarray              # phần thời gian vượt SPEED_LIMIT hoặc TURN_LIMIT
    spinning: np.ndarray          # phần thời gian vượt riêng TURN_LIMIT


# Biên dịch đúng hàm của policy.py; decide gọi observe nên phải trỏ sang bản đã biên dịch.
decide = njit(types.FunctionType(
    policy.decide.__code__, {**vars(policy), 'observe': njit(policy.observe)}, 'decide'))
arrived = njit(policy.arrived)


@njit
def _episode(weights, bounds, boxes, cyls, start, goal, dyn, noise, pose_noise, body, sensor,
             max_turn, poses):
    """Một robot chạy một đề. Ghi vị trí thật mỗi 0,1 s vào poses nếu poses không rỗng.

    Mạng nhận /scan hiện tại nhưng tọa độ cũ và có sai số; va chạm tính theo vị trí thật.
    Trả về (trạng thái, giờ kết thúc, d_cuối/d_đầu, tỉ lệ sát vật cản, độ giật, góc đã xoay,
    tỉ lệ quá nhanh, tỉ lệ xoay quá nhanh).
    """
    lidar_x, hull_radius, range_min, range_max = sensor[0], sensor[1], sensor[2], sensor[3]
    decisions, rays = noise.shape
    state = np.zeros(6)
    state[:3] = start
    ranges = np.empty(rays)
    command_delay, pose_delay = int(dyn[7]), int(dyn[8])
    past = np.empty((HISTORY, 3))
    past[0] = state[:3]
    track = np.empty((4, 2))
    old, new = np.zeros(3), np.zeros(3)
    jerk = turned = 0.0
    close = fast = spinning = steps = 0
    status = RUNNING
    first_distance = math.hypot(goal[0] - start[0], goal[1] - start[1])
    best_distance, best_at = math.inf, 0
    k = 0
    while True:
        if k < poses.shape[0]:
            poses[k] = state[:3]

        seen = past[max(steps - pose_delay, 0) % HISTORY]
        j = min(k, decisions - 1)
        x, y = seen[0] + pose_noise[j, 0], seen[1] + pose_noise[j, 1]
        yaw = seen[2] + pose_noise[j, 2]
        if k == 0:
            track[:, 0], track[:, 1] = x, y
        else:
            track[:3] = track[1:].copy()
            track[3, 0], track[3, 1] = x, y
        dx, dy = goal[0] - x, goal[1] - y
        distance = math.hypot(dx, dy)
        if distance < best_distance - policy.STUCK_DISTANCE:
            best_distance, best_at = distance, k
        if status == RUNNING and arrived(track, goal[0], goal[1]):
            status = ARRIVED
        elif status == RUNNING and (turned > max_turn or
                                    (k - best_at) * policy.PERIOD >= policy.STUCK_TIME):
            status = GAVE_UP
        if status != RUNNING or k == decisions:
            break

        _scan(bounds, boxes, cyls, state[0], state[1], state[2], lidar_x, range_min, range_max,
              ranges)
        for i in range(rays):
            ranges[i] += noise[k, i]
        c, s = math.cos(yaw), math.sin(yaw)
        new[0], new[1], new[2] = decide(
            weights, ranges, -math.pi, 2 * math.pi / rays, lidar_x, hull_radius, range_min,
            c * dx + s * dy, -s * dx + c * dy, old)
        jerk += (abs(new[0] - old[0]) + abs(new[1] - old[1]) + abs(new[2] - old[2])) / 3
        for i in range(STEPS_PER_DECISION):
            _step(state, old if i < command_delay else new, dyn, body)  # lệnh mới có thể chưa tới bánh
            steps += 1
            past[steps % HISTORY] = state[:3]
            turned += abs(state[5]) * DT
            spins = abs(state[5]) > TURN_LIMIT
            spinning += spins
            fast += spins or math.hypot(state[3], state[4]) > SPEED_LIMIT
            gap = clearance_at(bounds, boxes, cyls, state[0], state[1]) - hull_radius
            close += gap < CLOSE
            if gap < 0:
                status = CRASHED
                break
        old[:] = new
        k += 1

    for i in range(k + 1, poses.shape[0]):
        poses[i] = state[:3]
    distance = math.hypot(goal[0] - state[0], goal[1] - state[1])
    n = max(steps, 1)
    return (status, steps * DT, distance / first_distance, close / n, jerk / max(k, 1), turned,
            fast / n, spinning / n)


@njit
def penalty(close, jerk, turned, fast):
    """Góc xoay trừ đều 0,6 mỗi vòng, không có trần: có trần thì GA thấy xoay 1 vòng hay 5 vòng như
    nhau và học kiểu vừa đi vừa xoay. Các khoản khác cộng lại luôn dưới 0,4, để lượt tới được B (xoay
    dưới MAX_TURN) vẫn hơn mọi lượt không tới."""
    others = 0.3 * close + 0.2 * jerk + 0.5 * fast
    return 0.4 * others / (0.4 + others) + 0.3 * turned / math.pi


@njit
def score(status, time, remaining, lost, seconds, reachable):
    """Điểm một lượt; lost là penalty(). Không tới được B thì chỉ cần đừng va chạm."""
    if not reachable:
        return -1.0 if status == CRASHED else 0.0
    if status == ARRIVED:
        return 2 + (1 - time / seconds) - lost
    if status == CRASHED:
        return -1 + 0.5 * (1 - min(remaining, 1.0))
    return 1 - min(remaining, 1.5) - lost


@njit(parallel=True)
def _evaluate(pop, rooms, boxes, cyls, start, goal, dyn, reachable, noise, pose_noise, body, sensor,
              seconds, max_turn, out, status):
    people, tasks = status.shape
    # Đi theo đề trước, cá thể sau, để việc nặng nhẹ chia đều cho các luồng.
    for job in prange(people * tasks):
        p, s = job % people, job // people
        end, t, remaining, close, jerk, turned, fast, spinning = _episode(
            pop[p], rooms[s], boxes[s], cyls[s], start[s], goal[s], dyn[s], noise[s], pose_noise[s],
            body, sensor, max_turn, np.empty((0, 3)))
        status[p, s] = end
        lost = penalty(close, jerk, turned, fast)
        out[0, p, s] = score(end, t, remaining, lost, seconds, reachable[s])
        out[1, p, s], out[2, p, s], out[3, p, s], out[4, p, s] = t, turned, fast, spinning


@njit(parallel=True)
def _trace(pop, bounds, boxes, cyls, start, goal, dyn, noise, pose_noise, body, sensor, max_turn,
           poses, status):
    for p in prange(pop.shape[0]):
        status[p] = _episode(pop[p], bounds, boxes, cyls, start, goal, dyn, noise, pose_noise, body,
                             sensor, max_turn, poses[p])[0]


def _noise(robot, seed, index, decisions):
    """(nhiễu lidar, sai số tọa độ). Chỉ phụ thuộc seed và số thứ tự đề: mọi cá thể gặp như nhau."""
    rng = np.random.default_rng([seed, index])
    rays = robot.range_noise * rng.standard_normal((decisions, TRAIN_RAYS), dtype=np.float32)
    metres, radians = POSE_NOISE
    offset = rng.standard_normal(3) + POSE_JITTER * rng.standard_normal((decisions, 3))
    return rays, offset * [metres, metres, radians]


def _sensor(robot):
    return np.array([robot.lidar_x, robot.hull_radius, robot.range_min, robot.range_max])


def evaluate(pop, scenarios, robot, seconds=20.0, seed=0, max_turn=math.inf):
    """Cho mọi cá thể chạy mọi đề. Robot đi xuyên qua nhau nên điểm không phụ thuộc cả đàn.

    max_turn: xoay tổng cộng quá mức này (rad) thì dừng lượt, coi như bỏ cuộc. Xe thật không có luật
    này nên chỉ dùng lúc train.
    """
    decisions = round(seconds / policy.PERIOD)
    shape = (len(pop), len(scenarios.goal))
    out, status = np.empty((5, *shape)), np.empty(shape, np.int64)
    noise, pose_noise = (np.stack(a) for a in zip(
        *(_noise(robot, seed, i, decisions) for i in range(shape[1]))))
    # Chia việc từng khúc nhỏ, luồng nào rảnh thì lấy: CPU có nhân nhanh nhân chậm, chia đều thì nhân
    # nhanh ngồi chờ.
    with parallel_chunksize(8):
        _evaluate(np.ascontiguousarray(pop, float), *scenarios, noise, pose_noise,
                  body_constants(robot), _sensor(robot), seconds, float(max_turn), out, status)
    fitness, time, turned, fast, spinning = out
    return Result(fitness, status == ARRIVED, status == CRASHED, time, turned, fast, spinning)


def trace(pop, scenarios, index, robot, seconds=20.0, seed=0, max_turn=math.inf):
    """Vị trí từng 0,1 s của mọi cá thể trên một đề: (poses [cá thể, T + 1, 3], trạng thái)."""
    decisions = round(seconds / policy.PERIOD)
    poses, status = np.empty((len(pop), decisions + 1, 3)), np.empty(len(pop), np.int64)
    task = [column[index] for column in scenarios[:-1]]
    _trace(np.ascontiguousarray(pop, float), *task, *_noise(robot, seed, index, decisions),
           body_constants(robot), _sensor(robot), float(max_turn), poses, status)
    return poses, status
