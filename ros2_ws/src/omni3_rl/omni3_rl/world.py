"""Phòng 2D và bộ đề A -> B cho mô phỏng nhẹ."""
import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from ament_index_python.packages import get_package_share_directory

from omni3_rl._numba import njit
from omni3_rl.sim import GAIN_RANGE, nominal_dynamics

MAX_BOXES, MAX_CYLS = 6, 4
MIN_GAP = 0.45                    # khe hẹp nhất trong phòng ngẫu nhiên, xe rộng 0.25 m
GAZEBO_SHARE = 0.3                # phần đề dùng phòng Gazebo khi không chỉ định phòng

# Sai số giả định giữa mô phỏng và xe thật; mỗi đề rút một bộ.
MASS_SCALE = (0.8, 1.3)
FRICTION = (0.5, 0.9)
WHEEL_SPEED = (22.5, 29.3)        # 215–280 RPM
MAX_DELAY = 10                    # bước 10 ms


class Room(NamedTuple):
    bounds: np.ndarray            # [x_min, x_max, y_min, y_max], mặt trong tường
    boxes: np.ndarray             # [6, 4]: cx, cy, hx, hy; hx = 0 là hàng trống
    cyls: np.ndarray              # [4, 3]: cx, cy, r; r = 0 là hàng trống


class Scenarios(NamedTuple):
    rooms: np.ndarray             # [n, 4]
    boxes: np.ndarray             # [n, 6, 4]
    cyls: np.ndarray              # [n, 4, 3]
    start: np.ndarray             # [n, 3]: x, y, yaw
    goal: np.ndarray              # [n, 2]
    dyn: np.ndarray               # [n, 6]: khối lượng, izz, ma sát, tốc độ bánh, gain, trễ
    reachable: np.ndarray         # [n]


def make_room(bounds, boxes, cyls):
    if len(boxes) > MAX_BOXES or len(cyls) > MAX_CYLS:
        raise ValueError(f'Phòng có {len(boxes)} hộp và {len(cyls)} trụ; '
                         f'tối đa {MAX_BOXES} hộp và {MAX_CYLS} trụ')
    room = Room(np.array(bounds, float), np.zeros((MAX_BOXES, 4)), np.zeros((MAX_CYLS, 3)))
    for i, b in enumerate(boxes):
        room.boxes[i] = b
    for i, c in enumerate(cyls):
        room.cyls[i] = c
    return room


# ==================== Phòng Gazebo ====================

def load_sdf_room(path):
    """Đọc phòng từ file SDF: model tên wall_* là tường, model tĩnh khác là vật cản."""
    walls, boxes, cyls = [], [], []
    for model in ET.parse(path).getroot().iter('model'):
        name = model.get('name')
        geometry = model.find('link/collision/geometry')
        if geometry is None or geometry.find('plane') is not None:
            continue
        for inner in ('link/pose', 'link/collision/pose'):
            if any(float(v) for v in (model.findtext(inner) or '').split()):
                raise ValueError(f'{name}: chỉ hỗ trợ <pose> đặt ở <model>')
        pose = [float(v) for v in (model.findtext('pose') or '0 0 0 0 0 0').split()]
        if any(pose[3:]):
            raise ValueError(f'{name}: vật cản bị xoay, mô phỏng nhẹ chỉ hỗ trợ góc 0')
        x, y = pose[:2]
        if geometry.find('box') is not None:
            sx, sy, _ = (float(v) for v in geometry.findtext('box/size').split())
            (walls if name.startswith('wall') else boxes).append((x, y, sx / 2, sy / 2))
        elif geometry.find('cylinder') is not None:
            cyls.append((x, y, float(geometry.findtext('cylinder/radius'))))
        else:
            raise ValueError(f'{name}: chỉ hỗ trợ hộp và trụ')

    # Tường mỏng theo x chặn hai đầu x, mỏng theo y chặn hai đầu y.
    across_x = sorted(w for w in walls if w[2] < w[3])
    across_y = sorted((w for w in walls if w[2] >= w[3]), key=lambda w: w[1])
    if len(across_x) != 2 or len(across_y) != 2:
        raise ValueError(f'{path}: cần đúng 4 tường tên wall_*, thấy {len(walls)}')
    bounds = [across_x[0][0] + across_x[0][2], across_x[1][0] - across_x[1][2],
              across_y[0][1] + across_y[0][3], across_y[1][1] - across_y[1][3]]
    return make_room(bounds, boxes, cyls)


@lru_cache
def gazebo_room():
    return load_sdf_room(Path(get_package_share_directory('omni3_sim'), 'worlds', 'room.sdf'))


# ==================== Hình học ====================

@njit
def _clearance(bounds, boxes, cyls, x, y):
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


def clearance(room, x, y):
    """Khoảng cách từ điểm tới vật cản hoặc tường gần nhất; âm nếu nằm trong vật cản."""
    return _clearance(room.bounds, room.boxes, room.cyls, float(x), float(y))


# ==================== Phòng ngẫu nhiên và bộ đề ====================

def random_room(rng):
    w, h = rng.uniform(3, 6), rng.uniform(3, 5)
    bounds = (-w / 2, w / 2, -h / 2, h / 2)
    boxes, cyls = [], []

    def place(hx, hy, gap):
        """Tìm chỗ cách tường và mọi vật cản ít nhất MIN_GAP; None nếu phòng quá chật."""
        for _ in range(200):
            x = rng.uniform(bounds[0] + hx + MIN_GAP, bounds[1] - hx - MIN_GAP)
            y = rng.uniform(bounds[2] + hy + MIN_GAP, bounds[3] - hy - MIN_GAP)
            if gap(x, y) >= MIN_GAP:
                return x, y

    for _ in range(rng.integers(0, 5)):
        hx, hy = rng.uniform(0.1, 0.3, 2)
        at = place(hx, hy, lambda x, y: min(
            (math.hypot(max(abs(x - b[0]) - hx - b[2], 0), max(abs(y - b[1]) - hy - b[3], 0))
             for b in boxes), default=math.inf))
        if at:
            boxes.append((*at, hx, hy))
    for _ in range(rng.integers(0, 4)):
        r = rng.uniform(0.05, 0.25)
        room = make_room(bounds, boxes, cyls)
        at = place(r, r, lambda x, y: clearance(room, x, y) - r)
        if at:
            cyls.append((*at, r))
    return make_room(bounds, boxes, cyls)


def _point_in(rng, bounds):
    return rng.uniform(bounds[0], bounds[1]), rng.uniform(bounds[2], bounds[3])


def _free_point(rng, room, min_clearance, away_from=None, min_distance=0.0):
    for _ in range(1000):
        p = _point_in(rng, room.bounds)
        if clearance(room, *p) >= min_clearance and (
                away_from is None or math.dist(p, away_from) >= min_distance):
            return p


def _blocked_point(rng, room, away_from, min_distance):
    """Điểm trong vật cản, hoặc sau tường tối đa 0,3 m."""
    things = [(x - hx, x + hx, y - hy, y + hy) for x, y, hx, hy in room.boxes if hx > 0]
    things += [(x - r, x + r, y - r, y + r) for x, y, r in room.cyls if r > 0]
    x0, x1, y0, y1 = room.bounds
    outside = (x0 - 0.3, x1 + 0.3, y0 - 0.3, y1 + 0.3)
    for _ in range(1000):
        area = things[rng.integers(len(things))] if things and rng.random() < 0.7 else outside
        p = _point_in(rng, area)
        if clearance(room, *p) <= 0 and math.dist(p, away_from) >= min_distance:
            return p


def _random_dynamics(rng, robot):
    scale = rng.uniform(*MASS_SCALE)
    return (robot.mass * scale, robot.izz * scale, rng.uniform(*FRICTION),
            rng.uniform(*WHEEL_SPEED), rng.uniform(*GAIN_RANGE), rng.integers(0, MAX_DELAY + 1))


def sample(rng, n, robot, room=None, min_clearance=0.20, min_distance=0.5, randomize=True,
           blocked_goals=0.0):
    """n đề A -> B. room=None: 30% phòng Gazebo, 70% phòng ngẫu nhiên.

    blocked_goals là tỉ lệ đề có B trong vật cản hoặc ngoài tường (reachable = False).
    """
    rows = []
    while len(rows) < n:
        r = room or (gazebo_room() if rng.random() < GAZEBO_SHARE else random_room(rng))
        blocked = rng.random() < blocked_goals
        a = _free_point(rng, r, min_clearance)
        b = a and (_blocked_point(rng, r, a, min_distance) if blocked
                   else _free_point(rng, r, min_clearance, a, min_distance))
        if not b:
            if room:
                raise ValueError('Phòng không có chỗ đặt A và B')
            continue
        dyn = _random_dynamics(rng, robot) if randomize else nominal_dynamics(robot)
        rows.append((*r, (*a, rng.uniform(-math.pi, math.pi)), b, dyn, not blocked))
    return Scenarios(*(np.array(column) for column in zip(*rows)))
