"""Phòng 2D và bộ đề A -> B cho mô phỏng nhẹ."""
import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from ament_index_python.packages import get_package_share_directory

from omni3_rl._numba import njit
from omni3_rl.policy import MIN_COMMAND
from omni3_rl.sim import DT, GAIN_RANGE, POSE_DELAY, clearance_at, nominal_dynamics

MAX_BOXES, MAX_CYLS = 8, 6
MIN_GAP = 0.45                    # khe hẹp nhất trong phòng ngẫu nhiên, xe rộng 0.25 m
ROOM_SIZE = (3.0, 6.0), (3.0, 5.0)
AREA_PER_OBSTACLE = 1.5           # m², phòng nhỏ thì ít vật cản hơn
UNREACHABLE_GOALS = 0.15          # phần đề có B trong vật cản hoặc ngoài tường khi train
HARDEST_AT = 0.4                  # train được chừng này thì đề khó hết mức

# Sai số giả định giữa mô phỏng và xe thật; mỗi đề rút một bộ.
MASS_SCALE = (0.8, 1.3)
FRICTION = (0.5, 0.9)
WHEEL_SPEED = (22.5, 29.3)        # 215–280 RPM
UNEVEN = 0.05                     # mỗi bánh nhanh chậm hơn mức chung tối đa chừng này
MAX_DELAY = 10                    # bước 10 ms, từ lúc ra lệnh tới lúc bánh nhận
DEAD_ZONE = (0.0, MIN_COMMAND)    # xung nhỏ hơn mức này thì bánh không quay


class Room(NamedTuple):
    bounds: np.ndarray            # [x_min, x_max, y_min, y_max], mặt trong tường
    boxes: np.ndarray             # [8, 4]: cx, cy, hx, hy; hx = 0 là hàng trống
    cyls: np.ndarray              # [6, 3]: cx, cy, r; r = 0 là hàng trống


class Scenarios(NamedTuple):
    rooms: np.ndarray             # [n, 4]
    boxes: np.ndarray             # [n, 8, 4]
    cyls: np.ndarray              # [n, 6, 3]
    start: np.ndarray             # [n, 3]: x, y, yaw
    goal: np.ndarray              # [n, 2]
    dyn: np.ndarray               # [n, 10]: xem sim.nominal_dynamics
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


def clearance(room, x, y):
    """Khoảng cách từ điểm tới vật cản hoặc tường gần nhất; âm nếu nằm trong vật cản."""
    return clearance_at(room.bounds, room.boxes, room.cyls, float(x), float(y))


@njit
def _line_clearance(bounds, boxes, cyls, ax, ay, bx, by):
    steps = max(math.ceil(math.hypot(bx - ax, by - ay) / 0.01), 1)
    least = math.inf
    for i in range(steps + 1):
        t = i / steps
        least = min(least, clearance_at(bounds, boxes, cyls, ax + t * (bx - ax), ay + t * (by - ay)))
    return least


def line_clearance(room, a, b):
    """clearance() nhỏ nhất trên đoạn thẳng A -> B. Dưới hull_radius là đường bị chắn."""
    return _line_clearance(room.bounds, room.boxes, room.cyls, *map(float, (*a, *b)))


# ==================== Phòng ngẫu nhiên và bộ đề ====================

def _empty_room(rng):
    w, h = (rng.uniform(*size) for size in ROOM_SIZE)
    return make_room((-w / 2, w / 2, -h / 2, h / 2), [], [])


def random_room(rng, obstacles=(4, 12)):
    """Phòng có từ obstacles[0] tới obstacles[1] vật cản, cách nhau và cách tường ít nhất MIN_GAP."""
    while True:
        bounds = _empty_room(rng).bounds
        most = min(obstacles[1], int((bounds[1] - bounds[0]) * (bounds[3] - bounds[2])
                                     / AREA_PER_OBSTACLE))
        wanted = rng.integers(min(obstacles[0], most), most + 1)
        things = np.empty((0, 5))                      # x, y, nửa dài, nửa rộng, bán kính
        for _ in range(wanted):
            boxes = np.count_nonzero(things[:, 2])
            box = boxes < MAX_BOXES and (len(things) - boxes == MAX_CYLS or rng.random() < 0.6)
            size = np.array([*rng.uniform(0.1, 0.3, 2), 0.0] if box
                            else [0.0, 0.0, rng.uniform(0.05, 0.25)])
            margin = size[:2] + size[2] + MIN_GAP
            at = rng.uniform(bounds[[0, 2]] + margin, bounds[[1, 3]] - margin, (200, 2))
            apart = np.abs(at[:, None] - things[:, :2]) - size[:2] - things[:, 2:4]
            gap = np.hypot(*np.maximum(apart, 0).T).T - size[2] - things[:, 4]
            free = np.flatnonzero((gap >= MIN_GAP).all(axis=1))
            if len(free):                              # hết chỗ thì phòng này ít vật hơn một chút
                things = np.vstack([things, [*at[free[0]], *size]])
        if len(things) >= min(obstacles[0], most):
            return make_room(bounds, [t[:4] for t in things if t[2] > 0],
                             [t[[0, 1, 4]] for t in things if t[4] > 0])


def _point_in(rng, bounds):
    return rng.uniform(bounds[0], bounds[1]), rng.uniform(bounds[2], bounds[3])


def _free_point(rng, room, min_clearance, away_from=None, min_distance=0.0):
    for _ in range(1000):
        p = _point_in(rng, room.bounds)
        if clearance(room, *p) >= min_clearance and (
                away_from is None or math.dist(p, away_from) >= min_distance):
            return p


def _blocked_point(rng, room, away_from, min_distance):
    """Nửa số lần là điểm trong vật cản, nửa còn lại là sau tường tối đa 0,3 m."""
    things = [(x - hx, x + hx, y - hy, y + hy) for x, y, hx, hy in room.boxes if hx > 0]
    things += [(x - r, x + r, y - r, y + r) for x, y, r in room.cyls if r > 0]
    x0, x1, y0, y1 = room.bounds
    outside = (x0 - 0.3, x1 + 0.3, y0 - 0.3, y1 + 0.3)
    inside = things and rng.random() < 0.5
    for _ in range(1000):
        p = _point_in(rng, things[rng.integers(len(things))] if inside else outside)
        behind_wall = not (x0 < p[0] < x1 and y0 < p[1] < y1)
        if behind_wall != bool(inside) and clearance(room, *p) <= 0 \
                and math.dist(p, away_from) >= min_distance:
            return p


def _random_dynamics(rng, robot):
    scale = rng.uniform(*MASS_SCALE)
    wheels = rng.uniform(*WHEEL_SPEED) * rng.uniform(1 - UNEVEN, 1 + UNEVEN, 3)
    slowest, fastest = (round(d / DT) for d in POSE_DELAY)
    return (robot.mass * scale, robot.izz * scale, rng.uniform(*FRICTION), *wheels,
            rng.uniform(*GAIN_RANGE), rng.integers(0, MAX_DELAY + 1),
            rng.integers(slowest, fastest + 1), rng.uniform(*DEAD_ZONE))


UNREACHABLE, DETOUR, EMPTY, CLEAR = range(4)


def _start_and_goal(rng, room, kind, min_clearance, min_distance, hull_radius):
    """(A, B) đúng loại đề, hoặc None nếu thử mãi không ra."""
    for _ in range(100):
        a = _free_point(rng, room, min_clearance)
        b = a and (_blocked_point(rng, room, a, min_distance) if kind == UNREACHABLE
                   else _free_point(rng, room, min_clearance, a, min_distance))
        if not b:
            return None
        if kind in (UNREACHABLE, EMPTY) or \
                (line_clearance(room, a, b) < hull_radius) == (kind == DETOUR):
            return a, b


def sample(rng, n, robot, room=None, min_clearance=0.20, min_distance=0.5, randomize=True,
           blocked_goals=0.0, gazebo_share=0.3, detours=0.7, empty=0.1, obstacles=(4, 12)):
    """n đề A -> B, trộn lẫn các loại theo đúng tỉ lệ.

    blocked_goals: phần đề có B trong vật cản hoặc ngoài tường (reachable = False). Trong các đề còn lại,
    detours là phần có vật cản chắn đường thẳng A -> B, empty là phần phòng trống.
    room=None: phần gazebo_share là phòng Gazebo, còn lại là phòng ngẫu nhiên có số vật cản trong
    khoảng obstacles. Chỉ định room thì bỏ qua empty, gazebo_share và obstacles.
    """
    unreachable = round(n * blocked_goals)
    reachable = n - unreachable
    if room and not (room.boxes[:, 2].any() or room.cyls[:, 2].any()):
        detours = 0                                    # không có gì để chắn
    blocked = math.ceil(reachable * detours - 1e-9)
    bare = 0 if room else min(round(reachable * empty), reachable - blocked)
    kinds = np.repeat([UNREACHABLE, DETOUR, EMPTY, CLEAR],
                      [unreachable, blocked, bare, reachable - blocked - bare])
    rng.shuffle(kinds)

    def some_room(kind):
        if room:
            return room
        if kind == EMPTY:
            return _empty_room(rng)
        if rng.random() < gazebo_share:
            return gazebo_room()
        return random_room(rng, obstacles if kind == UNREACHABLE else (max(obstacles[0], 1), obstacles[1]))

    rows = []
    for kind in kinds:
        for _ in range(100):
            r = some_room(kind)
            pair = _start_and_goal(rng, r, kind, min_clearance, min_distance, robot.hull_radius)
            if pair:
                break
        else:
            raise ValueError('Phòng không có chỗ đặt A và B')
        a, b = pair
        dyn = _random_dynamics(rng, robot) if randomize else nominal_dynamics(robot)
        rows.append((*r, (*a, rng.uniform(-math.pi, math.pi)), b, dyn, kind != UNREACHABLE))
    return Scenarios(*(np.array(column) for column in zip(*rows)))


def difficulty(progress):
    """Đề khó dần: ít vật cản lúc đầu, khó hết mức khi train được HARDEST_AT."""
    t = min(progress / HARDEST_AT, 1.0)
    return {'obstacles': (round(4 * t), round(4 + 8 * t)), 'detours': 0.3 + 0.4 * t}


def training_set(rng, n, robot, progress):
    """Bộ đề của một thế hệ; progress là phần đã train xong, 0 tới 1."""
    return sample(rng, n, robot, blocked_goals=UNREACHABLE_GOALS, **difficulty(progress))
