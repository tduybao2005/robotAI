"""Mạng nơ ron của robot: đọc lidar, hướng tới B và vận tốc, trả về lệnh vận tốc.

observe() và decide() viết dạng vòng lặp để dùng chung một bản: node ROS gọi thẳng, còn sim.py bọc
bằng numba để train. File này chỉ cần math và numpy nên chạy được trên Pi 4.
"""
import math

import numpy as np

N_SECTORS = 20                    # mỗi hướng 18°, hướng 0 chỉ về B
DISTANCE = N_SECTORS              # vị trí của khoảng cách tới B trong đầu vào
N_INPUTS = N_SECTORS + 3
N_HIDDEN = 16
N_OUTPUTS = 2
N_PARAMS = N_HIDDEN * (N_INPUTS + 1) + N_OUTPUTS * (N_HIDDEN + 1)
HORIZON = 1.0                     # m, xa hơn thì coi như trống
MAX_SPEED = 0.5                   # m/s
PERIOD = 0.1                      # s, nhịp của lidar


def observe(ranges, angle_min, angle_step, lidar_x, hull_radius, range_min, goal_x, goal_y, vx, vy,
            out):
    """Điền 23 đầu vào của mạng vào `out`. Đích và vận tốc viết trong thân xe."""
    goal_angle = math.atan2(goal_y, goal_x)
    width = 2 * math.pi / N_SECTORS
    for k in range(N_SECTORS):
        out[k] = 0.0
    reach = HORIZON + hull_radius + abs(lidar_x)
    for i in range(len(ranges)):
        d = ranges[i]
        if d == -math.inf:
            d = range_min         # vật ở sát dưới tầm đo
        if not 0 < d < reach:     # inf, nan, 0: không thấy gì
            continue
        a = angle_min + i * angle_step
        # Lidar lệch tâm nên đổi ra điểm quanh tâm xe rồi mới chia hướng.
        x, y = lidar_x + d * math.cos(a), d * math.sin(a)
        free = max(math.hypot(x, y) - hull_radius, 0.0)
        if free < HORIZON:
            k = int(math.floor((math.atan2(y, x) - goal_angle) / width + 0.5)) % N_SECTORS
            out[k] = max(out[k], 1 - free / HORIZON)

    c, s = math.cos(goal_angle), math.sin(goal_angle)
    out[DISTANCE] = min(math.hypot(goal_x, goal_y), HORIZON)
    out[DISTANCE + 1] = (c * vx + s * vy) / MAX_SPEED
    out[DISTANCE + 2] = (-s * vx + c * vy) / MAX_SPEED


def decide(weights, ranges, angle_min, angle_step, lidar_x, hull_radius, range_min, goal_x, goal_y,
           vx, vy):
    """Lệnh vận tốc (vx, vy) trong thân xe, dài tối đa MAX_SPEED."""
    seen = np.empty(N_INPUTS)
    observe(ranges, angle_min, angle_step, lidar_x, hull_radius, range_min, goal_x, goal_y, vx, vy,
            seen)
    # Trọng số xếp theo từng nơ ron: các trọng số vào, rồi bias. 16 nơ ron ẩn trước, 2 nơ ron ra sau.
    along, across = 0.0, 0.0
    out = N_HIDDEN * (N_INPUTS + 1)
    for h in range(N_HIDDEN):
        row = h * (N_INPUTS + 1)
        total = weights[row + N_INPUTS]
        for i in range(N_INPUTS):
            total += weights[row + i] * seen[i]
        hidden = math.tanh(total)
        along += weights[out + h] * hidden
        across += weights[out + N_HIDDEN + 1 + h] * hidden
    along += weights[out + N_HIDDEN]
    across += weights[out + 2 * N_HIDDEN + 1]

    scale = MAX_SPEED / max(math.hypot(along, across), 1.0)
    goal_angle = math.atan2(goal_y, goal_x)
    c, s = math.cos(goal_angle), math.sin(goal_angle)
    return scale * (c * along - s * across), scale * (s * along + c * across)


def describe():
    return f"""\
Mạng truyền thẳng {N_INPUTS} -> {N_HIDDEN} (tanh) -> {N_OUTPUTS}, tổng {N_PARAMS} trọng số.
Tính một lần mỗi {PERIOD:g} s, đúng nhịp của lidar.

ĐẦU VÀO               Số lượng  Ý nghĩa
Khoảng trống quanh xe       {N_SECTORS:2d}  {N_SECTORS} hướng, mỗi hướng {360 / N_SECTORS:g}°, hướng số 0 luôn chỉ về B.
                                Vật cản gần nhất tính từ mép xe: 0 = trống từ {HORIZON:g} m, 1 = sát mép.
Khoảng cách tới B            1  min(khoảng cách, {HORIZON:g} m)
Vận tốc hiện tại             2  dọc theo hướng về B, và ngang so với hướng đó; chia {MAX_SPEED:g} m/s

ĐẦU RA                Số lượng  Ý nghĩa
Vận tốc mong muốn            {N_OUTPUTS}  dọc theo hướng về B, và ngang so với hướng đó;
                                độ dài vectơ tối đa {MAX_SPEED:g} m/s, xoay về thân xe rồi gửi /cmd_vel.

Mạng không điều khiển góc xoay (wz = 0), không biết tọa độ tuyệt đối hay bản đồ."""


def save(path, weights, meta):
    """Lưu một cá thể [418] hoặc cả đàn [n, 418]. meta: số và chuỗi."""
    with open(path, 'wb') as f:
        np.savez(f, weights=weights, **{f'meta_{k}': v for k, v in meta.items()})


def load(path):
    with np.load(path) as data:
        weights = data['weights']
        meta = {k[5:]: data[k].item() for k in data.files if k.startswith('meta_')}
    if weights.shape[-1:] != (N_PARAMS,):
        raise ValueError(f'{path}: mạng cần {N_PARAMS} trọng số, file có {weights.shape[-1]}')
    return weights, meta
