"""Mạng nơ ron của robot: nhìn vật cản và phía của B, trả thẳng tốc độ 3 bánh.

Không có động học: mạng tự học quay bánh nào thì xe đi đâu. observe() và decide() viết dạng vòng lặp để
dùng chung một bản: node ROS gọi thẳng, còn sim.py bọc bằng numba để train.
"""
import math

import numpy as np

# Hướng của bánh 1, 2, 3 nhìn từ tâm xe (lidar ở góc 0): theo chiều kim đồng hồ nhìn từ trên.
WHEEL_ANGLES = (math.pi / 3, -math.pi / 3, math.pi)

N_SECTORS = 18                    # mỗi hướng 20°, hướng 0 ở giữa bánh 1, đếm theo chiều kim đồng hồ
DISTANCE = N_SECTORS              # vị trí của từng nhóm trong đầu vào
GOAL_SIDE = DISTANCE + 1
LAST = GOAL_SIDE + 3
N_INPUTS = LAST + 3
N_HIDDEN = 24
N_OUTPUTS = 3
N_PARAMS = N_HIDDEN * (N_INPUTS + 1) + N_OUTPUTS * (N_HIDDEN + 1)
HORIZON = 1.0                     # m, xa hơn thì coi như trống
PERIOD = 0.1                      # s, nhịp của lidar
MIN_COMMAND = 0.15                # chắc chắn làm bánh quay: xung nhỏ nhất ở mức xấu nhất lúc train

ARRIVE_DISTANCE = 0.10            # m
ARRIVE_SPEED = 0.15               # m/s
STUCK_DISTANCE = 0.05             # m: STUCK_TIME giây mà không tới gần thêm chừng này thì bỏ cuộc
STUCK_TIME = 10.0                 # s


def observe(ranges, angle_min, angle_step, lidar_x, hull_radius, range_min, goal_x, goal_y, last,
            out):
    """Điền 25 đầu vào của mạng vào `out`. goal_x, goal_y là B nhìn từ xe; last là 3 lệnh vừa gửi."""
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
            k = int(math.floor((WHEEL_ANGLES[0] - math.atan2(y, x)) / width + 0.5)) % N_SECTORS
            out[k] = max(out[k], (1 - free / HORIZON) ** 3)  # dốc khi ở gần, để biết lúc nào phải phanh

    out[DISTANCE] = min(math.hypot(goal_x, goal_y), HORIZON)
    goal_angle = math.atan2(goal_y, goal_x)
    for i in range(3):
        out[GOAL_SIDE + i] = math.cos(goal_angle - WHEEL_ANGLES[i])
        out[LAST + i] = last[i]


def decide(weights, ranges, angle_min, angle_step, lidar_x, hull_radius, range_min, goal_x, goal_y,
           last):
    """Lệnh 3 bánh (u1, u2, u3), mỗi số từ -1 tới 1. Luôn có bánh nhận từ MIN_COMMAND trở lên."""
    seen = np.empty(N_INPUTS)
    observe(ranges, angle_min, angle_step, lidar_x, hull_radius, range_min, goal_x, goal_y, last,
            seen)
    # Trọng số xếp theo từng nơ ron: các trọng số vào, rồi bias. Nơ ron ẩn trước, 3 nơ ron ra sau.
    hidden = np.empty(N_HIDDEN)
    for h in range(N_HIDDEN):
        row = h * (N_INPUTS + 1)
        total = weights[row + N_INPUTS]
        for i in range(N_INPUTS):
            total += weights[row + i] * seen[i]
        hidden[h] = math.tanh(total)
    u = np.empty(N_OUTPUTS)
    for o in range(N_OUTPUTS):
        row = N_HIDDEN * (N_INPUTS + 1) + o * (N_HIDDEN + 1)
        total = weights[row + N_HIDDEN]
        for h in range(N_HIDDEN):
            total += weights[row + h] * hidden[h]
        u[o] = math.tanh(total)
    # Cả ba đều nhỏ thì không bánh nào quay: xe đứng yên, đầu vào không đổi, mạng ra mãi lệnh đó.
    top = max(abs(u[0]), abs(u[1]), abs(u[2]))
    if 0 < top < MIN_COMMAND:
        for o in range(N_OUTPUTS):
            u[o] *= MIN_COMMAND / top
    return u[0], u[1], u[2]


def arrived(track, goal_x, goal_y):
    """track[4, 2]: 4 tọa độ đo gần nhất, cách nhau PERIOD, cái cuối mới nhất. Cùng hệ với B."""
    near = math.hypot(track[3, 0] - goal_x, track[3, 1] - goal_y) < ARRIVE_DISTANCE
    moved = math.hypot(track[3, 0] - track[0, 0], track[3, 1] - track[0, 1])
    return bool(near and moved < ARRIVE_SPEED * 3 * PERIOD)


def describe():
    return f"""\
Mạng truyền thẳng {N_INPUTS} -> {N_HIDDEN} (tanh) -> {N_OUTPUTS} (tanh), tổng {N_PARAMS} trọng số.
Tính một lần mỗi {PERIOD:g} s, đúng nhịp của lidar.

ĐẦU VÀO                 Số lượng  Ý nghĩa
Vật cản quanh xe              {N_SECTORS}  {N_SECTORS} hướng, mỗi hướng {360 / N_SECTORS:g}°. Hướng 0 ở giữa bánh 1, đếm theo chiều
                                  kim đồng hồ: bánh 2 là hướng 6, bánh 3 là hướng 12.
                                  0 = trống từ {HORIZON:g} m, 1 = sát mép xe. Càng gần càng tăng nhanh:
                                  cách 50 cm là 0.13, 20 cm là 0.51, 5 cm là 0.86.
Khoảng cách tới B              1  mét, xa hơn {HORIZON:g} m thì tính là {HORIZON:g}
B nằm về phía bánh nào         3  mỗi bánh một số: 1 = B đúng phía bánh đó, -1 = phía ngược lại
Lệnh 3 bánh vừa gửi            3  -1 tới 1

ĐẦU RA                  Số lượng  Ý nghĩa
u1, u2, u3                     {N_OUTPUTS}  tốc độ 3 bánh, -1 tới 1; 1 = 100%. Gửi nguyên lên /omni3/cmd_vel.
                                  Dương = bánh quay ngược chiều kim đồng hồ khi nhìn từ ngoài vào.
                                  Cả ba đều dưới {MIN_COMMAND:.0%} thì nhân lên cùng tỉ lệ cho số lớn nhất bằng
                                  {MIN_COMMAND:.0%}, vì lệnh nhỏ quá thì động cơ không quay và xe kẹt.

Mạng không biết x, y, góc xe hay bản đồ, và không dùng công thức động học nào."""


def save(path, weights, meta):
    """Lưu một cá thể [699] hoặc cả đàn [n, 699]. meta: số và chuỗi."""
    with open(path, 'wb') as f:
        np.savez(f, weights=weights, **{f'meta_{k}': v for k, v in meta.items()})


def load(path):
    with np.load(path) as data:
        weights = data['weights']
        meta = {k[5:]: data[k].item() for k in data.files if k.startswith('meta_')}
    if weights.shape[-1:] != (N_PARAMS,):
        raise ValueError(f'{path}: mạng cần {N_PARAMS} trọng số, file có {weights.shape[-1]}')
    return weights, meta
