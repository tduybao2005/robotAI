#!/usr/bin/env python3
"""Xem cả đàn robot chạy từ A tới B, nhìn từ trên xuống, trong đúng kiểu phòng đang dùng để train.

    ros2 run omni3_rl watch.py runs/<ngày-giờ>       # đàn mới nhất, cập nhật khi đang train
    ros2 run omni3_rl watch.py <file>.npz            # chỉ một mạng

Mỗi lượt một đề khác: phòng Gazebo hoặc phòng ngẫu nhiên, càng về sau càng nhiều vật cản. Vạch nhỏ trên xe
chỉ về bánh 1. Chuột trái đặt A, chuột phải đặt B (giữ nguyên phòng), phím cách sang đề kế tiếp, Esc thoát.
"""
import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from omni3_rl import policy, sim  # noqa: E402
from omni3_rl._numba import set_num_threads  # noqa: E402
from omni3_rl.robot_model import load_robot  # noqa: E402
from omni3_rl.world import (  # noqa: E402
    ROOM_SIZE, Room, clearance, gazebo_room, line_clearance, training_set)

SCALE = 160                       # pixel mỗi mét, như nhau cho mọi phòng
MARGIN, HEADER = 20, 60
TASKS = 32                        # như số đề mỗi thế hệ lúc train
SPEED = 2                         # phát nhanh gấp đôi
PAUSE = 1.0                       # s, dừng lại nhìn kết quả mỗi lượt

FLOOR, WALL, OBSTACLE = (245, 245, 242), (60, 60, 65), (150, 140, 125)
COLORS = {sim.RUNNING: (150, 150, 155), sim.ARRIVED: (40, 160, 70), sim.CRASHED: (210, 50, 45),
          sim.GAVE_UP: (225, 140, 30)}
CHAMPION = (30, 90, 220)
TEXT = (30, 30, 30)


def load_crowd(path):
    """(cả đàn, quán quân hoặc None, dòng chú thích, phần đã train xong 0 tới 1)."""
    if path.is_file():
        weights, _ = policy.load(path)
        if weights.ndim == 1:
            return weights[:0].reshape(0, policy.N_PARAMS), weights, path.name, 1.0
        return weights, None, path.name, 1.0
    crowd, champion = np.empty((0, policy.N_PARAMS)), None
    title, progress = 'chờ thế hệ đầu tiên…', 0.0
    if (path / 'latest.npz').exists():
        crowd, meta = policy.load(path / 'latest.npz')
        title, progress = f'thế hệ {meta["generation"] + 1}', meta['progress']
    if (path / 'champion.npz').exists():
        champion, meta = policy.load(path / 'champion.npz')
        title += f', quán quân từ thế hệ {meta["generation"] + 1}'
    return crowd, champion, title, progress


def training_tasks(progress, rng, robot):
    """32 đề lấy đúng cách lúc train đang lấy ở mức progress này."""
    return training_set(rng, TASKS, robot, progress)


def caption(tasks, i, robot):
    """Ví dụ: phòng ngẫu nhiên, 9 vật cản, đường bị chắn."""
    room = Room(tasks.rooms[i], tasks.boxes[i], tasks.cyls[i])
    gazebo = all(np.array_equal(a, b) for a, b in zip(room, gazebo_room()))
    count = np.count_nonzero(room.boxes[:, 2]) + np.count_nonzero(room.cyls[:, 2])
    if not tasks.reachable[i]:
        kind = 'B không tới được'
    elif line_clearance(room, tasks.start[i, :2], tasks.goal[i]) < robot.hull_radius:
        kind = 'đường bị chắn'
    else:
        kind = 'đường trống'
    return f'phòng {"Gazebo" if gazebo else "ngẫu nhiên"}, {count} vật cản, {kind}'


class Window:

    def __init__(self, path, seed=None):
        self.path, self.robot, self.scale = path, load_robot(), SCALE
        self.rng = np.random.default_rng(seed)
        self.fixed = False        # True: giữ phòng, A và B người dùng đã chọn
        self.tasks, self.index, self.progress = None, 0, None
        pygame.init()
        # Cửa sổ vừa cho phòng lớn nhất; phòng nhỏ hơn vẽ ở giữa.
        (_, width), (_, height) = ROOM_SIZE
        self.screen = pygame.display.set_mode((round(width * SCALE) + 2 * MARGIN,
                                               round(height * SCALE) + 2 * MARGIN + HEADER))
        pygame.display.set_caption('omni3 – đàn robot đi từ A tới B')
        # Font mặc định của pygame thiếu chữ có dấu.
        self.font = pygame.font.SysFont('dejavusans,notosans,liberationsans', 17)
        self.new_round()

    @property
    def start(self):
        return self.tasks.start[self.index]

    @property
    def goal(self):
        return self.tasks.goal[self.index]

    def corner(self):
        """Pixel của góc trên bên trái phòng."""
        x0, x1, y0, y1 = self.room.bounds
        w, h = self.screen.get_size()
        return (w - (x1 - x0) * SCALE) / 2, HEADER + (h - HEADER - (y1 - y0) * SCALE) / 2

    def pixel(self, x, y):
        left, top = self.corner()
        return left + (x - self.room.bounds[0]) * SCALE, top + (self.room.bounds[3] - y) * SCALE

    def meters(self, px, py):
        left, top = self.corner()
        return (px - left) / SCALE + self.room.bounds[0], self.room.bounds[3] - (py - top) / SCALE

    def new_round(self):
        self.crowd, self.champion, self.title, progress = load_crowd(self.path)
        if self.fixed:
            self.show(self.tasks, self.index)
        elif progress != self.progress or self.index + 1 == len(self.tasks.goal):
            self.progress = progress
            self.show(training_tasks(progress, self.rng, self.robot))
        else:
            self.show(self.tasks, self.index + 1)

    def show(self, tasks, index=0):
        """Cho cả đàn chạy một đề, cùng luật với lúc train."""
        self.tasks, self.index, self.message = tasks, index, ''
        self.room = Room(tasks.rooms[index], tasks.boxes[index], tasks.cyls[index])
        self.has_champion = self.champion is not None
        crowd = self.crowd
        if self.has_champion:
            crowd = np.concatenate([crowd, self.champion[None]])
        self.poses, self.status = sim.trace(crowd, tasks, index, self.robot,
                                            seed=int(self.rng.integers(2**31)),
                                            max_turn=sim.MAX_TURN)
        # Xe đứng yên từ lúc xong; bước cuối cùng còn chuyển động là lúc đổi màu.
        moving = (np.diff(self.poses, axis=1) != 0).any(axis=2)
        steps = np.arange(1, moving.shape[1] + 1)
        self.end = (moving * steps).max(axis=1, initial=0)
        self.length = self.end.max(initial=0) * policy.PERIOD
        self.began = time.monotonic()

    def place(self, start=None, goal=None):
        point = start or goal
        if clearance(self.room, *point) < self.robot.hull_radius:
            self.message = 'Chỗ này sát hoặc trúng vật cản, xe không đứng lọt. Chọn chỗ khác.'
            return
        if start:
            self.start[:2] = start
        else:
            self.goal[:] = goal
            self.tasks.reachable[self.index] = True
        self.fixed = True
        self.new_round()

    def handle(self, event):
        """False khi người dùng muốn thoát."""
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return False
            if event.key == pygame.K_SPACE:
                self.fixed = False
                self.new_round()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
            point = self.meters(*event.pos)
            self.place(**{'start' if event.button == 1 else 'goal': point})
        return True

    def draw(self):
        now = (time.monotonic() - self.began) * SPEED
        step = min(int(now / policy.PERIOD), self.poses.shape[1] - 1)
        screen, room = self.screen, self.room
        screen.fill(WALL)
        x0, x1, y0, y1 = room.bounds
        pygame.draw.rect(screen, FLOOR, (*self.pixel(x0, y1), (x1 - x0) * SCALE, (y1 - y0) * SCALE))
        for x, y, hx, hy in room.boxes:
            pygame.draw.rect(screen, OBSTACLE,
                             (*self.pixel(x - hx, y + hy), 2 * hx * SCALE, 2 * hy * SCALE))
        for x, y, r in room.cyls:
            pygame.draw.circle(screen, OBSTACLE, self.pixel(x, y), r * SCALE)

        done = np.where(step >= self.end, self.status, sim.RUNNING)
        radius = self.robot.hull_radius * SCALE
        for i, (x, y, yaw) in enumerate(self.poses[:, step]):
            champion = self.has_champion and i == len(self.poses) - 1
            pygame.draw.circle(screen, CHAMPION if champion else COLORS[done[i]],
                               self.pixel(x, y), radius, 0 if champion else 2)
            wheel = yaw + policy.WHEEL_ANGLES[0]
            pygame.draw.line(screen, (255, 255, 255) if champion else COLORS[done[i]], *(
                self.pixel(x + r * math.cos(wheel), y + r * math.sin(wheel))
                for r in (0.5 * self.robot.hull_radius, 0.9 * self.robot.hull_radius)), 3)
        for name, point in (('A', self.start), ('B', self.goal)):
            at = self.pixel(*point[:2])
            pygame.draw.circle(screen, (255, 255, 255), at, policy.ARRIVE_DISTANCE * SCALE)
            pygame.draw.circle(screen, TEXT, at, policy.ARRIVE_DISTANCE * SCALE, 2)
            text = self.font.render(name, True, TEXT)
            screen.blit(text, text.get_rect(center=at))

        crowd = done[:-1] if self.has_champion else done
        counts = [np.count_nonzero(crowd == s)
                  for s in (sim.RUNNING, sim.ARRIVED, sim.CRASHED, sim.GAVE_UP)]
        header = pygame.Rect(0, 0, screen.get_width(), HEADER)
        pygame.draw.rect(screen, (255, 255, 255), header)
        screen.blit(self.font.render(
            self.message or f'{self.title}   |   {caption(self.tasks, self.index, self.robot)}   |   '
            f'{min(now, self.length):.1f} s', True, TEXT), (MARGIN, 8))
        x = MARGIN
        labels = [(f'đang chạy {counts[0]}', COLORS[sim.RUNNING]),
                  (f'tới đích {counts[1]}', COLORS[sim.ARRIVED]),
                  (f'va chạm {counts[2]}', COLORS[sim.CRASHED]),
                  (f'bỏ cuộc {counts[3]}', COLORS[sim.GAVE_UP])]
        for text, color in labels + ([('quán quân', CHAMPION)] if self.has_champion else []):
            pygame.draw.circle(screen, color, (x + 7, 43), 7)
            drawn = self.font.render(text, True, TEXT)
            screen.blit(drawn, (x + 20, 34))
            x += drawn.get_width() + 45
        pygame.display.flip()
        return now > self.length + PAUSE * SPEED

    def run(self):
        clock = pygame.time.Clock()
        while all(self.handle(e) for e in pygame.event.get()):
            if self.draw():
                self.new_round()
            clock.tick(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path', type=Path, help='thư mục run, hoặc file .npz')
    parser.add_argument('--screenshot', type=Path, help='chạy một lượt, lưu ảnh cuối rồi thoát')
    args = parser.parse_args()
    if not args.path.exists():
        parser.error(f'không thấy {args.path}')
    set_num_threads(2)
    window = Window(args.path)
    if args.screenshot:
        window.began -= window.length
        window.draw()
        pygame.image.save(window.screen, args.screenshot)
        return
    try:
        window.run()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
