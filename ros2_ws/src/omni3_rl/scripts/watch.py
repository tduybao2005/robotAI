#!/usr/bin/env python3
"""Xem cả đàn robot chạy từ A tới B trong phòng của Gazebo, nhìn từ trên xuống.

    ros2 run omni3_rl watch.py runs/<ngày-giờ>       # đàn mới nhất, cập nhật khi đang train
    ros2 run omni3_rl watch.py <file>.npz            # chỉ một mạng

Chuột trái đặt A, chuột phải đặt B, phím cách đổi A và B ngẫu nhiên, Esc thoát.
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from omni3_rl import policy, sim  # noqa: E402
from omni3_rl._numba import set_num_threads  # noqa: E402
from omni3_rl.robot_model import load_robot  # noqa: E402
from omni3_rl.world import clearance, gazebo_room, sample  # noqa: E402

SCALE = 180                       # pixel mỗi mét
MARGIN, HEADER = 20, 60
SPEED = 2                         # phát nhanh gấp đôi
PAUSE = 1.0                       # s, dừng lại nhìn kết quả mỗi lượt

FLOOR, WALL, OBSTACLE = (245, 245, 242), (60, 60, 65), (150, 140, 125)
COLORS = {sim.RUNNING: (150, 150, 155), sim.ARRIVED: (40, 160, 70), sim.CRASHED: (210, 50, 45),
          sim.GAVE_UP: (225, 140, 30)}
CHAMPION = (30, 90, 220)
TEXT = (30, 30, 30)


def load_crowd(path):
    """(cả đàn, quán quân hoặc None, dòng chú thích)."""
    if path.is_file():
        weights, _ = policy.load(path)
        if weights.ndim == 1:
            return weights[:0].reshape(0, policy.N_PARAMS), weights, path.name
        return weights, None, path.name
    crowd, champion, title = np.empty((0, policy.N_PARAMS)), None, 'chờ thế hệ đầu tiên…'
    if (path / 'latest.npz').exists():
        crowd, meta = policy.load(path / 'latest.npz')
        title = f'thế hệ {meta["generation"] + 1}'
    if (path / 'champion.npz').exists():
        champion, meta = policy.load(path / 'champion.npz')
        title += f', quán quân từ thế hệ {meta["generation"] + 1}'
    return crowd, champion, title


class Window:

    def __init__(self, path):
        self.path, self.robot, self.room = path, load_robot(), gazebo_room()
        self.rng = np.random.default_rng()
        self.fixed = False        # True: giữ A, B người dùng đã bấm
        x0, x1, y0, y1 = self.room.bounds
        pygame.init()
        self.screen = pygame.display.set_mode((round((x1 - x0) * SCALE) + 2 * MARGIN,
                                               round((y1 - y0) * SCALE) + 2 * MARGIN + HEADER))
        pygame.display.set_caption('omni3 – đàn robot đi từ A tới B')
        # Font mặc định của pygame thiếu chữ có dấu.
        self.font = pygame.font.SysFont('dejavusans,notosans,liberationsans', 17)
        self.task = None
        self.new_round()

    def pixel(self, x, y):
        return (MARGIN + (x - self.room.bounds[0]) * SCALE,
                HEADER + MARGIN + (self.room.bounds[3] - y) * SCALE)

    def meters(self, px, py):
        return ((px - MARGIN) / SCALE + self.room.bounds[0],
                self.room.bounds[3] - (py - HEADER - MARGIN) / SCALE)

    def new_round(self):
        crowd, champion, self.title = load_crowd(self.path)
        self.has_champion = champion is not None
        if self.has_champion:
            crowd = np.concatenate([crowd, champion[None]])
        if self.task is None or not self.fixed:
            self.task = sample(self.rng, 1, self.robot, room=self.room, randomize=False)
        self.poses, self.status = sim.trace(crowd, self.task, 0, self.robot,
                                            seed=int(self.rng.integers(2**31)))
        # Xe đứng yên từ lúc xong; bước cuối cùng còn chuyển động là lúc đổi màu.
        moving = (np.diff(self.poses, axis=1) != 0).any(axis=2)
        steps = np.arange(1, moving.shape[1] + 1)
        self.end = (moving * steps).max(axis=1, initial=0)
        self.length = self.end.max(initial=0) * policy.PERIOD
        self.began = time.monotonic()

    def place(self, start=None, goal=None):
        point = start or goal
        if clearance(self.room, *point) < self.robot.hull_radius:
            self.title = 'Chỗ này sát hoặc trúng vật cản, xe không đứng lọt. Chọn chỗ khác.'
            return
        if start:
            self.task.start[0, :2] = start
        else:
            self.task.goal[0] = goal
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
        for i, (x, y, _) in enumerate(self.poses[:, step]):
            champion = self.has_champion and i == len(self.poses) - 1
            pygame.draw.circle(screen, CHAMPION if champion else COLORS[done[i]],
                               self.pixel(x, y), radius, 0 if champion else 2)
        for name, point in (('A', self.task.start[0]), ('B', self.task.goal[0])):
            at = self.pixel(*point[:2])
            pygame.draw.circle(screen, TEXT, at, policy.ARRIVE_DISTANCE * SCALE, 2)
            text = self.font.render(name, True, TEXT)
            screen.blit(text, text.get_rect(center=at))

        crowd = done[:-1] if self.has_champion else done
        counts = [np.count_nonzero(crowd == s) for s in (sim.RUNNING, sim.ARRIVED, sim.CRASHED)]
        header = pygame.Rect(0, 0, screen.get_width(), HEADER)
        pygame.draw.rect(screen, (255, 255, 255), header)
        screen.blit(self.font.render(
            f'{self.title}   |   {min(now, self.length):.1f} s', True, TEXT), (MARGIN, 8))
        x = MARGIN
        labels = [(f'đang chạy {counts[0]}', COLORS[sim.RUNNING]),
                  (f'tới đích {counts[1]}', COLORS[sim.ARRIVED]),
                  (f'va chạm {counts[2]}', COLORS[sim.CRASHED])]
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
