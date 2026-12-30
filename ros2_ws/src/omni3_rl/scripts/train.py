#!/usr/bin/env python3
"""Huấn luyện mạng đi từ A tới B bằng thuật toán di truyền.

    ros2 run omni3_rl train.py --describe   # xem đầu vào, đầu ra của mạng, không train
    ros2 run omni3_rl train.py --watch      # train và xem cả đàn chạy

Ctrl+C dừng bất cứ lúc nào; quán quân tới lúc đó vẫn còn trong thư mục kết quả.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from omni3_rl import ga, policy, sim
from omni3_rl._numba import set_num_threads
from omni3_rl.robot_model import load_robot
from omni3_rl.world import gazebo_room, sample

EXAM_EVERY = 5                    # thế hệ
EXAM_FINALISTS = 6
EXAM_SIZE = 300
BLOCKED = 0.05                    # phần đề có B không tới được
EXAM_SEED, FINAL_SEED = 1_000_000, 2_000_000  # seed nhiễu lidar; lúc train dùng số thế hệ


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--describe', action='store_true', help='in đầu vào, đầu ra rồi thoát')
    parser.add_argument('--pop', type=int, default=256, help='số cá thể')
    parser.add_argument('--scenarios', type=int, default=16, help='số đề mỗi thế hệ')
    parser.add_argument('--generations', type=int, default=300)
    parser.add_argument('--threads', type=int, default=max(1, os.cpu_count() - 2))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, help='mặc định runs/<ngày-giờ>')
    parser.add_argument('--watch', action='store_true', help='mở cửa sổ xem cả đàn')
    args = parser.parse_args()
    if args.pop <= ga.ELITES or args.scenarios < 1 or args.generations < 1:
        parser.error(f'cần --pop > {ga.ELITES}, --scenarios >= 1, --generations >= 1')
    if not 1 <= args.threads <= os.cpu_count():
        parser.error(f'--threads phải từ 1 tới {os.cpu_count()}')
    args.out = args.out or Path('runs') / datetime.now().strftime('%Y%m%d-%H%M%S')
    if not args.describe and (args.out / 'champion.npz').exists():
        parser.error(f'{args.out} đã có champion.npz của lần train trước; chọn --out khác')
    return args


def save(path, weights, meta):
    """Ghi file tạm rồi đổi tên, để watch.py không bao giờ đọc phải file dở dang."""
    temporary = path.with_suffix('.tmp')
    policy.save(temporary, weights, meta)
    os.replace(temporary, path)


def evolve(args, robot):
    """Trả về (trọng số quán quân, meta), hoặc (None, None) nếu bị dừng trước lần thi đầu."""
    rng = np.random.default_rng(args.seed)
    exam = sample(np.random.default_rng([args.seed, EXAM_SEED]), EXAM_SIZE, robot,
                  blocked_goals=BLOCKED)
    champion, meta = None, None
    pop = ga.first_generation(args.pop, rng)
    with open(args.out / 'log.csv', 'w', newline='') as f:
        log = csv.writer(f)
        log.writerow(['generation', 'best', 'mean', 'exam', 'exam_success', 'seconds'])
        try:
            for generation in range(args.generations):
                began = time.perf_counter()
                tasks = sample(rng, args.scenarios, robot, blocked_goals=BLOCKED)
                fitness = sim.evaluate(pop, tasks, robot, seed=generation).fitness.mean(axis=1)
                save(args.out / 'latest.npz', pop, {'generation': generation})

                note, scores = '', ('', '')
                if generation % EXAM_EVERY == 0 or generation == args.generations - 1:
                    # Điểm trên 16 đề quá nhiễu để chọn quán quân: cho vài con đầu bảng thi lại.
                    finalists = pop[np.argsort(-fitness)[:EXAM_FINALISTS]]
                    result = sim.evaluate(finalists, exam, robot, seed=EXAM_SEED)
                    marks = result.fitness.mean(axis=1)
                    top = int(np.argmax(marks))
                    success = float(result.success[top][exam.reachable].mean())
                    scores = (f'{marks[top]:.4f}', f'{success:.4f}')
                    note = f' | thi {marks[top]:.3f}, tới đích {success:.1%}'
                    if meta is None or marks[top] > meta['exam']:
                        champion = finalists[top].copy()
                        meta = {'generation': generation, 'seed': args.seed,
                                'exam': float(marks[top]), 'exam_success': success}
                        save(args.out / 'champion.npz', champion, meta)
                        note += '  <- quán quân mới'

                best, mean = float(fitness.max()), float(fitness.mean())
                pop = ga.next_generation(pop, fitness, generation / max(args.generations - 1, 1), rng)
                seconds = time.perf_counter() - began
                log.writerow([generation, f'{best:.4f}', f'{mean:.4f}', *scores, f'{seconds:.2f}'])
                f.flush()
                print(f'Thế hệ {generation + 1}/{args.generations}: cao nhất {best:.3f}, '
                      f'trung bình {mean:.3f}, {seconds:.2f} s{note}', flush=True)
        except KeyboardInterrupt:
            print('\nĐã dừng theo Ctrl+C.')
            if champion is not None:
                print(f'Quán quân (thế hệ {meta["generation"] + 1}): {args.out / "champion.npz"}')
            return None, None
    return champion, meta


def final_exam(champion, robot, seed):
    """Chấm trên đề chưa từng dùng để train hay chọn quán quân."""
    rng = np.random.default_rng([seed, FINAL_SEED])
    rounds = [
        ('gazebo', 'Phòng Gazebo, A và B cách vật cản >= 0.25 m', 0.98, 0.01,
         sample(rng, 1000, robot, room=gazebo_room(), min_clearance=0.25)),
        ('random', 'Phòng ngẫu nhiên chưa gặp, >= 0.20 m', 0.95, 0.03,
         sample(rng, 1000, robot, gazebo_share=0.0)),
        ('blocked', 'B nằm trong vật cản hoặc ngoài tường', None, 0.05,
         sample(rng, 200, robot, blocked_goals=1.0)),
    ]
    marks = {}
    print(f'\n{"Bài thi cuối":<46}{"Tới đích":>18}{"Va chạm":>18}')
    for key, name, need, limit, tasks in rounds:
        result = sim.evaluate(champion[None], tasks, robot, seed=FINAL_SEED)
        success, collision = float(result.success.mean()), float(result.collision.mean())
        marks[f'{key}_success'], marks[f'{key}_collision'] = success, collision
        arrived = '-' if need is None else f'{success:.1%} (cần {need:.0%})'
        crashed = f'{collision:.1%} (tối đa {limit:.0%})'
        passed = collision <= limit and (need is None or success >= need)
        print(f'{name:<46}{arrived:>18}{crashed:>18}  {"ĐẠT" if passed else "CHƯA ĐẠT"}')
    return marks


def main():
    args = parse_args()
    if args.describe:
        print(policy.describe())
        return
    set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    robot = load_robot()
    print(f'{args.pop} robot x {args.scenarios} đề, {args.generations} thế hệ, '
          f'{args.threads} luồng. Kết quả ở {args.out}', flush=True)
    # Cửa sổ xem chạy ở tiến trình riêng nên không làm chậm train, và còn mở sau khi train xong.
    window = args.watch and subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name('watch.py')), str(args.out)],
        start_new_session=True)

    champion, meta = evolve(args, robot)
    if champion is None:
        if window:
            window.terminate()
        return
    meta |= final_exam(champion, robot, args.seed)
    save(args.out / 'champion.npz', champion, meta)
    print(f'\nQuán quân (thế hệ {meta["generation"] + 1}): {args.out / "champion.npz"}')


if __name__ == '__main__':
    main()
