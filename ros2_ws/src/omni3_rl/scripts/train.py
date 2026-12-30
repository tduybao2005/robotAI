#!/usr/bin/env python3
"""Huấn luyện mạng đi từ A tới B bằng thuật toán di truyền.

    ros2 run omni3_rl train.py --describe   # xem đầu vào, đầu ra của mạng, không train
    ros2 run omni3_rl train.py --watch      # train và xem cả đàn chạy

Ctrl+C dừng bất cứ lúc nào; quán quân tới lúc đó vẫn còn trong thư mục kết quả.
"""
import argparse
import csv
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np

from omni3_rl import ga, policy, sim, symmetry
from omni3_rl._numba import set_num_threads
from omni3_rl.robot_model import load_robot
from omni3_rl.world import Room, gazebo_room, line_clearance, sample, training_set

EXAM_EVERY = 5                    # thế hệ
EXAM_FINALISTS = 6
EXAM_SIZE = 300
LAST_FINALISTS = 12               # vòng chung kết sau khi train xong
LAST_SIZE = 2000                  # số đề mỗi loại
# Seed nhiễu lidar; lúc train dùng số thế hệ.
EXAM_SEED, FINAL_SEED, LAST_SEED = 1_000_000, 2_000_000, 3_000_000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--describe', action='store_true', help='in đầu vào, đầu ra rồi thoát')
    parser.add_argument('--pop', type=int, default=256, help='số cá thể')
    parser.add_argument('--scenarios', type=int, default=32, help='số đề mỗi thế hệ')
    parser.add_argument('--generations', type=int, default=600)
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


def finalists(crowd, fitness):
    """Vài con đầu bảng, và trung bình của một phần tư đàn giỏi nhất.

    Điểm trên vài chục đề phần lớn là may rủi; lấy trung bình nhiều con giỏi thì phần may rủi triệt tiêu.
    """
    ranked = crowd[np.argsort(-fitness)]
    return np.concatenate([ranked[:EXAM_FINALISTS],
                           ranked[:max(len(crowd) // 4, 1)].mean(axis=0, keepdims=True)])


def evolve(args, robot):
    """Trả về [(điểm thi, trọng số, meta), ...] của con đứng đầu từng lần thi; bị dừng thì trả về []."""
    rng = np.random.default_rng(args.seed)
    exam = training_set(np.random.default_rng([args.seed, EXAM_SEED]), EXAM_SIZE, robot, 1.0)
    candidates, best_mark = [], -math.inf
    pop = ga.first_generation(args.pop, rng)
    with open(args.out / 'log.csv', 'w', newline='') as f:
        log = csv.writer(f)
        log.writerow(['generation', 'best', 'mean', 'exam', 'exam_success', 'seconds'])
        try:
            for generation in range(args.generations):
                began = time.perf_counter()
                progress = generation / max(args.generations - 1, 1)
                tasks = training_set(rng, args.scenarios, robot, progress)
                crowd = symmetry.weights(pop)
                fitness = sim.evaluate(crowd, tasks, robot, seed=generation,
                                       max_turn=sim.MAX_TURN).fitness.mean(axis=1)
                save(args.out / 'latest.npz', crowd, {'generation': generation, 'progress': progress})

                note, scores = '', ('', '')
                if generation % EXAM_EVERY == 0 or generation == args.generations - 1:
                    # Điểm trên vài chục đề quá nhiễu để chọn quán quân: cho thi lại trên đề riêng.
                    chosen = finalists(crowd, fitness)
                    result = sim.evaluate(chosen, exam, robot, seed=EXAM_SEED, max_turn=sim.MAX_TURN)
                    marks = result.fitness.mean(axis=1)
                    top = int(np.argmax(marks))
                    success = float(result.success[top][exam.reachable].mean())
                    scores = (f'{marks[top]:.4f}', f'{success:.4f}')
                    note = f' | thi {marks[top]:.3f}, tới đích {success:.1%}'
                    winner, mark = chosen[top].copy(), float(marks[top])
                    meta = {'generation': generation, 'seed': args.seed,
                            'exam': mark, 'exam_success': success}
                    if not any(np.array_equal(winner, weights) for _, weights, _ in candidates):
                        candidates.append((mark, winner, meta))
                    if mark > best_mark:
                        best_mark = mark
                        save(args.out / 'champion.npz', winner, meta)
                        note += '  <- quán quân mới'

                best, mean = float(fitness.max()), float(fitness.mean())
                pop = ga.next_generation(pop, fitness, progress, rng)
                seconds = time.perf_counter() - began
                log.writerow([generation, f'{best:.4f}', f'{mean:.4f}', *scores, f'{seconds:.2f}'])
                f.flush()
                print(f'Thế hệ {generation + 1}/{args.generations}: cao nhất {best:.3f}, '
                      f'trung bình {mean:.3f}, {seconds:.2f} s{note}', flush=True)
        except KeyboardInterrupt:
            print('\nĐã dừng theo Ctrl+C.')
            if candidates:
                _, _, meta = max(candidates, key=lambda c: c[0])
                print(f'Quán quân (thế hệ {meta["generation"] + 1}): {args.out / "champion.npz"}')
            return []
    return candidates


class Row(NamedTuple):
    """Một dòng của bảng thi."""
    name: str
    success: str
    collision: str
    passed: bool


def first_direction(tasks):
    """B lúc đầu nằm về hướng nào của xe: 0 = giữa bánh 1, mỗi hướng 60° theo chiều kim đồng hồ."""
    dx, dy = (tasks.goal - tasks.start[:, :2]).T
    angle = policy.WHEEL_ANGLES[0] - (np.arctan2(dy, dx) - tasks.start[:, 2])
    return np.floor(angle / (math.pi / 3) + 0.5).astype(int) % 6


def grade(runs, robot):
    """runs: {'gazebo' | 'random' | 'blocked': (đề, kết quả của một mạng)} -> (các dòng, điểm).

    marks['worst'] là dòng sát ngưỡng nhất: 0,5 = mới dùng nửa mức cho phép, trên 1 = trượt.
    """
    rows, marks, used = [], {}, []

    def rate(key, name, chosen, result, need, limit):
        success = float(result.success[0][chosen].mean())
        collision = float(result.collision[0][chosen].mean())
        marks[f'{key}_success'], marks[f'{key}_collision'] = success, collision
        rows.append(Row(
            name, '-' if need is None else f'{success:.1%} (cần {need:.0%})',
            f'{collision:.1%} (tối đa {limit:.0%})',
            collision <= limit and (need is None or success >= need)))
        used.append(collision / limit)
        if need is not None:
            used.append((1 - success) / (1 - need))

    for key, name, room, need, limit in (
            ('gazebo', 'Phòng Gazebo, A và B cách vật cản >= 0.25 m', 'phòng Gazebo', 0.98, 0.01),
            ('random', 'Phòng ngẫu nhiên chưa gặp, >= 0.20 m', 'phòng ngẫu nhiên', 0.95, 0.03)):
        tasks, result = runs[key]
        everything = np.ones(len(tasks.goal), bool)
        rate(key, name, everything, result, need, limit)
        detour = np.array([
            line_clearance(Room(*place), a[:2], b) < robot.hull_radius for *place, a, b in
            zip(tasks.rooms, tasks.boxes, tasks.cyls, tasks.start, tasks.goal)])
        rate(f'{key}_detour', f'Đường bị chắn, {room}', detour, result, 0.95, 0.03)
    tasks, result = runs['blocked']
    rate('blocked', 'B không tới được', np.ones(len(tasks.goal), bool), result, None, 0.05)

    both = [runs['gazebo'], runs['random']]
    direction = np.concatenate([first_direction(tasks) for tasks, _ in both])
    success, turned, spinning, time_ = (
        np.concatenate([getattr(result, field)[0] for _, result in both])
        for field in ('success', 'turned', 'spinning', 'time'))
    by_direction = [float(success[direction == d].mean()) for d in range(6)]
    worst = int(np.argmin(by_direction))
    marks['direction_gap'] = float(success.mean()) - by_direction[worst]
    rows.append(Row('Theo hướng tới B lúc đầu, 6 hướng',
                    f'kém nhất {marks["direction_gap"] * 100:.1f} điểm (tối đa 3)', '-',
                    marks['direction_gap'] <= 0.03))
    marks['turned_p95'] = float(np.degrees(np.percentile(turned, 95)))
    rows.append(Row('Tự xoay, 95% số lượt', f'{marks["turned_p95"]:.0f}° (tối đa 90°)', '-',
                    marks['turned_p95'] <= 90))
    marks['spinning'] = float((spinning * time_).sum() / time_.sum())
    rows.append(Row('Xoay quá nhanh', f'{marks["spinning"]:.1%} thời gian (tối đa 1%)', '-',
                    marks['spinning'] <= 0.01))
    marks['passed'] = all(row.passed for row in rows)
    marks['worst'] = max(*used, marks['direction_gap'] / 0.03, marks['turned_p95'] / 90,
                         marks['spinning'] / 0.01)
    return rows, marks


def exam_sets(rng, robot, size, blocked):
    """Ba bộ đề của bài thi cuối; vòng chung kết dùng cùng loại đề, nhưng là đề khác."""
    return {'gazebo': sample(rng, size, robot, room=gazebo_room(), min_clearance=0.25),
            'random': sample(rng, size, robot, gazebo_share=0.0),
            'blocked': sample(rng, blocked, robot, blocked_goals=1.0)}


def take_exam(weights, sets, robot, seed):
    return grade({key: (tasks, sim.evaluate(weights[None], tasks, robot, seed=seed))
                  for key, tasks in sets.items()}, robot)


def last_round(candidates, robot, seed):
    """Chọn quán quân trong các con đứng đầu lúc train: con nào cách ngưỡng của bài thi xa nhất.

    Điểm thi lúc train chỉ dựa trên vài trăm đề, con cao điểm nhất có thể chỉ là con may nhất.
    """
    ranked = sorted(candidates, key=lambda c: -c[0])[:LAST_FINALISTS]
    if len(ranked) == 1:
        return ranked[0][1:]
    print(f'\nVòng chung kết: {len(ranked)} mạng, mỗi mạng {3 * LAST_SIZE} đề', flush=True)
    sets = exam_sets(np.random.default_rng([seed, LAST_SEED]), robot, LAST_SIZE, LAST_SIZE)
    worst = [take_exam(weights, sets, robot, LAST_SEED)[1]['worst'] for _, weights, _ in ranked]
    for (_, _, meta), value in zip(ranked, worst):
        print(f'  thế hệ {meta["generation"] + 1}: dòng sát ngưỡng nhất dùng {value:.0%} mức cho phép')
    return ranked[int(np.argmin(worst))][1:]


def final_exam(champion, robot, seed):
    """Chấm trên đề chưa từng dùng để train hay chọn quán quân, in bảng, trả về điểm."""
    sets = exam_sets(np.random.default_rng([seed, FINAL_SEED]), robot, 1000, 200)
    rows, marks = take_exam(champion, sets, robot, FINAL_SEED)
    print(f'\n{"Bài thi cuối":<46}{"Tới đích":>32}{"Va chạm":>20}')
    for row in rows:
        print(f'{row.name:<46}{row.success:>32}{row.collision:>20}  '
              f'{"ĐẠT" if row.passed else "CHƯA ĐẠT"}')
    print('KẾT QUẢ CHUNG: ' + ('ĐẠT' if marks['passed'] else 'CHƯA ĐẠT'))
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

    candidates = evolve(args, robot)
    if not candidates:
        if window:
            window.terminate()
        return
    champion, meta = last_round(candidates, robot, args.seed)
    meta |= final_exam(champion, robot, args.seed)
    save(args.out / 'champion.npz', champion, meta)
    print(f'\nQuán quân (thế hệ {meta["generation"] + 1}): {args.out / "champion.npz"}')


if __name__ == '__main__':
    main()
