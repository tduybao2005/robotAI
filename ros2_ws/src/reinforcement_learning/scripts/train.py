#!/usr/bin/env python3
"""Huấn luyện mạng đi từ A tới B bằng thuật toán di truyền 10 chữ số trong bài tập.

    ros2 run reinforcement_learning train.py            # train
    ros2 run reinforcement_learning train.py --watch    # train và xem cả đàn chạy

Mạng, mô phỏng và bài thi đều là của omni3_rl. Khác ở thuật toán di truyền, và ở chỗ đề train có nhiều
lần B không tới được hơn. Ctrl+C dừng bất cứ lúc nào; quán quân tới lúc đó vẫn còn trong thư mục kết quả.
"""
import argparse
import csv
import importlib.util
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from ament_index_python.packages import get_package_prefix

from omni3_rl import sim, symmetry
from omni3_rl._numba import set_num_threads
from omni3_rl.robot_model import load_robot
from omni3_rl.world import difficulty, sample, training_set
from reinforcement_learning import ga

UNREACHABLE_GOALS = 0.30          # phần đề train có B không tới được; omni3_rl là 0,15
OMNI3_PROGRAMS = Path(get_package_prefix('omni3_rl')) / 'lib' / 'omni3_rl'


def load_program(name):
    spec = importlib.util.spec_from_file_location(f'omni3_rl_{name}', OMNI3_PROGRAMS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Cách thi và chọn quán quân lấy nguyên của chương trình cũ, để hai cách train so được với nhau.
omni3_rl_train = load_program('train')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pop', type=int, default=256, help='số cá thể')
    parser.add_argument('--scenarios', type=int, default=32, help='số đề mỗi thế hệ')
    parser.add_argument('--generations', type=int, default=600)
    parser.add_argument('--threads', type=int, default=max(1, os.cpu_count() - 2))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, help='mặc định runs/<ngày-giờ>')
    parser.add_argument('--watch', action='store_true', help='mở cửa sổ xem cả đàn')
    args = parser.parse_args()
    if args.pop <= ga.ELITISM or args.scenarios < 1 or args.generations < 1:
        parser.error(f'cần --pop > {ga.ELITISM}, --scenarios >= 1, --generations >= 1')
    if not 1 <= args.threads <= os.cpu_count():
        parser.error(f'--threads phải từ 1 tới {os.cpu_count()}')
    args.out = args.out or Path('runs') / datetime.now().strftime('%Y%m%d-%H%M%S')
    if (args.out / 'champion.npz').exists():
        parser.error(f'{args.out} đã có champion.npz của lần train trước; chọn --out khác')
    return args


def tasks_for(rng, n, robot, progress):
    """Đề train của một thế hệ: như training_set của omni3_rl, chỉ khác tỉ lệ đề có B không tới được."""
    return sample(rng, n, robot, blocked_goals=UNREACHABLE_GOALS, **difficulty(progress))


def evolve(args, robot):
    """Trả về [(điểm thi, trọng số, meta), ...] của con đứng đầu từng lần thi, như evolve của omni3_rl."""
    rng = np.random.default_rng(args.seed)
    exam = training_set(np.random.default_rng([args.seed, omni3_rl_train.EXAM_SEED]),
                        omni3_rl_train.EXAM_SIZE, robot, 1.0)
    candidates, best_mark = [], -math.inf
    pop = ga.pop_init(args.pop, rng)
    with open(args.out / 'log.csv', 'w', newline='') as f:
        log = csv.writer(f)
        log.writerow(['generation', 'best', 'mean', 'exam', 'exam_success', 'seconds'])
        for generation in range(args.generations):
            began = time.perf_counter()
            progress = generation / max(args.generations - 1, 1)
            tasks = tasks_for(rng, args.scenarios, robot, progress)
            crowd = symmetry.weights(ga.decode(pop))
            fitness = sim.evaluate(crowd, tasks, robot, seed=generation,
                                   max_turn=sim.MAX_TURN).fitness.mean(axis=1)
            omni3_rl_train.save(args.out / 'latest.npz', crowd,
                                {'generation': generation, 'progress': progress})

            note, scores = '', ('', '')
            if generation % omni3_rl_train.EXAM_EVERY == 0 or generation == args.generations - 1:
                chosen = omni3_rl_train.finalists(crowd, fitness)
                result = sim.evaluate(chosen, exam, robot, seed=omni3_rl_train.EXAM_SEED,
                                      max_turn=sim.MAX_TURN)
                marks = result.fitness.mean(axis=1)
                top = int(np.argmax(marks))
                winner, mark = chosen[top].copy(), float(marks[top])
                success = float(result.success[top][exam.reachable].mean())
                scores = (f'{mark:.4f}', f'{success:.4f}')
                note = f' | thi {mark:.3f}, tới đích {success:.1%}'
                meta = {'generation': generation, 'seed': args.seed, 'digits': ga.N_DIGITS,
                        'exam': mark, 'exam_success': success}
                if not any(np.array_equal(winner, weights) for _, weights, _ in candidates):
                    candidates.append((mark, winner, meta))
                if mark > best_mark:
                    best_mark = mark
                    omni3_rl_train.save(args.out / 'champion.npz', winner, meta)
                    note += '  <- quán quân mới'

            best, mean = float(fitness.max()), float(fitness.mean())
            pop = ga.next_generation(pop, fitness, progress, rng)
            seconds = time.perf_counter() - began
            log.writerow([generation, f'{best:.4f}', f'{mean:.4f}', *scores, f'{seconds:.2f}'])
            f.flush()
            print(f'Thế hệ {generation + 1}/{args.generations}: cao nhất {best:.3f}, '
                  f'trung bình {mean:.3f}, {seconds:.2f} s{note}', flush=True)
    return candidates


def main():
    args = parse_args()
    set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    robot = load_robot()
    print(f'{args.pop} robot x {args.scenarios} đề, {args.generations} thế hệ, '
          f'{args.threads} luồng. Kết quả ở {args.out}', flush=True)
    # Cửa sổ xem chạy ở tiến trình riêng nên không làm chậm train, và còn mở sau khi train xong.
    window = args.watch and subprocess.Popen(
        [sys.executable, str(OMNI3_PROGRAMS / 'watch.py'), str(args.out)], start_new_session=True)

    path = args.out / 'champion.npz'
    try:
        champion, meta = omni3_rl_train.last_round(evolve(args, robot), robot, args.seed)
        meta |= omni3_rl_train.final_exam(champion, robot, args.seed)
    except KeyboardInterrupt:
        print('\nĐã dừng theo Ctrl+C.')
        if path.exists():
            print(f'Quán quân tới lúc này: {path}')
        if window:
            window.terminate()
        return
    omni3_rl_train.save(path, champion, meta)
    print(f'\nQuán quân (thế hệ {meta["generation"] + 1}): {path}')


if __name__ == '__main__':
    main()
