import csv
import importlib.util
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from omni3_rl import policy, sim, symmetry
from omni3_rl.world import clearance, gazebo_room, make_room, sample

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')        # vẽ vào bộ nhớ, không mở cửa sổ
PKG = Path(__file__).resolve().parents[1]
TINY = ['--pop', '32', '--scenarios', '4']


def start(script, *args, cwd, **env):
    path = os.pathsep.join([str(PKG), os.environ.get('PYTHONPATH', '')])
    return subprocess.Popen([sys.executable, str(PKG / 'scripts' / script), *map(str, args)],
                            cwd=cwd, env={**os.environ, 'PYTHONPATH': path, **env}, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def run(*args, cwd):
    process = start('train.py', *args, cwd=cwd)
    out, err = process.communicate(timeout=120)
    return process.returncode, out, err


def script(name):
    spec = importlib.util.spec_from_file_location(name, PKG / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def train():
    return script('train')


@pytest.fixture(scope='module')
def watch():
    return script('watch')


def test_describe_shows_the_approved_network(tmp_path):
    code, out, err = run('--describe', cwd=tmp_path)
    assert code == 0, err
    assert out.strip() == policy.describe()
    for number in ('25', '24', '3', '699'):
        assert number in out
    assert list(tmp_path.iterdir()) == []


def test_short_run_writes_outputs(tmp_path):
    code, out, err = run(*TINY, '--generations', 6, '--out', tmp_path / 'run', cwd=tmp_path)
    assert code == 0, err
    assert {p.name for p in (tmp_path / 'run').iterdir()} == \
        {'latest.npz', 'champion.npz', 'log.csv'}
    weights, meta = policy.load(tmp_path / 'run' / 'champion.npz')
    assert weights.shape == (policy.N_PARAMS,) and np.isfinite(weights).all()
    assert {'generation', 'seed', 'gazebo_success', 'random_success', 'passed'} <= meta.keys()
    crowd, latest = policy.load(tmp_path / 'run' / 'latest.npz')
    assert crowd.shape == (32, policy.N_PARAMS)
    # Mọi con trong đàn đều là mạng đối xứng: viết lại được bằng N_GENES gen.
    each = symmetry.weights(np.eye(symmetry.N_GENES))
    genes = np.linalg.lstsq(each.T, crowd.T, rcond=None)[0].T
    assert symmetry.weights(genes) == pytest.approx(crowd)
    assert latest == {'generation': 5, 'progress': 1.0}
    rows = list(csv.DictReader(open(tmp_path / 'run' / 'log.csv')))
    assert [int(r['generation']) for r in rows] == list(range(6))
    assert all(float(r['best']) >= float(r['mean']) for r in rows)
    assert 'Phòng Gazebo' in out and 'Phòng ngẫu nhiên' in out


def test_average_of_the_best_quarter_sits_the_exam(train):
    # Điểm trên 32 đề phần lớn là may rủi; lấy trung bình nhiều con giỏi thì phần may rủi triệt tiêu.
    crowd = np.arange(16.0)[:, None] * np.ones(policy.N_PARAMS)
    fitness = np.array([0, 9, 1, 8, 2, 7, 3, 6, *[-1] * 8])
    chosen = train.finalists(crowd, fitness)[:, 0]
    assert chosen[:train.EXAM_FINALISTS].tolist() == [1, 3, 5, 7, 6, 4]
    assert chosen[train.EXAM_FINALISTS:].tolist() == [(1 + 3 + 5 + 7) / 4]


def test_default_folder_is_new_every_time(tmp_path):
    code, _, err = run(*TINY, '--generations', 1, cwd=tmp_path)
    assert code == 0, err
    (folder,) = (tmp_path / 'runs').iterdir()
    before = (folder / 'champion.npz').read_bytes()
    # Chạy lại vào thư mục cũ sẽ xóa mất quán quân cũ: phải từ chối.
    code, _, err = run(*TINY, '--generations', 1, '--out', folder, cwd=tmp_path)
    assert code != 0 and 'champion.npz' in err
    assert (folder / 'champion.npz').read_bytes() == before


def test_ctrl_c_keeps_champion(tmp_path):
    process = start('train.py', *TINY, '--generations', 100000, '--out', tmp_path, cwd=tmp_path)
    try:
        deadline = time.monotonic() + 60
        while not (tmp_path / 'champion.npz').exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(1.0)
        process.send_signal(signal.SIGINT)
        out, err = process.communicate(timeout=30)
    finally:
        process.kill()
    assert process.returncode == 0
    assert 'Traceback' not in err
    assert 'champion.npz' in out
    assert policy.load(tmp_path / 'champion.npz')[0].shape == (policy.N_PARAMS,)


@pytest.mark.parametrize('whole_run', [True, False])
def test_watch_draws_a_run(tmp_path, whole_run):
    rng = np.random.default_rng(0)
    policy.save(tmp_path / 'champion.npz', rng.normal(size=policy.N_PARAMS), {'generation': 3})
    policy.save(tmp_path / 'latest.npz', rng.normal(size=(20, policy.N_PARAMS)),
                {'generation': 4, 'progress': 0.5})
    process = start('watch.py', tmp_path if whole_run else tmp_path / 'champion.npz',
                    '--screenshot', tmp_path / 'shot.png', cwd=tmp_path, SDL_VIDEODRIVER='dummy')
    out, err = process.communicate(timeout=60)
    assert process.returncode == 0, err
    assert (tmp_path / 'shot.png').stat().st_size > 5000


def test_exam_can_leave_out_the_gazebo_room(robot):
    s = sample(np.random.default_rng(0), 200, robot, gazebo_share=0.0)
    assert not any(np.allclose(r, [-2, 3, -1.5, 2.5]) for r in s.rooms)


# ==================== Bài thi cuối ====================

def test_final_exam_reports_every_row(train, robot, capsys):
    marks = train.final_exam(np.zeros(policy.N_PARAMS), robot, seed=0)
    lines = capsys.readouterr().out.splitlines()
    for name in ('Phòng Gazebo', 'Phòng ngẫu nhiên', 'Đường bị chắn, phòng Gazebo',
                 'Đường bị chắn, phòng ngẫu nhiên'):
        (line,) = [x for x in lines if x.startswith(name)]
        assert 'CHƯA ĐẠT' in line and '0.0%' in line, line
    for name in ('B không tới được', 'Theo hướng', 'Tự xoay', 'Xoay quá nhanh'):
        assert len([x for x in lines if x.startswith(name)]) == 1, name
    assert marks['passed'] is False
    for key in ('gazebo', 'random', 'gazebo_detour', 'random_detour'):
        assert (marks[f'{key}_success'], marks[f'{key}_collision']) == (0, 0)
    assert marks['blocked_collision'] == 0


def spinner():
    """Mạng chỉ biết xoay tại chỗ, khoảng 1,6 rad/s."""
    w = np.zeros(policy.N_PARAMS)
    for wheel in range(3):
        w[policy.N_HIDDEN * (policy.N_INPUTS + 1) + (wheel + 1) * (policy.N_HIDDEN + 1) - 1] = 0.2
    return w


def test_turn_limit_is_for_training_only(train, robot, monkeypatch, tmp_path):
    limits, evaluate = [], sim.evaluate

    def spy(*args, max_turn=math.inf, **kwargs):
        limits.append(max_turn)
        return evaluate(*args, max_turn=max_turn, **kwargs)
    monkeypatch.setattr(sim, 'evaluate', spy)
    monkeypatch.setattr(sys, 'argv', ['train.py', *TINY, '--generations', '2',
                                      '--out', str(tmp_path)])
    train.evolve(train.parse_args(), robot)
    assert set(limits) == {sim.MAX_TURN}
    # Bài thi chạy như xe thật: xoay bao nhiêu vòng cũng phải đo đủ.
    marks = train.final_exam(spinner(), robot, 3)
    assert marks['turned_p95'] > 600 and not marks['passed']


def test_watch_stops_a_spinning_car(watch, tmp_path):
    policy.save(tmp_path / 'spinner.npz', spinner(), {})
    window = watch.Window(tmp_path / 'spinner.npz', seed=1)
    assert set(window.status) == {sim.GAVE_UP}
    assert window.length < 6


def test_shipped_champion_passes_the_exam(train, robot):
    champion, meta = policy.load(PKG / 'models' / 'champion.npz')
    seed = 1234
    assert meta['seed'] != seed       # đề thi khác với lúc train
    assert train.final_exam(champion, robot, seed)['passed'] is True


def graded(train, robot, success, turned=0.0, spinning=0.0):
    """Chấm kết quả giả; success(hướng, thứ tự) -> tới đích hay không."""
    runs = {}
    for key, n, options in (('gazebo', 600, dict(room=gazebo_room())), ('random', 600, {}),
                            ('blocked', 20, dict(blocked_goals=1.0))):
        tasks = sample(np.random.default_rng(0), n, robot, **options)
        direction = train.first_direction(tasks)
        ok = np.array([success(d, i) for i, d in enumerate(direction)]) & tasks.reachable
        zero = np.zeros((1, n))
        runs[key] = tasks, sim.Result(zero, ok[None], zero > 0, zero + 5, zero + turned, zero,
                                      zero + spinning)
    return train.grade(runs, robot)


def verdict(rows, name):
    (passed,) = [row.passed for row in rows if row.name.startswith(name)]
    return passed


def test_exam_finds_a_bad_direction(train, robot):
    rows, marks = graded(train, robot, lambda d, i: i % 50 != 0)
    assert all(row.passed for row in rows) and marks['passed'] is True
    rows, marks = graded(train, robot, lambda d, i: i % 5 != 0 if d == 2 else i % 50 != 0)
    assert verdict(rows, 'Theo hướng') is False and marks['passed'] is False


def test_exam_finds_too_much_turning(train, robot):
    rows, _ = graded(train, robot, lambda d, i: True, turned=math.radians(80), spinning=0.005)
    assert verdict(rows, 'Tự xoay') and verdict(rows, 'Xoay quá nhanh')
    rows, marks = graded(train, robot, lambda d, i: True, turned=math.radians(100), spinning=0.02)
    assert not verdict(rows, 'Tự xoay') and not verdict(rows, 'Xoay quá nhanh')
    assert marks['passed'] is False


def test_exam_measures_how_close_the_tightest_row_is(train, robot):
    _, marks = graded(train, robot, lambda d, i: True, turned=math.radians(80))
    assert marks['worst'] == pytest.approx(80 / 90) and marks['passed']
    _, marks = graded(train, robot, lambda d, i: True, turned=math.radians(80), spinning=0.02)
    assert marks['worst'] == pytest.approx(2) and not marks['passed']
    _, marks = graded(train, robot, lambda d, i: i % 10 != 0)    # tới đích 90%, phòng Gazebo cần 98%
    assert marks['worst'] == pytest.approx(5) and not marks['passed']


def test_training_returns_every_exam_winner(train, robot, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, 'argv', ['train.py', *TINY, '--generations', '11',
                                      '--out', str(tmp_path)])
    candidates = train.evolve(train.parse_args(), robot)
    assert 1 <= len(candidates) <= 3                             # thi ở thế hệ 0, 5, 10
    assert len({weights.tobytes() for _, weights, _ in candidates}) == len(candidates)
    best, weights, meta = max(candidates, key=lambda c: c[0])
    champion, saved = policy.load(tmp_path / 'champion.npz')
    assert (champion == weights).all() and saved == meta and meta['exam'] == best


def test_last_round_prefers_the_safest_not_the_luckiest(train, robot, straight):
    # Lúc train, mạng đâm thẳng này được điểm cao hơn nhờ may; vòng chung kết phải loại nó.
    good, _ = policy.load(PKG / 'models' / 'champion.npz')
    candidates = [(2.0, good, {'generation': 1}), (2.5, straight, {'generation': 2})]
    champion, meta = train.last_round(candidates, robot, seed=0)
    assert (champion == good).all() and meta == {'generation': 1}


def test_direction_is_counted_from_wheel_1(train, robot):
    s = sample(np.random.default_rng(0), 6, robot, room=make_room((-3, 3, -3, 3), [], []))
    for k in range(6):                # B lần lượt ở giữa bánh 1, rồi mỗi 60° theo chiều kim đồng hồ
        s.start[k] = 0.5, -0.5, 1.0
        angle = 1.0 + math.pi / 3 - k * math.pi / 3
        s.goal[k] = 0.5 + math.cos(angle), -0.5 + math.sin(angle)
    assert train.first_direction(s).tolist() == [0, 1, 2, 3, 4, 5]


# ==================== Cửa sổ xem ====================

def obstacles(s, i):
    return int((s.boxes[i, :, 2] > 0).sum() + (s.cyls[i, :, 2] > 0).sum())


def is_gazebo(s, i):
    return np.allclose(s.rooms[i], gazebo_room().bounds)


def test_watch_shows_the_training_rooms(watch, robot):
    for progress in (0.0, 1.0):
        s = watch.training_tasks(progress, np.random.default_rng(1), robot)
        assert len(s.goal) == 32
        assert any(is_gazebo(s, i) for i in range(32))
        rooms = {tuple(s.rooms[i]) for i in range(32) if not is_gazebo(s, i)}
        assert len(rooms) >= 15
        most = max(obstacles(s, i) for i in range(32) if not is_gazebo(s, i))
        assert most <= 4 if progress == 0 else most > 8


def test_watch_caption(watch, robot):
    s = watch.training_tasks(1.0, np.random.default_rng(1), robot)
    captions = [watch.caption(s, i, robot) for i in range(32)]
    for i, text in enumerate(captions):
        room = 'phòng Gazebo' if is_gazebo(s, i) else 'phòng ngẫu nhiên'
        assert text.startswith(f'{room}, {obstacles(s, i)} vật cản, ')
        assert text.endswith('B không tới được') != s.reachable[i]
    assert any(text.startswith('phòng Gazebo, 8 vật cản') for text in captions)
    for kind in ('đường trống', 'đường bị chắn', 'B không tới được'):
        assert any(text.endswith(kind) for text in captions)


@pytest.fixture
def window(watch, tmp_path):
    rng = np.random.default_rng(0)
    policy.save(tmp_path / 'champion.npz', rng.normal(size=policy.N_PARAMS), {'generation': 3})
    policy.save(tmp_path / 'latest.npz', rng.normal(size=(5, policy.N_PARAMS)),
                {'generation': 4, 'progress': 0.0})
    return watch.Window(tmp_path, seed=0)


def test_watch_fits_every_room(window):
    w, h = window.screen.get_size()
    for room in (make_room((-3, 3, -2.5, 2.5), [], []), gazebo_room()):
        window.room = room
        x0, x1, y0, y1 = room.bounds
        left, top = window.pixel(x0, y1)
        right, bottom = window.pixel(x1, y0)
        assert 0 <= left and right <= w and 60 <= top and bottom <= h
        assert (right - left) / (x1 - x0) == pytest.approx((bottom - top) / (y1 - y0))
        assert (left + right) / 2 == pytest.approx(w / 2)            # phòng nhỏ nằm giữa
        assert window.meters(*window.pixel(0.3, -0.7)) == pytest.approx((0.3, -0.7))
        scale = (right - left) / (x1 - x0)
        assert scale == window.scale


def press(watch, window, kind, **data):
    window.handle(watch.pygame.event.Event(kind, data))


def test_click_keeps_the_room(watch, window):
    pygame = watch.pygame
    seen = set()
    for _ in range(6):
        press(watch, window, pygame.KEYDOWN, key=pygame.K_SPACE)
        seen.add(tuple(window.room.bounds))
        room, goal = window.room, tuple(window.goal)
        x0, x1, y0, y1 = room.bounds
        rng = np.random.default_rng(1)
        while True:
            a = rng.uniform((x0, y0), (x1, y1))
            if clearance(room, *a) > 0.3 and math.dist(a, goal) > 0.3:
                break
        press(watch, window, pygame.MOUSEBUTTONDOWN, button=1, pos=window.pixel(*a))
        assert window.start[:2] == pytest.approx(a, abs=0.01)
        assert tuple(window.goal) == goal
        assert all(np.array_equal(p, q) for p, q in zip(window.room, room))
        window.new_round()                              # hết lượt: vẫn phòng và chỗ đã chọn
        assert window.start[:2] == pytest.approx(a, abs=0.01)
        assert all(np.array_equal(p, q) for p, q in zip(window.room, room))
    assert len(seen) >= 4                                # phím cách sang đề khác


def test_click_on_an_obstacle_is_refused(watch, window):
    window.show(sample(np.random.default_rng(0), 1, window.robot, room=gazebo_room()))
    before = window.start.copy()
    press(watch, window, watch.pygame.MOUSEBUTTONDOWN, button=1, pos=window.pixel(1.8, 1.6))
    assert np.array_equal(window.start, before)
    assert 'Chọn chỗ khác' in window.message


def test_single_network_is_shown_at_full_difficulty(watch, tmp_path):
    policy.save(tmp_path / 'one.npz', np.zeros(policy.N_PARAMS), {})
    window = watch.Window(tmp_path / 'one.npz', seed=0)
    assert max(obstacles(window.tasks, i) for i in range(32)) > 8
