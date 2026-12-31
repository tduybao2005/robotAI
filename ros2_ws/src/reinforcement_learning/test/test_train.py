import csv
import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from omni3_rl import policy, sim, symmetry
from omni3_rl.world import Room, line_clearance

PKG = Path(__file__).resolve().parents[1]
TINY = ['--pop', '32', '--scenarios', '4']
THREADS = min(4, os.cpu_count())  # nhiều test chạy cùng lúc, đừng để chúng tranh nhau hết nhân


def start(*args, cwd):
    path = os.pathsep.join([str(PKG), os.environ.get('PYTHONPATH', '')])
    return subprocess.Popen([sys.executable, str(PKG / 'scripts' / 'train.py'),
                             '--threads', str(THREADS), *map(str, args)], cwd=cwd,
                            env={**os.environ, 'PYTHONPATH': path}, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def run(*args, cwd):
    process = start(*args, cwd=cwd)
    out, err = process.communicate(timeout=120)
    return process.returncode, out, err


@pytest.fixture(scope='module')
def program():
    spec = importlib.util.spec_from_file_location('train_digits', PKG / 'scripts' / 'train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('progress, detours', [(0, 21), (1, 49)])
def test_tasks_have_more_unreachable_goals(program, robot, progress, detours):
    tasks = program.tasks_for(np.random.default_rng(0), 100, robot, progress)
    assert np.count_nonzero(~tasks.reachable) == 30
    # 70 đề còn lại vẫn khó dần như omni3_rl: đường bị chắn từ 30% lên 70%.
    blocked = [line_clearance(Room(*place), a[:2], b) < robot.hull_radius for *place, a, b in
               zip(tasks.rooms, tasks.boxes, tasks.cyls, tasks.start, tasks.goal)]
    assert np.count_nonzero(np.array(blocked) & tasks.reachable) == detours


def test_trains_on_those_tasks_but_keeps_the_old_exam(program, robot, tmp_path, monkeypatch):
    seen, evaluate = [], sim.evaluate

    def spy(crowd, tasks, *args, **kwargs):
        seen.append((len(tasks.goal), np.count_nonzero(~tasks.reachable)))
        return evaluate(crowd, tasks, *args, **kwargs)

    monkeypatch.setattr(sim, 'evaluate', spy)
    program.evolve(SimpleNamespace(seed=0, pop=16, scenarios=20, generations=1, out=tmp_path), robot)
    assert seen == [(20, 6), (300, 45)]                  # đề train 30%, đề thi vẫn 15%


def test_short_run_writes_outputs(tmp_path):
    folder = tmp_path / 'run'
    code, out, err = run(*TINY, '--generations', 6, '--out', folder, cwd=tmp_path)
    assert code == 0, err
    assert {p.name for p in folder.iterdir()} == {'latest.npz', 'champion.npz', 'log.csv'}
    weights, meta = policy.load(folder / 'champion.npz')
    assert weights.shape == (699,) and np.isfinite(weights).all()
    assert meta['digits'] == 10
    assert {'generation', 'seed', 'exam', 'gazebo_success', 'passed'} <= meta.keys()
    crowd, latest = policy.load(folder / 'latest.npz')
    assert crowd.shape == (32, 699)
    assert latest == {'generation': 5, 'progress': 1.0}
    # Mọi con trong đàn đều viết lại được bằng 119 gen, và gen nào cũng nằm trong khoảng mã hóa được.
    each = symmetry.weights(np.eye(symmetry.N_GENES))
    genes = np.linalg.lstsq(each.T, crowd.T, rcond=None)[0].T
    assert genes.shape == (32, 119) and symmetry.weights(genes) == pytest.approx(crowd)
    assert np.abs(genes).max() <= 4 + 1e-9
    header, *rows = csv.reader(open(folder / 'log.csv'))
    assert ','.join(header) == 'generation,best,mean,exam,exam_success,seconds'
    assert [int(row[0]) for row in rows] == list(range(6))
    assert 'Phòng Gazebo' in out


def test_refuses_to_overwrite_a_champion(tmp_path):
    champion = tmp_path / 'champion.npz'
    champion.write_bytes(b'mang cua lan train truoc')
    code, _, err = run(*TINY, '--generations', 1, '--out', tmp_path, cwd=tmp_path)
    assert code != 0 and 'champion.npz' in err
    assert champion.read_bytes() == b'mang cua lan train truoc'
    assert list(tmp_path.iterdir()) == [champion]


@pytest.mark.parametrize('generations, moment', [(100000, 'Thế hệ 3/'), (6, 'Vòng chung kết')])
def test_ctrl_c_keeps_champion(tmp_path, generations, moment):
    # Dừng lúc đang train, và dừng lúc đã train xong nhưng còn đang chấm.
    process = start(*TINY, '--generations', generations, '--out', tmp_path, cwd=tmp_path)
    try:
        for line in process.stdout:
            if line.startswith(moment):
                break
        time.sleep(0.2)
        process.send_signal(signal.SIGINT)
        out, err = process.communicate(timeout=60)
    finally:
        process.kill()
    assert process.returncode == 0, err
    assert 'Traceback' not in err
    assert 'Ctrl+C' in out and 'champion.npz' in out
    assert policy.load(tmp_path / 'champion.npz')[0].shape == (policy.N_PARAMS,)


def test_population_must_exceed_the_elites(tmp_path):
    code, _, err = run('--pop', 12, '--out', tmp_path / 'run', cwd=tmp_path)
    # Dòng usage của argparse lúc nào cũng có --pop, nên phải tìm đúng câu báo lỗi.
    assert code != 0 and '--pop > 12' in err
    assert not (tmp_path / 'run').exists()
