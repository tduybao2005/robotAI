import csv
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from omni3_rl import policy
from omni3_rl.world import sample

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


def test_describe_does_not_train(tmp_path):
    code, out, err = run('--describe', cwd=tmp_path)
    assert code == 0, err
    assert out.strip() == policy.describe()
    assert list(tmp_path.iterdir()) == []


def test_short_run_writes_outputs(tmp_path):
    code, out, err = run(*TINY, '--generations', 6, '--out', tmp_path / 'run', cwd=tmp_path)
    assert code == 0, err
    assert {p.name for p in (tmp_path / 'run').iterdir()} == \
        {'latest.npz', 'champion.npz', 'log.csv'}
    weights, meta = policy.load(tmp_path / 'run' / 'champion.npz')
    assert weights.shape == (policy.N_PARAMS,) and np.isfinite(weights).all()
    assert {'generation', 'seed', 'gazebo_success', 'random_success'} <= meta.keys()
    assert policy.load(tmp_path / 'run' / 'latest.npz')[0].shape == (32, policy.N_PARAMS)
    rows = list(csv.DictReader(open(tmp_path / 'run' / 'log.csv')))
    assert [int(r['generation']) for r in rows] == list(range(6))
    assert all(float(r['best']) >= float(r['mean']) for r in rows)
    assert 'Phòng Gazebo' in out and 'Phòng ngẫu nhiên' in out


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
    policy.save(tmp_path / 'latest.npz', rng.normal(size=(20, policy.N_PARAMS)), {'generation': 4})
    process = start('watch.py', tmp_path if whole_run else tmp_path / 'champion.npz',
                    '--screenshot', tmp_path / 'shot.png', cwd=tmp_path, SDL_VIDEODRIVER='dummy')
    out, err = process.communicate(timeout=60)
    assert process.returncode == 0, err
    assert (tmp_path / 'shot.png').stat().st_size > 5000


def test_exam_can_leave_out_the_gazebo_room(robot):
    s = sample(np.random.default_rng(0), 200, robot, gazebo_share=0.0)
    assert not any(np.allclose(r, [-2, 3, -1.5, 2.5]) for r in s.rooms)
