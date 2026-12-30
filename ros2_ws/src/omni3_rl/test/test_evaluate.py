import math

import numpy as np
import pytest

from omni3_rl import policy, sim
from omni3_rl._numba import get_num_threads, set_num_threads
from omni3_rl.world import Scenarios, gazebo_room, make_room, sample

EMPTY = make_room((-3, 3, -3, 3), [], [])


def scenario(robot, room, start, goal, reachable=True, pose_delay=None):
    dyn = np.array(sim.nominal_dynamics(robot), float)
    if pose_delay is not None:
        dyn[8] = round(pose_delay / sim.DT)
    return Scenarios(*(np.array([v]) for v in (
        *room, np.array(start, float), np.array(goal, float), dyn, reachable)))


def constant(*u):
    """Mạng luôn ra đúng ba lệnh này, không nhìn gì."""
    w = np.zeros(policy.N_PARAMS)
    first = policy.N_HIDDEN * (policy.N_INPUTS + 1) + policy.N_HIDDEN
    w[first::policy.N_HIDDEN + 1] = np.arctanh(u)
    return w[None]


@pytest.fixture(scope='module')
def crowd():
    return np.random.default_rng(0).normal(0, 0.5, (40, policy.N_PARAMS))


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def test_same_seed_same_result(robot, crowd):
    s = sample(np.random.default_rng(1), 6, robot)
    a = sim.evaluate(crowd, s, robot, seed=3)
    assert all(column.shape == (40, 6) for column in a)
    assert same(a, sim.evaluate(crowd, s, robot, seed=3))
    threads = get_num_threads()
    set_num_threads(1)
    try:
        assert same(a, sim.evaluate(crowd, s, robot, seed=3))
    finally:
        set_num_threads(threads)
    assert not same(a, sim.evaluate(crowd, s, robot, seed=4))  # nhiễu lidar khác


def test_robots_do_not_affect_each_other(robot, crowd):
    s = sample(np.random.default_rng(1), 6, robot)
    together = sim.evaluate(crowd, s, robot, seed=3)
    for i in (0, 17, 39):
        alone = sim.evaluate(crowd[i:i + 1], s, robot, seed=3)
        assert np.array_equal(alone.fitness[0], together.fitness[i])


def test_arrives_from_any_heading(robot, straight):
    s = sample(np.random.default_rng(2), 50, robot, room=EMPTY)
    r = sim.evaluate(straight[None], s, robot)
    assert r.success.all() and not r.collision.any()
    distance = np.hypot(*(s.goal - s.start[:, :2]).T)
    assert (r.time[0] > (distance - 0.15) / 0.98).all() and (r.time[0] < 20).all()


def test_fitness_order(robot, straight):
    still = np.zeros(policy.N_PARAMS)
    behind_box = scenario(robot, gazebo_room(), (0.8, 1.6, 0.3), (2.6, 1.6))
    free = scenario(robot, gazebo_room(), (0, 0, 1.0), (1.0, 0.3))
    arrived = sim.evaluate(straight[None], free, robot)
    timeout = sim.evaluate(still[None], behind_box, robot)
    crashed = sim.evaluate(straight[None], behind_box, robot)
    assert (arrived.success.item(), timeout.success.item(), crashed.success.item()) == (1, 0, 0)
    assert (arrived.collision.item(), timeout.collision.item(), crashed.collision.item()) == (0, 0, 1)
    assert arrived.fitness.item() > timeout.fitness.item() > crashed.fitness.item()
    t = arrived.time.item()
    assert 2 + (1 - t / 20) - 0.2 < arrived.fitness.item() < 2 + (1 - t / 20)
    assert timeout.fitness.item() == pytest.approx(0, abs=1e-9)   # đứng yên: d_cuối = d_đầu
    # Xe chạm hộp khi tâm cách mặt hộp một hull_radius: đã đi 0.8 - hull của 1.8 m.
    went = (0.8 - robot.hull_radius) / 1.8
    assert crashed.fitness.item() == pytest.approx(-1 + 0.5 * went, abs=0.01)


def test_staying_close_to_obstacles_costs(robot):
    still = np.zeros((1, policy.N_PARAMS))
    near = scenario(robot, EMPTY, (3 - robot.hull_radius - 0.03, 0, 0), (0, 0))
    always_close = sim.penalty(1.0, 0.0, 0.0, 0.0)
    assert always_close == pytest.approx(0.4 * 0.3 / 0.7)
    assert sim.evaluate(still, near, robot).fitness.item() == pytest.approx(-always_close, abs=1e-9)


def test_unreachable_goal_rewards_not_crashing(robot, straight):
    s = scenario(robot, gazebo_room(), (0.8, 1.6, 0), (1.8, 1.6), reachable=False)
    pop = np.stack([np.zeros(policy.N_PARAMS), straight])
    assert sim.evaluate(pop, s, robot).fitness[:, 0].tolist() == [0, -1]


def test_arrived_always_beats_timeout():
    # Lúc train, lượt nào xoay quá MAX_TURN là dừng ở lần tính kế tiếp (0,1 s, dưới 8 rad/s).
    worst = sim.penalty(close=1.0, jerk=2.0, turned=sim.MAX_TURN + 0.8, fast=1.0)
    slowest = sim.score(sim.ARRIVED, 20.0, 0.1, worst, 20.0, True)
    luckiest = sim.score(sim.RUNNING, 20.0, 0.0, 0.0, 20.0, True)
    assert slowest > luckiest == pytest.approx(1.0)
    assert sim.score(sim.GAVE_UP, 12.0, 0.3, 0.1, 20.0, True) == \
        sim.score(sim.RUNNING, 20.0, 0.3, 0.1, 20.0, True) == pytest.approx(0.6)


def test_penalty_terms():
    def bent(total):                  # phạt nhỏ gần như giữ nguyên, phạt lớn tiến dần về 0,4
        return pytest.approx(0.4 * total / (0.4 + total))

    assert sim.penalty(0.0, 0.0, 0.0, 0.0) == 0
    assert sim.penalty(0.5, 0.0, 0.0, 0.0) == bent(0.15)
    assert sim.penalty(0.0, 0.5, 0.0, 0.0) == bent(0.1)
    assert sim.penalty(0.0, 0.0, 0.0, 0.5) == bent(0.25)
    assert sim.penalty(0.5, 0.5, 0.0, 0.5) == bent(0.5)
    assert sim.penalty(0.0, 0.0, math.pi / 2, 0.0) == pytest.approx(0.15)


@pytest.mark.parametrize('others', [(0.0, 0.0, 0.0), (0.5, 0.8, 1.0)])
def test_every_extra_turn_costs_the_same(others):
    # Từng chặn ở nửa vòng, nên đàn học kiểu vừa đi vừa xoay 5 vòng mỗi lượt mà không mất thêm điểm.
    close, jerk, fast = others
    costs = [sim.penalty(close, jerk, 2 * math.pi * turns, fast) for turns in range(7)]
    assert np.diff(costs) == pytest.approx(0.6)


def test_spinning_costs(robot):
    # Cả hai đứng nguyên một chỗ, chỉ khác là một xe tự xoay.
    s = scenario(robot, EMPTY, (0, 0, 0), (2, 0))
    still = sim.evaluate(np.zeros((1, policy.N_PARAMS)), s, robot)
    spinning = sim.evaluate(constant(0.2, 0.2, 0.2), s, robot)
    assert still.turned.item() == 0 and still.fitness.item() == pytest.approx(0, abs=1e-9)
    assert spinning.fitness.item() < -1
    poses, _ = sim.trace(constant(0.2, 0.2, 0.2), s, 0, robot)
    angle = np.abs(np.diff(poses[0, :, 2])).sum()
    assert angle > 12 and spinning.turned.item() == pytest.approx(angle, abs=1e-6)


def test_too_much_turning_ends_the_trip_only_when_asked(robot):
    s = scenario(robot, EMPTY, (0, 0, 0), (2, 0))
    spin = constant(0.2, 0.2, 0.2)
    free = sim.evaluate(spin, s, robot)
    limited = sim.evaluate(spin, s, robot, max_turn=sim.MAX_TURN)
    assert free.time.item() == pytest.approx(policy.STUCK_TIME, abs=0.11)
    assert limited.time.item() < 5
    assert sim.MAX_TURN < limited.turned.item() < sim.MAX_TURN + 0.8
    assert not limited.success.item() and not limited.collision.item()
    assert sim.trace(spin, s, 0, robot, max_turn=sim.MAX_TURN)[1].item() == sim.GAVE_UP


def test_fast_counts_speed_and_turning(robot):
    s = scenario(robot, EMPTY, (-2.5, 0, 0), (2.5, 0))
    for u, fast, spinning in [((0.4, -0.4, 0), 0, 0), ((0.8, -0.8, 0), 1, 0), ((0.4, 0.4, 0.4), 1, 1),
                              ((0.2, 0.2, 0.2), 0, 0)]:
        r = sim.evaluate(constant(*u), s, robot)
        # Lúc tăng tốc chưa tính là nhanh.
        assert r.fast.item() == pytest.approx(fast, abs=0.12), u
        assert r.spinning.item() == pytest.approx(spinning, abs=0.12), u


def test_pose_delay_is_applied(robot, monkeypatch):
    # Mạng chạy 0,39 m/s về +x và dừng khi THẤY còn cách B 0,5 m. Thấy trễ thì dừng trễ.
    monkeypatch.setattr(sim, 'POSE_NOISE', (0.0, 0.0))
    w = np.zeros(policy.N_PARAMS)
    w[policy.DISTANCE], w[policy.N_INPUTS] = 1000.0, -500.0      # nơ ron ẩn 0: ±1 quanh 0,5 m
    for output, sign in ((0, 1), (1, -1)):
        row = policy.N_HIDDEN * (policy.N_INPUTS + 1) + output * (policy.N_HIDDEN + 1)
        w[row] = w[row + policy.N_HIDDEN] = sign * np.arctanh(0.4) / 2
    stopped = []
    for delay in (0.0, 0.3):
        poses, _ = sim.trace(w[None], scenario(robot, EMPTY, (-1, 0, 0), (1, 0), pose_delay=delay),
                             0, robot)
        stopped.append(poses[0, -1, 0])
    assert 0.5 <= stopped[0] < 0.6
    assert stopped[1] - stopped[0] == pytest.approx(0.3 * 0.393, abs=0.01)


def test_pose_error_holds_still_during_a_trip(robot):
    # Trong Gazebo, xe đứng yên thì tọa độ lidar lệch 1-2 cm nhưng chỉ rung 1 mm. Nhiễu rung mạnh hơn
    # sẽ lắc lệnh nhỏ vượt vùng chết của động cơ, che mất chuyện xe thật kẹt lại.
    error = np.stack([sim._noise(robot, 0, trip, 200)[1] for trip in range(500)])
    metres, radians = sim.POSE_NOISE
    np.testing.assert_allclose(error.mean(axis=1).std(axis=0), [metres, metres, radians], rtol=0.1)
    shake = error.std(axis=1).mean(axis=0)
    assert np.all(shake < [0.001, 0.001, math.radians(0.1)]), shake


def test_gives_up_after_10s_without_progress(robot):
    s = scenario(robot, EMPTY, (-2.5, 0, 0), (2.5, 0))
    still = sim.evaluate(np.zeros((1, policy.N_PARAMS)), s, robot)
    assert still.time.item() == pytest.approx(10.0)
    assert not still.success.item() and not still.collision.item()
    assert sim.trace(np.zeros((1, policy.N_PARAMS)), s, 0, robot)[1].tolist() == [sim.GAVE_UP]
    # Chậm nhưng vẫn tới gần dần thì không được bỏ cuộc.
    slow = constant(0.15, -0.15, 0)
    assert sim.evaluate(slow, s, robot).time.item() == pytest.approx(20.0)
    assert sim.trace(slow, s, 0, robot)[1].tolist() == [sim.RUNNING]


def test_trace_shows_the_same_run(robot, straight):
    s = sample(np.random.default_rng(5), 8, robot)
    pop = np.stack([straight, np.zeros(policy.N_PARAMS)])
    result = sim.evaluate(pop, s, robot, seed=1)
    assert result.collision[0].any() and result.success[0].any()
    for i in range(8):
        poses, status = sim.trace(pop, s, i, robot, seconds=20.0, seed=1)
        assert poses.shape == (2, 201, 3)
        assert (status[0] == sim.ARRIVED) == result.success[0, i]
        assert (status[0] == sim.CRASHED) == result.collision[0, i]
        assert status[1] == sim.GAVE_UP
        assert (poses[:, 0] == s.start[i]).all()
        assert np.hypot(*(poses[1, -1, :2] - s.start[i, :2])) < 1e-9
        if status[0] == sim.ARRIVED:     # mạng chỉ biết tọa độ đo được, có trễ và sai số
            assert math.dist(poses[0, -1, :2], s.goal[i]) < 0.15
