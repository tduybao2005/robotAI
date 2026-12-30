import math

import numpy as np
import pytest

from omni3_rl import policy, sim
from omni3_rl._numba import get_num_threads, set_num_threads
from omni3_rl.world import Scenarios, gazebo_room, make_room, sample

EMPTY = make_room((-3, 3, -3, 3), [], [])


def scenario(robot, room, start, goal, reachable=True):
    return Scenarios(*(np.array([v]) for v in (
        *room, np.array(start, float), np.array(goal, float),
        np.array(sim.nominal_dynamics(robot), float), reachable)))


@pytest.fixture(scope='module')
def crowd():
    return np.random.default_rng(0).normal(0, 0.5, (40, policy.N_PARAMS))


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def test_same_seed_same_result(robot, crowd):
    s = sample(np.random.default_rng(1), 6, robot)
    a = sim.evaluate(crowd, s, robot, seed=3)
    assert a.fitness.shape == a.success.shape == a.collision.shape == a.time.shape == (40, 6)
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
    assert (r.time[0] > (distance - 0.1) / 0.5).all() and (r.time[0] < 20).all()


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
    assert 2 + (1 - t / 20) - 0.05 < arrived.fitness.item() <= 2 + (1 - t / 20)
    assert timeout.fitness.item() == pytest.approx(0, abs=1e-9)   # đứng yên: d_cuối = d_đầu
    # Xe chạm hộp khi tâm cách mặt hộp một hull_radius: đã đi 0.8 - hull của 1.8 m.
    went = (0.8 - robot.hull_radius) / 1.8
    assert crashed.fitness.item() == pytest.approx(-1 + 0.5 * went, abs=0.01)


def test_staying_close_to_obstacles_costs(robot):
    still = np.zeros((1, policy.N_PARAMS))
    near = scenario(robot, EMPTY, (3 - robot.hull_radius - 0.03, 0, 0), (0, 0))
    assert sim.evaluate(still, near, robot).fitness.item() == pytest.approx(-0.3, abs=1e-9)


def test_unreachable_goal_rewards_not_crashing(robot, straight):
    s = scenario(robot, gazebo_room(), (0.8, 1.6, 0), (1.8, 1.6), reachable=False)
    pop = np.stack([np.zeros(policy.N_PARAMS), straight])
    assert sim.evaluate(pop, s, robot).fitness[:, 0].tolist() == [0, -1]


def test_trace_shows_the_same_run(robot, straight):
    s = sample(np.random.default_rng(5), 8, robot)
    pop = np.stack([straight, np.zeros(policy.N_PARAMS)])
    result = sim.evaluate(pop, s, robot, seed=1)
    assert result.collision[0].any() and result.success[0].any()
    for i in range(8):
        poses, status = sim.trace(pop, s, i, robot, seconds=20.0, seed=1)
        assert poses.shape == (2, 201, 3)
        assert status.tolist() == [1 if result.success[0, i] else 2 if result.collision[0, i] else 0,
                                   0]
        assert (poses[:, 0] == s.start[i]).all()
        assert np.hypot(*(poses[1, -1, :2] - s.start[i, :2])) < 1e-9
        if status[0] == 1:
            assert math.dist(poses[0, -1, :2], s.goal[i]) < 0.10
