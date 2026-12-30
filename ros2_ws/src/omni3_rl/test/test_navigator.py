import math

import numpy as np
import pytest

from omni3_rl import policy, sim
from omni3_rl.navigator import ARRIVED, GAVE_UP, IDLE, MOVING, Navigator
from omni3_rl.world import make_room

STOP = (0.0, 0.0, 0.0)
RAYS = 90
NOTHING = [math.inf] * RAYS
STEP = 2 * math.pi / RAYS


class Car:
    """Xe trong mô phỏng nhẹ, phòng trống 6 x 6 m, do Navigator lái."""

    def __init__(self, navigator, robot):
        self.navigator, self.robot, self.time = navigator, robot, 0.0
        self.room = make_room((-3, 3, -3, 3), [], [])
        self.state = np.zeros(6)

    def tick(self):
        pose = tuple(self.state[:3])
        command = self.navigator.step(self.time, sim.scan(self.room, *pose, self.robot, n=RAYS),
                                      -math.pi, STEP, pose)
        for _ in range(sim.STEPS_PER_DECISION):
            sim._step(self.state, np.array(command.u or STOP),
                      np.array(sim.nominal_dynamics(self.robot), float),
                      sim.body_constants(self.robot))
        self.time += policy.PERIOD
        return command

    def run(self, seconds):
        return [self.tick() for _ in range(round(seconds / policy.PERIOD))]

    def distance(self, x, y):
        return math.dist(self.state[:2], (x, y))


@pytest.fixture
def navigator(straight, robot):
    return Navigator(straight, robot)


@pytest.fixture
def car(navigator, robot):
    return Car(navigator, robot)


def test_idle_until_goal(car):
    assert {tuple(c) for c in car.run(1.0)} == {(None, IDLE)}
    assert car.distance(0, 0) == 0


def test_goal_seen_from_the_car(straight, robot):
    def first_command(yaw, goal):
        navigator = Navigator(straight, robot)
        navigator.set_goal(*goal)
        return navigator.step(0.0, NOTHING, -math.pi, STEP, (0.0, 0.0, yaw)).u

    ahead = first_command(0.0, (1.0, 0.0))
    assert ahead[0] > 0.1 and ahead[1] < -0.1 and abs(ahead[2]) < 1e-6     # về phía lidar
    assert first_command(math.pi / 2, (0.0, 1.0)) == pytest.approx(ahead)
    assert first_command(math.pi / 2, (1.0, 0.0)) == pytest.approx(first_command(0.0, (0.0, -1.0)))
    assert first_command(math.pi / 2, (1.0, 0.0)) != pytest.approx(ahead, abs=0.05)


def test_arrives_and_stays_stopped(car, navigator):
    navigator.set_goal(1.5, 1.0)
    commands = car.run(12.0)
    states = [c.state for c in commands]
    end = states.index(ARRIVED)
    assert set(states[:end]) == {MOVING} and set(states[end:]) == {ARRIVED}
    assert commands[end].u == STOP                                 # dừng một lần rồi im
    assert {c.u for c in commands[end + 1:]} == {None}
    assert car.distance(1.5, 1.0) < 0.15


def test_goal_at_current_position_arrives_at_once(car, navigator):
    car.run(0.5)
    navigator.set_goal(0.02, 0.0)
    assert car.tick() == (STOP, ARRIVED)


def test_new_goal_replaces_old_one_midway(car, navigator):
    navigator.set_goal(2.0, 0.0)
    car.run(2.0)
    assert 0.3 < car.state[0] < 1.8
    navigator.set_goal(*car.state[:2])
    assert car.tick().state == MOVING                  # đang chạy nhanh: chưa tính là tới
    navigator.set_goal(0.0, 1.5)
    assert car.run(15.0)[-1].state == ARRIVED
    assert car.distance(0.0, 1.5) < 0.15


def test_finished_trip_can_be_followed_by_another(car, navigator):
    for goal in [(1.0, 0.0), (0.0, 0.0)]:
        navigator.set_goal(*goal)
        assert navigator.state == MOVING
        assert car.run(12.0)[-1].state == ARRIVED
        assert car.distance(*goal) < 0.15


def test_gives_up_when_not_getting_closer(robot):
    navigator = Navigator(np.zeros(policy.N_PARAMS), robot)        # mạng luôn ra 0: xe đứng yên
    navigator.set_goal(1.0, 0.0)

    def step(now):
        return navigator.step(now, NOTHING, -math.pi, STEP, (0.0, 0.0, 0.0))

    assert {step(0.1 * i).state for i in range(61)} == {MOVING}    # 6 s
    navigator.halt()                                               # mất tín hiệu 30 s: không tính
    ended = [step(36 + 0.1 * i) for i in range(60)]
    first = [c.state for c in ended].index(GAVE_UP)
    assert first * 0.1 == pytest.approx(4.0, abs=0.21)
    assert ended[first].u == STOP and {c.u for c in ended[first + 1:]} == {None}


def test_halt_forgets_the_last_command(car, navigator, straight, robot):
    navigator.set_goal(2.0, 0.0)
    car.run(1.0)
    assert max(map(abs, navigator.last)) > 0.1
    navigator.halt()
    assert navigator.last == STOP and navigator.state == MOVING


def test_rejects_a_whole_population(straight, robot):
    with pytest.raises(ValueError, match='một mạng'):
        Navigator(np.stack([straight, straight]), robot)
