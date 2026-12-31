import numpy as np
import pytest

from omni3_rl import sim
from omni3_rl.symmetry import N_GENES, weights
from omni3_rl.world import make_room, sample
from reinforcement_learning import ga


def test_decode_is_the_homework_formula():
    pop = np.random.default_rng(0).integers(0, 10, (3, N_GENES, 10))
    number = int(''.join(map(str, pop[1, 2])))
    assert ga.decode(pop)[1, 2] == pytest.approx(-4 + number / (10**10 - 1) * 8, abs=1e-9)
    assert (ga.decode(np.zeros((1, 1, 10))), ga.decode(np.full((1, 1, 10), 9))) == (-4, 4)


def test_encode_undoes_decode_and_clips():
    values = np.random.default_rng(0).uniform(-4, 4, (50, N_GENES))
    assert ga.decode(ga.encode(values)) == pytest.approx(values, abs=1e-9)
    assert ga.encode(np.array([-9.0, 9.0])).tolist() == [[0] * 10, [9] * 10]


def test_first_generation_is_small():
    pop = ga.pop_init(256, np.random.default_rng(0))
    assert pop.shape == (256, N_GENES, 10) and pop.min() >= 0 and pop.max() <= 9
    assert ga.decode(pop).std() == pytest.approx(0.5, rel=0.03)


def test_parents_win_a_tournament_of_four():
    fitness = np.arange(64.0)
    chosen = ga.selection(fitness, 4000, np.random.default_rng(0))
    assert chosen.shape == (2, 4000)
    assert fitness[chosen].mean() == pytest.approx(50.7, abs=1)      # chọn bừa thì được 31,5


def test_crossover_keeps_every_weight_whole():
    a, b = np.full((52, N_GENES, 10), 3), np.full((52, N_GENES, 10), 7)
    child = ga.crossover(a, b, np.random.default_rng(0))
    assert (child == child[..., :1]).all()
    assert (child[..., 0] == 3).mean(axis=1) == pytest.approx(0.5, abs=0.2)


def test_mutation_spares_the_first_digits():
    zeros = np.zeros((400, N_GENES, 10), np.int8)
    for progress, first, second in [(0, 0.005, 0.08), (0.5, 0.0025, 0.04), (1, 0, 0)]:
        rates = ga.mutation_rates(progress)
        assert rates == pytest.approx([first, second] + [0.1] * 8)
        changed = (ga.mutation(zeros, rates, np.random.default_rng(1)) != 0).mean(axis=(0, 1))
        assert changed == pytest.approx(rates * 0.9, abs=0.006)      # 1/10 số lần rút trúng số cũ
    assert not zeros.any()                                           # không sửa đàn đưa vào


def test_elites_survive_unchanged():
    rng = np.random.default_rng(0)
    pop, fitness = ga.pop_init(64, rng), rng.normal(size=64)
    new = ga.next_generation(pop, fitness, 0, rng)
    assert new.shape == pop.shape == (64, N_GENES, 10)
    best = np.argsort(-fitness)[:12]
    assert np.array_equal(new[:12], pop[best])
    assert not any((child == parent).all() for child in new[12:] for parent in pop)


def test_non_finite_fitness_never_selected():
    pop = ga.pop_init(64, np.random.default_rng(3))
    fitness = np.full(64, np.nan)
    fitness[1::3] = np.inf
    fitness[[5, 9]] = [-3.0, -4.0]
    assert set(ga.selection(fitness, 500, np.random.default_rng(3)).ravel()) == {5, 9}
    new = ga.next_generation(pop, fitness, 1.0, np.random.default_rng(3))
    assert new.shape == pop.shape
    assert np.array_equal(new[:2], pop[[5, 9]])
    with pytest.raises(ValueError):
        ga.next_generation(pop, np.full(64, np.nan), 0, np.random.default_rng(3))


def test_learns_quickly(robot):
    rng = np.random.default_rng(0)
    empty = make_room((-2.5, 2.5, -2, 2), [], [])
    pop = ga.pop_init(64, rng)
    for generation in range(40):
        s = sample(rng, 8, robot, room=empty)
        crowd = weights(ga.decode(pop))
        fitness = sim.evaluate(crowd, s, robot, seed=generation).fitness.mean(axis=1)
        champion = crowd[np.argmax(fitness)]
        pop = ga.next_generation(pop, fitness, generation / 39, rng)
    exam = sample(np.random.default_rng(99), 200, robot, room=empty)
    assert sim.evaluate(champion[None], exam, robot).success.mean() >= 0.8
