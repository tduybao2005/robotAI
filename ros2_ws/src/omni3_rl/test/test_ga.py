import numpy as np
import pytest

from omni3_rl import ga, sim
from omni3_rl.symmetry import N_GENES, weights
from omni3_rl.world import make_room, sample


def test_elites_survive_unchanged():
    rng = np.random.default_rng(0)
    pop, fitness = ga.first_generation(64, rng), rng.normal(size=64)
    new = ga.next_generation(pop, fitness, 0, rng)
    assert new.shape == pop.shape == (64, N_GENES)
    best = np.argsort(-fitness)[:12]
    assert np.array_equal(new[:12], pop[best])
    assert not any((child == parent).all() for child in new[12:] for parent in pop)


def test_children_mix_two_parents():
    # Hai loại cha mẹ 0 và 100; đột biến nhỏ nên gen con vẫn nhận ra được nguồn.
    pop = np.tile([[0.0], [100.0]], (32, 1)) * np.ones(N_GENES)
    children = ga.next_generation(pop, np.zeros(64), 1.0, np.random.default_rng(1))[12:]
    share = (children > 50).mean(axis=1)
    mixed = share[(share > 0) & (share < 1)]
    assert len(mixed) > 10 and mixed == pytest.approx(0.5, abs=0.15)


def test_mutation_shrinks_with_progress():
    pop = np.zeros((64, N_GENES))
    for progress, sigma in [(0.0, 0.15), (0.1, 0.0953), (1.0, 0.02)]:
        children = ga.next_generation(pop, np.zeros(64), progress, np.random.default_rng(2))[12:]
        changed = children != 0
        assert changed.mean() == pytest.approx(0.3, abs=0.02)
        assert children[changed].std() == pytest.approx(sigma, rel=0.05)


def test_non_finite_fitness_never_selected():
    pop = np.repeat(np.arange(64.0)[:, None] * 100, N_GENES, axis=1)
    fitness = np.full(64, np.nan)
    fitness[1::3] = np.inf
    fitness[[5, 9]] = [-3.0, -4.0]
    new = ga.next_generation(pop, fitness, 1.0, np.random.default_rng(3))
    assert set(np.round(new / 100).ravel()) == {5, 9}
    with pytest.raises(ValueError):
        ga.next_generation(pop, np.full(64, np.nan), 0, np.random.default_rng(3))


def test_learns_quickly(robot):
    rng = np.random.default_rng(0)
    empty = make_room((-2.5, 2.5, -2, 2), [], [])
    pop = ga.first_generation(64, rng)
    for generation in range(40):
        s = sample(rng, 8, robot, room=empty)
        fitness = sim.evaluate(weights(pop), s, robot, seed=generation).fitness.mean(axis=1)
        champion = pop[np.argmax(fitness)]
        pop = ga.next_generation(pop, fitness, generation / 39, rng)
    exam = sample(np.random.default_rng(99), 200, robot, room=empty)
    assert sim.evaluate(weights(champion[None]), exam, robot).success.mean() >= 0.8
