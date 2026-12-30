"""Thuật toán di truyền: chọn lọc, lai, đột biến. Không dùng lan truyền ngược."""
import numpy as np

from omni3_rl.symmetry import N_GENES

ELITES = 12                       # số con tốt nhất giữ nguyên
TOURNAMENT = 4
MUTATION_RATE = 0.3               # phần gen bị đột biến


def mutation_sigma(progress):
    return max(0.02, 0.15 * 0.985 ** (300 * progress))


def first_generation(size, rng):
    return rng.normal(0, 0.5, (size, N_GENES))


def next_generation(pop, fitness, progress, rng):
    """progress: phần đã train xong, 0 tới 1. fitness: một số cho mỗi cá thể. Cá thể có điểm nan hoặc inf không được chọn."""
    ranked = np.argsort(-np.where(np.isfinite(fitness), fitness, -np.inf), kind='stable')
    ranked = ranked[:np.count_nonzero(np.isfinite(fitness))]
    if not len(ranked):
        raise ValueError('Không cá thể nào có điểm hợp lệ')
    elites = pop[ranked[:ELITES]]
    children = len(pop) - len(elites)

    # Giải đấu: rút ngẫu nhiên 4 con, con hạng cao nhất làm cha mẹ.
    parents = ranked[rng.integers(len(ranked), size=(2, children, TOURNAMENT)).min(axis=2)]
    from_first = rng.random((children, pop.shape[1])) < 0.5
    born = np.where(from_first, pop[parents[0]], pop[parents[1]])
    mutated = rng.random(born.shape) < MUTATION_RATE
    born += mutated * rng.normal(0, mutation_sigma(progress), born.shape)
    return np.concatenate([elites, born])
