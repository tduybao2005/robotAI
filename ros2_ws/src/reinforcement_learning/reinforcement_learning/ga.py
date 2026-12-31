"""Thuật toán di truyền trong bài tập btap1_GA_2.py: mỗi trọng số là 10 chữ số, chỉnh lại cho omni3.

Giữ như bài tập: 10 chữ số mỗi trọng số, công thức decode, đột biến thay một chữ số bằng chữ số ngẫu
nhiên, giữ lại nguyên vẹn vài con tốt nhất.

Đã đổi, vì bản đúng như bài tập không học được bài này:
- Khoảng giá trị -4 tới 4 thay cho -2 tới 2: mạng tốt cần trọng số lớn hơn 2.
- Mỗi con là 119 gen dùng chung theo đối xứng của xe (omni3_rl.symmetry), không phải 699 trọng số.
- Đàn đầu mã hóa từ số nhỏ, không phải chữ số ngẫu nhiên: trọng số lớn quá thì khó học.
- Chọn cha mẹ bằng giải đấu 4 con thay cho bánh xe roulette, vốn phân biệt con giỏi con dở quá yếu.
- Lai theo từng trọng số trọn vẹn, không cắt chuỗi chữ số ở giữa một trọng số.
- Hai chữ số đầu ít đột biến và giảm dần tới 0: đổi chữ số đầu là đổi trọng số tới 7,2.

Đàn là mảng int8 [số con, N_GENES, N_DIGITS], chữ số có giá trị lớn nhất đứng trước.
"""
import numpy as np

from omni3_rl.symmetry import N_GENES

N_DIGITS = 10
LIMIT = 4.0                       # trọng số nằm trong [-LIMIT, LIMIT]
ELITISM = 12                      # số con tốt nhất giữ nguyên
TOURNAMENT = 4
FIRST_SPREAD = 0.5                # độ lệch chuẩn của trọng số trong đàn đầu

_PLACES = 10 ** np.arange(N_DIGITS - 1, -1, -1, dtype=np.int64)
_LARGEST = 10**N_DIGITS - 1


def encode(values):
    """[...] -> chữ số [..., N_DIGITS]. Số ngoài ±LIMIT bị cắt về ±LIMIT."""
    share = (np.clip(values, -LIMIT, LIMIT) + LIMIT) / (2 * LIMIT)
    number = np.rint(share * _LARGEST).astype(np.int64)
    return (number[..., None] // _PLACES % 10).astype(np.int8)


def decode(pop):
    """Chữ số [..., N_DIGITS] -> trọng số [...]: 0000000000 là -LIMIT, 9999999999 là LIMIT."""
    return -LIMIT + pop @ _PLACES.astype(float) / _LARGEST * 2 * LIMIT


def pop_init(pop_size, rng):
    return encode(rng.normal(0, FIRST_SPREAD, (pop_size, N_GENES)))


def _ranked(fitness):
    """Chỉ số các con từ giỏi nhất tới dở nhất, bỏ con có điểm nan hoặc inf."""
    valid = np.flatnonzero(np.isfinite(fitness))
    if not len(valid):
        raise ValueError('Không cá thể nào có điểm hợp lệ')
    return valid[np.argsort(-fitness[valid], kind='stable')]


def selection(fitness, children, rng):
    """Chỉ số [2, children] của cha và mẹ. Rút ngẫu nhiên 4 con, con giỏi nhất được chọn."""
    ranked = _ranked(fitness)
    return ranked[rng.integers(len(ranked), size=(2, children, TOURNAMENT)).min(axis=2)]


def crossover(fathers, mothers, rng):
    """Mỗi trọng số của con lấy trọn 10 chữ số của cha hoặc của mẹ."""
    from_father = rng.random(fathers.shape[:-1]) < 0.5
    return np.where(from_father[..., None], fathers, mothers)


def mutation_rates(progress):
    """Xác suất đột biến của từng chữ số. progress: phần đã train xong, 0 tới 1."""
    return np.array([0.005 * (1 - progress), 0.08 * (1 - progress)] + [0.1] * (N_DIGITS - 2))


def mutation(pop, rates, rng):
    mutated = rng.random(pop.shape) < rates
    return np.where(mutated, rng.integers(0, 10, pop.shape, dtype=pop.dtype), pop)


def next_generation(pop, fitness, progress, rng):
    """fitness: một số cho mỗi con. Con được giữ lại đứng đầu đàn mới và không bị đột biến."""
    elites = pop[_ranked(fitness)[:ELITISM]]
    fathers, mothers = selection(fitness, len(pop) - len(elites), rng)
    children = crossover(pop[fathers], pop[mothers], rng)
    return np.concatenate([elites, mutation(children, mutation_rates(progress), rng)])
