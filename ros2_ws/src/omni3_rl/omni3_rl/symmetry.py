"""Gen dùng chung theo đối xứng của xe: train ít gen hơn, mạng xuất ra vẫn đủ 699 trọng số.

Xe có 3 bánh giống nhau, cách đều nhau. Xoay cả thế giới quanh xe 120° thì lệnh đúng cũng chỉ đổi chỗ
giữa 3 bánh; soi gương qua trục một bánh thì đổi chỗ hai bánh kia và đổi chiều quay cả ba. Ép mạng luôn
như vậy thì học né một phía là biết né mọi phía, và đường trống thì xe không có cớ gì để tự xoay.
Bánh nào đẩy xe đi đâu thì mạng vẫn phải tự học.
"""
import numpy as np

from omni3_rl.policy import N_HIDDEN, N_PARAMS, N_SECTORS

# (số lần xoay 120°, có soi gương trước không)
MOVES = [(turn, mirror) for mirror in (False, True) for turn in range(3)]

# Nơ ron ẩn chia nhóm: 6 con là 6 hình ảnh của một con bất kỳ; 3 con thì mỗi con nhìn đều hai bên trục
# một bánh.
GROUPS = (6, 6, 6, 3, 3)
assert sum(GROUPS) == N_HIDDEN

# Mỗi hàm dưới đây trả về (vị trí mới, dấu) của từng phần tử sau một phép trong MOVES.


def _join(*parts):
    starts = np.cumsum([0] + [len(to) for to, _ in parts])
    return (np.concatenate([to + start for (to, _), start in zip(parts, starts)]),
            np.concatenate([sign for _, sign in parts]))


def _wheels(turn, mirror, sign_in_mirror):
    i = np.arange(3)
    return ((-i if mirror else i) + turn) % 3, np.full(3, sign_in_mirror if mirror else 1)


def _alone():
    return np.zeros(1, int), np.ones(1, int)


def _inputs(turn, mirror):
    i = np.arange(N_SECTORS)
    sectors = ((-i if mirror else i) + turn * N_SECTORS // 3) % N_SECTORS, np.ones(N_SECTORS, int)
    return _join(sectors, _alone(), _wheels(turn, mirror, 1), _wheels(turn, mirror, -1),
                 _alone())               # hướng, khoảng cách, phía của B, lệnh vừa gửi, bias


def _hidden(turn, mirror):
    three = _wheels(turn, mirror, 1)
    # 6 con: 3 con đầu rồi 3 con soi gương của chúng; soi gương thì hai nửa đổi chỗ.
    first, second = (3, 0) if mirror else (0, 3)
    six = np.concatenate([three[0] + first, three[0] + second]), np.ones(6, int)
    kinds = {6: six, 3: three}
    return _join(*(kinds[size] for size in GROUPS))


def _weights(turn, mirror):
    """Trọng số nối hai nơ ron thì đi theo cả hai đầu."""
    def layer(after, before):
        return ((after[0][:, None] * len(before[0]) + before[0]).ravel(),
                np.outer(after[1], before[1]).ravel())
    hidden = _hidden(turn, mirror)
    return _join(layer(hidden, _inputs(turn, mirror)),
                 layer(_wheels(turn, mirror, -1), _join(hidden, _alone())))


def _share():
    """(gen của từng trọng số, dấu, số gen). Trọng số bị ép bằng chính số đối của nó thì dấu là 0."""
    moves = [_weights(*move) for move in MOVES]
    gene, sign, count = np.full(N_PARAMS, -1), np.zeros(N_PARAMS, int), 0
    for k in range(N_PARAMS):
        if gene[k] >= 0:
            continue
        to, signs = np.array([(to[k], signs[k]) for to, signs in moves]).T
        gene[to] = count
        if (signs[to == k] == 1).all():
            sign[to] = signs
            count += 1
    gene[sign == 0] = 0
    return gene, sign, count


_GENE, _SIGN, N_GENES = _share()


def weights(genes):
    """[..., N_GENES] -> [..., N_PARAMS]"""
    return genes[..., _GENE] * _SIGN
