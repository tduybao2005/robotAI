"""Nạp numba an toàn.

Gói coverage 7.4 của Ubuntu 24.04 thiếu coverage.types.Tracer nên `import numba` bị lỗi. Numba chỉ
dùng coverage để đo độ phủ code; giấu nó đi trong lúc nạp thì numba tự bỏ qua phần đó.
"""
import sys

_hidden = {name: sys.modules.pop(name) for name in list(sys.modules)
           if name == 'coverage' or name.startswith('coverage.')}
sys.modules['coverage'] = None
try:
    from numba import get_num_threads, njit, parallel_chunksize, prange, set_num_threads
finally:
    del sys.modules['coverage']
    sys.modules.update(_hidden)

__all__ = ['get_num_threads', 'njit', 'parallel_chunksize', 'prange', 'set_num_threads']
