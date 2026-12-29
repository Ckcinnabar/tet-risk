"""Random numbers and the 7-bag.

32-bit xorshift whose intermediates fit in int64, so TypeScript can reproduce it bit for bit.
The state is an int64 array of length 1.
"""

import numpy as np
from numba import njit

MASK = 0xFFFFFFFF
_GARBAGE_SALT = 0xA750AE35


def _mix(x):
    for _ in range(2):
        x = ((x >> 16) ^ x) * 0x45D9F3B & MASK
    return (x >> 16) ^ x or 0x6D2B79F5  # xorshift state must not be 0


def piece_state(seed):
    return np.array([_mix(seed)], dtype=np.int64)


def garbage_state(seed):
    return np.array([_mix(seed ^ _GARBAGE_SALT)], dtype=np.int64)


@njit(cache=True)
def rand_below(state, n):
    x = state[0]
    x ^= (x << 13) & MASK
    x ^= x >> 17
    x ^= (x << 5) & MASK
    state[0] = x
    return (x * n) >> 32


@njit(cache=True)
def fill_bag(queue, start, state):
    """Write one shuffled bag to queue[start:start+7]."""
    for i in range(7):
        queue[start + i] = i
    for i in range(6, 0, -1):
        j = rand_below(state, i + 1)
        a = queue[start + i]
        queue[start + i] = queue[start + j]
        queue[start + j] = a
