import sys

from numba import njit


def test_python_and_numba():
    @njit
    def total(n):
        s = 0
        for i in range(n):
            s += i
        return s

    assert sys.version_info[:2] == (3, 12)
    assert total(10) == 45
