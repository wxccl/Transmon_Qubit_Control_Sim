from fractions import Fraction
import numpy as np


def frequency_hz(fd_ghz):
    exact = Fraction(str(fd_ghz)) * 1_000_000_000
    if exact.denominator != 1:
        raise ValueError("Frequency must be supplied as an integer number of Hz")
    return exact.numerator


def phase_counts(fd_ghz, stop_ns=6000, phase_count=8):
    cycles = Fraction(str(stop_ns)) * frequency_hz(fd_ghz) / 1_000_000_000

    def ceiling(x):
        return -(-x.numerator // x.denominator)

    return np.array(
        [max(0, ceiling(cycles - Fraction(i, phase_count))) for i in range(phase_count)],
        dtype=np.int64,
    )
