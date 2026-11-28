"""Numba-optimized bitboard utilities for chess.

Provides bit manipulation, population counting, bit scanning,
and bit extraction using 64-bit unsigned integers.
"""

import numpy as np
from numba import njit

# ============================================================
# CONSTANTS
# ============================================================

DEBRUIJN = np.uint64(0x03F79D71B4CB0A89)

LSB_LOOKUP = np.array(
    [
        0,
        1,
        48,
        2,
        57,
        49,
        28,
        3,
        61,
        58,
        50,
        42,
        38,
        29,
        17,
        4,
        62,
        55,
        59,
        36,
        53,
        51,
        43,
        22,
        45,
        39,
        33,
        30,
        24,
        18,
        12,
        5,
        63,
        47,
        56,
        27,
        60,
        41,
        37,
        16,
        54,
        35,
        52,
        21,
        44,
        32,
        23,
        11,
        46,
        26,
        40,
        15,
        34,
        20,
        31,
        10,
        25,
        14,
        19,
        9,
        13,
        8,
        7,
        6,
    ],
    dtype=np.uint8,
)

MSB_LOOKUP = np.array(
    [
        0,
        47,
        1,
        56,
        48,
        27,
        2,
        60,
        57,
        49,
        41,
        37,
        28,
        16,
        3,
        61,
        54,
        58,
        35,
        52,
        50,
        42,
        21,
        44,
        38,
        32,
        29,
        23,
        17,
        11,
        4,
        62,
        46,
        55,
        26,
        59,
        40,
        36,
        15,
        53,
        34,
        51,
        20,
        43,
        31,
        22,
        10,
        45,
        25,
        39,
        14,
        33,
        19,
        30,
        9,
        24,
        13,
        18,
        8,
        12,
        7,
        6,
        5,
        63,
    ],
    dtype=np.uint8,
)


# ============================================================
# BASIC BIT OPERATIONS
# ============================================================


@njit(inline="always")
def set_bit(bb, sq):
    """Set the bit at square sq."""
    return bb | (np.uint64(1) << sq)


@njit(inline="always")
def clear_bit(bb, sq):
    """Clear the bit at square sq."""
    return bb & ~(np.uint64(1) << sq)


@njit(inline="always")
def get_bit(bb, sq):
    """Return the bit value (0 or 1) at square sq."""
    return (bb >> sq) & np.uint64(1)


@njit(inline="always")
def pop_count(bb):
    """Count the number of set bits."""
    count = 0

    while bb != 0:
        bb &= bb - np.uint64(1)
        count += 1

    return count


@njit(inline="always")
def lsb(bb):
    """Return the index of the least significant set bit. Requires bb != 0."""
    isolated = bb & (np.uint64(0) - bb)
    index = (isolated * DEBRUIJN) >> np.uint64(58)

    return int(LSB_LOOKUP[index])


@njit(inline="always")
def msb(bb):
    """Return the index of the most significant set bit. Requires bb != 0."""
    bb |= bb >> 1
    bb |= bb >> 2
    bb |= bb >> 4
    bb |= bb >> 8
    bb |= bb >> 16
    bb |= bb >> 32

    index = (bb * DEBRUIJN) >> np.uint64(58)

    return int(MSB_LOOKUP[index])


@njit(inline="always")
def isolate_lsb(bb):
    """Return a bitboard containing only the least significant set bit."""
    return bb & (np.uint64(0) - bb)


@njit(inline="always")
def clear_lsb(bb):
    """Clear the least significant set bit. Requires bb != 0."""
    return bb & (bb - np.uint64(1))


@njit(inline="always")
def pop_lsb(bb):
    """Return the least significant bit index and remaining bitboard. Requires bb != 0."""
    sq = lsb(bb)
    return sq, clear_lsb(bb)
