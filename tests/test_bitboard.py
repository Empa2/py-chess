
"""Tests for bitboard operations and bit scanning."""

import numpy as np
import pytest

from engine import bitboard as BB


@pytest.mark.parametrize("sq", range(64))
def test_single_bits(sq):
    """Verify bit operations for every square."""
    bb = np.uint64(BB.set_bit(np.uint64(0), sq))
    expected = 1 << sq

    assert int(bb) == expected
    assert int(BB.get_bit(bb, sq)) == 1
    assert BB.pop_count(bb) == 1

    assert BB.lsb(bb) == sq
    assert BB.msb(bb) == sq

    assert int(BB.isolate_lsb(bb)) == expected
    assert int(BB.clear_lsb(bb)) == 0
    assert BB.pop_lsb(bb) == (sq, np.uint64(0))

    assert int(BB.clear_bit(bb, sq)) == 0


def test_empty_bitboard():
    """Verify operations on an empty bitboard."""
    bb = np.uint64(0)

    assert BB.pop_count(bb) == 0
    assert int(BB.isolate_lsb(bb)) == 0

    for sq in range(64):
        assert int(BB.get_bit(bb, sq)) == 0
        assert int(BB.clear_bit(bb, sq)) == 0


def test_full_bitboard():
    """Verify operations on a fully occupied bitboard."""
    bb = np.uint64(0xFFFFFFFFFFFFFFFF)

    assert BB.pop_count(bb) == 64
    assert BB.lsb(bb) == 0
    assert BB.msb(bb) == 63

    assert int(BB.isolate_lsb(bb)) == 1
    assert int(BB.clear_lsb(bb)) == (1 << 64) - 2


def test_random_bitboards():
    """Compare bit operations against Python reference results."""
    rng = np.random.default_rng(42)

    for _ in range(1000):
        bb = rng.integers(0, 2**64, dtype=np.uint64)
        value = int(bb)

        assert BB.pop_count(bb) == value.bit_count()
        assert int(BB.isolate_lsb(bb)) == (value & -value)

        if value == 0:
            continue

        expected_lsb = (value & -value).bit_length() - 1
        expected_msb = value.bit_length() - 1
        remaining = value & (value - 1)

        assert BB.lsb(bb) == expected_lsb
        assert BB.msb(bb) == expected_msb
        assert int(BB.clear_lsb(bb)) == remaining

        sq, new_bb = BB.pop_lsb(bb)

        assert sq == expected_lsb
        assert int(new_bb) == remaining


def test_set_clear_multiple_bits():
    """Verify setting and clearing multiple squares."""
    bb = np.uint64(0)
    squares = [0, 7, 18, 36, 55, 63]

    for sq in squares:
        bb = BB.set_bit(bb, sq)

    assert BB.pop_count(bb) == len(squares)

    for sq in squares:
        assert int(BB.get_bit(bb, sq)) == 1

    for sq in squares:
        bb = BB.clear_bit(bb, sq)

    assert int(bb) == 0
