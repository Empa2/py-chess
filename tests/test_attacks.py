
"""Tests for precomputed chess piece attack tables."""

import numpy as np
import pytest

from engine import attacks as A
from engine import constants as C


KNIGHT_OFFSETS = [
    (1, 2), (2, 1), (2, -1), (1, -2),
    (-1, -2), (-2, -1), (-2, 1), (-1, 2),
]

KING_OFFSETS = [
    (1, 0), (-1, 0), (0, 1), (0, -1),
    (1, 1), (1, -1), (-1, 1), (-1, -1),
]

WHITE_PAWN_OFFSETS = [(1, -1), (1, 1)]
BLACK_PAWN_OFFSETS = [(-1, -1), (-1, 1)]


def reference_attacks(sq, offsets):
    """Calculate attacks using board coordinates."""
    rank, file = divmod(sq, 8)
    attacks = 0

    for dr, df in offsets:
        r = rank + dr
        f = file + df

        if 0 <= r < 8 and 0 <= f < 8:
            attacks |= 1 << (r * 8 + f)

    return attacks


@pytest.mark.parametrize("sq", range(64))
def test_knight_attacks(sq):
    """Verify knight attacks on every square."""
    expected = reference_attacks(sq, KNIGHT_OFFSETS)

    assert int(A.compute_knight_attacks(sq)) == expected
    assert int(A.KNIGHT_ATTACKS[sq]) == expected


@pytest.mark.parametrize("sq", range(64))
def test_king_attacks(sq):
    """Verify king attacks on every square."""
    expected = reference_attacks(sq, KING_OFFSETS)

    assert int(A.compute_king_attacks(sq)) == expected
    assert int(A.KING_ATTACKS[sq]) == expected


@pytest.mark.parametrize("sq", range(64))
def test_white_pawn_attacks(sq):
    """Verify white pawn attacks on every square."""
    expected = reference_attacks(sq, WHITE_PAWN_OFFSETS)

    assert int(A.compute_white_pawn_attacks(sq)) == expected
    assert int(A.PAWN_ATTACKS[C.WHITE, sq]) == expected


@pytest.mark.parametrize("sq", range(64))
def test_black_pawn_attacks(sq):
    """Verify black pawn attacks on every square."""
    expected = reference_attacks(sq, BLACK_PAWN_OFFSETS)

    assert int(A.compute_black_pawn_attacks(sq)) == expected
    assert int(A.PAWN_ATTACKS[C.BLACK, sq]) == expected


def test_attack_table_shapes():
    """Verify lookup table dimensions and data types."""
    assert A.KNIGHT_ATTACKS.shape == (64,)
    assert A.KING_ATTACKS.shape == (64,)
    assert A.PAWN_ATTACKS.shape == (2, 64)

    assert A.KNIGHT_ATTACKS.dtype == np.uint64
    assert A.KING_ATTACKS.dtype == np.uint64
    assert A.PAWN_ATTACKS.dtype == np.uint64
