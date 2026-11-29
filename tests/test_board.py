"""Tests for FEN I/O, board utilities, and JIT integration."""
import numpy as np
import pytest
from numba import njit

from engine import board as B
from engine import constants as C


@pytest.mark.parametrize("fen", [
    B.START_FEN,
    "8/8/8/3k4/8/4K3/8/8 b - - 7 32",
    "r3k2r/ppp2ppp/2n5/3pP3/8/2N5/PPP2PPP/R3K2R w KQkq d6 0 12",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
])
def test_roundtrip(fen):
    pieces, occupancy, state = B.load_fen(fen)
    assert B.board_to_fen(pieces, occupancy, state) == fen
    assert B.validate_position(pieces, occupancy, state)
    assert pieces.shape == (12,) and pieces.dtype == np.uint64
    assert occupancy.shape == (3,) and occupancy.dtype == np.uint64
    assert state.shape == (5,) and state.dtype == np.int32


def test_starting_position():
    pieces, occ, state = B.load_fen(B.START_FEN)
    assert int(occ[C.WHITE]) == 0xFFFF
    assert int(occ[C.BLACK]) == 0xFFFF000000000000
    assert int(occ[C.BOTH]) == int(occ[C.WHITE] | occ[C.BLACK])
    assert B.get_piece_at(pieces, 0) == C.WR
    assert B.get_piece_at(pieces, 4) == C.WK
    assert B.get_piece_at(pieces, 60) == C.BK
    assert B.get_piece_at(pieces, 28) == -1
    assert tuple(state) == (C.WHITE, 15, -1, 0, 1)


def test_recompute_occupancy():
    pieces, occupancy, state = B.load_fen(B.START_FEN)
    occupancy[:] = 0
    with pytest.raises(ValueError, match="Occupancy"):
        B.validate_position(pieces, occupancy, state)
    B.update_occupancy(pieces, occupancy)
    assert B.validate_position(pieces, occupancy, state)


@pytest.mark.parametrize("fen", [
    "8/8/8/8/8/8/8/8 w - - 0 1",             # Missing kings
    "9/8/8/8/8/8/8/4K2k w - - 0 1",          # Invalid character
    "8/8/8/8/8/8/8/4K2k w - - 0",            # Missing field
    "8/8/8/8/8/8/8/4K2k x - - 0 1",          # Invalid side
    "8/8/8/8/8/8/8/4K2k w KK - 0 1",         # Duplicate right
    "8/8/8/8/8/8/8/4K2k w - d3 0 1",         # EP inconsistent with side
    "8/8/8/8/8/8/8/4K2k w - - -1 1",         # Negative halfmove
    "8/8/8/8/8/8/8/4K2k w - - 0 0",          # Fullmove must be >= 1
    "8/8/8/8/8/8/8/4K2k w - - 0 2147483648",# Counter overflow
])
def test_invalid_fens(fen):
    with pytest.raises(ValueError):
        B.load_fen(fen)


def test_overlap_detection():
    pieces, occupancy, state = B.load_fen(B.START_FEN)
    pieces[C.WN] |= pieces[C.WR] & np.uint64(1)
    B.update_occupancy(pieces, occupancy)
    with pytest.raises(ValueError, match="overlap"):
        B.validate_position(pieces, occupancy, state)


@njit
def compiled_board_checks(pieces, occupancy):
    return (B.get_piece_at(pieces, 63) == C.BR
            and B.get_piece_at(pieces, 4) == C.WK
            and occupancy[C.BOTH] != np.uint64(0))


def test_numba_integration():
    pieces, occupancy, state = B.load_fen(B.START_FEN)
    assert compiled_board_checks(pieces, occupancy)
