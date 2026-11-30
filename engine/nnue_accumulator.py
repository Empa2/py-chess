"""Incremental updates for Bullet Chess768 accumulators.

Piece ids: WP WN WB WR WQ WK BP BN BB BR BQ BK (0..11).
Square ids: a1=0, h8=63. No move encoding assumptions.
"""
import numpy as np
from numba import njit

from engine.nnue import HIDDEN, feature_indices


@njit(inline="always")
def change_piece(acc, ft, piece, square, sign):
    """Add (sign=+1) or remove (sign=-1) a feature from both views."""
    fw, fb = feature_indices(piece, square)
    for j in range(HIDDEN):
        acc[0, j] += sign * np.int32(ft[fw, j])
        acc[1, j] += sign * np.int32(ft[fb, j])


@njit(cache=True)
def update_accumulator(prev, curr, ft, moving_piece, from_sq, to_sq,
                       captured_piece=-1, captured_sq=-1,
                       promotion_piece=-1, rook_from=-1, rook_to=-1):
    """Build next accumulator from previous; no board/move format dependency.

    captured_piece=-1 means no capture. For en passant pass captured_sq
    as pawn's actual square, not destination. Promotion_piece is new piece id.
    rook_from/rook_to supplied for castling; rook type inferred from mover.
    """
    for view in range(2):
        for j in range(HIDDEN):
            curr[view, j] = prev[view, j]

    change_piece(curr, ft, moving_piece, from_sq, -1)
    if captured_piece >= 0:
        change_piece(curr, ft, captured_piece, captured_sq, -1)
    added_piece = moving_piece if promotion_piece < 0 else promotion_piece
    change_piece(curr, ft, added_piece, to_sq, 1)

    if rook_from >= 0:
        rook_piece = (moving_piece // 6) * 6 + 3
        change_piece(curr, ft, rook_piece, rook_from, -1)
        change_piece(curr, ft, rook_piece, rook_to, 1)


@njit(cache=True, inline="always")
def update_accumulator_stack(stack, ply, ft, moving_piece, from_sq, to_sq,
                             captured_piece=-1, captured_sq=-1,
                             promotion_piece=-1, rook_from=-1, rook_to=-1):
    """Write stack[ply+1] from stack[ply]. Unmake = decrease ply."""
    update_accumulator(stack[ply], stack[ply+1], ft, moving_piece,
                       from_sq, to_sq, captured_piece, captured_sq,
                       promotion_piece, rook_from, rook_to)
