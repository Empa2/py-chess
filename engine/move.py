"""Compact 16-bit move encoding: from(6) | to(6) | flag(4)."""
from numba import njit

QUIET, DOUBLE_PUSH, KING_CASTLE, QUEEN_CASTLE = 0, 1, 2, 3
CAPTURE, EN_PASSANT = 4, 5
PROMO_N, PROMO_B, PROMO_R, PROMO_Q = 8, 9, 10, 11
PROMO_N_CAPTURE, PROMO_B_CAPTURE, PROMO_R_CAPTURE, PROMO_Q_CAPTURE = 12, 13, 14, 15

@njit(inline='always')
def encode_move(source, target, flag=QUIET):
    return source | (target << 6) | (flag << 12)

@njit(inline='always')
def move_source(move):
    return move & 63

@njit(inline='always')
def move_target(move):
    return (move >> 6) & 63

@njit(inline='always')
def move_flag(move):
    return (move >> 12) & 15

@njit(inline='always')
def is_capture(move):
    f = move_flag(move)
    return f == CAPTURE or f == EN_PASSANT or f >= PROMO_N_CAPTURE

@njit(inline='always')
def is_promotion(move):
    return move_flag(move) >= PROMO_N

@njit(inline='always')
def promotion_piece(move):
    f = move_flag(move)
    return 0 if f < 8 else (f & 3) + 1  # N=1, B=2, R=3, Q=4

@njit(inline='always')
def is_castling(move):
    f = move_flag(move)
    return f == KING_CASTLE or f == QUEEN_CASTLE
