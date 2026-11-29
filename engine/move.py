
from numba import njit


# ============================================================
# MOVE FLAGS (4 bits)
# ============================================================

QUIET = 0
DOUBLE_PUSH = 1
KING_CASTLE = 2
QUEEN_CASTLE = 3
CAPTURE = 4
EN_PASSANT = 5

# Promotions without capture
PROMO_N = 8
PROMO_B = 9
PROMO_R = 10
PROMO_Q = 11

# Promotions with capture
PROMO_N_CAPTURE = 12
PROMO_B_CAPTURE = 13
PROMO_R_CAPTURE = 14
PROMO_Q_CAPTURE = 15


# ============================================================
# MOVE ENCODING (16 bits)
#
# bits:
#  0 -  5   source
#  6 - 11   target
# 12 - 15   flag
# ============================================================

@njit(inline="always")
def encode_move(source, target, flag=QUIET):
    return (
        source
        | (target << 6)
        | (flag << 12)
    )


@njit(inline="always")
def move_source(move):
    return move & 0x3F


@njit(inline="always")
def move_target(move):
    return (move >> 6) & 0x3F


@njit(inline="always")
def move_flag(move):
    return (move >> 12) & 0xF


# ============================================================
# MOVE PROPERTIES
# ============================================================

@njit(inline="always")
def is_capture(move):
    flag = move_flag(move)

    return (
        flag == CAPTURE
        or flag == EN_PASSANT
        or flag >= PROMO_N_CAPTURE
    )


@njit(inline="always")
def is_promotion(move):
    return move_flag(move) >= PROMO_N


@njit(inline="always")
def promotion_piece(move):
    """
    Returns:
        0 = no promotion
        1 = knight
        2 = bishop
        3 = rook
        4 = queen
    """
    flag = move_flag(move)

    if flag < PROMO_N:
        return 0

    return (flag & 3) + 1


@njit(inline="always")
def is_castling(move):
    flag = move_flag(move)

    return (
        flag == KING_CASTLE
        or flag == QUEEN_CASTLE
    )
