import numpy as np

from . import constants as C


# ============================================================
# KNIGHT ATTACKS
# ============================================================

def compute_knight_attacks(square):
    bb = 1 << square

    attacks  = (bb & int(C.NOT_AB)) << 6
    attacks |= (bb & int(C.NOT_A))  << 15
    attacks |= (bb & int(C.NOT_H))  << 17
    attacks |= (bb & int(C.NOT_GH)) << 10

    attacks |= (bb & int(C.NOT_GH)) >> 6
    attacks |= (bb & int(C.NOT_H))  >> 15
    attacks |= (bb & int(C.NOT_A))  >> 17
    attacks |= (bb & int(C.NOT_AB)) >> 10

    return np.uint64(attacks & C.MASK64)


# ============================================================
# KING ATTACKS
# ============================================================

def compute_king_attacks(square):
    bb = 1 << square

    attacks  = bb << 8
    attacks |= bb >> 8

    attacks |= (bb & int(C.NOT_H)) << 1
    attacks |= (bb & int(C.NOT_A)) >> 1

    attacks |= (bb & int(C.NOT_H)) << 9
    attacks |= (bb & int(C.NOT_A)) << 7

    attacks |= (bb & int(C.NOT_H)) >> 7
    attacks |= (bb & int(C.NOT_A)) >> 9

    return np.uint64(attacks & C.MASK64)


# ============================================================
# PAWN ATTACKS
# ============================================================

def compute_white_pawn_attacks(square):
    bb = 1 << square

    attacks = (
        ((bb & int(C.NOT_A)) << 7) |
        ((bb & int(C.NOT_H)) << 9)
    )

    return np.uint64(attacks & C.MASK64)


def compute_black_pawn_attacks(square):
    bb = 1 << square

    attacks = (
        ((bb & int(C.NOT_A)) >> 9) |
        ((bb & int(C.NOT_H)) >> 7)
    )

    return np.uint64(attacks)


# ============================================================
# PRECOMPUTED ATTACK TABLES
# ============================================================

KNIGHT_ATTACKS = np.array([
    compute_knight_attacks(sq)
    for sq in range(64)
], dtype=np.uint64)


KING_ATTACKS = np.array([
    compute_king_attacks(sq)
    for sq in range(64)
], dtype=np.uint64)


PAWN_ATTACKS = np.zeros((2, 64), dtype=np.uint64)

for sq in range(64):
    PAWN_ATTACKS[C.WHITE, sq] = compute_white_pawn_attacks(sq)
    PAWN_ATTACKS[C.BLACK, sq] = compute_black_pawn_attacks(sq)
