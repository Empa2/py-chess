"""Precomputed pawn, knight and king attack masks (LERF indexing)."""
import numpy as np
from . import constants as C

def _mask(sq, offsets):
    r, f = divmod(sq, 8)
    result = 0
    for dr, df in offsets:
        rr, ff = r + dr, f + df
        if 0 <= rr < 8 and 0 <= ff < 8:
            result |= 1 << (rr * 8 + ff)
    return np.uint64(result)

_knight = ((1,2),(2,1),(2,-1),(1,-2),(-1,-2),(-2,-1),(-2,1),(-1,2))
_king = ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1))
KNIGHT_ATTACKS = np.array([_mask(s, _knight) for s in range(64)], dtype=np.uint64)
KING_ATTACKS = np.array([_mask(s, _king) for s in range(64)], dtype=np.uint64)
PAWN_ATTACKS = np.zeros((2,64), dtype=np.uint64)
for sq in range(64):
    PAWN_ATTACKS[C.WHITE, sq] = _mask(sq, ((1,-1),(1,1)))
    PAWN_ATTACKS[C.BLACK, sq] = _mask(sq, ((-1,-1),(-1,1)))
