"""Conservative, read-only reconstruction of a TT-backed PV prefix.

This is not a dedicated PV table: selective search and TT replacement can
truncate the line. Never use a reconstructed line to influence search.
"""
import numpy as np

from .board import load_fen, SIDE, CASTLING, EN_PASSANT, HALFMOVE
from .make_move import make_move
from .movegen import generate_moves
from .tt_reference import (KEYS, DEPTHS, MOVES, FLAGS, SCORES, AGES, GENERATION,
                 TT_EXACT, WAYS, score_from_tt)
from .zobrist import compute_hash


def extract_pv(fen, root_move, root_score, depth, tt):
    """Return encoded legal moves, starting with the completed root move.

    Subsequent entries must be exact, from the current iteration, deep
    enough and score-consistent (including mate-distance normalization).
    Replay uses independent board/undo buffers; the TT is never modified.
    """
    if not root_move or depth <= 0:
        return ()
    pieces, occupancy, state = load_fen(fen)
    moves = np.empty(256, dtype=np.uint16)
    undo = np.empty((1, 6), dtype=np.int32)
    generation = int(tt[GENERATION][0])
    seen = set()
    line = []
    for ply in range(depth):
        key = int(compute_hash(pieces, state[SIDE], state[CASTLING], state[EN_PASSANT]))
        if key in seen or (ply and state[HALFMOVE] >= 100):
            break
        seen.add(key)
        if ply == 0:
            move = int(root_move)
        else:
            move = 0
            bucket = key & (tt[KEYS].shape[0] - 1)
            expected = root_score if ply % 2 == 0 else -root_score
            for way in range(WAYS):
                slot = (bucket, way)
                if (int(tt[KEYS][slot]) == key
                    and int(tt[DEPTHS][slot]) >= depth - ply
                    and int(tt[FLAGS][slot]) == TT_EXACT
                    and int(tt[AGES][slot]) == generation
                    and int(score_from_tt(int(tt[SCORES][slot]), ply)) == expected):
                    move = int(tt[MOVES][slot])
                    break
        if not move:
            break
        count = int(generate_moves(pieces, occupancy, state, moves))
        if not np.any(moves[:count] == move):
            break
        if not make_move(pieces, occupancy, state, np.uint16(move), undo, 0):
            break  # Only the private replay board was modified.
        line.append(move)
    return tuple(line)
