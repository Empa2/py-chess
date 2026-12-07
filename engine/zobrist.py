"""Numba-compatible, deterministic incremental Zobrist hashing.

Hash identity: pieces, side, castling rights, and *pseudo-legal* en-passant
availability (adjacent pawn and correct captured pawn). Pinned-EP legality
is NOT checked; see README before using the key for exact repetition claims.

The hash is stored in a mutable np.uint64[1]. The search's undo_hash is
np.uint64[MAX_PLY]. Hashed make reuses the decoded moving and captured piece IDs.
"""
import random
import numpy as np
from numba import njit
from .config import USE_NRT

from . import constants as C
from . import move as M
from .bitboard import lsb
from .board import SIDE, CASTLING, EN_PASSANT
from .make_move import make_move, unmake_move, _find_piece, _make_move_known
from .attacks import PAWN_ATTACKS

_rng = random.Random(0xC0FFEE)
PIECE_KEYS = np.array([[_rng.getrandbits(64) for _ in range(64)] for _ in range(12)], dtype=np.uint64)
SIDE_KEY = np.uint64(_rng.getrandbits(64))
CASTLING_KEYS = np.array([_rng.getrandbits(64) for _ in range(16)], dtype=np.uint64)
EN_PASSANT_KEYS = np.array([_rng.getrandbits(64) for _ in range(8)], dtype=np.uint64)


from .workspace import HASH_KEY_OFFSET, UNDO_HASH_OFFSET
from .make_move import _make_move_known_packed, unmake_move_packed, _find_captured_packed

@njit(inline="always")
def _ep_key(pieces, side, ep):
    """Hash EP iff a geometric EP capture exists, with captured pawn present."""
    if ep < 0:
        return np.uint64(0)
    captured_sq = ep - 8 if side == C.WHITE else ep + 8
    if captured_sq < 0 or captured_sq >= 64:
        return np.uint64(0)
    pawn = C.WP if side == C.WHITE else C.BP
    victim = C.BP if side == C.WHITE else C.WP
    if (pieces[victim] & (np.uint64(1) << captured_sq)) == 0:
        return np.uint64(0)
    if (PAWN_ATTACKS[1 - side, ep] & pieces[pawn]) == 0:
        return np.uint64(0)
    return EN_PASSANT_KEYS[ep & 7]


@njit(cache=True)
def compute_hash(pieces, side, castling, en_passant):
    h = np.uint64(0)
    for piece in range(12):
        bb = pieces[piece]
        while bb != 0:
            sq = lsb(bb)
            h ^= PIECE_KEYS[piece, sq]
            bb &= bb - np.uint64(1)
    if side == C.BLACK:
        h ^= SIDE_KEY
    h ^= CASTLING_KEYS[castling]
    h ^= _ep_key(pieces, side, en_passant)
    return h


@njit(inline="always")
def null_move_hash(board, old_key, old_side, old_ep):
    """Hash after a null move clears EP and flips the side to move.

    Use the pre-null side and EP square to remove exactly the EP component
    present in old_key. Pieces and castling rights remain unchanged.
    """
    return old_key ^ SIDE_KEY ^ _ep_key(board, old_side, old_ep)


@njit(inline="always")
def xor_piece(h, piece, square):
    return h ^ PIECE_KEYS[piece, square]


@njit(inline="always")
def xor_side(h):
    return h ^ SIDE_KEY


@njit(cache=True, _nrt=USE_NRT)
def make_move_hashed(pieces, occupancy, state, move, undo, undo_hash, hash_key, ply):
    """Move and incrementally hash it. Caller MUST unmake, even if illegal."""
    side = state[SIDE]
    fr = M.move_source(move)
    to = M.move_target(move)
    flag = M.move_flag(move)
    piece = _find_piece(pieces, fr, side)
    if piece < 0:
        raise ValueError("No piece at source")
    cap_sq = to
    if flag == M.EN_PASSANT:
        cap_sq = to - 8 if side == C.WHITE else to + 8
    captured = _find_piece(pieces, cap_sq, 1 - side)
    h = hash_key[0]
    undo_hash[ply] = h

    # Remove position-dependent EP/castling contributions before the move.
    h ^= _ep_key(pieces, side, state[EN_PASSANT])
    h ^= CASTLING_KEYS[state[CASTLING]]
    h ^= PIECE_KEYS[piece, fr]
    if captured >= 0:
        h ^= PIECE_KEYS[captured, cap_sq]

    # If castling, also move rook in hash.
    if flag == M.KING_CASTLE or flag == M.QUEEN_CASTLE:
        rook = C.WR if side == C.WHITE else C.BR
        if flag == M.KING_CASTLE:
            rf = 7 if side == C.WHITE else 63
            rt = 5 if side == C.WHITE else 61
        else:
            rf = 0 if side == C.WHITE else 56
            rt = 3 if side == C.WHITE else 59
        h ^= PIECE_KEYS[rook, rf] ^ PIECE_KEYS[rook, rt]

    promotion = M.promotion_piece(move)
    placed = side * 6 + promotion if promotion else piece
    h ^= PIECE_KEYS[placed, to]

    legal = _make_move_known(pieces, occupancy, state, move, undo, ply, piece, captured)
    h ^= SIDE_KEY
    h ^= CASTLING_KEYS[state[CASTLING]]
    h ^= _ep_key(pieces, state[SIDE], state[EN_PASSANT])
    hash_key[0] = h
    return legal


@njit(cache=True, _nrt=USE_NRT)
def unmake_move_hashed(pieces, occupancy, state, move, undo, undo_hash, hash_key, ply):
    unmake_move(pieces, occupancy, state, move, undo, ply)
    hash_key[0] = undo_hash[ply]


# Packed search hash workspace kernels.

@njit(cache=True, _nrt=USE_NRT)
def make_move_hashed_packed(board, state, move, workspace_i32, workspace_u64, ply):
    """Move and incrementally hash it. Caller MUST unmake, even if illegal."""
    side = state[SIDE]
    fr = M.move_source(move)
    to = M.move_target(move)
    flag = M.move_flag(move)
    piece = _find_piece(board, fr, side)
    if piece < 0:
        raise ValueError("No piece at source")
    cap_sq = to
    if flag == M.EN_PASSANT:
        cap_sq = to - 8 if side == C.WHITE else to + 8
    captured = _find_captured_packed(board, cap_sq, 1 - side)
    h = workspace_u64[HASH_KEY_OFFSET]
    workspace_u64[UNDO_HASH_OFFSET + ply] = h

    # Remove position-dependent EP/castling contributions before the move.
    h ^= _ep_key(board, side, state[EN_PASSANT])
    h ^= CASTLING_KEYS[state[CASTLING]]
    h ^= PIECE_KEYS[piece, fr]
    if captured >= 0:
        h ^= PIECE_KEYS[captured, cap_sq]

    # If castling, also move rook in hash.
    if flag == M.KING_CASTLE or flag == M.QUEEN_CASTLE:
        rook = C.WR if side == C.WHITE else C.BR
        if flag == M.KING_CASTLE:
            rf = 7 if side == C.WHITE else 63
            rt = 5 if side == C.WHITE else 61
        else:
            rf = 0 if side == C.WHITE else 56
            rt = 3 if side == C.WHITE else 59
        h ^= PIECE_KEYS[rook, rf] ^ PIECE_KEYS[rook, rt]

    promotion = M.promotion_piece(move)
    placed = side * 6 + promotion if promotion else piece
    h ^= PIECE_KEYS[placed, to]

    legal = _make_move_known_packed(board, state, move, workspace_i32, ply, piece, captured)
    h ^= SIDE_KEY
    h ^= CASTLING_KEYS[state[CASTLING]]
    h ^= _ep_key(board, state[SIDE], state[EN_PASSANT])
    workspace_u64[HASH_KEY_OFFSET] = h
    return legal


@njit(cache=True, _nrt=USE_NRT)
def unmake_move_hashed_packed(board, state, move, workspace_i32, workspace_u64, ply):
    unmake_move_packed(board, state, move, workspace_i32, ply)
    workspace_u64[HASH_KEY_OFFSET] = workspace_u64[UNDO_HASH_OFFSET + ply]
