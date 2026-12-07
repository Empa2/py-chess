"""In-place make/unmake for pseudo-legal moves, Numba-compatible.

undo = np.empty((MAX_PLY, 7), dtype=np.int32)
Per ply: captured piece index, previous state[0..4], original moving piece.
Legacy 6-column buffers remain supported.

make_move always updates the board and returns whether own king remains safe.
The caller MUST unmake the move, even if make_move returned False.
"""
import numpy as np
from numba import njit
from .config import USE_NRT
from . import constants as C
from . import move as M
from .board import SIDE, CASTLING, EN_PASSANT, HALFMOVE, FULLMOVE
from .movegen import in_check

from .board import WHITE_OCC, BOTH_OCC
from .workspace import UNDO_OFFSET, UNDO_WIDTH

@njit(inline='always')
def _find_piece(pieces, square, side):
    mask = np.uint64(1) << square
    for p in range(side*6, side*6+6):
        if pieces[p] & mask:
            return p
    return -1

@njit(inline='always')
def _remove(pieces, occ, piece, square):
    mask = np.uint64(1) << square
    pieces[piece] &= ~mask
    occ[piece // 6] &= ~mask
    occ[C.BOTH] &= ~mask

@njit(inline='always')
def _add(pieces, occ, piece, square):
    mask = np.uint64(1) << square
    pieces[piece] |= mask
    occ[piece // 6] |= mask
    occ[C.BOTH] |= mask

@njit(cache=True, _nrt=USE_NRT)
def make_move(pieces, occupancy, state, move, undo, ply):
    """Apply pseudo-legal move; return True if king safe. Always unmake after probing."""
    side = state[SIDE]
    enemy_side = 1-side
    fr, to, flag = M.move_source(move), M.move_target(move), M.move_flag(move)
    piece = _find_piece(pieces, fr, side)
    if piece < 0:
        raise ValueError('No moving piece on source square')
    captured_sq = to
    if flag == M.EN_PASSANT:
        captured_sq = to - 8 if side == C.WHITE else to + 8
    captured = _find_piece(pieces, captured_sq, enemy_side)
    return _make_move_known(pieces, occupancy, state, move, undo, ply, piece, captured)

@njit(inline='always')
def _make_move_known(pieces, occupancy, state, move, undo, ply, piece, captured):
    """Apply a move whose original moving/captured piece IDs are known."""
    side = state[SIDE]
    enemy_side = 1-side
    fr, to, flag = M.move_source(move), M.move_target(move), M.move_flag(move)
    captured_sq = to
    if flag == M.EN_PASSANT:
        captured_sq = to - 8 if side == C.WHITE else to + 8
    if flag == M.EN_PASSANT and captured != (C.BP if side == C.WHITE else C.WP):
        raise ValueError('Invalid en passant: no opponent pawn')
    if captured == (C.BK if side == C.WHITE else C.WK):
        raise ValueError('Cannot capture opponent king')
    undo[ply, 0] = captured
    if undo.shape[1] >= 7:
        undo[ply, 6] = piece
    for i in range(5):
        undo[ply, i+1] = state[i]

    _remove(pieces, occupancy, piece, fr)
    if captured >= 0:
        _remove(pieces, occupancy, captured, captured_sq)
    if flag == M.KING_CASTLE or flag == M.QUEEN_CASTLE:
        rook = C.WR if side == C.WHITE else C.BR
        rf = (7 if side == C.WHITE else 63) if flag == M.KING_CASTLE else (0 if side == C.WHITE else 56)
        rt = (5 if side == C.WHITE else 61) if flag == M.KING_CASTLE else (3 if side == C.WHITE else 59)
        _remove(pieces, occupancy, rook, rf)
        _add(pieces, occupancy, rook, rt)
    promotion = M.promotion_piece(move)
    # Promotion IDs: N=1, B=2, R=3, Q=4; piece index within side starts at Pawn=0.
    placed = side*6 + promotion if promotion else piece
    _add(pieces, occupancy, placed, to)

    rights = state[CASTLING]
    if piece == C.WK: rights &= ~3
    if piece == C.BK: rights &= ~12
    if piece == C.WR:
        if fr == 0: rights &= ~2
        if fr == 7: rights &= ~1
    if piece == C.BR:
        if fr == 56: rights &= ~8
        if fr == 63: rights &= ~4
    if captured == C.WR:
        if captured_sq == 0: rights &= ~2
        if captured_sq == 7: rights &= ~1
    if captured == C.BR:
        if captured_sq == 56: rights &= ~8
        if captured_sq == 63: rights &= ~4
    state[CASTLING] = rights
    state[EN_PASSANT] = (fr + to)//2 if flag == M.DOUBLE_PUSH else -1
    state[HALFMOVE] = 0 if (piece % 6 == 0 or captured >= 0) else state[HALFMOVE]+1
    if side == C.BLACK:
        state[FULLMOVE] += 1
    state[SIDE] = enemy_side
    return not in_check(side, pieces, occupancy[C.BOTH])

@njit(cache=True, _nrt=USE_NRT)
def unmake_move(pieces, occupancy, state, move, undo, ply):
    """Restore exact prior position for corresponding make_move call."""
    side = undo[ply, 1]
    fr, to, flag = M.move_source(move), M.move_target(move), M.move_flag(move)
    promotion = M.promotion_piece(move)
    if undo.shape[1] >= 7:
        original_piece = undo[ply, 6]
    else:
        original_piece = side * 6 if promotion else _find_piece(pieces, to, side)
    placed = side * 6 + promotion if promotion else original_piece
    _remove(pieces, occupancy, placed, to)
    _add(pieces, occupancy, original_piece, fr)
    if flag == M.KING_CASTLE or flag == M.QUEEN_CASTLE:
        rook = C.WR if side == C.WHITE else C.BR
        rf = (7 if side == C.WHITE else 63) if flag == M.KING_CASTLE else (0 if side == C.WHITE else 56)
        rt = (5 if side == C.WHITE else 61) if flag == M.KING_CASTLE else (3 if side == C.WHITE else 59)
        _remove(pieces, occupancy, rook, rt)
        _add(pieces, occupancy, rook, rf)
    captured = undo[ply, 0]
    if captured >= 0:
        captured_sq = to
        if flag == M.EN_PASSANT:
            captured_sq = to-8 if side == C.WHITE else to+8
        _add(pieces, occupancy, captured, captured_sq)
    for i in range(5):
        state[i] = undo[ply, i+1]


# Packed board and flat undo workspace kernels.

@njit(inline='always')
def _remove_packed(board, piece, square):
    mask = np.uint64(1) << square
    board[piece] &= ~mask
    board[WHITE_OCC + piece // 6] &= ~mask
    board[BOTH_OCC] &= ~mask

@njit(inline='always')
def _add_packed(board, piece, square):
    mask = np.uint64(1) << square
    board[piece] |= mask
    board[WHITE_OCC + piece // 6] |= mask
    board[BOTH_OCC] |= mask

@njit(inline='always')
def _find_captured_packed(board, square, enemy_side):
    """Avoid scanning six piece bitboards when enemy occupancy is empty."""
    if not (board[WHITE_OCC + enemy_side] & (np.uint64(1) << square)):
        return -1
    return _find_piece(board, square, enemy_side)

@njit(cache=True, _nrt=USE_NRT)
def make_move_packed(board, state, move, workspace_i32, ply):
    """Apply pseudo-legal move; return True if king safe. Always unmake after probing."""
    side = state[SIDE]
    enemy_side = 1-side
    fr, to, flag = M.move_source(move), M.move_target(move), M.move_flag(move)
    piece = _find_piece(board, fr, side)
    if piece < 0:
        raise ValueError('No moving piece on source square')
    captured_sq = to
    if flag == M.EN_PASSANT:
        captured_sq = to - 8 if side == C.WHITE else to + 8
    captured = _find_captured_packed(board, captured_sq, enemy_side)
    return _make_move_known_packed(board, state, move, workspace_i32, ply, piece, captured)

@njit(inline='always')
def _make_move_known_packed(board, state, move, workspace_i32, ply, piece, captured):
    """Apply a move whose original moving/captured piece IDs are known."""
    side = state[SIDE]
    enemy_side = 1-side
    fr, to, flag = M.move_source(move), M.move_target(move), M.move_flag(move)
    captured_sq = to
    if flag == M.EN_PASSANT:
        captured_sq = to - 8 if side == C.WHITE else to + 8
    if flag == M.EN_PASSANT and captured != (C.BP if side == C.WHITE else C.WP):
        raise ValueError('Invalid en passant: no opponent pawn')
    if captured == (C.BK if side == C.WHITE else C.WK):
        raise ValueError('Cannot capture opponent king')
    workspace_i32[UNDO_OFFSET + (ply) * UNDO_WIDTH + (0)] = captured
    workspace_i32[UNDO_OFFSET + (ply) * UNDO_WIDTH + (6)] = piece
    for i in range(5):
        workspace_i32[UNDO_OFFSET + (ply) * UNDO_WIDTH + (i + 1)] = state[i]

    _remove_packed(board, piece, fr)
    if captured >= 0:
        _remove_packed(board, captured, captured_sq)
    if flag == M.KING_CASTLE or flag == M.QUEEN_CASTLE:
        rook = C.WR if side == C.WHITE else C.BR
        rf = (7 if side == C.WHITE else 63) if flag == M.KING_CASTLE else (0 if side == C.WHITE else 56)
        rt = (5 if side == C.WHITE else 61) if flag == M.KING_CASTLE else (3 if side == C.WHITE else 59)
        _remove_packed(board, rook, rf)
        _add_packed(board, rook, rt)
    promotion = M.promotion_piece(move)
    # Promotion IDs: N=1, B=2, R=3, Q=4; piece index within side starts at Pawn=0.
    placed = side*6 + promotion if promotion else piece
    _add_packed(board, placed, to)

    rights = state[CASTLING]
    if piece == C.WK: rights &= ~3
    if piece == C.BK: rights &= ~12
    if piece == C.WR:
        if fr == 0: rights &= ~2
        if fr == 7: rights &= ~1
    if piece == C.BR:
        if fr == 56: rights &= ~8
        if fr == 63: rights &= ~4
    if captured == C.WR:
        if captured_sq == 0: rights &= ~2
        if captured_sq == 7: rights &= ~1
    if captured == C.BR:
        if captured_sq == 56: rights &= ~8
        if captured_sq == 63: rights &= ~4
    state[CASTLING] = rights
    state[EN_PASSANT] = (fr + to)//2 if flag == M.DOUBLE_PUSH else -1
    state[HALFMOVE] = 0 if (piece % 6 == 0 or captured >= 0) else state[HALFMOVE]+1
    if side == C.BLACK:
        state[FULLMOVE] += 1
    state[SIDE] = enemy_side
    return not in_check(side, board, board[BOTH_OCC])

@njit(cache=True, _nrt=USE_NRT)
def unmake_move_packed(board, state, move, workspace_i32, ply):
    """Restore exact prior position for corresponding make_move_packed call."""
    side = workspace_i32[UNDO_OFFSET + (ply) * UNDO_WIDTH + (1)]
    fr, to, flag = M.move_source(move), M.move_target(move), M.move_flag(move)
    promotion = M.promotion_piece(move)
    original_piece = workspace_i32[UNDO_OFFSET + (ply) * UNDO_WIDTH + (6)]
    placed = side * 6 + promotion if promotion else original_piece
    _remove_packed(board, placed, to)
    _add_packed(board, original_piece, fr)
    if flag == M.KING_CASTLE or flag == M.QUEEN_CASTLE:
        rook = C.WR if side == C.WHITE else C.BR
        rf = (7 if side == C.WHITE else 63) if flag == M.KING_CASTLE else (0 if side == C.WHITE else 56)
        rt = (5 if side == C.WHITE else 61) if flag == M.KING_CASTLE else (3 if side == C.WHITE else 59)
        _remove_packed(board, rook, rt)
        _add_packed(board, rook, rf)
    captured = workspace_i32[UNDO_OFFSET + (ply) * UNDO_WIDTH + (0)]
    if captured >= 0:
        captured_sq = to
        if flag == M.EN_PASSANT:
            captured_sq = to-8 if side == C.WHITE else to+8
        _add_packed(board, captured, captured_sq)
    for i in range(5):
        state[i] = workspace_i32[UNDO_OFFSET + (ply) * UNDO_WIDTH + (i + 1)]
