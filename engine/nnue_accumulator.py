"""Fused incremental updates for Bullet Chess768; no temporary allocations."""
import numpy as np
from numba import njit
from .config import USE_NRT
from engine.nnue import HIDDEN, feature_indices


@njit(inline='always')
def change_piece(acc, ft, piece, square, sign):
    fw, fb = feature_indices(piece, square)
    for j in range(HIDDEN):
        acc[0,j] += sign * np.int32(ft[fw,j])
        acc[1,j] += sign * np.int32(ft[fb,j])


@njit(cache=True)
def update_accumulator(prev, curr, ft, moving_piece, from_sq, to_sq,
                       captured_piece=-1, captured_sq=-1,
                       promotion_piece=-1, rook_from=-1, rook_to=-1):
    added = moving_piece if promotion_piece < 0 else promotion_piece
    fw, fb = feature_indices(moving_piece, from_sq)
    tw, tb = feature_indices(added, to_sq)
    for view in range(2):
        f = fw if view == 0 else fb
        t = tw if view == 0 else tb
        if captured_piece >= 0:
            cw, cb = feature_indices(captured_piece, captured_sq)
            c = cw if view == 0 else cb
            for j in range(HIDDEN):
                curr[view,j] = prev[view,j] - ft[f,j] - ft[c,j] + ft[t,j]
        elif rook_from >= 0:
            rook = (moving_piece // 6)*6+3
            rw, rb = feature_indices(rook, rook_from)
            sw, sb = feature_indices(rook, rook_to)
            r = rw if view == 0 else rb
            s = sw if view == 0 else sb
            for j in range(HIDDEN):
                curr[view,j] = prev[view,j] - ft[f,j] - ft[r,j] + ft[t,j] + ft[s,j]
        else:
            for j in range(HIDDEN):
                curr[view,j] = prev[view,j] - ft[f,j] + ft[t,j]


@njit(cache=True, _nrt=USE_NRT)
def _update_accumulator_at_ply(stack, ply, ft, moving_piece, from_sq, to_sq,
                               captured_piece, captured_sq, promotion_piece,
                               rook_from, rook_to):
    child = ply+1
    added = moving_piece if promotion_piece < 0 else promotion_piece
    fw, fb = feature_indices(moving_piece, from_sq)
    tw, tb = feature_indices(added, to_sq)
    for view in range(2):
        f = fw if view == 0 else fb
        t = tw if view == 0 else tb
        if captured_piece >= 0:
            cw, cb = feature_indices(captured_piece, captured_sq)
            c = cw if view == 0 else cb
            for j in range(HIDDEN):
                stack[child,view,j] = stack[ply,view,j] - ft[f,j] - ft[c,j] + ft[t,j]
        elif rook_from >= 0:
            rook = (moving_piece // 6)*6+3
            rw, rb = feature_indices(rook, rook_from)
            sw, sb = feature_indices(rook, rook_to)
            r = rw if view == 0 else rb
            s = sw if view == 0 else sb
            for j in range(HIDDEN):
                stack[child,view,j] = stack[ply,view,j] - ft[f,j] - ft[r,j] + ft[t,j] + ft[s,j]
        else:
            for j in range(HIDDEN):
                stack[child,view,j] = stack[ply,view,j] - ft[f,j] + ft[t,j]


@njit(cache=True, inline='always')
def update_accumulator_stack(stack, ply, ft, moving_piece, from_sq, to_sq,
                             captured_piece=-1, captured_sq=-1,
                             promotion_piece=-1, rook_from=-1, rook_to=-1):
    _update_accumulator_at_ply(stack, ply, ft, moving_piece, from_sq, to_sq,
                               captured_piece, captured_sq, promotion_piece,
                               rook_from, rook_to)
