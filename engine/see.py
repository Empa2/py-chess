"""Allocation-free SEE, preserving the original pseudo-legal LVA policy.

The target occupant is represented by its value, not by a mutable board.
Original piece bitboards are filtered using local occupancy (target excluded).
The alternating minimax of cumulative gains is reduced to scalar bounds.
"""
import numpy as np
from numba import njit
from .config import USE_NRT
from . import move as M
from .attacks import PAWN_ATTACKS, KNIGHT_ATTACKS, KING_ATTACKS
from .magic import rook_attacks, bishop_attacks
from .board import get_piece_at

VALUES = np.array([100, 320, 330, 500, 900, 20000], dtype=np.int32)

@njit(inline='always')
def _lowest_attacker(pieces, attackers, side):
    base = side * 6
    for kind in range(6):
        mask = pieces[base + kind] & attackers
        if mask:
            return kind, mask & (np.uint64(0) - mask)
    return -1, np.uint64(0)

@njit(cache=True, _nrt=USE_NRT)
def see(pieces, state, move):
    source = M.move_source(move)
    target = M.move_target(move)
    flag = M.move_flag(move)
    us = state[0]
    mover = get_piece_at(pieces, source)
    if mover < 0:
        return 0
    victim = get_piece_at(pieces, target)
    if flag == M.EN_PASSANT:
        victim = (1 - us) * 6
    if victim < 0 and not M.is_promotion(move):
        return 0

    score = np.int64(VALUES[victim % 6]) if victim >= 0 else np.int64(0)
    promoted = M.promotion_piece(move)
    current_kind = mover % 6
    if promoted:
        score += VALUES[promoted] - VALUES[0]
        current_kind = promoted

    occ = np.uint64(0)
    for p in range(12):
        occ |= pieces[p]
    occ &= ~((np.uint64(1) << source) | (np.uint64(1) << target))
    if flag == M.EN_PASSANT:
        ep_square = target - 8 if us == 0 else target + 8
        occ &= ~(np.uint64(1) << ep_square)

    diagonal = pieces[2] | pieces[4] | pieces[8] | pieces[10]
    straight = pieces[3] | pieces[4] | pieces[9] | pieces[10]
    diagonal_ray = bishop_attacks(target, np.uint64(0))
    straight_ray = rook_attacks(target, np.uint64(0))
    attackers = ((PAWN_ATTACKS[1, target] & pieces[0]) |
                 (PAWN_ATTACKS[0, target] & pieces[6]) |
                 (KNIGHT_ATTACKS[target] & (pieces[1] | pieces[7])) |
                 (KING_ATTACKS[target] & (pieces[5] | pieces[11])) |
                 (bishop_attacks(target, occ) & diagonal) |
                 (rook_attacks(target, occ) & straight)) & occ

    # The original backwards gains reduction equals alternating min/max
    # of cumulative material scores, starting with the opponent's choice.
    lower = np.int64(-1000000)
    upper = score
    side = 1 - us
    for depth in range(30):
        kind, bit = _lowest_attacker(pieces, attackers, side)
        if kind < 0:
            break
        next_occ = occ & ~bit
        next_attackers = attackers & next_occ
        if bit & diagonal_ray:
            next_attackers |= bishop_attacks(target, next_occ) & diagonal & next_occ
        if bit & straight_ray:
            next_attackers |= rook_attacks(target, next_occ) & straight & next_occ
        if kind == 5:
            # Preserve the old pseudo-legal king recapture safeguard.
            other_kind, _ = _lowest_attacker(pieces, next_attackers, 1 - side)
            if other_kind >= 0:
                break
        gain = np.int64(VALUES[current_kind])
        current_kind = kind
        if kind == 0 and target // 8 == (7 if side == 0 else 0):
            gain += VALUES[4] - VALUES[0]
            current_kind = 4
        if side == us:
            score += gain
            upper = max(lower, min(upper, score))
        else:
            score -= gain
            lower = min(upper, max(lower, score))
        if lower == upper:
            return lower
        occ = next_occ
        attackers = next_attackers
        side = 1 - side
    return max(lower, min(upper, score))
