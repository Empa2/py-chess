"""Numba-compatible static exchange evaluation for move ordering.

SEE is a material-only approximation: it considers pseudo-legal recaptures,
with a safeguard against a king recapturing onto an attacked square. Pinned
non-king pieces are not filtered. It does NOT prune moves or change legality.
"""
import numpy as np
from numba import njit
from . import move as M
from .attacks import PAWN_ATTACKS, KNIGHT_ATTACKS, KING_ATTACKS
from .magic import rook_attacks, bishop_attacks
from .bitboard import lsb
from .board import get_piece_at

VALUES = np.array([100, 320, 330, 500, 900, 20000], dtype=np.int32)


@njit(inline='always')
def _attacker(boards, occ, square, side):
    """Return (piece-index, source-square), least valuable pseudo-attacker."""
    base = 6 * side
    mask = PAWN_ATTACKS[1 - side, square] & boards[base]
    if mask:
        return base, lsb(mask)
    mask = KNIGHT_ATTACKS[square] & boards[base + 1]
    if mask:
        return base + 1, lsb(mask)
    diagonals = bishop_attacks(square, occ)
    mask = diagonals & boards[base + 2]
    if mask:
        return base + 2, lsb(mask)
    straight = rook_attacks(square, occ)
    mask = straight & boards[base + 3]
    if mask:
        return base + 3, lsb(mask)
    mask = (diagonals | straight) & boards[base + 4]
    if mask:
        return base + 4, lsb(mask)
    mask = KING_ATTACKS[square] & boards[base + 5]
    if mask:
        return base + 5, lsb(mask)
    return -1, -1


@njit(cache=True)
def see(pieces, state, move):
    """Return SEE in centipawns, from side-to-move perspective."""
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

    gains = np.empty(32, dtype=np.int32)
    gains[0] = VALUES[victim % 6] if victim >= 0 else 0
    promoted = M.promotion_piece(move)
    moved_kind = mover % 6
    if promoted:
        gains[0] += VALUES[promoted] - VALUES[0]
        moved_kind = promoted

    boards = pieces.copy()
    srcmask = np.uint64(1) << source
    dstmask = np.uint64(1) << target
    boards[mover] &= ~srcmask
    if flag == M.EN_PASSANT:
        ep_square = target - 8 if us == 0 else target + 8
        boards[victim] &= ~(np.uint64(1) << ep_square)
    elif victim >= 0:
        boards[victim] &= ~dstmask
    current = us * 6 + moved_kind
    boards[current] |= dstmask
    occ = np.uint64(0)
    for p in range(12):
        occ |= boards[p]

    side = 1 - us
    depth = 0
    while depth < 30:
        attacker, from_sq = _attacker(boards, occ, target, side)
        if attacker < 0:
            break
        from_mask = np.uint64(1) << from_sq
        # A king may not recapture on a defended square. Other pinned
        # attackers are intentionally treated pseudo-legally in this SEE.
        if attacker % 6 == 5:
            boards[attacker] &= ~from_mask
            boards[current] &= ~dstmask
            if _attacker(boards, occ & ~from_mask, target, 1 - side)[0] >= 0:
                boards[attacker] |= from_mask
                boards[current] |= dstmask
                break
            boards[attacker] |= from_mask
            boards[current] |= dstmask

        depth += 1
        gains[depth] = VALUES[current % 6] - gains[depth - 1]
        boards[current] &= ~dstmask
        boards[attacker] &= ~from_mask
        current = attacker
        # For exchanges on a promotion square, a recapturing pawn promotes.
        if attacker % 6 == 0 and (target // 8 == (7 if side == 0 else 0)):
            gains[depth] += VALUES[4] - VALUES[0]
            current = side * 6 + 4
        boards[current] |= dstmask
        occ &= ~from_mask
        side = 1 - side

    while depth > 0:
        gains[depth - 1] = -max(-gains[depth - 1], gains[depth])
        depth -= 1
    return gains[0]
