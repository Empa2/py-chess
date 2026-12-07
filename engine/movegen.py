"""JIT pseudo-legal move generator. No allocations inside generate_moves().

Call with moves = np.empty(256, dtype=np.uint16) for one position.
In a recursive search use a separate buffer per ply, e.g. moves[ply].
Returns move count. Rejects captures of enemy king.
"""
import numpy as np
from numba import njit
from .config import USE_NRT
from . import constants as C
from . import move as M
from .attacks import KNIGHT_ATTACKS, KING_ATTACKS, PAWN_ATTACKS
from .magic import rook_attacks, bishop_attacks, queen_attacks
from .board import SIDE, CASTLING, EN_PASSANT
from .bitboard import lsb as _lsb, pop_count

from .board import WHITE_OCC, BOTH_OCC
from .workspace import MAX_MOVES

@njit(inline='always')
def _put(moves, n, fr, to, flag):
    if n >= len(moves):
        raise ValueError('Move buffer too small')
    moves[n] = M.encode_move(fr, to, flag)
    return n + 1

@njit(inline='always')
def _add_promotions(moves, n, fr, to, capture):
    base = M.PROMO_N_CAPTURE if capture else M.PROMO_N
    for offset in range(4):
        n = _put(moves, n, fr, to, base + offset)
    return n

@njit(inline='always')
def _piece_targets(piece_bb, kind, friendly, enemy, enemy_king, occupied, moves, n):
    while piece_bb != 0:
        fr = _lsb(piece_bb)
        piece_bb &= piece_bb - np.uint64(1)
        if kind == 1:
            targets = KNIGHT_ATTACKS[fr]
        elif kind == 2:
            targets = bishop_attacks(fr, occupied)
        elif kind == 3:
            targets = rook_attacks(fr, occupied)
        elif kind == 4:
            targets = queen_attacks(fr, occupied)
        else:
            targets = KING_ATTACKS[fr]
        targets &= ~(friendly | enemy_king)
        while targets != 0:
            to = _lsb(targets)
            targets &= targets - np.uint64(1)
            flag = M.CAPTURE if (enemy & (np.uint64(1) << to)) else M.QUIET
            n = _put(moves, n, fr, to, flag)
    return n

@njit(inline='always')
def _tactical_promotions(moves, slots, n, slot, fr, to, capture):
    for k in range(4):
        slots[n + k] = slot + k
    return _add_promotions(moves, n, fr, to, capture), slot + 4

@njit(inline='always')
def _tactical_pawns(pawns, side, enemy, occupied, ep, moves, slots):
    n = 0
    slot = 0
    # V10.9: compute eligible source squares in parallel. Emit in the
    # original per-pawn order to preserve selection-sort tie breaking.
    empty = ~occupied
    ep_mask = np.uint64(0)
    if 0 <= ep < 64:
        ep_mask = np.uint64(1) << np.uint64(ep)
    capture_targets = enemy | ep_mask
    if side == C.WHITE:
        up = 8
        promo_rank = 7
        single = pawns & (empty >> np.uint64(8))
        double = single & C.RANK_2 & (empty >> np.uint64(16))
        left = pawns & C.NOT_A & (capture_targets >> np.uint64(7))
        right = pawns & C.NOT_H & (capture_targets >> np.uint64(9))
    else:
        up = -8
        promo_rank = 0
        single = pawns & (empty << np.uint64(8))
        double = single & C.RANK_7 & (empty << np.uint64(16))
        left = pawns & C.NOT_A & (capture_targets << np.uint64(9))
        right = pawns & C.NOT_H & (capture_targets << np.uint64(7))
    active = single | left | right
    while active != 0:
        fr = _lsb(active)
        bit = np.uint64(1) << np.uint64(fr)
        active &= active - np.uint64(1)
        to = fr + up
        if single & bit:
            if (to >> 3) == promo_rank:
                n, slot = _tactical_promotions(moves, slots, n, slot, fr, to, False)
            else:
                slot += 1
                if double & bit:
                    slot += 1
        if left & bit:
            target = to - 1
            if enemy & (np.uint64(1) << np.uint64(target)):
                if (target >> 3) == promo_rank:
                    n, slot = _tactical_promotions(moves, slots, n, slot, fr, target, True)
                else:
                    slots[n] = slot
                    n = _put(moves, n, fr, target, M.CAPTURE)
                    slot += 1
            else:
                slots[n] = slot
                n = _put(moves, n, fr, target, M.EN_PASSANT)
                slot += 1
        if right & bit:
            target = to + 1
            if enemy & (np.uint64(1) << np.uint64(target)):
                if (target >> 3) == promo_rank:
                    n, slot = _tactical_promotions(moves, slots, n, slot, fr, target, True)
                else:
                    slots[n] = slot
                    n = _put(moves, n, fr, target, M.CAPTURE)
                    slot += 1
            else:
                slots[n] = slot
                n = _put(moves, n, fr, target, M.EN_PASSANT)
                slot += 1
    return n, slot

@njit(cache=True, _nrt=USE_NRT)
def generate_tactical_moves(pieces, occupancy, state, moves, slots):
    """Captures, en passant and all promotions, with original list indices.

    Quiet targets are counted, not encoded. Original indices preserve the
    tie-breaking of the full-list selection-sort in V10.9.
    """
    side = state[SIDE]
    friendly = occupancy[side]
    occupied = occupancy[C.BOTH]
    enemy_king = pieces[C.BK if side == C.WHITE else C.WK]
    enemy = occupancy[1-side] & ~enemy_king
    offset = side * 6
    ep = state[EN_PASSANT]
    if ep != -1:
        captured_sq = ep - 8 if side == C.WHITE else ep + 8
        if not (pieces[(1-side)*6] & (np.uint64(1) << captured_sq)):
            ep = -1
    n, slot = _tactical_pawns(pieces[offset], side, enemy, occupied, ep, moves, slots)
    for kind in range(1, 6):
        bb = pieces[offset+kind]
        while bb:
            fr = _lsb(bb)
            bb &= bb - np.uint64(1)
            if kind == 1:
                targets = KNIGHT_ATTACKS[fr]
            elif kind == 2:
                targets = bishop_attacks(fr, occupied)
            elif kind == 3:
                targets = rook_attacks(fr, occupied)
            elif kind == 4:
                targets = queen_attacks(fr, occupied)
            else:
                targets = KING_ATTACKS[fr]
            targets &= ~(friendly | enemy_king)
            captures = targets & enemy
            while captures:
                to = _lsb(captures)
                captures &= captures - np.uint64(1)
                bit = np.uint64(1) << to
                slots[n] = slot + pop_count(targets & (bit - np.uint64(1)))
                n = _put(moves, n, fr, to, M.CAPTURE)
            slot += pop_count(targets)
    return n


@njit(inline='always')
def _compact_tactical_pawns(pawns, side, enemy, occupied, ep, moves):
    n = 0
    # V10.9: compute eligible source squares in parallel. Emit in the
    # original per-pawn order to preserve selection-sort tie breaking.
    empty = ~occupied
    ep_mask = np.uint64(0)
    if 0 <= ep < 64:
        ep_mask = np.uint64(1) << np.uint64(ep)
    capture_targets = enemy | ep_mask
    if side == C.WHITE:
        up = 8
        promo_rank = 7
        single = pawns & (empty >> np.uint64(8))
        left = pawns & C.NOT_A & (capture_targets >> np.uint64(7))
        right = pawns & C.NOT_H & (capture_targets >> np.uint64(9))
    else:
        up = -8
        promo_rank = 0
        single = pawns & (empty << np.uint64(8))
        left = pawns & C.NOT_A & (capture_targets << np.uint64(9))
        right = pawns & C.NOT_H & (capture_targets << np.uint64(7))
    single &= C.RANK_7 if side == C.WHITE else C.RANK_2
    active = single | left | right
    while active != 0:
        fr = _lsb(active)
        bit = np.uint64(1) << np.uint64(fr)
        active &= active - np.uint64(1)
        to = fr + up
        if single & bit:
            n = _add_promotions(moves, n, fr, to, False)
        if left & bit:
            target = to - 1
            if enemy & (np.uint64(1) << np.uint64(target)):
                if (target >> 3) == promo_rank:
                    n = _add_promotions(moves, n, fr, target, True)
                else:
                    n = _put(moves, n, fr, target, M.CAPTURE)
            else:
                n = _put(moves, n, fr, target, M.EN_PASSANT)
        if right & bit:
            target = to + 1
            if enemy & (np.uint64(1) << np.uint64(target)):
                if (target >> 3) == promo_rank:
                    n = _add_promotions(moves, n, fr, target, True)
                else:
                    n = _put(moves, n, fr, target, M.CAPTURE)
            else:
                n = _put(moves, n, fr, target, M.EN_PASSANT)
    return n

@njit(cache=True)
def generate_tactical_compact(pieces, occupancy, state, moves):
    """Tactical moves in original generation order, without virtual indices."""
    side = state[SIDE]
    occupied = occupancy[C.BOTH]
    enemy_king = pieces[C.BK if side == C.WHITE else C.WK]
    enemy = occupancy[1-side] & ~enemy_king
    offset = side * 6
    ep = state[EN_PASSANT]
    if ep != -1:
        captured_sq = ep - 8 if side == C.WHITE else ep + 8
        if not (pieces[(1-side)*6] & (np.uint64(1) << captured_sq)):
            ep = -1
    n = _compact_tactical_pawns(pieces[offset], side, enemy, occupied, ep, moves)
    for kind in range(1, 6):
        bb = pieces[offset+kind]
        while bb:
            fr = _lsb(bb)
            bb &= bb - np.uint64(1)
            if kind == 1:
                targets = KNIGHT_ATTACKS[fr]
            elif kind == 2:
                targets = bishop_attacks(fr, occupied)
            elif kind == 3:
                targets = rook_attacks(fr, occupied)
            elif kind == 4:
                targets = queen_attacks(fr, occupied)
            else:
                targets = KING_ATTACKS[fr]
            captures = targets & enemy
            while captures:
                to = _lsb(captures)
                captures &= captures - np.uint64(1)
                n = _put(moves, n, fr, to, M.CAPTURE)
    return n


@njit(inline='always')
def _pawns(pawns, side, enemy, occupied, ep, moves, n):
    # V10.9: compute eligible source squares in parallel. Emit in the
    # original per-pawn order to preserve selection-sort tie breaking.
    empty = ~occupied
    ep_mask = np.uint64(0)
    if 0 <= ep < 64:
        ep_mask = np.uint64(1) << np.uint64(ep)
    capture_targets = enemy | ep_mask
    if side == C.WHITE:
        up = 8
        promo_rank = 7
        single = pawns & (empty >> np.uint64(8))
        double = single & C.RANK_2 & (empty >> np.uint64(16))
        left = pawns & C.NOT_A & (capture_targets >> np.uint64(7))
        right = pawns & C.NOT_H & (capture_targets >> np.uint64(9))
    else:
        up = -8
        promo_rank = 0
        single = pawns & (empty << np.uint64(8))
        double = single & C.RANK_7 & (empty << np.uint64(16))
        left = pawns & C.NOT_A & (capture_targets << np.uint64(9))
        right = pawns & C.NOT_H & (capture_targets << np.uint64(7))
    active = single | left | right
    while active != 0:
        fr = _lsb(active)
        bit = np.uint64(1) << np.uint64(fr)
        active &= active - np.uint64(1)
        to = fr + up
        if single & bit:
            if (to >> 3) == promo_rank:
                n = _add_promotions(moves, n, fr, to, False)
            else:
                n = _put(moves, n, fr, to, M.QUIET)
                if double & bit:
                    n = _put(moves, n, fr, fr + 2 * up, M.DOUBLE_PUSH)
        if left & bit:
            target = to - 1
            if enemy & (np.uint64(1) << np.uint64(target)):
                if (target >> 3) == promo_rank:
                    n = _add_promotions(moves, n, fr, target, True)
                else:
                    n = _put(moves, n, fr, target, M.CAPTURE)
            else:
                n = _put(moves, n, fr, target, M.EN_PASSANT)
        if right & bit:
            target = to + 1
            if enemy & (np.uint64(1) << np.uint64(target)):
                if (target >> 3) == promo_rank:
                    n = _add_promotions(moves, n, fr, target, True)
                else:
                    n = _put(moves, n, fr, target, M.CAPTURE)
            else:
                n = _put(moves, n, fr, target, M.EN_PASSANT)
    return n

@njit(inline='always')
def is_square_attacked(sq, by_side, pieces, occupied):
    offset = 0 if by_side == C.WHITE else 6
    # Reverse pawn attacks: a white pawn attacking sq stands at a square
    # a black pawn on sq would attack, and vice versa.
    if PAWN_ATTACKS[1-by_side, sq] & pieces[offset]:
        return True
    if KNIGHT_ATTACKS[sq] & pieces[offset+1]:
        return True
    if KING_ATTACKS[sq] & pieces[offset+5]:
        return True
    if bishop_attacks(sq, occupied) & (pieces[offset+2] | pieces[offset+4]):
        return True
    if rook_attacks(sq, occupied) & (pieces[offset+3] | pieces[offset+4]):
        return True
    return False

@njit(inline='always')
def in_check(side, pieces, occupied):
    king = pieces[C.WK if side == C.WHITE else C.BK]
    if king == 0:
        return True  # Invalid position; never consider kingless side safe.
    return is_square_attacked(_lsb(king), 1-side, pieces, occupied)

@njit(cache=True, _nrt=USE_NRT)
def generate_moves(pieces, occupancy, state, moves):
    """Fill moves with pseudo-legal moves. Returns number of moves."""
    side = state[SIDE]
    friendly = occupancy[side]
    occupied = occupancy[C.BOTH]
    enemy_king = pieces[C.BK if side == C.WHITE else C.WK]
    enemy = occupancy[1-side] & ~enemy_king  # Never generate king captures
    offset = side * 6
    ep = state[EN_PASSANT]
    if ep != -1:
        # FEN may specify an EP target without a pawn that can be captured;
        # prevent generating bogus EP moves.
        captured_sq = ep - 8 if side == C.WHITE else ep + 8
        enemy_pawns = pieces[C.BP if side == C.WHITE else C.WP]
        if not (enemy_pawns & (np.uint64(1) << captured_sq)):
            ep = -1
    n = 0
    n = _pawns(pieces[offset], side, enemy, occupied, ep, moves, n)
    for kind in range(1, 6):
        n = _piece_targets(pieces[offset+kind], kind, friendly, enemy, enemy_king, occupied, moves, n)

    rights = state[CASTLING]
    if side == C.WHITE:
        if (pieces[C.WK] & (np.uint64(1) << 4)) != 0:
            if (rights & 1) and (pieces[C.WR] & (np.uint64(1) << 7)) != 0:
                if (occupied & np.uint64((1<<5)|(1<<6))) == 0:
                    if not is_square_attacked(4, C.BLACK, pieces, occupied) and not is_square_attacked(5, C.BLACK, pieces, occupied) and not is_square_attacked(6, C.BLACK, pieces, occupied):
                        n = _put(moves, n, 4, 6, M.KING_CASTLE)
            if (rights & 2) and (pieces[C.WR] & (np.uint64(1) << 0)) != 0:
                if (occupied & np.uint64((1<<1)|(1<<2)|(1<<3))) == 0:
                    if not is_square_attacked(4, C.BLACK, pieces, occupied) and not is_square_attacked(3, C.BLACK, pieces, occupied) and not is_square_attacked(2, C.BLACK, pieces, occupied):
                        n = _put(moves, n, 4, 2, M.QUEEN_CASTLE)
    else:
        if (pieces[C.BK] & (np.uint64(1) << 60)) != 0:
            if (rights & 4) and (pieces[C.BR] & (np.uint64(1) << 63)) != 0:
                if (occupied & np.uint64((1<<61)|(1<<62))) == 0:
                    if not is_square_attacked(60, C.WHITE, pieces, occupied) and not is_square_attacked(61, C.WHITE, pieces, occupied) and not is_square_attacked(62, C.WHITE, pieces, occupied):
                        n = _put(moves, n, 60, 62, M.KING_CASTLE)
            if (rights & 8) and (pieces[C.BR] & (np.uint64(1) << 56)) != 0:
                if (occupied & np.uint64((1<<57)|(1<<58)|(1<<59))) == 0:
                    if not is_square_attacked(60, C.WHITE, pieces, occupied) and not is_square_attacked(59, C.WHITE, pieces, occupied) and not is_square_attacked(58, C.WHITE, pieces, occupied):
                        n = _put(moves, n, 60, 58, M.QUEEN_CASTLE)
    return n


@njit(inline='always')
def _legal_target(pieces, occupied, enemy_offset, king_sq, fr, to, captured_sq):
    """King safety after a non-castling move, without mutating the board."""
    fr_mask = np.uint64(1) << fr
    to_mask = np.uint64(1) << to
    captured_mask = np.uint64(1) << captured_sq
    after = (occupied & ~fr_mask & ~captured_mask) | to_mask
    keep = ~captured_mask
    if PAWN_ATTACKS[1 - enemy_offset // 6, king_sq] & pieces[enemy_offset] & keep:
        return False
    if KNIGHT_ATTACKS[king_sq] & pieces[enemy_offset + 1] & keep:
        return False
    if KING_ATTACKS[king_sq] & pieces[enemy_offset + 5] & keep:
        return False
    if bishop_attacks(king_sq, after) & (pieces[enemy_offset + 2] | pieces[enemy_offset + 4]) & keep:
        return False
    if rook_attacks(king_sq, after) & (pieces[enemy_offset + 3] | pieces[enemy_offset + 4]) & keep:
        return False
    return True


@njit(cache=True, _nrt=USE_NRT)
def has_legal_noncastle_move(pieces, occupancy, state):
    """Early-exit legal move existence probe; castling handled by caller.

    Promotions need only one occupancy test: all four choices block the
    same squares and remove the same enemy piece. No buffers are written.
    """
    side = state[SIDE]
    offset = side * 6
    enemy_offset = (1 - side) * 6
    king = pieces[offset + 5]
    if king == 0:
        return False
    king_sq = _lsb(king)
    occupied = occupancy[C.BOTH]
    enemy_king = pieces[enemy_offset + 5]
    enemy = occupancy[1 - side] & ~enemy_king
    forbidden = occupancy[side] | enemy_king
    up = 8 if side == C.WHITE else -8
    start_rank = 1 if side == C.WHITE else 6
    ep = state[EN_PASSANT]
    ep_valid = False
    if 0 <= ep < 64:
        cap = ep - up
        if 0 <= cap < 64:
            ep_valid = bool(pieces[enemy_offset] & (np.uint64(1) << cap))
    pawns = pieces[offset]
    while pawns:
        fr = _lsb(pawns)
        pawns &= pawns - np.uint64(1)
        to = fr + up
        if 0 <= to < 64 and not (occupied & (np.uint64(1) << to)):
            if _legal_target(pieces, occupied, enemy_offset, king_sq, fr, to, to):
                return True
            if fr >> 3 == start_rank:
                to2 = fr + 2 * up
                if not (occupied & (np.uint64(1) << to2)):
                    if _legal_target(pieces, occupied, enemy_offset, king_sq, fr, to2, to2):
                        return True
        targets = PAWN_ATTACKS[side, fr] & enemy
        while targets:
            to = _lsb(targets)
            targets &= targets - np.uint64(1)
            if _legal_target(pieces, occupied, enemy_offset, king_sq, fr, to, to):
                return True
        if ep_valid and (PAWN_ATTACKS[side, fr] & (np.uint64(1) << ep)) and not (occupied & (np.uint64(1) << ep)):
            if _legal_target(pieces, occupied, enemy_offset, king_sq, fr, ep, ep - up):
                return True
    for kind in range(1, 6):
        bb = pieces[offset + kind]
        while bb:
            fr = _lsb(bb)
            bb &= bb - np.uint64(1)
            if kind == 1:
                targets = KNIGHT_ATTACKS[fr]
            elif kind == 2:
                targets = bishop_attacks(fr, occupied)
            elif kind == 3:
                targets = rook_attacks(fr, occupied)
            elif kind == 4:
                targets = queen_attacks(fr, occupied)
            else:
                targets = KING_ATTACKS[fr]
            targets &= ~forbidden
            while targets:
                to = _lsb(targets)
                targets &= targets - np.uint64(1)
                dest_king = to if kind == 5 else king_sq
                if _legal_target(pieces, occupied, enemy_offset, dest_king, fr, to, to):
                    return True
    return False


# Packed board + offset move buffer kernels.

@njit(inline='always')
def _put_packed(moves, move_base, n, fr, to, flag):
    if n >= MAX_MOVES:
        raise ValueError('Move buffer too small')
    moves[move_base + n] = M.encode_move(fr, to, flag)
    return n + 1


@njit(inline='always')
def _add_promotions_packed(moves, move_base, n, fr, to, capture):
    base = M.PROMO_N_CAPTURE if capture else M.PROMO_N
    for offset in range(4):
        n = _put_packed(moves, move_base, n, fr, to, base + offset)
    return n


@njit(inline='always')
def _piece_targets_packed(piece_bb, kind, friendly, enemy, enemy_king, occupied, moves, move_base, n):
    while piece_bb != 0:
        fr = _lsb(piece_bb)
        piece_bb &= piece_bb - np.uint64(1)
        if kind == 1:
            targets = KNIGHT_ATTACKS[fr]
        elif kind == 2:
            targets = bishop_attacks(fr, occupied)
        elif kind == 3:
            targets = rook_attacks(fr, occupied)
        elif kind == 4:
            targets = queen_attacks(fr, occupied)
        else:
            targets = KING_ATTACKS[fr]
        targets &= ~(friendly | enemy_king)
        while targets != 0:
            to = _lsb(targets)
            targets &= targets - np.uint64(1)
            flag = M.CAPTURE if (enemy & (np.uint64(1) << to)) else M.QUIET
            n = _put_packed(moves, move_base, n, fr, to, flag)
    return n


@njit(inline='always')
def _compact_tactical_pawns_packed(pawns, side, enemy, occupied, ep, moves, move_base):
    n = 0
    # V10.9: compute eligible source squares in parallel. Emit in the
    # original per-pawn order to preserve selection-sort tie breaking.
    empty = ~occupied
    ep_mask = np.uint64(0)
    if 0 <= ep < 64:
        ep_mask = np.uint64(1) << np.uint64(ep)
    capture_targets = enemy | ep_mask
    if side == C.WHITE:
        up = 8
        promo_rank = 7
        single = pawns & (empty >> np.uint64(8))
        left = pawns & C.NOT_A & (capture_targets >> np.uint64(7))
        right = pawns & C.NOT_H & (capture_targets >> np.uint64(9))
    else:
        up = -8
        promo_rank = 0
        single = pawns & (empty << np.uint64(8))
        left = pawns & C.NOT_A & (capture_targets << np.uint64(9))
        right = pawns & C.NOT_H & (capture_targets << np.uint64(7))
    single &= C.RANK_7 if side == C.WHITE else C.RANK_2
    active = single | left | right
    while active != 0:
        fr = _lsb(active)
        bit = np.uint64(1) << np.uint64(fr)
        active &= active - np.uint64(1)
        to = fr + up
        if single & bit:
            n = _add_promotions_packed(moves, move_base, n, fr, to, False)
        if left & bit:
            target = to - 1
            if enemy & (np.uint64(1) << np.uint64(target)):
                if (target >> 3) == promo_rank:
                    n = _add_promotions_packed(moves, move_base, n, fr, target, True)
                else:
                    n = _put_packed(moves, move_base, n, fr, target, M.CAPTURE)
            else:
                n = _put_packed(moves, move_base, n, fr, target, M.EN_PASSANT)
        if right & bit:
            target = to + 1
            if enemy & (np.uint64(1) << np.uint64(target)):
                if (target >> 3) == promo_rank:
                    n = _add_promotions_packed(moves, move_base, n, fr, target, True)
                else:
                    n = _put_packed(moves, move_base, n, fr, target, M.CAPTURE)
            else:
                n = _put_packed(moves, move_base, n, fr, target, M.EN_PASSANT)
    return n


@njit(inline='always')
def _pawns_packed(pawns, side, enemy, occupied, ep, moves, move_base, n):
    # V10.9: compute eligible source squares in parallel. Emit in the
    # original per-pawn order to preserve selection-sort tie breaking.
    empty = ~occupied
    ep_mask = np.uint64(0)
    if 0 <= ep < 64:
        ep_mask = np.uint64(1) << np.uint64(ep)
    capture_targets = enemy | ep_mask
    if side == C.WHITE:
        up = 8
        promo_rank = 7
        single = pawns & (empty >> np.uint64(8))
        double = single & C.RANK_2 & (empty >> np.uint64(16))
        left = pawns & C.NOT_A & (capture_targets >> np.uint64(7))
        right = pawns & C.NOT_H & (capture_targets >> np.uint64(9))
    else:
        up = -8
        promo_rank = 0
        single = pawns & (empty << np.uint64(8))
        double = single & C.RANK_7 & (empty << np.uint64(16))
        left = pawns & C.NOT_A & (capture_targets << np.uint64(9))
        right = pawns & C.NOT_H & (capture_targets << np.uint64(7))
    active = single | left | right
    while active != 0:
        fr = _lsb(active)
        bit = np.uint64(1) << np.uint64(fr)
        active &= active - np.uint64(1)
        to = fr + up
        if single & bit:
            if (to >> 3) == promo_rank:
                n = _add_promotions_packed(moves, move_base, n, fr, to, False)
            else:
                n = _put_packed(moves, move_base, n, fr, to, M.QUIET)
                if double & bit:
                    n = _put_packed(moves, move_base, n, fr, fr + 2 * up, M.DOUBLE_PUSH)
        if left & bit:
            target = to - 1
            if enemy & (np.uint64(1) << np.uint64(target)):
                if (target >> 3) == promo_rank:
                    n = _add_promotions_packed(moves, move_base, n, fr, target, True)
                else:
                    n = _put_packed(moves, move_base, n, fr, target, M.CAPTURE)
            else:
                n = _put_packed(moves, move_base, n, fr, target, M.EN_PASSANT)
        if right & bit:
            target = to + 1
            if enemy & (np.uint64(1) << np.uint64(target)):
                if (target >> 3) == promo_rank:
                    n = _add_promotions_packed(moves, move_base, n, fr, target, True)
                else:
                    n = _put_packed(moves, move_base, n, fr, target, M.CAPTURE)
            else:
                n = _put_packed(moves, move_base, n, fr, target, M.EN_PASSANT)
    return n


@njit(cache=True, _nrt=USE_NRT)
def generate_tactical_compact_packed(board, state, moves, move_base):
    """Tactical moves in original generation order, without virtual indices."""
    side = state[SIDE]
    occupied = board[BOTH_OCC]
    enemy_king = board[C.BK if side == C.WHITE else C.WK]
    enemy = board[WHITE_OCC + (1-side)] & ~enemy_king
    offset = side * 6
    ep = state[EN_PASSANT]
    if ep != -1:
        captured_sq = ep - 8 if side == C.WHITE else ep + 8
        if not (board[(1-side)*6] & (np.uint64(1) << captured_sq)):
            ep = -1
    n = _compact_tactical_pawns_packed(board[offset], side, enemy, occupied, ep, moves, move_base)
    for kind in range(1, 6):
        bb = board[offset+kind]
        while bb:
            fr = _lsb(bb)
            bb &= bb - np.uint64(1)
            if kind == 1:
                targets = KNIGHT_ATTACKS[fr]
            elif kind == 2:
                targets = bishop_attacks(fr, occupied)
            elif kind == 3:
                targets = rook_attacks(fr, occupied)
            elif kind == 4:
                targets = queen_attacks(fr, occupied)
            else:
                targets = KING_ATTACKS[fr]
            captures = targets & enemy
            while captures:
                to = _lsb(captures)
                captures &= captures - np.uint64(1)
                n = _put_packed(moves, move_base, n, fr, to, M.CAPTURE)
    return n


@njit(cache=True, _nrt=USE_NRT)
def generate_moves_packed(board, state, moves, move_base):
    """Fill moves with pseudo-legal moves. Returns number of moves."""
    side = state[SIDE]
    friendly = board[WHITE_OCC + (side)]
    occupied = board[BOTH_OCC]
    enemy_king = board[C.BK if side == C.WHITE else C.WK]
    enemy = board[WHITE_OCC + (1-side)] & ~enemy_king  # Never generate king captures
    offset = side * 6
    ep = state[EN_PASSANT]
    if ep != -1:
        # FEN may specify an EP target without a pawn that can be captured;
        # prevent generating bogus EP moves.
        captured_sq = ep - 8 if side == C.WHITE else ep + 8
        enemy_pawns = board[C.BP if side == C.WHITE else C.WP]
        if not (enemy_pawns & (np.uint64(1) << captured_sq)):
            ep = -1
    n = 0
    n = _pawns_packed(board[offset], side, enemy, occupied, ep, moves, move_base, n)
    for kind in range(1, 6):
        n = _piece_targets_packed(board[offset+kind], kind, friendly, enemy, enemy_king, occupied, moves, move_base, n)

    rights = state[CASTLING]
    if side == C.WHITE:
        if (board[C.WK] & (np.uint64(1) << 4)) != 0:
            if (rights & 1) and (board[C.WR] & (np.uint64(1) << 7)) != 0:
                if (occupied & np.uint64((1<<5)|(1<<6))) == 0:
                    if not is_square_attacked(4, C.BLACK, board, occupied) and not is_square_attacked(5, C.BLACK, board, occupied) and not is_square_attacked(6, C.BLACK, board, occupied):
                        n = _put_packed(moves, move_base, n, 4, 6, M.KING_CASTLE)
            if (rights & 2) and (board[C.WR] & (np.uint64(1) << 0)) != 0:
                if (occupied & np.uint64((1<<1)|(1<<2)|(1<<3))) == 0:
                    if not is_square_attacked(4, C.BLACK, board, occupied) and not is_square_attacked(3, C.BLACK, board, occupied) and not is_square_attacked(2, C.BLACK, board, occupied):
                        n = _put_packed(moves, move_base, n, 4, 2, M.QUEEN_CASTLE)
    else:
        if (board[C.BK] & (np.uint64(1) << 60)) != 0:
            if (rights & 4) and (board[C.BR] & (np.uint64(1) << 63)) != 0:
                if (occupied & np.uint64((1<<61)|(1<<62))) == 0:
                    if not is_square_attacked(60, C.WHITE, board, occupied) and not is_square_attacked(61, C.WHITE, board, occupied) and not is_square_attacked(62, C.WHITE, board, occupied):
                        n = _put_packed(moves, move_base, n, 60, 62, M.KING_CASTLE)
            if (rights & 8) and (board[C.BR] & (np.uint64(1) << 56)) != 0:
                if (occupied & np.uint64((1<<57)|(1<<58)|(1<<59))) == 0:
                    if not is_square_attacked(60, C.WHITE, board, occupied) and not is_square_attacked(59, C.WHITE, board, occupied) and not is_square_attacked(58, C.WHITE, board, occupied):
                        n = _put_packed(moves, move_base, n, 60, 58, M.QUEEN_CASTLE)
    return n


@njit(cache=True, _nrt=USE_NRT)
def has_legal_noncastle_move_packed(board, state):
    """Early-exit legal move existence probe; castling handled by caller.

    Promotions need only one occupancy test: all four choices block the
    same squares and remove the same enemy piece. No buffers are written.
    """
    side = state[SIDE]
    offset = side * 6
    enemy_offset = (1 - side) * 6
    king = board[offset + 5]
    if king == 0:
        return False
    king_sq = _lsb(king)
    occupied = board[BOTH_OCC]
    enemy_king = board[enemy_offset + 5]
    enemy = board[WHITE_OCC + (1 - side)] & ~enemy_king
    forbidden = board[WHITE_OCC + (side)] | enemy_king
    up = 8 if side == C.WHITE else -8
    start_rank = 1 if side == C.WHITE else 6
    ep = state[EN_PASSANT]
    ep_valid = False
    if 0 <= ep < 64:
        cap = ep - up
        if 0 <= cap < 64:
            ep_valid = bool(board[enemy_offset] & (np.uint64(1) << cap))
    pawns = board[offset]
    while pawns:
        fr = _lsb(pawns)
        pawns &= pawns - np.uint64(1)
        to = fr + up
        if 0 <= to < 64 and not (occupied & (np.uint64(1) << to)):
            if _legal_target(board, occupied, enemy_offset, king_sq, fr, to, to):
                return True
            if fr >> 3 == start_rank:
                to2 = fr + 2 * up
                if not (occupied & (np.uint64(1) << to2)):
                    if _legal_target(board, occupied, enemy_offset, king_sq, fr, to2, to2):
                        return True
        targets = PAWN_ATTACKS[side, fr] & enemy
        while targets:
            to = _lsb(targets)
            targets &= targets - np.uint64(1)
            if _legal_target(board, occupied, enemy_offset, king_sq, fr, to, to):
                return True
        if ep_valid and (PAWN_ATTACKS[side, fr] & (np.uint64(1) << ep)) and not (occupied & (np.uint64(1) << ep)):
            if _legal_target(board, occupied, enemy_offset, king_sq, fr, ep, ep - up):
                return True
    for kind in range(1, 6):
        bb = board[offset + kind]
        while bb:
            fr = _lsb(bb)
            bb &= bb - np.uint64(1)
            if kind == 1:
                targets = KNIGHT_ATTACKS[fr]
            elif kind == 2:
                targets = bishop_attacks(fr, occupied)
            elif kind == 3:
                targets = rook_attacks(fr, occupied)
            elif kind == 4:
                targets = queen_attacks(fr, occupied)
            else:
                targets = KING_ATTACKS[fr]
            targets &= ~forbidden
            while targets:
                to = _lsb(targets)
                targets &= targets - np.uint64(1)
                dest_king = to if kind == 5 else king_sq
                if _legal_target(board, occupied, enemy_offset, dest_king, fr, to, to):
                    return True
    return False
