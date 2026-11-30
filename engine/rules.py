"""Conservative, Numba-compatible draw-rule helpers for PyChess.

Works with engine.board's 12 bitboards and state[HALFMOVE].
This module does NOT adjudicate checkmate/stalemate: callers must ensure
checkmate takes precedence over the automatic 75-move rule, and must treat
claimable draws as an *option*, not as a compulsory terminal result.

Hash history convention for repetition_count:
    hashes[0:length] contains consecutive positions, including current one
    at hashes[length - 1]. The complete relevant game history must be supplied
    for real-game repetition decisions (search-path-only history is insufficient).

Important: engine.zobrist currently hashes pseudo-legal EP availability. In rare
pinned-en-passant situations it does not have exact FIDE repetition identity.
The helpers below use supplied keys unchanged; exact FIDE adjudication requires
fixing/normalizing that hash behavior separately.
"""
import numpy as np
from numba import njit

from . import constants as C
from .board import HALFMOVE
from .bitboard import pop_count

# Bit flags returned by draw_flags(). These can occur together.
DEAD_POSITION = 1
FIFTY_MOVE_CLAIM = 2
SEVENTY_FIVE_MOVE_AUTO = 4
THREEFOLD_CLAIM = 8
FIVEFOLD_AUTO = 16


@njit(cache=True)
def is_basic_dead_position(pieces):
    """Recognize only safe subsets of FIDE dead positions.

    True for K vs K, K+single bishop/knight vs K, and positions containing
    kings and bishops ONLY where every bishop moves on the same square color.
    Returns False for cases we do not prove dead (e.g. K+NN vs K).
    """
    if (pieces[C.WP] | pieces[C.BP] | pieces[C.WR] | pieces[C.BR] |
            pieces[C.WQ] | pieces[C.BQ]) != np.uint64(0):
        return False

    wn = pieces[C.WN]
    bn = pieces[C.BN]
    wb = pieces[C.WB]
    bb = pieces[C.BB]
    minors = pop_count(wn) + pop_count(bn) + pop_count(wb) + pop_count(bb)
    if minors <= 1:
        return True
    if wn != 0 or bn != 0:
        return False

    # Bishops only: all bishops must occupy squares of one color.
    bishops = wb | bb
    seen_light = False
    seen_dark = False
    for sq in range(64):
        if bishops & (np.uint64(1) << np.uint64(sq)):
            if ((sq // 8 + sq % 8) & 1) == 0:
                seen_light = True
            else:
                seen_dark = True
            if seen_light and seen_dark:
                return False
    return True


@njit(cache=True, inline="always")
def repetition_count(hashes, length, halfmove_clock):
    """Count occurrences of current position (including current), same side.

    No earlier than the last irreversible pawn move/capture. Positions must be
    consecutive and include the current position at index length-1.
    """
    if length <= 0:
        return 0
    current_index = length - 1
    first = max(0, current_index - halfmove_clock)
    key = hashes[current_index]
    occurrences = 0
    for i in range(current_index, first - 1, -2):
        if hashes[i] == key:
            occurrences += 1
    return occurrences


@njit(cache=True)
def draw_flags(pieces, state, hashes, history_length):
    """Return a bitmask of rule conditions, NOT a final game adjudication.

    A claimable condition is optional. Automatic conditions are subject to
    checkmate precedence (handled by caller). The returned flags may overlap.
    """
    flags = 0
    if is_basic_dead_position(pieces):
        flags |= DEAD_POSITION
    half = int(state[HALFMOVE])
    if half >= 100:
        flags |= FIFTY_MOVE_CLAIM
    if half >= 150:
        flags |= SEVENTY_FIVE_MOVE_AUTO
    repetitions = repetition_count(hashes, history_length, half)
    if repetitions >= 3:
        flags |= THREEFOLD_CLAIM
    if repetitions >= 5:
        flags |= FIVEFOLD_AUTO
    return flags


@njit(cache=True)
def is_automatic_draw(flags):
    return (flags & (DEAD_POSITION | SEVENTY_FIVE_MOVE_AUTO | FIVEFOLD_AUTO)) != 0


@njit(cache=True)
def can_claim_draw(flags):
    return (flags & (FIFTY_MOVE_CLAIM | THREEFOLD_CLAIM)) != 0
