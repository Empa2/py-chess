"""Four-way, fixed-memory Numba transposition table (no classes).

A table is a tuple of NumPy arrays.  Every bucket has four slots.
No Python allocations occur during Numba probe/store.

Keys are FULL 64-bit Zobrist keys, not partial tags.
Scores stored at a node use mate-distance normalization with ply.

The table is intended for a single search thread; it is not thread-safe.
"""
import numpy as np
from numba import njit
from .config import USE_NRT

# Bound semantics (as seen by the side to move):
TT_EXACT = 0
TT_LOWER = 1  # fail-high: actual score >= stored score
TT_UPPER = 2  # fail-low: actual score <= stored score

WAYS = 4
MATE_SCORE = 30000
MAX_PLY = 128
MATE_THRESHOLD = MATE_SCORE - MAX_PLY

# Tuple offsets: constants compile away inside @njit.
KEYS = 0
SCORES = 1
DEPTHS = 2
MOVES = 3
FLAGS = 4
AGES = 5
GENERATION = 6

# 8+4+2+2+1+1 = 18 bytes per slot, using separate arrays.
BYTES_PER_SLOT = 18


def create_tt(size_mb=64):
    """Allocate largest power-of-two bucket count fitting within size_mb MiB.

    Minimum allocation is one 4-entry bucket (72 bytes).
    Returns a tuple of arrays (not a Python object with methods).
    """
    if not np.isfinite(size_mb) or size_mb <= 0:
        raise ValueError('size_mb must be a positive finite number')
    budget = int(size_mb * 1024 * 1024)
    max_buckets = max(1, budget // (WAYS * BYTES_PER_SLOT))
    buckets = 1 << (max_buckets.bit_length() - 1)
    shape = (buckets, WAYS)
    keys = np.zeros(shape, dtype=np.uint64)
    scores = np.zeros(shape, dtype=np.int32)
    depths = np.full(shape, -1, dtype=np.int16)  # -1 => empty, key=0 is valid
    moves = np.zeros(shape, dtype=np.uint16)  # 0 => no preferred move
    flags = np.zeros(shape, dtype=np.uint8)
    ages = np.zeros(shape, dtype=np.uint8)
    generation = np.zeros(1, dtype=np.uint8)
    return (keys, scores, depths, moves, flags, ages, generation)


def clear_tt(tt):
    """Invalidate all slots, preserving allocated memory."""
    tt[DEPTHS].fill(-1)
    tt[GENERATION][0] = 0


def prepare_tt_for_search(tt):
    """Retain hash moves, invalidate positive-depth bounds from earlier searches.

    Repetition and halfmove context are not in the position key. Depth zero
    entries remain available for ordering; search probes for bounds only at
    positive depth. Empty slots (-1) remain empty. No allocation or change
    to the compiled probe/store path. Call only when no search owns the TT.
    """
    np.minimum(tt[DEPTHS], 0, out=tt[DEPTHS])


def new_generation(tt):
    """Call once at the beginning of each new root search."""
    tt[GENERATION][0] = np.uint8((int(tt[GENERATION][0]) + 1) & 255)


def tt_size_bytes(tt):
    return sum(a.nbytes for a in tt)


def tt_capacity(tt):
    return tt[KEYS].size


@njit(inline='always')
def score_to_tt(score, ply):
    """Turn root-relative mate distance into position-relative mate score."""
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


@njit(inline='always')
def score_from_tt(score, ply):
    if score >= MATE_THRESHOLD:
        return score - ply
    if score <= -MATE_THRESHOLD:
        return score + ply
    return score


@njit(inline='always')
def _bucket(tt, key):
    # Power-of-two number of buckets. Convert before masking for Numba typing.
    return int(key & np.uint64(tt[KEYS].shape[0] - 1))


@njit(cache=True, inline="always")
def probe_tt(tt, key, depth, alpha, beta, ply):
    """Return (found, cutoff, score, best_move, stored_depth, flag).

    Even if insufficient depth or bound cannot be used for cutoff, return
    found=True and best_move for move ordering. Never treat score as exact
    unless cutoff=True (or inspect flag and stored_depth independently).
    """
    bucket = _bucket(tt, key)
    for way in range(WAYS):
        if tt[DEPTHS][bucket, way] >= 0 and tt[KEYS][bucket, way] == key:
            stored_depth = int(tt[DEPTHS][bucket, way])
            flag = int(tt[FLAGS][bucket, way])
            best_move = int(tt[MOVES][bucket, way])
            score = score_from_tt(int(tt[SCORES][bucket, way]), ply)
            cutoff = (stored_depth >= depth and (
                flag == TT_EXACT or
                (flag == TT_LOWER and score >= beta) or
                (flag == TT_UPPER and score <= alpha)
            ))
            return True, cutoff, score, best_move, stored_depth, flag
    return False, False, 0, 0, -1, -1


@njit(cache=True, _nrt=USE_NRT)
def store_tt(tt, key, depth, score, flag, best_move, ply):
    """Store with same-key depth preference, aging, and depth-based eviction.

    Incoming entries for an already present key replace if at least as deep,
    if the old entry is from another generation, or if EXACT improves a
    same-depth bound. A shallower entry in the same generation can still
    improve the hash move without destroying the saved bound.

    For collisions: prefer an empty slot, then the oldest/shallowest slot.
    """
    if depth < 0 or depth > 32767:
        raise ValueError('TT depth outside int16 range')
    if flag < TT_EXACT or flag > TT_UPPER:
        raise ValueError('Invalid TT bound')
    bucket = _bucket(tt, key)
    generation = int(tt[GENERATION][0])

    # 1. Same position: keep the best known information.
    for way in range(WAYS):
        old_depth = int(tt[DEPTHS][bucket, way])
        if old_depth >= 0 and tt[KEYS][bucket, way] == key:
            old_flag = int(tt[FLAGS][bucket, way])
            old_age = int(tt[AGES][bucket, way])
            replace = (depth > old_depth or
                       (depth == old_depth and (flag == TT_EXACT or old_flag != TT_EXACT)) or
                       old_age != generation)
            if not replace:
                if best_move != 0:
                    tt[MOVES][bucket, way] = np.uint16(best_move)
                return
            _write_slot(tt, bucket, way, key, depth, score, flag,
                        best_move, ply, generation)
            return

    # 2. Find empty, else prefer stale slots and shallower results.
    victim = 0
    lowest_priority = 1_000_000
    for way in range(WAYS):
        old_depth = int(tt[DEPTHS][bucket, way])
        if old_depth < 0:
            victim = way
            break
        age = (generation - int(tt[AGES][bucket, way])) & 255
        # Age dominates depth within a practical 128-ply search;
        # cap age distance to avoid over-weighting ancient entries.
        priority = old_depth - min(age, 127) * 256
        if priority < lowest_priority:
            lowest_priority = priority
            victim = way
    _write_slot(tt, bucket, victim, key, depth, score, flag,
                best_move, ply, generation)


@njit(inline='always')
def _write_slot(tt, bucket, way, key, depth, score, flag,
                best_move, ply, generation):
    tt[KEYS][bucket, way] = key
    tt[SCORES][bucket, way] = np.int32(score_to_tt(score, ply))
    tt[DEPTHS][bucket, way] = np.int16(depth)
    tt[MOVES][bucket, way] = np.uint16(best_move)
    tt[FLAGS][bucket, way] = np.uint8(flag)
    tt[AGES][bucket, way] = np.uint8(generation)
