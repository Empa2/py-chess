"""Aligned 16-byte structured transposition table; legacy bucket count preserved."""

import numpy as np
from numba import njit

from .config import USE_NRT
from .prefetch import prefetch_read

# Bound semantics (as seen by the side to move):
TT_EXACT = 0
TT_LOWER = 1  # fail-high: actual score >= stored score
TT_UPPER = 2  # fail-low: actual score <= stored score

WAYS = 4
MATE_SCORE = 30000
MAX_PLY = 128
MATE_THRESHOLD = MATE_SCORE - MAX_PLY

ENTRIES = 0
GENERATION = 1
BYTES_PER_SLOT = 16

ENTRY = np.dtype(
    [
        ("key", np.uint64),
        ("score", np.int16),
        ("move", np.uint16),
        ("depth", np.int16),
        ("flag", np.uint8),
        ("age", np.uint8),
    ],
    align=True,
)
assert ENTRY.itemsize == 16


def _allocate(buckets):
    raw = np.empty(buckets * 64 + 63, dtype=np.uint8)
    start = (-raw.ctypes.data) % 64
    entries = raw[start : start + buckets * 64].view(ENTRY).reshape(buckets, WAYS)
    entries[:] = np.zeros((), dtype=ENTRY)
    entries["depth"].fill(-1)
    return entries, np.zeros(1, dtype=np.uint8)


def create_tt(size_mb=64):
    if not np.isfinite(size_mb) or size_mb <= 0:
        raise ValueError("size_mb must be a positive finite number")
    max_buckets = max(1, int(size_mb * 1024 * 1024) // (WAYS * 18))
    return _allocate(1 << (max_buckets.bit_length() - 1))


def clear_tt(tt):
    tt[0]["depth"].fill(-1)
    tt[1][0] = 0


def prepare_tt_for_search(tt):
    np.minimum(tt[0]["depth"], 0, out=tt[0]["depth"])


def new_generation(tt):
    tt[1][0] = np.uint8((int(tt[1][0]) + 1) & 255)


def tt_capacity(tt):
    return tt[0].size


def tt_size_bytes(tt):
    return sum(a.nbytes for a in tt)


@njit(inline="always")
def score_to_tt(score, ply):
    """Turn root-relative mate distance into position-relative mate score."""
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


@njit(inline="always")
def score_from_tt(score, ply):
    if score >= MATE_THRESHOLD:
        return score - ply
    if score <= -MATE_THRESHOLD:
        return score + ply
    return score


@njit(inline="always")
def _bucket(tt, key):
    # Power-of-two number of buckets. Convert before masking for Numba typing.
    return int(key & np.uint64(tt[0].shape[0] - 1))


@njit(inline="always")
def prefetch_tt(tt, key):
    """Prefetch the aligned 64-byte bucket for a position."""

    bucket = key & np.uint64(tt[0].shape[0] - 1)

    byte_offset = bucket << 6

    address = np.uintp(tt[0].ctypes.data + byte_offset)

    prefetch_read(address)


@njit(cache=True, inline="always")
def probe_tt(tt, key, depth, alpha, beta, ply):
    """Return (found, cutoff, score, best_move, stored_depth, flag).

    Even if insufficient depth or bound cannot be used for cutoff, return
    found=True and best_move for move ordering. Never treat score as exact
    unless cutoff=True (or inspect flag and stored_depth independently).
    """

    # V18d.2: Four contiguous entries per bucket.
    base = _bucket(tt, key) << 2
    entries = tt[0].flat

    for way in range(WAYS):
        entry_index = np.uint64(base + way)
        entry = entries[entry_index]

        # V18d.1: Key-first probing.
        if entry["key"] == key and entry["depth"] >= 0:
            stored_depth = int(entry["depth"])
            flag = int(entry["flag"])
            best_move = int(entry["move"])

            score = score_from_tt(int(entry["score"]), ply)

            cutoff = stored_depth >= depth and (
                flag == TT_EXACT
                or (flag == TT_LOWER and score >= beta)
                or (flag == TT_UPPER and score <= alpha)
            )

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
        raise ValueError("TT depth outside int16 range")
    if flag < TT_EXACT or flag > TT_UPPER:
        raise ValueError("Invalid TT bound")
    bucket = _bucket(tt, key)
    generation = int(tt[1][0])

    # 1. Same position: keep the best known information.
    for way in range(WAYS):
        old_depth = int(tt[0][bucket, way]["depth"])
        if old_depth >= 0 and tt[0][bucket, way]["key"] == key:
            old_flag = int(tt[0][bucket, way]["flag"])
            old_age = int(tt[0][bucket, way]["age"])
            replace = (
                depth > old_depth
                or (depth == old_depth and (flag == TT_EXACT or old_flag != TT_EXACT))
                or old_age != generation
            )
            if not replace:
                if best_move != 0:
                    tt[0][bucket, way]["move"] = best_move
                return
            _write_slot(tt, bucket, way, key, depth, score, flag, best_move, ply, generation)
            return

    # 2. Find empty, else prefer stale slots and shallower results.
    victim = 0
    lowest_priority = 1_000_000
    for way in range(WAYS):
        old_depth = int(tt[0][bucket, way]["depth"])
        if old_depth < 0:
            victim = way
            break
        age = (generation - int(tt[0][bucket, way]["age"])) & 255
        # Age dominates depth within a practical 128-ply search;
        # cap age distance to avoid over-weighting ancient entries.
        priority = old_depth - min(age, 127) * 256
        if priority < lowest_priority:
            lowest_priority = priority
            victim = way
    _write_slot(tt, bucket, victim, key, depth, score, flag, best_move, ply, generation)


@njit(inline="always")
def _write_slot(tt, bucket, way, key, depth, score, flag, best_move, ply, generation):
    normalized = score_to_tt(score, ply)
    if normalized < -32768 or normalized > 32767:
        raise ValueError("Packed TT score outside int16 range")
    tt[0][bucket, way]["key"] = key
    tt[0][bucket, way]["move"] = best_move
    tt[0][bucket, way]["score"] = normalized
    tt[0][bucket, way]["depth"] = depth
    tt[0][bucket, way]["flag"] = flag
    tt[0][bucket, way]["age"] = generation
