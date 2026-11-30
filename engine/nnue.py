"""Bullet Chess768 (768 -> 128)x2 -> 1, full-refresh reference evaluator.

Use with LERF bitboards: a1=0, h8=63; piece order WP WN WB WR WQ WK BP ... BK.

Weights are int16, as exported by examples/progression/1_simple.rs:
    l0 weights and bias *255, output weights *64, output bias * (255*64).
The result is centipawns relative to side to move.

This module deliberately does NOT update accumulator during make/unmake yet.
"""
from pathlib import Path
import numpy as np
from numba import njit

INPUTS = 768
HIDDEN = 128
QA = 255
QB = 64
EVAL_SCALE = 400
MODEL_BYTES = 197440  # for this exact architecture, with 64-byte padding


def load_nnue(path):
    """Return (feature_weights [768,128], feature_bias [128], output_weights [256], output_bias).

    Feature-major weights are contiguous, which is useful for incremental updates.
    """
    p = Path(path)
    if p.stat().st_size != MODEL_BYTES:
        raise ValueError(f"Wrong NNUE size: {p.stat().st_size} bytes (expected {MODEL_BYTES})")
    data = np.fromfile(p, dtype='<i2')
    offset = 0

    def read(n):
        nonlocal offset
        result = data[offset:offset + n]
        if result.size != n:
            raise ValueError('Truncated NNUE weights')
        offset += n
        return result

    # Bullet stores an (128 x 768) affine matrix column-major, so each feature
    # owns a contiguous array of 128 neuron weights.
    ft = read(INPUTS * HIDDEN).reshape((INPUTS, HIDDEN)).copy()
    bias = read(HIDDEN).copy()
    out = read(2 * HIDDEN).copy()
    out_bias = int(read(1)[0])
    return ft, bias, out, out_bias


@njit(inline='always')
def _trunc_div(n, d):
    """Rust i32 division truncates toward zero; Python // floors negatives."""
    if n >= 0:
        return n // d
    return -((-n) // d)


@njit(inline='always')
def feature_indices(piece, square):
    """Return (white-perspective, black-perspective) Chess768 indices.

    Piece indices 0..5 are white, 6..11 are black; type order P N B R Q K.
    These are independent of which side is to move.
    """
    kind = piece % 6
    colour = piece // 6
    fw = 64 * kind + 384 * colour + square
    fb = 64 * kind + 384 * (1 - colour) + (square ^ 56)
    return fw, fb


@njit(cache=True)
def refresh_accumulators(pieces, ft, bias, accumulators):
    """Rebuild both accumulators in-place into int32[2,128].

    accumulators[0] is white's view, [1] is black's view.
    """
    for j in range(HIDDEN):
        v = np.int32(bias[j])
        accumulators[0, j] = v
        accumulators[1, j] = v

    for piece in range(12):
        bits = pieces[piece]
        while bits != np.uint64(0):
            # This Numba function avoids Python int/uint64 conversions during search.
            sq = 0
            b = bits
            while (b & np.uint64(1)) == np.uint64(0):
                b >>= np.uint64(1)
                sq += 1
            fw, fb = feature_indices(piece, sq)
            for j in range(HIDDEN):
                accumulators[0, j] += np.int32(ft[fw, j])
                accumulators[1, j] += np.int32(ft[fb, j])
            bits &= bits - np.uint64(1)


@njit(cache=True)
def evaluate_accumulators(accumulators, side, output_weights, output_bias):
    """Evaluate using Bullet's exact two-stage integer scaling; returns STM cp."""
    us = side
    them = 1 - side
    total = np.int64(0)
    for j in range(HIDDEN):
        a = accumulators[us, j]
        if a < 0:
            a = 0
        elif a > QA:
            a = QA
        b = accumulators[them, j]
        if b < 0:
            b = 0
        elif b > QA:
            b = QA
        total += np.int64(a * a) * np.int64(output_weights[j])
        total += np.int64(b * b) * np.int64(output_weights[HIDDEN + j])
    total = _trunc_div(total, QA)
    total += np.int64(output_bias)
    total *= EVAL_SCALE
    return _trunc_div(total, QA * QB)


@njit(cache=True)
def evaluate_accumulators_at_ply(accumulators, ply, side, output_weights, output_bias):
    """Evaluate a stack frame directly, without constructing an array view."""
    us = side
    them = 1 - side
    total = np.int64(0)
    for j in range(HIDDEN):
        a = accumulators[ply, us, j]
        if a < 0:
            a = 0
        elif a > QA:
            a = QA
        b = accumulators[ply, them, j]
        if b < 0:
            b = 0
        elif b > QA:
            b = QA
        total += np.int64(a * a) * np.int64(output_weights[j])
        total += np.int64(b * b) * np.int64(output_weights[HIDDEN + j])
    total = _trunc_div(total, QA)
    total += np.int64(output_bias)
    total *= EVAL_SCALE
    return _trunc_div(total, QA * QB)


@njit(cache=True)
def evaluate(pieces, side, ft, bias, output_weights, output_bias):
    """Standalone full-refresh evaluator, slower than future incremental eval."""
    acc = np.empty((2, HIDDEN), dtype=np.int32)
    refresh_accumulators(pieces, ft, bias, acc)
    return evaluate_accumulators(acc, side, output_weights, output_bias)


def create_accumulators():
    return np.empty((2, HIDDEN), dtype=np.int32)
