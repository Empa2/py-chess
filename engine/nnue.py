"""Bullet Chess768 (768 -> 128)x2 -> 1, exact integer evaluation."""
from pathlib import Path
import numpy as np
from numba import njit
from .config import USE_NRT

INPUTS = 768
HIDDEN = 128
QA = 255
QB = 64
EVAL_SCALE = 400
MODEL_BYTES = 197440


def load_nnue(path):
    p = Path(path)
    if p.stat().st_size != MODEL_BYTES:
        raise ValueError(f'Wrong NNUE size: {p.stat().st_size} bytes (expected {MODEL_BYTES})')
    data = np.fromfile(p, dtype='<i2')
    n = INPUTS * HIDDEN
    ft = data[:n].reshape(INPUTS, HIDDEN).copy()
    bias = data[n:n+HIDDEN].copy()
    out = data[n+HIDDEN:n+3*HIDDEN].copy()
    out_bias = int(data[n+3*HIDDEN])
    # Conservative bounds for any position with at most 32 pieces.
    bound = np.sort(np.abs(ft.astype(np.int64)), axis=0)[-32:].sum(axis=0)
    bound += np.abs(bias.astype(np.int64))
    if np.any(bound > 32767):
        raise ValueError('NNUE weights exceed safe int16 accumulator bounds')
    output_bound = QA**2 * int(np.abs(out.astype(np.int64)).sum())
    if (output_bound > 2**31-1 or
            (output_bound // QA + abs(out_bias)) * EVAL_SCALE > 2**31-1):
        raise ValueError('NNUE weights exceed safe int32 output bounds')
    return ft, bias, out, out_bias


@njit(inline='always')
def _trunc_div(n, d):
    if n >= 0:
        return n // d
    return -((-n) // d)


@njit(inline='always')
def feature_indices(piece, square):
    kind = piece % 6
    colour = piece // 6
    return (64 * kind + 384 * colour + square,
            64 * kind + 384 * (1-colour) + (square ^ 56))


@njit(cache=True)
def refresh_accumulators(pieces, ft, bias, accumulators):
    for j in range(HIDDEN):
        accumulators[0, j] = bias[j]
        accumulators[1, j] = bias[j]
    for piece in range(12):
        bits = pieces[piece]
        while bits != np.uint64(0):
            sq = 0
            b = bits
            while (b & np.uint64(1)) == np.uint64(0):
                b >>= np.uint64(1)
                sq += 1
            fw, fb = feature_indices(piece, sq)
            for j in range(HIDDEN):
                accumulators[0, j] += ft[fw, j]
                accumulators[1, j] += ft[fb, j]
            bits &= bits - np.uint64(1)


@njit(cache=True, _nrt=USE_NRT)
def evaluate_accumulators(accumulators, side, output_weights, output_bias):
    us = side
    them = 1-side
    total_us = np.int32(0)
    total_them = np.int32(0)
    for j in range(HIDDEN):
        a = np.int32(min(max(accumulators[us, j], 0), QA))
        b = np.int32(min(max(accumulators[them, j], 0), QA))
        total_us = np.int32(total_us + a*a*np.int32(output_weights[j]))
        total_them = np.int32(total_them + b*b*np.int32(output_weights[HIDDEN+j]))
    total = np.int32(total_us + total_them)
    total = np.int32(_trunc_div(total, QA) + output_bias)
    total = np.int32(total * EVAL_SCALE)
    return _trunc_div(total, QA*QB)


@njit(cache=True)
def evaluate(pieces, side, ft, bias, output_weights, output_bias):
    acc = np.empty((2, HIDDEN), dtype=np.int16)
    refresh_accumulators(pieces, ft, bias, acc)
    return evaluate_accumulators(acc, side, output_weights, output_bias)


def create_accumulators():
    return np.empty((2, HIDDEN), dtype=np.int16)
