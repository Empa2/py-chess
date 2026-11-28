"""Run with: python -m pytest tests/test_nnue.py -q

These tests use a deterministic synthetic Bullet-format fixture, not a trained net.
An additional test loads your real checkpoint if NNUE_WEIGHTS is set.
"""
import os
from pathlib import Path
import numpy as np
import pytest

from engine.nnue import (
    load_nnue, create_accumulators, feature_indices, refresh_accumulators,
    evaluate_accumulators, evaluate, INPUTS, HIDDEN, QA, QB, MODEL_BYTES,
)


def pieces_from_fen(fen):
    result = np.zeros(12, dtype=np.uint64)
    names = 'PNBRQKpnbrqk'
    for rank_from_top, rank in enumerate(fen.split()[0].split('/')):
        file = 0
        for token in rank:
            if token.isdigit():
                file += int(token)
            else:
                p = names.index(token)
                sq = (7 - rank_from_top) * 8 + file
                result[p] |= np.uint64(1) << np.uint64(sq)
                file += 1
    return result


def synthetic_weights():
    ft = np.empty((INPUTS, HIDDEN), dtype=np.int16)
    for f in range(INPUTS):
        for j in range(HIDDEN):
            ft[f, j] = ((f * 13 + j * 7) % 11) - 5
    bias = np.full(HIDDEN, 20, dtype=np.int16)
    out = np.array([((j * 31) % 23) - 11 for j in range(2 * HIDDEN)], dtype=np.int16)
    return ft, bias, out, -123


def reference_eval(pieces, side, ft, bias, out, out_bias):
    """Independent straightforward Python reference (no Numba, no shared accumulators)."""
    views = [[int(v) for v in bias], [int(v) for v in bias]]
    for p in range(12):
        b = int(pieces[p])
        for sq in range(64):
            if (b >> sq) & 1:
                k = p % 6
                c = p // 6
                fw = k * 64 + c * 384 + sq
                fb = k * 64 + (1 - c) * 384 + (sq ^ 56)
                for j in range(HIDDEN):
                    views[0][j] += int(ft[fw, j])
                    views[1][j] += int(ft[fb, j])
    us, them = views[side], views[1-side]
    raw = 0
    for j in range(HIDDEN):
        a = max(0, min(QA, us[j]))
        b = max(0, min(QA, them[j]))
        raw += a*a*int(out[j]) + b*b*int(out[HIDDEN+j])
    trunc = lambda x, d: x // d if x >= 0 else -((-x)//d)
    return trunc((trunc(raw, QA) + out_bias) * 400, QA*QB)


def write_fake_file(path, weights):
    ft, bias, out, out_bias = weights
    # Each feature is contiguous; preserve nonzero padding to test acceptance.
    blob = np.concatenate((ft.ravel(), bias, out,
        np.array([out_bias], dtype=np.int16))).astype('<i2').tobytes()
    blob += b'Z' * (MODEL_BYTES - len(blob))
    path.write_bytes(blob)


def test_binary_layout(tmp_path):
    weights = synthetic_weights()
    filename = tmp_path / 'quantised.bin'
    write_fake_file(filename, weights)
    actual = load_nnue(filename)
    for a, b in zip(actual[:3], weights[:3]):
        assert np.array_equal(a, b)
    assert actual[3] == weights[3]


def test_bad_size(tmp_path):
    filename = tmp_path / 'quantised.bin'
    filename.write_bytes(b'\x00' * 6)
    with pytest.raises(ValueError):
        load_nnue(filename)


def test_bullet_feature_mapping():
    assert feature_indices(0, 12) == (12, 384 + (12 ^ 56))  # white pawn e2
    assert feature_indices(6, 52) == (384 + 52, 52 ^ 56)  # black pawn e7
    assert feature_indices(5, 4) == (5 * 64 + 4, 384 + 5 * 64 + (4 ^ 56))


@pytest.mark.parametrize('fen,side', [
    ('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1', 0),
    ('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1', 1),
    ('8/5k2/8/4p3/3P4/8/5K2/8 w - - 0 1', 0),
    ('8/5k2/8/4p3/3P4/8/5K2/8 b - - 0 1', 1),
    ('7k/P7/8/8/8/8/8/K7 w - - 0 1', 0),
])
def test_full_evaluation_vs_independent_reference(fen,side):
    weights = synthetic_weights()
    pieces = pieces_from_fen(fen)
    acc = create_accumulators()
    refresh_accumulators(pieces, weights[0], weights[1], acc)
    expected = reference_eval(pieces, side, *weights)
    assert evaluate_accumulators(acc, side, weights[2], weights[3]) == expected
    assert evaluate(pieces, side, *weights) == expected


def test_refresh_overwrites_accumulators():
    weights = synthetic_weights()
    pieces = pieces_from_fen('8/5k2/8/4p3/3P4/8/5K2/8 w - - 0 1')
    acc = np.full((2, HIDDEN), -999, dtype=np.int32)
    refresh_accumulators(pieces, weights[0], weights[1], acc)
    original = acc.copy()
    refresh_accumulators(pieces, weights[0], weights[1], acc)
    assert np.array_equal(acc, original)


def test_real_checkpoint_if_supplied():
    path = os.environ.get('NNUE_WEIGHTS')
    if not path:
        pytest.skip('Set NNUE_WEIGHTS to your Bullet quantised.bin')
    weights = load_nnue(path)
    pieces = pieces_from_fen('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1')
    result = evaluate(pieces, 0, *weights)
    assert isinstance(result, (int, np.integer))
    assert -30000 < result < 30000
