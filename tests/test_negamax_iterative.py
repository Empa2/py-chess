"""Compare iterative negamax against the original recursive search."""
from pathlib import Path

import numpy as np
import pytest

from engine.board import START_FEN, load_fen
from engine.nnue import HIDDEN, load_nnue, refresh_accumulators
from engine.search_legacy import (
    ALL_CHECKS, CHECK_FP, CHECK_NMP, CHECK_RFP, CHECK_LMR, CHECK_LMR_DYNAMIC,
    MAX_MOVES, MAX_PLY, N_FRAME_SIZE, N_MAX_FRAMES, Q_FRAME_SIZE,
    STOP_CHECK_MASK, _negamax_iterative,
)
from engine.search_reference import _negamax_recursive
from engine.search_stats import NODES, NMP_VERIFICATIONS, create_stats
from engine.tt_reference import create_tt
from engine.zobrist import compute_hash

NET = Path(__file__).resolve().parents[1] / 'nets' / 'nnue_128_v1.bin'


@pytest.fixture(scope='module')
def network():
    return load_nnue(NET)


def probe(fn, network, fen, depth, alpha, beta, checks, stop=False):
    p, o, s = load_fen(fen)
    original = [a.copy() for a in (p, o, s)]
    ft, bias, out, out_bias = network
    ply = 1
    moves = np.empty((MAX_PLY, MAX_MOVES), np.uint16)
    undo = np.empty((MAX_PLY, 7), np.int32)
    undo_hash = np.empty(MAX_PLY, np.uint64)
    key = np.array([compute_hash(p, s[0], s[1], s[2])], np.uint64)
    initial_key = key.copy()
    hashes = np.zeros(MAX_PLY + 1, np.uint64)
    hashes[ply] = key[0]
    acc = np.empty((MAX_PLY + 1, 2, HIDDEN), np.int32)
    refresh_accumulators(p, ft, bias, acc[ply])
    initial_acc = acc[ply].copy()
    stats = create_stats()
    if stop:
        stats[NODES] = STOP_CHECK_MASK - (1 if stop == 2 else 0)
    tt = create_tt(1)
    killers = np.zeros((MAX_PLY, 2), np.uint16)
    history = np.zeros((2, 64, 64), np.int32)
    quiet_tried = np.zeros((MAX_PLY, MAX_MOVES), np.uint16)
    see_cache = np.empty((MAX_PLY, MAX_MOVES), np.int32)
    qstack = np.empty((MAX_PLY, Q_FRAME_SIZE), np.int32)
    args = (p, o, s, depth, ply, alpha, beta, moves, undo, undo_hash, key,
            hashes, acc, ft, out, out_bias, tt, stats, np.array([bool(stop)], np.int32),
            killers, history, quiet_tried, see_cache, 0, checks, True,
            -100, 120, 3, (150 << 2) | 1, qstack)
    if fn is _negamax_iterative:
        score = fn(*args, np.empty((N_MAX_FRAMES, N_FRAME_SIZE), np.int32),
                   np.empty(N_MAX_FRAMES, np.uint64))
    else:
        score = fn(*args)
    for actual, expected in zip((p, o, s), original):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(key, initial_key)
    np.testing.assert_array_equal(acc[ply], initial_acc)
    assert hashes[ply] == initial_key[0]
    return int(score), stats, killers, history, tt


@pytest.mark.parametrize('fen,depth,alpha,beta,checks,stop,verify', [
    (START_FEN, 0, -10000, 10000, ALL_CHECKS, False, False),
    (START_FEN, 4, -10000, 10000, ALL_CHECKS, False, False),
    (START_FEN, 5, -10000, 10000, ALL_CHECKS | CHECK_LMR | CHECK_LMR_DYNAMIC | CHECK_RFP | CHECK_FP, False, False),
    # Low beta and RFP disabled: exercise NMP verification at the same board ply.
    (START_FEN, 6, -10001, -10000, (ALL_CHECKS | CHECK_NMP) & ~(CHECK_RFP | CHECK_FP), False, True),
    ('7k/6Q1/6K1/8/8/8/8/8 b - - 0 1', 3, -10000, 10000, ALL_CHECKS, False, False),
    ('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1', 3, -10000, 10000, ALL_CHECKS, False, False),
    (START_FEN, 4, -10000, 10000, ALL_CHECKS, True, False),
    (START_FEN, 4, -10000, 10000, ALL_CHECKS, 2, False),
])
def test_negamax_parity(network, fen, depth, alpha, beta, checks, stop, verify):
    args = (network, fen, depth, alpha, beta, checks, stop)
    ref = probe(_negamax_recursive, *args)
    got = probe(_negamax_iterative, *args)
    assert got[0] == ref[0]
    for actual, expected in zip(got[1:4], ref[1:4]):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(got[4], ref[4]):
        np.testing.assert_array_equal(actual, expected)
    if verify:
        assert got[1][NMP_VERIFICATIONS] > 0
