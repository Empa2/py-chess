"""Experimental iterative qsearch: compare scores, counters and restoration."""
from pathlib import Path

import numpy as np
import pytest

from engine.board import load_fen
from engine.nnue import HIDDEN, load_nnue, refresh_accumulators
from engine.search_legacy import (
    ALL_CHECKS, CHECK_DELTA, CHECK_SEE, MAX_MOVES, MAX_PLY,
    Q_FRAME_SIZE, STOP_CHECK_MASK, _draw_info, _quiescence_iterative
)

from engine.search_reference import _quiescence_recursive
from engine.search_stats import QNODES, create_stats
from engine.zobrist import compute_hash
from engine.movegen import in_check
from engine.constants import BOTH

NET = Path(__file__).resolve().parents[1] / 'nets' / 'nnue_128_v1.bin'
POSITIONS = Path(__file__).resolve().parent / 'data' / 'search' / 'positions.epd'


@pytest.fixture(scope='module')
def network():
    return load_nnue(NET)


def probe(fen, network, iterative, alpha=-10000, beta=10000, checks=ALL_CHECKS,
          ply=0, known=False, stop=False, initial_qnodes=0, prior=()):
    pieces, occupancy, state = load_fen(fen)
    original = [a.copy() for a in (pieces, occupancy, state)]
    ft, bias, out, out_bias = network
    moves = np.empty((MAX_PLY, MAX_MOVES), np.uint16)
    undo = np.empty((MAX_PLY, 7), np.int32)
    undo_hash = np.empty(MAX_PLY, np.uint64)
    key = np.array([compute_hash(pieces, state[0], state[1], state[2])], np.uint64)
    initial_key = key.copy()
    offset = len(prior)
    hashes = np.zeros(offset + MAX_PLY + 1, np.uint64)
    for i, item in enumerate(prior):
        hashes[i] = key[0] if item == 'current' else np.uint64(item)
    hashes[offset + ply] = key[0]
    initial_history = hashes[:offset + ply + 1].copy()
    acc = np.empty((MAX_PLY + 1, 2, HIDDEN), np.int32)
    refresh_accumulators(pieces, ft, bias, acc[ply])
    initial_acc = acc[ply].copy()
    stats = create_stats()
    stats[QNODES] = initial_qnodes
    stop_flag = np.array([stop], np.int32)
    killers = np.zeros((MAX_PLY, 2), np.uint16)
    history = np.zeros((2, 64, 64), np.int32)
    see_cache = np.empty((MAX_PLY, MAX_MOVES), np.int32)
    known_check, known_claimable = -1, False
    if known:
        known_check = int(in_check(state[0], pieces, occupancy[BOTH]))
        automatic, known_claimable = _draw_info(pieces, state, hashes, offset, ply, checks)
        assert not automatic  # Negamax would already resolve automatic draws.
    args = (pieces, occupancy, state, ply, alpha, beta, moves, undo, undo_hash,
            key, hashes, acc, ft, out, out_bias, stats, stop_flag, killers,
            history, see_cache, offset, checks, known_check, bool(known_claimable), -100)
    if iterative:
        workspace = np.empty((MAX_PLY, Q_FRAME_SIZE), np.int32)
        score = _quiescence_iterative(*args, workspace)
    else:
        score = _quiescence_recursive(*args)
    for actual, expected in zip((pieces, occupancy, state), original):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(key, initial_key)
    np.testing.assert_array_equal(acc[ply], initial_acc)
    np.testing.assert_array_equal(hashes[:offset + ply + 1], initial_history)
    return int(score), stats


def compare(fen, network, **kwargs):
    expected, ref = probe(fen, network, False, **kwargs)
    actual, stats = probe(fen, network, True, **kwargs)
    assert actual == expected
    np.testing.assert_array_equal(stats, ref)


@pytest.mark.parametrize('fen', [
    '4k3/pp5p/4p3/3p4/8/8/PP1Q3P/4K3 w - - 0 1',
    '3k4/pp5p/4p3/3p4/8/8/PP1Q3P/4K3 w - - 0 1',
    '4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1',
    '7k/6Q1/6K1/8/8/8/8/8 b - - 0 1',  # checkmate
    '7k/5Q2/6K1/8/8/8/8/8 b - - 0 1',  # stalemate
    '7k/8/8/8/8/8/3P4/4K3 w - - 100 51',
    '7k/8/8/8/8/8/3P4/4K3 w - - 150 76',
    '8/8/8/8/8/8/4K3/7k w - - 0 1',
    '4k3/P7/8/8/8/8/7p/4K3 w - - 0 1',
    '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1',
])
@pytest.mark.parametrize('window', [(-10000, 10000), (-1, 0), (100, 101)])
def test_special_positions(fen, window, network):
    compare(fen, network, alpha=window[0], beta=window[1])


def test_existing_benchmark_positions(network):
    for line in POSITIONS.read_text().splitlines():
        fen = ' '.join(line.split()[:4]) + ' 0 1'
        for checks in (ALL_CHECKS, ALL_CHECKS & ~(CHECK_SEE | CHECK_DELTA)):
            compare(fen, network, checks=checks, ply=3, known=True)


def test_max_ply(network):
    compare('4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1', network, ply=MAX_PLY - 1)


@pytest.mark.parametrize('initial_qnodes', [0, STOP_CHECK_MASK - 1, STOP_CHECK_MASK])
def test_stop_restores_board(network, initial_qnodes):
    # This position has a legal capture; the wide window prevents stand-pat cutoff.
    compare('4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1', network,
            stop=True, initial_qnodes=initial_qnodes)


def test_repetition(network):
    fen = '7k/8/8/8/8/8/3P4/4K3 w - - 8 5'
    compare(fen, network, prior=('current', 123, 'current', 123))
    compare(fen, network, prior=('current', 123) * 4)
