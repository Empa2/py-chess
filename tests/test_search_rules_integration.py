"""Focused integration tests for V5.1 draw classification (no NNUE needed)."""
import numpy as np
from engine.board import load_fen
from engine.zobrist import compute_hash
from engine.search_legacy import _draw_info


def _position(fen):
    pieces, occupancy, state = load_fen(fen)
    key = compute_hash(pieces, state[0], state[1], state[2])
    return pieces, state, key


def test_dead_position_is_automatic():
    pieces, state, key = _position('8/8/8/8/8/8/4K3/7k w - - 0 1')
    assert _draw_info(pieces, state, np.array([key], dtype=np.uint64), 0, 0) == (1, 0)


def test_50_move_claim_is_not_automatic():
    pieces, state, key = _position('7k/8/8/8/8/8/3P4/4K3 w - - 100 51')
    assert _draw_info(pieces, state, np.array([key], dtype=np.uint64), 0, 0) == (0, 1)


def test_75_move_is_automatic():
    pieces, state, key = _position('7k/8/8/8/8/8/3P4/4K3 w - - 150 76')
    assert _draw_info(pieces, state, np.array([key], dtype=np.uint64), 0, 0) == (1, 1)


def test_threefold_with_prior_history():
    pieces, state, key = _position('7k/8/8/8/8/8/3P4/4K3 w - - 8 5')
    other = np.uint64(987654321)
    hashes = np.array([key, other, key, other, key], dtype=np.uint64)
    assert _draw_info(pieces, state, hashes, 4, 0) == (0, 1)


def test_fivefold_with_prior_history():
    pieces, state, key = _position('7k/8/8/8/8/8/3P4/4K3 w - - 16 9')
    other = np.uint64(987654321)
    hashes = np.array([key, other, key, other, key, other, key, other, key], dtype=np.uint64)
    assert _draw_info(pieces, state, hashes, 8, 0) == (1, 1)
