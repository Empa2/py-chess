"""Null-move hash must equal a full recomputation, including EP identity."""
import numpy as np
import pytest
from engine.board import START_FEN, load_packed_fen, SIDE, CASTLING, EN_PASSANT
from engine.zobrist import compute_hash, null_move_hash, SIDE_KEY, EN_PASSANT_KEYS


@pytest.mark.parametrize('fen, ep_hashed', [
    (START_FEN, False),
    ('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1', False),
    ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', True),
    ('4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1', True),
    ('4k3/8/8/3p4/8/8/8/4K3 w - d6 0 1', False),
    ('4k3/8/8/8/3P4/8/8/4K3 b - d3 0 1', False),
    # Pinned EP is still hashed under the existing pseudo-legal policy.
    ('k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', True),
    ('4k3/8/8/8/3Pp3/8/8/K3R3 b - d3 0 1', True),
])
def test_null_move_hash(fen, ep_hashed):
    board, state = load_packed_fen(fen)
    original = board.copy()
    side, castling, ep = state[SIDE], state[CASTLING], state[EN_PASSANT]
    old = compute_hash(board, side, castling, ep)
    expected_ep = EN_PASSANT_KEYS[ep & 7] if ep_hashed else np.uint64(0)
    assert np.uint64(old) ^ np.uint64(compute_hash(board, side, castling, -1)) == expected_ep
    new = null_move_hash(board, np.uint64(old), side, ep)
    assert new == compute_hash(board, 1 - side, castling, -1)
    assert np.uint64(new) == np.uint64(old) ^ SIDE_KEY ^ expected_ep
    assert np.array_equal(board, original)
    assert null_move_hash(board, np.uint64(new), 1 - side, -1) == compute_hash(board, side, castling, -1)
