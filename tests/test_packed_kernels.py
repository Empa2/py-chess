"""Differential coverage for the production packed board/workspace kernels."""
import numpy as np
import pytest
from engine.board import START_FEN, load_fen, load_packed_fen
from engine.movegen import generate_moves, generate_moves_packed
from engine.make_move import make_move, unmake_move
from engine.zobrist import compute_hash, make_move_hashed_packed, unmake_move_hashed_packed
from engine.workspace import WORKSPACE_SIZE, HASHES_OFFSET, HASH_KEY_OFFSET, MAX_PLY, MAX_MOVES

FENS = [START_FEN, 'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
        '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1',
        '1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1']

@pytest.mark.parametrize('fen', FENS)
def test_packed_moves_and_hash(fen):
    p, o, s = load_fen(fen)
    board, state = load_packed_fen(fen)
    moves = np.empty(MAX_MOVES, np.uint16)
    packed_moves = np.full(2 * MAX_MOVES, 65535, np.uint16)
    n = generate_moves(p, o, s, moves)
    count = generate_moves_packed(board, state, packed_moves, MAX_MOVES)
    assert count == n
    assert np.array_equal(moves[:n], packed_moves[MAX_MOVES:MAX_MOVES+n])
    assert np.all(packed_moves[:MAX_MOVES] == 65535)
    workspace = np.empty(WORKSPACE_SIZE, np.int32)
    hashes = np.empty(HASHES_OFFSET + MAX_PLY + 1, np.uint64)
    undo = np.empty((1, 7), np.int32)
    original_board, original_state = board.copy(), state.copy()
    root_key = compute_hash(board, state[0], state[1], state[2])
    hashes[HASH_KEY_OFFSET] = root_key
    for move in moves[:n]:
        assert make_move(p, o, s, move, undo, 0) == make_move_hashed_packed(
            board, state, move, workspace, hashes, 0)
        assert np.array_equal(p, board[:12]) and np.array_equal(o, board[12:])
        assert np.array_equal(s, state)
        assert hashes[HASH_KEY_OFFSET] == compute_hash(board, state[0], state[1], state[2])
        unmake_move(p, o, s, move, undo, 0)
        unmake_move_hashed_packed(board, state, move, workspace, hashes, 0)
        assert np.array_equal(board, original_board)
        assert np.array_equal(state, original_state)
        assert hashes[HASH_KEY_OFFSET] == root_key
