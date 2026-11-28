"""Integration tests for incremental Zobrist vs full recomputation."""
import numpy as np
import pytest
from engine.board import load_fen, START_FEN
from engine.movegen import generate_moves
from engine.move import move_source, move_target, move_flag, promotion_piece
from engine.zobrist import compute_hash, make_move_hashed, unmake_move_hashed


def _hash(pieces, state):
    return np.uint64(compute_hash(pieces, int(state[0]), int(state[1]), int(state[2])))


def _choose_move(pieces, occ, state, uci):
    moves = np.empty(256, dtype=np.uint16)
    count = generate_moves(pieces, occ, state, moves)
    fr = (int(uci[1]) - 1) * 8 + ord(uci[0]) - 97
    to = (int(uci[3]) - 1) * 8 + ord(uci[2]) - 97
    promo = {'n': 1, 'b': 2, 'r': 3, 'q': 4}.get(uci[4:], 0)
    for move in moves[:count]:
        if move_source(move) == fr and move_target(move) == to and promotion_piece(move) == promo:
            return move
    raise AssertionError(f"{uci} missing from move list")


@pytest.mark.parametrize('fen,uci', [
    (START_FEN, 'e2e4'),
    ('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'e1g1'),
    ('r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1', 'e8c8'),
    ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', 'e5d6'),
    ('4k3/P7/8/8/8/8/8/4K3 w - - 0 1', 'a7a8q'),
    ('1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1', 'a7b8n'),
    ('4k3/8/8/8/8/8/8/4K3 w - - 0 1', 'e1e2'),
])
def test_move_and_unmove_hash(fen, uci):
    pieces, occ, state = load_fen(fen)
    pieces0, occ0, state0 = pieces.copy(), occ.copy(), state.copy()
    undo = np.zeros((4, 6), dtype=np.int32)
    undo_hash = np.zeros(4, dtype=np.uint64)
    h = np.array([_hash(pieces, state)], dtype=np.uint64)
    original = int(h[0])
    move = _choose_move(pieces, occ, state, uci)
    ok = make_move_hashed(pieces, occ, state, move, undo, undo_hash, h, 0)
    assert ok, f'Expected legal move {uci}'
    assert int(h[0]) == int(_hash(pieces, state)), f'Incremental mismatch after {uci}'
    unmake_move_hashed(pieces, occ, state, move, undo, undo_hash, h, 0)
    np.testing.assert_array_equal(pieces, pieces0)
    np.testing.assert_array_equal(occ, occ0)
    np.testing.assert_array_equal(state, state0)
    assert int(h[0]) == original


def test_ep_hash_only_if_available():
    # FEN with non-capturable EP square and same position without EP -> same key.
    fen_no = '4k3/8/8/3p4/8/8/8/4K3 w - - 0 1'
    fen_ep = '4k3/8/8/3p4/8/8/8/4K3 w - d6 0 1'
    p1, _, s1 = load_fen(fen_no)
    p2, _, s2 = load_fen(fen_ep)
    assert _hash(p1, s1) == _hash(p2, s2)
    fen_with = '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1'
    fen_without = '4k3/8/8/3pP3/8/8/8/4K3 w - - 0 1'
    p3, _, s3 = load_fen(fen_with)
    p4, _, s4 = load_fen(fen_without)
    assert _hash(p3, s3) != _hash(p4, s4)


def test_sequence():
    p, o, s = load_fen(START_FEN)
    p0, o0, s0 = p.copy(), o.copy(), s.copy()
    undo = np.zeros((16, 6), dtype=np.int32)
    undo_hash = np.zeros(16, dtype=np.uint64)
    h = np.array([_hash(p, s)], dtype=np.uint64)
    before = int(h[0])
    moves = []
    for ply, uci in enumerate(['e2e4','e7e5','g1f3','b8c6','f1b5','a7a6','b5a4']):
        mv = _choose_move(p,o,s,uci)
        assert make_move_hashed(p,o,s,mv,undo,undo_hash,h,ply)
        assert int(h[0]) == int(_hash(p,s))
        moves.append(mv)
    for ply in range(len(moves)-1,-1,-1):
        unmake_move_hashed(p,o,s,moves[ply],undo,undo_hash,h,ply)
        assert int(h[0]) == int(_hash(p,s))
    np.testing.assert_array_equal(p,p0)
    np.testing.assert_array_equal(o,o0)
    np.testing.assert_array_equal(s,s0)
    assert int(h[0]) == before


def test_random_legal_sequences():
    rng = np.random.default_rng(12345)
    for game in range(12):
        p, o, s = load_fen(START_FEN)
        p0, o0, s0 = p.copy(), o.copy(), s.copy()
        undo = np.empty((80, 6), dtype=np.int32)
        undo_hash = np.empty(80, dtype=np.uint64)
        h = np.array([_hash(p, s)], dtype=np.uint64)
        hist = []
        for ply in range(60):
            candidates = np.empty(256, dtype=np.uint16)
            n = generate_moves(p, o, s, candidates)
            order = rng.permutation(n)
            selected = None
            for i in order:
                mv = candidates[int(i)]
                ok = make_move_hashed(p, o, s, mv, undo, undo_hash, h, ply)
                assert int(h[0]) == int(_hash(p, s))
                if ok:
                    selected = mv
                    break
                unmake_move_hashed(p, o, s, mv, undo, undo_hash, h, ply)
                assert int(h[0]) == int(_hash(p, s))
            if selected is None:
                break
            hist.append(selected)
        for ply in range(len(hist) - 1, -1, -1):
            unmake_move_hashed(p, o, s, hist[ply], undo, undo_hash, h, ply)
            assert int(h[0]) == int(_hash(p, s))
        np.testing.assert_array_equal(p, p0)
        np.testing.assert_array_equal(o, o0)
        np.testing.assert_array_equal(s, s0)
