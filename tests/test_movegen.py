import numpy as np
import pytest
from engine.board import load_fen, board_to_fen, START_FEN
from engine.move import encode_move, move_source, move_target, move_flag, EN_PASSANT
from engine.movegen import generate_moves
from engine.make_move import make_move, unmake_move


def moves_for(fen):
    p, o, s = load_fen(fen)
    buf = np.empty(256, dtype=np.uint16)
    n = generate_moves(p, o, s, buf)
    return p, o, s, buf[:n].copy()


def test_start_moves():
    p, o, s, moves = moves_for(START_FEN)
    assert len(moves) == 20
    assert len(set(map(int, moves))) == 20


def test_round_trip_start():
    p, o, s, moves = moves_for(START_FEN)
    before = (p.copy(), o.copy(), s.copy())
    undo = np.empty((10,6), dtype=np.int32)
    for m in moves:
        ok = make_move(p, o, s, m, undo, 0)
        assert ok
        unmake_move(p, o, s, m, undo, 0)
        assert np.array_equal(p, before[0])
        assert np.array_equal(o, before[1])
        assert np.array_equal(s, before[2])


def test_special_moves_roundtrip():
    fens = [
        'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
        '4k3/P7/8/8/8/8/8/4K3 w - - 0 1',
        '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1',
        '4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1',
    ]
    undo = np.empty((10,6), dtype=np.int32)
    for fen in fens:
        p,o,s,moves = moves_for(fen)
        before = (p.copy(), o.copy(), s.copy())
        for m in moves:
            make_move(p,o,s,m,undo,0)
            unmake_move(p,o,s,m,undo,0)
            assert np.array_equal(p,before[0]), (fen,int(m),'pieces')
            assert np.array_equal(o,before[1]), (fen,int(m),'occupancy')
            assert np.array_equal(s,before[2]), (fen,int(m),'state')


def test_perft_start():
    p,o,s=load_fen(START_FEN)
    moves=np.empty((5,256),dtype=np.uint16)
    undo=np.empty((5,6),dtype=np.int32)
    assert [perft(p,o,s,moves,undo,0,d) for d in range(1,5)] == [20,400,8902,197281]

from numba import njit
@njit
def perft(p,o,s,moves,undo,ply,depth):
    if depth == 0:
        return 1
    n=generate_moves(p,o,s,moves[ply])
    total=0
    for i in range(n):
        m=moves[ply,i]
        ok=make_move(p,o,s,m,undo,ply)
        if ok:
            total += perft(p,o,s,moves,undo,ply+1,depth-1)
        unmake_move(p,o,s,m,undo,ply)
    return total

@pytest.mark.parametrize('fen,counts', [
    ('8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1', (14,191,2812)),
    ('r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1', (6,264,9467)),
])
def test_reference_perft(fen, counts):
    p,o,s=load_fen(fen)
    moves=np.empty((5,256),dtype=np.uint16)
    undo=np.empty((5,6),dtype=np.int32)
    assert [perft(p,o,s,moves,undo,0,d) for d in (1,2,3)] == list(counts)


def test_no_king_capture_generated():
    fen='4k3/8/8/8/8/8/4R3/4K3 w - - 0 1'
    p,o,s,moves=moves_for(fen)
    assert not any(move_target(int(m)) == 60 for m in moves)


def test_king_exposure_rejected_and_reversible():
    # White rook e2 blocks black rook e8 from checking white king e1.
    fen='4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1'
    p,o,s,moves=moves_for(fen)
    candidates=[m for m in moves if move_source(int(m)) == 12 and move_target(int(m)) == 13]
    assert len(candidates)==1
    orig=(p.copy(),o.copy(),s.copy())
    undo=np.empty((1,6),dtype=np.int32)
    assert not make_move(p,o,s,candidates[0],undo,0)
    unmake_move(p,o,s,candidates[0],undo,0)
    assert np.array_equal(p,orig[0]) and np.array_equal(o,orig[1]) and np.array_equal(s,orig[2])
