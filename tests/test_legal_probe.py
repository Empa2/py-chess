"""V10.8: compare the non-mutating probe with exhaustive make/unmake."""
from pathlib import Path
import numpy as np
import pytest
from numba import njit
from engine.board import load_fen
from engine.movegen import generate_moves, has_legal_noncastle_move, _legal_target
from engine.make_move import make_move, unmake_move
from engine.move import move_flag, move_source, move_target, KING_CASTLE, QUEEN_CASTLE, EN_PASSANT
from engine.bitboard import lsb
from engine.constants import BOTH
from engine.board import SIDE
from engine.search_legacy import _has_legal_move

ROOT = Path(__file__).resolve().parents[1]
START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
FENS = [s.split(';')[0].strip() for s in (ROOT/'tests/data/search/positions.epd').read_text().splitlines() if s.strip() and not s.startswith('#')]
FENS += [
    START,
    '7k/5Q2/6K1/8/8/8/8/8 b - - 0 1', # stalemate
    '7k/6Q1/6K1/8/8/8/8/8 b - - 0 1', # mate
    '8/8/8/8/8/6k1/5q2/7K w - - 0 1',
    '8/8/8/8/8/6k1/6q1/7K w - - 0 1',
    'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
    'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',
    '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1',
    '4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1',
    '4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1', # pinned EP
    '8/8/8/r4pPK/8/8/8/4k3 w - f6 0 1', # EP opens rook line
    '1r2k3/P7/8/8/8/8/7p/4K1R1 w - - 0 1',
    '1r2k3/P7/8/8/8/8/7p/4K1R1 b - - 0 1',
    '4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1',
    '4r1k1/8/8/8/1b6/8/8/4K3 w - - 0 1', # double check
]

@njit
def candidate_legal(pieces, occ, state, move):
    side = state[SIDE]
    fr, to = move_source(move), move_target(move)
    king = pieces[side * 6 + 5]
    king_sq = to if king & (np.uint64(1) << fr) else lsb(king)
    cap = to
    if move_flag(move) == EN_PASSANT:
        cap = to - 8 if side == 0 else to + 8
    return _legal_target(pieces, occ[BOTH], (1-side)*6, king_sq, fr, to, cap)


def compare(pieces, occ, state):
    initial = tuple(a.copy() for a in (pieces, occ, state))
    moves = np.full((2,256), 65535, np.uint16)
    undo = np.full((2,7), -999, np.int32)
    uh = np.full(2,123,np.uint64)
    key = np.array([456],np.uint64)
    fast = has_legal_noncastle_move(pieces,occ,state)
    assert all(np.array_equal(a,b) for a,b in zip((pieces,occ,state),initial))
    full = _has_legal_move(pieces,occ,state,1,moves,undo,uh,key)
    assert all(np.array_equal(a,b) for a,b in zip((pieces,occ,state),initial))
    assert np.all(uh == 123) and key[0] == 456
    if fast:
        assert np.all(moves == 65535) and np.all(undo == -999)
    count = generate_moves(pieces,occ,state,moves[1])
    legal = []
    for m in moves[1,:count]:
        castle = move_flag(m) in (KING_CASTLE,QUEEN_CASTLE)
        predicted = None if castle else candidate_legal(pieces,occ,state,m)
        ok = make_move(pieces,occ,state,m,undo,1)
        unmake_move(pieces,occ,state,m,undo,1)
        if not castle: assert predicted == ok
        if ok: legal.append(m)
    assert fast == any(move_flag(m) not in (KING_CASTLE,QUEEN_CASTLE) for m in legal)
    assert full == bool(legal)
    return legal

@pytest.mark.parametrize('fen', FENS)
def test_probe(fen):
    if len(fen.split()) == 4: fen += ' 0 1'
    compare(*load_fen(fen))

@pytest.mark.parametrize('seed', range(12))
def test_random_playout(seed):
    rng = np.random.default_rng(seed)
    p,o,s = load_fen(START)
    undo = np.empty((1,7),np.int32)
    for _ in range(120):
        legal = compare(p,o,s)
        if not legal: break
        assert make_move(p,o,s,legal[int(rng.integers(len(legal)))],undo,0)
