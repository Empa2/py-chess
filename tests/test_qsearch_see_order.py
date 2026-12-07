"""V12.1: SEE ordering is a permutation, including losing captures."""
import numpy as np
import pytest
from numba import njit
from engine.board import load_fen
from engine.movegen import generate_tactical_moves
from engine.search_legacy import _next_tactical_see
from engine.see import see
from test_legal_probe import FENS

@njit
def pick_all(p,s,moves,scores,n):
    for i in range(n):
        _next_tactical_see(moves,scores,0,i,n,p,s)

@pytest.mark.parametrize('fen', FENS + ['4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1'])
def test_see_order(fen):
    if len(fen.split()) == 4:
        fen += ' 0 1'
    p,o,s = load_fen(fen)
    original = [x.copy() for x in (p,o,s)]
    moves = np.empty((2,256), np.uint16)
    scores = np.full((2,256), -777777, np.int32)
    n = generate_tactical_moves(p,o,s,moves[0],scores[0])
    expected = [int(m) for m in moves[0,:n]]
    values = {m: int(see(p,s,np.uint16(m))) for m in expected}
    for i in range(n):
        best = max(range(i,n), key=lambda j: values[expected[j]])
        expected[i],expected[best] = expected[best],expected[i]
    pick_all(p,s,moves,scores,n)
    assert list(moves[0,:n]) == expected
    if n != 1:
        assert all(scores[0,j] == values[int(moves[0,j])] for j in range(n))
    assert all(np.array_equal(a,b) for a,b in zip((p,o,s),original))
    assert np.all(scores[1] == -777777)


def test_negative_capture_not_discarded():
    p,o,s = load_fen('4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1')
    moves = np.empty((2,256), np.uint16)
    scores = np.empty((2,256), np.int32)
    n = generate_tactical_moves(p,o,s,moves[0],scores[0])
    assert n > 0
    pick_all(p,s,moves,scores,n)
    assert any(see(p,s,m) < 0 for m in moves[0,:n])
