import numpy as np
import pytest
from engine.board import load_fen
from engine.movegen import generate_tactical_moves, generate_tactical_compact, generate_moves
from engine.make_move import make_move, unmake_move
from test_legal_probe import FENS, START
from test_qsearch_see_order import pick_all

def compare(p,o,s):
    a=np.full((2,256),65535,np.uint16); b=a.copy()
    slots=np.full((2,256),-777777,np.int32); scores=slots.copy()
    initial=[x.copy() for x in (p,o,s)]
    n=generate_tactical_moves(p,o,s,a[0],slots[0])
    assert generate_tactical_compact(p,o,s,b[0]) == n
    assert np.array_equal(a,b)
    pick_all(p,s,b,scores,n)
    if n==1: assert np.all(scores == -777777)
    assert np.all(scores[1] == -777777)
    assert all(np.array_equal(x,y) for x,y in zip((p,o,s),initial))

@pytest.mark.parametrize('fen', FENS)
def test_compact(fen):
    if len(fen.split())==4: fen+=' 0 1'
    compare(*load_fen(fen))

@pytest.mark.parametrize('seed',range(12))
def test_playout(seed):
    rng=np.random.default_rng(seed); p,o,s=load_fen(START)
    moves=np.empty(256,np.uint16); undo=np.empty((1,7),np.int32)
    for _ in range(120):
        compare(p,o,s)
        n=generate_moves(p,o,s,moves)
        for i in rng.permutation(n):
            m=moves[i]
            if make_move(p,o,s,m,undo,0): break
            unmake_move(p,o,s,m,undo,0)
        else: break
