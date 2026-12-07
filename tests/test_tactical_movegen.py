"""V11 tactical subset and exact V10.9 selection order."""
import numpy as np
import pytest
from numba import njit
from engine.movegen import generate_moves, generate_tactical_moves
from engine.search_legacy import _next_move
from engine.search_reference import _next_tactical
from engine.move import is_capture, is_promotion
from engine.board import load_fen
from engine.make_move import make_move, unmake_move
from test_legal_probe import FENS, START

@njit
def compare(p, o, s):
    a = np.empty((1,256), np.uint16)
    b = np.empty_like(a)
    slots = np.full((1,256), -1, np.int32)
    cache = slots.copy()
    killers = np.zeros((1,2), np.uint16)
    history = np.zeros((2,64,64), np.int32)
    na = generate_moves(p,o,s,a[0])
    nb = generate_tactical_moves(p,o,s,b[0],slots[0])
    j = 0
    for i in range(na):
        if is_capture(a[0,i]) or is_promotion(a[0,i]):
            if j >= nb or b[0,j] != a[0,i] or slots[0,j] != i:
                return False
            j += 1
    if j != nb:
        return False
    for i in range(nb):
        if _next_move(a,0,i,na,p,s,0,killers,False,history,cache) != _next_tactical(b,slots,0,i,nb,p,s,killers,history):
            return False
    return True

@pytest.mark.parametrize('fen', FENS)
def test_tactical(fen):
    if len(fen.split()) == 4: fen += ' 0 1'
    assert compare(*load_fen(fen))

@pytest.mark.parametrize('seed', range(12))
def test_playout(seed):
    rng = np.random.default_rng(seed)
    p,o,s = load_fen(START)
    moves = np.empty(256,np.uint16)
    undo = np.empty((1,7),np.int32)
    for _ in range(120):
        assert compare(p,o,s)
        n = generate_moves(p,o,s,moves)
        for i in rng.permutation(n):
            m = moves[i]
            if make_move(p,o,s,m,undo,0): break
            unmake_move(p,o,s,m,undo,0)
        else: break
