"""V13.1: exercise actual qsearch pruning and board restoration."""
import numpy as np
import pytest
from pathlib import Path
from engine.board import load_fen
from engine.nnue import load_nnue, refresh_accumulators, HIDDEN
from engine.zobrist import compute_hash
from engine.search_legacy import _quiescence, MAX_PLY, MAX_MOVES, ALL_CHECKS, CHECK_DELTA, CHECK_SEE
from engine.search_stats import create_stats, get_stats


def probe(fen, enabled, margin=-200, delta=False, qsearch=_quiescence, alpha=-10000, beta=10000):
    p,o,s = load_fen(fen)
    original = [a.copy() for a in (p,o,s)]
    ft,bias,out,out_bias = load_nnue(Path(__file__).resolve().parents[1]/'nets/nnue_128_v1.bin')
    moves = np.empty((MAX_PLY,MAX_MOVES), np.uint16)
    undo = np.empty((MAX_PLY,7), np.int32)
    undo_hash = np.empty(MAX_PLY,np.uint64)
    key = np.array([compute_hash(p,s[0],s[1],s[2])],np.uint64)
    initial_key = key[0]
    hashes = np.zeros(MAX_PLY+1,np.uint64); hashes[0] = initial_key
    acc = np.empty((MAX_PLY+1,2,HIDDEN),np.int32)
    refresh_accumulators(p,ft,bias,acc[0]); initial_acc = acc[0].copy()
    stats = create_stats()
    checks = ALL_CHECKS
    if not delta: checks &= ~CHECK_DELTA
    if not enabled: checks &= ~CHECK_SEE
    score = qsearch(p,o,s,0,alpha,beta,moves,undo,undo_hash,key,hashes,acc,ft,out,out_bias,stats,np.zeros(1,np.int32),np.zeros((MAX_PLY,2),np.uint16),np.zeros((2,64,64),np.int32),np.empty((MAX_PLY,MAX_MOVES),np.int32),0,checks,-1,False,margin)
    assert all(np.array_equal(a,b) for a,b in zip((p,o,s),original))
    assert key[0] == initial_key
    assert np.array_equal(acc[0],initial_acc)
    st = get_stats(stats)
    assert st.q_see_below == st.q_see_pruned + st.q_see_check_exempt + st.q_see_endgame_exempt
    return score,st


@pytest.mark.parametrize('fen,expected',[
    ('4k3/pp5p/4p3/3p4/8/8/PP1Q3P/4K3 w - - 0 1','q_see_pruned'),
    ('3k4/pp5p/4p3/3p4/8/8/PP1Q3P/4K3 w - - 0 1','q_see_check_exempt'),
    ('4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1','q_see_endgame_exempt'),
])
def test_pruning_and_exemptions(fen,expected):
    _,st = probe(fen,True)
    assert getattr(st,expected) > 0
    _,off = probe(fen,False)
    assert off.q_see_eligible == off.q_see_pruned == 0


def test_runtime_margin():
    fen = '4k3/pp5p/4p3/3p4/8/8/PP1Q3P/4K3 w - - 0 1'
    _, conservative = probe(fen, True, -100000)
    _, normal = probe(fen, True, -200)
    assert conservative.q_see_pruned == 0
    assert normal.q_see_pruned > 0
