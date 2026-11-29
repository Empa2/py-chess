import numpy as np
import pytest
from pathlib import Path
from engine.board import load_fen, START_FEN
from engine.nnue import load_nnue, refresh_accumulators, evaluate_accumulators, HIDDEN
from engine.zobrist import compute_hash
from engine.tt import create_tt
from engine.search import (_negamax, _rfp_material_ok, MAX_PLY, MAX_MOVES, ALL_CHECKS, CHECK_RFP, CHECK_NMP, CHECK_FP)
from engine.search_stats import create_stats, get_stats
NET = Path(__file__).resolve().parents[1] / 'nets' / 'nnue_128_v1.bin'

def probe(fen=START_FEN, depth=1, margin=150, enabled=True, full_window=False, beta_shift=500, allow_null=True, rfp_enabled=True, rfp_max_depth=3, fp_max_depth=1):
    p,o,s=load_fen(fen); original=[a.copy() for a in (p,o,s)]
    ft,bias,out,out_bias=load_nnue(NET)
    moves=np.empty((MAX_PLY,MAX_MOVES),np.uint16); undo=np.empty((MAX_PLY,7),np.int32)
    undo_hash=np.empty(MAX_PLY,np.uint64)
    key=np.array([compute_hash(p,s[0],s[1],s[2])],np.uint64); initial_key=key[0]
    hashes=np.zeros(MAX_PLY+1,np.uint64); hashes[1]=key[0]
    acc=np.empty((MAX_PLY+1,2,HIDDEN),np.int32); refresh_accumulators(p,ft,bias,acc[1]); initial_acc=acc[1].copy()
    ev=int(evaluate_accumulators(acc[1],s[0],out,out_bias)); beta=ev+beta_shift; alpha=beta-(100 if full_window else 1)
    raw=create_stats(); checks=(ALL_CHECKS & ~CHECK_NMP) | (CHECK_FP if enabled else 0)
    if not rfp_enabled:
        checks &= ~CHECK_RFP
    else:
        checks |= CHECK_RFP
    score=_negamax(p,o,s,depth,1,alpha,beta,moves,undo,undo_hash,key,hashes,acc,ft,out,out_bias,create_tt(1),raw,np.zeros(1,np.int32),np.zeros((MAX_PLY,2),np.uint16),np.zeros((2,64,64),np.int32),np.zeros((MAX_PLY,MAX_MOVES),np.uint16),np.empty((MAX_PLY,MAX_MOVES),np.int32),0,checks,allow_null,-100,120,rfp_max_depth,(margin << 2) | fp_max_depth)
    assert all(np.array_equal(a,b) for a,b in zip((p,o,s),original)); assert key[0]==initial_key; assert np.array_equal(acc[1],initial_acc)
    return score,beta,get_stats(raw)


def test_prunes_and_restores():
    score,beta,st=probe()
    assert score < beta
    assert st.fp_attempts == 1 and st.fp_pruned > 0
    assert st.fp_eligible == st.fp_pruned + st.fp_check_exempt
    assert st.legal_moves_searched >= 1 and st.qnodes > 0
    _,_,off=probe(enabled=False)
    assert off.fp_attempts == off.fp_pruned == 0
    assert off.qnodes > st.qnodes

@pytest.mark.parametrize('kwargs',[{'full_window':True},{'allow_null':False},{'depth':0},{'beta_shift':100},{'fen':'7k/8/8/8/8/8/3P4/4K3 w - - 0 1'}])
def test_guards(kwargs):
    _,_,st=probe(**kwargs)
    assert st.fp_pruned == 0


def test_material_reuse_and_rfp_disabled():
    score,beta,on=probe()
    off_score,off_beta,off=probe(rfp_enabled=False)
    assert (score,beta)==(off_score,off_beta)
    assert on.rfp_attempts == 1 and on.rfp_cutoffs == 0
    assert off.rfp_attempts == 0
    assert on.fp_attempts == off.fp_attempts == 1
    assert on.fp_pruned == off.fp_pruned > 0
    assert on.nodes == off.nodes


def test_material_rejection_reused():
    fen='4k2r/pp6/8/8/8/8/PP6/R3K3 w - - 0 1'
    for enabled in (True,False):
        _,_,st=probe(fen=fen,rfp_enabled=enabled)
        assert st.fp_attempts == st.fp_pruned == 0
        assert st.rfp_skipped_material == int(enabled)


def test_fp_beyond_rfp_depth():
    _,_,st=probe(depth=2,fp_max_depth=2,rfp_max_depth=1)
    assert st.fp_attempts > 0
    assert st.fp_pruned > 0
