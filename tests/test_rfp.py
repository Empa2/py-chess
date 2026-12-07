import numpy as np
import pytest
from pathlib import Path
from engine.board import load_fen, START_FEN
from engine.nnue import load_nnue, refresh_accumulators, evaluate_accumulators, HIDDEN
from engine.zobrist import compute_hash
from engine.tt_reference import create_tt
from engine.search_legacy import (_negamax, _rfp_material_ok, MAX_PLY, MAX_MOVES, ALL_CHECKS, CHECK_RFP, CHECK_NMP)
from engine.search_stats import create_stats, get_stats
NET = Path(__file__).resolve().parents[1] / 'nets' / 'nnue_128_v1.bin'

@pytest.mark.parametrize('fen,expected', [(START_FEN, True), ('7k/8/8/8/8/8/3P4/4K3 w - - 0 1', False), ('r3k3/pppppppp/8/8/8/8/PPPPPPPP/R3K3 w - - 0 1', False)])
def test_material(fen, expected):
    p,o,s=load_fen(fen)
    assert bool(_rfp_material_ok(p,o)) == expected

def probe(fen=START_FEN, depth=1, margin=120, enabled=True, full_window=False, beta_shift=-500, allow_null=True):
    p,o,s=load_fen(fen); original=[a.copy() for a in (p,o,s)]
    ft,bias,out,out_bias=load_nnue(NET)
    moves=np.empty((MAX_PLY,MAX_MOVES),np.uint16); undo=np.empty((MAX_PLY,7),np.int32)
    undo_hash=np.empty(MAX_PLY,np.uint64)
    key=np.array([compute_hash(p,s[0],s[1],s[2])],np.uint64); initial_key=key[0]
    hashes=np.zeros(MAX_PLY+1,np.uint64); hashes[1]=key[0]
    acc=np.empty((MAX_PLY+1,2,HIDDEN),np.int32); refresh_accumulators(p,ft,bias,acc[1]); initial_acc=acc[1].copy()
    ev=int(evaluate_accumulators(acc[1],s[0],out,out_bias)); beta=ev+beta_shift; alpha=beta-(100 if full_window else 1)
    raw=create_stats(); checks=(ALL_CHECKS & ~CHECK_NMP) | (CHECK_RFP if enabled else 0)
    score=_negamax(p,o,s,depth,1,alpha,beta,moves,undo,undo_hash,key,hashes,acc,ft,out,out_bias,create_tt(1),raw,np.zeros(1,np.int32),np.zeros((MAX_PLY,2),np.uint16),np.zeros((2,64,64),np.int32),np.zeros((MAX_PLY,MAX_MOVES),np.uint16),np.empty((MAX_PLY,MAX_MOVES),np.int32),0,checks,allow_null,-100,margin,3)
    assert all(np.array_equal(a,b) for a,b in zip((p,o,s),original)); assert key[0]==initial_key; assert np.array_equal(acc[1],initial_acc)
    return score,beta,get_stats(raw)

def test_cutoff_and_off():
    score,beta,st=probe()
    assert score==beta and st.rfp_cutoffs==st.rfp_attempts==1 and st.nodes==1 and st.qnodes==0
    _,_,off=probe(enabled=False)
    assert off.rfp_attempts==off.rfp_cutoffs==0 and off.qnodes>0

@pytest.mark.parametrize('kwargs',[{'full_window':True},{'beta_shift':-119},{'margin':501},{'allow_null':False},{'depth':0},{'fen':'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 99 51'}])
def test_guards(kwargs):
    _,_,st=probe(**kwargs)
    assert st.rfp_cutoffs==0

def test_boundary():
    score,beta,st=probe(beta_shift=-120)
    assert score==beta and st.rfp_cutoffs==1
