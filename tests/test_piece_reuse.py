"""V10.7 regression: original moving piece, hash, NNUE and undo."""
from pathlib import Path
import numpy as np
import pytest
from engine.board import load_fen, get_piece_at
from engine.movegen import generate_moves
from engine.move import move_source
from engine.make_move import make_move, unmake_move
from engine.zobrist import compute_hash, make_move_hashed, unmake_move_hashed
from engine.nnue import load_nnue, refresh_accumulators, HIDDEN
from engine.search_legacy import _advance_nnue

ROOT = Path(__file__).resolve().parents[1]
FENS = [line.strip().split(';')[0].strip() for line in (ROOT/'tests/data/search/positions.epd').read_text().splitlines() if line.strip() and not line.startswith('#')]
FENS += ['r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1', '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', '4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1', '1r2k3/P7/8/8/8/8/7p/4K1R1 w - - 0 1', '1r2k3/P7/8/8/8/8/7p/4K1R1 b - - 0 1', '4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1']
@pytest.fixture(scope='module')
def net():
    return load_nnue(str(ROOT/'nets/nnue_128_v1.bin'))

@pytest.mark.parametrize('fen', FENS)
def test_piece_reuse(fen, net):
    if len(fen.split()) == 4: fen += ' 0 1'
    pieces, occ, state = load_fen(fen)
    initial = tuple(a.copy() for a in (pieces, occ, state))
    initial_hash = compute_hash(pieces, state[0], state[1], state[2])
    ft,bias,_,_ = net
    moves = np.empty(256, np.uint16)
    n = generate_moves(pieces, occ, state, moves)
    acc = np.empty((3,2,HIDDEN), np.int32)
    refresh_accumulators(pieces,ft,bias,acc[1])
    ref = np.empty((2,HIDDEN),np.int32)
    for move in moves[:n]:
        mover = get_piece_at(pieces, move_source(move))
        results = []
        for width in (6,7):
            for hashed in (False,True):
                undo = np.full((3,width),-999,np.int32)
                uh = np.full(3,0,np.uint64)
                key = np.array([initial_hash],np.uint64)
                if hashed: ok = make_move_hashed(pieces,occ,state,move,undo,uh,key,1)
                else: ok = make_move(pieces,occ,state,move,undo,1)
                if width == 7: assert undo[1,6] == mover
                if hashed: assert key[0] == compute_hash(pieces,state[0],state[1],state[2])
                if ok:
                    _advance_nnue(acc,1,ft,pieces,state,move,undo)
                    refresh_accumulators(pieces,ft,bias,ref)
                    assert np.array_equal(acc[2],ref)
                results.append((ok, tuple(a.copy() for a in (pieces,occ,state)),undo[1,:6].copy()))
                if hashed: unmake_move_hashed(pieces,occ,state,move,undo,uh,key,1)
                else: unmake_move(pieces,occ,state,move,undo,1)
                assert key[0] == initial_hash
                assert all(np.array_equal(a,b) for a,b in zip((pieces,occ,state),initial))
                assert np.all(undo[0] == -999) and np.all(undo[2] == -999)
        for ok, board, undo in results[1:]:
            assert ok == results[0][0]
            assert all(np.array_equal(a,b) for a,b in zip(board,results[0][1]))
            assert np.array_equal(undo,results[0][2])
