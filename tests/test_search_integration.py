import numpy as np
from engine.board import load_fen, board_to_fen
from engine.movegen import generate_moves
from engine.zobrist import compute_hash,make_move_hashed,unmake_move_hashed
from engine.nnue import load_nnue,refresh_accumulators,HIDDEN
from engine.search_legacy import _advance_nnue
from engine.search import move_to_uci, search

ft,bias,out,outbias = load_nnue('nets/nnue_128_v1.bin')
positions=[
('start','rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'),
('ep','4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1'),
('castle','r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1'),
('promo','4k3/P7/8/8/8/8/8/4K3 w - - 0 1'),
('capture-promo','1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1')]
for name,fen in positions:
 pieces,occ,state=load_fen(fen)
 initial=(pieces.copy(),occ.copy(),state.copy())
 key=np.array([compute_hash(pieces,state[0],state[1],state[2])],dtype=np.uint64)
 initial_key=key[0]
 undo=np.empty((3,6),dtype=np.int32); undo_hash=np.empty(3,dtype=np.uint64)
 moves=np.empty(256,dtype=np.uint16)
 n=generate_moves(pieces,occ,state,moves)
 acc=np.empty((2,2,HIDDEN),dtype=np.int32)
 refresh_accumulators(pieces,ft,bias,acc[0])
 for i in range(n):
  mv=moves[i]
  ok=make_move_hashed(pieces,occ,state,mv,undo,undo_hash,key,0)
  if ok:
   _advance_nnue(acc,0,ft,pieces,state,mv,undo)
   ref=np.empty((2,HIDDEN),dtype=np.int32)
   refresh_accumulators(pieces,ft,bias,ref)
   assert np.array_equal(acc[1],ref),(name,move_to_uci(mv),'NNUE wrong')
   assert key[0]==compute_hash(pieces,state[0],state[1],state[2]),(name,move_to_uci(mv),'hash wrong')
  unmake_move_hashed(pieces,occ,state,mv,undo,undo_hash,key,0)
  assert all(np.array_equal(a,b) for a,b in zip((pieces,occ,state),initial)),(name,move_to_uci(mv),'restore wrong')
  assert key[0]==initial_key,(name,move_to_uci(mv),'restore hash wrong')
 print('PASS',name,'pseudo',n)
print('ALL PASS')
