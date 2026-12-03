import numpy as np
import pytest
from engine.board import START_FEN, load_fen, SIDE, CASTLING, EN_PASSANT
from engine.movegen import generate_moves
from engine.search import move_to_uci, search
from engine.pv import extract_pv
from engine.tt import create_tt, new_generation, store_tt, TT_EXACT, TT_LOWER
from engine.zobrist import compute_hash
import uci


def position_move(fen, token):
    pieces, occupancy, state = load_fen(fen)
    moves = np.empty(256, dtype=np.uint16)
    count = generate_moves(pieces, occupancy, state, moves)
    move = next(m for m in moves[:count] if move_to_uci(m) == token)
    key = compute_hash(pieces, state[SIDE], state[CASTLING], state[EN_PASSANT])
    return key, move


@pytest.mark.parametrize('flag,stored_depth,score,stale,expected', [
    (TT_EXACT, 1, -20, False, ('e2e4', 'e7e5')),
    (TT_LOWER, 1, -20, False, ('e2e4',)),
    (TT_EXACT, 0, -20, False, ('e2e4',)),
    (TT_EXACT, 1, -21, False, ('e2e4',)),
    (TT_EXACT, 1, -20, True, ('e2e4',)),
])
def test_tt_prefix(flag, stored_depth, score, stale, expected):
    _, root = position_move(START_FEN, 'e2e4')
    fen, _ = uci.apply_uci_moves(START_FEN, ['e2e4'])
    key, reply = position_move(fen, 'e7e5')
    tt = create_tt(1)
    new_generation(tt)
    store_tt(tt, key, stored_depth, score, flag, reply, 1)
    if stale:
        new_generation(tt)
    before = tuple(a.copy() for a in tt)
    pv = tuple(map(move_to_uci, extract_pv(START_FEN, root, 20, 2, tt)))
    assert pv == expected
    assert all(np.array_equal(a,b) for a,b in zip(tt,before))
    uci.apply_uci_moves(START_FEN, list(pv))


def test_invalid_tt_move_and_empty_root():
    _, root = position_move(START_FEN, 'e2e4')
    fen, _ = uci.apply_uci_moves(START_FEN, ['e2e4'])
    key, _ = position_move(fen, 'e7e5')
    tt = create_tt(1)
    store_tt(tt, key, 1, -20, TT_EXACT, root, 1)
    assert extract_pv(START_FEN, root, 20, 2, tt) == (root,)
    assert extract_pv(START_FEN, 0, 0, 2, tt) == ()


def test_real_pv_parity():
    seen = []
    opts = dict(max_depth=4, tt_mb=1, verbose=False)
    a = search(**opts)
    b = search(**opts, collect_pv=True, on_depth=seen.append)
    for key in ('bestmove','score','nodes','qnodes','depth'):
        assert a[key] == b[key]
    for r in seen:
        assert 1 <= len(r['pv']) <= r['depth']
        assert r['pv'][0] == r['bestmove']
        uci.apply_uci_moves(START_FEN, list(r['pv']))
    assert b['pv'] == seen[-1]['pv']
    c = search(**opts, collect_pv=True, node_limit=1)
    assert c['depth'] == 0 and c['pv'] == ()


def test_uci_pv(capsys):
    e = uci.UCIEngine()
    e.handle('setoption name Hash value 1')
    try:
        e.handle('go depth 3')
        e.thread.join(120)
        assert not e.thread.is_alive()
        out = capsys.readouterr()
        assert not out.err
        lines = [line.split(' pv ', 1)[1].split() for line in out.out.splitlines() if ' pv ' in line]
        assert len(lines) == 3
        for pv in lines:
            uci.apply_uci_moves(START_FEN, pv)
        assert f'bestmove {lines[-1][0]}' in out.out
    finally:
        e.stop(join=True)
