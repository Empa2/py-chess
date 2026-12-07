"""V17a.3: ownership, invalidation and cross-search bound policy."""
import importlib
import threading
import numpy as np
import pytest
import uci
from engine import tt as T
from engine.nnue import load_nnue

S = importlib.import_module('engine.search')
KEY = np.uint64(123)


def seed(tt):
    T.store_tt(tt, KEY, 7, 42, T.TT_EXACT, 123, 0)


def probe(tt):
    return T.probe_tt(tt, KEY, 1, -100, 100, 0)


def go(engine):
    engine.handle('go depth 1')
    engine.thread.join(10)
    assert not engine.thread.is_alive()


def test_uci_reuse_and_clear(monkeypatch):
    calls = []
    monkeypatch.setattr(uci, 'search', lambda **kw: calls.append(kw))
    engine = uci.UCIEngine()
    engine.handle('isready')
    assert engine.transposition_table is None
    assert 'transposition_table' not in calls[-1]
    engine.handle('setoption name Hash value 1')
    go(engine)
    table = engine.transposition_table
    seed(table)
    engine.handle('position startpos moves e2e4')
    go(engine)
    assert calls[-1]['transposition_table'] is table
    assert probe(table)[0]
    engine.handle('setoption name Hash value 1')
    assert engine.transposition_table is table
    engine.handle('ucinewgame')
    assert engine.transposition_table is table and not probe(table)[0]
    seed(table)
    engine.handle('setoption name Clear Hash')
    assert not probe(table)[0]
    engine.handle('setoption name Hash value 2')
    assert engine.transposition_table is None
    go(engine)
    assert engine.transposition_table is not table
    assert T.tt_capacity(engine.transposition_table) > T.tt_capacity(table)


def test_network_reload_invalidates_only_on_success(monkeypatch, tmp_path):
    monkeypatch.setattr(uci, 'search', lambda **kw: None)
    engine = uci.UCIEngine()
    engine.handle('setoption name Hash value 1')
    go(engine)
    table = engine.transposition_table
    seed(table)
    with pytest.raises(FileNotFoundError):
        engine.handle(f'setoption name NNUEFile value {tmp_path / "missing.bin"}')
    assert probe(table)[0]
    engine.handle(f'setoption name NNUEFile value {engine.net}')
    assert engine.transposition_table is table and not probe(table)[0]


def test_resize_joins_worker(monkeypatch):
    entered = threading.Event()
    finished = threading.Event()
    def fake_search(**kw):
        entered.set()
        import time
        deadline = time.monotonic() + 10
        while not kw['stop_flag'][0] and time.monotonic() < deadline:
            time.sleep(.001)
        assert kw['stop_flag'][0]
        finished.set()
    monkeypatch.setattr(uci, 'search', fake_search)
    engine = uci.UCIEngine()
    engine.handle('setoption name Hash value 1')
    engine.handle('go depth 1')
    try:
        assert entered.wait(10)
        engine.handle('setoption name Hash value 2')
        assert finished.is_set() and not engine.thread.is_alive()
        assert engine.transposition_table is None
    finally:
        engine.stop(join=True)


def test_search_borrowed_table_and_fresh_default(monkeypatch):
    table = T.create_tt(1)
    seed(table)
    seen = []
    def root(*args):
        tt = args[11]
        seen.append((tt, probe(tt)))
        seed(tt)
        return 0, 0
    monkeypatch.setattr(S, '_root', root)
    common = dict(max_depth=1, tt_mb=1, verbose=False)
    S.search(transposition_table=table, **common)
    assert seen[-1][0] is table
    assert seen[-1][1][:2] == (True, False)
    assert probe(table)[1]
    S.search(transposition_table=table, **common)
    assert seen[-1][1][:2] == (True, False)
    S.search(**common)
    assert seen[-1][0] is not table and not seen[-1][1][0]


def test_real_search_fresh_and_empty_borrowed_parity():
    table = T.create_tt(1)
    common = dict(max_depth=2, tt_mb=1, verbose=False)
    a = S.search(**common)
    b = S.search(transposition_table=table, **common)
    for field in ('bestmove', 'score', 'nodes', 'qnodes', 'depth'):
        assert a[field] == b[field]
    # Prior search retained moves are permitted to alter the next tree.
    c = S.search(transposition_table=table, **common)
    assert c['depth'] == 2 and c['move'] != 0
