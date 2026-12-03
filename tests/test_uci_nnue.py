"""V17a.2: model ownership, reload and search parity."""
import importlib
from pathlib import Path
import threading

import numpy as np
import pytest
import uci
from engine.nnue import load_nnue

S = importlib.import_module('engine.search')
NET = Path(__file__).resolve().parents[1] / 'nets' / 'nnue_128_v1.bin'


def test_uci_reuses_weights(monkeypatch, capsys):
    loads, calls = [], []
    def loader(path):
        loads.append(path)
        return load_nnue(path)
    monkeypatch.setattr(uci, 'load_nnue', loader)
    monkeypatch.setattr(uci, 'search', lambda **kw: calls.append(kw))
    engine = uci.UCIEngine()
    assert not loads
    engine.handle('isready')
    engine.handle('isready')
    for position in ('position startpos moves e2e4', 'position startpos'):
        engine.handle(position)
        engine.handle('go depth 1')
        engine.thread.join(10)
        assert not engine.thread.is_alive()
    engine.handle('ucinewgame')
    engine.handle('go depth 1')
    engine.thread.join(10)
    assert not engine.thread.is_alive()
    assert len(loads) == 1 and len(calls) == 4
    assert all(c['nnue_weights'] is engine.nnue_weights for c in calls)
    assert all('net_path' not in c for c in calls)
    assert calls[1]['position_history'] != calls[2]['position_history']
    assert capsys.readouterr().out.count('readyok') == 2


def test_go_before_isready(monkeypatch):
    calls = []
    entered, release = threading.Event(), threading.Event()
    def fake_search(**kw):
        calls.append(kw)
        entered.set()
        assert release.wait(10)
    monkeypatch.setattr(uci, 'search', fake_search)
    engine = uci.UCIEngine()
    engine.handle('go depth 1')
    try:
        assert entered.wait(10)
        engine.handle('isready')
        assert len(calls) == 1
    finally:
        release.set()
        engine.stop(join=True)
    assert calls[0]['nnue_weights'] is engine.nnue_weights


def test_network_switch_and_invalid_reload(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(uci, 'search', lambda **kw: calls.append(kw))
    engine = uci.UCIEngine()
    engine.handle('isready')
    old = engine.nnue_weights
    data = bytearray(NET.read_bytes())
    data[0] ^= 1
    path = tmp_path / 'new network.bin'
    path.write_bytes(data)
    engine.handle(f'setoption name NNUEFile value {path}')
    new = engine.nnue_weights
    assert new is not old and not engine.warmed_up
    assert new[0][0, 0] != old[0][0, 0]
    engine.handle('isready')
    engine.handle('go depth 1')
    engine.thread.join(10)
    assert not engine.thread.is_alive()
    assert calls[-1]['nnue_weights'] is new
    assert calls[-2]['nnue_weights'] is new
    invalid = tmp_path / 'invalid.bin'
    invalid.write_bytes(b'bad')
    for bad, error in ((invalid, ValueError), (tmp_path / 'missing.bin', FileNotFoundError)):
        with pytest.raises(error):
            engine.handle(f'setoption name NNUEFile value {bad}')
        assert engine.nnue_weights is new and engine.net == str(path)
        assert engine.warmed_up


def test_preloaded_search_setup(monkeypatch):
    weights = load_nnue(NET)
    seen = []
    def root(*args):
        seen.append((args[11][0].copy(), args[12], args[13], args[14], args[15]))
        return 0, 0
    monkeypatch.setattr(S, '_root', root)
    S.search(net_path=NET, max_depth=1, tt_mb=1, verbose=False)
    def forbidden(*args):
        pytest.fail('preloaded search must not load weights')
    monkeypatch.setattr(S, 'load_nnue', forbidden)
    S.search(nnue_weights=weights, max_depth=1, tt_mb=1, verbose=False)
    a, b = seen
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    assert a[3] == b[3]
    assert b[1] is weights[0] and b[2] is weights[2]
    assert a[4] is not b[4]
    with pytest.raises(ValueError, match='either net_path or nnue_weights'):
        S.search(net_path=NET, nnue_weights=weights, max_depth=1, verbose=False)


def test_real_search_parity():
    weights = load_nnue(NET)
    snapshots = [w.copy() for w in weights[:3]]
    opts = dict(max_depth=3, tt_mb=1, verbose=False)
    a = S.search(net_path=NET, **opts)
    b = S.search(nnue_weights=weights, **opts)
    for k in ('move', 'bestmove', 'score', 'nodes', 'qnodes', 'depth'):
        assert a[k] == b[k]
    for w, before in zip(weights[:3], snapshots):
        assert np.array_equal(w, before)
