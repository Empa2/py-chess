"""V17a.5: actual search through the UCI adapter, not mocked results."""
from dataclasses import asdict
import threading
import numpy as np
import pytest
import uci
from engine import tt as T
from engine.search import search

CYCLE = 'g1f3 g8f6 f3g1 f6g8 '


def signature(result):
    stats = asdict(result['stats'])
    for key in ('elapsed', 'nps'):
        stats.pop(key)
    return tuple(result[k] for k in ('move', 'bestmove', 'score', 'nodes', 'qnodes', 'depth')), stats


def test_real_uci_lifecycle(monkeypatch, capsys, tmp_path):
    calls, errors = [], []
    entered, release = threading.Event(), threading.Event()
    gate = False

    def recorded(**kw):
        if 'search_context' not in kw:
            return search(**kw)  # isready warmup
        callback = kw['on_depth']

        def report(result):
            callback(result)
            if gate and result['depth'] == 1:
                entered.set()
                if not release.wait(120):
                    raise RuntimeError('test did not release search')
        try:
            result = search(**dict(kw, on_depth=report))
            calls.append((kw, result))
            return result
        except Exception as exc:
            errors.append(exc)
            raise

    monkeypatch.setattr(uci, 'search', recorded)
    e = uci.UCIEngine()
    e.handle('setoption name Hash value 1')

    def go():
        before = len(calls)
        e.handle('go depth 3')
        e.thread.join(180)
        assert not e.thread.is_alive(), 'search timeout'
        assert not errors and len(calls) == before + 1
        kw, result = calls[-1]
        output = capsys.readouterr()
        assert not output.err
        assert [x for x in output.out.splitlines() if x.startswith('bestmove ')] == ['bestmove ' + result['bestmove']]
        if result['move']:
            uci.apply_uci_moves(kw['fen'], [result['bestmove']])
        return result

    try:
        e.handle('isready')
        assert 'readyok' in capsys.readouterr().out
        assert e.transposition_table is None and e.search_context is None
        first = go()
        weights, table, ctx = e.nnue_weights, e.transposition_table, e.search_context
        snapshot = signature(first)
        saved_weights = [a.copy() for a in weights[:3]]
        arrays = vars(ctx).copy()
        e.handle('position startpos moves e2e4 e7e5')
        go()
        assert e.nnue_weights is weights and e.transposition_table is table and e.search_context is ctx
        assert all(getattr(ctx, k) is a for k, a in arrays.items())
        assert signature(first) == snapshot
        assert all(np.array_equal(a,b) for a,b in zip(weights[:3], saved_weights))

        # Interrupt at a deterministic completed-iteration boundary.
        gate = True
        e.handle('go infinite')
        assert entered.wait(120)
        old_flag = e.stop_flag
        e.handle('isready')
        e.handle('stop')
        assert old_flag[0] == 1
        release.set()
        e.thread.join(120)
        assert not e.thread.is_alive() and not errors
        gate = False
        stopped = calls[-1][1]
        assert stopped['depth'] == 1 and stopped['move'] != 0
        output = capsys.readouterr()
        assert not output.err and 'readyok' in output.out
        assert [x for x in output.out.splitlines() if x.startswith('bestmove ')] == ['bestmove ' + stopped['bestmove']]
        go()
        assert e.stop_flag is not old_flag and e.stop_flag[0] == 0

        e.handle('ucinewgame')
        assert e.transposition_table is table and e.search_context is ctx and e.nnue_weights is weights
        assert np.all(table[T.ENTRIES]["depth"] == -1)
        assert (e.fen, e.position_history) == uci.parse_position('position startpos')
        assert signature(go()) == snapshot

        e.handle('position startpos moves ' + CYCLE * 4)
        draw = go()
        assert draw['move'] == 0 and draw['score'] == 0
        e.handle('position fen ' + e.fen)
        assert go()['move'] != 0
        e.handle('setoption name Clear Hash')
        assert np.all(table[T.ENTRIES]["depth"] == -1)
        go()
        e.handle('setoption name Hash value 2')
        assert e.transposition_table is None
        go()
        assert e.transposition_table is not table
        assert T.tt_capacity(e.transposition_table) > T.tt_capacity(table)
        table = e.transposition_table

        with pytest.raises(FileNotFoundError):
            e.handle(f'setoption name NNUEFile value {tmp_path / "missing.bin"}')
        assert e.nnue_weights is weights and e.transposition_table is table
        assert np.any(table[T.ENTRIES]["depth"] >= 0)
        e.handle(f'setoption name NNUEFile value {e.net}')
        assert e.nnue_weights is not weights and e.transposition_table is table
        assert np.all(table[T.ENTRIES]["depth"] == -1)
        e.handle('position startpos')
        e.handle('setoption name Hash value 1')
        assert signature(go()) == snapshot
        assert e.search_context is ctx
        assert len({id(kw['stop_flag']) for kw, _ in calls}) == len(calls)
        assert e.handle('quit') is False
    finally:
        release.set()
        e.stop(join=True)
