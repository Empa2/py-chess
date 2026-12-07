"""V17a.4 workspace reuse without retained search state."""
import importlib
from dataclasses import asdict
import numpy as np
import uci
from engine.nnue import load_nnue
from pathlib import Path

S = importlib.import_module('engine.search')
NET = Path(__file__).resolve().parents[1] / 'nets' / 'nnue_128_v1.bin'


def test_reset_and_storage_identity():
    ctx = S.SearchContext()
    arrays = vars(ctx).copy()
    for arr in arrays.values():
        arr.fill(7)
    ctx.reset()
    for name, arr in arrays.items():
        assert getattr(ctx, name) is arr
        if name == 'stats':
            assert not arr.any()
        elif name == 'workspace_u16':
            assert np.all(arr[:S.KILLERS_OFFSET] == 7) and not arr[S.KILLERS_OFFSET:].any()
        elif name == 'workspace_i32':
            assert np.all(arr[:S.HISTORY_OFFSET] == 7) and not arr[S.HISTORY_OFFSET:].any()
        else:
            assert np.all(arr == 7)


def test_search_setup_and_snapshot(monkeypatch):
    ctx = S.SearchContext()
    calls = []
    def root(*args):
        for idx, name in [(5,'workspace_u16'),(6,'workspace_u64'),(7,'acc'),
                          (12,'stats'),(14,'workspace_i32')]:
            assert args[idx] is getattr(ctx, name)
        assert args[12][S.NODES] == 0
        assert not args[5][S.KILLERS_OFFSET:].any()
        assert not args[14][S.HISTORY_OFFSET:].any()
        offset = args[15]
        calls.append((args[7][0].copy(), args[6][S.HASH_KEY_OFFSET],
                      args[6][S.HASHES_OFFSET:S.HASHES_OFFSET + offset + 1].copy()))
        args[12][S.NODES] = len(calls)
        args[5][S.KILLERS_OFFSET:].fill(5)
        args[14][S.HISTORY_OFFSET:].fill(5)
        return 0, 0
    monkeypatch.setattr(S, '_root', root)
    opts = dict(search_context=ctx, max_depth=1, tt_mb=1, verbose=False)
    a = S.search(**opts)
    fen, hist = uci.parse_position('position startpos moves g1f3 g8f6')
    b = S.search(fen=fen, position_history=hist, **opts)
    assert a['nodes'] == 1 and a['stats'].nodes == 1 and b['nodes'] == 2
    assert not np.array_equal(calls[0][0], calls[1][0])
    assert len(calls[1][2]) == len(calls[0][2]) + 2


def test_pre_stopped_context_and_flag():
    ctx = S.SearchContext()
    ctx.stats.fill(9)
    flag = np.ones(1, dtype=np.int32)
    result = S.search(search_context=ctx, stop_flag=flag, tt_mb=1, verbose=False)
    assert result['depth'] == 0 and result['nodes'] == 0
    assert not ctx.stats.any() and flag[0] == 1


def test_uci_workspace_lifecycle(monkeypatch):
    calls = []
    monkeypatch.setattr(uci, 'search', lambda **kw: calls.append(kw))
    e = uci.UCIEngine()
    e.handle('isready')
    assert e.search_context is None
    assert 'search_context' not in calls[-1]
    e.handle('setoption name Hash value 1')
    flags = []
    for command in ('position startpos', 'position startpos moves e2e4', 'ucinewgame',
                    'setoption name Hash value 2', 'setoption name Clear Hash',
                    f'setoption name NNUEFile value {e.net}'):
        e.handle(command)
        e.handle('go depth 1')
        e.thread.join(10)
        assert not e.thread.is_alive()
        assert calls[-1]['search_context'] is e.search_context
        flags.append(calls[-1]['stop_flag'])
    assert all(c['search_context'] is e.search_context for c in calls[1:])
    assert len({id(f) for f in flags}) == len(flags)


def test_real_workspace_parity():
    ctx = S.SearchContext()
    weights = load_nnue(NET)
    opts = dict(nnue_weights=weights, max_depth=4, tt_mb=1, verbose=False)
    for command in ('position startpos', 'position startpos moves e2e4 e7e5',
                    'position startpos moves g1f3 g8f6 f3g1 f6g8', 'position startpos'):
        fen, hist = uci.parse_position(command)
        a = S.search(fen=fen, position_history=hist, **opts)
        # Force nonzero stale contents, including scratch arrays.
        for arr in vars(ctx).values():
            arr.fill(7)
        b = S.search(fen=fen, position_history=hist, search_context=ctx, **opts)
        for field in ('move','bestmove','score','nodes','qnodes','depth'):
            assert a[field] == b[field]
        sa, sb = asdict(a['stats']), asdict(b['stats'])
        for field in ('elapsed', 'nps'):
            sa.pop(field)
            sb.pop(field)
        assert sa == sb
