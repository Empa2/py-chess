"""V17b.1: exact budget, iteration preservation, and UCI forwarding."""
from pathlib import Path
from dataclasses import asdict
import numpy as np
import pytest
import uci
from engine.board import START_FEN
from engine.nnue import load_nnue
from engine.search import SearchContext, search, MAX_PLY

NET = Path(__file__).resolve().parents[1] / 'nets' / 'nnue_128_v1.bin'

@pytest.fixture(scope='module')
def opts():
    return dict(nnue_weights=load_nnue(NET), tt_mb=1, verbose=False)


def sig(r):
    return tuple(r[k] for k in ('move', 'bestmove', 'score', 'depth', 'nodes', 'qnodes'))


def test_parse_nodes():
    assert uci.parse_go('go nodes 1000000', START_FEN) == (MAX_PLY - 3, None)
    assert uci.parse_go('go nodes 1000 depth 3 movetime 50', START_FEN) == (3, .05)
    assert uci.parse_go('go', START_FEN) == (6, None)
    for cmd in ('go nodes', 'go nodes 0', 'go nodes -1', 'go nodes abc', 'go nodes 1.5', 'go nodes 9223372036854775808'):
        with pytest.raises(ValueError):
            uci.parse_go(cmd, START_FEN)


@pytest.mark.parametrize('bad', [0, -1, 1.5, True, 2**63])
def test_invalid_limit(bad):
    with pytest.raises(ValueError):
        search(node_limit=bad, verbose=False)


def test_exact_budget_and_iteration(opts):
    ctx = SearchContext()
    baseline = search(max_depth=4, **opts)
    depth_one = search(max_depth=1, **opts)
    boundary = depth_one['stats'].total_nodes
    for limit in (1, 2, boundary, boundary + 1, 1000):
        reports = []
        r = search(max_depth=12, node_limit=limit, search_context=ctx,
                   on_depth=reports.append, **opts)
        assert r['nodes'] + r['qnodes'] == r['stats'].total_nodes == limit
        assert r['depth'] == (reports[-1]['depth'] if reports else 0)
        if reports:
            assert (r['move'], r['score']) == (reports[-1]['move'], reports[-1]['score'])
        else:
            assert r['score'] == 0
        assert all(x['stats'].total_nodes <= limit for x in reports)
        uci.apply_uci_moves(START_FEN, [r['bestmove']])
        repeat = search(max_depth=12, node_limit=limit, search_context=ctx, **opts)
        assert sig(r) == sig(repeat)
        if limit == boundary:
            assert sig(r) == sig(depth_one)
    # The limit must not survive context reuse.
    a = search(max_depth=4, search_context=ctx, **opts)
    assert sig(a) == sig(baseline)
    b = search(max_depth=4, node_limit=baseline['stats'].total_nodes + 100, **opts)
    assert sig(b) == sig(baseline)
    sa, sb = asdict(a['stats']), asdict(b['stats'])
    for k in ('elapsed','nps'):
        sa.pop(k); sb.pop(k)
    assert sa == sb


def test_terminal_and_external_stop(opts):
    mate = '7k/6Q1/6K1/8/8/8/8/8 b - - 0 1'
    r = search(fen=mate, node_limit=1, **opts)
    assert r['bestmove'] == '0000' and r['stats'].total_nodes == 0
    flag = np.ones(1, dtype=np.int32)
    r = search(node_limit=100, stop_flag=flag, **opts)
    assert r['depth'] == 0 and r['stats'].total_nodes == 0
    uci.apply_uci_moves(START_FEN, [r['bestmove']])
    flag[0] = 0
    def stop_after_depth(_):
        flag[0] = 1
    r = search(node_limit=1000000, max_depth=10, stop_flag=flag, on_depth=stop_after_depth, **opts)
    assert r['depth'] == 1 and r['stats'].total_nodes < 1000000


def test_uci_nodes_real(capsys):
    e = uci.UCIEngine()
    try:
        e.handle('setoption name Hash value 1')
        e.handle('isready')
        capsys.readouterr()
        for limit in (1, 1000):
            e.handle(f'go nodes {limit}')
            e.thread.join(180)
            assert not e.thread.is_alive()
            out = capsys.readouterr()
            assert not out.err
            lines = out.out.splitlines()
            best = [x.split()[1] for x in lines if x.startswith('bestmove ')]
            assert len(best) == 1
            uci.apply_uci_moves(START_FEN, best)
            counts = [int(x.split()[x.split().index('nodes') + 1]) for x in lines if x.startswith('info ') and 'nodes' in x.split()]
            assert counts[-1] == limit and all(n <= limit for n in counts)
    finally:
        e.stop(join=True)
