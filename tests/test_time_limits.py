"""Deterministic deadline tests, plus a real warmed UCI timing integration."""
import importlib
from time import perf_counter
import threading
import numpy as np
import pytest
import uci
from engine.board import START_FEN
from engine.time_manager import TimeBudget, TimeManager

S = importlib.import_module('engine.search')


def test_parse_time_budget():
    black, _ = uci.parse_position('position startpos moves e2e4')
    depth, budget, nodes = uci.parse_go_budget('go wtime 30000 btime 60000 winc 1000 binc 2000 nodes 50 depth 7', black)
    assert (depth, budget, nodes) == (7, TimeBudget(3.4, 6.8), 50)
    assert uci.parse_go('go movetime 500', START_FEN)[1] == .5
    assert uci.parse_go('go infinite', START_FEN)[1] is None


def simulated_root(args):
    pieces, occupancy, state = args[:3]
    moves = args[6]
    S.generate_moves(pieces, occupancy, state, moves[0])
    args[16][S.NODES] += 1
    return moves[0, 0], 10


def test_soft_stops_after_completed_iteration(monkeypatch):
    now = [0.]
    def root(*args):
        now[0] += .3
        return simulated_root(args)
    monkeypatch.setattr(S, '_root', root)
    manager = TimeManager(TimeBudget(.5, 2.), clock=lambda: now[0])
    seen = []
    result = S.search(max_depth=8, tt_mb=1, verbose=False, time_manager=manager, on_depth=lambda r: seen.append(r['depth']))
    assert seen == [1, 2] and result['depth'] == 2
    assert result['stats'].total_nodes == 2


def test_hard_discards_interrupted_iteration(monkeypatch):
    now = [0.]
    def root(*args):
        now[0] += .3
        return simulated_root(args)
    monkeypatch.setattr(S, '_root', root)
    manager = TimeManager(TimeBudget(hard=.5), clock=lambda: now[0])
    flag = np.zeros(1, dtype=np.int32)
    result = S.search(max_depth=8, tt_mb=1, verbose=False, time_manager=manager, stop_flag=flag)
    assert flag[0] == 1 and result['depth'] == 1 and result['score'] == 10
    assert result['stats'].total_nodes == 2


def test_expired_budget_legal_fallback(monkeypatch):
    def root(*args):
        pytest.fail('expired budget must not enter root')
    monkeypatch.setattr(S, '_root', root)
    manager = TimeManager(TimeBudget(hard=0))
    result = S.search(tt_mb=1, verbose=False, time_manager=manager)
    assert result['depth'] == 0 and result['stats'].total_nodes == 0
    uci.apply_uci_moves(START_FEN, [result['bestmove']])


def test_uci_timer_and_fresh_flag(monkeypatch):
    calls = []
    entered = threading.Event()
    def search(**kwargs):
        calls.append(kwargs)
        if kwargs['time_manager'] is not None:
            entered.set()
            flag = kwargs['stop_flag']
            end = perf_counter() + 3
            while not flag[0] and perf_counter() < end:
                threading.Event().wait(.001)
            assert flag[0] == 1
    monkeypatch.setattr(uci, 'search', search)
    e = uci.UCIEngine()
    e.handle('setoption name Hash value 1')
    try:
        e.handle('go movetime 100 nodes 100000')
        assert entered.wait(3)
        e.thread.join(5)
        assert not e.thread.is_alive()
        assert calls[-1]['stop_flag'][0] == 1 and calls[-1]['node_limit'] == 100000
        previous = calls[-1]['stop_flag']
        e.handle('go depth 1')
        e.thread.join(5)
        assert calls[-1]['stop_flag'] is not previous and calls[-1]['stop_flag'][0] == 0
        assert calls[-1]['time_manager'] is None
    finally:
        e.stop(join=True)


def test_real_warmed_uci(capsys):
    e = uci.UCIEngine()
    e.handle('setoption name Hash value 1')
    try:
        e.handle('isready')
        capsys.readouterr()
        for command in ('go movetime 50', 'go wtime 1500 btime 1500', 'go movetime 500 nodes 1', 'go depth 2'):
            e.handle(command)
            e.thread.join(10)
            assert not e.thread.is_alive()
            out = capsys.readouterr()
            assert not out.err
            best = [line.split()[1] for line in out.out.splitlines() if line.startswith('bestmove ')]
            assert len(best) == 1
            uci.apply_uci_moves(START_FEN, best)
    finally:
        e.stop(join=True)
