"""Deterministic policy and search/UCI integration tests."""
import importlib
import pytest
import uci
from engine.time_manager import TimeBudget, TimeManager, AdaptiveTimeConfig

S = importlib.import_module('engine.search')


def test_stability_and_instability():
    m = TimeManager(TimeBudget(1., 2.), adaptive=True)
    for score in (10, 15, 20):
        m.record_iteration(1, score, .01)
    assert m.time_factor == .8 and m.soft_limit == .8
    m.record_iteration(2, 20, .02)
    assert m.time_factor == 1.3 and m.soft_limit == 1.3
    m.record_iteration(2, 50, .03)
    assert m.time_factor == 1.3
    m.record_iteration(2, 51, .04)
    assert m.time_factor == 1.
    assert m.budget.hard == 2.


def test_hard_cap_and_custom_config():
    m = TimeManager(TimeBudget(1., 1.1), adaptive=True,
                    config=AdaptiveTimeConfig(unstable_factor=2.))
    m.record_iteration(1, 0, .1)
    m.record_iteration(2, 0, .1)
    assert m.soft_limit == 1.1 and m.budget.hard == 1.1


def test_prediction_and_deadline():
    now = [0.]
    m = TimeManager(TimeBudget(1., 2.), adaptive=True, clock=lambda: now[0])
    for duration in (.05, .1, .2):
        m.record_iteration(1, 0, duration)
    assert m.predicted_next == pytest.approx(.4)
    now[0] = .4
    assert not m.should_stop_soft()
    m.record_iteration(2, 0, .7)
    now[0] = 1.05
    assert now[0] < m.soft_limit
    assert m.should_stop_soft() and m.stop_reason == 'predicted_hard'
    assert not m.should_stop_hard()
    now[0] = 2.
    assert m.should_stop_hard()


@pytest.mark.parametrize('budget,adaptive', [(TimeBudget(1., 2.), False), (TimeBudget(hard=1.), True), (TimeBudget(), True)])
def test_nonadaptive(budget, adaptive):
    m = TimeManager(budget, adaptive=adaptive)
    for i in range(4):
        m.record_iteration(i, 100*i, .1)
    assert not m.adaptive and m.soft_limit == budget.soft
    assert m.predicted_next is None and not m.samples


@pytest.mark.parametrize('kwargs', [{'stable_iterations':2}, {'score_threshold':0}, {'stable_factor':float('nan')}, {'unstable_factor':.9}, {'max_growth':1.}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        AdaptiveTimeConfig(**kwargs)


def test_search_records_only_completed_iterations(monkeypatch):
    now = [0.]
    def root(*args):
        now[0] += .25
        S.generate_moves(args[0], args[1], args[5], S.MOVES_OFFSET)
        args[12][S.NODES] += 1
        return args[5][S.MOVES_OFFSET], 10
    monkeypatch.setattr(S, '_root', root)
    m = TimeManager(TimeBudget(.9, 2.), adaptive=True, clock=lambda: now[0])
    seen = []
    result = S.search(max_depth=8, tt_mb=1, verbose=False, time_manager=m,
                      on_depth=lambda r: seen.append(r['depth']))
    assert seen == [1, 2, 3] and result['depth'] == 3
    assert m.soft_limit == pytest.approx(.72) and len(m.samples) == 3
    assert m.stop_reason == 'soft'


def test_uci_mode_and_switch(monkeypatch):
    calls = []
    monkeypatch.setattr(uci, 'search', lambda **kwargs: calls.append(kwargs))
    e = uci.UCIEngine()
    e.handle('setoption name Hash value 1')
    try:
        for command, expected in [('go wtime 60000 btime 60000', True),
                                  ('go movetime 500', False),
                                  ('go depth 4', False), ('go nodes 5000', False),
                                  ('go infinite', False),
                                  ('go depth 4 wtime 60000', False),
                                  ('go nodes 5000 wtime 60000', False)]:
            e.handle(command)
            e.thread.join(10)
            assert not e.thread.is_alive()
            manager = calls[-1]['time_manager']
            assert bool(manager and manager.adaptive) == expected
            assert calls[-1]['collect_pv'] is True
        e.handle('setoption name AdaptiveTime value false')
        e.handle('go wtime 60000 btime 60000')
        e.thread.join(10)
        assert not calls[-1]['time_manager'].adaptive
        e.handle('setoption name AdaptiveTime value true')
        e.handle('go wtime 60000 btime 60000')
        e.thread.join(10)
        assert calls[-1]['time_manager'].adaptive
    finally:
        e.stop(join=True)
