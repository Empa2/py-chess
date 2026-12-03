import pytest
from engine.time_manager import TimeBudget, TimeManager, allocate_time


def test_fixed_movetime_and_infinite():
    assert allocate_time(movetime=500, remaining=100, increment=500) == TimeBudget(hard=.5)
    assert allocate_time(infinite=True, remaining=1000) == TimeBudget()
    assert allocate_time() == TimeBudget()
    assert allocate_time(movetime=0) == TimeBudget(hard=0)


@pytest.mark.parametrize('remaining,inc,mtg', [(0, 0, 1), (10, 1000, 1), (100, 0, 30), (10000, 200, 30), (1000, -50, 0)])
def test_clock_budget_is_capped(remaining, inc, mtg):
    budget = allocate_time(remaining=remaining, increment=inc, moves_to_go=mtg)
    assert 0 <= budget.soft <= budget.hard <= remaining / 1000
    assert budget.hard <= 2 * budget.soft


def test_allocation_formula():
    assert allocate_time(remaining=30000, increment=1000) == TimeBudget(1.7, 3.4)


def test_deadlines_include_setup():
    now = [10.0]
    manager = TimeManager(TimeBudget(.25, .5), clock=lambda: now[0], started_at=9.875)
    assert manager.remaining_hard() == .375
    assert not manager.should_stop_soft()
    now[0] = 10.125
    assert manager.should_stop_soft() and not manager.should_stop_hard()
    now[0] = 10.375
    assert manager.should_stop_hard() and manager.remaining_hard() == 0


@pytest.mark.parametrize('args', [(-1, None), (None, float('nan')), (2, 1), (None, float('inf'))])
def test_invalid_budget(args):
    with pytest.raises(ValueError):
        TimeBudget(*args)
