import threading
from time import perf_counter

import pytest
from engine.deadline_watchdog import DeadlineWatchdog


@pytest.mark.parametrize('guard', [0., .001, .016])
def test_fires_once_not_before_deadline(guard):
    calls = []
    deadline = perf_counter() + .03
    timer = DeadlineWatchdog(deadline, lambda: calls.append(perf_counter()), guard=guard)
    timer.start()
    timer.join(3)
    assert not timer.is_alive()
    assert len(calls) == 1 and calls[0] >= deadline


@pytest.mark.parametrize('guard', [0., .016])
def test_cancel_long_wait(guard):
    fired = threading.Event()
    timer = DeadlineWatchdog(perf_counter() + 10, fired.set, guard=guard)
    timer.start()
    timer.cancel()
    timer.join(3)
    assert not timer.is_alive() and not fired.is_set()


def test_cancel_before_start():
    fired = threading.Event()
    timer = DeadlineWatchdog(perf_counter() - 1, fired.set)
    timer.cancel()
    timer.start()
    timer.join(3)
    assert not timer.is_alive() and not fired.is_set()


def test_expired_deadline():
    fired = threading.Event()
    timer = DeadlineWatchdog(perf_counter() - 1, fired.set)
    timer.start()
    timer.join(3)
    assert not timer.is_alive() and fired.is_set()


def test_uci_worker_joins_watchdog(monkeypatch):
    import uci
    monkeypatch.setattr(uci, 'search', lambda **kwargs: None)
    engine = uci.UCIEngine()
    engine.hash_mb = 1
    try:
        engine.handle('go movetime 10000')
        timer = engine.timer
        assert timer is not None
        engine.thread.join(10)
        assert not engine.thread.is_alive() and not timer.is_alive()
        engine.handle('go depth 1')
        engine.thread.join(10)
        assert engine.timer is None
        assert engine.stop_flag[0] == 0
    finally:
        engine.stop(join=True)
