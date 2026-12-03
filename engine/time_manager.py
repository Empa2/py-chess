"""Conservative UCI clock allocation and monotonic deadlines (seconds).

The UCI adapter owns the hard-stop timer. Search checks deadlines at Python
boundaries; no extra clock calls are introduced in compiled kernels.
"""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter


@dataclass(frozen=True)
class TimeBudget:
    soft: float | None = None
    hard: float | None = None

    def __post_init__(self):
        for value in (self.soft, self.hard):
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError('time limits must be finite and nonnegative')
        if self.soft is not None and self.hard is not None and self.soft > self.hard:
            raise ValueError('soft limit cannot exceed hard limit')


def allocate_time(*, movetime=None, infinite=False, remaining=None,
                  increment=0, moves_to_go=30):
    """UCI inputs in milliseconds; fixed movetime is never multiplied."""
    if movetime is not None:
        return TimeBudget(hard=max(0, movetime) / 1000)
    if infinite or remaining is None:
        return TimeBudget()
    remaining = max(0, remaining)
    available = remaining - min(100, remaining * .1)
    soft = min(available, remaining / max(1, moves_to_go) + .7 * max(0, increment))
    hard = min(available, 2 * soft)
    return TimeBudget(soft / 1000, hard / 1000)


class TimeManager:
    """One instance per go. Time spent in setup counts toward the deadline."""
    def __init__(self, budget, *, clock=perf_counter, started_at=None):
        self.budget = budget
        self.clock = clock
        self.started_at = clock() if started_at is None else started_at

    def elapsed(self):
        return max(0., self.clock() - self.started_at)

    def should_stop_soft(self):
        return self.budget.soft is not None and self.elapsed() >= self.budget.soft

    def should_stop_hard(self):
        return self.budget.hard is not None and self.elapsed() >= self.budget.hard

    def remaining_hard(self):
        if self.budget.hard is None:
            return None
        return max(0., self.budget.hard - self.elapsed())
