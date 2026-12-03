"""Conservative UCI clock allocation and monotonic deadlines (seconds).

The UCI adapter owns the hard-stop timer. Search checks deadlines at Python
boundaries; no extra clock calls are introduced in compiled kernels.
"""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from collections import deque
from statistics import median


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


@dataclass(frozen=True)
class AdaptiveTimeConfig:
    stable_iterations: int = 3
    score_threshold: int = 30
    stable_factor: float = .8
    unstable_factor: float = 1.3
    min_growth: float = 1.5
    max_growth: float = 4.

    def __post_init__(self):
        if not isinstance(self.stable_iterations, int) or self.stable_iterations < 3:
            raise ValueError('stable_iterations must be an integer >= 3')
        if not isinstance(self.score_threshold, int) or self.score_threshold < 1:
            raise ValueError('score_threshold must be a positive integer')
        values = (self.stable_factor, self.unstable_factor, self.min_growth, self.max_growth)
        if not all(isfinite(v) for v in values) or not (0 < self.stable_factor <= 1 <= self.unstable_factor and 1 <= self.min_growth <= self.max_growth):
            raise ValueError('invalid adaptive time factors')


class TimeManager:
    """One instance per go. Time spent in setup counts toward the deadline."""
    def __init__(self, budget, *, clock=perf_counter, started_at=None,
                 adaptive=False, config=None):
        self.budget = budget
        self.clock = clock
        self.started_at = clock() if started_at is None else started_at
        self.adaptive = bool(adaptive and budget.soft is not None and budget.hard is not None)
        self.config = AdaptiveTimeConfig() if config is None else config
        self.samples = deque(maxlen=self.config.stable_iterations)
        self.iteration_times = deque(maxlen=3)
        self.soft_limit = budget.soft
        self.predicted_next = None
        self.time_factor = 1.
        self.stop_reason = None

    def record_iteration(self, move, score, duration):
        """Record completed iterations only; duration is in seconds.

        Use raw evaluation units. Growth is a bounded median of recent
        per-iteration ratios, not a guarantee of the next search cost.
        """
        if not self.adaptive:
            return
        self.samples.append((move, score))
        if isfinite(duration) and duration > 0:
            self.iteration_times.append(duration)
        else:
            self.iteration_times.clear()
        cfg = self.config
        self.time_factor = 1.
        if len(self.samples) >= 2:
            prev, curr = self.samples[-2], self.samples[-1]
            if prev[0] != curr[0] or abs(curr[1] - prev[1]) >= cfg.score_threshold:
                self.time_factor = cfg.unstable_factor
            elif len(self.samples) == cfg.stable_iterations:
                moves, scores = zip(*self.samples)
                if len(set(moves)) == 1 and max(scores) - min(scores) < cfg.score_threshold:
                    self.time_factor = cfg.stable_factor
        self.soft_limit = min(self.budget.hard, self.budget.soft * self.time_factor)
        self.predicted_next = None
        if len(self.iteration_times) >= 3:
            a, b, c = self.iteration_times
            growth = min(cfg.max_growth, max(cfg.min_growth, median((b / a, c / b))))
            self.predicted_next = c * growth

    def elapsed(self):
        return max(0., self.clock() - self.started_at)

    def should_stop_soft(self):
        if self.soft_limit is None:
            return False
        elapsed = self.elapsed()
        if elapsed >= self.soft_limit:
            self.stop_reason = 'soft'
            return True
        if (self.adaptive and self.predicted_next is not None and
                elapsed + self.predicted_next >= self.budget.hard):
            self.stop_reason = 'predicted_hard'
            return True
        return False

    def should_stop_hard(self):
        return self.budget.hard is not None and self.elapsed() >= self.budget.hard

    def remaining_hard(self):
        if self.budget.hard is None:
            return None
        return max(0., self.budget.hard - self.elapsed())
