"""Cancellable hard-deadline watchdog, independent of the search kernels."""
import sys
import threading
from time import perf_counter, sleep


class DeadlineWatchdog(threading.Thread):
    """Wait against an absolute perf_counter deadline (seconds).

    Event.wait handles the long wait and cancellation. Near the deadline,
    yield the CPU instead of relying on the coarse Windows event timeout.
    This is best effort, not a real-time guarantee.
    """

    def __init__(self, deadline, callback, *, guard=None):
        super().__init__(daemon=True, name='PyChessDeadline')
        self.deadline = deadline
        self.callback = callback
        self.guard = (0.016 if sys.platform == 'win32' else 0.001) if guard is None else guard
        if self.guard < 0:
            raise ValueError('guard must be nonnegative')
        self.cancelled = threading.Event()

    def cancel(self):
        self.cancelled.set()

    def run(self):
        while not self.cancelled.is_set():
            remaining = self.deadline - perf_counter()
            if remaining <= 0:
                if not self.cancelled.is_set():
                    self.callback()
                return
            if remaining > self.guard:
                self.cancelled.wait(remaining - self.guard)
            else:
                # Yield rather than spin with the GIL held. On Windows this
                # final phase may consume CPU for up to the guard interval.
                sleep(0)
