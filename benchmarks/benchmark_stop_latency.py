"""Diagnose timer firing and worker completion, without modifying engine code."""
import argparse
from statistics import median
from time import perf_counter
from unittest.mock import patch
import threading
import uci


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limits', nargs='+', type=int, default=[10, 50, 100, 500, 1000])
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--timer', choices=['watchdog', 'legacy'], default='watchdog')
    p.add_argument('--tt-mb', type=int, default=32)
    args = p.parse_args()
    if args.repeats < 1 or any(ms < 1 for ms in args.limits) or not 1 <= args.tt_mb <= 1024:
        p.error('positive limits/repeats and Hash in [1,1024] required')
    engine = uci.UCIEngine()
    original_timer = threading.Timer
    original_watchdog = uci.DeadlineWatchdog
    events = {}
    messages = []

    def send(message):
        messages.append(message)
        if message.startswith('bestmove '):
            events['bestmove'] = perf_counter()

    def timer(deadline, function):
        events['scheduled'] = perf_counter()
        events['due'] = deadline
        def fire():
            events['fire'] = perf_counter()
            function()
        if args.timer == 'legacy':
            result = original_timer(max(0., deadline - perf_counter()), fire)
            result.daemon = True
            return result
        return original_watchdog(deadline, fire)

    with patch.object(uci, 'send', send):
        try:
            engine.handle(f'setoption name Hash value {args.tt_mb}')
            engine.handle('isready')
            engine.handle('go depth 4')
            engine.thread.join(300)
            if engine.thread.is_alive():
                raise RuntimeError('warmup timed out')
            # Time the warmed engine, including setup and bestmove reporting.
            with patch.object(uci, 'DeadlineWatchdog', timer):
                for ms in args.limits:
                    wall, overshoot, timer_late, after_fire, setup, join_tail = [], [], [], [], [], []
                    for _ in range(args.repeats):
                        engine.handle('ucinewgame')
                        events.clear()
                        messages.clear()
                        start = perf_counter()
                        engine.handle(f'go movetime {ms}')
                        engine.thread.join(max(10, ms / 1000 + 5))
                        end = perf_counter()
                        if engine.thread.is_alive():
                            raise RuntimeError('worker did not exit')
                        # Join a cancelled/fired timer too, before clearing sample state.
                        if engine.timer is not None:
                            engine.timer.join(5)
                            if engine.timer.is_alive():
                                raise RuntimeError('timer did not exit')
                        best = [m.split()[1] for m in messages if m.startswith('bestmove ')]
                        if len(best) != 1:
                            raise RuntimeError(f'expected one bestmove: {messages}')
                        uci.apply_uci_moves(engine.fen, best)
                        wall.append((end-start)*1000)
                        overshoot.append(max(0., wall[-1]-ms))
                        join_tail.append((end-events['bestmove'])*1000)
                        if 'scheduled' in events:
                            setup.append((events['scheduled']-start)*1000)
                        if 'fire' in events:
                            timer_late.append((events['fire']-events['due'])*1000)
                            after_fire.append((events['bestmove']-events['fire'])*1000)
                    def fmt(xs):
                        return f'{median(xs):.3f}/{max(xs):.3f}' if xs else 'n/a'
                    print(f'{ms:5d} ms | wall {fmt(wall)} | overshoot {fmt(overshoot)} | '
                          f'setup {fmt(setup)} | timer lateness {fmt(timer_late)} | '
                          f'fire-to-bestmove {fmt(after_fire)} | bestmove-to-join {fmt(join_tail)} | '
                          f'timer fired {len(timer_late)}/{args.repeats}')
                print('All durations in ms, median/max. Setup is time to timer construction.')
                print(f'Timer mode: {args.timer}; lateness relative to absolute go deadline.')
                print('Fire-to-bestmove includes cooperative stopping and reporting; not pure polling latency.')
                print('Negative fire-to-bestmove can occur if search finishes independently of the timer.')
                print('Instrumentation adds overhead; these are observations, not guaranteed deadlines.')
        finally:
            engine.stop(join=True)


if __name__ == '__main__':
    main()
