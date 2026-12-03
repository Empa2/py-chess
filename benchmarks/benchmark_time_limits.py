"""Measure warmed end-to-end UCI timing and cooperative hard-limit overshoot."""
import argparse
from statistics import median
from time import perf_counter
import uci


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limits', nargs='+', type=int, default=[10, 50, 100, 500, 1000])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--tt-mb', type=int, default=32)
    args = p.parse_args()
    if args.repeats < 1 or any(n < 1 for n in args.limits):
        p.error('positive limits and repeats required')
    engine = uci.UCIEngine()
    original_send = uci.send
    messages = []
    uci.send = messages.append
    try:
        engine.handle(f'setoption name Hash value {args.tt_mb}')
        engine.handle('isready')
        for ms in args.limits:
            samples = []
            for _ in range(args.repeats):
                engine.handle('ucinewgame')
                messages.clear()
                t0 = perf_counter()
                engine.handle(f'go movetime {ms}')
                engine.thread.join(max(10, ms / 1000 + 5))
                elapsed = (perf_counter() - t0) * 1000
                if engine.thread.is_alive():
                    raise RuntimeError('search did not finish')
                best = [x.split()[1] for x in messages if x.startswith('bestmove ')]
                if len(best) != 1:
                    raise RuntimeError(f'expected one bestmove: {messages}')
                uci.apply_uci_moves(engine.fen, best)
                samples.append(elapsed)
            print(f'movetime {ms:5d} ms: median wall {median(samples):9.3f} ms; '
                  f'max positive overshoot {max(0., max(samples)-ms):9.3f} ms')
        print('Includes go setup, worker startup, cooperative stop, reporting and join; excludes isready warmup.')
        print('Wall overshoot is not a guaranteed bound; OS scheduling and cold JIT can increase it.')
    finally:
        engine.stop(join=True)
        uci.send = original_send


if __name__ == '__main__':
    main()
