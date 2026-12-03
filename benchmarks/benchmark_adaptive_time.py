"""Compare clock allocation on identical positions; not an Elo test."""
import argparse
from statistics import median
from time import perf_counter
import uci

POSITIONS = ('position startpos', 'position startpos moves e2e4 e7e5 g1f3 b8c6',
             'position startpos moves d2d4 d7d5 c2c4 e7e6',
             'position startpos moves e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--remaining', type=int, default=6000, help='clock per side in ms')
    p.add_argument('--increment', type=int, default=0, help='increment in ms')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--tt-mb', type=int, default=32)
    args = p.parse_args()
    if args.remaining < 1 or args.increment < 0 or args.repeats < 1 or not 1 <= args.tt_mb <= 1024:
        p.error('invalid benchmark arguments')
    command = f'go wtime {args.remaining} btime {args.remaining} winc {args.increment} binc {args.increment}'
    e = uci.UCIEngine()
    messages = []
    original_send = uci.send
    original_search = uci.search
    results = []
    def search(**kwargs):
        result = original_search(**kwargs)
        if kwargs.get('time_manager') is not None:
            results.append((result, kwargs['time_manager']))
        return result
    uci.send = messages.append
    uci.search = search
    rows = {False: [], True: []}
    try:
        e.handle(f'setoption name Hash value {args.tt_mb}')
        e.handle('isready')
        # Warm PV-specific code and allocate persistent resources before timing.
        e.handle('go depth 4')
        e.thread.join(120)
        if e.thread.is_alive():
            raise RuntimeError('warmup timed out')
        for repeat in range(args.repeats):
            for i, position in enumerate(POSITIONS):
                order = (False, True) if (repeat + i) % 2 == 0 else (True, False)
                pair = {}
                for adaptive in order:
                    e.handle('ucinewgame')
                    e.handle(position)
                    e.handle(f'setoption name AdaptiveTime value {str(adaptive).lower()}')
                    messages.clear(); results.clear()
                    _, budget, _ = uci.parse_go_budget(command, e.fen)
                    start = perf_counter()
                    e.handle(command)
                    e.thread.join(max(10, budget.hard + 5))
                    elapsed = perf_counter() - start
                    if e.thread.is_alive() or len(results) != 1:
                        raise RuntimeError('search did not complete successfully')
                    result, manager = results[0]
                    best = [x.split()[1] for x in messages if x.startswith('bestmove ')]
                    if best != [result['bestmove']]:
                        raise RuntimeError('invalid bestmove output')
                    uci.apply_uci_moves(e.fen, best)
                    rows[adaptive].append((elapsed, result['depth'], result['stats'].total_nodes, max(0., elapsed-budget.hard)))
                    pair[adaptive] = f"{elapsed*1000:.1f} ms d{result['depth']} {best[0]} score {result['score']} ({manager.stop_reason or 'hard/other'})"
                print(f'Repeat {repeat+1}, position {i+1}: static {pair[False]}; adaptive {pair[True]}')
        for adaptive, samples in rows.items():
            print(f"{'adaptive' if adaptive else 'static':>8}: median wall {median(x[0] for x in samples)*1000:.3f} ms; "
                  f"mean depth {sum(x[1] for x in samples)/len(samples):.2f}; total nodes {sum(x[2] for x in samples):,}; "
                  f"max hard overshoot {max(x[3] for x in samples)*1000:.3f} ms")
        print('Paired positions, alternating order, cleared TT each search; time and depth may differ by design. Not an Elo test.')
    finally:
        e.stop(join=True)
        uci.send = original_send
        uci.search = original_search


if __name__ == '__main__':
    main()
