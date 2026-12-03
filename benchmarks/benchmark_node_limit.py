"""Measure actual node-budget precision with fresh TT and reusable workspace."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter
from engine.nnue import load_nnue
from engine.search import SearchContext, search, MAX_PLY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limits', nargs='+', type=int, default=[1, 1000, 10000, 100000, 1000000])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--tt-mb', type=int, default=32)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.limits) < 1:
        parser.error('limits and repeats must be positive')
    weights = load_nnue(Path(__file__).resolve().parents[1] / 'nets' / 'nnue_128_v1.bin')
    common = dict(nnue_weights=weights, tt_mb=args.tt_mb, verbose=False, search_context=SearchContext())
    search(max_depth=2, **common)
    for limit in args.limits:
        signatures, walls = [], []
        for _ in range(args.repeats):
            t0 = perf_counter()
            r = search(max_depth=MAX_PLY-3, node_limit=limit, **common)
            walls.append(perf_counter()-t0)
            total = r['nodes'] + r['qnodes']
            if total != r['stats'].total_nodes or total > limit:
                raise RuntimeError(f'Node accounting error: {total} / {limit}')
            signatures.append((total, r['qnodes'], r['depth'], r['bestmove'], r['score']))
        if any(s != signatures[0] for s in signatures):
            raise RuntimeError(f'Non-deterministic results at limit {limit}: {signatures}')
        total, qnodes, depth, move, score = signatures[0]
        print(f'Limit {limit:,}: actual {total:,}; qnodes {qnodes:,}; overshoot {max(0,total-limit)}; '
              f'completed depth {depth}; {move}; score {score}; median wall {median(walls):.6f}s; deterministic {args.repeats}/{args.repeats}')
    print('Counts match existing NODES + QNODES convention; root and legal probes are not separate nodes.')
    print('Terminal/mate/max-depth searches may finish before the budget. Depth 0 score is a placeholder.')

if __name__ == '__main__':
    main()
