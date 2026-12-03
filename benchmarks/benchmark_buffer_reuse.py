"""Compare end-to-end search() overhead with fresh vs reused search workspace."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from engine.nnue import load_nnue
from engine.search import SearchContext, search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--tt-mb', type=int, default=32)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    net = Path(__file__).resolve().parents[1] / 'nets' / 'nnue_128_v1.bin'
    weights = load_nnue(net)
    common = dict(max_depth=args.depth, tt_mb=args.tt_mb, verbose=False, nnue_weights=weights)
    context = SearchContext()
    variants = {'fresh': {}, 'reused': dict(search_context=context)}
    fields = ('bestmove', 'score', 'nodes', 'qnodes', 'depth')
    expected = None
    measurements = {name: [] for name in variants}
    # Compile/warm both paths before timing. Each call gets a fresh TT.
    for kw in variants.values():
        search(**common, **kw)
    for i in range(args.repeats):
        order = ('fresh', 'reused') if i % 2 == 0 else ('reused', 'fresh')
        for name in order:
            t0 = perf_counter()
            result = search(**common, **variants[name])
            wall = perf_counter() - t0
            signature = tuple(result[k] for k in fields)
            if expected is None:
                expected = signature
            if signature != expected:
                raise RuntimeError(f'Search parity failure: {name}, {signature} != {expected}')
            measurements[name].append((wall, wall - result['time']))
    print(f'Depth {args.depth}, {args.repeats} repeats/variant, TT {args.tt_mb} MB')
    print('Identical bestmove, score, nodes, qnodes and depth:', expected)
    for name, rows in measurements.items():
        print(f'{name:>6}: median wall {median(r[0] for r in rows)*1000:.3f} ms; '
              f'non-search overhead {median(r[1] for r in rows)*1000:.3f} ms')
    difference = median(r[0] for r in measurements['fresh']) - median(r[0] for r in measurements['reused'])
    print(f'Median wall-time saving: {difference*1000:.3f} ms')
    print('Includes setup/reporting overhead, both variants use preloaded NNUE and fresh TT; excludes initial workspace allocation.')


if __name__ == '__main__':
    main()
