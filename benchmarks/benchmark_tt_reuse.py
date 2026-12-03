"""Compare fresh TT with retained hash moves across a sequence of roots.

This is a fixed-depth experiment, not an Elo test. Old score bounds are
intentionally invalidated at each new search. Both variants reuse NNUE.
"""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from engine.nnue import load_nnue
from engine.search import search
from engine.tt import create_tt, tt_capacity
from uci import parse_position

LINES = (
    'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6',
    'd2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7',
)
FIELDS = ('bestmove', 'score', 'nodes', 'qnodes', 'depth')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--depth', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--tt-mb', type=int, default=32)
    args = parser.parse_args()
    if args.repeats < 1 or args.tt_mb < 1 or not 1 <= args.depth <= 125:
        parser.error('positive repeats/TT size and depth in [1,125] required')
    net = Path(__file__).resolve().parents[1] / 'nets' / 'nnue_128_v1.bin'
    weights = load_nnue(net)
    common = dict(nnue_weights=weights, max_depth=args.depth,
                  tt_mb=args.tt_mb, verbose=False)
    positions = []
    for line in LINES:
        moves = line.split()
        positions.append([parse_position('position startpos moves ' + ' '.join(moves[:i]))
                          for i in range(0, len(moves)+1, 2)])
    # Warm both paths; each timed sequence starts with an empty table.
    search(**common)
    search(**common, transposition_table=create_tt(args.tt_mb))
    totals = {'fresh': [], 'reused': []}
    for rep in range(args.repeats):
        results = {}
        for name in (('fresh', 'reused') if rep % 2 == 0 else ('reused', 'fresh')):
            wall = 0.0
            nodes = hits = cutoffs = 0
            signatures = []
            for sequence in positions:
                table = create_tt(args.tt_mb) if name == 'reused' else None
                for fen, history in sequence:
                    t0 = perf_counter()
                    result = search(**common, fen=fen, position_history=history,
                                    transposition_table=table)
                    wall += perf_counter() - t0
                    st = result['stats']
                    nodes += st.total_nodes
                    hits += st.tt_hits
                    cutoffs += st.tt_cutoffs
                    signatures.append(tuple(result[k] for k in FIELDS))
            totals[name].append((wall, nodes, hits, cutoffs))
            results[name] = signatures
        for i in range(0, len(results['fresh']), len(positions[0])):
            if results['fresh'][i] != results['reused'][i]:
                raise RuntimeError('Empty-table parity failure at first root of sequence')
        same = sum(a[:2] == b[:2] for a, b in zip(results['fresh'], results['reused']))
        for i, (fresh, reused) in enumerate(zip(results['fresh'], results['reused'])):
            if fresh[:2] != reused[:2]:
                line, root = divmod(i, len(positions[0]))
                fen, _ = positions[line][root]
                print(f'  Difference: line {line+1}, ply {root*2}; FEN: {fen}')
                print(f'    fresh: {dict(zip(FIELDS, fresh))}')
                print(f'    reused: {dict(zip(FIELDS, reused))}')
                print(f'    score delta (reused - fresh): {reused[1]-fresh[1]:+d} raw score units')
        print(f'Repeat {rep+1}: same bestmove and score {same}/{len(results["fresh"])}; '
              f'fresh nodes {totals["fresh"][-1][1]:,}, reused nodes {totals["reused"][-1][1]:,}')
    print(f'Depth {args.depth}, {args.repeats} repeats, requested TT {args.tt_mb} MiB; '
          f'{tt_capacity(create_tt(args.tt_mb)):,} slots')
    for name, rows in totals.items():
        print(f'{name:>6}: median wall {median(r[0] for r in rows):.6f} s; '
              f'nodes {median(r[1] for r in rows):,.0f}; hits {median(r[2] for r in rows):,.0f}; '
              f'cutoffs {median(r[3] for r in rows):,.0f}')
    print('Wall excludes initial persistent allocation; includes per-search setup.')
    print('Old moves may change the tree; old score bounds are not reused across roots.')


if __name__ == '__main__':
    main()
