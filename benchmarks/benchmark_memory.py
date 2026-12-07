"""Repeated-search memory diagnostic for PyChess V18.

Run from repository root: python -m benchmarks.benchmark_memory --nrt off
Run each NRT/resource mode in a fresh process. Not a speed benchmark.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

MIB = 1024 ** 2
ROOT = Path(__file__).resolve().parents[1]


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--nrt', choices=('on', 'off'), required=True)
    ap.add_argument('--mode', choices=('reuse', 'fresh'), default='reuse')
    ap.add_argument('--iterations', type=positive, default=10000)
    ap.add_argument('--depth', type=positive, default=5)
    ap.add_argument('--tt-mb', type=positive, default=32)
    ap.add_argument('--sample-every', type=positive, default=100)
    ap.add_argument('--warmup-rounds', type=positive, default=2)
    ap.add_argument('--positions', type=Path, help='EPD/FEN file; default startpos')
    ap.add_argument('--net', type=Path, default=ROOT / 'nets/nnue_128_v1.bin')
    ap.add_argument('--no-pv', action='store_true', help='Disable PV reconstruction')
    ap.add_argument('--no-nrt-stats', action='store_true', help='RSS/USS only')
    ap.add_argument('--max-growth-mib', type=float, default=16.0,
                    help='Final private/USS (RSS fallback) growth warning threshold')
    ap.add_argument('--name', help='Output basename (no directory)')
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'benchmarks/results/memory')
    ap.add_argument('--reference', type=Path, help='Compare signatures with a previous JSON report')
    args = ap.parse_args()
    if not 0 <= args.max_growth_mib < float('inf'):
        ap.error('--max-growth-mib must be finite and nonnegative')
    name = args.name or f'memory_{args.mode}_nrt_{args.nrt}_d{args.depth}'
    if Path(name).name != name or name in ('.', '..'):
        ap.error('--name must be a basename')
    if 'numba' in sys.modules or 'engine' in sys.modules:
        raise RuntimeError('Run in a fresh Python process before importing engine or Numba')
    os.environ['CHESS_NRT'] = '1' if args.nrt == 'on' else '0'
    os.environ['NUMBA_NRT_STATS'] = '0' if args.no_nrt_stats else '1'
    import engine.config as config
    import numba
    import numpy as np
    import psutil
    from numba.core.runtime import rtsys
    from engine.board import START_FEN, load_fen
    from engine.nnue import load_nnue
    from engine.search import SearchContext, search
    from engine.tt import create_tt, clear_tt, tt_size_bytes

    assert config.USE_NRT == (args.nrt == 'on')
    positions = []
    if args.positions is None:
        positions.append(('startpos', START_FEN))
    else:
        for line_no, raw in enumerate(args.positions.read_text(encoding='utf-8-sig').splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            tokens = line.split()
            if len(tokens) < 4:
                raise ValueError(f'{args.positions}:{line_no}: expected FEN/EPD')
            fen = ' '.join(tokens[:4]) + ' 0 1'
            if len(tokens) >= 6 and tokens[4].isdigit() and tokens[5].isdigit():
                fen = ' '.join(tokens[:6])
            load_fen(fen)
            positions.append((f'line_{line_no}', fen))
    if not positions:
        raise ValueError('No positions')
    weights = load_nnue(args.net)
    context = SearchContext() if args.mode == 'reuse' else None
    tt = create_tt(args.tt_mb) if args.mode == 'reuse' else None
    stop = np.zeros(1, dtype=np.int32)
    process = psutil.Process()
    def run(fen):
        # Reset TT bounds AND move-ordering state to the engine's new-game semantics.
        # Fresh mode lets search allocate and release its own TT and workspace.
        if tt is not None:
            clear_tt(tt)
        stop.fill(0)
        result = search(fen=fen, nnue_weights=weights, max_depth=args.depth,
                        tt_mb=args.tt_mb, verbose=False, dynamic_lmr=False,
                        stop_flag=stop, search_context=context,
                        transposition_table=tt, collect_pv=not args.no_pv)
        return {'bestmove': result['bestmove'], 'score': int(result['score']),
                'depth': int(result['depth']), 'nodes': int(result['nodes']),
                'qnodes': int(result['qnodes']), 'pv': list(result.get('pv', ()))}

    print(f'NRT={args.nrt} mode={args.mode} depth={args.depth} positions={len(positions)}', flush=True)
    print(f'Python={platform.python_version()} Numba={numba.__version__} NumPy={np.__version__}', flush=True)
    print(f'Cache: {config.CACHE_DIR}', flush=True)
    if tt is not None:
        print(f'TT actual: {tt_size_bytes(tt)/MIB:.2f} MiB', flush=True)
    print('Warming all positions before measurement...', flush=True)
    expected = {}
    for _ in range(args.warmup_rounds):
        for key, fen in positions:
            sig = run(fen)
            if key in expected and sig != expected[key]:
                raise RuntimeError(f'Warmup result mismatch: {key}: {expected[key]} != {sig}')
            expected[key] = sig
    metadata = {'nrt': args.nrt, 'mode': args.mode, 'depth': args.depth,
                'tt_mb': args.tt_mb, 'collect_pv': not args.no_pv,
                'positions': dict(positions), 'python': platform.python_version(),
                'numba': numba.__version__, 'numpy': np.__version__, 'platform': platform.platform(),
                'net_sha256': __import__('hashlib').sha256(args.net.read_bytes()).hexdigest()}
    if args.reference:
        ref = json.loads(args.reference.read_text(encoding='utf-8'))
        for key in ('depth', 'tt_mb', 'collect_pv', 'positions', 'net_sha256'):
            if ref['metadata'][key] != metadata[key]:
                raise ValueError(f'Reference settings differ: {key}')
        if ref['signatures'] != expected:
            raise RuntimeError('Reference signatures differ from warmup signatures')
        print('Reference signatures match.', flush=True)

    def snapshot(i):
        gc.collect()
        mem = process.memory_info()
        try:
            full = process.memory_full_info()
            uss = getattr(full, 'uss', None)
        except (psutil.AccessDenied, NotImplementedError, AttributeError):
            uss = None
        row = {'iteration': i, 'elapsed_s': round(perf_counter()-started, 6),
               'rss_bytes': mem.rss, 'uss_bytes': uss,
               'private_bytes': getattr(mem, 'private', None)}
        if not args.no_nrt_stats:
            s = rtsys.get_allocation_stats()
            row.update(alloc=int(s.alloc), free=int(s.free), mi_alloc=int(s.mi_alloc), mi_free=int(s.mi_free),
                       live_alloc=int(s.alloc)-int(s.free), live_mi=int(s.mi_alloc)-int(s.mi_free))
        return row

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / (name + '.csv')
    json_path = args.output_dir / (name + '.json')
    started = perf_counter()
    baseline = snapshot(0)
    metric = next(k for k in ('private_bytes', 'uss_bytes', 'rss_bytes') if baseline[k] is not None)
    rows = [baseline]
    completed = 0
    mismatch = None
    interrupted = False
    total_nodes = 0
    def sample(i, writer, stream):
        row = snapshot(i)
        rows.append(row)
        writer.writerow(row)
        stream.flush()
        growth = (row[metric]-baseline[metric])/MIB if row[metric] is not None else float('nan')
        nrt = '' if args.no_nrt_stats else f" live_alloc_delta={row['live_alloc']-baseline['live_alloc']:+d} live_mi_delta={row['live_mi']-baseline['live_mi']:+d}"
        print(f'{i:>7}/{args.iterations} RSS={row["rss_bytes"]/MIB:.2f} MiB {metric}_delta={growth:+.3f} MiB{nrt}', flush=True)
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(baseline))
        writer.writeheader()
        writer.writerow(baseline)
        stream.flush()
        try:
            for i in range(1, args.iterations+1):
                key, fen = positions[(i-1) % len(positions)]
                sig = run(fen)
                completed = i
                total_nodes += sig['nodes'] + sig['qnodes']
                if sig != expected[key]:
                    mismatch = {'iteration': i, 'position': key, 'expected': expected[key], 'actual': sig}
                    break
                if i % args.sample_every == 0:
                    sample(i, writer, stream)
        except KeyboardInterrupt:
            interrupted = True
        if rows[-1]['iteration'] != completed or interrupted:
            sample(completed, writer, stream)
    last = rows[-1]
    growth = (last[metric]-baseline[metric])/MIB if last[metric] is not None else None
    peak = max((r[metric]-baseline[metric])/MIB for r in rows if r[metric] is not None)
    deltas = {} if args.no_nrt_stats else {k: last[k]-baseline[k] for k in ('alloc','free','mi_alloc','mi_free','live_alloc','live_mi')}
    warnings = []
    if growth is None or growth > args.max_growth_mib:
        warnings.append('Final process memory growth exceeds threshold or unavailable')
    if not args.no_nrt_stats and (deltas['live_alloc'] or deltas['live_mi']):
        warnings.append('Nonzero final NRT allocation balance delta; investigate')
    if mismatch:
        warnings.append('Deterministic result mismatch')
    if interrupted:
        warnings.append('Interrupted; incomplete run')
    report = {'metadata': metadata, 'signatures': expected, 'iterations_requested': args.iterations,
              'iterations_completed': completed, 'total_nodes': total_nodes, 'elapsed_s': last['elapsed_s'],
              'memory_metric': metric, 'growth_mib': growth, 'sampled_peak_growth_mib': peak,
              'nrt_deltas': deltas, 'baseline': baseline, 'final': last, 'mismatch': mismatch,
              'warnings': warnings, 'status': 'WARN' if warnings else 'OK'}
    json_path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('status','iterations_completed','total_nodes','growth_mib','sampled_peak_growth_mib','nrt_deltas','warnings')}, indent=2))
    print(f'CSV: {csv_path}\nJSON: {json_path}', flush=True)
    return 130 if interrupted else (1 if warnings else 0)


if __name__ == '__main__':
    raise SystemExit(main())
