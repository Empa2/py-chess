"""Compare fixed-depth benchmark CSVs (standard library only).

Run from project root:
    py -m benchmarks.compare_results baseline.csv candidate.csv
    py -m benchmarks.compare_results baseline.csv candidate.csv --baseline-name A --candidate-name B
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import median
from collections import defaultdict


REQUIRED = {"position", "bestmove", "score_cp", "total_nodes", "elapsed_s"}
TIMING_COLUMNS = {"elapsed_s", "nps", "elapsed", "run"}


def load(path):
    data = defaultdict(list)
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        if missing := REQUIRED - columns:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            if not row['position'] or None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path}: malformed row {reader.line_num}")
            elapsed = float(row['elapsed_s'])
            if not math.isfinite(elapsed) or elapsed < 0 or int(row['total_nodes']) < 0:
                raise ValueError(f"{path}: invalid timing or node count at row {reader.line_num}")
            int(row['score_cp'])
            data[row['position']].append(row)
    if not data:
        raise ValueError(f"{path}: no benchmark rows")
    return data, columns


def summarize(data):
    elapsed = sum(median(float(r['elapsed_s']) for r in rows) for rows in data.values())
    nodes = sum(int(rows[0]['total_nodes']) for rows in data.values())
    return {"time": elapsed, "nodes": nodes, "nps": nodes / elapsed if elapsed else 0}


def percent(old, new):
    return f"{(new / old - 1) * 100:+.2f}%" if old else "n/a"


def compare(a, b, columns_a, columns_b, baseline_name, candidate_name):
    if set(a) != set(b):
        raise ValueError(
            f"Position sets differ: baseline only={sorted(set(a) - set(b))}; "
            f"candidate only={sorted(set(b) - set(a))}"
        )
    common = sorted((columns_a & columns_b) - TIMING_COLUMNS)
    for name, data in ((baseline_name, a), (candidate_name, b)):
        unstable = [p for p, rows in data.items()
                    if any(any(r[k] != rows[0][k] for k in common) for r in rows[1:])]
        if unstable:
            print(f"WARNING: {name}: non-identical deterministic fields across repeats: {', '.join(sorted(unstable))}")
        counts = sorted({len(rows) for rows in data.values()})
        print(f"{name}: {len(data)} positions; repeats per position: {counts}")
    if 'depth' in common:
        depths = [p for p in a if a[p][0]['depth'] != b[p][0]['depth']]
        if depths:
            print(f"WARNING: achieved depth differs for {len(depths)} positions: {', '.join(sorted(depths))}")
    print("Note: matching position IDs do not prove identical FENs or search settings.")
    sa, sb = summarize(a), summarize(b)
    print("\nSUMMARY (sum of per-position median times)")
    for label, s in ((baseline_name, sa), (candidate_name, sb)):
        print(f"{label}: {s['nodes']:,} nodes, {s['time']:.6f} s, {s['nps']:,.0f} NPS")
    print(f"Node change: {percent(sa['nodes'], sb['nodes'])}")
    print(f"Time change: {percent(sa['time'], sb['time'])}")
    print(f"NPS change:  {percent(sa['nps'], sb['nps'])}")
    print(f"Speedup:     {sa['time'] / sb['time']:.4f}x" if sb['time'] else "Speedup: n/a")
    print("Negative time/node change means a reduction.")

    changes = []
    field_changes = defaultdict(int)
    move_count = score_count = node_count = faster = 0
    max_eval_diff = 0
    for p in sorted(a):
        old, new = a[p][0], b[p][0]
        move = old['bestmove'] != new['bestmove']
        score = int(old['score_cp']) != int(new['score_cp'])
        nodes = int(old['total_nodes']) != int(new['total_nodes'])
        move_count += move
        score_count += score
        node_count += nodes
        max_eval_diff = max(max_eval_diff, abs(int(new['score_cp']) - int(old['score_cp'])))
        faster += median(float(r['elapsed_s']) for r in b[p]) < median(float(r['elapsed_s']) for r in a[p])
        if move or score or nodes:
            changes.append((p, old, new))
        for k in common:
            if old[k] != new[k]:
                field_changes[k] += 1
    n = len(a)
    print(f"\nIdentical best moves: {n - move_count}/{n}")
    print(f"Identical scores: {n - score_count}/{n}")
    print(f"Identical node counts: {n - node_count}/{n}")
    print(f"Max absolute raw score difference: {max_eval_diff} (includes mate scores)")
    print(f"Candidate faster: {faster}/{n}")
    print(f"Positions with differing move/score/node count: {len(changes)} of {n}")
    for p, old, new in changes:
        print(f"  {p}: move {old['bestmove']} -> {new['bestmove']}, "
              f"score {old['score_cp']} -> {new['score_cp']}, "
              f"nodes {old['total_nodes']} -> {new['total_nodes']}")
    print(f"\nCommon deterministic fields compared (first run per position): {len(common)}")
    if field_changes:
        for k, count in sorted(field_changes.items()):
            print(f"  {k}: differs in {count}/{n} positions")
    else:
        print("All common deterministic fields identical (exact CSV text comparison).")
    for label, missing in ((baseline_name, columns_b - columns_a),
                           (candidate_name, columns_a - columns_b)):
        if missing:
            print(f"Fields unavailable in {label}: {', '.join(sorted(missing))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('baseline', type=Path)
    ap.add_argument('candidate', type=Path)
    ap.add_argument('--baseline-name')
    ap.add_argument('--candidate-name')
    args = ap.parse_args()
    try:
        a, ca = load(args.baseline)
        b, cb = load(args.candidate)
        compare(a, b, ca, cb, args.baseline_name or args.baseline.stem,
                args.candidate_name or args.candidate.stem)
    except (OSError, ValueError, KeyError) as exc:
        ap.error(str(exc))


if __name__ == '__main__':
    main()
