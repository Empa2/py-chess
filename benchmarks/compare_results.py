"""Compare depth-7 benchmark CSVs for V10 and V10.1 (standard library only)."""
import csv
import statistics
import sys
from collections import defaultdict

def load(path):
    data = defaultdict(list)
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            data[row['position']].append(row)
    return data

def summarize(data):
    totals = {'time': 0.0, 'nodes': 0}
    for rows in data.values():
        totals['time'] += statistics.median(float(r['elapsed_s']) for r in rows)
        totals['nodes'] += int(rows[0]['total_nodes'])
    return totals

if len(sys.argv) != 3:
    sys.exit('Usage: py compare_results.py v10_see_d7.csv v10_1_see_cache_d7.csv')
a, b = [load(p) for p in sys.argv[1:]]
sa, sb = summarize(a), summarize(b)
for label, s in [('V10', sa), ('V10.1', sb)]:
    print(f"{label}: {s['nodes']:,} nodes, {s['time']:.3f} s")
print(f"Node change: {(sb['nodes']/sa['nodes'] - 1)*100:+.2f}%")
print(f"Time change: {(sb['time']/sa['time'] - 1)*100:+.2f}%")
changes = []
for p in sorted(set(a) & set(b)):
    old, new = a[p][0], b[p][0]
    if (old['bestmove'], old['score_cp'], old['total_nodes']) != (new['bestmove'], new['score_cp'], new['total_nodes']):
        changes.append((p, old['bestmove'], new['bestmove'], old['score_cp'], new['score_cp'], old['total_nodes'], new['total_nodes']))
print(f"Positions with differing move/score/node count: {len(changes)} of {len(set(a) & set(b))}")
for x in changes:
    print(*x)
