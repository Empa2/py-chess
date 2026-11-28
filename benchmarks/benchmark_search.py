"""Reproducible fixed-depth benchmark for engine.search.search.

Run from project root:
    py -m benchmarks.benchmark_search --depth 7 --repeats 3
    py -m benchmarks.benchmark_search --positions benchmarks/positions.epd --depth 7

EPD: first four fields are interpreted as position; FEN: six fields.
No search algorithm is modified. A fresh TT is created by each search() call.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
from statistics import median
import sys

from engine.board import START_FEN, load_fen
from engine.search import search

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = [
    "position", "run", "depth", "bestmove", "score_cp", "nodes", "qnodes",
    "total_nodes", "elapsed_s", "nps", "eval_calls", "tt_probes", "tt_hits",
    "tt_cutoffs", "beta_cutoffs", "first_move_cutoffs", "legal_moves_searched",
]


def load_positions(path: Path | None) -> list[tuple[str, str]]:
    if path is None:
        return [("startpos", START_FEN)]
    positions = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"{path}:{line_number}: expected >=4 EPD/FEN fields")
        # EPD consists of four position fields; FEN adds halfmove and fullmove.
        # EPD operation text after the four fields is deliberately ignored.
        fen = " ".join(fields[:4]) + " 0 1"
        if len(fields) >= 6 and fields[4].isdigit() and fields[5].isdigit():
            fen = " ".join(fields[:6])
        load_fen(fen)  # Validate using the actual engine parser.
        positions.append((f"line_{line_number}", fen))
    if not positions:
        raise ValueError(f"No positions in {path}")
    return positions


def run_benchmark(positions, depth: int, repeats: int, net: Path | None,
                  tt_mb: float) -> list[dict]:
    net_path = str(net) if net is not None else None
    print("Warming up Numba (excluded from results)...", flush=True)
    search(fen=START_FEN, net_path=net_path, max_depth=1, tt_mb=1, verbose=False)
    rows = []
    for name, fen in positions:
        results = []
        for run_number in range(1, repeats + 1):
            result = search(fen=fen, net_path=net_path, max_depth=depth,
                            tt_mb=tt_mb, verbose=False)
            st = result["stats"]
            row = {
                "position": name, "run": run_number,
                "depth": result["depth"], "bestmove": result["bestmove"],
                "score_cp": result["score"], "nodes": st.nodes,
                "qnodes": st.qnodes, "total_nodes": st.total_nodes,
                "elapsed_s": result["time"], "nps": st.nps,
                "eval_calls": st.eval_calls, "tt_probes": st.tt_probes,
                "tt_hits": st.tt_hits, "tt_cutoffs": st.tt_cutoffs,
                "beta_cutoffs": st.beta_cutoffs,
                "first_move_cutoffs": st.first_move_cutoffs,
                "legal_moves_searched": st.legal_moves_searched,
            }
            rows.append(row)
            results.append(row)
            print(f"{name:<15} run={run_number} depth={row['depth']} "
                  f"best={row['bestmove']} score={row['score_cp']:+d} "
                  f"nodes={row['total_nodes']:,} time={row['elapsed_s']:.3f}s "
                  f"nps={row['nps']:,}", flush=True)
        moves_scores = {(r["bestmove"], r["score_cp"], r["total_nodes"]) for r in results}
        if len(moves_scores) != 1:
            print(f"WARNING: {name} changed result or node count between runs", file=sys.stderr)
        print(f"  median time: {median(r['elapsed_s'] for r in results):.3f}s; "
              f"median NPS: {median(r['nps'] for r in results):,.0f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--positions", type=Path, default=None, help="FEN/EPD file, one position per line")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--net", type=Path, default=None)
    ap.add_argument("--tt-mb", type=float, default=32)
    ap.add_argument("--csv", type=Path, default=ROOT / "benchmarks" / "results.csv")
    args = ap.parse_args()
    if args.depth < 1 or args.repeats < 1 or args.tt_mb <= 0:
        ap.error("depth, repeats and tt-mb must be positive")
    positions = load_positions(args.positions)
    print(f"Positions: {len(positions)} | Depth: {args.depth} | Repeats: {args.repeats}")
    rows = run_benchmark(positions, args.depth, args.repeats, args.net, args.tt_mb)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {args.csv}")


if __name__ == "__main__":
    main()
