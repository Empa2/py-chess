"""Compare V7 NMP on/off on the five Chess Programming Wiki zugzwang EPDs.

Run: py -m benchmarks.check_zugzwang --depth 7
The bm entries are reference moves, not guarantees that a given depth will find them.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from engine.search import search

ROOT = Path(__file__).resolve().parents[1]
POSITIONS = [
    ("zugzwang.001", "8/8/p1p5/1p5p/1P5p/8/PPP2K1p/4R1rk w - - 0 1", "e1f1", "Rf1"),
    ("zugzwang.002", "1q1k4/2Rr4/8/2Q3K1/8/8/8/8 w - - 0 1", "g5h6", "Kh6"),
    ("zugzwang.003", "7k/5K2/5P1p/3p4/6P1/3p4/8/8 w - - 0 1", "g4g5", "g5"),
    ("zugzwang.004", "8/6B1/p5p1/Pp4kp/1P5r/5P1Q/4q1PK/8 w - - 0 32", "h3h4", "Qxh4"),
    ("zugzwang.005", "8/8/1p1r1k2/p1pPN1p1/P3KnP1/1P6/8/3R4 b - - 0 1", "f4d5", "Nxd5"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depth", type=int, default=7)
    ap.add_argument("--net", type=Path, default=None)
    ap.add_argument("--tt-mb", type=float, default=32)
    ap.add_argument("--csv", type=Path, default=ROOT / "benchmarks" / "results" / "zugzwang_v7.csv")
    args = ap.parse_args()

    rows = []
    print(f"Zugzwang NMP A/B | depth {args.depth}")
    for label, fen, expected, san in POSITIONS:
        pair = {}
        for enabled in (False, True):
            result = search(fen=fen, net_path=args.net, max_depth=args.depth,
                            tt_mb=args.tt_mb, verbose=False, use_delta=True,
                            use_nmp=enabled)
            row = dict(position=label, nmp=int(enabled), depth=result["depth"],
                       expected_san=san, expected_uci=expected,
                       bestmove=result["bestmove"], score_cp=result["score"],
                       matches_reference=int(result["bestmove"] == expected),
                       time_s=result["time"], total_nodes=result["nodes"] + result["qnodes"],
                       nmp_attempts=result["stats"].nmp_attempts,
                       nmp_cutoffs=result["stats"].nmp_cutoffs,
                       nmp_verifications=result["stats"].nmp_verifications,
                       nmp_verification_rejects=result["stats"].nmp_verification_rejects)
            rows.append(row)
            pair[enabled] = row
        off, on = pair[False], pair[True]
        print(f'{label}: expected {san:5s} ({expected}) | '
              f'OFF {off["bestmove"]:5s} {off["score_cp"]:+6d} | '
              f'ON {on["bestmove"]:5s} {on["score_cp"]:+6d} | '
              f'cutoffs={on["nmp_cutoffs"]}')
        if off["matches_reference"] and not on["matches_reference"]:
            print("   WARNING: NMP lost the reference move; inspect at higher depth!")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.csv}")


if __name__ == "__main__":
    main()
