
"""Reproducible fixed-depth benchmark for engine.search.search.

Run from project root:
    py -m benchmarks.benchmark_search --depth 7 --repeats 3
    py -m benchmarks.benchmark_search \
        --positions tests/data/search/positions.epd --depth 7

A fresh TT is created by each search() call.
All SearchStats dataclass counters are exported automatically.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, fields
from pathlib import Path
from statistics import median
import sys
import re
import os

# Parse the process-wide JIT option before any engine imports.
if __name__ == "__main__":
    _jit_args = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    _jit_args.add_argument("--nrt", choices=("on", "off"))
    _jit_options, _ = _jit_args.parse_known_args()
    if _jit_options.nrt is not None:
        os.environ["CHESS_NRT"] = "1" if _jit_options.nrt == "on" else "0"

from engine.config import NRT_MODE, CACHE_DIR

from engine.board import START_FEN, load_fen
from engine.search import search, SEE_PRUNING_MARGIN, RFP_MARGIN, RFP_MAX_DEPTH, FUTILITY_MARGIN, FUTILITY_MAX_DEPTH
from engine.search_stats import SearchStats


ROOT = Path(__file__).resolve().parents[1]

BASE_COLUMNS = [
    "position",
    "run",
    "depth",
    "bestmove",
    "score_cp",
    "nodes",
    "qnodes",
    "total_nodes",
    "elapsed_s",
    "nps",
]

# Automatically include all SearchStats dataclass fields.
# Avoid duplicates and the internal elapsed field.
STAT_COLUMNS = [
    field.name
    for field in fields(SearchStats)
    if field.name not in BASE_COLUMNS
    and field.name != "elapsed"
]

# Derived statistics. Stored as ratios between 0 and 1.
RATE_COLUMNS = [
    "tt_hit_rate",
    "first_move_cutoff_rate",
    "qnode_ratio",
    "pvs_research_rate",
    "lmr_research_rate",
    "lmr_reject_rate",
]

COLUMNS = BASE_COLUMNS + STAT_COLUMNS + RATE_COLUMNS


def load_positions(path: Path | None) -> list[tuple[str, str]]:
    if path is None:
        return [("startpos", START_FEN)]

    positions = []

    for line_number, raw in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        line = raw.strip()

        if not line or line.startswith("#"):
            continue

        tokens = line.split()

        if len(tokens) < 4:
            raise ValueError(
                f"{path}:{line_number}: expected >=4 EPD/FEN fields"
            )

        # EPD uses four position fields.
        # FEN adds halfmove and fullmove counters.
        fen = " ".join(tokens[:4]) + " 0 1"

        if (
            len(tokens) >= 6
            and tokens[4].isdigit()
            and tokens[5].isdigit()
        ):
            fen = " ".join(tokens[:6])

        load_fen(fen)

        positions.append((f"line_{line_number}", fen))

    if not positions:
        raise ValueError(f"No positions in {path}")

    return positions


def make_row(name, run_number, result):
    """Convert one search result to a complete CSV row."""
    st = result["stats"]

    row = {
        "position": name,
        "run": run_number,
        "depth": result["depth"],
        "bestmove": result["bestmove"],
        "score_cp": result["score"],
        "nodes": st.nodes,
        "qnodes": st.qnodes,
        "total_nodes": st.total_nodes,
        "elapsed_s": result["time"],
        "nps": st.nps,
    }

    # Export all existing and future dataclass counters.
    for key, value in asdict(st).items():
        if key not in row and key != "elapsed":
            row[key] = value

    # Derived ratios.
    row["tt_hit_rate"] = st.tt_hit_rate
    row["first_move_cutoff_rate"] = st.first_move_cutoff_rate

    total = st.total_nodes

    row["qnode_ratio"] = (
        st.qnodes / total if total else 0.0
    )

    null_searches = getattr(
        st, "pvs_null_window_searches", 0
    )
    researches = getattr(st, "pvs_researches", 0)

    row["pvs_research_rate"] = (
        researches / null_searches
        if null_searches else 0.0
    )

    row["lmr_research_rate"] = st.lmr_research_rate
    row["lmr_reject_rate"] = st.lmr_reject_rate

    return row


def run_benchmark(
    positions,
    depth: int,
    repeats: int,
    net: Path | None,
    tt_mb: float,
    use_delta: bool = True,
    use_nmp: bool = True,
    use_lmr: bool = True,
    dynamic_lmr: bool = True,
    use_see_pruning: bool = True,
    see_margin: int = SEE_PRUNING_MARGIN,
    use_futility: bool = True,
    futility_margin: int = FUTILITY_MARGIN,
    futility_max_depth: int = FUTILITY_MAX_DEPTH,
    use_rfp: bool = True,
    rfp_margin: int = RFP_MARGIN,
    rfp_max_depth: int = RFP_MAX_DEPTH,
) -> list[dict]:

    net_path = str(net) if net is not None else None

    print(
        "Warming up Numba (excluded from results)...",
        flush=True,
    )

    search(
        fen=START_FEN,
        net_path=net_path,
        max_depth=1,
        tt_mb=1,
        verbose=False,
        use_delta=use_delta,
        use_see_pruning=use_see_pruning,
        see_margin=see_margin,
        use_futility=use_futility, futility_margin=futility_margin, futility_max_depth=futility_max_depth,
        use_rfp=use_rfp, rfp_margin=rfp_margin, rfp_max_depth=rfp_max_depth,
        use_nmp=use_nmp,
        use_lmr=use_lmr,
        dynamic_lmr=dynamic_lmr,
    )

    rows = []

    for name, fen in positions:
        results = []

        for run_number in range(1, repeats + 1):

            result = search(
                fen=fen,
                net_path=net_path,
                max_depth=depth,
                tt_mb=tt_mb,
                verbose=False,
                use_delta=use_delta,
                use_see_pruning=use_see_pruning,
                see_margin=see_margin,
                use_futility=use_futility, futility_margin=futility_margin, futility_max_depth=futility_max_depth,
                use_rfp=use_rfp, rfp_margin=rfp_margin, rfp_max_depth=rfp_max_depth,
                use_nmp=use_nmp,
                use_lmr=use_lmr,
                dynamic_lmr=dynamic_lmr,
            )

            row = make_row(name, run_number, result)

            rows.append(row)
            results.append(row)

            print(
                f"{name:<15} "
                f"run={run_number} "
                f"depth={row['depth']} "
                f"best={row['bestmove']} "
                f"score={row['score_cp']:+d} "
                f"nodes={row['total_nodes']:,} "
                f"time={row['elapsed_s']:.3f}s "
                f"nps={row['nps']:,}",
                flush=True,
            )

        moves_scores = {
            (r["bestmove"], r["score_cp"], r["total_nodes"])
            for r in results
        }

        if len(moves_scores) != 1:
            print(
                f"WARNING: {name} changed result or "
                "node count between runs",
                file=sys.stderr,
            )

        print(
            f"  median time: "
            f"{median(r['elapsed_s'] for r in results):.3f}s; "
            f"median NPS: "
            f"{median(r['nps'] for r in results):,.0f}"
        )

    return rows


def print_summary(rows, name=None):
    """Print an aggregate summary using one run per position."""

    positions = sorted(set(r["position"] for r in rows))

    # Median time and one representative counter set per position.
    total_nodes = 0
    total_qnodes = 0
    total_time = 0.0

    counters = [
        "eval_calls",
        "tt_probes",
        "tt_hits",
        "tt_cutoffs",
        "beta_cutoffs",
        "first_move_cutoffs",
        "pvs_null_window_searches",
        "pvs_researches",
        "aspiration_fail_low",
        "aspiration_fail_high",
        "aspiration_researches",
        "aspiration_root_searches",
        "q_delta_eligible",
        "q_delta_margin_fail",
        "q_delta_check_exempt",
        "q_delta_pruned",
        "q_see_eligible",
        "q_see_below",
        "q_see_check_exempt",
        "q_see_endgame_exempt",
        "q_see_pruned",
        "fp_attempts",
        "fp_eligible",
        "fp_check_exempt",
        "fp_pruned",
        "rfp_attempts",
        "rfp_cutoffs",
        "rfp_skipped_material",
        "rfp_stalemates",
        "nmp_attempts",
        "nmp_skipped_material",
        "nmp_skipped_static",
        "nmp_fail_high",
        "nmp_verifications",
        "nmp_verification_rejects",
        "nmp_cutoffs",
        "lmr_eligible",
        "lmr_reductions",
        "lmr_fail_low",
        "lmr_researches",
        "lmr_research_fail_high",
        "lmr_research_rejects",
        "lmr_skipped_check",
        "lmr_skipped_tactical",
        "lmr_skipped_priority",
        "lmr_reduction_1",
        "lmr_reduction_2",
    ]

    totals = {key: 0 for key in counters}

    for position in positions:
        runs = [r for r in rows if r["position"] == position]

        # Counters are deterministic across repeated searches.
        representative = runs[0]

        total_nodes += representative["total_nodes"]
        total_qnodes += representative["qnodes"]

        total_time += median(
            r["elapsed_s"] for r in runs
        )

        for key in counters:
            totals[key] += representative.get(key, 0)

    overall_nps = (
        int(total_nodes / total_time)
        if total_time else 0
    )

    print("\n" + "=" * 55)
    print("SEARCH BENCHMARK SUMMARY" + (f" - {name}" if name else ""))
    print("=" * 55)

    print(f"Positions:             {len(positions)}")
    print(f"Total nodes:           {total_nodes:,}")
    print(f"Quiescence nodes:      {total_qnodes:,}")
    print(f"Qnode ratio:           {total_qnodes / total_nodes:.2%}")
    print(f"Total median time:     {total_time:.3f}s")
    print(f"Weighted NPS:          {overall_nps:,}")

    print("\nSearch statistics:")
    print(f"NNUE evaluations:      {totals['eval_calls']:,}")
    print(f"TT probes:             {totals['tt_probes']:,}")
    print(f"TT hits:               {totals['tt_hits']:,}")
    print(f"TT cutoffs:            {totals['tt_cutoffs']:,}")
    print(f"Beta cutoffs:          {totals['beta_cutoffs']:,}")
    print(f"First-move cutoffs:    {totals['first_move_cutoffs']:,}")

    tt_rate = (
        totals["tt_hits"] / totals["tt_probes"]
        if totals["tt_probes"] else 0
    )

    first_rate = (
        totals["first_move_cutoffs"] / totals["beta_cutoffs"]
        if totals["beta_cutoffs"] else 0
    )

    print(f"TT hit rate:           {tt_rate:.2%}")
    print(f"First-move rate:       {first_rate:.2%}")

    print("\nPVS statistics:")
    print(
        f"Null-window searches:  "
        f"{totals['pvs_null_window_searches']:,}"
    )
    print(
        f"PVS re-searches:       "
        f"{totals['pvs_researches']:,}"
    )

    print("\nAspiration statistics:")
    print(
        f"Fail-low:              "
        f"{totals['aspiration_fail_low']:,}"
    )
    print(
        f"Fail-high:             "
        f"{totals['aspiration_fail_high']:,}"
    )
    print(
        f"Re-searches:           "
        f"{totals['aspiration_researches']:,}"
    )
    print(
        f"Root searches:         "
        f"{totals['aspiration_root_searches']:,}"
    )

    print("\nDelta-pruning statistics:")
    print(f"Eligible legal captures: {totals['q_delta_eligible']:,}")
    print(f"Below delta bound:       {totals['q_delta_margin_fail']:,}")
    print(f"Checking captures kept:  {totals['q_delta_check_exempt']:,}")
    print(f"Captures pruned:         {totals['q_delta_pruned']:,}")
    print("\nSEE-pruning statistics:")
    print(f"Eligible legal captures: {totals['q_see_eligible']:,}")
    print(f"Below SEE threshold: {totals['q_see_below']:,}")
    print(f"Checking captures kept: {totals['q_see_check_exempt']:,}")
    print(f"Endgame captures kept: {totals['q_see_endgame_exempt']:,}")
    print(f"SEE captures pruned: {totals['q_see_pruned']:,}")
    print("\nReverse futility pruning statistics:")
    print(f"rfp_attempts: {totals['rfp_attempts']:,}")
    print(f"rfp_cutoffs: {totals['rfp_cutoffs']:,}")
    print(f"rfp_skipped_material: {totals['rfp_skipped_material']:,}")
    print(f"rfp_stalemates: {totals['rfp_stalemates']:,}")
    print("\nFutility pruning statistics:")
    print(f"fp_attempts: {totals['fp_attempts']:,}")
    print(f"fp_eligible: {totals['fp_eligible']:,}")
    print(f"fp_check_exempt: {totals['fp_check_exempt']:,}")
    print(f"fp_pruned: {totals['fp_pruned']:,}")

    print("\nNull-move pruning statistics:")
    print(f"NMP attempts:           {totals['nmp_attempts']:,}")
    print(f"Skipped (low material): {totals['nmp_skipped_material']:,}")
    print(f"Skipped (static eval):  {totals['nmp_skipped_static']:,}")
    print(f"Null fail-highs:        {totals['nmp_fail_high']:,}")
    print(f"Verifications:          {totals['nmp_verifications']:,}")
    print(f"Verification rejected:  {totals['nmp_verification_rejects']:,}")
    print(f"NMP cutoffs:            {totals['nmp_cutoffs']:,}")
    print("\nLate-move reductions statistics:")
    for key, label in [
        ("lmr_eligible", "Eligible late moves"),
        ("lmr_reductions", "LMR reductions"),
        ("lmr_fail_low", "Reduced fail-lows"),
        ("lmr_researches", "Full-depth re-searches"),
        ("lmr_research_fail_high", "Re-search beta cutoffs"),
        ("lmr_research_rejects", "Re-search rejects"),
        ("lmr_skipped_check", "Skipped (check)"),
        ("lmr_skipped_tactical", "Skipped (tactical)"),
        ("lmr_skipped_priority", "Skipped (TT/killer)"),
        ("lmr_reduction_1", "1-ply reductions"),
        ("lmr_reduction_2", "2-ply reductions"),
    ]:
        print(f"{label:<26}{totals[key]:,}")
    reductions = totals["lmr_reductions"]
    researches = totals["lmr_researches"]
    print(f"LMR re-search rate:       {researches / reductions:.2%}" if reductions else "LMR re-search rate:       n/a")
    print(f"LMR rejection rate:       {totals['lmr_research_rejects'] / researches:.2%}" if researches else "LMR rejection rate:       n/a")
    print("=" * 55)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--nrt", choices=("on", "off"), default=NRT_MODE,
                    help="Experimental NRT mode; selected before engine import")

    ap.add_argument(
        "--positions",
        type=Path,
        default=None,
        help="FEN/EPD file, one position per line",
    )
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--net", type=Path, default=None)
    ap.add_argument("--tt-mb", type=float, default=32)
    ap.add_argument("--no-delta", action="store_true", help="Disable delta pruning")
    ap.add_argument("--see-margin", type=int, default=SEE_PRUNING_MARGIN, help="SEE pruning threshold in cp")
    ap.add_argument("--no-see-pruning", action="store_true", help="Disable quiescence SEE pruning")
    ap.add_argument("--no-futility", action="store_true")
    ap.add_argument("--futility-margin", type=int, default=FUTILITY_MARGIN)
    ap.add_argument("--futility-max-depth", type=int, default=FUTILITY_MAX_DEPTH)
    ap.add_argument("--no-rfp", action="store_true")
    ap.add_argument("--rfp-margin", type=int, default=RFP_MARGIN)
    ap.add_argument("--rfp-max-depth", type=int, default=RFP_MAX_DEPTH)
    ap.add_argument("--no-nmp", action="store_true", help="Disable null move pruning")
    ap.add_argument("--no-lmr", action="store_true", help="Disable late move reductions")
    ap.add_argument("--static-lmr", action="store_true", help="Use fixed 1-ply LMR instead of dynamic LMR")

    ap.add_argument("--name", help="Display name and default CSV filename stem")
    ap.add_argument(
        "--csv", type=Path, default=None,
        help="Explicit output path (overrides filename generated from --name)",
    )

    args = ap.parse_args()
    if args.nrt != NRT_MODE:
        ap.error("NRT mode was already initialized; launch a new process")
    print(f"NRT mode: {NRT_MODE}; cache: {CACHE_DIR}")

    if args.name is not None and not args.name.strip():
        ap.error("--name must not be empty")
    if args.csv is None:
        if args.name is None:
            args.csv = ROOT / "benchmarks" / "results.csv"
        else:
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", args.name).strip("._-")
            if not stem:
                ap.error("--name needs a usable filename, or specify --csv")
            args.csv = ROOT / "benchmarks" / "results" / f"{stem}_d{args.depth}.csv"
    name = args.name or args.csv.stem

    if args.depth < 1 or args.repeats < 1 or args.tt_mb <= 0:
        ap.error("depth, repeats and tt-mb must be positive")

    if not -100000 <= args.see_margin <= 0:
        ap.error("see-margin must be between -100000 and 0")
    print(f"SEE pruning: {'off' if args.no_see_pruning else str(args.see_margin) + ' cp'}")
    if not 0 <= args.rfp_margin <= 10000 or not 1 <= args.rfp_max_depth <= 6:
        ap.error("rfp-margin must be in [0,10000], rfp-max-depth in [1,6]")
    if not 0 <= args.futility_margin <= 10000 or not 1 <= args.futility_max_depth <= 3:
        ap.error("futility-margin must be in [0,10000], futility-max-depth in [1,3]")
    print(f"Futility: {'off' if args.no_futility else args.futility_margin}, max depth {args.futility_max_depth}")
    print(f"RFP: {'off' if args.no_rfp else str(args.rfp_margin) + ' cp/ply'}, max depth {args.rfp_max_depth}")
    positions = load_positions(args.positions)
    print(f"Benchmark: {name}")
    print(f"LMR: {'off' if args.no_lmr else 'static' if args.static_lmr else 'dynamic'}")
    print(f"Output: {args.csv}")
    if args.csv.exists():
        print(f"WARNING: overwriting existing CSV: {args.csv}", file=sys.stderr)

    print(
        f"Positions: {len(positions)} | "
        f"Depth: {args.depth} | "
        f"Repeats: {args.repeats}"
    )

    rows = run_benchmark(
        positions,
        args.depth,
        args.repeats,
        args.net,
        args.tt_mb,
        use_delta=not args.no_delta,
        use_see_pruning=not args.no_see_pruning,
        see_margin=args.see_margin,
        use_futility=not args.no_futility, futility_margin=args.futility_margin, futility_max_depth=args.futility_max_depth,
        use_rfp=not args.no_rfp, rfp_margin=args.rfp_margin, rfp_max_depth=args.rfp_max_depth,
        use_nmp=not args.no_nmp,
        use_lmr=not args.no_lmr,
        dynamic_lmr=not args.static_lmr,
    )

    args.csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.csv.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=COLUMNS,
        )
        writer.writeheader()
        writer.writerows(rows)

    print_summary(rows, name)
    print(f"\nSaved: {args.csv}")


if __name__ == "__main__":
    main()
