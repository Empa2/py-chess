# Changelog

This document records engine generations, important experiments and maintenance changes. Version numbers refer to development generations or Git tags where available. Experimental variants are not necessarily separate releases. Historical results are retained for context and are not proof of Elo improvements.

## V16.0.0 — Iterative search and persistent JIT caching

### Added
- Iterative quiescence and negamax using explicit continuation stacks, including separate frame and board-ply tracking for null-move verification.
- Persistent Numba caching for the iterative search kernels and root entry point; cache reuse verified across separate processes.
- Regression tests comparing recursive and iterative search; recursive reference functions retained for testing.
- `benchmarks/inspect_codegen.py` for inspecting Numba types, LLVM IR and assembly.

### Changed
- Compressed negamax continuation storage to int32 fields with separate uint64 keys; reused stack storage across iterative deepening.
- Streamlined state transitions and selected inlining for the quiescence entry, NNUE accumulator wrapper, repetition count and TT probe.
- Replaced NNUE accumulator array views in the stack-update path with direct ply indexing.
- Updated UCI engine name to `PyChess NNUE v16.0.0`.
- Preserved existing search heuristics and NNUE weights; no intended search-tree changes.

### Validation and performance

40 fixed positions; static LMR at depths 7–10, dynamic LMR at depths 8–10. All comparisons reported identical best moves, raw scores, per-position node counts and 66 common deterministic fields. Position and NNUE files were checked with SHA-256 in the final worktree comparison.

| LMR | Depth | Nodes per engine | Recursive NPS | Iterative NPS | NPS change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static | 7 | 4,678,174 | 1,085,020 | 1,170,080 | +7.84% |
| Static | 8 | 12,628,329 | 772,009 | 1,173,810 | +52.05%* |
| Static | 9 | 28,694,184 | 1,109,977 | 1,194,084 | +7.58% |
| Static | 10 | 69,438,240 | 1,134,858 | 1,204,938 | +6.18% |
| Dynamic | 8 | 10,408,497 | 1,111,176 | 1,187,577 | +6.88% |
| Dynamic | 9 | 23,270,614 | 1,138,061 | 1,205,463 | +5.92% |
| Dynamic | 10 | 51,632,056 | 1,128,150 | 1,202,484 | +6.59% |

*Static depth 8 had an anomalously slow recursive measurement; excluded from representative performance claims. Depth 7 uses separate historical runs; depths 8–10 use three repetitions per position.*

The final ABBA benchmark (depth 8, dynamic LMR, ten repetitions per position) measured recursive times of 9.278478 and 9.252917 s versus iterative times of 8.850512 and 8.854777 s: **+4.67% NPS, -4.46% search time**. Both pairs matched all 66 common deterministic fields; the candidate was faster on all 40 positions in each comparison.

- Dynamic LMR exercised 136,284, 376,620 and 875,736 two-ply reductions at depths 8, 9 and 10 respectively, including all three repetitions.
- Empty-cache versus populated-cache process execution (`py -m engine.search --depth 3`): 45.22 s versus 1.48 s (30.56x); not a direct V15/V16 startup comparison.
- Final fresh versus cached root benchmark differed by 0.24% NPS; earlier runs varied more.
- Candidate test suite: 1,279 passed, one skipped, zero failures. Manual UCI depth, movetime, infinite-search and stop checks passed.
- No V16 Elo improvement has been established.

### Experiment history

Development took place on `experiment/search-jit-cache`. Initial iterative quiescence was slower than recursive search. Iterative negamax and subsequent stack/control-flow optimizations recovered throughput. Selective continuation storage, redundant-field removal, push/pop refactoring, hashed-unmake inlining and NNUE evaluator array-view removal were tested and reverted when they did not improve measured performance. The retained final search experiment is tagged `exp-niter-v8` (commit `19cd004`). The V16 release tag is to be created after final integration.

## V15.0.1 — Project maintenance

### Added
- Pinned runtime requirements (NumPy 2.5.2, Numba 0.68.1, llvmlite 0.50.0) and development requirements (pytest 9.1.1).
- Python 3.14.7 version marker and pytest/Ruff configuration in `pyproject.toml`.
- Named benchmarks via `--name`, automatic CSV output paths and overwrite warnings.
- Generalized benchmark comparisons with optional baseline/candidate names, NPS, speedup, deterministic statistics and consistency checks.
- README, changelog and development roadmap documentation.
- Windows GitHub Actions workflow for dependency checks and regression tests.

### Changed
- Portable Windows launcher with optional local virtual environment support and Python 3.14 fallback.
- Benchmark CLI reports the selected configuration; existing search defaults and CSV format are preserved.

No search algorithm or NNUE changes are intended during this maintenance phase. The updated benchmark tools were reported to work locally. A new maintenance release tag is not assumed to exist yet.

## V15 — Forward futility pruning

- V15.1: conservative shallow forward futility pruning with tactical safeguards, configurable margin/depth and instrumentation. Default margin 150 cp, maximum depth 1.
- V15.2a: packed FP parameters to reduce recursive search arguments.
- V15.2b: experimented with reusing RFP material checks in FP; no demonstrated speed gain, subsequently reverted.
- V15.2c: simplified the negamax hot loop by reusing move properties and LMR eligibility, consolidating quiet cutoff logic and reusing check status. No measurable speed gain was established; retained as a refactor.
- Restored common engine utilities and supported Numba caches, recovered regression tests, relocated the UCI entry point to the root, corrected the NNUE test path and added opening positions for match testing.
- Ignored generated match results under `games/`.

### V15.2a vs V15.2c regression

40 positions, depth 7, five repetitions per position, static LMR. The latest CSV comparisons showed identical deterministic search results for both FP configurations.

| Configuration | Nodes (both) | V15.2a time (s) | V15.2c time (s) |
| --- | ---: | ---: | ---: |
| FP ON | 4,678,174 | 4.311788 | 4.298507 |
| FP OFF | 5,183,284 | 4.399487 | 4.400079 |

### V15.2c — FP ON vs OFF

| Depth | Nodes OFF | Nodes ON | Time OFF (s) | Time ON (s) | Node reduction | Time reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 5,183,284 | 4,678,174 | 4.400079 | 4.298507 | 9.74% | 2.31% |
| 8 | 14,190,426 | 12,628,329 | 11.749895 | 11.236771 | 11.01% | 4.37% |
| 9 | 31,480,192 | 28,694,184 | 26.399297 | 26.048891 | 8.85% | 1.33% |

Five repetitions at depth 7 and three at depths 8/9. Time is the sum of per-position medians. The selective heuristic consistently reduced node counts but yielded smaller timing improvements. At depths 8 and 9, FP ON/OFF selected the same best move in 38/40 and 39/40 positions respectively.

### Preliminary playing-strength test

V14 vs V15, 100 games; paired sequential openings, `tc=10+0.01`, `tscale=10`, concurrency 2, restart off.

| Engine | Wins | Losses | Draws | Score |
| --- | ---: | ---: | ---: | ---: |
| V14 | 32 | 26 | 42 | 53% |
| V15 | 26 | 32 | 42 | 47% |

V15 relative Elo estimate: -20.9 +/- 52.2; LOS 21.5% (complement of Cute Chess's reported V14 LOS). All decisive games ended in checkmate; 41 draws were by repetition and one by insufficient mating material. No crash or timeout losses were reported. This is an inconclusive strength test, not evidence of equivalence or a proven gain. The historical V14 worktree required compatibility attention; exact final patch state was not recorded. The match compares generations, not an isolated FP toggle.

## V14 — Reverse futility pruning

- Added configurable RFP with conservative material, mate-window and stalemate guards.
- Default margin 120 cp per ply, maximum depth 3.
- Reference depth-7 result: 5,183,284 nodes, 4.579 s in a later historical run.

## V13 — Quiescence SEE pruning

- Added selective SEE pruning for ordinary tactical captures with safeguards for checks, special moves, low material and mate windows.
- Tested multiple SEE margins; selected -100 cp as a conservative default.
- Reused check and material information in the qsearch pruning path.
- Reference: 6,638,859 nodes, approximately 6.081–6.171 s across recorded runs.

## V12 — Quiescence SEE ordering

- Added SEE-based tactical move ordering without discarding negative exchanges.
- Introduced compact tactical generation and skipped unnecessary SEE ordering for singleton lists.
- Reference: 7,057,417 nodes, 6.216 s.

## V11 — Specialized tactical move generation

- Generated only captures, en passant and promotions in non-check quiescence; retained full move generation for evasions.
- Preserved the historical ordering behavior and legality fallback for stalemate.
- Reference: 7,103,727 nodes, 6.212 s.

## V10 — Static exchange evaluation and search optimizations

- Added SEE ordering in main search and per-node SEE score reuse.
- Eliminated unnecessary gain-array zero initialization; added TT move fast path and avoided redundant Zobrist work in legality probes.
- Reused piece information and quiescence checks; introduced a specialized legal-move existence probe and pawn bitboard optimizations across the V10.x experiments.
- Historical V10 to V10.9 runs retained 7,103,727 nodes while measured time fell from 9.057 to 7.018 s. Individual subversion timings are not necessarily represented by the V10 Git tag.
- Persistent caching of recursive search remained unreliable in experiments.

## V9 — History bonus and malus

- Introduced signed history scores, with penalties for previously searched quiet moves that did not cause a cutoff.
- Restored static LMR as the baseline after dynamic LMR experiments.
- Reference: 7,589,735 nodes, 8.862 s.
- V9 scored 52% against V8 over 100 games; inconclusive.

## V8 — Late move reductions

- Added conservative one-ply LMR, with full-depth re-search for moves that improve alpha.
- Added LMR statistics and experimental dynamic reductions.
- Static reference: 7,548,059 nodes, 8.804 s.
- Dynamic variants reduced fixed-depth work but did not demonstrate improved playing strength in the small match tests.

## V7 — Null move pruning

- Added NMP with verification search and zugzwang safeguards.
- V7.2 strengthened endgame material guards.
- Reference: 23,758,322 nodes, 25.015 s (V7); 23,827,369 nodes, 25.193 s (V7.2).

## V6 — Delta pruning

- Added conservative quiescence delta pruning with A/B controls and checking-move exemptions.
- Selected 200 cp margin.
- Reference: 63,130,318 nodes, 66.178 s.

## V5 — Aspiration windows and draw handling

- Added adaptive aspiration windows around previous iterative-deepening scores; selected a 75 cp initial margin.
- Extended PVS, aspiration and move-ordering instrumentation.
- Integrated repetition history and draw adjudication; improved quiescence termination.
- Historical aspiration benchmark: 66,627,520 nodes, 75.865 s. The later Git snapshot contains additional changes; do not assume this is an exact tagged-commit measurement.

## V4 — Principal variation search (historical milestone)

- Introduced full-window search for the first legal move and null-window searches with re-search for later moves.
- Reference: approximately 66.17 million nodes, 77.15 s.
- V4 was retained in historical development records, but the reconstructed Git release history intentionally skips the V4 tag. PVS and aspiration changes appear together in the reconstructed history.

## V3 — History heuristic

- Added depth-weighted history ordering for quiet moves.
- Reference: approximately 70 million nodes, 83.72 s.

## V2 — Killer moves

- Added two killer moves per ply.
- Reference: approximately 78.54 million nodes, 91.30 s.

## V1 — Search baseline

- Baseline NNUE negamax/alpha-beta search with iterative deepening, TT and quiescence.
- Established fixed-position search benchmarking.
- Reference: approximately 119.18 million nodes, 131.41 s.

## Early engine foundations (V0.x)

- Bitboards, move generation and make/unmake.
- Perft verification and transposition table.
- NNUE evaluation, followed by incremental accumulators and Zobrist updates.
- UCI protocol, time management and cooperative search cancellation.

## Benchmark conventions

Unless otherwise noted, historical search timings use 40 fixed positions, nominal depth 7, static LMR where applicable and three repetitions per position. One position can terminate early with a mate score. Nodes are counted once per position; search time is the sum of per-position median times; weighted NPS is total nodes divided by that time. JIT warm-up is excluded. Instrumentation, system load and implementation details changed over development, so historical timings are descriptive rather than strictly controlled comparisons. Match estimates from small samples should be treated as preliminary.
