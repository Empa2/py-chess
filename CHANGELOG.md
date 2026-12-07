# Changelog

This document records engine generations, important experiments and maintenance changes. Version numbers refer to development generations or Git tags where available. Experimental variants are not necessarily separate releases. Historical results are retained for context and are not proof of Elo improvements.

## V18.0.0-alpha.1 — Performance and integrated memory architecture (candidate)

Development on `experiment/v18-performance`. The integrated candidate has passed local Windows regression tests in both NRT modes. The integration commit and proposed `v18.0.0-alpha.1` tag have not yet been created; V17.0.0 remains the last confirmed release.

### Added and changed

- Optimized incremental NNUE accumulators, retaining the 128-unit network and int16 accumulator stack; replaced bit scans and population counts with LLVM intrinsics.
- Reworked SEE to avoid temporary allocations and update attackers incrementally; applied experimental NRT disabling selectively to eligible compiled helpers (NNUE, SEE, board/hash, move generation and TT).
- Removed unused recursive search code from the production path while preserving reference implementations for regression tests.
- Combined piece and occupancy bitboards into a 15-element uint64 board in the hot search path.
- Consolidated SEE cache, quiescence and negamax frames, undo records and history into a flat int32 workspace; kept board ply and negamax frame indices distinct.
- Consolidated moves, killers and quiet-tried buffers into a uint16 workspace with direct offsets, avoiding temporary move-buffer views.
- Consolidated current hash, repetition history, undo hashes and negamax frame keys into a uint64 workspace; retained support for incoming game history.
- Adopted structured TT entries (16 bytes instead of 18, four entries per 64-byte aligned bucket), preserving bucket count and replacement semantics for deterministic benchmarks. UCI uses the integrated TT without format conversion.
- Consolidated the winning search variants into production modules, retaining reference modules for testing and compatibility interfaces for existing board/perft callers.
- Added `engine/config.py`, `CHESS_NRT=0/1` and benchmark `--nrt off/on`; off is the current default for explicitly configured helpers. Other kernels retain their existing NRT settings. Separate cache directories prevent mixing NRT modes; use a fresh cache base for changed code or compiler settings.

### Architecture benchmark results

40 positions, depth 8, five repetitions per position, static LMR, 32 MiB requested TT, Windows process affinity CPU 0. Reported runs used aggressive Numba optimization settings (`NUMBA_OPT=max`, `NUMBA_LLVM_REFPRUNE_PASS=1`, `NUMBA_LLVM_REFPRUNE_FLAGS=all`). All listed runs reported 12,628,329 nodes and 6,152,765 qnodes (48.72%). Times are sums of per-position medians; warm JIT throughput is measured. These are separate runs, not a controlled ABBA experiment.

| Stage | NRT on NPS | NRT off NPS | On time (s) | Off time (s) | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Separate arrays (architecture baseline) | 1,228,379 | 1,547,155 | 10.280 | 8.162 | Reference |
| Packed board | 1,267,537 | 1,589,328 | 9.963 | 7.946 | Retained |
| Flat int32 workspace | 1,276,575 | 1,573,687 | 9.892 | 8.025 | Retained within extended workspace |
| Extended int32 workspace | 1,334,723 | 1,664,976 | 9.461 | 7.585 | Retained |
| Flat uint16 workspace | 1,329,644 | 1,683,437 | 9.498 | 7.502 | Retained |
| Flat uint64 workspace | 1,427,435 | 1,764,472 | 8.847 | 7.157 | Retained |
| Flat NNUE | 1,200,515 | 1,445,116 | 10.519 | 8.739 | Rejected |
| Bitpacked TT | 1,390,398 | 1,702,943 | 9.083 | 7.416 | Rejected for throughput |
| Structured TT | 1,435,402 | 1,766,638 | 8.798 | 7.148 | Retained |
| Integrated candidate | 1,460,944 | 1,802,733 | 8.644 | 7.005 | Validated locally; tag pending |

The integrated candidate improves throughput over the pinned architecture baseline by **16.52% with NRT off** and **18.93% with NRT on**. Relative to the structured-TT experiment, integration improves measured throughput by 2.04% and 1.78%, respectively. NRT off is 23.40% faster than on in the integrated candidate. This difference is not a direct measurement of runtime reference-counting cost. Earlier unpinned runs are not directly comparable to pinned runs.

Flat NNUE was rejected after a substantial throughput regression; the multidimensional accumulator stack is retained. Bitpacked TT was slower than both the original and structured TT; structured TT was retained for its smaller entries and comparable throughput. The benchmark retains 1,048,576 entries (262,144 buckets); increasing capacity is a separate experiment that may change the tree. A stale-cache packed-board run was superseded by a fresh-cache retest.

### Validation and limitations

- Local full pytest runs: 1,387 passed, 1 skipped, zero failures in each NRT mode (49.30 s off, 112.70 s on in the reported runs). An additional run reported 52.14 s.
- The skipped test is `tests/test_nnue.py:129`, which requires `NNUE_WEIGHTS` pointing to an external Bullet `quantised.bin`. The skip is expected without that file; the external-network test has not been run.
- Updated the UCI lifecycle regression to inspect the structured TT depth field rather than the removed separate depth array.
- Aggregate node counts are identical across the architecture runs; complete per-position CSV parity, controlled ABBA timings, cross-platform validation and playing-strength matches remain separate follow-up checks.
- The internal `_nrt` compiler option is experimental and must remain selective; disabling it globally is not supported by this validation.

Next: incremental null-move hashing, avoid unnecessary piece lookup in make/unmake, refresh LLVM/assembly and VTune profiles, evaluate PEXT and TT hot-path improvements, and test increased TT capacity and playing strength separately.

## V17.0.0 — Search lifecycle, adaptive time management and UCI robustness

Merged into `main` and tagged `v17.0.0` at `17fb5dc` on the reported local repository; main is synchronized with origin/main. The remote tag itself has not been independently checked.

### Added and changed

- V17a.1 (`bd7bcc1`): forward UCI game history to search, without reconstructing unknown history before a FEN.
- V17a.2 (`c4bee00`): reuse NNUE weights across UCI searches.
- V17a.3 (`3d28d81`): retain TT allocation and hash moves with conservative depth reset between searches.
- V17a.4 (`827d922`): reuse search workspace buffers while resetting per-search state.
- V17a.5 (`dc63aff`): lifecycle and persistent-resource tests.
- V17b.1 (`e53eb38`): exact node budgets using the existing NODES + QNODES accounting convention; root and legal probes are not separate nodes.
- V17b.2 (`aa55e1a`): separate time manager, soft/hard limits and explicit movetime handling.
- V17b.4 (`9d5636b`): validated TT-based PV reconstruction and UCI reporting; retain the last completed result when interrupted.
- V17b.3 (`384cbfa`): adaptive soft limit using best-move/score stability and predicted iteration cost; unchanged hard limit; `AdaptiveTime` A/B option. Explicit depth, nodes and movetime searches are not adapted. Includes the adaptive benchmark warm-up fix as used locally.
- V17b.6 (`4afb7b6`): cancellable absolute-deadline watchdog and legacy/watchdog latency comparison.
- V17b.5 (`484cdf3`): subprocess-based UCI tests (committed after V17b.6).

### Fixed-depth performance

40 positions, depth 8, static LMR. All listed runs reported 12,628,329 nodes and 6,152,765 qnodes (48.72%). Historical separate runs, not a controlled ABBA comparison.

| Stage | Weighted NPS | Search time (s) |
| --- | ---: | ---: |
| V16 | 1,173,810 | — |
| V17a.1 | 1,172,563 | 10.770 |
| V17a.2 | 1,167,630 | 10.815 |
| V17a.3 | 1,183,800 | 10.668 |
| V17a.4 | 1,199,064 | 10.532 |
| V17b.1 (retest) | 1,183,484 | 10.670 |
| V17b.2 | 1,176,283 | 10.736 |
| V17b.4 | 1,193,445 | 10.581 |
| V17b.3 | 1,194,696 | 10.570 |
| V17b.6 | 1,187,450 | 10.635 |

Final throughput is +1.16% versus historical V16; no material fixed-depth regression observed. Aggregate counts alone do not establish deterministic per-position parity. PV is disabled in the ordinary benchmark and no watchdog is active.

### Resource reuse and adaptive allocation

Early microbenchmarks reported NNUE reuse saving roughly 0.2 ms per search; reusable buffer savings were only a few microseconds and within noise. Persistent TT reuse changed one score in a ten-position depth-7 comparison despite matching best moves, consistent with possible selective-search ordering effects; exact parity is not assumed.

| Remaining clock | Static median wall (ms) | Adaptive median wall (ms) | Static mean depth | Adaptive mean depth | Static nodes | Adaptive nodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 s | 327.961 | 211.524 | 7.83 | 7.75 | 5,372,173 | 3,377,241 |
| 30 s | 1,689.049 | 1,096.933 | 9.50 | 9.50 | 26,852,206 | 17,091,357 |

Four positions, three repetitions each per clock setting, alternating order and cleared TT. Same best move in 24/24 comparisons, same score and completed depth in 23/24. Median wall savings about 35%; maximum observed hard overshoot zero for adaptive runs. One static run completed a deeper iteration than adaptive, illustrating conservative prediction. No Elo conclusion follows from this sample.

### Watchdog precision (Windows)

20 repetitions per budget per timer; values are wall-clock overshoot in ms, median/max.

| Movetime | Legacy | Watchdog |
| ---: | ---: | ---: |
| 10 ms | 1.142 / 11.881 | 0.119 / 0.223 |
| 50 ms | 4.695 / 17.921 | 0.182 / 0.228 |
| 100 ms | 9.420 / 17.647 | 0.199 / 0.482 |
| 500 ms | 1.684 / 17.986 | 0.195 / 0.380 |
| 1,000 ms | 2.202 / 14.980 | 0.199 / 0.296 |

Additional 100 repetitions per budget: 10 ms (0.139 / 0.235), 50 ms (0.175 / 0.405), 100 ms (0.192 / 0.503). All 300 timers fired. Median deadline lateness was 0–0.001 ms. Observed timings are not guarantees; OS scheduling, cold JIT and CPU load can increase latency. Active watchdog CPU cost remains unmeasured.

### Correctness and release validation

- Final node-limit benchmark: 1, 1,000, 10,000, 100,000 and 1,000,000 nodes, three runs each; exact budgets and deterministic results in all 15 runs. Depths 0, 2, 5, 7 and 9 respectively.
- Manual UCI start-position search: PV length matched depth for all depths 1–12; final PV started with `e2e4`, matching bestmove.
- New lifecycle, adaptive time, deadline and subprocess tests are included; final full Windows pytest count has not been supplied. Cross-platform watchdog validation and independent move-legality verification remain follow-up work.
- No V17 playing-strength improvement has been established. V18 will provide reproducible paired-game testing before further heuristic tuning.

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

Development took place on `experiment/search-jit-cache`. Initial iterative quiescence was slower than recursive search. Iterative negamax and subsequent stack/control-flow optimizations recovered throughput. Selective continuation storage, redundant-field removal, push/pop refactoring, hashed-unmake inlining and NNUE evaluator array-view removal were tested and reverted when they did not improve measured performance. The retained final search experiment is tagged `exp-niter-v8` (commit `19cd004`). The V16 release was tagged `v16.0.0` (6c6879c).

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

No search algorithm or NNUE changes are intended during this maintenance phase. The updated benchmark tools were reported to work locally. The maintenance release was tagged `v15.0.1` (440ca87).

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
