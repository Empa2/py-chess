# PyChess Development Roadmap

This roadmap is a living plan, not a release schedule. Future version numbers and priorities may change based on correctness, performance and playing-strength results. See [CHANGELOG.md](CHANGELOG.md) for completed experiments and historical measurements.

## V15 — Forward futility pruning

- [x] Implement conservative forward futility pruning (150 cp, maximum depth 1).
- [x] Evaluate parameter packing and material-check reuse; revert the latter.
- [x] Refactor the negamax hot loop (V15.2c).
- [x] Compare deterministic search results at depth 7 and benchmark FP on/off at depths 7–9.
- [x] Run a preliminary 100-game V14 vs V15 match (V15: 47%, estimated -20.9 Elo, reported uncertainty ±52.2 Elo).

The match is inconclusive. The fixed-depth measurements show fewer nodes and modest time savings, not a proven Elo gain.

## V15.0.1 — Project maintenance

- [x] Pin runtime and development dependencies and document Python 3.14.7.
- [x] Make the Windows launcher portable, with optional local virtual environment support.
- [x] Generalize benchmark names, CSV paths and comparison reporting.
- [x] Prepare README and changelog documentation.
- [x] Document the development roadmap.
- [ ] Verify GitHub Actions on the actual repository.
- [x] Tag v15.0.1 (440ca87); later V16 regression and UCI checks passed.
- [ ] Review code, model and data provenance before selecting a project license (deferred; not a release blocker).

## V16.0.0 — Iterative search architecture and Numba caching

- [x] Prototype iterative quiescence and negamax with explicit search frames.
- [x] Preserve existing search heuristics and verify deterministic parity at depths 7–10 (static LMR) and 8–10 (dynamic LMR).
- [x] Optimize stack storage, state transitions, selected inlining and NNUE accumulator indexing.
- [x] Enable persistent caching for iterative search and root; verify cache reuse across fresh processes.
- [x] Measure cold/warm startup and fresh/cached root throughput.
- [x] Run controlled ABBA benchmark: +4.67% NPS, -4.46% search time.
- [x] Exercise two-ply LMR reductions; run full candidate test suite (1,279 passed, one skipped).
- [x] Verify UCI depth-limited, time-limited and infinite search with stop handling.
- [x] Retain recursive reference functions and regression tests.
- [x] Update UCI engine name and release documentation.
- [x] Run final candidate regression suite (1,279 passed, one skipped) and verify UCI identity.
- [x] Merge `experiment/search-jit-cache` into `main` and tag `v16.0.0` (6c6879c).
- [ ] Confirm post-merge test output and remote release tag if not already checked.

The iterative architecture has resolved the observed cache issue on the tested environment. Further work may investigate minimal recursive LLVM reproductions, cache portability and invalidation, startup in other environments and search-stack memory profiling. These are not required to repeat the completed V16 architecture experiment. No strength gain has been established.

## V17.0.0 — Search lifecycle, game history and UCI robustness

Merged into `main` and tagged `v17.0.0` at `17fb5dc`. All planned implementation milestones are complete; outstanding validation and follow-up audits are listed separately.

### V17a — Game history and persistent search resources

- [x] V17a.1: Forward Zobrist game history from UCI position handling; support startpos and FEN with moves without inventing preceding history.
- [x] V17a.2: Retain NNUE weights across searches and handle network changes.
- [x] V17a.3: Retain TT allocation and hash moves across searches with conservative depth reset; clear on new game and relevant option changes.
- [x] V17a.4: Reuse search buffers and reset per-search state.
- [x] V17a.5: Add lifecycle and resource-reuse integration tests.

### V17b — Time management and UCI robustness

- [x] V17b.1: Implement node limits; final benchmark showed zero overshoot in 15 runs.
- [x] V17b.2: Introduce soft and hard time limits, legal fallback and last completed iteration handling.
- [x] V17b.3: Add adaptive allocation with move/score stability, iteration-cost prediction and an A/B switch.
- [x] V17b.4: Emit validated TT-based PV lines; start-position test produced full-length lines through depth 12.
- [x] V17b.5: Add subprocess UCI tests and stop-latency diagnostics.
- [x] V17b.6: Replace legacy timer with cancellable absolute-deadline watchdog; maximum observed overshoot 0.503 ms in 300 short-budget stress runs.
- [x] Merge and tag V17.0.0.

### Remaining validation and follow-up

- [ ] Record final full Windows pytest output and confirm remote release tag independently.
- [ ] Verify watchdog cleanup and behavior across Linux/macOS and under load; measure active-watchdog CPU cost in timed searches.
- [ ] Audit legal en passant repetition identity, root draw-claim semantics, TT mate normalization and history-dependent draw scores.
- [ ] Compare adaptive time on/off through paired matches in V18; tune only after strength evidence.

Aggregate fixed-depth node counts match V16; equivalent per-position search and playing strength require separate verification. Persistent TT and game history may intentionally change search behavior.

## V18 — Performance architecture and throughput

Development on `experiment/v18-performance`; integrated alpha candidate validated locally. Integration commit and `v18.0.0-alpha.1` tag pending.

### Phase A — Memory architecture

- [x] Optimize NNUE accumulators, bitboard intrinsics and allocation-free SEE; experiment with selective NRT disabling.
- [x] Pack piece and occupancy bitboards.
- [x] Combine SEE, quiescence and negamax stacks, undo and history into an int32 workspace.
- [x] Consolidate move buffers into uint16 and hash buffers into uint64 workspaces using direct offsets.
- [x] Compare flat NNUE and retain the original multidimensional accumulator layout after regression.
- [x] Compare original, bitpacked and structured TT; retain 16-byte structured entries at the original capacity.
- [x] Integrate the winning variants and remove parallel production experiment paths.
- [x] Add selective NRT configuration and separate caches; support benchmark `--nrt on/off`.
- [x] Verify aggregate fixed-depth nodes (12,628,329) and qnodes (6,152,765) across the experiments.
- [x] Run full Windows regression suite in both NRT modes: 1,387 passed, one skipped, zero failures each.
- [ ] Run optional external Bullet network test when the corresponding `quantised.bin` is available (`NNUE_WEIGHTS`).
- [ ] Record integration commit and create `v18.0.0-alpha.1` tag.
- [ ] Compare full per-position CSV fields and run controlled repeated/ABBA timing comparisons.

Integrated candidate baseline: **1,802,733 NPS off / 1,460,944 NPS on**; +16.52% / +18.93% versus the pinned architecture baseline. No strength gain established.

### Phase B — Isolated hot-path optimization

- [ ] Incremental null-move hash: preserve side and en passant semantics and compare against full recomputation.
- [ ] Avoid unnecessary captured-piece lookup for quiet moves in make/unmake, retaining special-move correctness.
- [ ] Refresh VTune and LLVM/assembly profiles; measure remaining NRT calls and distinguish runtime cost from other code-generation effects.
- [ ] Evaluate PEXT-based sliding attacks with a portable fallback and verified CPU support.
- [ ] Optimize structured TT probe/store without changing replacement policy or capacity.
- [ ] Investigate NNUE SIMD and slice removal while preserving accumulator dimensionality and exact arithmetic.
- [ ] Reassess selective NRT disabling and validate both modes across supported platforms.
- [ ] Evaluate larger structured TT capacity separately from layout changes using fixed-depth and paired-game tests.
- [ ] Target 2 million NPS as a development goal, not a release requirement; validate correctness before retaining any optimization.

### Phase C — Match testing, SPRT and tuning infrastructure

Retained from the original V18 plan; to follow or run alongside isolated performance work. Prefer established external match tooling where it meets requirements; avoid building a second chess rules engine merely to run matches.

- [ ] V18.1: Audit existing Cute Chess workflow and implement a reproducible match runner with UCI handshake, warm-up, timeout and failure handling.
- [ ] V18.2: Add paired openings, reversed colors, fixed seeds and opening-set validation.
- [ ] V18.3: Support fixed-node and fixed-time matches; distinguish explicit movetime from clock/increment games; verify node budgets and time fairness.
- [ ] V18.4: Add controlled parallelism, separate engine processes, resource limits and reproducible game scheduling.
- [ ] V18.5: Report W/D/L, score, Elo estimates and uncertainty with paired-game-aware statistics; handle crashes, illegal moves and time losses explicitly.
- [ ] V18.6: Implement or adopt pentanomial statistics and SPRT with predefined hypotheses, error rates and stopping rules; validate against reference results.
- [ ] V18.7: Persist game/pair results, PGNs, configuration, Git revisions, NNUE hashes, opening hashes, seeds, hardware and dependency versions; support reproducible reports.
- [ ] Validate the infrastructure with identical-engine controls and a small screening match before longer experiments. Prioritize AdaptiveTime on/off and watchdog cost measurements.

Use 100-game matches for screening only. Do not infer Elo gains from fixed-depth throughput, saved time or identical moves in a small benchmark.

## V19 — NNUE data, training and evaluation calibration

- [ ] Audit training data quality, distribution, train/validation separation and target scaling.
- [ ] Investigate reported compressed evaluation scale (approximately 290 cp queen response on an example; not yet validated). Measure material response and output distributions over diverse positions.
- [ ] Expand the reported 1.9 million-position dataset and train alternative networks with Bullet.
- [ ] Validate quantization, output scaling and incremental accumulator parity.
- [ ] Recalibrate RFP, futility and delta margins if evaluation scale changes; audit SEE separately. Avoid changing several heuristics at once.
- [ ] Compare networks through fixed-node and fixed-time paired matches using V18 infrastructure.

## Future search generations (provisional)

| Candidate | Experiment |
| --- | --- |
| V20 | Late move pruning (LMP) |
| V21 | Improved dynamic late move reductions |
| V22 | History-based pruning |
| V23 | Continuation history |
| V24 | Countermove heuristic |
| V25 | Internal iterative reductions |
| V26 | Transposition-table layout and replacement improvements |
| V27+ | Advanced search, NNUE and parallel search |

Correctness, time management, testing infrastructure and evaluation calibration now precede new selective search heuristics. Version numbers are provisional. Introduce one independently testable change at a time; retain A/B switches where useful.

## Deferred playing-strength and benchmark experiments

- [ ] Use 100 games as a preliminary screening test, not as proof of small Elo differences.
- [ ] Expand important or inconclusive tests to 500–5,000 games with paired openings and appropriate time controls.
- [ ] Isolate FP on/off in the same engine codebase (initial target: 1,000 games).
- [ ] Sweep FP margins (100, 150, 200, 250 cp) and maximum depths (1–3), one dimension at a time; assess overhead.
- [ ] Expand and diversify the opening and tactical regression suites.
- [ ] Add benchmark metadata (Git revision, FEN, configuration, dependency versions and hardware).
- [ ] Automate A/B matches with Git worktrees and record crashes, time losses and illegal moves.
- [ ] Investigate paired-game statistics and SPRT with predefined hypotheses and stopping rules.
- [ ] Compare historical engine versions and external engines under controlled conditions.

Keep raw generated results local by default; record meaningful summaries in the changelog. Avoid drawing Elo conclusions from fixed-depth speed alone.

## Long-term development

- [ ] Explore larger NNUE architectures and quantization choices after V19.
- [ ] Extend time management and UCI support beyond the V17 baseline.
- [ ] Investigate multithreading / Lazy SMP and per-thread search state.
- [ ] Evaluate Syzygy tablebase integration.
- [ ] Expand platform support and CI after Windows is stable.

## Acceptance criteria

For behavior-preserving changes, compare best moves, scores, per-position node counts and deterministic counters under identical settings. For heuristic changes, use correctness tests, fixed-depth benchmarks and paired matches. Keep benchmarks separate from CI timing gates because hosted runners have variable performance. Record rejected experiments as well as accepted changes.
