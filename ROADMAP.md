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
- [ ] Run the full regression suite and final UCI smoke test; tag v15.0.1.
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
- [ ] Run final regression suite and verify UCI identity after release preparation.
- [ ] Merge `experiment/search-jit-cache` into `main`, verify integration and tag `v16.0.0`.

The iterative architecture has resolved the observed cache issue on the tested environment. Further work may investigate minimal recursive LLVM reproductions, cache portability and invalidation, startup in other environments and search-stack memory profiling. These are not required to repeat the completed V16 architecture experiment. No strength gain has been established.

## Future search generations (provisional)

| Candidate | Experiment |
| --- | --- |
| V17 | Late move pruning (LMP) |
| V18 | History-based pruning |
| V19 | Improved dynamic late move reductions |
| V20 | Continuation history |
| V21 | Countermove heuristic |
| V22 | Internal iterative reductions |
| V23 | Transposition-table layout and replacement improvements |

V16 is reserved for the completed search-architecture work; the earlier proposed heuristic generations have been shifted by one. Introduce one independently testable change at a time. Prefer conservative defaults and retain configurable A/B switches where useful.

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

- [ ] Train and validate new NNUE networks with Bullet; compare larger architectures and quantization choices.
- [ ] Improve time management and UCI robustness.
- [ ] Investigate multithreading / Lazy SMP and per-thread search state.
- [ ] Evaluate Syzygy tablebase integration.
- [ ] Expand platform support and CI after Windows is stable.

## Acceptance criteria

For behavior-preserving changes, compare best moves, scores, per-position node counts and deterministic counters under identical settings. For heuristic changes, use correctness tests, fixed-depth benchmarks and paired matches. Keep benchmarks separate from CI timing gates because hosted runners have variable performance. Record rejected experiments as well as accepted changes.
