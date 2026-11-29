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

## Search architecture and Numba caching

- [ ] Reproduce the unresolved LLVM symbol issue for recursive search in a minimal program.
- [ ] Inspect compilation signatures, specialization and cache reload behavior; evaluate compatible Numba/LLVM versions in an isolated experiment.
- [ ] Try a smaller fix before rewriting search.
- [ ] If needed, prototype iterative quiescence using explicit search frames, then iterative negamax.
- [ ] Preserve PVS, LMR, null-move verification (including same-ply calls), draw rules, pruning, stop handling and board restoration.
- [ ] Verify cache reuse across fresh processes and worktrees, including UCI startup.
- [ ] Compare deterministic search results, startup latency, warm NPS and memory usage. Run matches if search behavior changes.

Use an experiment branch such as `experiment/iterative-search`; keep the stable recursive implementation available. Cache support and performance gains are not guaranteed.

## Future search generations (provisional)

| Candidate | Experiment |
| --- | --- |
| V16 | Late move pruning (LMP) |
| V17 | History-based pruning |
| V18 | Improved dynamic late move reductions |
| V19 | Continuation history |
| V20 | Countermove heuristic |
| V21 | Internal iterative reductions |
| V22 | Transposition-table layout and replacement improvements |

Introduce one independently testable change at a time. Prefer conservative defaults and retain configurable A/B switches where useful.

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
