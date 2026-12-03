# PyChess

A UCI chess engine written in Python, with Numba JIT compilation, bitboard-based move generation and incremental NNUE evaluation. The project explores chess search algorithms, correctness testing and reproducible performance experiments while keeping the engine implementation in Python.

The current tagged release is V17.0.0 (17fb5dc), which builds on V16’s iterative search and persistent Numba JIT caching with reusable search resources, game-history forwarding, adaptive time management and validated UCI principal variations. See [CHANGELOG.md](CHANGELOG.md) for the version history and experimental results.

## Engine architecture

- 64-bit bitboards and magic bitboards for sliding-piece attacks.
- Pseudolegal move generation, king-safety checks, make/unmake and perft testing.
- Incremental Zobrist hashing and a transposition table (TT).
- Quantized Chess768 NNUE with 768 input features and 128 hidden units, using incremental accumulator updates.
- Numba-compiled search, move generation and evaluation routines.
- Explicit continuation stacks for negamax and quiescence, with persistent caching of the root and both iterative search kernels. Recursive reference functions remain available for regression tests.
- UCI interface with game-history forwarding, persistent NNUE weights and TT, reusable search buffers, node limits, soft/hard deadlines, adaptive time allocation, validated TT-based principal variations and a cancellable deadline watchdog.

### Search features

| Area | Implementation |
| --- | --- |
| Search | Iterative deepening, iterative negamax, alpha-beta, principal variation search (PVS), aspiration windows |
| Move ordering | TT move, killer moves, signed history bonus/malus, static exchange evaluation (SEE) |
| Tactical search | Iterative quiescence, specialized tactical move generation, delta pruning and SEE pruning |
| Selective search | Null move pruning (NMP), late move reductions (LMR), reverse futility pruning (RFP), forward futility pruning (FP) |
| Draw handling | Repetition history, move-count rules and basic dead-position detection |

The normal search uses static LMR, a SEE pruning margin of -100 cp, RFP margin of 120 cp per ply (maximum depth 3), and FP margin of 150 cp (maximum depth 1). Selective search settings are experimental and should be evaluated through both benchmarks and engine matches.

## Installation

The documented development environment is Windows with Python 3.14.7. From the repository root, install the pinned runtime dependencies:

```powershell
py -3.14 -m pip install -r requirements.txt
```

For development and testing:

```powershell
py -3.14 -m pip install -r requirements-dev.txt
py -3.14 -m pip check
```

A virtual environment is optional. To use one instead:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

The runtime requirements pin NumPy, Numba and llvmlite. The development requirements additionally pin pytest. These pins describe the tested development setup, not a guarantee of compatibility with every OS or Python version.

The engine expects `nets/nnue_128_v1.bin` by default. Cute Chess is an external tool for playing matches; Bullet is a separate NNUE training project and is not required to run the engine.

## Running the engine

On Windows:

```powershell
.\start_engine.bat
```

The launcher uses the local `.venv` if present, otherwise `py -3.14`. It changes to the repository root automatically. Alternatively, from the root:

```powershell
py -3.14 -u uci.py
```

For a manual UCI smoke test, enter the commands below in sequence. Wait for `uciok`, then `readyok`, and finally `bestmove` before sending the next relevant command.

```text
uci
isready
position startpos
go depth 5
quit
```

The first run with an empty Numba cache may take longer due to compilation. Subsequent processes can reuse compatible cached search kernels; a new environment or changed source may require recompilation. For a UCI-compatible GUI, configure the launcher as a UCI engine. The `Hash` and `NNUEFile` options configure TT size and the network path. `AdaptiveTime` toggles adaptive clock allocation (enabled by default). `go nodes N`, `go depth N` and `go movetime N` support explicit search budgets; ordinary clock-based searches use soft and hard limits. UCI info includes a validated PV, which may be shorter than the completed depth. Wait for `readyok` before timed searches to reduce cold-JIT effects.

## Benchmarking

Run a fixed-depth benchmark from the repository root:

```powershell
py -m benchmarks.benchmark_search --positions tests/data/search/positions.epd --depth 7 --repeats 3 --static-lmr --name V17
```

This writes `benchmarks/results/V17_d7.csv`. An explicit `--csv` path overrides the automatically generated name. Use `--help` to see the available search switches. Specify `--static-lmr` to match the normal engine configuration: the benchmark CLI otherwise defaults to dynamic LMR.

Example: isolate forward futility pruning using the same executable code and position set.

```powershell
py -m benchmarks.benchmark_search --depth 7 --repeats 5 --static-lmr --name FP_ON
py -m benchmarks.benchmark_search --depth 7 --repeats 5 --static-lmr --no-futility --name FP_OFF
py -m benchmarks.compare_results benchmarks/results/FP_OFF_d7.csv benchmarks/results/FP_ON_d7.csv --baseline-name "FP OFF" --candidate-name "FP ON"
```

The first comparison argument is the baseline. The tool reports timing, node counts, NPS, move and score changes, and common deterministic statistics. It also checks consistency between repeated runs. Older CSV files do not record the full configuration or FENs, so ensure identical input positions and settings independently.

### Performance history

Historical fixed-depth results on the same 40-position benchmark suite, nominal depth 7:

| Generation | Total nodes | Search time (s) |
| --- | ---: | ---: |
| V1 baseline | ~119,180,000 | 131.410 |
| V5 aspiration windows | 66,627,520 | 75.865 |
| V7 null move pruning | 23,758,322 | 25.015 |
| V8 static LMR | 7,548,059 | 8.804 |
| V11 tactical move generation | 7,103,727 | 6.212 |
| V14 reverse futility pruning | 5,183,284 | 4.579 |
| V15.2c forward futility pruning | 4,678,174 | 4.299 |
| V16 iterative search (warm cache) | 4,678,174 | 3.998 |

Time is the sum of per-position median search times; Numba warm-up is excluded. Historical runs were made at different times and with evolving instrumentation, so these figures are not a controlled head-to-head speed measurement. Selective search changes the search tree; fewer nodes or shorter time at fixed depth do not necessarily mean greater playing strength.

### V16 search architecture and cache validation

The final controlled ABBA comparison used 40 positions, depth 8, dynamic LMR and ten repetitions per position, with matching position-file and NNUE SHA-256 hashes. A is the recursive V15 reference; B is the iterative V16 candidate.

| Run | Search time (s) | Weighted NPS |
| --- | ---: | ---: |
| A1 — recursive | 9.278478 | 1,121,789 |
| B1 — iterative | 8.850512 | 1,176,033 |
| B2 — iterative | 8.854777 | 1,175,467 |
| A2 — recursive | 9.252917 | 1,124,888 |

The combined result is **4.67% higher NPS and 4.46% lower search time**, with 10,408,497 nodes per run and identical best moves, raw scores, node counts and all 66 common deterministic fields. Static LMR regressions at depths 7–10 and dynamic LMR regressions at depths 8–10 also matched exactly in these fields.

A separate `py -m engine.search --depth 3` startup experiment measured 45.22 s with an empty engine JIT cache and 1.48 s in a subsequent process with a populated cache (30.56x speedup). This includes process startup and the depth-3 search, and compares cold and warm V16, not V15 and V16 startup. Cache compatibility depends on the environment. Fresh-versus-cached search timing varied between runs; the final comparison differed by only 0.24% in NPS.

No V16 playing-strength gain has been established by engine matches. In the historical V15.2c depth-7 run, weighted throughput was about 1.09 million nodes/s. V15's preliminary 100-game match against V14 scored 47%, with an estimated Elo difference of -20.9 +/- 52.2 from Cute Chess. No strength gain has been established.

### V17 search lifecycle and time management validation

The final Windows fixed-depth benchmark used 40 positions, depth 8, static LMR and three repetitions per position. V16 and V17 reported 12,628,329 total nodes and 6,152,765 quiescence nodes each. The historical V16 throughput was 1,173,810 NPS; final V17 measured 1,187,450 NPS (10.635 s, +1.16% versus V16). These separate runs are not a controlled speed comparison, and matching aggregate counts alone do not prove per-position parity.

The watchdog reduced median wall-clock overshoot to 0.139–0.192 ms over 300 warm searches (100 each at 10, 50 and 100 ms); the largest observed overshoot was 0.503 ms. These are measurements, not guaranteed deadlines. Fixed-depth tests do not measure active-watchdog CPU overhead.

Adaptive allocation reduced median wall time by about 35% in a four-position paired benchmark at 6 s and 30 s remaining clock time, with the same best move in 24/24 comparisons. This is not a strength test. Node-limit tests at budgets from 1 to 1,000,000 nodes had zero overshoot in all 15 final runs; the UCI start-position PV test returned a full-length legal-looking line at each depth 1–12, with the final PV starting with the reported best move.

```powershell
py -m benchmarks.benchmark_node_limit --repeats 3 --tt-mb 32
py -m benchmarks.benchmark_adaptive_time --remaining 6000 --repeats 3 --tt-mb 32
py -m benchmarks.benchmark_stop_latency --timer watchdog --limits 10 50 100 --repeats 100 --tt-mb 32
```

See the changelog for detailed V17 measurements and limitations. No V17 Elo gain has been established.

## Engine matches

Use Cute Chess CLI with separate engine directories (for example, Git worktrees), the same NNUE network, paired openings from `openings.epd`, and matching time controls. The historical V14 launcher is named `run_engine.bat`; current versions use `start_engine.bat`. Verify that each engine returns `readyok` and a legal best move before starting a match.

Keep engine processes alive between games (`restart=off`) to avoid repeated JIT warm-up. Start with a small match and increase the number of games for uncertain results. Record engine commits, opening set, time control, concurrency and match results. Generated PGN files can be stored locally under `games/`.

## Testing

```powershell
py -m pytest -q
py -m pytest tests/test_futility.py -v
py -m benchmarks.check_zugzwang --depth 8
```

The V16 candidate passed 1,279 tests with one skipped and no failures. Manual UCI checks covered depth-limited search, time-limited search, infinite search and cancellation.

V17 adds lifecycle, node/time-limit, adaptive-time, PV, watchdog and subprocess UCI tests. The final full Windows pytest result has not been recorded in this documentation.

Tests cover move generation, perft, bitboards, attacks, hashing, NNUE, draw rules, TT, search integration and pruning safeguards. Fixed-depth regressions compare best moves, raw scores, node counts and search statistics. Playing strength requires separate match testing.

## Project structure

```text
engine/                 Core board, evaluation and search modules
  search.py             Iterative search and recursive test references
  search_stats.py       Search instrumentation
  movegen.py            Move generation and legality probes
  nnue.py               NNUE loading and evaluation
  nnue_accumulator.py   Incremental accumulator updates
  see.py                Static exchange evaluation
  tt.py                 Transposition table
  time_manager.py       Static and adaptive time allocation
  deadline_watchdog.py  Cancellable hard-deadline watchdog
  pv.py                 Validated TT-based principal variation
benchmarks/             Search benchmarks, comparison and codegen inspection tools
tests/                  Regression tests and position data
nets/                   NNUE model
uci.py                  UCI entry point
start_engine.bat        Windows launcher
openings.epd            Match opening positions
requirements.txt        Runtime dependencies
requirements-dev.txt    Development dependencies
pyproject.toml          Development tool configuration
```

## Known limitations and future work

Persistent caching of the ordinary search path is implemented in V16 using iterative search kernels. Recursive reference functions remain for tests and are not part of the normal search path. Cache portability across environments, cache invalidation after changes to imported helpers, memory profiling, further search heuristics, NNUE training and larger match experiments remain areas for future work.

V17 follow-up work includes auditing legal en passant repetition identity, history-dependent TT scores, active-watchdog CPU cost and cross-platform behavior. V18 prioritizes reproducible paired matches and statistical strength testing. See [ROADMAP.md](ROADMAP.md) for the development plan. Automated regression tests are configured in `.github/workflows/ci.yml`; the workflow runs on Windows for pushes and pull requests to `main`. Hosted CI is not used for performance comparisons.

## License

A project license has not yet been selected. No open-source license is implied by repository visibility. Third-party dependencies, training tools and any externally sourced data or model files retain their respective terms.
