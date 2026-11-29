# PyChess

A UCI chess engine written in Python, with Numba JIT compilation, bitboard-based move generation and incremental NNUE evaluation. The project explores chess search algorithms, correctness testing and reproducible performance experiments while keeping the engine implementation in Python.

The current development generation is V15. See [CHANGELOG.md](CHANGELOG.md) for the version history and experimental results.

## Engine architecture

- 64-bit bitboards and magic bitboards for sliding-piece attacks.
- Pseudolegal move generation, king-safety checks, make/unmake and perft testing.
- Incremental Zobrist hashing and a transposition table (TT).
- Quantized Chess768 NNUE with 768 input features and 128 hidden units, using incremental accumulator updates.
- Numba-compiled search, move generation and evaluation routines.
- UCI interface with time management and cooperative search cancellation.

### Search features

| Area | Implementation |
| --- | --- |
| Search | Iterative deepening, negamax, alpha-beta, principal variation search (PVS), aspiration windows |
| Move ordering | TT move, killer moves, signed history bonus/malus, static exchange evaluation (SEE) |
| Tactical search | Quiescence, specialized tactical move generation, delta pruning and SEE pruning |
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

The first `isready` in a new process may take longer due to Numba compilation. For a UCI-compatible GUI, configure the launcher as a UCI engine. The `Hash` and `NNUEFile` options configure TT size and the network path.

## Benchmarking

Run a fixed-depth benchmark from the repository root:

```powershell
py -m benchmarks.benchmark_search --positions tests/data/search/positions.epd --depth 7 --repeats 3 --static-lmr --name V15
```

This writes `benchmarks/results/V15_d7.csv`. An explicit `--csv` path overrides the automatically generated name. Use `--help` to see the available search switches. Specify `--static-lmr` to match the normal engine configuration: the benchmark CLI otherwise defaults to dynamic LMR.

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

Time is the sum of per-position median search times; Numba warm-up is excluded. Historical runs were made at different times and with evolving instrumentation, so these figures are not a controlled head-to-head speed measurement. Selective search changes the search tree; fewer nodes or shorter time at fixed depth do not necessarily mean greater playing strength.

In the latest V15.2c depth-7 run, the weighted throughput was about 1.09 million nodes/s. V15's preliminary 100-game match against V14 scored 47%, with an estimated Elo difference of -20.9 +/- 52.2 from Cute Chess. No strength gain has been established.

## Engine matches

Use Cute Chess CLI with separate engine directories (for example, Git worktrees), the same NNUE network, paired openings from `openings.epd`, and matching time controls. The historical V14 launcher is named `run_engine.bat`; current versions use `start_engine.bat`. Verify that each engine returns `readyok` and a legal best move before starting a match.

Keep engine processes alive between games (`restart=off`) to avoid repeated JIT warm-up. Start with a small match and increase the number of games for uncertain results. Record engine commits, opening set, time control, concurrency and match results. Generated PGN files can be stored locally under `games/`.

## Testing

```powershell
py -m pytest -q
py -m pytest tests/test_futility.py -v
py -m benchmarks.check_zugzwang --depth 8
```

Tests cover move generation, perft, bitboards, attacks, hashing, NNUE, draw rules, TT, search integration and pruning safeguards. Fixed-depth regressions compare best moves, raw scores, node counts and search statistics. Playing strength requires separate match testing.

## Project structure

```text
engine/                 Core board, evaluation and search modules
  search.py             Negamax, quiescence and iterative deepening
  search_stats.py       Search instrumentation
  movegen.py            Move generation and legality probes
  nnue.py               NNUE loading and evaluation
  nnue_accumulator.py   Incremental accumulator updates
  see.py                Static exchange evaluation
  tt.py                 Transposition table
benchmarks/             Search benchmarks and comparison tools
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

The recursive search functions and root entry point currently do not use persistent Numba caching because earlier experiments encountered unresolved LLVM symbols when loading cached code. Investigating this issue, including possible iterative search alternatives, is planned. Further search heuristics, NNUE training, larger match experiments and automated testing are also planned.

See [ROADMAP.md](ROADMAP.md) for the development plan. Automated regression tests are configured in `.github/workflows/ci.yml`; the workflow runs on Windows for pushes and pull requests to `main`. Hosted CI is not used for performance comparisons.

## License

A project license has not yet been selected. No open-source license is implied by repository visibility. Third-party dependencies, training tools and any externally sourced data or model files retain their respective terms.
