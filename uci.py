"""UCI adapter for the current Numba NNUE engine.

Run: py uci.py
Only UCI messages are written to stdout. Diagnostics go to stderr.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from time import perf_counter

import numpy as np

from engine.board import CASTLING, EN_PASSANT, SIDE, START_FEN, board_to_fen, load_fen
from engine.deadline_watchdog import DeadlineWatchdog
from engine.make_move import make_move, unmake_move
from engine.movegen import generate_moves
from engine.nnue import load_nnue
from engine.search import MATE_SCORE, MAX_PLY, SearchContext, move_to_uci, search
from engine.time_manager import TimeManager, allocate_time
from engine.tt import clear_tt, create_tt
from engine.zobrist import compute_hash

ENGINE_NAME = "PyChess NNUE v17.0.0"
AUTHOR = "Empa2"
MAX_MOVES = 256


_stdout_lock = threading.Lock()


def send(message):
    """Write one complete UCI message without thread interleaving."""
    with _stdout_lock:
        sys.stdout.write(message + "\n")
        sys.stdout.flush()


def apply_uci_moves(fen: str, tokens: list[str]) -> tuple[str, tuple[int, ...]]:
    """Return final FEN and consecutive position keys, including the root.

    History starts at the supplied FEN; earlier positions are unknown.
    """
    pieces, occupancy, state = load_fen(fen)
    history = [int(compute_hash(pieces, state[SIDE], state[CASTLING], state[EN_PASSANT]))]
    moves = np.empty(MAX_MOVES, dtype=np.uint16)
    undo = np.empty((1, 6), dtype=np.int32)
    for uci in tokens:
        count = int(generate_moves(pieces, occupancy, state, moves))
        found = False
        for i in range(count):
            move = moves[i]
            if move_to_uci(move) != uci:
                continue
            legal = bool(make_move(pieces, occupancy, state, move, undo, 0))
            if legal:
                found = True
                break
            unmake_move(pieces, occupancy, state, move, undo, 0)
        if not found:
            raise ValueError(f"Illegal UCI move: {uci}")
        history.append(int(compute_hash(pieces, state[SIDE], state[CASTLING], state[EN_PASSANT])))
    return (board_to_fen(pieces, occupancy, state) if tokens else fen, tuple(history))


def first_legal_move(fen: str) -> str:
    """Used only if an interrupted search completes no iteration."""
    pieces, occupancy, state = load_fen(fen)
    moves = np.empty(MAX_MOVES, dtype=np.uint16)
    undo = np.empty((1, 6), dtype=np.int32)
    count = int(generate_moves(pieces, occupancy, state, moves))
    for i in range(count):
        move = moves[i]
        legal = bool(make_move(pieces, occupancy, state, move, undo, 0))
        unmake_move(pieces, occupancy, state, move, undo, 0)
        if legal:
            return move_to_uci(move)
    return "0000"


def parse_position(command: str) -> tuple[str, tuple[int, ...]]:
    tokens = command.split()[1:]
    if not tokens:
        raise ValueError("position requires startpos or fen")
    if tokens[0] == "startpos":
        fen = START_FEN
        rest = tokens[1:]
    elif tokens[0] == "fen":
        if len(tokens) < 7:
            raise ValueError("position fen requires six FEN fields")
        fen = " ".join(tokens[1:7])
        rest = tokens[7:]
    else:
        raise ValueError("position requires startpos or fen")
    if not rest:
        return apply_uci_moves(fen, [])
    if rest[0] != "moves":
        raise ValueError("Expected moves after position")
    return apply_uci_moves(fen, rest[1:])


def _go_params(command: str):
    tokens = command.split()[1:]
    params = {}
    for i, token in enumerate(tokens[:-1]):
        if token in ("depth", "movetime", "wtime", "btime", "winc", "binc", "movestogo", "nodes"):
            try:
                params[token] = int(tokens[i + 1])
            except ValueError:
                if token == "nodes":
                    raise ValueError("go nodes requires a positive integer")
                continue
    if "nodes" in tokens and ("nodes" not in params or not 1 <= params["nodes"] <= 2**63 - 1):
        raise ValueError("go nodes requires an integer in [1, 2**63 - 1]")
    return tokens, params


def parse_go_budget(command: str, fen: str):
    """Return depth, time budget and node limit for the UCI adapter."""
    tokens, params = _go_params(command)
    depth = max(1, min(params.get("depth", MAX_PLY - 3), MAX_PLY - 3))
    side = fen.split()[1]
    remaining = params.get("wtime" if side == "w" else "btime")
    increment = params.get("winc" if side == "w" else "binc", 0)
    budget = allocate_time(
        movetime=params.get("movetime"),
        infinite="infinite" in tokens,
        remaining=remaining,
        increment=increment,
        moves_to_go=params.get("movestogo", 30),
    )
    if (
        budget.hard is None
        and "infinite" not in tokens
        and "depth" not in params
        and "nodes" not in params
    ):
        depth = 6
    return depth, budget, params.get("nodes")


def parse_go(command: str, fen: str):
    """Compatibility API: depth and hard wall-clock budget in seconds."""
    depth, budget, _ = parse_go_budget(command, fen)
    return depth, budget.hard


class UCIEngine:
    def __init__(self):
        self.fen, self.position_history = parse_position("position startpos")
        self.net = str(Path(__file__).resolve().parent / "nets" / "nnue_128_v1.bin")
        self.nnue_weights = None
        self.hash_mb = 32
        self.transposition_table = None
        self.search_context = None
        self.stop_flag = None
        self.thread = None
        self.timer = None
        self.lock = threading.Lock()
        self.search_id = 0
        self.warmed_up = False
        self.adaptive_time = True

    def _get_nnue_weights(self):
        """Load lazily on the command thread, then retain the model."""
        if self.nnue_weights is None:
            self.nnue_weights = load_nnue(self.net)
        return self.nnue_weights

    def _get_transposition_table(self):
        """Allocate lazily; only the command thread may replace the table."""
        if self.transposition_table is None:
            self.transposition_table = create_tt(self.hash_mb)
        return self.transposition_table

    def _clear_transposition_table(self):
        if self.transposition_table is not None:
            clear_tt(self.transposition_table)

    def stop(self, join=False):
        if self.stop_flag is not None:
            self.stop_flag[0] = 1
        timer = self.timer
        if timer is not None:
            timer.cancel()
        if join:
            if self.thread is not None:
                self.thread.join()
            if timer is not None:
                timer.join()
            self.timer = None

    def start(self, command):
        started_at = perf_counter()
        self.stop(join=True)
        self.search_id += 1
        fen = self.fen
        position_history = self.position_history  # Immutable snapshot for worker.
        depth, budget, node_limit = parse_go_budget(command, fen)
        # Explicit limits retain the V17b.2 policy, including mixed commands.
        tokens, params = _go_params(command)
        adaptive = (
            self.adaptive_time
            and not any(k in params for k in ("depth", "nodes", "movetime"))
            and "infinite" not in tokens
        )
        manager = (
            TimeManager(budget, started_at=started_at, adaptive=adaptive)
            if budget.hard is not None
            else None
        )
        try:
            nnue_weights = self._get_nnue_weights()
            transposition_table = self._get_transposition_table()
            if self.search_context is None:
                self.search_context = SearchContext()
            search_context = self.search_context
        except Exception as exc:
            print(f"UCI search setup error: {exc}", file=sys.stderr, flush=True)
            send(f"bestmove {first_legal_move(fen)}")
            return
        flag = np.zeros(1, dtype=np.int32)
        self.stop_flag = flag

        def run():
            best = None
            reported_nodes = None

            def report(result):
                nonlocal best, reported_nodes
                best = result["bestmove"]
                st = result["stats"]
                reported_nodes = st.total_nodes
                score = int(result["score"])
                # TT mate scores have the usual mate distance convention.
                if abs(score) >= MATE_SCORE - MAX_PLY:
                    mate_plies = MATE_SCORE - abs(score)
                    mate_moves = (mate_plies + 1) // 2
                    score_text = f"mate {mate_moves if score > 0 else -mate_moves}"
                else:
                    score_text = f"cp {score}"
                pv = result.get("pv", ())
                pv_text = " pv " + " ".join(pv) if pv else ""
                send(
                    f"info depth {result['depth']} score {score_text} "
                    f"nodes {st.total_nodes} time {int(st.elapsed * 1000)} "
                    f"nps {st.nps}{pv_text}"
                )

            try:
                result = search(
                    fen=fen,
                    nnue_weights=nnue_weights,
                    max_depth=depth,
                    transposition_table=transposition_table,
                    search_context=search_context,
                    verbose=False,
                    stop_flag=flag,
                    on_depth=report,
                    position_history=position_history,
                    node_limit=node_limit,
                    time_manager=manager,
                    collect_pv=True,
                )
                if (node_limit is not None or manager is not None) and result is not None:
                    st = result["stats"]
                    if st.total_nodes != reported_nodes:
                        send(
                            f"info nodes {st.total_nodes} time {int(st.elapsed * 1000)} nps {st.nps}"
                        )
                    best = result["bestmove"]
                if best is None:
                    best = first_legal_move(fen)
                send(f"bestmove {best}")
            except Exception as exc:
                print(f"UCI search error: {exc}", file=sys.stderr, flush=True)
                send(f"bestmove {best or first_legal_move(fen)}")
            finally:
                if timer is not None:
                    timer.cancel()
                    timer.join()

        # A search runs in another thread. The JIT search kernels release the GIL.
        self.thread = threading.Thread(target=run, daemon=True)
        timer = None
        if manager is not None:
            delay = manager.remaining_hard()
            if delay <= 0:
                flag[0] = 1
            else:
                timer = DeadlineWatchdog(
                    manager.started_at + manager.budget.hard, lambda: flag.__setitem__(0, 1)
                )
                self.timer = timer
                timer.start()
        self.thread.start()

    def handle(self, command):
        parts = command.split()
        if not parts:
            return True
        op = parts[0]
        if op == "uci":
            send(f"id name {ENGINE_NAME}")
            send(f"id author {AUTHOR}")
            send("option name Hash type spin default 32 min 1 max 1024")
            send("option name Clear Hash type button")
            send("option name NNUEFile type string default nets/nnue_128_v1.bin")
            send("option name AdaptiveTime type check default true")
            send("uciok")
        elif op == "isready":
            if not self.warmed_up and not (self.thread is not None and self.thread.is_alive()):
                search(
                    fen=START_FEN,
                    nnue_weights=self._get_nnue_weights(),
                    max_depth=3,
                    tt_mb=1,
                    verbose=False,
                    collect_pv=True,
                )
                self.warmed_up = True

            send("readyok")
        elif op == "setoption":
            # UCI options may contain spaces in their values.
            raw = command[len("setoption") :].strip()
            if not raw.startswith("name "):
                return True
            name_part, _, value = raw[5:].partition(" value ")
            if name_part == "Hash":
                size = max(1, min(1024, int(value)))
                if size != self.hash_mb:
                    self.stop(join=True)
                    # Allocate lazily on the next go, not while a worker owns it.
                    self.transposition_table = None
                    self.hash_mb = size
            elif name_part == "AdaptiveTime":
                if value.lower() not in ("true", "false"):
                    raise ValueError("AdaptiveTime must be true or false")
                # Applies to the next go; an active manager owns its policy.
                self.adaptive_time = value.lower() == "true"
            elif name_part == "Clear Hash":
                self.stop(join=True)
                self._clear_transposition_table()
            elif name_part == "NNUEFile" and value:
                path = Path(value)
                path = path if path.is_absolute() else Path.cwd() / path
                # Validate before replacing the current model. A failed load
                # leaves the previous model, path and warmup state intact.
                self.stop(join=True)
                weights = load_nnue(path)
                self.net = str(path)
                self.nnue_weights = weights
                self.warmed_up = False
                self._clear_transposition_table()
        elif op == "ucinewgame":
            self.stop(join=True)
            self._clear_transposition_table()
            self.fen, self.position_history = parse_position("position startpos")
        elif op == "position":
            self.stop(join=True)
            self.fen, self.position_history = parse_position(command)
        elif op == "go":
            self.start(command)
        elif op == "stop":
            self.stop()
        elif op == "quit":
            self.stop(join=True)
            return False
        return True


def main():
    engine = UCIEngine()
    for line in sys.stdin:
        try:
            if not engine.handle(line.strip()):
                break
        except Exception as exc:
            # UCI stdout must contain only protocol messages.
            print(f"UCI command error: {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
