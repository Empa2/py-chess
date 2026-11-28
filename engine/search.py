"""First complete fixed-depth NNUE search for the existing Numba engine.

Usage: python -m engine.search --depth 4 --net ../nets/nnue_128_v1.bin
No clock/stop/UCI yet. TT is shared between iterative-deepening passes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit

from .board import load_fen, START_FEN, SIDE, HALFMOVE, get_piece_at
from .constants import WHITE, BOTH
from . import move as M
from .movegen import generate_moves, in_check
from .zobrist import compute_hash, make_move_hashed, unmake_move_hashed
from .nnue import HIDDEN, load_nnue, refresh_accumulators, evaluate_accumulators
from .nnue_accumulator import update_accumulator_stack
from .search_stats import (
    NODES, QNODES, EVAL_CALLS, TT_PROBES, TT_HITS, TT_CUTOFFS,
    BETA_CUTOFFS, FIRST_MOVE_CUTOFFS, LEGAL_MOVES_SEARCHED,
    PVS_NULL_WINDOW_SEARCHES, PVS_RESEARCHES,
    ASPIRATION_FAIL_LOW, ASPIRATION_FAIL_HIGH,
    ASPIRATION_RESEARCHES, ASPIRATION_ROOT_SEARCHES,
    Q_STAND_PAT_CUTOFFS, Q_BETA_CUTOFFS,
    QUIET_BETA_CUTOFFS, KILLER_BETA_CUTOFFS, HISTORY_BETA_CUTOFFS,
    create_stats, get_stats,
)
from .tt import (
    create_tt,
    new_generation,
    probe_tt,
    store_tt,
    TT_EXACT,
    TT_LOWER,
    TT_UPPER,
    MATE_SCORE,
    MAX_PLY,
)

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
INF = 32000
STOP_CHECK_MASK = 1023  # Poll the shared stop flag every 1024 nodes
MAX_MOVES = 256
PIECE_VALUE = np.array([100, 320, 330, 500, 900, 0], dtype=np.int32)
HISTORY_MAX = 4096  # Prevent unbounded growth; history scores remain below killers.
ASPIRATION_DELTA = 35  # Initial root window in centipawns (depth >= 2).


# -----------------------------------------------------------------------------
# Move ordering: TT move, captures (MVV-LVA), promotions
# -----------------------------------------------------------------------------
@njit(inline="always")
def _order_score(pieces, state, move, tt_move, killers, ply, use_killers, history):
    # Reuse the best move found by an earlier TT search first.
    if int(move) == tt_move:
        return 100000

    flag = M.move_flag(move)
    value = 0
    if M.is_capture(move):
        target = M.move_target(move)
        victim = get_piece_at(pieces, target)
        if flag == M.EN_PASSANT:
            victim = 0  # a pawn
        attacker = get_piece_at(pieces, M.move_source(move))
        if victim >= 0 and attacker >= 0:
            value += 10000 + 10 * PIECE_VALUE[victim % 6] - PIECE_VALUE[attacker % 6]
    if M.is_promotion(move):
        value += 9000 + PIECE_VALUE[M.promotion_piece(move)]
    # Killer moves are quiet moves that caused a beta cutoff at the same ply.
    # All captures and promotions retain their original higher priority.
    if use_killers and not M.is_capture(move) and not M.is_promotion(move):
        if int(move) == int(killers[ply, 0]):
            return 8000
        if int(move) == int(killers[ply, 1]):
            return 7000
        # Learned ordering for non-killer quiet moves, independent of ply.
        fr = M.move_source(move)
        to = M.move_target(move)
        return int(history[state[SIDE], fr, to])
    return value


@njit(inline="always")
def _next_move(moves, ply, first, count, pieces, state, tt_move, killers, use_killers, history):
    """Select best remaining move in-place (no sorted-array allocations)."""
    # Selection ordering: swap the best remaining move into the current slot.
    best = first
    best_score = -999999
    for j in range(first, count):
        score = _order_score(pieces, state, moves[ply, j], tt_move, killers, ply, use_killers, history)
        if score > best_score:
            best, best_score = j, score
    tmp = moves[ply, first]
    moves[ply, first] = moves[ply, best]
    moves[ply, best] = tmp
    return moves[ply, first]


# -----------------------------------------------------------------------------
# Incremental NNUE: transfer the current accumulator to the child ply
# -----------------------------------------------------------------------------
@njit(inline="always")
def _advance_nnue(stack, ply, ft, pieces, state, move, undo):
    """Call after legal hashed make, using previous state saved by make_move."""
    # Decode move details. The original side and captured piece are in undo.
    side = undo[ply, 1]
    fr = M.move_source(move)
    to = M.move_target(move)
    flag = M.move_flag(move)
    promo = M.promotion_piece(move)
    new_piece = side * 6 + promo if promo else -1
    mover = side * 6 if promo else get_piece_at(pieces, to)
    if flag == M.KING_CASTLE or flag == M.QUEEN_CASTLE:
        mover = side * 6 + 5
    captured = undo[ply, 0]
    captured_sq = to
    if flag == M.EN_PASSANT:
        captured_sq = to - 8 if side == WHITE else to + 8
    # Rook squares are used only for castling; -1 means no rook move.
    rf = -1
    rt = -1
    if flag == M.KING_CASTLE:
        rf = 7 if side == WHITE else 63
        rt = 5 if side == WHITE else 61
    elif flag == M.QUEEN_CASTLE:
        rf = 0 if side == WHITE else 56
        rt = 3 if side == WHITE else 59
    update_accumulator_stack(
        stack, ply, ft, mover, fr, to,
        captured, captured_sq, new_piece, rf, rt,
    )


# -----------------------------------------------------------------------------
# Repetition along the current search path
# -----------------------------------------------------------------------------
@njit(inline="always")
def _repeated(hashes, ply, halfmove):
    """Path repetition (root forward). Past-game history not included."""
    earliest = max(0, ply - halfmove)
    for i in range(ply - 2, earliest - 1, -2):
        if hashes[i] == hashes[ply]:
            return True
    return False


# -----------------------------------------------------------------------------
# Quiescence search: extend tactical positions past depth zero
# -----------------------------------------------------------------------------
@njit(nogil=True)
def _quiescence(pieces, occupancy, state, ply, alpha, beta, moves, undo,
                undo_hash, hash_key, hashes, acc, ft, out, out_bias, stats, stop_flag, killers, history):
    stats[QNODES] += 1
    if (stats[QNODES] & STOP_CHECK_MASK) == 0 and stop_flag[0]:
        return 0
    side = state[SIDE]
    check = in_check(side, pieces, occupancy[BOTH])
    if ply >= MAX_PLY - 1:
        stats[EVAL_CALLS] += 1
        return evaluate_accumulators(acc[ply], side, out, out_bias)
    if state[HALFMOVE] >= 100 or _repeated(hashes, ply, state[HALFMOVE]):
        return 0

    # Stand-pat evaluation is only allowed when the king is not in check.
    if not check:
        stand = evaluate_accumulators(acc[ply], side, out, out_bias)
        stats[EVAL_CALLS] += 1
        if stand >= beta:
            stats[Q_STAND_PAT_CUTOFFS] += 1
            return stand
        if stand > alpha:
            alpha = stand

    count = generate_moves(pieces, occupancy, state, moves[ply])
    legal_any = False
    for i in range(count):
        move = _next_move(moves, ply, i, count, pieces, state, 0, killers, False, history)
        # When not checked, search captures/promotions only. For correct
        # stalemate detection, test quiet moves for legality if needed.
        tactical = M.is_capture(move) or M.is_promotion(move)
        if not check and not tactical and legal_any:
            continue
        legal = make_move_hashed(
            pieces, occupancy, state, move,
            undo, undo_hash, hash_key, ply,
        )
        if legal:
            legal_any = True
            if check or tactical:
                _advance_nnue(acc, ply, ft, pieces, state, move, undo)
                hashes[ply + 1] = hash_key[0]
                score = -_quiescence(
                    pieces, occupancy, state, ply + 1,
                    -beta, -alpha, moves, undo, undo_hash,
                    hash_key, hashes, acc, ft, out, out_bias, stats, stop_flag, killers, history,
                )
                unmake_move_hashed(
                    pieces, occupancy, state, move,
                    undo, undo_hash, hash_key, ply,
                )
                if stop_flag[0]:
                    return 0
                if score >= beta:
                    stats[Q_BETA_CUTOFFS] += 1
                    return score
                if score > alpha:
                    alpha = score
                continue
        unmake_move_hashed(
            pieces, occupancy, state, move,
            undo, undo_hash, hash_key, ply,
        )
        if stop_flag[0]:
            return 0
    if not legal_any:
        return -MATE_SCORE + ply if check else 0
    return alpha


# -----------------------------------------------------------------------------
# Main alpha-beta / negamax search
# -----------------------------------------------------------------------------
@njit(nogil=True)
def _negamax(pieces, occupancy, state, depth, ply, alpha, beta,
             moves, undo, undo_hash, hash_key, hashes, acc, ft, out,
             out_bias, tt, stats, stop_flag, killers, history):
    stats[NODES] += 1
    if (stats[NODES] & STOP_CHECK_MASK) == 0 and stop_flag[0]:
        return 0
    if ply >= MAX_PLY - 1:
        stats[EVAL_CALLS] += 1
        return evaluate_accumulators(acc[ply], state[SIDE], out, out_bias)
    if state[HALFMOVE] >= 100 or _repeated(hashes, ply, state[HALFMOVE]):
        return 0
    if depth <= 0:
        return _quiescence(
            pieces, occupancy, state, ply, alpha, beta,
            moves, undo, undo_hash, hash_key, hashes,
            acc, ft, out, out_bias, stats, stop_flag, killers, history,
        )

    # TT can provide both a cutoff and a move to search first.
    alpha_orig = alpha
    stats[TT_PROBES] += 1
    found, cutoff, tt_score, tt_move, stored_depth, flag = probe_tt(
        tt, hash_key[0], depth, alpha, beta, ply)
    if found:
        stats[TT_HITS] += 1
    if cutoff:
        stats[TT_CUTOFFS] += 1
        return tt_score

    # Explore pseudolegal moves, undoing even moves found illegal.
    count = generate_moves(pieces, occupancy, state, moves[ply])
    legal_count = 0
    best = -INF
    best_move = 0
    for i in range(count):
        move = _next_move(moves, ply, i, count, pieces, state, tt_move, killers, True, history)
        legal = make_move_hashed(
            pieces, occupancy, state, move,
            undo, undo_hash, hash_key, ply,
        )
        if legal:
            legal_count += 1
            stats[LEGAL_MOVES_SEARCHED] += 1
            _advance_nnue(acc, ply, ft, pieces, state, move, undo)
            hashes[ply + 1] = hash_key[0]
            if legal_count == 1:
                # First legal move: full alpha-beta window.
                score = -_negamax(
                    pieces, occupancy, state, depth - 1, ply + 1,
                    -beta, -alpha, moves, undo, undo_hash,
                    hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history,
                )
            else:
                # PVS: test later moves with a null window first.
                stats[PVS_NULL_WINDOW_SEARCHES] += 1
                score = -_negamax(
                    pieces, occupancy, state, depth - 1, ply + 1,
                    -alpha - 1, -alpha, moves, undo, undo_hash,
                    hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history,
                )
                # A move improving alpha but not failing high needs an exact re-search.
                if not stop_flag[0] and alpha < score < beta:
                    stats[PVS_RESEARCHES] += 1
                    score = -_negamax(
                        pieces, occupancy, state, depth - 1, ply + 1,
                        -beta, -alpha, moves, undo, undo_hash,
                        hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history,
                    )
            if score > best:
                best, best_move = score, int(move)
            if score > alpha:
                alpha = score
        unmake_move_hashed(
            pieces, occupancy, state, move,
            undo, undo_hash, hash_key, ply,
        )
        if stop_flag[0]:
            return 0
        if legal and alpha >= beta:
            stats[BETA_CUTOFFS] += 1
            if legal_count == 1:
                stats[FIRST_MOVE_CUTOFFS] += 1
            # Count existing move-ordering categories BEFORE updating killers/history.
            if not M.is_capture(move) and not M.is_promotion(move):
                stats[QUIET_BETA_CUTOFFS] += 1
                if int(move) == int(killers[ply, 0]) or int(move) == int(killers[ply, 1]):
                    stats[KILLER_BETA_CUTOFFS] += 1
                elif history[state[SIDE], M.move_source(move), M.move_target(move)] > 0:
                    stats[HISTORY_BETA_CUTOFFS] += 1
            # Retain two most recent distinct quiet cutoff moves for this ply.
            if not M.is_capture(move) and not M.is_promotion(move):
                if int(killers[ply, 0]) != int(move):
                    killers[ply, 1] = killers[ply, 0]
                    killers[ply, 0] = move
                # Depth-squared bonus: deeper cutoffs carry more information.
                # Saturate to keep ordering priority below the killer scores.
                fr = M.move_source(move)
                to = M.move_target(move)
                side = state[SIDE]
                history[side, fr, to] = min(
                    HISTORY_MAX, history[side, fr, to] + depth * depth
                )
            break
    if not legal_count:
        return -MATE_SCORE + ply if in_check(state[SIDE], pieces, occupancy[BOTH]) else 0
    bound = (
        TT_UPPER if best <= alpha_orig
        else TT_LOWER if best >= beta
        else TT_EXACT
    )
    store_tt(tt, hash_key[0], depth, best, bound, best_move, ply)
    return best


# -----------------------------------------------------------------------------
# Root search: returns both best move and evaluation
# -----------------------------------------------------------------------------
@njit(nogil=True)
def _root(pieces, occupancy, state, depth, alpha, beta, moves, undo, undo_hash,
          hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history):
    count = generate_moves(pieces, occupancy, state, moves[0])
    _, _, _, tt_move, _, _ = probe_tt(tt, hash_key[0], depth, alpha, beta, 0)
    alpha_orig = alpha
    best = -INF
    best_move = 0
    legal_count = 0
    for i in range(count):
        move = _next_move(moves, 0, i, count, pieces, state, tt_move, killers, True, history)
        legal = make_move_hashed(pieces, occupancy, state, move,
                                 undo, undo_hash, hash_key, 0)
        if legal:
            legal_count += 1
            _advance_nnue(acc, 0, ft, pieces, state, move, undo)
            hashes[1] = hash_key[0]
            if legal_count == 1:
                score = -_negamax(pieces, occupancy, state, depth - 1, 1,
                                  -beta, -alpha, moves, undo, undo_hash,
                                  hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history)
            else:
                stats[PVS_NULL_WINDOW_SEARCHES] += 1
                score = -_negamax(pieces, occupancy, state, depth - 1, 1,
                                  -alpha - 1, -alpha, moves, undo, undo_hash,
                                  hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history)
                if not stop_flag[0] and alpha < score < beta:
                    stats[PVS_RESEARCHES] += 1
                    score = -_negamax(pieces, occupancy, state, depth - 1, 1,
                                      -beta, -alpha, moves, undo, undo_hash,
                                      hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history)
            if score > best:
                best, best_move = score, int(move)
            if score > alpha:
                alpha = score
        unmake_move_hashed(pieces, occupancy, state, move,
                           undo, undo_hash, hash_key, 0)
        if stop_flag[0]:
            return 0, 0
        if legal and alpha >= beta:
            break  # Root fail-high: retry with a wider window.
    if legal_count == 0:
        return 0, (
            -MATE_SCORE if in_check(state[SIDE], pieces, occupancy[BOTH]) else 0
        )
    bound = (
        TT_UPPER if best <= alpha_orig
        else TT_LOWER if best >= beta
        else TT_EXACT
    )
    store_tt(tt, hash_key[0], depth, best, bound, best_move, 0)
    return best_move, best


def move_to_uci(move):
    """Encoded move -> UCI coordinate string."""
    if not move:
        return "0000"
    fr, to = int(M.move_source(move)), int(M.move_target(move))
    sq = lambda n: "abcdefgh"[n & 7] + str(n // 8 + 1)
    promo = int(M.promotion_piece(move))
    return sq(fr) + sq(to) + ("" if not promo else " nbrq"[promo])


# -----------------------------------------------------------------------------
# Public interface: iterative deepening and reporting
# -----------------------------------------------------------------------------
def search(fen=START_FEN, net_path=None, max_depth=4, tt_mb=32, verbose=True,
           stop_flag=None, on_depth=None):
    """Fixed-depth iterative deepening. Score is STM centipawns, unless mate."""
    # UCI passes a shared int32[1] stop flag; default is never stopped.
    if stop_flag is None:
        stop_flag = np.zeros(1, dtype=np.int32)
    # Validate parameters before loading the model and allocating stacks.
    if max_depth < 1 or max_depth >= MAX_PLY - 2:
        raise ValueError(f"max_depth must be in [1, {MAX_PLY - 3}]")
    if net_path is None:
        net_path = Path(__file__).resolve().parents[1] / "nets" / "nnue_128_v1.bin"
    # Load the network and create the starting position.
    ft, bias, out, out_bias = load_nnue(net_path)
    pieces, occupancy, state = load_fen(fen)

    # Preallocate all per-ply storage once (Numba-friendly).
    moves = np.empty((MAX_PLY, MAX_MOVES), dtype=np.uint16)
    undo = np.empty((MAX_PLY, 6), dtype=np.int32)
    undo_hash = np.empty(MAX_PLY, dtype=np.uint64)
    key = np.array(
        [compute_hash(pieces, state[0], state[1], state[2])],
        dtype=np.uint64,
    )
    hashes = np.zeros(MAX_PLY + 1, dtype=np.uint64)
    hashes[0] = key[0]
    acc = np.empty((MAX_PLY + 1, 2, HIDDEN), dtype=np.int32)
    refresh_accumulators(pieces, ft, bias, acc[0])

    # Keep TT across all depths in iterative deepening.
    tt = create_tt(tt_mb)
    stats = create_stats()
    killers = np.zeros((MAX_PLY, 2), dtype=np.uint16)
    history = np.zeros((2, 64, 64), dtype=np.int32)
    result = {
        "bestmove": "0000",
        "move": 0,
        "score": 0,
        "depth": 0,
        "nodes": 0,
        "qnodes": 0,
        "time": 0.0,
    }
    t0 = perf_counter()
    for depth in range(1, max_depth + 1):
        if stop_flag[0]:
            break
        new_generation(tt)
        # A full window at depth 1, then a narrow window around the last
        # completed score. Never center a window on a mate score.
        previous_score = result["score"]
        use_aspiration = depth >= 2 and abs(previous_score) < MATE_SCORE - MAX_PLY
        delta = ASPIRATION_DELTA
        if use_aspiration:
            alpha = max(-INF, previous_score - delta)
            beta = min(INF, previous_score + delta)
        else:
            alpha, beta = -INF, INF

        # Retry the SAME depth on fail-low / fail-high. Keep TT, history,
        # killers and statistics across retries; only a successful, fully
        # resolved search is reported via on_depth / UCI.
        while True:
            stats[ASPIRATION_ROOT_SEARCHES] += 1
            mv, score = _root(
                pieces, occupancy, state, depth, alpha, beta, moves, undo,
                undo_hash, key, hashes, acc, ft, out, out_bias, tt, stats,
                stop_flag, killers, history,
            )
            if stop_flag[0]:
                break
            if score <= alpha and alpha > -INF:
                stats[ASPIRATION_FAIL_LOW] += 1
                stats[ASPIRATION_RESEARCHES] += 1
                delta *= 2
                alpha = max(-INF, previous_score - delta)
            elif score >= beta and beta < INF:
                stats[ASPIRATION_FAIL_HIGH] += 1
                stats[ASPIRATION_RESEARCHES] += 1
                delta *= 2
                beta = min(INF, previous_score + delta)
            else:
                break  # Exact root score (or terminal full-window bound).
        if stop_flag[0]:
            break  # Discard interrupted iteration and all its retries.
        elapsed = perf_counter() - t0
        snapshot = get_stats(stats, depth, elapsed)
        result.update(
            bestmove=move_to_uci(mv),
            move=int(mv),
            score=int(score),
            depth=depth,
            nodes=snapshot.nodes,
            qnodes=snapshot.qnodes,
            time=elapsed,
            stats=snapshot,
        )
        if verbose:
            nodes = snapshot.total_nodes
            print(
                f"depth {depth:2d}  best {result['bestmove']:5s}  score {score:+6d}  "
                f"nodes {nodes:>10,d}  nps {int(nodes / elapsed):>10,d}  "
                f"tt_hits {snapshot.tt_hits:,}"
            )
        if on_depth is not None:
            on_depth(result.copy())
        if mv == 0 or abs(score) >= MATE_SCORE - MAX_PLY:
            break
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fen", default=START_FEN)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--net", default=None)
    parser.add_argument("--tt-mb", type=float, default=32)
    args = parser.parse_args()
    print(search(args.fen, args.net, args.depth, args.tt_mb))
