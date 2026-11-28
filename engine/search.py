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
from .tt import (create_tt, new_generation, probe_tt, store_tt,
                 TT_EXACT, TT_LOWER, TT_UPPER, MATE_SCORE, MAX_PLY)

INF = 32000
MAX_MOVES = 256
PIECE_VALUE = np.array([100, 320, 330, 500, 900, 0], dtype=np.int32)


@njit(inline="always")
def _order_score(pieces, state, move, tt_move):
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
    return value


@njit(inline="always")
def _next_move(moves, ply, first, count, pieces, state, tt_move):
    """Select best remaining move in-place (no sorted-array allocations)."""
    best = first
    best_score = -999999
    for j in range(first, count):
        score = _order_score(pieces, state, moves[ply, j], tt_move)
        if score > best_score:
            best, best_score = j, score
    tmp = moves[ply, first]
    moves[ply, first] = moves[ply, best]
    moves[ply, best] = tmp
    return moves[ply, first]


@njit(inline="always")
def _advance_nnue(stack, ply, ft, pieces, state, move, undo):
    """Call after legal hashed make, using previous state saved by make_move."""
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
    rf = -1
    rt = -1
    if flag == M.KING_CASTLE:
        rf = 7 if side == WHITE else 63
        rt = 5 if side == WHITE else 61
    elif flag == M.QUEEN_CASTLE:
        rf = 0 if side == WHITE else 56
        rt = 3 if side == WHITE else 59
    update_accumulator_stack(stack, ply, ft, mover, fr, to,
                             captured, captured_sq, new_piece, rf, rt)


@njit(inline="always")
def _repeated(hashes, ply, halfmove):
    """Path repetition (root forward). Past-game history not included."""
    earliest = max(0, ply - halfmove)
    for i in range(ply - 2, earliest - 1, -2):
        if hashes[i] == hashes[ply]:
            return True
    return False


@njit
def _quiescence(pieces, occupancy, state, ply, alpha, beta, moves, undo,
                undo_hash, hash_key, hashes, acc, ft, out, out_bias, stats):
    stats[1] += 1
    side = state[SIDE]
    check = in_check(side, pieces, occupancy[BOTH])
    if ply >= MAX_PLY - 1:
        return evaluate_accumulators(acc[ply], side, out, out_bias)
    if state[HALFMOVE] >= 100 or _repeated(hashes, ply, state[HALFMOVE]):
        return 0

    if not check:
        stand = evaluate_accumulators(acc[ply], side, out, out_bias)
        stats[2] += 1
        if stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand

    count = generate_moves(pieces, occupancy, state, moves[ply])
    legal_any = False
    for i in range(count):
        move = _next_move(moves, ply, i, count, pieces, state, 0)
        # When not checked, search captures/promotions only. For correct
        # stalemate detection, test quiet moves for legality if needed.
        tactical = M.is_capture(move) or M.is_promotion(move)
        if not check and not tactical and legal_any:
            continue
        legal = make_move_hashed(pieces, occupancy, state, move,
                                 undo, undo_hash, hash_key, ply)
        if legal:
            legal_any = True
            if check or tactical:
                _advance_nnue(acc, ply, ft, pieces, state, move, undo)
                hashes[ply + 1] = hash_key[0]
                score = -_quiescence(pieces, occupancy, state, ply + 1,
                                    -beta, -alpha, moves, undo, undo_hash,
                                    hash_key, hashes, acc, ft, out, out_bias, stats)
                unmake_move_hashed(pieces, occupancy, state, move,
                                   undo, undo_hash, hash_key, ply)
                if score >= beta:
                    return score
                if score > alpha:
                    alpha = score
                continue
        unmake_move_hashed(pieces, occupancy, state, move,
                           undo, undo_hash, hash_key, ply)
    if not legal_any:
        return -MATE_SCORE + ply if check else 0
    return alpha


@njit
def _negamax(pieces, occupancy, state, depth, ply, alpha, beta,
             moves, undo, undo_hash, hash_key, hashes, acc, ft, out,
             out_bias, tt, stats):
    stats[0] += 1
    if ply >= MAX_PLY - 1:
        return evaluate_accumulators(acc[ply], state[SIDE], out, out_bias)
    if state[HALFMOVE] >= 100 or _repeated(hashes, ply, state[HALFMOVE]):
        return 0
    if depth <= 0:
        return _quiescence(pieces, occupancy, state, ply, alpha, beta,
                           moves, undo, undo_hash, hash_key, hashes,
                           acc, ft, out, out_bias, stats)

    alpha_orig = alpha
    found, cutoff, tt_score, tt_move, stored_depth, flag = probe_tt(
        tt, hash_key[0], depth, alpha, beta, ply)
    if found:
        stats[3] += 1
    if cutoff:
        stats[4] += 1
        return tt_score

    count = generate_moves(pieces, occupancy, state, moves[ply])
    legal_count = 0
    best = -INF
    best_move = 0
    for i in range(count):
        move = _next_move(moves, ply, i, count, pieces, state, tt_move)
        legal = make_move_hashed(pieces, occupancy, state, move,
                                 undo, undo_hash, hash_key, ply)
        if legal:
            legal_count += 1
            _advance_nnue(acc, ply, ft, pieces, state, move, undo)
            hashes[ply + 1] = hash_key[0]
            score = -_negamax(pieces, occupancy, state, depth - 1, ply + 1,
                              -beta, -alpha, moves, undo, undo_hash,
                              hash_key, hashes, acc, ft, out, out_bias, tt, stats)
            if score > best:
                best, best_move = score, int(move)
            if score > alpha:
                alpha = score
        unmake_move_hashed(pieces, occupancy, state, move,
                           undo, undo_hash, hash_key, ply)
        if legal and alpha >= beta:
            stats[5] += 1
            break
    if not legal_count:
        return -MATE_SCORE + ply if in_check(state[SIDE], pieces, occupancy[BOTH]) else 0
    bound = TT_UPPER if best <= alpha_orig else TT_LOWER if best >= beta else TT_EXACT
    store_tt(tt, hash_key[0], depth, best, bound, best_move, ply)
    return best


@njit
def _root(pieces, occupancy, state, depth, moves, undo, undo_hash,
          hash_key, hashes, acc, ft, out, out_bias, tt, stats):
    count = generate_moves(pieces, occupancy, state, moves[0])
    _, _, _, tt_move, _, _ = probe_tt(tt, hash_key[0], depth, -INF, INF, 0)
    best = -INF
    best_move = 0
    legal_count = 0
    alpha, beta = -INF, INF
    for i in range(count):
        move = _next_move(moves, 0, i, count, pieces, state, tt_move)
        legal = make_move_hashed(pieces, occupancy, state, move,
                                 undo, undo_hash, hash_key, 0)
        if legal:
            legal_count += 1
            _advance_nnue(acc, 0, ft, pieces, state, move, undo)
            hashes[1] = hash_key[0]
            score = -_negamax(pieces, occupancy, state, depth - 1, 1,
                              -beta, -alpha, moves, undo, undo_hash,
                              hash_key, hashes, acc, ft, out, out_bias, tt, stats)
            if score > best:
                best, best_move = score, int(move)
            if score > alpha:
                alpha = score
        unmake_move_hashed(pieces, occupancy, state, move,
                           undo, undo_hash, hash_key, 0)
    if legal_count == 0:
        return 0, (-MATE_SCORE if in_check(state[SIDE], pieces, occupancy[BOTH]) else 0)
    store_tt(tt, hash_key[0], depth, best, TT_EXACT, best_move, 0)
    return best_move, best


def move_to_uci(move):
    """Encoded move -> UCI coordinate string."""
    if not move:
        return "0000"
    fr, to = int(M.move_source(move)), int(M.move_target(move))
    sq = lambda n: "abcdefgh"[n & 7] + str(n // 8 + 1)
    promo = int(M.promotion_piece(move))
    return sq(fr) + sq(to) + ("" if not promo else " nbrq"[promo])


def search(fen=START_FEN, net_path=None, max_depth=4, tt_mb=32, verbose=True):
    """Fixed-depth iterative deepening. Score is STM centipawns, unless mate."""
    if max_depth < 1 or max_depth >= MAX_PLY - 2:
        raise ValueError(f"max_depth must be in [1, {MAX_PLY - 3}]")
    if net_path is None:
        net_path = Path(__file__).resolve().parents[1] / "nets" / "nnue_128_v1.bin"
    ft, bias, out, out_bias = load_nnue(net_path)
    pieces, occupancy, state = load_fen(fen)
    moves = np.empty((MAX_PLY, MAX_MOVES), dtype=np.uint16)
    undo = np.empty((MAX_PLY, 6), dtype=np.int32)
    undo_hash = np.empty(MAX_PLY, dtype=np.uint64)
    key = np.array([compute_hash(pieces, state[0], state[1], state[2])], dtype=np.uint64)
    hashes = np.zeros(MAX_PLY + 1, dtype=np.uint64)
    hashes[0] = key[0]
    acc = np.empty((MAX_PLY + 1, 2, HIDDEN), dtype=np.int32)
    refresh_accumulators(pieces, ft, bias, acc[0])
    tt = create_tt(tt_mb)
    stats = np.zeros(6, dtype=np.int64)
    result = {"bestmove": "0000", "move": 0, "score": 0, "depth": 0,
              "nodes": 0, "qnodes": 0, "time": 0.0}
    t0 = perf_counter()
    for depth in range(1, max_depth + 1):
        new_generation(tt)
        mv, score = _root(pieces, occupancy, state, depth, moves, undo,
                          undo_hash, key, hashes, acc, ft, out, out_bias, tt, stats)
        elapsed = perf_counter() - t0
        result.update(bestmove=move_to_uci(mv), move=int(mv), score=int(score),
                      depth=depth, nodes=int(stats[0]), qnodes=int(stats[1]), time=elapsed)
        if verbose:
            nodes = int(stats[0] + stats[1])
            print(f"depth {depth:2d}  best {result['bestmove']:5s}  score {score:+6d}  "
                  f"nodes {nodes:>10,d}  nps {int(nodes / elapsed):>10,d}  "
                  f"tt_hits {int(stats[3]):,}")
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
