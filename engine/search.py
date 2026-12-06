"""First complete fixed-depth NNUE search for the existing Numba engine.

Usage: python -m engine.search --depth 4 --net ../nets/nnue_128_v1.bin
No clock/stop/UCI yet. TT is shared between iterative-deepening passes.
"""
from __future__ import annotations

import argparse
from operator import index
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit

from .board import load_fen, START_FEN, SIDE, HALFMOVE, EN_PASSANT, CASTLING, get_piece_at
from .constants import WHITE, BOTH
from .bitboard import pop_count
from .see import see
from . import move as M
from .movegen import generate_tactical_compact, generate_tactical_moves, generate_moves, in_check, has_legal_noncastle_move
from .make_move import make_move, unmake_move
from .zobrist import compute_hash, make_move_hashed, unmake_move_hashed
from .nnue import HIDDEN, load_nnue, refresh_accumulators, evaluate_accumulators
from .nnue_accumulator import update_accumulator_stack
from .rules import (is_basic_dead_position, repetition_count,
                    FIFTY_MOVE_CLAIM, SEVENTY_FIVE_MOVE_AUTO,
                    THREEFOLD_CLAIM, FIVEFOLD_AUTO)
from .search_stats import (
    NODES, QNODES, EVAL_CALLS, TT_PROBES, TT_HITS, TT_CUTOFFS,
    BETA_CUTOFFS, FIRST_MOVE_CUTOFFS, LEGAL_MOVES_SEARCHED,
    PVS_NULL_WINDOW_SEARCHES, PVS_RESEARCHES,
    ASPIRATION_FAIL_LOW, ASPIRATION_FAIL_HIGH,
    ASPIRATION_RESEARCHES, ASPIRATION_ROOT_SEARCHES,
    Q_STAND_PAT_CUTOFFS, Q_BETA_CUTOFFS,
    QUIET_BETA_CUTOFFS, KILLER_BETA_CUTOFFS, HISTORY_BETA_CUTOFFS,
    Q_DELTA_ELIGIBLE, Q_DELTA_MARGIN_FAIL, Q_DELTA_CHECK_EXEMPT, Q_DELTA_PRUNED,
    NMP_ATTEMPTS, NMP_SKIPPED_MATERIAL, NMP_SKIPPED_STATIC,
    NMP_FAIL_HIGH, NMP_VERIFICATIONS, NMP_VERIFICATION_REJECTS, NMP_CUTOFFS,
    LMR_ELIGIBLE, LMR_REDUCTIONS, LMR_FAIL_LOW, LMR_RESEARCHES,
    LMR_RESEARCH_FAIL_HIGH, LMR_RESEARCH_REJECTS, LMR_SKIPPED_CHECK,
    LMR_SKIPPED_TACTICAL, LMR_SKIPPED_PRIORITY,
    LMR_REDUCTION_1, LMR_REDUCTION_2,
    Q_SEE_ELIGIBLE, Q_SEE_BELOW, Q_SEE_CHECK_EXEMPT, Q_SEE_ENDGAME_EXEMPT, Q_SEE_PRUNED,
    RFP_ATTEMPTS, RFP_CUTOFFS, RFP_SKIPPED_MATERIAL, RFP_STALEMATES,
    FP_ATTEMPTS, FP_ELIGIBLE, FP_CHECK_EXEMPT, FP_PRUNED,
    NODE_LIMIT, create_stats, get_stats,
)
from .pv import extract_pv
from .tt import (
    create_tt,
    new_generation,
    prepare_tt_for_search,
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
SEE_UNCOMPUTED = -2147483648  # Per-node capture ordering cache sentinel
PIECE_VALUE = np.array([100, 320, 330, 500, 900, 0], dtype=np.int32)
HISTORY_MAX = 4096  # Signed scores stay in [-4096, 4096], below killer priority.
HISTORY_MALUS_DIVISOR = 2  # Conservative penalty: half of the cutoff bonus.
ASPIRATION_DELTA = 75  # Initial root window in centipawns (depth >= 2). testa 35, 50 och 75

# Temporary profiling switches (all enabled by default).
CHECK_MATERIAL = 1
CHECK_REPETITION = 2
CHECK_STALEMATE = 4
CHECK_DELTA = 8
CHECK_NMP = 16
CHECK_LMR = 32
CHECK_LMR_DYNAMIC = 64  # Internal switch; no effect unless CHECK_LMR is enabled.
CHECK_SEE = 128
CHECK_RFP = 256
CHECK_FP = 512
FUTILITY_MARGIN = 150
FUTILITY_MAX_DEPTH = 1
# Two low bits hold depth (1..3); remaining bits hold margin (0..10000).
FUTILITY_CONFIG = (FUTILITY_MARGIN << 2) | FUTILITY_MAX_DEPTH
RFP_MARGIN = 120
RFP_MAX_DEPTH = 3
SEE_PRUNING_MARGIN = -100
SEE_ENDGAME_MAX_PIECES = 8
LMR_MIN_DEPTH = 3
LMR_MIN_MOVES = 4  # Reduce starting with the fourth legal move.
LMR_REDUCTION = 1  # Static V8 baseline.
LMR_DEEP_DEPTH = 6
LMR_DEEP_MOVES = 8
LMR_DEEPER_LATE_MOVES = 12  # At depth 5, reduce 2 plies only from move 12.
NMP_REDUCTION = 2
NMP_MIN_DEPTH = 3
NMP_VERIFY_DEPTH = 6
NMP_ENDGAME_GUARD = True  # Skip NMP if either side has at most 1 rook + 1 minor and no queen.
DELTA_MARGIN = 200  # Centipawns. Experimental; adjust only after benchmarking.
ALL_CHECKS = CHECK_MATERIAL | CHECK_REPETITION | CHECK_STALEMATE | CHECK_DELTA | CHECK_NMP | CHECK_LMR | CHECK_SEE



# -----------------------------------------------------------------------------
# Move ordering: TT move, captures (MVV-LVA), promotions
# -----------------------------------------------------------------------------
@njit(inline="always")
def _order_score(pieces, state, move, tt_move, killers, ply, use_killers, history, exchange):
    # Reuse the best move found by an earlier TT search first.
    if int(move) == tt_move:
        return 100000

    flag = M.move_flag(move)
    value = 0
    if M.is_capture(move):
        if use_killers:
            # V10.3: generated captures have a valid mover and victim.
            # SEE is already cached by _next_move; no extra piece lookup.
            if exchange >= 0:
                value += 10000 + exchange
            else:
                value -= 10000 - exchange
        else:
            # Preserve quiescence MVV-LVA and tactical-first ordering.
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
def _next_move(moves, ply, first, count, pieces, state, tt_move, killers,
               use_killers, history, see_cache):
    """Selection order; each capture's SEE is evaluated at most once per node.

    History and killer scores are recalculated as before because searches of
    earlier sibling moves can update those tables. Only SEE is memoized.
    Cache entries follow their corresponding moves when slots are swapped.
    """
    # V10.4: the TT move has absolute ordering priority. Find it before
    # scoring any other move; only select it if present in the generated list.
    # Keep the same swap as selection sort, including the SEE cache slot.
    if use_killers and first == 0 and tt_move != 0:
        for j in range(first, count):
            if int(moves[ply, j]) == tt_move:
                tmp = moves[ply, first]
                moves[ply, first] = moves[ply, j]
                moves[ply, j] = tmp
                cached = see_cache[ply, first]
                see_cache[ply, first] = see_cache[ply, j]
                see_cache[ply, j] = cached
                return moves[ply, first]

    best = first
    best_score = -999999
    for j in range(first, count):
        move = moves[ply, j]
        exchange = 0
        if use_killers and int(move) != tt_move and M.is_capture(move):
            exchange = see_cache[ply, j]
            if exchange == SEE_UNCOMPUTED:
                exchange = see(pieces, state, move)
                see_cache[ply, j] = exchange
        score = _order_score(pieces, state, move, tt_move, killers, ply,
                             use_killers, history, exchange)
        if score > best_score:
            best, best_score = j, score
    tmp = moves[ply, first]
    moves[ply, first] = moves[ply, best]
    moves[ply, best] = tmp
    cached = see_cache[ply, first]
    see_cache[ply, first] = see_cache[ply, best]
    see_cache[ply, best] = cached
    return moves[ply, first]


@njit(inline="always")
def _next_tactical(moves, slots, ply, first, count, pieces, state, killers, history):
    # Emulate full-list selection-sort swaps using original virtual slots.
    best = first
    best_score = -999999
    best_slot = MAX_MOVES
    displaced = -1
    for j in range(first, count):
        slot = slots[ply, j]
        if slot == first:
            displaced = j
        score = _order_score(pieces, state, moves[ply, j], 0, killers, ply,
                             False, history, 0)
        if score > best_score or (score == best_score and slot < best_slot):
            best, best_score, best_slot = j, score, slot
    if displaced >= 0 and displaced != best:
        slots[ply, displaced] = best_slot
    tmp = moves[ply, first]
    moves[ply, first] = moves[ply, best]
    moves[ply, best] = tmp
    slots[ply, best] = slots[ply, first]
    slots[ply, first] = first
    return moves[ply, first]


@njit(inline="always")
def _next_tactical_see(moves, scores, ply, first, count, pieces, state):
    """Order all tactical moves by SEE; never discard negative scores."""
    if count == 1:
        # No ordering decision; score is intentionally not computed.
        return moves[ply, first]
    if first == 0:
        # Cache SEE scores once per node.
        for j in range(count):
            scores[ply, j] = see(pieces, state, moves[ply, j])
    best = first
    for j in range(first + 1, count):
        if scores[ply, j] > scores[ply, best]:
            best = j
    tmp = moves[ply, first]
    moves[ply, first] = moves[ply, best]
    moves[ply, best] = tmp
    cached = scores[ply, first]
    scores[ply, first] = scores[ply, best]
    scores[ply, best] = cached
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
    if undo.shape[1] >= 7:
        mover = undo[ply, 6]
    else:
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
# Draw classification. Hashes are consecutive positions ending at offset+ply.
# Flags are checked before TT because repetition and clocks are path-dependent.
# -----------------------------------------------------------------------------
@njit(inline="always")
def _draw_info(pieces, state, hashes, offset, ply, checks=ALL_CHECKS):
    if (checks & CHECK_MATERIAL) and is_basic_dead_position(pieces):
        return 1, 0  # automatic, not claimable
    half = state[HALFMOVE]
    repetitions = 0
    if checks & CHECK_REPETITION:
        repetitions = repetition_count(hashes, offset + ply + 1, half)
    automatic = half >= 150 or repetitions >= 5
    claimable = half >= 100 or repetitions >= 3
    return automatic, claimable


@njit(inline="always")
def _has_legal_move(pieces, occupancy, state, ply, moves, undo,
                    undo_hash, hash_key):
    # V10.8: Ordinary legal moves can be proven without building a move
    # list or touching board, undo, hash or NNUE state. Keep the original
    # exhaustive probe as a conservative fallback (including castling).
    if has_legal_noncastle_move(pieces, occupancy, state):
        return True
    count = generate_moves(pieces, occupancy, state, moves[ply])
    for i in range(count):
        move = moves[ply, i]
        # V10.5: This probe never searches the child or reads its hash.
        # Always restore the board, including after an illegal move.
        legal = make_move(pieces, occupancy, state, move, undo, ply)
        unmake_move(pieces, occupancy, state, move, undo, ply)
        if legal:
            return True
    return False


# -----------------------------------------------------------------------------
# Quiescence search: extend tactical positions past depth zero
# -----------------------------------------------------------------------------
@njit(nogil=True)
def _quiescence_recursive(pieces, occupancy, state, ply, alpha, beta, moves, undo,
                undo_hash, hash_key, hashes, acc, ft, out, out_bias, stats, stop_flag, killers, history, see_cache, offset, checks, known_check, known_claimable, see_margin=SEE_PRUNING_MARGIN):
    stats[QNODES] += 1
    if (stats[QNODES] & STOP_CHECK_MASK) == 0 and stop_flag[0]:
        return 0
    side = state[SIDE]
    # V10.6: Negamax already checked this position at the horizon.
    # Recursive qsearch children pass -1 and compute fresh information.
    check = in_check(side, pieces, occupancy[BOTH]) if known_check < 0 else known_check != 0
    if ply >= MAX_PLY - 1:
        stats[EVAL_CALLS] += 1
        return evaluate_accumulators(acc[ply], side, out, out_bias)
    if known_check < 0:
        automatic, claimable = _draw_info(pieces, state, hashes, offset, ply, checks)
    else:
        # Automatic draws and claimable checkmates were resolved by negamax.
        automatic, claimable = False, known_claimable
    if automatic:
        if check and not _has_legal_move(pieces, occupancy, state, ply,
                                         moves, undo, undo_hash, hash_key):
            return -MATE_SCORE + ply
        return 0
    if claimable:
        # Claim is an optional action, except in an actual checkmate.
        if check and not _has_legal_move(pieces, occupancy, state, ply,
                                         moves, undo, undo_hash, hash_key):
            return -MATE_SCORE + ply
        if alpha < 0:
            alpha = 0
        if alpha >= beta:
            if not check and not _has_legal_move(pieces, occupancy, state, ply,
                                                 moves, undo, undo_hash, hash_key):
                return 0
            return 0

    # Stand-pat evaluation is only allowed when the king is not in check.
    if not check:
        stand = evaluate_accumulators(acc[ply], side, out, out_bias)
        stats[EVAL_CALLS] += 1
        if stand >= beta:
            # A stand-pat cutoff is invalid in stalemate. Verify that at
            # least one fully legal move exists before accepting the cutoff.
            if not (checks & CHECK_STALEMATE) or _has_legal_move(
                    pieces, occupancy, state, ply,
                    moves, undo, undo_hash, hash_key):
                stats[Q_STAND_PAT_CUTOFFS] += 1
                return stand
            return 0
        if stand > alpha:
            alpha = stand

    if check:
        count = generate_moves(pieces, occupancy, state, moves[ply])
    else:
        # V12.2: no virtual indices needed for SEE ordering.
        count = generate_tactical_compact(pieces, occupancy, state, moves[ply])
    legal_any = False
    # Ordinary captures always remove exactly one piece.
    see_endgame = -1
    for i in range(count):
        if check:
            move = _next_move(moves, ply, i, count, pieces, state, 0, killers, False, history, see_cache)
        else:
            move = _next_tactical_see(moves, see_cache, ply, i, count, pieces, state)
        capture = M.is_capture(move)
        promotion = M.is_promotion(move)
        tactical = capture or promotion
        ordinary_capture = not check and capture and not promotion
        en_passant = M.move_flag(move) == M.EN_PASSANT
        # Delta pruning uses the captured piece saved by make_move_hashed.
        delta_eligible = (ordinary_capture and (checks & CHECK_DELTA) != 0)
        # V13.1: keep special moves and mate-score windows intact.
        see_eligible = (ordinary_capture and (checks & CHECK_SEE) != 0
                        and not en_passant
                        and alpha > -MATE_SCORE + MAX_PLY
                        and beta < MATE_SCORE - MAX_PLY)
        exchange = 0
        if see_eligible:
            exchange = (see(pieces, state, move) if count == 1
                        else see_cache[ply, i])
        legal = make_move_hashed(
            pieces, occupancy, state, move,
            undo, undo_hash, hash_key, ply,
        )
        if legal:
            legal_any = True
            gives_check = -1
            if delta_eligible:
                # The undo entry records the original captured piece, including EP.
                victim = undo[ply, 0]
                victim_value = PIECE_VALUE[victim % 6] if victim >= 0 else 0
                stats[Q_DELTA_ELIGIBLE] += 1
                # Only prune a legal non-promotion capture in a node that is
                # not in check. Preserve all checks: checking captures are
                # searched even when the optimistic material bound fails.
                if stand + victim_value + DELTA_MARGIN < alpha:
                    stats[Q_DELTA_MARGIN_FAIL] += 1
                    gives_check = int(in_check(state[SIDE], pieces, occupancy[BOTH]))
                    if gives_check == 0:
                        stats[Q_DELTA_PRUNED] += 1
                        unmake_move_hashed(pieces, occupancy, state, move,
                                           undo, undo_hash, hash_key, ply)
                        if stop_flag[0]:
                            return 0
                        continue
                    stats[Q_DELTA_CHECK_EXEMPT] += 1
            # Delta pruning gets first refusal. Count only legal captures
            # that survived the existing delta test.
            if see_eligible:
                stats[Q_SEE_ELIGIBLE] += 1
                if exchange < see_margin:
                    stats[Q_SEE_BELOW] += 1
                    # One piece was captured: <= 7 remaining means <= 8
                    # before the move. Keep low-material endgames intact.
                    if see_endgame < 0:
                        see_endgame = int(pop_count(occupancy[BOTH]) <= SEE_ENDGAME_MAX_PIECES - 1)
                    if see_endgame != 0:
                        stats[Q_SEE_ENDGAME_EXEMPT] += 1
                    else:
                        if gives_check < 0:
                            gives_check = int(in_check(state[SIDE], pieces, occupancy[BOTH]))
                        if gives_check != 0:
                            stats[Q_SEE_CHECK_EXEMPT] += 1
                        else:
                            stats[Q_SEE_PRUNED] += 1
                            unmake_move_hashed(pieces, occupancy, state, move,
                                               undo, undo_hash, hash_key, ply)
                            if stop_flag[0]:
                                return 0
                            continue
            if check or tactical:
                _advance_nnue(acc, ply, ft, pieces, state, move, undo)
                hashes[offset + ply + 1] = hash_key[0]
                score = -_quiescence_recursive(
                    pieces, occupancy, state, ply + 1,
                    -beta, -alpha, moves, undo, undo_hash,
                    hash_key, hashes, acc, ft, out, out_bias, stats, stop_flag, killers, history, see_cache, offset, checks, -1, False, see_margin,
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
        if check:
            return -MATE_SCORE + ply
        if not _has_legal_move(pieces, occupancy, state, ply, moves, undo, undo_hash, hash_key):
            return 0
    return alpha


# Experimental explicit qsearch frames. Move, undo, SEE, hash and NNUE
# stacks remain shared with negamax and indexed by absolute ply.
Q_ENTER, Q_NEXT, Q_AFTER_CHILD, Q_EXIT = 0, 1, 2, 3
Q_STATE, Q_ALPHA, Q_BETA, Q_CHECK, Q_STAND, Q_COUNT, Q_INDEX, Q_LEGAL, Q_ENDGAME, Q_MOVE = range(10)
Q_FRAME_SIZE = 10


@njit(inline="always")
def _q_enter(pieces, occupancy, state, ply, alpha, beta, moves, undo,
             undo_hash, hash_key, hashes, acc, out, out_bias, stats, stop_flag,
             offset, checks, known_check, known_claimable):
    if stats[NODE_LIMIT] and stats[NODES] + stats[QNODES] >= stats[NODE_LIMIT]:
        stop_flag[0] = 1
        return True, 0, alpha, False, 0, 0
    stats[QNODES] += 1
    if (stats[QNODES] & STOP_CHECK_MASK) == 0 and stop_flag[0]:
        return True, 0, alpha, False, 0, 0
    side = state[SIDE]
    # V10.6: Negamax already checked this position at the horizon.
    # Recursive qsearch children pass -1 and compute fresh information.
    check = in_check(side, pieces, occupancy[BOTH]) if known_check < 0 else known_check != 0
    if ply >= MAX_PLY - 1:
        stats[EVAL_CALLS] += 1
        return True, evaluate_accumulators(acc[ply], side, out, out_bias), alpha, False, 0, 0
    if known_check < 0:
        automatic, claimable = _draw_info(pieces, state, hashes, offset, ply, checks)
    else:
        # Automatic draws and claimable checkmates were resolved by negamax.
        automatic, claimable = False, known_claimable
    if automatic:
        if check and not _has_legal_move(pieces, occupancy, state, ply,
                                         moves, undo, undo_hash, hash_key):
            return True, -MATE_SCORE + ply, alpha, False, 0, 0
        return True, 0, alpha, False, 0, 0
    if claimable:
        # Claim is an optional action, except in an actual checkmate.
        if check and not _has_legal_move(pieces, occupancy, state, ply,
                                         moves, undo, undo_hash, hash_key):
            return True, -MATE_SCORE + ply, alpha, False, 0, 0
        if alpha < 0:
            alpha = 0
        if alpha >= beta:
            if not check and not _has_legal_move(pieces, occupancy, state, ply,
                                                 moves, undo, undo_hash, hash_key):
                return True, 0, alpha, False, 0, 0
            return True, 0, alpha, False, 0, 0

    stand = 0
    # Stand-pat evaluation is only allowed when the king is not in check.
    if not check:
        stand = evaluate_accumulators(acc[ply], side, out, out_bias)
        stats[EVAL_CALLS] += 1
        if stand >= beta:
            # A stand-pat cutoff is invalid in stalemate. Verify that at
            # least one fully legal move exists before accepting the cutoff.
            if not (checks & CHECK_STALEMATE) or _has_legal_move(
                    pieces, occupancy, state, ply,
                    moves, undo, undo_hash, hash_key):
                stats[Q_STAND_PAT_CUTOFFS] += 1
                return True, stand, alpha, False, 0, 0
            return True, 0, alpha, False, 0, 0
        if stand > alpha:
            alpha = stand

    if check:
        count = generate_moves(pieces, occupancy, state, moves[ply])
    else:
        # V12.2: no virtual indices needed for SEE ordering.
        count = generate_tactical_compact(pieces, occupancy, state, moves[ply])
    return False, 0, alpha, check, stand, count


@njit(nogil=True, cache=True)
def _quiescence_iterative(pieces, occupancy, state, ply, alpha, beta, moves, undo,
                          undo_hash, hash_key, hashes, acc, ft, out, out_bias, stats,
                          stop_flag, killers, history, see_cache, offset, checks,
                          known_check, known_claimable, see_margin, qstack):
    root_ply = ply
    phase = Q_ENTER
    result = 0
    check = False
    stand = count = i = 0
    legal_found = False
    see_endgame = -1

    while True:
        if phase == Q_ENTER:
            terminal, result, alpha, check, stand, count = _q_enter(
                pieces, occupancy, state, ply, alpha, beta, moves, undo,
                undo_hash, hash_key, hashes, acc, out, out_bias, stats, stop_flag,
                offset, checks, known_check if ply == root_ply else -1,
                known_claimable if ply == root_ply else False,
            )
            if terminal:
                phase = Q_EXIT
            else:
                i = 0
                legal_found = False
                see_endgame = -1
                phase = Q_NEXT
            continue

        if phase == Q_EXIT:
            if ply == root_ply:
                return result
            ply -= 1
            alpha = qstack[ply, Q_ALPHA]
            beta = qstack[ply, Q_BETA]
            check = qstack[ply, Q_CHECK] != 0
            stand = qstack[ply, Q_STAND]
            count = qstack[ply, Q_COUNT]
            i = qstack[ply, Q_INDEX]
            legal_found = qstack[ply, Q_LEGAL] != 0
            see_endgame = qstack[ply, Q_ENDGAME]
            phase = Q_AFTER_CHILD
            continue

        if phase == Q_AFTER_CHILD:
            move = np.uint16(qstack[ply, Q_MOVE])
            unmake_move_hashed(pieces, occupancy, state, move,
                               undo, undo_hash, hash_key, ply)
            if stop_flag[0]:
                result = 0
                phase = Q_EXIT
            else:
                score = -result
                if score >= beta:
                    stats[Q_BETA_CUTOFFS] += 1
                    result = score
                    phase = Q_EXIT
                else:
                    if score > alpha:
                        alpha = score
                    phase = Q_NEXT
            continue

        # Q_NEXT: active node stays in locals until a child is searched.
        if i >= count:
            result = alpha
            if not legal_found:
                if check:
                    result = -MATE_SCORE + ply
                elif not _has_legal_move(pieces, occupancy, state, ply, moves,
                                         undo, undo_hash, hash_key):
                    result = 0
            phase = Q_EXIT
            continue
        if check:
            move = _next_move(moves, ply, i, count, pieces, state, 0, killers, False, history, see_cache)
        else:
            move = _next_tactical_see(moves, see_cache, ply, i, count, pieces, state)
        capture = M.is_capture(move)
        promotion = M.is_promotion(move)
        tactical = capture or promotion
        ordinary_capture = not check and capture and not promotion
        en_passant = M.move_flag(move) == M.EN_PASSANT
        # Delta pruning uses the captured piece saved by make_move_hashed.
        delta_eligible = (ordinary_capture and (checks & CHECK_DELTA) != 0)
        # V13.1: keep special moves and mate-score windows intact.
        see_eligible = (ordinary_capture and (checks & CHECK_SEE) != 0
                        and not en_passant
                        and alpha > -MATE_SCORE + MAX_PLY
                        and beta < MATE_SCORE - MAX_PLY)
        exchange = 0
        if see_eligible:
            exchange = (see(pieces, state, move) if count == 1
                        else see_cache[ply, i])
        i += 1
        legal = make_move_hashed(
            pieces, occupancy, state, move,
            undo, undo_hash, hash_key, ply,
        )
        if legal:
            legal_found = True
            gives_check = -1
            if delta_eligible:
                # The undo entry records the original captured piece, including EP.
                victim = undo[ply, 0]
                victim_value = PIECE_VALUE[victim % 6] if victim >= 0 else 0
                stats[Q_DELTA_ELIGIBLE] += 1
                # Only prune a legal non-promotion capture in a node that is
                # not in check. Preserve all checks: checking captures are
                # searched even when the optimistic material bound fails.
                if stand + victim_value + DELTA_MARGIN < alpha:
                    stats[Q_DELTA_MARGIN_FAIL] += 1
                    gives_check = int(in_check(state[SIDE], pieces, occupancy[BOTH]))
                    if gives_check == 0:
                        stats[Q_DELTA_PRUNED] += 1
                        unmake_move_hashed(pieces, occupancy, state, move,
                                           undo, undo_hash, hash_key, ply)
                        if stop_flag[0]:
                            result = 0
                            phase = Q_EXIT
                        continue
                    stats[Q_DELTA_CHECK_EXEMPT] += 1
            # Delta pruning gets first refusal. Count only legal captures
            # that survived the existing delta test.
            if see_eligible:
                stats[Q_SEE_ELIGIBLE] += 1
                if exchange < see_margin:
                    stats[Q_SEE_BELOW] += 1
                    # One piece was captured: <= 7 remaining means <= 8
                    # before the move. Keep low-material endgames intact.
                    if see_endgame < 0:
                        see_endgame = int(pop_count(occupancy[BOTH]) <= SEE_ENDGAME_MAX_PIECES - 1)
                    if see_endgame != 0:
                        stats[Q_SEE_ENDGAME_EXEMPT] += 1
                    else:
                        if gives_check < 0:
                            gives_check = int(in_check(state[SIDE], pieces, occupancy[BOTH]))
                        if gives_check != 0:
                            stats[Q_SEE_CHECK_EXEMPT] += 1
                        else:
                            stats[Q_SEE_PRUNED] += 1
                            unmake_move_hashed(pieces, occupancy, state, move,
                                               undo, undo_hash, hash_key, ply)
                            if stop_flag[0]:
                                result = 0
                                phase = Q_EXIT
                            continue
            if check or tactical:
                _advance_nnue(acc, ply, ft, pieces, state, move, undo)
                hashes[offset + ply + 1] = hash_key[0]
                # Save only suspended parent frames, not the active node.
                qstack[ply, Q_ALPHA] = alpha
                qstack[ply, Q_BETA] = beta
                qstack[ply, Q_CHECK] = check
                qstack[ply, Q_STAND] = stand
                qstack[ply, Q_COUNT] = count
                qstack[ply, Q_INDEX] = i
                qstack[ply, Q_LEGAL] = legal_found
                qstack[ply, Q_ENDGAME] = see_endgame
                qstack[ply, Q_MOVE] = move
                alpha, beta = -beta, -alpha
                phase = Q_ENTER
                ply += 1
                continue
        unmake_move_hashed(
            pieces, occupancy, state, move,
            undo, undo_hash, hash_key, ply,
        )
        if stop_flag[0]:
            result = 0
            phase = Q_EXIT


@njit(nogil=True, inline="always")
def _quiescence(pieces, occupancy, state, ply, alpha, beta, moves, undo,
                undo_hash, hash_key, hashes, acc, ft, out, out_bias, stats, stop_flag,
                killers, history, see_cache, offset, checks, known_check, known_claimable,
                see_margin=SEE_PRUNING_MARGIN, qstack=None):
    # Preserve the old direct-call API for focused tests. Normal search passes
    # a workspace allocated once, not once per horizon node.
    if qstack is None:
        qstack = np.empty((MAX_PLY, Q_FRAME_SIZE), dtype=np.int32)
    return _quiescence_iterative(
        pieces, occupancy, state, ply, alpha, beta, moves, undo, undo_hash,
        hash_key, hashes, acc, ft, out, out_bias, stats, stop_flag, killers,
        history, see_cache, offset, checks, known_check, known_claimable,
        see_margin, qstack,
    )


# -----------------------------------------------------------------------------
# Main alpha-beta / negamax search
# -----------------------------------------------------------------------------
@njit(inline="always")
def _rfp_material_ok(pieces, occupancy):
    if pop_count(occupancy[BOTH]) <= SEE_ENDGAME_MAX_PIECES:
        return False
    for color in range(2):
        base = 6 * color
        if (pieces[base + 4] == 0
                and pop_count(pieces[base + 3]) <= 1
                and pop_count(pieces[base + 1] | pieces[base + 2]) <= 1):
            return False
    return True


@njit(nogil=True)
def _negamax_recursive(pieces, occupancy, state, depth, ply, alpha, beta,
             moves, undo, undo_hash, hash_key, hashes, acc, ft, out,
             out_bias, tt, stats, stop_flag, killers, history, quiet_tried, see_cache, offset, checks, allow_null, see_margin=SEE_PRUNING_MARGIN, rfp_margin=RFP_MARGIN, rfp_max_depth=RFP_MAX_DEPTH, futility_config=FUTILITY_CONFIG, qstack=None):
    stats[NODES] += 1
    if (stats[NODES] & STOP_CHECK_MASK) == 0 and stop_flag[0]:
        return 0
    if ply >= MAX_PLY - 1:
        stats[EVAL_CALLS] += 1
        return evaluate_accumulators(acc[ply], state[SIDE], out, out_bias)
    check = in_check(state[SIDE], pieces, occupancy[BOTH])
    automatic, claimable = _draw_info(pieces, state, hashes, offset, ply, checks)
    if automatic:
        if check and not _has_legal_move(pieces, occupancy, state, ply,
                                         moves, undo, undo_hash, hash_key):
            return -MATE_SCORE + ply
        return 0
    if claimable and check and not _has_legal_move(
            pieces, occupancy, state, ply, moves, undo, undo_hash, hash_key):
        return -MATE_SCORE + ply
    if depth <= 0:
        return _quiescence(
            pieces, occupancy, state, ply, alpha, beta,
            moves, undo, undo_hash, hash_key, hashes,
            acc, ft, out, out_bias, stats, stop_flag, killers, history, see_cache, offset, checks, int(check), bool(claimable), see_margin, qstack,
        )

    # Optional draw claim is a floor at 0, not a forced terminal result.
    alpha_orig = alpha
    if claimable:
        if alpha < 0:
            alpha = 0
        if alpha >= beta:
            return 0

    # TT cutoffs are unsafe for history-dependent claim positions.
    # Allow TT move ordering, but do not use the TT score as a cutoff.
    # TT can provide both a cutoff and a move to search first.
    stats[TT_PROBES] += 1
    found, cutoff, tt_score, tt_move, stored_depth, flag = probe_tt(
        tt, hash_key[0], depth, alpha, beta, ply)
    if found:
        stats[TT_HITS] += 1
    if cutoff and not claimable:
        stats[TT_CUTOFFS] += 1
        return tt_score

    # V14.1: conservative reverse futility, before NMP and move generation.
    # A null-window fail-high is a heuristic bound, not an exact evaluation.
    static_eval_known = False
    static_eval = 0
    if ((checks & CHECK_RFP) and allow_null and ply > 0 and not check
            and not claimable and 1 <= depth <= rfp_max_depth
            and beta - alpha == 1 and state[HALFMOVE] < 100 - depth
            and -MATE_SCORE + MAX_PLY < alpha <= beta < MATE_SCORE - MAX_PLY):
        if _rfp_material_ok(pieces, occupancy):
            stats[RFP_ATTEMPTS] += 1
            static_eval = evaluate_accumulators(acc[ply], state[SIDE], out, out_bias)
            stats[EVAL_CALLS] += 1
            static_eval_known = True
            if static_eval - rfp_margin * depth >= beta:
                # Stalemate is a draw, even when the static score is high.
                if not _has_legal_move(pieces, occupancy, state, ply,
                                       moves, undo, undo_hash, hash_key):
                    stats[RFP_STALEMATES] += 1
                    return 0
                stats[RFP_CUTOFFS] += 1
                return beta
        else:
            stats[RFP_SKIPPED_MATERIAL] += 1

    # Null Move Pruning (V7). Search a synthetic pass with a reduced depth.
    # - No NMP in check, PV/full-window nodes, mate windows or claim positions.
    # - Pawn-only/very sparse material is excluded for zugzwang safety.
    # - The pass is NOT a game move: no halfmove increment, no repetition
    #   claims in the synthetic subtree, and no NNUE feature updates.
    if ((checks & CHECK_NMP) and allow_null and not check and not claimable
            and depth >= NMP_MIN_DEPTH and beta - alpha == 1
            and -MATE_SCORE + MAX_PLY < beta < MATE_SCORE - MAX_PLY):
        side = state[SIDE]
        own = side * 6
        # A minimum of two non-pawn pieces (excluding king) is deliberately
        # conservative. K+P or K+R+P endings may contain zugzwang.
        nonpawn = pop_count(pieces[own + 1] | pieces[own + 2] |
                            pieces[own + 3] | pieces[own + 4])
        # Conservative zugzwang guard (V7.2): if EITHER side has no
        # queen and at most one rook and one minor piece, skip NMP.
        # This catches zugzwang.005 (K+R+N+pawns on each side), but is
        # only a heuristic -- it cannot guarantee identical search results.
        sparse_endgame = False
        if NMP_ENDGAME_GUARD:
            for color in range(2):
                base = 6 * color
                queens = pop_count(pieces[base + 4])
                rooks = pop_count(pieces[base + 3])
                minors = pop_count(pieces[base + 1] | pieces[base + 2])
                if queens == 0 and rooks <= 1 and minors <= 1:
                    sparse_endgame = True
                    break
        if nonpawn < 2 or sparse_endgame:
            stats[NMP_SKIPPED_MATERIAL] += 1
        else:
            stats[NMP_ATTEMPTS] += 1
            if not static_eval_known:
                static_eval = evaluate_accumulators(acc[ply], side, out, out_bias)
                stats[EVAL_CALLS] += 1
            if static_eval < beta:
                stats[NMP_SKIPPED_STATIC] += 1
            else:
                old_side = state[SIDE]
                old_ep = state[EN_PASSANT]
                old_key = hash_key[0]
                state[SIDE] = 1 - old_side
                state[EN_PASSANT] = -1
                hash_key[0] = compute_hash(pieces, state[SIDE],
                                           state[CASTLING], state[EN_PASSANT])
                hashes[offset + ply + 1] = hash_key[0]
                for c in range(2):
                    for j in range(HIDDEN):
                        acc[ply + 1, c, j] = acc[ply, c, j]
                # No repetition tests in this synthetic search history.
                null_score = -_negamax_recursive(
                    pieces, occupancy, state, max(0, depth - 1 - NMP_REDUCTION),
                    ply + 1, -beta, -beta + 1,
                    moves, undo, undo_hash, hash_key, hashes, acc, ft, out,
                    out_bias, tt, stats, stop_flag, killers, history, quiet_tried, see_cache, offset,
                    checks & ~(CHECK_REPETITION | CHECK_RFP | CHECK_FP), False, see_margin, rfp_margin, rfp_max_depth, futility_config, qstack,
                )
                # Restore even when stop was requested.
                state[SIDE] = old_side
                state[EN_PASSANT] = old_ep
                hash_key[0] = old_key
                if stop_flag[0]:
                    return 0
                if null_score >= beta:
                    stats[NMP_FAIL_HIGH] += 1
                    if depth >= NMP_VERIFY_DEPTH:
                        stats[NMP_VERIFICATIONS] += 1
                        verify_score = _negamax_recursive(
                            pieces, occupancy, state,
                            depth - 1 - NMP_REDUCTION, ply,
                            beta - 1, beta,
                            moves, undo, undo_hash, hash_key, hashes, acc, ft,
                            out, out_bias, tt, stats, stop_flag, killers,
                            history, quiet_tried, see_cache, offset, checks & ~(CHECK_RFP | CHECK_FP), False, see_margin, rfp_margin, rfp_max_depth, futility_config, qstack,
                        )
                        if stop_flag[0]:
                            return 0
                        if verify_score < beta:
                            stats[NMP_VERIFICATION_REJECTS] += 1
                        else:
                            stats[NMP_CUTOFFS] += 1
                            return beta
                    else:
                        stats[NMP_CUTOFFS] += 1
                        return beta

    # V15.1: conservative forward futility at shallow non-PV nodes.
    # Keep at least one fully searched legal move; never prune evasions.
    fp_node = False
    fp_pruned_any = False
    if ((checks & CHECK_FP) and allow_null and ply > 0 and not check
            and not claimable and 1 <= depth <= (futility_config & 3)
            and beta - alpha == 1 and alpha >= 0 and state[HALFMOVE] < 99 - depth
            and -MATE_SCORE + MAX_PLY < alpha <= beta < MATE_SCORE - MAX_PLY
            and _rfp_material_ok(pieces, occupancy)):
        stats[FP_ATTEMPTS] += 1
        if not static_eval_known:
            static_eval = evaluate_accumulators(acc[ply], state[SIDE], out, out_bias)
            stats[EVAL_CALLS] += 1
        fp_node = static_eval + (futility_config >> 2) * depth <= alpha

    # Explore pseudolegal moves, undoing even moves found illegal.
    count = generate_moves(pieces, occupancy, state, moves[ply])
    for k in range(count):
        see_cache[ply, k] = SEE_UNCOMPUTED
    legal_count = 0
    quiet_count = 0  # Previously searched legal quiet moves at this node.
    best = 0 if claimable else -INF
    best_move = 0
    # V15.2c: node-invariant LMR eligibility and immutable move properties.
    lmr_enabled = (checks & CHECK_LMR) != 0 and depth >= LMR_MIN_DEPTH
    for i in range(count):
        move = _next_move(moves, ply, i, count, pieces, state, tt_move, killers, True, history, see_cache)
        quiet = not M.is_capture(move) and not M.is_promotion(move)
        legal = make_move_hashed(
            pieces, occupancy, state, move,
            undo, undo_hash, hash_key, ply,
        )
        if legal:
            legal_count += 1
            if (fp_node and legal_count > 1 and best > -MATE_SCORE + MAX_PLY
                    and quiet
                    and not M.is_castling(move)
                    and int(move) != tt_move
                    and int(move) != int(killers[ply, 0])
                    and int(move) != int(killers[ply, 1])):
                stats[FP_ELIGIBLE] += 1
                if in_check(state[SIDE], pieces, occupancy[BOTH]):
                    stats[FP_CHECK_EXEMPT] += 1
                else:
                    stats[FP_PRUNED] += 1
                    fp_pruned_any = True
                    unmake_move_hashed(pieces, occupancy, state, move,
                                       undo, undo_hash, hash_key, ply)
                    if stop_flag[0]:
                        return 0
                    continue
            stats[LEGAL_MOVES_SEARCHED] += 1
            _advance_nnue(acc, ply, ft, pieces, state, move, undo)
            hashes[offset + ply + 1] = hash_key[0]
            if legal_count == 1:
                # First legal move: full alpha-beta window.
                score = -_negamax_recursive(
                    pieces, occupancy, state, depth - 1, ply + 1,
                    -beta, -alpha, moves, undo, undo_hash,
                    hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history, quiet_tried, see_cache, offset, checks, True, see_margin, rfp_margin, rfp_max_depth, futility_config, qstack,
                )
            else:
                # V8.1: optional dynamic LMR on late quiet moves in PVS.
                # A reduced search is *only* accepted if it fails low.
                # If it improves alpha, repeat at full depth with the same
                # null window before deciding whether PVS needs a wide search.
                # Do not reduce checks, checking moves, promotions, captures,
                # TT moves, or killer moves. A reduced fail-low is accepted.
                # Dynamic mode uses 1 ply normally; 2 only at deeper/later nodes.
                lmr_eligible = lmr_enabled and legal_count >= LMR_MIN_MOVES
                late_quiet = (
                    lmr_eligible
                    and not check
                    and quiet
                    and int(move) != tt_move
                    and int(move) != int(killers[ply, 0])
                    and int(move) != int(killers[ply, 1])
                    and not in_check(state[SIDE], pieces, occupancy[BOTH])
                )
                # Count late moves examined for LMR. Classify each skipped
                # candidate by its first exclusion reason (exclusive buckets).
                if lmr_eligible:
                    stats[LMR_ELIGIBLE] += 1
                    if not late_quiet:
                        if check:
                            stats[LMR_SKIPPED_CHECK] += 1
                        elif not quiet:
                            stats[LMR_SKIPPED_TACTICAL] += 1
                        elif (int(move) == tt_move or int(move) == int(killers[ply, 0])
                              or int(move) == int(killers[ply, 1])):
                            stats[LMR_SKIPPED_PRIORITY] += 1
                        else:
                            # Remaining exclusion in the original condition:
                            # the quiet move gives check to the opponent.
                            stats[LMR_SKIPPED_CHECK] += 1
                stats[PVS_NULL_WINDOW_SEARCHES] += 1
                if late_quiet:
                    # Keep depth 3-4 identical to conservative V8.
                    # Two-ply reduction only where search depth and move
                    # ordering give more confidence that a move is unpromising.
                    reduction = LMR_REDUCTION
                    if (checks & CHECK_LMR_DYNAMIC) != 0:
                        if ((depth >= LMR_DEEP_DEPTH and legal_count >= LMR_DEEP_MOVES)
                                or (depth >= 5 and legal_count >= LMR_DEEPER_LATE_MOVES)):
                            reduction = 2
                    # Leave at least one ply for the reduced child search.
                    reduction = min(reduction, depth - 2)
                    stats[LMR_REDUCTIONS] += 1
                    if reduction == 1:
                        stats[LMR_REDUCTION_1] += 1
                    else:
                        stats[LMR_REDUCTION_2] += 1
                    score = -_negamax_recursive(
                        pieces, occupancy, state,
                        depth - 1 - reduction, ply + 1,
                        -alpha - 1, -alpha, moves, undo, undo_hash,
                        hash_key, hashes, acc, ft, out, out_bias, tt,
                        stats, stop_flag, killers, history, quiet_tried, see_cache, offset, checks, True, see_margin, rfp_margin, rfp_max_depth, futility_config, qstack,
                    )
                    if not stop_flag[0]:
                        if score <= alpha:
                            stats[LMR_FAIL_LOW] += 1
                        else:
                            # A reduced fail-high must never be trusted alone.
                            stats[LMR_RESEARCHES] += 1
                            stats[PVS_NULL_WINDOW_SEARCHES] += 1
                            score = -_negamax_recursive(
                                pieces, occupancy, state, depth - 1, ply + 1,
                                -alpha - 1, -alpha, moves, undo, undo_hash,
                                hash_key, hashes, acc, ft, out, out_bias, tt,
                                stats, stop_flag, killers, history, quiet_tried, see_cache, offset, checks, True, see_margin, rfp_margin, rfp_max_depth, futility_config, qstack,
                            )
                            if not stop_flag[0]:
                                if score >= beta:
                                    stats[LMR_RESEARCH_FAIL_HIGH] += 1
                                if score <= alpha:
                                    stats[LMR_RESEARCH_REJECTS] += 1
                else:
                    score = -_negamax_recursive(
                        pieces, occupancy, state, depth - 1, ply + 1,
                        -alpha - 1, -alpha, moves, undo, undo_hash,
                        hash_key, hashes, acc, ft, out, out_bias, tt,
                        stats, stop_flag, killers, history, quiet_tried, see_cache, offset, checks, True, see_margin, rfp_margin, rfp_max_depth, futility_config, qstack,
                    )
                # PVS full-window re-search only after a full-depth null window.
                if not stop_flag[0] and alpha < score < beta:
                    stats[PVS_RESEARCHES] += 1
                    score = -_negamax_recursive(
                        pieces, occupancy, state, depth - 1, ply + 1,
                        -beta, -alpha, moves, undo, undo_hash,
                        hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history, quiet_tried, see_cache, offset, checks, True, see_margin, rfp_margin, rfp_max_depth, futility_config, qstack,
                    )
            if score > best:
                best, best_move = score, int(move)
            if score > alpha:
                alpha = score
        # Remember only legal, actually searched quiet moves. Illegal pseudo-
        # legal moves, captures and promotions never receive a history malus.
        if legal and alpha < beta and quiet:
            quiet_tried[ply, quiet_count] = move
            quiet_count += 1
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
            if quiet:
                stats[QUIET_BETA_CUTOFFS] += 1
                if int(move) == int(killers[ply, 0]) or int(move) == int(killers[ply, 1]):
                    stats[KILLER_BETA_CUTOFFS] += 1
                elif history[state[SIDE], M.move_source(move), M.move_target(move)] > 0:
                    stats[HISTORY_BETA_CUTOFFS] += 1
                # Retain two most recent distinct quiet cutoff moves for this ply.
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
                # Penalize previously searched quiet moves which failed to
                # trigger this cutoff. Signed history distinguishes failures.
                malus = max(1, depth * depth // HISTORY_MALUS_DIVISOR)
                for j in range(quiet_count):
                    failed = quiet_tried[ply, j]
                    failed_fr = M.move_source(failed)
                    failed_to = M.move_target(failed)
                    history[side, failed_fr, failed_to] = max(
                        -HISTORY_MAX,
                        history[side, failed_fr, failed_to] - malus,
                    )
            break
    if not legal_count:
        return -MATE_SCORE + ply if check else 0
    # Do not cache a selective fail-low as a full-depth TT bound.
    if fp_pruned_any and best <= alpha_orig:
        return alpha_orig
    bound = (
        TT_UPPER if best <= alpha_orig
        else TT_LOWER if best >= beta
        else TT_EXACT
    )
    if not claimable:
        store_tt(tt, hash_key[0], depth, best, bound, best_move, ply)
    return best


N_ENTER = 0
N_AFTER_NULL = 1
N_AFTER_VERIFY = 2
N_SETUP = 3
N_NEXT = 4
N_AFTER_REDUCED = 5
N_AFTER_LMR_FULL = 6
N_AFTER_PVS = 7
N_AFTER_FULL = 8
N_HANDLE = 9
N_FINISH = 10
N_PUSH = 11
N_EXIT = 12
# Scores, encoded moves, flags, ply/depth and board-state fields fit int32.
# Zobrist keys remain in the separate uint64 nkeys array.
N_FRAME_SIZE = 27
N_MAX_FRAMES = 2 * MAX_PLY + 2

@njit(nogil=True, cache=True)
def _negamax_iterative(pieces, occupancy, state, depth, ply, alpha, beta,
             moves, undo, undo_hash, hash_key, hashes, acc, ft, out,
             out_bias, tt, stats, stop_flag, killers, history, quiet_tried, see_cache, offset, checks, allow_null, see_margin=SEE_PRUNING_MARGIN, rfp_margin=RFP_MARGIN, rfp_max_depth=RFP_MAX_DEPTH, futility_config=FUTILITY_CONFIG, qstack=None, nstack=None, nkeys=None):
    """Explicit continuation stack. Frame index differs from board ply at NMP verification."""
    if nstack is None:
        nstack = np.empty((N_MAX_FRAMES, N_FRAME_SIZE), dtype=np.int32)
    if nkeys is None:
        nkeys = np.empty(N_MAX_FRAMES, dtype=np.uint64)
    frame = 0
    phase = N_ENTER
    result = 0
    score = 0
    old_key = np.uint64(0)
    check = 0
    claimable = 0
    alpha_orig = 0
    tt_move = 0
    static_eval_known = 0
    static_eval = 0
    fp_node = 0
    fp_pruned_any = 0
    count = 0
    legal_count = 0
    quiet_count = 0
    best = 0
    best_move = 0
    lmr_enabled = 0
    i = 0
    move = 0
    quiet = 0
    legal = 0
    old_side = 0
    old_ep = 0
    child_depth = child_ply = child_alpha = child_beta = child_checks = child_allow_null = resume = 0
    while True:
        if phase == N_ENTER:
            if stats[NODE_LIMIT] and stats[NODES] + stats[QNODES] >= stats[NODE_LIMIT]:
                stop_flag[0] = 1
                result = 0
                phase = N_EXIT
                continue
            stats[NODES] += 1
            if (stats[NODES] & STOP_CHECK_MASK) == 0 and stop_flag[0]:
                result = 0
                phase = N_EXIT
                continue
            if ply >= MAX_PLY - 1:
                stats[EVAL_CALLS] += 1
                result = evaluate_accumulators(acc[ply], state[SIDE], out, out_bias)
                phase = N_EXIT
                continue
            check = in_check(state[SIDE], pieces, occupancy[BOTH])
            automatic, claimable = _draw_info(pieces, state, hashes, offset, ply, checks)
            if automatic:
                if check and not _has_legal_move(pieces, occupancy, state, ply,
                                                 moves, undo, undo_hash, hash_key):
                    result = -MATE_SCORE + ply
                    phase = N_EXIT
                    continue
                result = 0
                phase = N_EXIT
                continue
            if claimable and check and not _has_legal_move(
                    pieces, occupancy, state, ply, moves, undo, undo_hash, hash_key):
                result = -MATE_SCORE + ply
                phase = N_EXIT
                continue
            if depth <= 0:
                result = _quiescence(pieces, occupancy, state, ply, alpha, beta, moves, undo, undo_hash, hash_key, hashes, acc, ft, out, out_bias, stats, stop_flag, killers, history, see_cache, offset, checks, int(check), bool(claimable), see_margin, qstack)
                phase = N_EXIT
                continue

            # Optional draw claim is a floor at 0, not a forced terminal result.
            alpha_orig = alpha
            if claimable:
                if alpha < 0:
                    alpha = 0
                if alpha >= beta:
                    result = 0
                    phase = N_EXIT
                    continue

            # TT cutoffs are unsafe for history-dependent claim positions.
            # Allow TT move ordering, but do not use the TT score as a cutoff.
            # TT can provide both a cutoff and a move to search first.
            stats[TT_PROBES] += 1
            found, cutoff, tt_score, tt_move, stored_depth, flag = probe_tt(
                tt, hash_key[0], depth, alpha, beta, ply)
            if found:
                stats[TT_HITS] += 1
            if cutoff and not claimable:
                stats[TT_CUTOFFS] += 1
                result = tt_score
                phase = N_EXIT
                continue

            # V14.1: conservative reverse futility, before NMP and move generation.
            # A null-window fail-high is a heuristic bound, not an exact evaluation.
            static_eval_known = False
            static_eval = 0
            if ((checks & CHECK_RFP) and allow_null and ply > 0 and not check
                    and not claimable and 1 <= depth <= rfp_max_depth
                    and beta - alpha == 1 and state[HALFMOVE] < 100 - depth
                    and -MATE_SCORE + MAX_PLY < alpha <= beta < MATE_SCORE - MAX_PLY):
                if _rfp_material_ok(pieces, occupancy):
                    stats[RFP_ATTEMPTS] += 1
                    static_eval = evaluate_accumulators(acc[ply], state[SIDE], out, out_bias)
                    stats[EVAL_CALLS] += 1
                    static_eval_known = True
                    if static_eval - rfp_margin * depth >= beta:
                        # Stalemate is a draw, even when the static score is high.
                        if not _has_legal_move(pieces, occupancy, state, ply,
                                               moves, undo, undo_hash, hash_key):
                            stats[RFP_STALEMATES] += 1
                            result = 0
                            phase = N_EXIT
                            continue
                        stats[RFP_CUTOFFS] += 1
                        result = beta
                        phase = N_EXIT
                        continue
                else:
                    stats[RFP_SKIPPED_MATERIAL] += 1

            # Null Move Pruning (V7). Search a synthetic pass with a reduced depth.
            # - No NMP in check, PV/full-window nodes, mate windows or claim positions.
            # - Pawn-only/very sparse material is excluded for zugzwang safety.
            # - The pass is NOT a game move: no halfmove increment, no repetition
            #   claims in the synthetic subtree, and no NNUE feature updates.
            if ((checks & CHECK_NMP) and allow_null and not check and not claimable
                    and depth >= NMP_MIN_DEPTH and beta - alpha == 1
                    and -MATE_SCORE + MAX_PLY < beta < MATE_SCORE - MAX_PLY):
                side = state[SIDE]
                own = side * 6
                # A minimum of two non-pawn pieces (excluding king) is deliberately
                # conservative. K+P or K+R+P endings may contain zugzwang.
                nonpawn = pop_count(pieces[own + 1] | pieces[own + 2] |
                                    pieces[own + 3] | pieces[own + 4])
                # Conservative zugzwang guard (V7.2): if EITHER side has no
                # queen and at most one rook and one minor piece, skip NMP.
                # This catches zugzwang.005 (K+R+N+pawns on each side), but is
                # only a heuristic -- it cannot guarantee identical search results.
                sparse_endgame = False
                if NMP_ENDGAME_GUARD:
                    for color in range(2):
                        base = 6 * color
                        queens = pop_count(pieces[base + 4])
                        rooks = pop_count(pieces[base + 3])
                        minors = pop_count(pieces[base + 1] | pieces[base + 2])
                        if queens == 0 and rooks <= 1 and minors <= 1:
                            sparse_endgame = True
                            break
                if nonpawn < 2 or sparse_endgame:
                    stats[NMP_SKIPPED_MATERIAL] += 1
                else:
                    stats[NMP_ATTEMPTS] += 1
                    if not static_eval_known:
                        static_eval = evaluate_accumulators(acc[ply], side, out, out_bias)
                        stats[EVAL_CALLS] += 1
                    if static_eval < beta:
                        stats[NMP_SKIPPED_STATIC] += 1
                    else:
                        old_side = state[SIDE]
                        old_ep = state[EN_PASSANT]
                        old_key = hash_key[0]
                        state[SIDE] = 1 - old_side
                        state[EN_PASSANT] = -1
                        hash_key[0] = compute_hash(pieces, state[SIDE],
                                                   state[CASTLING], state[EN_PASSANT])
                        hashes[offset + ply + 1] = hash_key[0]
                        for c in range(2):
                            for j in range(HIDDEN):
                                acc[ply + 1, c, j] = acc[ply, c, j]
                        child_depth, child_ply = max(0, depth - 1 - NMP_REDUCTION), ply + 1
                        child_alpha, child_beta = -beta, -beta + 1
                        child_checks, child_allow_null = checks & ~(CHECK_REPETITION | CHECK_RFP | CHECK_FP), False
                        resume = N_AFTER_NULL
                        phase = N_PUSH
                        continue
            phase = N_SETUP
        elif phase == N_AFTER_NULL:
            null_score = -result
            state[SIDE] = old_side
            state[EN_PASSANT] = old_ep
            hash_key[0] = old_key
            if stop_flag[0]:
                result = 0
                phase = N_EXIT
                continue
            if null_score >= beta:
                stats[NMP_FAIL_HIGH] += 1
                if depth >= NMP_VERIFY_DEPTH:
                    stats[NMP_VERIFICATIONS] += 1
                    child_depth, child_ply = depth - 1 - NMP_REDUCTION, ply
                    child_alpha, child_beta = beta - 1, beta
                    child_checks, child_allow_null = checks & ~(CHECK_RFP | CHECK_FP), False
                    resume = N_AFTER_VERIFY
                    phase = N_PUSH
                    continue
                stats[NMP_CUTOFFS] += 1
                result = beta
                phase = N_EXIT
                continue
            phase = N_SETUP
        elif phase == N_AFTER_VERIFY:
            if stop_flag[0]:
                result = 0
                phase = N_EXIT
                continue
            if result < beta:
                stats[NMP_VERIFICATION_REJECTS] += 1
                phase = N_SETUP
            else:
                stats[NMP_CUTOFFS] += 1
                result = beta
                phase = N_EXIT
                continue
        if phase == N_SETUP:
            # V15.1: conservative forward futility at shallow non-PV nodes.
            # Keep at least one fully searched legal move; never prune evasions.
            fp_node = False
            fp_pruned_any = False
            if ((checks & CHECK_FP) and allow_null and ply > 0 and not check
                    and not claimable and 1 <= depth <= (futility_config & 3)
                    and beta - alpha == 1 and alpha >= 0 and state[HALFMOVE] < 99 - depth
                    and -MATE_SCORE + MAX_PLY < alpha <= beta < MATE_SCORE - MAX_PLY
                    and _rfp_material_ok(pieces, occupancy)):
                stats[FP_ATTEMPTS] += 1
                if not static_eval_known:
                    static_eval = evaluate_accumulators(acc[ply], state[SIDE], out, out_bias)
                    stats[EVAL_CALLS] += 1
                fp_node = static_eval + (futility_config >> 2) * depth <= alpha

            # Explore pseudolegal moves, undoing even moves found illegal.
            count = generate_moves(pieces, occupancy, state, moves[ply])
            for k in range(count):
                see_cache[ply, k] = SEE_UNCOMPUTED
            legal_count = 0
            quiet_count = 0  # Previously searched legal quiet moves at this node.
            best = 0 if claimable else -INF
            best_move = 0
            # V15.2c: node-invariant LMR eligibility and immutable move properties.
            lmr_enabled = (checks & CHECK_LMR) != 0 and depth >= LMR_MIN_DEPTH
            i = 0
            phase = N_NEXT
        if phase == N_NEXT:
            if i >= count:
                phase = N_FINISH
                continue
            move = _next_move(moves, ply, i, count, pieces, state, tt_move, killers, True, history, see_cache)
            quiet = not M.is_capture(move) and not M.is_promotion(move)
            legal = make_move_hashed(
                pieces, occupancy, state, move,
                undo, undo_hash, hash_key, ply,
            )
            if legal:
                legal_count += 1
                if (fp_node and legal_count > 1 and best > -MATE_SCORE + MAX_PLY
                        and quiet
                        and not M.is_castling(move)
                        and int(move) != tt_move
                        and int(move) != int(killers[ply, 0])
                        and int(move) != int(killers[ply, 1])):
                    stats[FP_ELIGIBLE] += 1
                    if in_check(state[SIDE], pieces, occupancy[BOTH]):
                        stats[FP_CHECK_EXEMPT] += 1
                    else:
                        stats[FP_PRUNED] += 1
                        fp_pruned_any = True
                        unmake_move_hashed(pieces, occupancy, state, move,
                                           undo, undo_hash, hash_key, ply)
                        if stop_flag[0]:
                            result = 0
                            phase = N_EXIT
                            continue
                        i += 1
                        continue
                stats[LEGAL_MOVES_SEARCHED] += 1
                _advance_nnue(acc, ply, ft, pieces, state, move, undo)
                hashes[offset + ply + 1] = hash_key[0]
                if legal_count == 1:
                    # First legal move: full alpha-beta window.
                    child_depth, child_ply = depth - 1, ply + 1
                    child_alpha, child_beta = -beta, -alpha
                    child_checks, child_allow_null = checks, True
                    resume = N_AFTER_FULL
                    phase = N_PUSH
                    continue
                # V8.1: optional dynamic LMR on late quiet moves in PVS.
                # A reduced search is *only* accepted if it fails low.
                # If it improves alpha, repeat at full depth with the same
                # null window before deciding whether PVS needs a wide search.
                # Do not reduce checks, checking moves, promotions, captures,
                # TT moves, or killer moves. A reduced fail-low is accepted.
                # Dynamic mode uses 1 ply normally; 2 only at deeper/later nodes.
                lmr_eligible = lmr_enabled and legal_count >= LMR_MIN_MOVES
                late_quiet = (
                    lmr_eligible
                    and not check
                    and quiet
                    and int(move) != tt_move
                    and int(move) != int(killers[ply, 0])
                    and int(move) != int(killers[ply, 1])
                    and not in_check(state[SIDE], pieces, occupancy[BOTH])
                )
                # Count late moves examined for LMR. Classify each skipped
                # candidate by its first exclusion reason (exclusive buckets).
                if lmr_eligible:
                    stats[LMR_ELIGIBLE] += 1
                    if not late_quiet:
                        if check:
                            stats[LMR_SKIPPED_CHECK] += 1
                        elif not quiet:
                            stats[LMR_SKIPPED_TACTICAL] += 1
                        elif (int(move) == tt_move or int(move) == int(killers[ply, 0])
                              or int(move) == int(killers[ply, 1])):
                            stats[LMR_SKIPPED_PRIORITY] += 1
                        else:
                            # Remaining exclusion in the original condition:
                            # the quiet move gives check to the opponent.
                            stats[LMR_SKIPPED_CHECK] += 1
                stats[PVS_NULL_WINDOW_SEARCHES] += 1
                if late_quiet:
                    # Keep depth 3-4 identical to conservative V8.
                    # Two-ply reduction only where search depth and move
                    # ordering give more confidence that a move is unpromising.
                    reduction = LMR_REDUCTION
                    if (checks & CHECK_LMR_DYNAMIC) != 0:
                        if ((depth >= LMR_DEEP_DEPTH and legal_count >= LMR_DEEP_MOVES)
                                or (depth >= 5 and legal_count >= LMR_DEEPER_LATE_MOVES)):
                            reduction = 2
                    # Leave at least one ply for the reduced child search.
                    reduction = min(reduction, depth - 2)
                    stats[LMR_REDUCTIONS] += 1
                    if reduction == 1:
                        stats[LMR_REDUCTION_1] += 1
                    else:
                        stats[LMR_REDUCTION_2] += 1
                    child_depth, child_ply = depth - 1 - reduction, ply + 1
                    child_alpha, child_beta = -alpha - 1, -alpha
                    child_checks, child_allow_null = checks, True
                    resume = N_AFTER_REDUCED
                    phase = N_PUSH
                    continue
                child_depth, child_ply = depth - 1, ply + 1
                child_alpha, child_beta = -alpha - 1, -alpha
                child_checks, child_allow_null = checks, True
                resume = N_AFTER_PVS
                phase = N_PUSH
                continue
            phase = N_HANDLE
            continue
        elif phase == N_AFTER_REDUCED:
            score = -result
            if not stop_flag[0]:
                if score <= alpha:
                    stats[LMR_FAIL_LOW] += 1
                else:
                    stats[LMR_RESEARCHES] += 1
                    stats[PVS_NULL_WINDOW_SEARCHES] += 1
                    child_depth, child_ply = depth - 1, ply + 1
                    child_alpha, child_beta = -alpha - 1, -alpha
                    child_checks, child_allow_null = checks, True
                    resume = N_AFTER_LMR_FULL
                    phase = N_PUSH
                    continue
            phase = N_HANDLE
            continue
        elif phase == N_AFTER_LMR_FULL or phase == N_AFTER_PVS:
            score = -result
            if phase == N_AFTER_LMR_FULL and not stop_flag[0]:
                if score >= beta:
                    stats[LMR_RESEARCH_FAIL_HIGH] += 1
                if score <= alpha:
                    stats[LMR_RESEARCH_REJECTS] += 1
            if not stop_flag[0] and alpha < score < beta:
                stats[PVS_RESEARCHES] += 1
                child_depth, child_ply = depth - 1, ply + 1
                child_alpha, child_beta = -beta, -alpha
                child_checks, child_allow_null = checks, True
                resume = N_AFTER_FULL
                phase = N_PUSH
                continue
            phase = N_HANDLE
            continue
        elif phase == N_AFTER_FULL:
            score = -result
            phase = N_HANDLE
        if phase == N_HANDLE:
            if legal:
                if score > best:
                    best, best_move = score, int(move)
                if score > alpha:
                    alpha = score
            # Remember only legal, actually searched quiet moves. Illegal pseudo-
            # legal moves, captures and promotions never receive a history malus.
            if legal and alpha < beta and quiet:
                quiet_tried[ply, quiet_count] = move
                quiet_count += 1
            unmake_move_hashed(
                pieces, occupancy, state, move,
                undo, undo_hash, hash_key, ply,
            )
            if stop_flag[0]:
                result = 0
                phase = N_EXIT
                continue
            if legal and alpha >= beta:
                stats[BETA_CUTOFFS] += 1
                if legal_count == 1:
                    stats[FIRST_MOVE_CUTOFFS] += 1
                # Count existing move-ordering categories BEFORE updating killers/history.
                if quiet:
                    stats[QUIET_BETA_CUTOFFS] += 1
                    if int(move) == int(killers[ply, 0]) or int(move) == int(killers[ply, 1]):
                        stats[KILLER_BETA_CUTOFFS] += 1
                    elif history[state[SIDE], M.move_source(move), M.move_target(move)] > 0:
                        stats[HISTORY_BETA_CUTOFFS] += 1
                    # Retain two most recent distinct quiet cutoff moves for this ply.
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
                    # Penalize previously searched quiet moves which failed to
                    # trigger this cutoff. Signed history distinguishes failures.
                    malus = max(1, depth * depth // HISTORY_MALUS_DIVISOR)
                    for j in range(quiet_count):
                        failed = quiet_tried[ply, j]
                        failed_fr = M.move_source(failed)
                        failed_to = M.move_target(failed)
                        history[side, failed_fr, failed_to] = max(
                            -HISTORY_MAX,
                            history[side, failed_fr, failed_to] - malus,
                        )
                phase = N_FINISH
                continue
            i += 1
            phase = N_NEXT
            continue
        elif phase == N_FINISH:
            if not legal_count:
                result = -MATE_SCORE + ply if check else 0
                phase = N_EXIT
                continue
            # Do not cache a selective fail-low as a full-depth TT bound.
            if fp_pruned_any and best <= alpha_orig:
                result = alpha_orig
                phase = N_EXIT
                continue
            bound = (
                TT_UPPER if best <= alpha_orig
                else TT_LOWER if best >= beta
                else TT_EXACT
            )
            if not claimable:
                store_tt(tt, hash_key[0], depth, best, bound, best_move, ply)
            result = best
            phase = N_EXIT
            continue
        elif phase == N_PUSH:
            nstack[frame, 0] = depth
            nstack[frame, 1] = ply
            nstack[frame, 2] = alpha
            nstack[frame, 3] = beta
            nstack[frame, 4] = checks
            nstack[frame, 5] = allow_null
            nstack[frame, 6] = check
            nstack[frame, 7] = claimable
            nstack[frame, 8] = alpha_orig
            nstack[frame, 9] = tt_move
            nstack[frame, 10] = static_eval_known
            nstack[frame, 11] = static_eval
            nstack[frame, 12] = fp_node
            nstack[frame, 13] = fp_pruned_any
            nstack[frame, 14] = count
            nstack[frame, 15] = legal_count
            nstack[frame, 16] = quiet_count
            nstack[frame, 17] = best
            nstack[frame, 18] = best_move
            nstack[frame, 19] = lmr_enabled
            nstack[frame, 20] = i
            nstack[frame, 21] = move
            nstack[frame, 22] = quiet
            nstack[frame, 23] = legal
            nstack[frame, 24] = old_side
            nstack[frame, 25] = old_ep
            nstack[frame, 26] = resume
            nkeys[frame] = old_key
            frame += 1
            depth, ply = child_depth, child_ply
            alpha, beta = child_alpha, child_beta
            checks, allow_null = child_checks, child_allow_null
            phase = N_ENTER
            continue
        elif phase == N_EXIT:
            if frame == 0:
                return result
            frame -= 1
            depth = nstack[frame, 0]
            ply = nstack[frame, 1]
            alpha = nstack[frame, 2]
            beta = nstack[frame, 3]
            checks = nstack[frame, 4]
            allow_null = nstack[frame, 5]
            check = nstack[frame, 6]
            claimable = nstack[frame, 7]
            alpha_orig = nstack[frame, 8]
            tt_move = nstack[frame, 9]
            static_eval_known = nstack[frame, 10]
            static_eval = nstack[frame, 11]
            fp_node = nstack[frame, 12]
            fp_pruned_any = nstack[frame, 13]
            count = nstack[frame, 14]
            legal_count = nstack[frame, 15]
            quiet_count = nstack[frame, 16]
            best = nstack[frame, 17]
            best_move = nstack[frame, 18]
            lmr_enabled = nstack[frame, 19]
            i = nstack[frame, 20]
            move = nstack[frame, 21]
            quiet = nstack[frame, 22]
            legal = nstack[frame, 23]
            old_side = nstack[frame, 24]
            old_ep = nstack[frame, 25]
            old_key = nkeys[frame]
            phase = nstack[frame, 26]
            continue


_negamax = _negamax_iterative

# -----------------------------------------------------------------------------
# Root search: returns both best move and evaluation
# -----------------------------------------------------------------------------
@njit(nogil=True, cache=True)
def _root(pieces, occupancy, state, depth, alpha, beta, moves, undo, undo_hash,
          hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history, quiet_tried, see_cache, offset, checks, see_margin=SEE_PRUNING_MARGIN, rfp_margin=RFP_MARGIN, rfp_max_depth=RFP_MAX_DEPTH, futility_config=FUTILITY_CONFIG, qstack=None, nstack=None, nkeys=None):
    # Keep direct callers compatible; search() supplies reusable buffers.
    if nstack is None:
        nstack = np.empty((N_MAX_FRAMES, N_FRAME_SIZE), dtype=np.int32)
    if nkeys is None:
        nkeys = np.empty(N_MAX_FRAMES, dtype=np.uint64)
    automatic, claimable = _draw_info(pieces, state, hashes, offset, 0, checks)
    if automatic:
        if in_check(state[SIDE], pieces, occupancy[BOTH]) and not _has_legal_move(
                pieces, occupancy, state, 0, moves, undo, undo_hash, hash_key):
            return 0, -MATE_SCORE
        return 0, 0
    count = generate_moves(pieces, occupancy, state, moves[0])
    for k in range(count):
        see_cache[0, k] = SEE_UNCOMPUTED
    _, _, _, tt_move, _, _ = probe_tt(tt, hash_key[0], depth, alpha, beta, 0)
    alpha_orig = alpha
    best = -INF
    best_move = 0
    legal_count = 0
    for i in range(count):
        move = _next_move(moves, 0, i, count, pieces, state, tt_move, killers, True, history, see_cache)
        legal = make_move_hashed(pieces, occupancy, state, move,
                                 undo, undo_hash, hash_key, 0)
        if legal:
            legal_count += 1
            _advance_nnue(acc, 0, ft, pieces, state, move, undo)
            hashes[offset + 1] = hash_key[0]
            if legal_count == 1:
                score = -_negamax(pieces, occupancy, state, depth - 1, 1,
                                  -beta, -alpha, moves, undo, undo_hash,
                                  hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history, quiet_tried, see_cache, offset, checks, True, see_margin, rfp_margin, rfp_max_depth, futility_config, qstack, nstack, nkeys)
            else:
                stats[PVS_NULL_WINDOW_SEARCHES] += 1
                score = -_negamax(pieces, occupancy, state, depth - 1, 1,
                                  -alpha - 1, -alpha, moves, undo, undo_hash,
                                  hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history, quiet_tried, see_cache, offset, checks, True, see_margin, rfp_margin, rfp_max_depth, futility_config, qstack, nstack, nkeys)
                if not stop_flag[0] and alpha < score < beta:
                    stats[PVS_RESEARCHES] += 1
                    score = -_negamax(pieces, occupancy, state, depth - 1, 1,
                                      -beta, -alpha, moves, undo, undo_hash,
                                      hash_key, hashes, acc, ft, out, out_bias, tt, stats, stop_flag, killers, history, quiet_tried, see_cache, offset, checks, True, see_margin, rfp_margin, rfp_max_depth, futility_config, qstack, nstack, nkeys)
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
    if not claimable:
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
class SearchContext:
    """Reusable, exclusively owned search workspace (not a TT or model).

    Use one context per worker. No concurrent or reentrant searches with
    the same context. Scratch arrays have the same write-before-read contract
    as the original np.empty allocations. Position state and stop flags are
    deliberately not retained.
    """

    def __init__(self):
        self.moves = np.empty((MAX_PLY, MAX_MOVES), dtype=np.uint16)
        self.undo = np.empty((MAX_PLY, 7), dtype=np.int32)
        self.undo_hash = np.empty(MAX_PLY, dtype=np.uint64)
        self.acc = np.empty((MAX_PLY + 1, 2, HIDDEN), dtype=np.int16)
        self.stats = create_stats()
        self.killers = np.zeros((MAX_PLY, 2), dtype=np.uint16)
        self.history = np.zeros((2, 64, 64), dtype=np.int32)
        self.quiet_tried = np.zeros((MAX_PLY, MAX_MOVES), dtype=np.uint16)
        self.see_cache = np.empty((MAX_PLY, MAX_MOVES), dtype=np.int32)
        self.qstack = np.empty((MAX_PLY, Q_FRAME_SIZE), dtype=np.int32)
        self.nstack = np.empty((N_MAX_FRAMES, N_FRAME_SIZE), dtype=np.int32)
        self.nkeys = np.empty(N_MAX_FRAMES, dtype=np.uint64)

    def reset(self):
        """Restore exactly the zero-initialized buffers of a fresh search."""
        self.stats.fill(0)
        self.killers.fill(0)
        self.history.fill(0)
        self.quiet_tried.fill(0)


def search(fen=START_FEN, net_path=None, max_depth=4, tt_mb=32, verbose=True,
           stop_flag=None, on_depth=None, position_history=None,
           check_material=True, check_repetition=True, check_stalemate=True,
           use_delta=True, use_nmp=True, use_lmr=True, dynamic_lmr=False, use_see_pruning=True, see_margin=SEE_PRUNING_MARGIN,
           use_rfp=True, rfp_margin=RFP_MARGIN, rfp_max_depth=RFP_MAX_DEPTH, use_futility=True, futility_margin=FUTILITY_MARGIN, futility_max_depth=FUTILITY_MAX_DEPTH,
           *, nnue_weights=None, transposition_table=None, search_context=None, node_limit=None, time_manager=None, collect_pv=False):
    """Fixed-depth iterative deepening. Score is STM centipawns, unless mate.

    node_limit counts NODES + QNODES, matching SearchStats.total_nodes.
    Root calls and legal-move probes are not counted separately. A bounded
    result reports actual work, including any interrupted iteration; its
    move, score and depth are from the last completed iteration (or a legal
    fallback with depth 0 and placeholder score 0). Callbacks only report
    completed iterations. Recursive reference kernels are unlimited.

    collect_pv reconstructs a conservative legal TT-backed prefix after
    each completed iteration; disabled by default for search benchmarks.

    time_manager is an optional per-go deadline policy. The caller must
    arrange the hard-stop timer on stop_flag (UCI does this); search checks
    both deadlines at Python iteration boundaries and hard before retries.

    nnue_weights may be a preloaded tuple from load_nnue(); it is borrowed
    read-only by convention. Supply either net_path or nnue_weights, not both.
    A supplied SearchContext reuses storage, not position-dependent values.
    The caller must exclusively own it until search returns, including callbacks.
    If a caller-owned
    transposition_table is supplied, its capacity overrides tt_mb. Prior-search
    hash moves survive, but prior-search bounds cannot cut off positive-depth
    nodes. The caller must exclusively own the table during search and clear
    it when changing models or starting a new game.
    """
    if node_limit is not None:
        if isinstance(node_limit, (bool, np.bool_)):
            raise ValueError("node_limit must be a positive integer")
        try:
            node_limit = index(node_limit)
        except TypeError as exc:
            raise ValueError("node_limit must be a positive integer") from exc
        if not 1 <= node_limit <= np.iinfo(np.int64).max:
            raise ValueError("node_limit must be in [1, 2**63 - 1]")
    checks = ((CHECK_MATERIAL if check_material else 0)
              | (CHECK_REPETITION if check_repetition else 0)
              | (CHECK_STALEMATE if check_stalemate else 0)
              | (CHECK_DELTA if use_delta else 0)
              | (CHECK_SEE if use_see_pruning else 0)
              | (CHECK_RFP if use_rfp else 0)
              | (CHECK_FP if use_futility else 0)
              | (CHECK_NMP if use_nmp else 0)
              | (CHECK_LMR if use_lmr else 0)
              | (CHECK_LMR_DYNAMIC if use_lmr and dynamic_lmr else 0))
    if not -100000 <= see_margin <= 0 or int(see_margin) != see_margin:
        raise ValueError("see_margin must be an integer between -100000 and 0")
    see_margin = int(see_margin)
    if not 0 <= rfp_margin <= 10000 or int(rfp_margin) != rfp_margin:
        raise ValueError("rfp_margin must be an integer in [0, 10000]")
    if not 1 <= rfp_max_depth <= 6 or int(rfp_max_depth) != rfp_max_depth:
        raise ValueError("rfp_max_depth must be an integer in [1, 6]")
    rfp_margin, rfp_max_depth = int(rfp_margin), int(rfp_max_depth)
    if not 0 <= futility_margin <= 10000 or int(futility_margin) != futility_margin:
        raise ValueError("futility_margin must be an integer in [0, 10000]")
    if not 1 <= futility_max_depth <= 3 or int(futility_max_depth) != futility_max_depth:
        raise ValueError("futility_max_depth must be an integer in [1, 3]")
    futility_config = (int(futility_margin) << 2) | int(futility_max_depth)
    # UCI passes a shared int32[1] stop flag; default is never stopped.
    if stop_flag is None:
        stop_flag = np.zeros(1, dtype=np.int32)
    # Validate parameters before loading the model and allocating stacks.
    if max_depth < 1 or max_depth >= MAX_PLY - 2:
        raise ValueError(f"max_depth must be in [1, {MAX_PLY - 3}]")
    if nnue_weights is not None:
        if net_path is not None:
            raise ValueError("Supply either net_path or nnue_weights, not both")
        ft, bias, out, out_bias = nnue_weights
    else:
        if net_path is None:
            net_path = Path(__file__).resolve().parents[1] / "nets" / "nnue_128_v1.bin"
        ft, bias, out, out_bias = load_nnue(net_path)
    pieces, occupancy, state = load_fen(fen)

    # Reuse workspace only; each search still owns fresh board and hash history.
    context = SearchContext() if search_context is None else search_context
    if search_context is not None:
        context.reset()
    moves, undo, undo_hash = context.moves, context.undo, context.undo_hash
    key = np.array(
        [compute_hash(pieces, state[0], state[1], state[2])],
        dtype=np.uint64,
    )
    # position_history: consecutive earlier position keys, optionally ending
    # in the current root key. Supplying only an arbitrary FEN cannot recover
    # prior-game repetitions.
    if position_history is None:
        prior = np.empty(0, dtype=np.uint64)
    else:
        prior = np.asarray(position_history, dtype=np.uint64).reshape(-1)
        if len(prior) and prior[-1] == key[0]:
            prior = prior[:-1]
        prior = prior[-int(state[HALFMOVE]):] if state[HALFMOVE] else prior[:0]
    offset = len(prior)
    hashes = np.zeros(offset + MAX_PLY + 1, dtype=np.uint64)
    hashes[:offset] = prior
    hashes[offset] = key[0]
    acc = context.acc
    refresh_accumulators(pieces, ft, bias, acc[0])

    # Keep TT across all depths in iterative deepening.
    if transposition_table is None:
        tt = create_tt(tt_mb)
    else:
        tt = transposition_table
        prepare_tt_for_search(tt)
    stats, killers, history = context.stats, context.killers, context.history
    stats[NODE_LIMIT] = 0 if node_limit is None else node_limit
    quiet_tried, see_cache = context.quiet_tried, context.see_cache
    qstack, nstack, nkeys = context.qstack, context.nstack, context.nkeys
    result = {
        "bestmove": "0000",
        "move": 0,
        "score": 0,
        "depth": 0,
        "nodes": 0,
        "qnodes": 0,
        "time": 0.0,
    }
    if collect_pv:
        result["pv"] = ()
    t0 = perf_counter()
    for depth in range(1, max_depth + 1):
        if time_manager is not None:
            if time_manager.should_stop_hard():
                stop_flag[0] = 1
            if depth > 1 and time_manager.should_stop_soft():
                break
        if stop_flag[0] or (node_limit is not None and stats[NODES] + stats[QNODES] >= node_limit):
            break
        iteration_started = (time_manager.elapsed()
                             if time_manager is not None and time_manager.adaptive else None)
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
            if time_manager is not None and time_manager.should_stop_hard():
                stop_flag[0] = 1
            if stop_flag[0]:
                break
            if node_limit is not None and stats[NODES] + stats[QNODES] >= node_limit:
                stop_flag[0] = 1
                break
            stats[ASPIRATION_ROOT_SEARCHES] += 1
            mv, score = _root(
                pieces, occupancy, state, depth, alpha, beta, moves, undo,
                undo_hash, key, hashes, acc, ft, out, out_bias, tt, stats,
                stop_flag, killers, history, quiet_tried, see_cache, offset, checks, see_margin, rfp_margin, rfp_max_depth, futility_config, qstack, nstack, nkeys,
            )
            if time_manager is not None and time_manager.should_stop_hard():
                stop_flag[0] = 1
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
        if collect_pv:
            result["pv"] = tuple(move_to_uci(m) for m in extract_pv(fen, mv, score, depth, tt))
        if verbose:
            nodes = snapshot.total_nodes
            print(
                f"depth {depth:2d}  best {result['bestmove']:5s}  score {score:+6d}  "
                f"nodes {nodes:>10,d}  nps {int(nodes / elapsed):>10,d}  "
                f"tt_hits {snapshot.tt_hits:,}"
            )
        if on_depth is not None:
            on_depth(result.copy())
        if iteration_started is not None:
            time_manager.record_iteration(int(mv), int(score), time_manager.elapsed() - iteration_started)
        if mv == 0 or abs(score) >= MATE_SCORE - MAX_PLY:
            break
    if node_limit is not None or time_manager is not None:
        # Stop/unwind restores the board. Legal fallback is not a counted node.
        if result["depth"] == 0:
            count = generate_moves(pieces, occupancy, state, moves[0])
            for i in range(count):
                mv = moves[0, i]
                legal = make_move(pieces, occupancy, state, mv, undo, 0)
                unmake_move(pieces, occupancy, state, mv, undo, 0)
                if legal:
                    result.update(move=int(mv), bestmove=move_to_uci(mv))
                    # No completed iteration: leave PV empty.
                    break
        elapsed = perf_counter() - t0
        snapshot = get_stats(stats, result["depth"], elapsed)
        result.update(nodes=snapshot.nodes, qnodes=snapshot.qnodes,
                      time=elapsed, stats=snapshot)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fen", default=START_FEN)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--nodes", type=int, default=None)
    parser.add_argument("--net", default=None)
    parser.add_argument("--tt-mb", type=float, default=32)
    parser.add_argument("--no-material", action="store_true", help="PROFILE ONLY: skip dead-position detection")
    parser.add_argument("--no-repetition", action="store_true", help="PROFILE ONLY: skip repetition detection")
    parser.add_argument("--no-stalemate", action="store_true", help="PROFILE ONLY: skip quiescence stand-pat stalemate guard")
    parser.add_argument("--no-delta", action="store_true", help="Disable experimental quiescence delta pruning")
    parser.add_argument("--see-margin", type=int, default=SEE_PRUNING_MARGIN, help="SEE pruning threshold in cp")
    parser.add_argument("--no-see-pruning", action="store_true", help="Disable quiescence SEE pruning")
    parser.add_argument("--no-futility", action="store_true")
    parser.add_argument("--futility-margin", type=int, default=FUTILITY_MARGIN)
    parser.add_argument("--futility-max-depth", type=int, default=FUTILITY_MAX_DEPTH)
    parser.add_argument("--no-rfp", action="store_true")
    parser.add_argument("--rfp-margin", type=int, default=RFP_MARGIN)
    parser.add_argument("--rfp-max-depth", type=int, default=RFP_MAX_DEPTH)
    parser.add_argument("--no-nmp", action="store_true", help="Disable null move pruning")
    parser.add_argument("--no-lmr", action="store_true", help="Disable late move reductions")
    parser.add_argument("--static-lmr", action="store_true", help="Use original V8 fixed 1-ply LMR (default)")
    parser.add_argument("--dynamic-lmr", action="store_true", help="Opt into experimental dynamic LMR")
    args = parser.parse_args()
    print(search(args.fen, args.net, args.depth, args.tt_mb,
                 node_limit=args.nodes,
                 check_material=not args.no_material,
                 check_repetition=not args.no_repetition,
                 check_stalemate=not args.no_stalemate,
                 use_delta=not args.no_delta, use_nmp=not args.no_nmp,
                 use_see_pruning=not args.no_see_pruning, see_margin=args.see_margin,
                 use_futility=not args.no_futility, futility_margin=args.futility_margin, futility_max_depth=args.futility_max_depth,
                 use_rfp=not args.no_rfp, rfp_margin=args.rfp_margin, rfp_max_depth=args.rfp_max_depth,
                 use_lmr=not args.no_lmr, dynamic_lmr=args.dynamic_lmr and not args.static_lmr))
