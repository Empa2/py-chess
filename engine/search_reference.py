"""Legacy search and move-ordering references for regression tests only.

Do not import this module from the production search path. These implementations
are preserved from the pre-cleanup search.py, including its shared helpers.
"""
from __future__ import annotations

from numba import njit
from .search_legacy import (
    BETA_CUTOFFS,
    BOTH,
    CASTLING,
    CHECK_DELTA,
    CHECK_FP,
    CHECK_LMR,
    CHECK_LMR_DYNAMIC,
    CHECK_NMP,
    CHECK_REPETITION,
    CHECK_RFP,
    CHECK_SEE,
    CHECK_STALEMATE,
    DELTA_MARGIN,
    EN_PASSANT,
    EVAL_CALLS,
    FIRST_MOVE_CUTOFFS,
    FP_ATTEMPTS,
    FP_CHECK_EXEMPT,
    FP_ELIGIBLE,
    FP_PRUNED,
    FUTILITY_CONFIG,
    HALFMOVE,
    HIDDEN,
    HISTORY_BETA_CUTOFFS,
    HISTORY_MALUS_DIVISOR,
    HISTORY_MAX,
    INF,
    KILLER_BETA_CUTOFFS,
    LEGAL_MOVES_SEARCHED,
    LMR_DEEPER_LATE_MOVES,
    LMR_DEEP_DEPTH,
    LMR_DEEP_MOVES,
    LMR_ELIGIBLE,
    LMR_FAIL_LOW,
    LMR_MIN_DEPTH,
    LMR_MIN_MOVES,
    LMR_REDUCTION,
    LMR_REDUCTIONS,
    LMR_REDUCTION_1,
    LMR_REDUCTION_2,
    LMR_RESEARCHES,
    LMR_RESEARCH_FAIL_HIGH,
    LMR_RESEARCH_REJECTS,
    LMR_SKIPPED_CHECK,
    LMR_SKIPPED_PRIORITY,
    LMR_SKIPPED_TACTICAL,
    M,
    MATE_SCORE,
    MAX_MOVES,
    MAX_PLY,
    NMP_ATTEMPTS,
    NMP_CUTOFFS,
    NMP_ENDGAME_GUARD,
    NMP_FAIL_HIGH,
    NMP_MIN_DEPTH,
    NMP_REDUCTION,
    NMP_SKIPPED_MATERIAL,
    NMP_SKIPPED_STATIC,
    NMP_VERIFICATIONS,
    NMP_VERIFICATION_REJECTS,
    NMP_VERIFY_DEPTH,
    NODES,
    PIECE_VALUE,
    PVS_NULL_WINDOW_SEARCHES,
    PVS_RESEARCHES,
    QNODES,
    QUIET_BETA_CUTOFFS,
    Q_BETA_CUTOFFS,
    Q_DELTA_CHECK_EXEMPT,
    Q_DELTA_ELIGIBLE,
    Q_DELTA_MARGIN_FAIL,
    Q_DELTA_PRUNED,
    Q_SEE_BELOW,
    Q_SEE_CHECK_EXEMPT,
    Q_SEE_ELIGIBLE,
    Q_SEE_ENDGAME_EXEMPT,
    Q_SEE_PRUNED,
    Q_STAND_PAT_CUTOFFS,
    RFP_ATTEMPTS,
    RFP_CUTOFFS,
    RFP_MARGIN,
    RFP_MAX_DEPTH,
    RFP_SKIPPED_MATERIAL,
    RFP_STALEMATES,
    SEE_ENDGAME_MAX_PIECES,
    SEE_PRUNING_MARGIN,
    SEE_UNCOMPUTED,
    SIDE,
    STOP_CHECK_MASK,
    TT_CUTOFFS,
    TT_EXACT,
    TT_HITS,
    TT_LOWER,
    TT_PROBES,
    TT_UPPER,
    _advance_nnue,
    _draw_info,
    _has_legal_move,
    _next_move,
    _next_tactical_see,
    _order_score,
    _quiescence,
    _rfp_material_ok,
    compute_hash,
    evaluate_accumulators,
    generate_moves,
    generate_tactical_compact,
    in_check,
    make_move_hashed,
    pop_count,
    probe_tt,
    see,
    store_tt,
    unmake_move_hashed,
)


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
