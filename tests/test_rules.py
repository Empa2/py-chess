"""Run from chess-enigne/ with: py -m pytest tests/test_rules.py -q"""
import numpy as np
import pytest

from engine.board import load_fen, HALFMOVE
from engine.zobrist import compute_hash
from engine.rules import (
    DEAD_POSITION, FIFTY_MOVE_CLAIM, SEVENTY_FIVE_MOVE_AUTO,
    THREEFOLD_CLAIM, FIVEFOLD_AUTO,
    is_basic_dead_position, repetition_count, draw_flags,
    is_automatic_draw, can_claim_draw,
)


def pos(placement, half=0, side="w", ep="-"):
    return load_fen(f"{placement} {side} - {ep} {half} 1")


def flags_for(pieces, state):
    h = compute_hash(pieces, int(state[0]), int(state[1]), int(state[2]))
    return draw_flags(pieces, state, np.array([h], dtype=np.uint64), 1)


@pytest.mark.parametrize("placement", [
    "4k3/8/8/8/8/8/8/4K3",   # K vs K
    "4k3/8/8/8/8/8/8/4KB2",  # K+B vs K
    "4k3/8/8/8/8/8/8/4KN2",  # K+N vs K
    "4k3/8/8/8/8/8/8/2B1K1b1",  # both bishops on dark squares
])
def test_basic_dead_positions(placement):
    pieces, _, _ = pos(placement)
    assert is_basic_dead_position(pieces)


@pytest.mark.parametrize("placement", [
    "4k3/8/8/8/8/8/8/2NNK3",  # K+NN vs K: mate possible with cooperation
    "4k3/8/8/8/8/8/8/2BNK3",  # K+B+N vs K
    "4k3/8/8/8/8/8/8/2B1K2b",  # opposite-color bishops
    "4k3/8/8/8/8/8/8/4KP2",  # pawn
    "4k3/8/8/8/8/8/8/4KR2",  # rook
])
def test_not_proven_dead(placement):
    pieces, _, _ = pos(placement)
    assert not is_basic_dead_position(pieces)


@pytest.mark.parametrize("half,claim,automatic", [
    (0, False, False),
    (99, False, False),
    (100, True, False),
    (149, True, False),
    (150, True, True),
])
def test_halfmove_thresholds(half, claim, automatic):
    pieces, _, state = pos("4k2r/8/8/8/8/8/8/R3K3", half)
    assert state[HALFMOVE] == half
    flags = flags_for(pieces, state)
    assert bool(flags & FIFTY_MOVE_CLAIM) == claim
    assert bool(flags & SEVENTY_FIVE_MOVE_AUTO) == automatic
    assert can_claim_draw(flags) == claim
    assert is_automatic_draw(flags) == automatic


def test_repetition_same_side_only():
    h = np.array([11, 22, 11, 22, 11, 22, 11, 22, 11], dtype=np.uint64)
    assert repetition_count(h, len(h), 8) == 5
    assert repetition_count(h, len(h), 4) == 3
    assert repetition_count(h, len(h), 2) == 2
    assert repetition_count(h, len(h), 0) == 1


def test_repetition_thresholds():
    pieces, _, state = pos("4k2r/8/8/8/8/8/8/R3K3", half=12)
    h = compute_hash(pieces, int(state[0]), int(state[1]), int(state[2]))
    other = np.uint64(int(h) ^ 0x12345)
    hashes = np.array([h, other, h, other, h, other, h, other, h], dtype=np.uint64)
    flags = draw_flags(pieces, state, hashes, len(hashes))
    assert flags & THREEFOLD_CLAIM
    assert flags & FIVEFOLD_AUTO
    assert is_automatic_draw(flags)
    assert can_claim_draw(flags)


def test_single_hash_no_repetition():
    pieces, _, state = pos("4k2r/8/8/8/8/8/8/R3K3")
    assert flags_for(pieces, state) == 0


def test_dead_position_flag():
    pieces, _, state = pos("4k3/8/8/8/8/8/8/4K3")
    flags = flags_for(pieces, state)
    assert flags & DEAD_POSITION
    assert is_automatic_draw(flags)


def test_zobrist_ignores_unavailable_ep():
    a, _, sa = pos("4k3/8/8/8/8/8/8/4K2R", side="w", ep="-")
    b, _, sb = pos("4k3/8/8/8/8/8/8/4K2R", side="w", ep="e6")
    assert compute_hash(a, int(sa[0]), int(sa[1]), int(sa[2])) == compute_hash(
        b, int(sb[0]), int(sb[1]), int(sb[2]))


def test_hash_distinguishes_side_to_move():
    w, _, sw = pos("4k3/8/8/8/8/8/8/R3K3", side="w")
    b, _, sb = pos("4k3/8/8/8/8/8/8/R3K3", side="b")
    assert compute_hash(w, int(sw[0]), int(sw[1]), int(sw[2])) != compute_hash(
        b, int(sb[0]), int(sb[1]), int(sb[2]))


def test_helper_flags_do_not_resolve_mate_precedence():
    # An automatic 75-move flag is deliberately NOT a checkmate detector.
    pieces, _, state = pos("4k2r/8/8/8/8/8/8/R3K3", half=150)
    flags = flags_for(pieces, state)
    assert flags & SEVENTY_FIVE_MOVE_AUTO
    # The search/game controller must still check whether the last move mated.


def test_make_unmake_preserves_halfmove_clock():
    from engine.board import START_FEN
    from engine.make_move import make_move, unmake_move
    from engine.move import encode_move, QUIET, DOUBLE_PUSH
    pieces, occ, state = load_fen(START_FEN)
    original_pieces = pieces.copy()
    original_occ = occ.copy()
    original_state = state.copy()
    undo = np.empty((4, 6), dtype=np.int32)
    # e2-e4 (pawn) resets the clock; g8-f6 (knight) increments it.
    e2e4 = encode_move(12, 28, DOUBLE_PUSH)
    g8f6 = encode_move(62, 45, QUIET)
    assert make_move(pieces, occ, state, e2e4, undo, 0)
    assert int(state[HALFMOVE]) == 0
    assert make_move(pieces, occ, state, g8f6, undo, 1)
    assert int(state[HALFMOVE]) == 1
    unmake_move(pieces, occ, state, g8f6, undo, 1)
    unmake_move(pieces, occ, state, e2e4, undo, 0)
    np.testing.assert_array_equal(state, original_state)
    np.testing.assert_array_equal(pieces, original_pieces)
    np.testing.assert_array_equal(occ, original_occ)


def test_capture_resets_halfmove_clock():
    from engine.make_move import make_move, unmake_move
    from engine.move import encode_move, CAPTURE
    pieces, occ, state = load_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 87 1")
    undo = np.empty((1, 6), dtype=np.int32)
    move = encode_move(28, 35, CAPTURE)  # e4xd5
    assert make_move(pieces, occ, state, move, undo, 0)
    assert int(state[HALFMOVE]) == 0
    unmake_move(pieces, occ, state, move, undo, 0)
    assert int(state[HALFMOVE]) == 87
