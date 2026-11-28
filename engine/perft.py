"""Perft correctness/benchmark utilities for the Numba bitboard engine.

Uses the existing APIs:
    generate_moves(pieces, occupancy, state, moves) -> count
    make_move(pieces, occupancy, state, move, undo, ply) -> bool
    unmake_move(pieces, occupancy, state, move, undo, ply)

IMPORTANT: make_move mutates the position even when returning False; every
successful make_move call must be paired with unmake_move.

Run from Python with perft_fen() / perft_divide_fen(), or call perft() with
an existing position. The first invocation includes Numba compilation.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
from numba import njit

from .board import load_fen
from .make_move import make_move, unmake_move
from .movegen import generate_moves
from .move import move_source, move_target, move_flag, promotion_piece

MAX_MOVES = 256  # pseudo-legal buffer; generate_moves checks overflow
MAX_DEPTH = 64   # adjustable; one independent move list and undo row per ply


@njit
def _perft(pieces, occupancy, state, move_stack, undo_stack, ply, depth):
    """Count legal leaf nodes; no search, eval, hashing, or pruning."""
    if depth == 0:
        return np.int64(1)

    count = generate_moves(pieces, occupancy, state, move_stack[ply])
    total = np.int64(0)

    for i in range(count):
        move = move_stack[ply, i]
        legal = make_move(pieces, occupancy, state, move, undo_stack, ply)
        if legal:
            total += _perft(pieces, occupancy, state, move_stack,
                            undo_stack, ply + 1, depth - 1)
        # MUST unmake even if legal == False.
        unmake_move(pieces, occupancy, state, move, undo_stack, ply)

    return total


def perft(pieces, occupancy, state, depth, *, max_depth=MAX_DEPTH):
    """Count legal nodes while preserving the input position exactly.

    Params are compatible with engine.board.load_fen(). Does not copy the
    position; relies on correct make/unmake to restore it.
    """
    depth = int(depth)
    if depth < 0 or depth > max_depth:
        raise ValueError(f"depth must be in [0, {max_depth}]")

    # depth rows are enough: depth==0 returns without accessing move_stack.
    rows = max(1, depth)
    move_stack = np.empty((rows, MAX_MOVES), dtype=np.uint16)
    undo_stack = np.empty((rows, 6), dtype=np.int32)
    return int(_perft(pieces, occupancy, state,
                      move_stack, undo_stack, 0, depth))


def perft_fen(fen, depth):
    """Convenience API: FEN -> perft node count."""
    return perft(*load_fen(fen), depth)


def _uci_move(move):
    """Turn an encoded move into coordinate notation, including promotion."""
    fr = int(move_source(move))
    to = int(move_target(move))
    name = lambda sq: "abcdefgh"[sq & 7] + str((sq >> 3) + 1)
    promo = int(promotion_piece(move))
    suffix = "" if promo == 0 else " nbrq"[promo]
    return name(fr) + name(to) + suffix


def perft_divide(pieces, occupancy, state, depth):
    """Return {uci_move: nodes} for legal root moves, sorted by UCI name.

    At depth 1, every legal root move contributes one node.
    At depth 0, there are no root moves and this returns {}.
    """
    depth = int(depth)
    if depth < 0 or depth > MAX_DEPTH:
        raise ValueError(f"depth must be in [0, {MAX_DEPTH}]")
    if depth == 0:
        return {}

    move_stack = np.empty((depth, MAX_MOVES), dtype=np.uint16)
    undo_stack = np.empty((depth, 6), dtype=np.int32)
    n = int(generate_moves(pieces, occupancy, state, move_stack[0]))
    result = {}

    for i in range(n):
        move = move_stack[0, i]
        name = _uci_move(move)
        legal = bool(make_move(pieces, occupancy, state, move, undo_stack, 0))
        if legal:
            nodes = int(_perft(pieces, occupancy, state, move_stack,
                               undo_stack, 1, depth - 1))
            if name in result:
                raise AssertionError(f"Duplicate move generated: {name}")
            result[name] = nodes
        unmake_move(pieces, occupancy, state, move, undo_stack, 0)

    return dict(sorted(result.items()))


def perft_divide_fen(fen, depth):
    return perft_divide(*load_fen(fen), depth)


def benchmark_fen(fen, depth):
    """Return (nodes, seconds, NPS). Warm up JIT before timing externally."""
    position = load_fen(fen)
    t0 = perf_counter()
    nodes = perft(*position, depth)
    seconds = perf_counter() - t0
    return nodes, seconds, nodes / seconds if seconds else float("inf")

if __name__ == "__main__":
    import argparse
    from .board import START_FEN

    parser = argparse.ArgumentParser(description="Perft and perft divide")
    parser.add_argument("--fen", default=START_FEN, help="six-field FEN")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--divide", action="store_true", help="show nodes per root move")
    args = parser.parse_args()

    # Warm up JIT (compile at low depth) so reported elapsed excludes compilation.
    perft_fen(START_FEN, 1)
    start = perf_counter()
    if args.divide:
        results = perft_divide_fen(args.fen, args.depth)
        for move, nodes in results.items():
            print(f"{move}: {nodes:,}")
        count = sum(results.values()) if args.depth > 0 else 1
    else:
        count = perft_fen(args.fen, args.depth)
    seconds = perf_counter() - start
    print(f"Nodes: {count:,} | Time: {seconds:.3f}s | NPS: {count / seconds:,.0f}" if seconds else f"Nodes: {count:,}")
