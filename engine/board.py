"""FEN I/O and position utilities for a 12-bitboard chess engine.

Square indexing: a1=0, h1=7, a8=56, h8=63 (LERF).

Position layout:
    pieces:    np.uint64[12] (WP, WN, WB, WR, WQ, WK, BP, BN, BB, BR, BQ, BK)
    occupancy: np.uint64[3]  (WHITE, BLACK, BOTH)
    state:     np.int32[5]   (side, castling, ep_square, halfmove, fullmove)

Use -1 for no en passant square.
"""

import numpy as np
from numba import njit

from . import constants as C

SIDE, CASTLING, EN_PASSANT, HALFMOVE, FULLMOVE = range(5)
WK_CASTLE, WQ_CASTLE, BK_CASTLE, BQ_CASTLE = 1, 2, 4, 8

PIECE_TO_BB = {
    "P": C.WP, "N": C.WN, "B": C.WB, "R": C.WR,
    "Q": C.WQ, "K": C.WK, "p": C.BP, "n": C.BN,
    "b": C.BB, "r": C.BR, "q": C.BQ, "k": C.BK,
}
BB_TO_PIECE = {index: symbol for symbol, index in PIECE_TO_BB.items()}

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@njit(inline="always")
def get_piece_at(pieces, square):
    """Return piece index (0..11) or -1. Requires square in 0..63."""
    mask = np.uint64(1) << square
    for piece in range(12):
        if pieces[piece] & mask:
            return piece
    return -1


@njit(cache=True)
def update_occupancy(pieces, occupancy):
    """Recompute occupancy in-place. During search, update it incrementally."""
    white = np.uint64(0)
    black = np.uint64(0)
    for piece in range(6):
        white |= pieces[piece]
        black |= pieces[piece + 6]
    occupancy[C.WHITE] = white
    occupancy[C.BLACK] = black
    occupancy[C.BOTH] = white | black


def validate_position(pieces, occupancy, state):
    """Check structural consistency, not full chess legality."""
    if not isinstance(pieces, np.ndarray) or pieces.shape != (12,) or pieces.dtype != np.uint64:
        raise ValueError("pieces must be np.uint64[12]")
    if not isinstance(occupancy, np.ndarray) or occupancy.shape != (3,) or occupancy.dtype != np.uint64:
        raise ValueError("occupancy must be np.uint64[3]")
    if not isinstance(state, np.ndarray) or state.shape != (5,) or state.dtype != np.int32:
        raise ValueError("state must be np.int32[5]")

    occupied = 0
    for bb in pieces:
        value = int(bb)
        if occupied & value:
            raise ValueError("Pieces overlap on a square")
        occupied |= value

    if int(pieces[C.WK]).bit_count() != 1 or int(pieces[C.BK]).bit_count() != 1:
        raise ValueError("Position must have exactly one king per side")

    white = 0
    black = 0
    for idx in range(6):
        white |= int(pieces[idx])
        black |= int(pieces[idx + 6])
    if (int(occupancy[C.WHITE]), int(occupancy[C.BLACK]), int(occupancy[C.BOTH])) != (white, black, white | black):
        raise ValueError("Occupancy does not match piece bitboards")

    side, castling, ep, halfmove, fullmove = map(int, state)
    if side not in (C.WHITE, C.BLACK):
        raise ValueError("Invalid side to move")
    if not 0 <= castling <= 15:
        raise ValueError("Invalid castling rights")
    if ep != -1:
        if not 0 <= ep < 64 or ep // 8 != (5 if side == C.WHITE else 2):
            raise ValueError("Invalid en passant target for side to move")
        if occupied & (1 << ep):
            raise ValueError("En passant target must be empty")
    if halfmove < 0 or fullmove < 1:
        raise ValueError("Invalid move counters")
    return True


def load_fen(fen):
    """Parse six-field FEN. Returns (pieces, occupancy, state)."""
    fields = fen.split()
    if len(fields) != 6:
        raise ValueError("FEN must contain exactly six fields")
    placement, active, castling, ep_text, half_text, full_text = fields

    pieces = np.zeros(12, dtype=np.uint64)
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise ValueError("FEN must contain eight ranks")

    for fen_rank, rank_text in enumerate(ranks):
        file = 0
        for char in rank_text:
            if char in "12345678":
                file += int(char)
            elif char in PIECE_TO_BB:
                if file >= 8:
                    raise ValueError("Too many squares in FEN rank")
                sq = (7 - fen_rank) * 8 + file
                pieces[PIECE_TO_BB[char]] |= np.uint64(1) << np.uint64(sq)
                file += 1
            else:
                raise ValueError(f"Invalid FEN character: {char!r}")
            if file > 8:
                raise ValueError("Too many squares in FEN rank")
        if file != 8:
            raise ValueError("Each FEN rank must contain exactly eight squares")

    if active not in ("w", "b"):
        raise ValueError("Invalid active color")
    side = C.WHITE if active == "w" else C.BLACK

    rights = 0
    bits = {"K": WK_CASTLE, "Q": WQ_CASTLE, "k": BK_CASTLE, "q": BQ_CASTLE}
    if castling != "-":
        if not castling or len(castling) > 4:
            raise ValueError("Invalid castling field")
        for char in castling:
            if char not in bits or rights & bits[char]:
                raise ValueError("Invalid or duplicate castling right")
            rights |= bits[char]

    if ep_text == "-":
        ep = -1
    else:
        if len(ep_text) != 2 or ep_text[0] not in "abcdefgh" or ep_text[1] not in "36":
            raise ValueError("Invalid en passant square")
        ep = (int(ep_text[1]) - 1) * 8 + ord(ep_text[0]) - ord("a")

    try:
        halfmove = int(half_text)
        fullmove = int(full_text)
    except ValueError as exc:
        raise ValueError("Invalid move counters") from exc
    # Restrict textual counters to unsigned decimal integers.
    if not half_text.isdecimal() or not full_text.isdecimal():
        raise ValueError("Invalid move counter syntax")
    if halfmove < 0 or fullmove < 1 or halfmove > np.iinfo(np.int32).max or fullmove > np.iinfo(np.int32).max:
        raise ValueError("Move counters out of range")

    occupancy = np.zeros(3, dtype=np.uint64)
    update_occupancy(pieces, occupancy)
    state = np.array([side, rights, ep, halfmove, fullmove], dtype=np.int32)
    validate_position(pieces, occupancy, state)
    return pieces, occupancy, state


def board_to_fen(pieces, occupancy, state):
    """Serialize a structurally valid position as a six-field FEN."""
    validate_position(pieces, occupancy, state)
    ranks = []
    for rank in range(7, -1, -1):
        result = []
        empty = 0
        for file in range(8):
            sq = rank * 8 + file
            piece = get_piece_at(pieces, sq)
            if piece == -1:
                empty += 1
            else:
                if empty:
                    result.append(str(empty))
                    empty = 0
                result.append(BB_TO_PIECE[int(piece)])
        if empty:
            result.append(str(empty))
        ranks.append("".join(result))

    side = "w" if state[SIDE] == C.WHITE else "b"
    castling = "".join(symbol for symbol, bit in (("K", 1), ("Q", 2), ("k", 4), ("q", 8)) if state[CASTLING] & bit) or "-"
    ep = int(state[EN_PASSANT])
    en_passant = "-" if ep == -1 else chr(ord("a") + ep % 8) + str(ep // 8 + 1)
    return f"{'/'.join(ranks)} {side} {castling} {en_passant} {int(state[HALFMOVE])} {int(state[FULLMOVE])}"


def print_board(pieces):
    """Debug-only terminal display (rank 8 at top)."""
    for rank in range(7, -1, -1):
        symbols = [BB_TO_PIECE.get(int(get_piece_at(pieces, rank * 8 + file)), ".") for file in range(8)]
        print(f"{rank + 1}  {' '.join(symbols)}")
    print("   a b c d e f g h")


# Packed board used in the search hot path.
WHITE_OCC = 12
BLACK_OCC = 13
BOTH_OCC = 14
PACKED_BOARD_SIZE = 15


def load_packed_fen(fen):
    pieces, occupancy, state = load_fen(fen)
    board = np.empty(PACKED_BOARD_SIZE, dtype=np.uint64)
    for i in range(12):
        board[i] = pieces[i]
    board[WHITE_OCC] = occupancy[0]
    board[BLACK_OCC] = occupancy[1]
    board[BOTH_OCC] = occupancy[2]
    return board, state
