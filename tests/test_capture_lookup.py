"""Capture lookup must match the original scan, including EP victim squares."""
import pytest
from engine.board import START_FEN, load_packed_fen
from engine.make_move import _find_piece, _find_captured_packed

@pytest.mark.parametrize('fen', [
    START_FEN,
    'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',
    '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1',
    '4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1',
    '1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1',
    '4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1',
])
def test_capture_lookup_matches_scan(fen):
    board, _ = load_packed_fen(fen)
    for side in range(2):
        for square in range(64):
            assert _find_captured_packed(board, square, side) == _find_piece(board, square, side)
