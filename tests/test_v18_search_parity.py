"""Check production search against the pre-consolidation reference layout."""
import pytest
from engine.search import search
from engine.search_legacy import search as reference_search
from engine.board import START_FEN

@pytest.mark.parametrize('fen', [START_FEN,
    'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
    '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1',
    '1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1'])
def test_production_search_parity(fen):
    opts = dict(fen=fen, max_depth=3, tt_mb=1, verbose=False,
                dynamic_lmr=False, collect_pv=True)
    a, b = search(**opts), reference_search(**opts)
    for key in ('bestmove', 'score', 'nodes', 'qnodes', 'depth', 'pv'):
        assert a[key] == b[key], key
