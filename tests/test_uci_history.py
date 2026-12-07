"""V17a.1: real UCI history, lifecycle and search integration."""
import numpy as np
import pytest
import uci
from engine.board import START_FEN, load_fen, SIDE, CASTLING, EN_PASSANT, HALFMOVE
from engine.zobrist import compute_hash
from engine.rules import repetition_count
from engine.search import search, ALL_CHECKS, CHECK_REPETITION
from engine.search_legacy import _draw_info

CYCLE = 'g1f3 g8f6 f3g1 f6g8'.split()


def key(fen):
    pieces, _, state = load_fen(fen)
    return int(compute_hash(pieces, state[SIDE], state[CASTLING], state[EN_PASSANT]))


def test_startpos_history():
    assert uci.parse_position('position startpos') == (START_FEN, (key(START_FEN),))


@pytest.mark.parametrize('moves', [CYCLE, ['e2e4', 'e7e5', 'g1f3', 'b8c6']])
def test_history_after_moves(moves):
    fen, history = uci.apply_uci_moves(START_FEN, moves)
    assert len(history) == len(moves) + 1
    assert history == tuple(key(uci.apply_uci_moves(START_FEN, moves[:i])[0])
                            for i in range(len(moves) + 1))
    assert history[-1] == key(fen)


@pytest.mark.parametrize('fen,moves', [
    ('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', ['e1g1', 'e8c8']),
    ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', ['e5d6']),
    ('4k3/P7/8/8/8/8/8/4K3 w - - 0 1', ['a7a8q']),
    ('4k3/8/8/8/8/8/4P3/4K3 w - - 42 23', ['e2e4']),
])
def test_fen_with_special_moves(fen, moves):
    final, history = uci.parse_position('position fen ' + fen + ' moves ' + ' '.join(moves))
    assert history[0] == key(fen)
    assert history[-1] == key(final)
    assert len(history) == len(moves) + 1
    assert uci.parse_position('position fen ' + final) == (final, (key(final),))
    assert history == tuple(key(uci.apply_uci_moves(fen, moves[:i])[0])
                            for i in range(len(moves) + 1))


@pytest.mark.parametrize('cycles,expected', [(1, (0, 0)), (2, (0, 1)), (4, (1, 1))])
def test_real_repetition(cycles, expected):
    fen, history = uci.apply_uci_moves(START_FEN, CYCLE * cycles)
    pieces, _, state = load_fen(fen)
    hashes = np.asarray(history, dtype=np.uint64)
    assert repetition_count(hashes, len(hashes), state[HALFMOVE]) == cycles + 1
    assert _draw_info(pieces, state, hashes, len(hashes)-1, 0) == expected
    # Same repetition gate disabled by null-move subtrees; not a full NMP test.
    assert _draw_info(pieces, state, hashes, len(hashes)-1, 0,
                      ALL_CHECKS & ~CHECK_REPETITION) == (0, 0)


def test_irreversible_move():
    fen, history = uci.apply_uci_moves(START_FEN, CYCLE * 2 + ['e2e4'])
    _, _, state = load_fen(fen)
    assert state[HALFMOVE] == 0
    assert repetition_count(np.asarray(history, dtype=np.uint64), len(history), 0) == 1


def test_history_forwarded_and_reset(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(uci, 'search', lambda **kwargs: calls.append(kwargs))
    engine = uci.UCIEngine()
    assert engine.position_history == (key(START_FEN),)
    command = 'position startpos moves ' + ' '.join(CYCLE * 2)
    engine.handle(command)
    expected = uci.parse_position(command)
    engine.handle('go depth 1')
    engine.thread.join(timeout=10)
    assert not engine.thread.is_alive()
    assert len(calls) == 1
    assert (calls[0]['fen'], calls[0]['position_history']) == expected
    assert 'bestmove ' in capsys.readouterr().out
    engine.handle('ucinewgame')
    assert (engine.fen, engine.position_history) == (START_FEN, (key(START_FEN),))
    assert calls[0]['position_history'] == expected[1]
    engine.handle(command)
    engine.handle('position startpos')
    assert engine.position_history == (key(START_FEN),)


def test_invalid_position_preserves_history():
    engine = uci.UCIEngine()
    engine.handle('position startpos moves g1f3')
    previous = engine.fen, engine.position_history
    with pytest.raises(ValueError):
        engine.handle('position startpos moves e2e4 e7e4')
    assert (engine.fen, engine.position_history) == previous


def test_search_root_not_counted_twice_and_fivefold():
    # Four occurrences must not become an automatic fivefold draw at root.
    fen, history = uci.apply_uci_moves(START_FEN, CYCLE * 3)
    result = search(fen=fen, position_history=history, max_depth=1, tt_mb=1, verbose=False)
    assert result['move'] != 0
    fen, history = uci.apply_uci_moves(START_FEN, CYCLE * 4)
    result = search(fen=fen, position_history=history, max_depth=1, tt_mb=1, verbose=False)
    assert result['move'] == 0 and result['score'] == 0
    # Identical FEN without earlier history is not an automatic draw.
    result = search(fen=fen, max_depth=1, tt_mb=1, verbose=False)
    assert result['move'] != 0


def test_search_history_buffer(monkeypatch):
    # Exercise public search() setup without compiling the entire root kernel.
    import importlib
    search_module = importlib.import_module('engine.search')
    seen = []

    def root(*args):
        hashes, offset = args[6][search_module.HASHES_OFFSET:], args[15]
        seen.append((tuple(int(x) for x in hashes[:offset + 1]), offset))
        return 0, 0

    monkeypatch.setattr(search_module, '_root', root)
    fen, history = uci.apply_uci_moves(START_FEN, CYCLE * 2)
    search(fen=fen, position_history=history, max_depth=1, tt_mb=1, verbose=False)
    assert seen.pop() == (history, len(history) - 1)
    fen, history = uci.apply_uci_moves(START_FEN, CYCLE * 2 + ['e2e4'])
    search(fen=fen, position_history=history, max_depth=1, tt_mb=1, verbose=False)
    assert seen.pop() == ((history[-1],), 0)
