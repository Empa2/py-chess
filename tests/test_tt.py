"""Independent TT tests; run python -m pytest tests/test_tt.py -q."""
import numpy as np
import pytest
from engine import tt as T


def table():
    return T.create_tt(0.0001)  # one bucket: deliberately force collisions


def probe(tt, key, depth=1, alpha=-100, beta=100, ply=0):
    return T.probe_tt(tt, np.uint64(key), depth, alpha, beta, ply)


def store(tt, key, depth, score, flag=T.TT_EXACT, move=0, ply=0):
    T.store_tt(tt, np.uint64(key), depth, score, flag, move, ply)


def test_memory_budget_and_capacity():
    tt = T.create_tt(1)
    assert T.tt_size_bytes(tt) <= 1024**2 + 1
    assert T.tt_capacity(tt) == T.WAYS * tt[T.ENTRIES].shape[0]
    assert (tt[T.ENTRIES].shape[0] & (tt[T.ENTRIES].shape[0] - 1)) == 0
    assert tt[T.ENTRIES]["depth"].dtype == np.int16
    assert tt[T.ENTRIES]["key"].dtype == np.uint64
    assert tt[T.ENTRIES].dtype.itemsize == 16
    assert tt[T.ENTRIES].ctypes.data % 64 == 0


def test_validation():
    for invalid in (0, -1, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            T.create_tt(invalid)


def test_empty_and_key_zero():
    tt = table()
    assert not probe(tt, 0)[0]
    store(tt, 0, 4, 42, move=1234)
    assert probe(tt, 0, 4) == (True, True, 42, 1234, 4, T.TT_EXACT)


def test_full_64bit_keys():
    tt = table()
    key = 0xFFFFFFFFFFFFFFFF
    store(tt, key, 5, 17)
    assert probe(tt, key)[0]
    assert not probe(tt, 0xFFFFFFFFFFFFFFFE)[0]


def test_exact_bound_and_depth():
    tt = table()
    store(tt, 123, 6, 23, T.TT_EXACT, 333)
    assert probe(tt, 123, 6, 40, 50)[1]
    found, cutoff, score, move, d, flag = probe(tt, 123, 7)
    assert found and not cutoff and move == 333 and score == 23 and d == 6


def test_lower_bound():
    tt = table()
    store(tt, 4, 5, 50, T.TT_LOWER)
    assert probe(tt, 4, 5, -10, 40)[1]
    assert not probe(tt, 4, 5, -10, 60)[1]


def test_upper_bound():
    tt = table()
    store(tt, 4, 5, -50, T.TT_UPPER)
    assert probe(tt, 4, 5, -40, 10)[1]
    assert not probe(tt, 4, 5, -60, 10)[1]


def test_depth_preference_same_key():
    tt = table()
    store(tt, 99, 10, 35, T.TT_EXACT, 111)
    store(tt, 99, 2, 900, T.TT_LOWER, 222)
    r = probe(tt, 99, 10)
    assert r[2] == 35 and r[3] == 222 and r[4] == 10 and r[5] == T.TT_EXACT


def test_new_deeper_replaces():
    tt = table()
    store(tt, 99, 3, 35)
    store(tt, 99, 9, 75)
    assert probe(tt, 99, 9)[2] == 75


def test_exact_priority_same_depth():
    tt = table()
    store(tt, 99, 5, 10, T.TT_EXACT)
    store(tt, 99, 5, 100, T.TT_UPPER)
    assert probe(tt, 99)[2] == 10
    store(tt, 99, 5, 15, T.TT_EXACT)
    assert probe(tt, 99)[2] == 15


def test_four_way_collision():
    tt = table()
    for k in (1, 2, 3, 4):
        store(tt, k, k, 10*k)
    assert all(probe(tt, k)[0] for k in (1, 2, 3, 4))
    store(tt, 5, 5, 50)
    assert probe(tt, 5)[0]
    assert not probe(tt, 1)[0]
    assert all(probe(tt, k)[0] for k in (2, 3, 4))


def test_stale_generation_is_preferred_victim():
    tt = table()
    for k in (1, 2, 3, 4):
        store(tt, k, 5, 5)
    T.new_generation(tt)
    store(tt, 1, 5, 7)  # refresh key 1
    store(tt, 5, 1, 1)
    assert probe(tt, 1)[0] and probe(tt, 5)[0]
    assert sum(probe(tt, k)[0] for k in (2, 3, 4)) == 2


def test_stale_same_key_replacement():
    tt = table()
    store(tt, 1, 10, 10)
    T.new_generation(tt)
    store(tt, 1, 2, 20)
    assert probe(tt, 1)[2] == 20


def test_clear_and_generation():
    tt = table()
    store(tt, 1, 8, 8)
    T.new_generation(tt)
    T.clear_tt(tt)
    assert int(tt[T.GENERATION][0]) == 0
    assert not probe(tt, 1)[0]


def test_mate_score_round_trip():
    for score in (0, 1200, -550, T.MATE_SCORE-8, -T.MATE_SCORE+8):
        for ply in (0, 3, 15):
            assert T.score_from_tt(T.score_to_tt(score, ply), ply) == score


def test_mate_distance_transposition():
    tt = table()
    store(tt, 27, 5, T.MATE_SCORE-10, ply=7)
    assert probe(tt, 27, 5, ply=2)[2] == T.MATE_SCORE-5
    store(tt, 28, 5, -T.MATE_SCORE+10, ply=7)
    assert probe(tt, 28, 5, ply=2)[2] == -T.MATE_SCORE+5


def test_wrong_flag_rejected():
    tt = table()
    with pytest.raises(ValueError):
        store(tt, 1, 2, 5, 5)


def test_depth_out_of_range_rejected():
    tt = table()
    with pytest.raises(ValueError):
        store(tt, 1, 32768, 5)


def test_prepare_retains_moves_not_positive_depth_bounds():
    tt = table()
    for key, flag in enumerate((T.TT_EXACT, T.TT_LOWER, T.TT_UPPER)):
        store(tt, key, 9, 300 if flag != T.TT_UPPER else -300, flag, 123, ply=4)
    T.prepare_tt_for_search(tt)
    for key in range(3):
        found, cutoff, _, move, depth, _ = probe(tt, key, depth=1, ply=2)
        assert found and not cutoff and move == 123 and depth == 0
    assert not probe(tt, 3)[0]
    T.new_generation(tt)
    store(tt, 0, 2, 45, move=456)
    assert probe(tt, 0, 2) == (True, True, 45, 456, 2, T.TT_EXACT)
    # Within one go, old iteration bounds still work.
    T.new_generation(tt)
    assert probe(tt, 0, 2)[1]
    T.prepare_tt_for_search(tt)
    assert not probe(tt, 0, 1)[1]


def test_prepare_generation_wrap():
    tt = table()
    tt[T.GENERATION][0] = 255
    store(tt, 42, 8, T.MATE_SCORE - 8, move=12)
    T.prepare_tt_for_search(tt)
    T.new_generation(tt)
    assert int(tt[T.GENERATION][0]) == 0
    assert probe(tt, 42, 1)[:2] == (True, False)
