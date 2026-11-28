import numpy as np
import pytest

from engine.nnue import HIDDEN, INPUTS, refresh_accumulators, evaluate_accumulators
from engine.nnue_accumulator import update_accumulator, update_accumulator_stack


def board(*ps):
    b = np.zeros(12, dtype=np.uint64)
    for p, sq in ps:
        b[p] |= np.uint64(1) << np.uint64(sq)
    return b


@pytest.fixture(scope="module")
def ft_bias():
    rng = np.random.default_rng(123)
    return rng.integers(-20, 21, size=(INPUTS, HIDDEN), dtype=np.int16), rng.integers(-100, 101, size=HIDDEN, dtype=np.int16)


@pytest.mark.parametrize("before,after,params", [
    ([(5,4),(11,60),(1,6)], [(5,4),(11,60),(1,21)], (1,6,21,-1,-1,-1,-1,-1)),  # Ng1-f3
    ([(5,4),(11,60),(1,6),(6,21)], [(5,4),(11,60),(1,21)], (1,6,21,6,21,-1,-1,-1)), # capture
    ([(5,4),(11,60),(0,36),(6,35)], [(5,4),(11,60),(0,43)], (0,36,43,6,35,-1,-1,-1)), # ep
    ([(5,4),(3,7),(11,60)], [(5,6),(3,5),(11,60)], (5,4,6,-1,-1,-1,7,5)), # castle
    ([(5,4),(11,60),(0,48)], [(5,4),(11,60),(4,56)], (0,48,56,-1,-1,4,-1,-1)), # promo
])
def test_deltas_exact(before,after,params,ft_bias):
    ft,bias=ft_bias
    old=np.empty((2,HIDDEN),np.int32); new=np.empty_like(old); ref=np.empty_like(old)
    refresh_accumulators(board(*before),ft,bias,old)
    update_accumulator(old,new,ft,*params)
    refresh_accumulators(board(*after),ft,bias,ref)
    np.testing.assert_array_equal(new,ref)
    # Next ply should be identical, and unmake is a stack-index rollback
    stack=np.empty((3,2,HIDDEN),np.int32)
    stack[0]=old
    update_accumulator_stack(stack,0,ft,*params)
    np.testing.assert_array_equal(stack[1],ref)
    np.testing.assert_array_equal(stack[0],old)
    out=np.zeros(256,dtype=np.int16)
    assert evaluate_accumulators(new,0,out,0)==evaluate_accumulators(ref,0,out,0)
