"""Small Numba-friendly LERF bitboard primitives."""
import numpy as np
from numba import njit
DEBRUIJN = np.uint64(0x03f79d71b4cb0a89)
LSB_LOOKUP = np.array([
 0,1,48,2,57,49,28,3,61,58,50,42,38,29,17,4,
 62,55,59,36,53,51,43,22,45,39,33,30,24,18,12,5,
 63,47,56,27,60,41,37,16,54,35,52,21,44,32,23,11,
 46,26,40,15,34,20,31,10,25,14,19,9,13,8,7,6
],dtype=np.uint8)
@njit(inline='always')
def lsb(bb):
    """Index of lowest set bit; requires bb != 0 and type uint64."""
    isolated = bb & (np.uint64(0)-bb)
    return int(LSB_LOOKUP[(isolated*DEBRUIJN)>>np.uint64(58)])
