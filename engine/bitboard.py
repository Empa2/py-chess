"""Portable native LLVM bitboard operations (Numba)."""

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic


@intrinsic
def _ctz32(typingctx, x):
    if x != types.uint32:
        return None

    def codegen(context, builder, sig, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return types.uint32(types.uint32), codegen


@njit(inline="always")
def ctz32(x):
    """Count trailing zero bits; zero returns 32."""
    return _ctz32(np.uint32(x))


@intrinsic
def _ctz64(typingctx, x):
    if x != types.uint64:
        return None

    def codegen(context, builder, sig, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return types.uint64(types.uint64), codegen


@intrinsic
def _clz64(typingctx, x):
    if x != types.uint64:
        return None

    def codegen(context, builder, sig, args):
        return builder.ctlz(args[0], ir.Constant(ir.IntType(1), 0))

    return types.uint64(types.uint64), codegen


@intrinsic
def _popcnt64(typingctx, x):
    if x != types.uint64:
        return None

    def codegen(context, builder, sig, args):
        return builder.ctpop(args[0])

    return types.uint64(types.uint64), codegen


# ============================================================
# BASIC BIT OPERATIONS
# ============================================================


@njit(inline="always")
def set_bit(bb, sq):
    """Set the bit at square sq."""
    return bb | (np.uint64(1) << sq)


@njit(inline="always")
def clear_bit(bb, sq):
    """Clear the bit at square sq."""
    return bb & ~(np.uint64(1) << sq)


@njit(inline="always")
def get_bit(bb, sq):
    """Return the bit value (0 or 1) at square sq."""
    return (bb >> sq) & np.uint64(1)


@njit(inline="always")
def pop_count(bb):
    return np.int64(_popcnt64(np.uint64(bb)))


@njit(inline="always")
def lsb(bb):
    """Index of lowest bit; zero returns 0 (legacy behaviour)."""
    return np.int64(_ctz64(np.uint64(bb))) & 63


@njit(inline="always")
def msb(bb):
    """Index of highest bit; zero returns 0 (legacy behaviour)."""
    return max(0, 63 - np.int64(_clz64(np.uint64(bb))))


@njit(inline="always")
def isolate_lsb(bb):
    """Return a bitboard containing only the least significant set bit."""
    return bb & (np.uint64(0) - bb)


@njit(inline="always")
def clear_lsb(bb):
    """Clear the least significant set bit. Requires bb != 0."""
    return bb & (bb - np.uint64(1))


@njit(inline="always")
def pop_lsb(bb):
    """Return the least significant bit index and remaining bitboard. Requires bb != 0."""
    sq = lsb(bb)
    return sq, clear_lsb(bb)
