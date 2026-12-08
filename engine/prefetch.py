"""Low-level memory prefetch helpers for Numba."""

from llvmlite import ir
from numba import types
from numba.extending import intrinsic


@intrinsic
def prefetch_read(typingctx, address):
    """Prefetch a memory address for reading with high locality."""

    if address != types.uintp:
        return None

    signature = types.void(address)

    def codegen(context, builder, sig, args):
        ptr = builder.inttoptr(args[0], ir.IntType(8).as_pointer())

        i32 = ir.IntType(32)

        # Explicit LLVM function signature.
        function_type = ir.FunctionType(ir.VoidType(), [ptr.type, i32, i32, i32])

        prefetch = builder.module.declare_intrinsic("llvm.prefetch", [ptr.type], fnty=function_type)

        builder.call(
            prefetch,
            [
                ptr,
                ir.Constant(i32, 0),  # Read
                ir.Constant(i32, 3),  # High temporal locality
                ir.Constant(i32, 1),  # Data cache
            ],
        )

        return context.get_dummy_value()

    return signature, codegen
