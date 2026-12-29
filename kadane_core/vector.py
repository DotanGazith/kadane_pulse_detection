"""Explicit 16-lane float32 vector code for the SIMD kernels, emitted as LLVM IR by Numba intrinsics.

LLVM's loop vectorizer serves the lane loops of :mod:`kadane_core.simd` well, but with the lane loop
innermost every recurrence's state goes to memory between rows, each short loop is guarded by
runtime alias checks, and a kernel that needs several rows at once walks the block in an order the
hardware prefetchers follow poorly. The helpers here write the vector code directly, inside the
code generators of ``@intrinsic`` functions: a value is a ``<16 x float>`` (one 512-bit register on
AVX-512, two on AVX2, four on NEON: LLVM legalizes it for the target), state stays in registers
across a loop, and loads follow the block row by row.

The arithmetic is exactly the IR written: no fast-math flags, additions in the order given, and
``vmax(a, b)`` is ``a > b ? a : b``, so a kernel built from these helpers can reproduce its scalar
oracle bit for bit.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from llvmlite import ir
from numba.core import cgutils

W = 16  # lanes per vector
F32 = ir.FloatType()
I1 = ir.IntType(1)
I32 = ir.IntType(32)
I64 = ir.IntType(64)
VEC = ir.VectorType(F32, W)
IVEC = ir.VectorType(I32, W)
MASK = ir.VectorType(I1, W)
_I8P = ir.IntType(8).as_pointer()

for_range = cgutils.for_range  # ``with for_range(builder, count) as loop:`` (index ``loop.index``)


def const(value: int) -> ir.Constant:
    """An ``i64`` constant (indices and offsets)."""
    return ir.Constant(I64, value)


def fvec(value: float) -> ir.Constant:
    """A float32 vector constant with ``value`` in every lane."""
    return ir.Constant(VEC, [float(value)] * W)


def array_parts(context: Any, builder: ir.IRBuilder, aty: Any, value: Any) -> tuple[Any, list[Any], list[Any]]:
    """(data pointer, strides in items, shape) of a Numba array argument of 4-byte items."""
    a = context.make_array(aty)(context, builder, value)
    strides = cgutils.unpack_tuple(builder, a.strides, aty.ndim)
    return a.data, [builder.sdiv(s, const(4)) for s in strides], cgutils.unpack_tuple(builder, a.shape, aty.ndim)


def _vptr(builder: ir.IRBuilder, base: Any, offset: Any, vty: ir.Type = VEC, inbounds: bool = True) -> Any:
    return builder.bitcast(builder.gep(base, [offset], inbounds=inbounds), vty.as_pointer())


def load(builder: ir.IRBuilder, base: Any, offset: Any, vty: ir.Type = VEC) -> Any:
    """The 16 items at ``base + offset`` (items, not bytes)."""
    return builder.load(_vptr(builder, base, offset, vty), align=4, typ=vty)


def store(builder: ir.IRBuilder, value: Any, base: Any, offset: Any) -> None:
    builder.store(value, _vptr(builder, base, offset, value.type), align=4)


def lane_mask(builder: ir.IRBuilder, first: Any, n_lanes: Any) -> Any:
    """``first + i < n_lanes`` for the 16 lanes ``i``: the valid lanes of a partial column group."""
    lanes = ir.Constant(ir.VectorType(I64, W), list(range(W)))
    return builder.icmp_signed(
        "<", builder.add(splat(builder, first, ir.VectorType(I64, W)), lanes), splat(builder, n_lanes, ir.VectorType(I64, W))
    )


def load_masked(builder: ir.IRBuilder, base: Any, offset: Any, mask: Any) -> Any:
    """:func:`load` of the lanes in ``mask`` only (the others read as zero and touch no memory, so
    their addresses may lie past the array: the pointer is formed without ``inbounds``)."""
    fnty = ir.FunctionType(VEC, [VEC.as_pointer(), I32, MASK, VEC])
    fn = cgutils.get_or_insert_function(builder.module, fnty, "llvm.masked.load.v16f32.p0v16f32")
    ptr = _vptr(builder, base, offset, inbounds=False)
    return builder.call(fn, [ptr, ir.Constant(I32, 4), mask, ir.Constant(VEC, [0.0] * W)])


def vmax(builder: ir.IRBuilder, a: Any, b: Any) -> Any:
    """Lane-wise ``a > b ? a : b`` (one ``vmaxps``)."""
    return builder.select(builder.fcmp_ordered(">", a, b), a, b)


def max_tree(builder: ir.IRBuilder, values: Sequence[Any]) -> Any:
    """Lane-wise maximum of a power-of-two number of vectors, as a balanced tree."""
    vals = list(values)
    while len(vals) > 1:
        vals = [vmax(builder, vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
    return vals[0]


def pair_sums(builder: ir.IRBuilder, values: Sequence[Any]) -> list[Any]:
    """``values[2j] + values[2j + 1]``: one halving of a pairwise-sum pyramid."""
    return [builder.fadd(values[2 * j], values[2 * j + 1]) for j in range(len(values) // 2)]


def splat(builder: ir.IRBuilder, scalar: Any, vty: ir.VectorType) -> Any:
    """``scalar`` in every lane of a vector of type ``vty``."""
    zero = ir.Constant(vty, [0.0 if isinstance(vty.element, ir.FloatType) else 0] * vty.count)
    v = builder.insert_element(zero, scalar, ir.Constant(I32, 0))
    return builder.shuffle_vector(v, v, ir.Constant(ir.VectorType(I32, vty.count), [0] * vty.count))


def prefetch(builder: ir.IRBuilder, base: Any, offset: Any, locality: int = 1) -> None:
    """Hint the line holding ``base + offset`` into the cache (``locality`` 1: L2 on x86). The address
    may lie past the array: a prefetch never faults."""
    fnty = ir.FunctionType(ir.VoidType(), [_I8P, I32, I32, I32])
    fn = cgutils.get_or_insert_function(builder.module, fnty, "llvm.prefetch.p0i8")
    ptr = builder.bitcast(builder.gep(base, [offset]), _I8P)
    builder.call(fn, [ptr, ir.Constant(I32, 0), ir.Constant(I32, locality), ir.Constant(I32, 1)])


def loop(
    builder: ir.IRBuilder,
    count: Any,
    init: Sequence[Any],
    body: Callable[[Any, list[Any]], list[Any]],
) -> list[Any]:
    """``for i in range(count)`` with the values ``init`` carried in registers: ``body(i, values)``
    returns the next values. Returns the values after the loop (``init`` when ``count <= 0``)."""
    fn = builder.function
    before = builder.block
    head = fn.append_basic_block("vec.loop")
    after = fn.append_basic_block("vec.after")
    builder.cbranch(builder.icmp_signed(">", count, const(0)), head, after)
    builder.position_at_end(head)
    i = builder.phi(I64)
    i.add_incoming(const(0), before)
    current = []
    for v in init:
        p = builder.phi(v.type)
        p.add_incoming(v, before)
        current.append(p)
    new = body(i, current)
    i_next = builder.add(i, const(1))
    end = builder.block
    i.add_incoming(i_next, end)
    for p, v in zip(current, new):
        p.add_incoming(v, end)
    builder.cbranch(builder.icmp_signed("<", i_next, count), head, after)
    builder.position_at_end(after)
    out = []
    for v0, v1 in zip(init, new):
        p = builder.phi(v0.type)
        p.add_incoming(v0, before)
        p.add_incoming(v1, end)
        out.append(p)
    return out
