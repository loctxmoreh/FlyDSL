# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Scalar integer atomics and memory fences on the ``fx`` surface.

The pre-existing ``fx.UniversalAtomic`` copy atom covers *fire-and-forget*
reductions (split-K accumulation): it discards the pre-op value and pins the
ordering to ``monotonic``. Lock-free queues and flag protocols need the other
shape -- a scalar RMW that *returns the old value*, with a caller-chosen scope
and ordering. That is what this module provides.

Everything lowers to ``llvm.atomicrmw`` / ``llvm.cmpxchg`` / atomic
``llvm.load`` / ``llvm.store`` / ``llvm.fence`` with an AMDGPU sync-scope
string, so the backend picks the right ``global_atomic_*`` / ``ds_*``
instruction and cache-bypass bits for the target.

``index`` is a plain element offset from the target's *base* address; the
tensor's layout is not applied. Targets are therefore required to be rank-1 and
unit-stride (see :func:`_check_flat_target`) rather than silently addressing the
wrong element through a 2-D or strided view.

NOTE (gfx90a / CDNA2): the chip has agent(device)-scope integer atomics and RMW
with ``glc``, but no ``sc0``/``sc1`` cache-control bits, so *system* scope
(coherent with the host or a peer GPU) cannot be expressed. ``scope="sys"``
therefore fails fast here rather than silently compiling to agent scope.
"""

from ..._mlir import ir
from ..._mlir.dialects import arith as std_arith
from ..._mlir.dialects import llvm
from ..meta import dsl_loc_tracing
from ..typing import AddressSpace, address_space_from_attr, as_dsl_value, as_ir_value

__all__ = [
    "atomic_add",
    "atomic_sub",
    "atomic_and",
    "atomic_or",
    "atomic_xor",
    "atomic_max",
    "atomic_min",
    "atomic_umax",
    "atomic_umin",
    "atomic_xchg",
    "atomic_cas",
    "atomic_load",
    "atomic_store",
    "fence",
]

# Public scope spelling -> AMDGPU LLVM sync-scope string.
# "" is LLVM's default sync scope, i.e. *system* scope.
_SCOPES = {
    "sys": "",
    "system": "",
    "device": "agent",
    "agent": "agent",
    "workgroup": "workgroup",
    "block": "workgroup",
    "wave": "wavefront",
    "wavefront": "wavefront",
    "thread": "singlethread",
    "singlethread": "singlethread",
}

_ORDERINGS = {
    "relaxed": llvm.AtomicOrdering.monotonic,
    "monotonic": llvm.AtomicOrdering.monotonic,
    "acquire": llvm.AtomicOrdering.acquire,
    "release": llvm.AtomicOrdering.release,
    "acq_rel": llvm.AtomicOrdering.acq_rel,
    "seq_cst": llvm.AtomicOrdering.seq_cst,
}

# LLVM AS per address space, mirroring mapToLLVMAddressSpace in FlyToROCDL.cpp.
_LLVM_ADDRESS_SPACE = {
    AddressSpace.Generic: 0,
    AddressSpace.Global: 1,
    AddressSpace.Shared: 3,
    AddressSpace.Register: 5,
}

# Architectures without sc0/sc1, i.e. no system-scope coherence.
_NO_SYSTEM_SCOPE_PREFIXES = ("gfx90a", "gfx908", "gfx906", "gfx900")


def _resolve_scope(scope):
    if scope not in _SCOPES:
        raise ValueError(f"unknown atomic scope {scope!r}; expected one of {sorted(_SCOPES)}")
    syncscope = _SCOPES[scope]
    if syncscope == "":
        from ...runtime.device import get_rocm_arch

        arch = get_rocm_arch() or ""
        if arch.startswith(_NO_SYSTEM_SCOPE_PREFIXES):
            raise NotImplementedError(
                f"scope={scope!r} (system scope) is not available on {arch}: CDNA2 and older "
                "have no sc0/sc1 cache-control bits, so an atomic cannot be made coherent with "
                'the host or a peer GPU. Use scope="device" for on-GPU synchronization.'
            )
    return syncscope


def _resolve_ordering(ordering, *, kind):
    if ordering not in _ORDERINGS:
        raise ValueError(f"unknown atomic ordering {ordering!r}; expected one of {sorted(_ORDERINGS)}")
    if kind == "load" and ordering in ("release", "acq_rel"):
        raise ValueError(f"an atomic load cannot have ordering {ordering!r}; use 'acquire' or 'seq_cst'")
    if kind == "store" and ordering in ("acquire", "acq_rel"):
        raise ValueError(f"an atomic store cannot have ordering {ordering!r}; use 'release' or 'seq_cst'")
    return _ORDERINGS[ordering]


def _int_type_of(dst):
    ty = dst.type
    elem = getattr(ty, "element_type", None)
    if elem is None:
        raise TypeError(f"atomic target must be a tensor or pointer, got {ty}")
    if not isinstance(elem, ir.IntegerType):
        raise TypeError(
            f"integer atomics require an integer element type, got {elem}. "
            "For float reductions use the fx.UniversalAtomic / BufferAtomic copy atoms."
        )
    if elem.width not in (32, 64):
        raise TypeError(f"integer atomics support i32 and i64 element types, got {elem}")
    return elem


def _check_flat_target(dst):
    """Require a flat, unit-stride target.

    ``index`` is a plain element offset from the target's *base* address: the
    tensor's layout is not applied, so a multi-dimensional or strided view would
    address the wrong element. Reject those instead of mis-addressing silently.
    Pointers carry no layout and are always flat.
    """
    layout = getattr(dst, "layout", None)
    if layout is None:
        return
    try:
        stride = dst.stride.to_py_value()
    except Exception:
        return
    if isinstance(stride, tuple):
        raise TypeError(
            f"atomics take a flat element index from the target's base and do not apply its "
            f"layout, so the target must be rank-1; got {layout}. Pass a flattened view "
            f"(e.g. fx.make_view(fx.get_iter(t), fx.make_layout(n, 1))) and compute the "
            f"index yourself."
        )
    if not (isinstance(stride, int) and stride == 1):
        raise TypeError(
            f"atomics require a unit-stride target, got stride {stride} in {layout}; "
            f"a strided view would address the wrong element."
        )


def _base_address_i64(dst, llvm_as):
    """Base address of a fly memref / plain memref / pointer, as an ``i64``.

    Same primitives ``expr/rocdl/tdm_ops.py`` uses. Inlined rather than shared with
    ``kernels.common.buffer_ops.extract_base_index``, because ``expr/`` must not
    import from ``kernels/``.
    """
    from ..._mlir.dialects import fly as _fly
    from ..._mlir.dialects import memref as _memref

    i64 = ir.IntegerType.get_signless(64)
    raw = as_ir_value(dst)
    try:
        ir.MemRefType(raw.type)
    except ValueError:
        ptr = _fly.extract_aligned_pointer_as_index(ir.Type.parse(f"!llvm.ptr<{llvm_as}>"), raw)
        return llvm.PtrToIntOp(i64, ptr).result
    return std_arith.IndexCastOp(i64, _memref.extract_aligned_pointer_as_index(raw)).result


def _elem_ptr(dst, index, elem_ty):
    """Raw ``!llvm.ptr<AS>`` for element ``index`` of tensor/pointer ``dst``."""
    _check_flat_target(dst)
    space = address_space_from_attr(dst.type.address_space)
    llvm_as = _LLVM_ADDRESS_SPACE.get(space)
    if llvm_as is None:
        raise TypeError(f"atomics are not supported on address space {space}")

    i64 = ir.IntegerType.get_signless(64)
    idx_ty = ir.IndexType.get()
    base = _base_address_i64(dst, llvm_as)

    # A Python int folds straight into the byte offset. Note `as_ir_value` would
    # materialize it as an *i32* constant, so it has to be handled first.
    if isinstance(index, int) and not isinstance(index, bool):
        off = std_arith.ConstantOp(i64, ir.IntegerAttr.get(i64, index * (elem_ty.width // 8))).result
    else:
        off = as_ir_value(index)
        if off.type == idx_ty:
            off = std_arith.IndexCastOp(i64, off).result
        elif off.type != i64:
            off = std_arith.ExtSIOp(i64, off).result
        scale = std_arith.ConstantOp(i64, ir.IntegerAttr.get(i64, elem_ty.width // 8)).result
        off = std_arith.MulIOp(off, scale).result

    addr = std_arith.AddIOp(base, off).result
    return llvm.IntToPtrOp(ir.Type.parse(f"!llvm.ptr<{llvm_as}>"), addr).result


def _coerce_operand(val, elem_ty):
    # Python ints adopt the target's width; `as_ir_value` would pin them to i32
    # and then trip the type check below on an i64 target.
    if isinstance(val, int) and not isinstance(val, bool):
        return std_arith.ConstantOp(elem_ty, ir.IntegerAttr.get(elem_ty, val)).result
    raw = as_ir_value(val)
    if raw.type != elem_ty:
        raise TypeError(f"atomic operand type {raw.type} does not match target element type {elem_ty}")
    return raw


def _rmw(bin_op, dst, index, val, scope, ordering):
    elem_ty = _int_type_of(dst)
    syncscope = _resolve_scope(scope)
    order = _resolve_ordering(ordering, kind="rmw")
    ptr = _elem_ptr(dst, index, elem_ty)
    operand = _coerce_operand(val, elem_ty)
    op = llvm.AtomicRMWOp(bin_op, ptr, operand, order, syncscope=syncscope)
    return as_dsl_value(op.res)


@dsl_loc_tracing
def atomic_add(dst, index, val, *, scope="device", ordering="relaxed"):
    """Atomically add ``val`` to ``dst[index]``; returns the value read before the add."""
    return _rmw(llvm.AtomicBinOp.add, dst, index, val, scope, ordering)


@dsl_loc_tracing
def atomic_sub(dst, index, val, *, scope="device", ordering="relaxed"):
    """Atomically subtract ``val`` from ``dst[index]``; returns the previous value."""
    return _rmw(llvm.AtomicBinOp.sub, dst, index, val, scope, ordering)


@dsl_loc_tracing
def atomic_and(dst, index, val, *, scope="device", ordering="relaxed"):
    """Atomic bitwise and into ``dst[index]``; returns the previous value."""
    return _rmw(llvm.AtomicBinOp._and, dst, index, val, scope, ordering)


@dsl_loc_tracing
def atomic_or(dst, index, val, *, scope="device", ordering="relaxed"):
    """Atomic bitwise or into ``dst[index]``; returns the previous value."""
    return _rmw(llvm.AtomicBinOp._or, dst, index, val, scope, ordering)


@dsl_loc_tracing
def atomic_xor(dst, index, val, *, scope="device", ordering="relaxed"):
    """Atomic bitwise xor into ``dst[index]``; returns the previous value."""
    return _rmw(llvm.AtomicBinOp._xor, dst, index, val, scope, ordering)


@dsl_loc_tracing
def atomic_max(dst, index, val, *, scope="device", ordering="relaxed"):
    """Signed atomic max into ``dst[index]``; returns the previous value."""
    return _rmw(llvm.AtomicBinOp.max, dst, index, val, scope, ordering)


@dsl_loc_tracing
def atomic_min(dst, index, val, *, scope="device", ordering="relaxed"):
    """Signed atomic min into ``dst[index]``; returns the previous value."""
    return _rmw(llvm.AtomicBinOp.min, dst, index, val, scope, ordering)


@dsl_loc_tracing
def atomic_umax(dst, index, val, *, scope="device", ordering="relaxed"):
    """Unsigned atomic max into ``dst[index]``; returns the previous value."""
    return _rmw(llvm.AtomicBinOp.umax, dst, index, val, scope, ordering)


@dsl_loc_tracing
def atomic_umin(dst, index, val, *, scope="device", ordering="relaxed"):
    """Unsigned atomic min into ``dst[index]``; returns the previous value."""
    return _rmw(llvm.AtomicBinOp.umin, dst, index, val, scope, ordering)


@dsl_loc_tracing
def atomic_xchg(dst, index, val, *, scope="device", ordering="relaxed"):
    """Atomically store ``val`` into ``dst[index]``; returns the previous value."""
    return _rmw(llvm.AtomicBinOp.xchg, dst, index, val, scope, ordering)


@dsl_loc_tracing
def atomic_cas(dst, index, expected, desired, *, scope="device", ordering="acq_rel"):
    """Atomic compare-and-swap on ``dst[index]``.

    Returns ``(old, success)``: the value read, and whether it equalled
    ``expected`` (i.e. whether ``desired`` was stored). Spin on ``success`` to
    build a lock.
    """
    elem_ty = _int_type_of(dst)
    syncscope = _resolve_scope(scope)
    order = _resolve_ordering(ordering, kind="rmw")
    # LLVM requires the failure ordering to be no stronger than success, and
    # never release/acq_rel.
    fail_order = llvm.AtomicOrdering.monotonic
    if order in (llvm.AtomicOrdering.acquire, llvm.AtomicOrdering.acq_rel):
        fail_order = llvm.AtomicOrdering.acquire
    elif order == llvm.AtomicOrdering.seq_cst:
        fail_order = llvm.AtomicOrdering.seq_cst
    ptr = _elem_ptr(dst, index, elem_ty)
    op = llvm.AtomicCmpXchgOp(
        ptr,
        _coerce_operand(expected, elem_ty),
        _coerce_operand(desired, elem_ty),
        order,
        fail_order,
        syncscope=syncscope,
    )
    i1 = ir.IntegerType.get_signless(1)
    old = llvm.ExtractValueOp(elem_ty, op.res, [0]).res
    success = llvm.ExtractValueOp(i1, op.res, [1]).res
    return as_dsl_value(old), as_dsl_value(success)


@dsl_loc_tracing
def atomic_load(dst, index, *, scope="device", ordering="relaxed"):
    """Atomically read ``dst[index]``.

    Use ``ordering="acquire"`` when the loaded value gates reads of a payload
    another workgroup published with a release store.
    """
    elem_ty = _int_type_of(dst)
    syncscope = _resolve_scope(scope)
    order = _resolve_ordering(ordering, kind="load")
    ptr = _elem_ptr(dst, index, elem_ty)
    op = llvm.LoadOp(elem_ty, ptr, alignment=elem_ty.width // 8, ordering=order, syncscope=syncscope)
    return as_dsl_value(op.res)


@dsl_loc_tracing
def atomic_store(dst, index, val, *, scope="device", ordering="relaxed"):
    """Atomically write ``val`` to ``dst[index]``.

    Use ``ordering="release"`` to publish a payload written before this store.
    """
    elem_ty = _int_type_of(dst)
    syncscope = _resolve_scope(scope)
    order = _resolve_ordering(ordering, kind="store")
    ptr = _elem_ptr(dst, index, elem_ty)
    llvm.StoreOp(
        _coerce_operand(val, elem_ty),
        ptr,
        alignment=elem_ty.width // 8,
        ordering=order,
        syncscope=syncscope,
    )


@dsl_loc_tracing
def fence(*, scope="device", ordering="acq_rel"):
    """Emit a memory fence at ``scope``.

    Orders the *surrounding non-atomic* accesses, which plain relaxed atomics do
    not. A producer publishing a tile then releasing a consumer's counter needs
    either a release-ordered atomic or ``fence(ordering="release")`` before a
    relaxed one.
    """
    syncscope = _resolve_scope(scope)
    order = _resolve_ordering(ordering, kind="fence")
    llvm.FenceOp(order, syncscope=syncscope)
