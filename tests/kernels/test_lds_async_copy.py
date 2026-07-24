#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Async global->LDS copy (``buffer_load ... lds``) and its per-arch width limit.

CDNA2 only has the dword form of the LDS-DMA; the dwordx2/x4 forms are CDNA3+.
Asking for a wider atom used to reach the AMDGPU backend and abort the *process*
with ``LLVM ERROR: Do not know how to expand this operator's operand!`` -- no
Python traceback, nothing to catch -- so ``BufferCopyLDS`` now fails fast.
"""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.runtime.device import get_rocm_arch

try:
    import torch
except ImportError:
    torch = None

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

if torch is None or not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available", allow_module_level=True)

_ARCH = str(get_rocm_arch() or "")
_MAX_BITS = 32 if _ARCH.startswith(("gfx90a", "gfx908", "gfx906", "gfx900")) else 128

THREADS = 256
NTILES = 8


@flyc.kernel
def dma_kernel(X: fx.Tensor, Out: fx.Tensor, ntiles: fx.Constexpr[int], bits: fx.Constexpr[int]):
    elems = bits // 32
    tile = THREADS * elems

    @fx.struct
    class Smem:
        buf0: fx.Array[fx.Float32, tile]
        buf1: fx.Array[fx.Float32, tile]

    tid = fx.thread_idx.x
    Xb = fx.rocdl.make_buffer_tensor(X)
    gX = fx.logical_divide(Xb, fx.make_layout(1, 1))

    lds = fx.SharedAllocator().allocate(Smem).peek()
    ptrs = [lds.buf0.ptr, lds.buf1.ptr]
    dma = fx.make_copy_atom(fx.rocdl.BufferCopyLDS(bits), bits)

    def prefetch(t, stage):
        dst = fx.make_view(fx.add_offset(ptrs[stage], tid * elems), fx.make_layout(1, 1))
        fx.copy(dma, fx.slice(gX, (None, t * tile + tid * elems)), dst)

    def tile_sum(stage):
        v = fx.Float32(0.0)
        for i in fx.range_constexpr(elems):
            v = v + fx.Tensor(fx.make_view(ptrs[stage], fx.make_layout(tile, 1)))[tid * elems + i]
        return v

    prefetch(fx.Int32(0), 0)
    acc = fx.Float32(0.0)
    cur = 0
    # NOTE: gfx90a retires `buffer_load ... lds` through vmcnt -- the gfx1250
    # asynccnt counter (fx.rocdl.s_wait_asynccnt) does not exist here.
    for t in fx.range_constexpr(ntiles - 1):
        nxt = 1 - cur
        rocdl.s_waitcnt(0)
        fx.barrier()
        # Issue the next tile's DMA *before* consuming the current one, so the
        # load is in flight across the compute.
        prefetch(fx.Int32(t + 1), nxt)
        acc = acc + tile_sum(cur)
        fx.barrier()
        cur = nxt
    rocdl.s_waitcnt(0)
    fx.barrier()
    acc = acc + tile_sum(cur)
    for i in fx.range_constexpr(elems):
        Out[tid * elems + i] = acc


@flyc.jit
def dma(
    X: fx.Tensor,
    Out: fx.Tensor,
    ntiles: fx.Constexpr[int],
    bits: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    dma_kernel(X, Out, ntiles, bits).launch(grid=(1, 1, 1), block=(THREADS, 1, 1), stream=stream)


def _run(bits, ntiles=NTILES):
    torch.manual_seed(0)
    elems = bits // 32
    tile = THREADS * elems
    X = torch.randn(ntiles * tile, dtype=torch.float32, device="cuda")
    Out = torch.zeros(tile, dtype=torch.float32, device="cuda")
    dma(X, Out, ntiles, bits, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    ref = X.view(ntiles, THREADS, elems).sum(0).sum(-1).repeat_interleave(elems)
    return (Out - ref).abs().max().item() / (ref.abs().max().item() + 1e-9)


def test_double_buffered_lds_dma_is_correct():
    assert _run(_MAX_BITS) < 1e-5


@pytest.mark.parametrize("bits", [64, 128])
def test_lds_dma_wider_than_the_arch_supports_fails_fast(bits):
    if bits <= _MAX_BITS:
        pytest.skip(f"{_ARCH} supports a {bits}-bit LDS DMA")
    with pytest.raises(NotImplementedError, match="not available on"):
        _run(bits)


def test_lds_dma_lowers_to_the_async_instruction_with_the_load_in_flight(tmp_path, monkeypatch):
    """The copy must become `buffer_load... lds`, issued ahead of the ds_read."""
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
    monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path))
    # A distinct Constexpr so this really compiles: the in-memory JIT cache would
    # otherwise serve the artifact the correctness test above already built, and
    # nothing would be dumped.
    assert _run(_MAX_BITS, ntiles=NTILES - 1) < 1e-5

    isa_files = list(tmp_path.glob("**/*_final_isa.s"))
    assert isa_files, f"no ISA dump under {tmp_path}"
    isa = isa_files[0].read_text()

    async_lines = [i for i, ln in enumerate(isa.splitlines()) if "buffer_load" in ln and " lds" in ln]
    ds_read_lines = [i for i, ln in enumerate(isa.splitlines()) if "ds_read" in ln]
    assert async_lines, "LDS copy did not lower to the async buffer_load..lds path"
    assert ds_read_lines, "no LDS read in the consume half of the loop"
    # At least one prefetch is issued before the first consume: the load overlaps
    # the compute rather than being waited on immediately.
    assert async_lines[0] < ds_read_lines[0]
    assert len(async_lines) > 1, "double buffering should issue more than one DMA"
