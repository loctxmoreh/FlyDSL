#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""``fx.copy`` rejects a copy atom wider than the operand's contiguity.

A tiled-copy operand is partitioned as ``((atom_v, rest_v), rest...)``; an atom
that packs ``atom_v > 1`` elements into one access is only correct when their
stride is 1. The f16 MFMA C fragment's per-lane values run along M, so against a
row-major output they are N apart -- a 32- or 64-bit atom then reads/writes the
wrong neighbours and the result is scrambled with no diagnostic at all. A wider
atom on the A operand (whose per-lane values run along the contiguous K axis) is
legitimate and must keep compiling.
"""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx

try:
    import torch
except ImportError:
    torch = None

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

if torch is None or not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available", allow_module_level=True)

BM, BN, BK = 64, 64, 16


@flyc.kernel
def gemm_kernel(
    X: fx.Tensor,
    W: fx.Tensor,
    Y: fx.Tensor,
    NK: fx.Int32,
    ab_bits: fx.Constexpr[int],
    c_bits: fx.Constexpr[int],
):
    tid = fx.thread_idx.x
    bid_m, bid_n = fx.block_idx.x, fx.block_idx.y
    X = fx.rocdl.make_buffer_tensor(X)
    W = fx.rocdl.make_buffer_tensor(W)
    Y = fx.rocdl.make_buffer_tensor(Y)
    gX = fx.flat_divide(X, (BM, BK))[None, None, bid_m, None]
    gW = fx.flat_divide(W, (BN, BK))[None, None, bid_n, None]
    gY = fx.flat_divide(Y, (BM, BN))[None, None, bid_m, bid_n]

    mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.Float16))
    tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((2, 2, 1), (1, 2, 0)))
    thr_mma = tiled_mma.thr_slice(tid)
    ab_atom = fx.make_copy_atom(fx.rocdl.BufferCopy(ab_bits), fx.Float16)
    c_atom = fx.make_copy_atom(fx.rocdl.BufferCopy(c_bits), fx.Float16)
    thr_copy_X = fx.make_tiled_copy_A(ab_atom, tiled_mma).get_slice(tid)
    thr_copy_W = fx.make_tiled_copy_B(ab_atom, tiled_mma).get_slice(tid)
    thr_copy_Y = fx.make_tiled_copy_C(c_atom, tiled_mma).get_slice(tid)

    frag_C = thr_mma.make_fragment_C(gY)
    frag_C.fill(0)
    frag_X = thr_mma.make_fragment_A(gX[None, None, 0])
    frag_W = thr_mma.make_fragment_B(gW[None, None, 0])
    copy_frag_X = thr_copy_X.retile(frag_X)
    copy_frag_W = thr_copy_W.retile(frag_W)

    for k in range(NK):
        fx.copy(ab_atom, thr_copy_X.partition_S(gX[None, None, k]), copy_frag_X, pred=None)
        fx.copy(ab_atom, thr_copy_W.partition_S(gW[None, None, k]), copy_frag_W, pred=None)
        fx.gemm(mma_atom, frag_C, frag_X, frag_W, frag_C)

    frag_C_f16 = fx.make_fragment_like(frag_C, fx.Float16.ir_type)
    frag_C_f16.store(fx.arith.trunc_f(fx.T.VectorType.get([fx.size(frag_C.shape).unpack()], fx.T.f16()), frag_C.load()))
    fx.copy(c_atom, thr_copy_Y.retile(frag_C_f16), thr_copy_Y.partition_S(gY), pred=None)


@flyc.jit
def gemm(
    X: fx.Tensor,
    W: fx.Tensor,
    Y: fx.Tensor,
    NK: fx.Int32,
    gm: fx.Int32,
    gn: fx.Int32,
    ab_bits: fx.Constexpr[int],
    c_bits: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    gemm_kernel(X, W, Y, NK, ab_bits, c_bits).launch(grid=(gm, gn, 1), block=(256, 1, 1), stream=stream)


def _run(ab_bits, c_bits, M=64, K=512, N=128):
    torch.manual_seed(0)
    X = (torch.randn(M, K) * 0.2).half().cuda()
    W = (torch.randn(N, K) * 0.05).half().cuda()
    Y = torch.zeros(M, N, dtype=torch.float16, device="cuda")
    gemm(X, W, Y, K // BK, M // BM, N // BN, ab_bits, c_bits, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    ref = X.float() @ W.float().T
    return (Y.float() - ref).abs().max().item() / (ref.abs().max().item() + 1e-9)


@pytest.mark.parametrize("ab_bits", [16, 32])
def test_matching_atom_width_compiles_and_matches_torch(ab_bits):
    """16b for C is correct, and a wider A/B atom along contiguous K stays legal."""
    assert _run(ab_bits, 16) < 2e-2


@pytest.mark.parametrize("c_bits", [32, 64])
def test_atom_wider_than_the_c_fragment_contiguity_is_rejected(c_bits):
    with pytest.raises(ValueError, match="requires them to be contiguous"):
        _run(16, c_bits)
