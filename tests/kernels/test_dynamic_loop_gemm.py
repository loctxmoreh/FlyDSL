#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Runtime-bounded loops whose body uses tiled copy / MMA partitions.

A K-loop bounded by an ``fx.Int32`` keeps a GEMM compact and K-independent: one
compiled kernel serves every K instead of unrolling K/BK MFMAs per shape. The same
property makes an attention kernel work at any sequence length without a recompile.

Both loop spellings are covered:
  * ``for k in range(NK)``                                -- auto iter-arg inference
  * ``for k in range(fx.Int32(0), NK, fx.Int32(1), init=[])`` -- explicit, no state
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
def rtgemm_kernel(X: fx.Tensor, W: fx.Tensor, Y: fx.Tensor, NK: fx.Int32, form: fx.Constexpr[str]):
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
    # NOTE: the f16 MFMA C fragment's per-lane values run along M, so a row-major
    # output needs a 16-bit (one element per instruction) atom -- see
    # tests/kernels/test_copy_atom_contiguity.py.
    copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.Float16)
    thr_copy_X = fx.make_tiled_copy_A(copy_atom, tiled_mma).get_slice(tid)
    thr_copy_W = fx.make_tiled_copy_B(copy_atom, tiled_mma).get_slice(tid)
    thr_copy_Y = fx.make_tiled_copy_C(copy_atom, tiled_mma).get_slice(tid)

    frag_C = thr_mma.make_fragment_C(gY)
    frag_C.fill(0)
    frag_X = thr_mma.make_fragment_A(gX[None, None, 0])
    frag_W = thr_mma.make_fragment_B(gW[None, None, 0])
    copy_frag_X = thr_copy_X.retile(frag_X)
    copy_frag_W = thr_copy_W.retile(frag_W)

    # `thr_copy_*` / `copy_atom` / `mma_atom` are kernel-invariant captures read
    # inside the loop; auto iter-arg inference must not promote them to iter_args.
    if form == "auto":
        for k in range(NK):
            fx.copy(copy_atom, thr_copy_X.partition_S(gX[None, None, k]), copy_frag_X, pred=None)
            fx.copy(copy_atom, thr_copy_W.partition_S(gW[None, None, k]), copy_frag_W, pred=None)
            fx.gemm(mma_atom, frag_C, frag_X, frag_W, frag_C)
    else:
        for k in range(fx.Int32(0), NK, fx.Int32(1), init=[]):
            fx.copy(copy_atom, thr_copy_X.partition_S(gX[None, None, k]), copy_frag_X, pred=None)
            fx.copy(copy_atom, thr_copy_W.partition_S(gW[None, None, k]), copy_frag_W, pred=None)
            fx.gemm(mma_atom, frag_C, frag_X, frag_W, frag_C)

    frag_C_f16 = fx.make_fragment_like(frag_C, fx.Float16.ir_type)
    frag_C_f16.store(fx.arith.trunc_f(fx.T.VectorType.get([fx.size(frag_C.shape).unpack()], fx.T.f16()), frag_C.load()))
    fx.copy(copy_atom, thr_copy_Y.retile(frag_C_f16), thr_copy_Y.partition_S(gY), pred=None)


@flyc.jit
def rtgemm(
    X: fx.Tensor,
    W: fx.Tensor,
    Y: fx.Tensor,
    NK: fx.Int32,
    gm: fx.Int32,
    gn: fx.Int32,
    form: fx.Constexpr[str],
    stream: fx.Stream = fx.Stream(None),
):
    rtgemm_kernel(X, W, Y, NK, form).launch(grid=(gm, gn, 1), block=(256, 1, 1), stream=stream)


def _run_gemm(form, M, K, N):
    X = (torch.randn(M, K) * 0.2).half().cuda()
    W = (torch.randn(N, K) * 0.05).half().cuda()
    Xp = torch.zeros(BM, K, dtype=torch.float16, device="cuda")
    Xp[:M] = X
    Y = torch.zeros(BM, N, dtype=torch.float16, device="cuda")
    rtgemm(Xp, W, Y, K // BK, 1, N // BN, form, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    ref = X.float() @ W.float().T
    got = Y[:M].float()
    return (got - ref).abs().max().item() / (ref.abs().max().item() + 1e-9)


@pytest.mark.parametrize("form", ["auto", "explicit"])
@pytest.mark.parametrize("K", [2048, 8192])
def test_dynamic_k_loop_gemm_matches_torch(form, K):
    torch.manual_seed(0)
    assert _run_gemm(form, 6, K, 2048) < 2e-2


def test_dynamic_k_loop_compiles_once_for_every_k():
    """Compile cost must be O(1) in K: one artifact serves both K values."""
    torch.manual_seed(0)
    _run_gemm("auto", 6, 2048, 2048)
    rtgemm._ensure_cache_manager()
    after_first = len(rtgemm.cache_manager.memory_cache)
    _run_gemm("auto", 6, 8192, 2048)
    assert len(rtgemm.cache_manager.memory_cache) == after_first, "a second K recompiled the kernel"


# ── dynamic sequence length ─────────────────────────────────────────────────
#
# Decode-shaped attention: one query row, runtime KV length. The KV loop bound is
# an fx.Int32, so a single compiled kernel handles every length.

HEAD_DIM = 64


@flyc.kernel
def attn_kernel(Q: fx.Tensor, K: fx.Tensor, V: fx.Tensor, Out: fx.Tensor, SK: fx.Int32, scale: fx.Float32):
    tid = fx.thread_idx.x  # one lane owns one head-dim component of the output

    # Online softmax over a runtime number of KV positions. Every lane recomputes
    # the score redundantly; the point here is the runtime loop bound, not the
    # reduction strategy.
    m = fx.Float32(-1.0e30)
    denom = fx.Float32(0.0)
    acc = fx.Float32(0.0)
    for j in range(SK):
        s = fx.Float32(0.0)
        for d in range(fx.Int32(HEAD_DIM)):
            s = s + Q[d] * K[j * HEAD_DIM + d]
        s = s * scale
        m_new = fx.Float32(fx.arith.select(s > m, s, m))
        corr = fx.math.exp(m - m_new)
        p = fx.math.exp(s - m_new)
        denom = denom * corr + p
        acc = acc * corr + p * V[j * HEAD_DIM + tid]
        m = m_new
    Out[tid] = acc / denom


@flyc.jit
def attn(
    Q: fx.Tensor,
    K: fx.Tensor,
    V: fx.Tensor,
    Out: fx.Tensor,
    SK: fx.Int32,
    scale: fx.Float32,
    stream: fx.Stream = fx.Stream(None),
):
    attn_kernel(Q, K, V, Out, SK, scale).launch(grid=(1, 1, 1), block=(HEAD_DIM, 1, 1), stream=stream)


def test_dynamic_length_attention_matches_torch_without_recompiling():
    torch.manual_seed(0)
    scale = HEAD_DIM**-0.5
    stream = torch.cuda.current_stream()
    cache_sizes = []
    for sk in (1, 7, 64, 133):
        q = torch.randn(HEAD_DIM, dtype=torch.float32, device="cuda")
        k = torch.randn(sk, HEAD_DIM, dtype=torch.float32, device="cuda")
        v = torch.randn(sk, HEAD_DIM, dtype=torch.float32, device="cuda")
        o = torch.zeros(HEAD_DIM, dtype=torch.float32, device="cuda")
        attn(q, k.reshape(-1), v.reshape(-1), o, sk, scale, stream=stream)
        torch.cuda.synchronize()

        ref = torch.softmax((k @ q) * scale, dim=0) @ v
        rel = (o - ref).abs().max().item() / (ref.abs().max().item() + 1e-9)
        assert rel < 2e-4, f"SK={sk}: rel={rel:.2e}"
        attn._ensure_cache_manager()
        cache_sizes.append(len(attn.cache_manager.memory_cache))

    assert len(set(cache_sizes)) == 1, f"recompiled per sequence length: {cache_sizes}"
