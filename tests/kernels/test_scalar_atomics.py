#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Scalar integer atomics (``fx.atomic_*``), ``fx.fence`` and ``fx.wave_broadcast``.

These are the primitives a persistent/megakernel scheduler is built from: an RMW
that returns the *old* value (ticket/cursor), a CAS lock, an acquire spin, and a
wave-leader broadcast. ``fx.UniversalAtomic`` does not cover them -- it is a
fire-and-forget reduction that discards the pre-op value and pins the ordering to
monotonic.
"""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.rocdl import atomic as rocdl_atomic
from flydsl.runtime.device import get_rocm_arch

try:
    import torch
except ImportError:
    torch = None

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

if torch is None or not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available", allow_module_level=True)

# CDNA2 and older have no sc0/sc1 cache-control bits, so system scope cannot be
# expressed and fx.atomic_* fails fast instead of silently narrowing to agent.
_NO_SYS_SCOPE = (get_rocm_arch() or "").startswith(("gfx90a", "gfx908", "gfx906", "gfx900"))


@flyc.kernel
def ticket_kernel(counter: fx.Tensor, out: fx.Tensor, block_dim: fx.Constexpr[int]):
    gid = fx.block_idx.x * block_dim + fx.thread_idx.x
    old = rocdl_atomic.atomic_add(counter, 0, 1, scope="device")
    fx.atomic_store(out, gid, old, scope="device")


@flyc.jit
def ticket(
    counter: fx.Tensor,
    out: fx.Tensor,
    g: fx.Int32,
    b: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    ticket_kernel(counter, out, b).launch(grid=(g, 1, 1), block=(b, 1, 1), stream=stream)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_atomic_add_is_exact_and_hands_out_unique_tickets(dtype):
    """Every thread of a co-resident grid gets a distinct ticket and the total is exact."""
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    block, grid = 64, cus * 2
    total = grid * block

    counter = torch.zeros(1, dtype=dtype, device="cuda")
    out = torch.full((total,), -1, dtype=dtype, device="cuda")
    ticket(counter, out, grid, block, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()

    assert counter.item() == total
    assert sorted(out.cpu().tolist()) == list(range(total))


@flyc.kernel
def lock_kernel(lock: fx.Tensor, count: fx.Tensor):
    tid = fx.thread_idx.x
    if tid == 0:
        acquired = fx.Int32(0)
        while acquired == 0:
            _old, ok = rocdl_atomic.atomic_cas(lock, 0, 0, 1, ordering="acquire")
            acquired = fx.Int32(fx.arith.select(ok, fx.Int32(1), fx.Int32(0)))
        # Critical section: a plain read-modify-write that is only correct under
        # mutual exclusion.
        cur = fx.atomic_load(count, 0, ordering="relaxed")
        fx.atomic_store(count, 0, cur + 1, ordering="relaxed")
        fx.atomic_store(lock, 0, 0, ordering="release")


@flyc.jit
def lock_run(lock: fx.Tensor, count: fx.Tensor, g: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    lock_kernel(lock, count).launch(grid=(g, 1, 1), block=(64, 1, 1), stream=stream)


def test_atomic_cas_lock_gives_mutual_exclusion():
    grid = 64
    lock = torch.zeros(1, dtype=torch.int32, device="cuda")
    count = torch.zeros(1, dtype=torch.int32, device="cuda")
    lock_run(lock, count, grid, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    assert count.item() == grid, "unserialized critical section lost updates"
    assert lock.item() == 0, "lock not released"


@flyc.kernel
def broadcast_kernel(out: fx.Tensor, src_lane: fx.Constexpr[int]):
    tid = fx.thread_idx.x
    v = tid + fx.Int32(100)
    fx.atomic_store(out, tid, fx.wave_broadcast(v, src_lane=src_lane))


@flyc.jit
def broadcast(out: fx.Tensor, src_lane: fx.Constexpr[int], stream: fx.Stream = fx.Stream(None)):
    broadcast_kernel(out, src_lane).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


@pytest.mark.parametrize("src_lane", [0, 7])
def test_wave_broadcast_reaches_every_lane(src_lane):
    out = torch.full((64,), -1, dtype=torch.int32, device="cuda")
    broadcast(out, src_lane, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    assert set(out.cpu().tolist()) == {100 + src_lane}


@flyc.kernel
def bad_scope_kernel(counter: fx.Tensor):
    rocdl_atomic.atomic_add(counter, 0, 1, scope="sys")


@flyc.jit
def bad_scope(counter: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
    bad_scope_kernel(counter).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


@pytest.mark.skipif(not _NO_SYS_SCOPE, reason="arch has sc0/sc1 system-scope atomics")
def test_system_scope_fails_fast_without_sc0_sc1():
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(NotImplementedError, match="system scope"):
        bad_scope(counter, stream=torch.cuda.current_stream())


@flyc.kernel
def bad_ordering_kernel(counter: fx.Tensor):
    fx.atomic_load(counter, 0, ordering="release")


@flyc.jit
def bad_ordering(counter: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
    bad_ordering_kernel(counter).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def test_illegal_load_ordering_is_rejected():
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="atomic load cannot have ordering"):
        bad_ordering(counter, stream=torch.cuda.current_stream())


PAYLOAD = 4096
MAGIC = 7


@flyc.kernel
def handoff_kernel(
    payload: fx.Tensor,
    flag: fx.Tensor,
    bad: fx.Tensor,
    block_dim: fx.Constexpr[int],
    n_iter: fx.Constexpr[int],
    mode: fx.Constexpr[str],
):
    tid = fx.thread_idx.x
    bid = fx.block_idx.x

    if bid == 0:
        # Producer: publish a payload written with *plain* (non-atomic) stores, so
        # its visibility rests entirely on how the flag is released.
        for i in range(fx.Int32(n_iter)):
            payload[i * block_dim + tid] = fx.Int32(MAGIC)
        fx.barrier()
        if tid == 0:
            if mode == "release_acquire":
                fx.atomic_store(flag, 0, 1, ordering="release")
            else:
                fx.fence(ordering="release")
                fx.atomic_store(flag, 0, 1, ordering="relaxed")
    else:
        seen = fx.Int32(0)
        while seen == 0:
            if mode == "release_acquire":
                seen = fx.atomic_load(flag, 0, ordering="acquire")
            else:
                seen = fx.atomic_load(flag, 0, ordering="relaxed")
        if mode == "fence":
            fx.fence(ordering="acquire")
        for i in range(fx.Int32(n_iter)):
            if payload[i * block_dim + tid] != MAGIC:
                rocdl_atomic.atomic_add(bad, 0, 1)


@flyc.jit
def handoff(
    payload: fx.Tensor,
    flag: fx.Tensor,
    bad: fx.Tensor,
    g: fx.Int32,
    b: fx.Constexpr[int],
    n_iter: fx.Constexpr[int],
    mode: fx.Constexpr[str],
    stream: fx.Stream = fx.Stream(None),
):
    handoff_kernel(payload, flag, bad, b, n_iter, mode).launch(grid=(g, 1, 1), block=(b, 1, 1), stream=stream)


@pytest.mark.parametrize("mode", ["release_acquire", "fence"])
def test_cross_workgroup_release_acquire_never_sees_a_stale_payload(mode):
    """A consumer that acquires the flag must observe the whole payload."""
    block, grid, iters = 256, 16, 20
    stream = torch.cuda.current_stream()
    for _ in range(iters):
        payload = torch.zeros(PAYLOAD, dtype=torch.int32, device="cuda")
        flag = torch.zeros(1, dtype=torch.int32, device="cuda")
        bad = torch.zeros(1, dtype=torch.int32, device="cuda")
        handoff(payload, flag, bad, grid, block, PAYLOAD // block, mode, stream=stream)
        torch.cuda.synchronize()
        assert bad.item() == 0, f"{mode}: consumer observed a stale/torn payload"


@flyc.kernel
def rank2_kernel(counter: fx.Tensor):
    rocdl_atomic.atomic_add(counter, 0, 1)


@flyc.jit
def rank2(counter: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
    rank2_kernel(counter).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def test_multi_dimensional_target_is_rejected():
    """`index` is a flat offset from the base, so a 2-D target must not be accepted."""
    counter = torch.zeros(4, 4, dtype=torch.int32, device="cuda")
    with pytest.raises(TypeError, match="must be rank-1"):
        rank2(counter, stream=torch.cuda.current_stream())
