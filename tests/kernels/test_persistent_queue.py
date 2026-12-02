#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Persistent grid driving an on-device MPMC ready-queue.

The go/no-go integration test for a megakernel scheduler: a co-resident grid that
spins on device-scope atomics with cross-workgroup ordering and no grid-wide
hardware barrier. Exercises `fx.atomic_add/sub/load/store` and
`fx.wave_broadcast` together under contention.

Task graph: `LEVELS` levels of `WIDTH` independent tasks; every task in level l+1
depends on all WIDTH tasks of level l (dep = WIDTH for l > 0, 0 for level 0).

Two protocol details are load-bearing and easy to get wrong:

* Publication is signalled by the ring *cell*, not by the tail cursor. A producer
  bumps `tail` to reserve a slot **before** it writes the cell, so a consumer
  gated on `tail` can read an unwritten slot.
* The claim and the persistent loop's exit flag are computed as *values*, never
  under a lane-divergent `if`. See the notes in the kernel.
"""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.rocdl import atomic as rocdl_atomic

try:
    import torch
except ImportError:
    torch = None

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

if torch is None or not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available", allow_module_level=True)

LEVELS, WIDTH = 6, 8
NTASKS = LEVELS * WIDTH
EMPTY = -1
STUCK = -2
# Bounded so a protocol deadlock fails the test instead of hanging the GPU.
SPIN_CAP = 1 << 20


@flyc.kernel
def queue_kernel(
    ring: fx.Tensor,  # [NTASKS] i32, ready ring, EMPTY until published
    cursors: fx.Tensor,  # [2]      i32, {head, tail}
    dep: fx.Tensor,  # [NTASKS] i32, remaining deps per task
    visited: fx.Tensor,  # [NTASKS] i32
    stuck: fx.Tensor,  # [1]      i32, deadlock detector
    levels: fx.Constexpr[int],
    width: fx.Constexpr[int],
):
    lane = fx.thread_idx.x
    ntasks = fx.Int32(levels * width)

    running = fx.Int32(1)
    while running == 1:
        # NOTE: predicate the *value*, not the control flow. Every lane issues the
        # atomic and only lane 0 adds 1, so lane 0's returned old value is the
        # claim and the wave takes no divergent branch here. Wrapping the claim in
        # `if lane == 0:` instead makes the AMDGPU structurizer split this loop
        # into a nest whose inner level re-runs the body *without* re-running the
        # claim, and the kernel hangs. See docs/gfx90a_triage.md.
        inc = fx.Int32(fx.arith.select(lane == 0, fx.Int32(1), fx.Int32(0)))
        claimed = rocdl_atomic.atomic_add(cursors, 0, inc, scope="device")
        slot = fx.wave_broadcast(claimed, src_lane=0)

        # NOTE: same reason -- the loop's exit flag is a select, not an assignment
        # inside an scf.if.
        running = fx.Int32(fx.arith.select(slot < ntasks, fx.Int32(1), fx.Int32(0)))

        if slot < ntasks:
            task = fx.Int32(EMPTY)
            spins = fx.Int32(0)
            while task == EMPTY:
                task = fx.atomic_load(ring, slot, ordering="acquire")
                spins = spins + 1
                if spins > SPIN_CAP:
                    task = fx.Int32(STUCK)
            running = fx.Int32(fx.arith.select(task == STUCK, fx.Int32(0), running))

            if task == STUCK:
                if lane == 0:
                    rocdl_atomic.atomic_add(stuck, 0, 1, scope="device")
            else:
                if lane == 0:
                    rocdl_atomic.atomic_add(visited, task, 1, scope="device")
                    nxt_base = (task // width + 1) * width
                    if nxt_base < ntasks:
                        for j in range(fx.Int32(width)):
                            s = nxt_base + j
                            if rocdl_atomic.atomic_sub(dep, s, 1, ordering="acq_rel") == 1:
                                pos = rocdl_atomic.atomic_add(cursors, 1, 1, scope="device")
                                fx.atomic_store(ring, pos, s, ordering="release")


@flyc.jit
def queue_run(
    ring: fx.Tensor,
    cursors: fx.Tensor,
    dep: fx.Tensor,
    visited: fx.Tensor,
    stuck: fx.Tensor,
    g: fx.Int32,
    levels: fx.Constexpr[int],
    width: fx.Constexpr[int],
    stream: fx.Stream = fx.Stream(None),
):
    queue_kernel(ring, cursors, dep, visited, stuck, levels, width).launch(
        grid=(g, 1, 1), block=(64, 1, 1), stream=stream
    )


def _run_once(grid):
    ring = torch.full((NTASKS,), EMPTY, dtype=torch.int32, device="cuda")
    ring[:WIDTH] = torch.arange(WIDTH, dtype=torch.int32, device="cuda")
    cursors = torch.zeros(2, dtype=torch.int32, device="cuda")
    cursors[1] = WIDTH  # tail: level-0 tasks are pre-published
    dep = torch.full((NTASKS,), WIDTH, dtype=torch.int32, device="cuda")
    dep[:WIDTH] = 0
    visited = torch.zeros(NTASKS, dtype=torch.int32, device="cuda")
    stuck = torch.zeros(1, dtype=torch.int32, device="cuda")

    queue_run(ring, cursors, dep, visited, stuck, grid, LEVELS, WIDTH, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    return ring.cpu(), cursors.cpu(), visited.cpu(), int(stuck.item())


def _grid_sizes():
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    # Up to 4x #CU, i.e. well past the co-residency bound.
    return [WIDTH, NTASKS, cus, cus * 4]


@pytest.mark.parametrize("grid", _grid_sizes())
def test_every_task_runs_exactly_once(grid):
    for rep in range(3):
        ring, cursors, visited, stuck = _run_once(grid)
        assert stuck == 0, f"grid={grid} rep={rep}: spin cap hit -- deadlock or lost publication"
        assert visited.tolist() == [1] * NTASKS, f"grid={grid} rep={rep}: visited={visited.tolist()}"
        assert int(cursors[1]) == NTASKS, f"grid={grid} rep={rep}: tail={int(cursors[1])}"
        assert int(ring.min()) >= 0, f"grid={grid} rep={rep}: ring left unpublished slots"
        # head overruns by one claim per workgroup: that claim is how each exits.
        assert int(cursors[0]) == NTASKS + grid
