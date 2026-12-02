# gfx90a (CDNA2 / MI250) Test Triage

Snapshot of the full test triage on gfx90a, validating the `gfx90a` fork trunk. gfx90a is
**experimental**, not in the official support matrix (CDNA3+).

**Reproduce:** `source .venv/bin/activate && bash scripts/ci_gfx90a.sh`
(runs on an MI250 — the remote repo has no gfx90a CI runner). The gate asserts **pass/skip only**:
zero core dumps, pytest exit 0.

**Last validated:** 2026-07-25 on **upstream 0.3.0**, ROCm 7.2.2 / torch 2.10+rocm7.0,
MI250 `gfx90a`.

## Summary

| Suite | Passed | Skipped | Failed | Crashes |
|---|---:|---:|---:|---:|
| examples 01–05 | 5 | 0 | 0 | 0 |
| `tests/kernels` + `tests/unit` + `tests/system` + `tests/language` (¬large/¬bench/¬multi_gpu) | 1323 | 2009 | 0 | 0 |
| **total** | **1328** | **2009** | **0** | **0** |

Plus 38/38 `tests/mlir` FileCheck tests. (The skip count fell from 2293 as 0.3.0 replaced
several heavily-parametrized gfx1250/FP8 suites with narrower ones.)

## Why things skip (categorized — none are silent miscompiles)

Every skip/fail-fast names gfx90a and the missing feature. Main categories:

- **FP8 GEMM / MoE / attention** — no FP8 MFMA on gfx90a (CDNA3+); kernels raise, tests skip.
- **FP4 / MX-scaled / CDNA4 transpose** (`ds_read_tr*`, scaled MFMA) — CDNA4-only (gfx950).
- **bf16 split-K HGEMM (SPLIT_K>1) & bf16-output MoE** — no packed bf16 atomic (`pk_add_bf16`) on
  gfx90a (gfx942+). f16 split-K and bf16 SPLIT_K=1 work; only the bf16 atomic path fail-fasts.
- **gfx1250 / RDNA-specific tests** — different arch families (self-skip).
- **64/128-bit async global→LDS DMA** — CDNA2 only has `buffer_load_dword ... lds`; the
  dwordx2/x4 forms are CDNA3+. `BufferCopyLDS` raises rather than letting the atom reach the
  AMDGPU backend, which used to abort the *process* with `LLVM ERROR: Do not know how to
  expand this operator's operand!`.
- **`scope="sys"` atomics** — no `sc0`/`sc1` bits, so system scope cannot be expressed.
- **`multi_gpu`, `large_shape`, `benchmark`** — deselected by the gate's marker filter.

## Known environment caveat (not an arch boundary)

This box's HIP `hipMemGetInfo` mis-reports free VRAM (~1 GB free on an idle 64 GB GCD; ROCm 7.2.2
runtime vs torch 2.10+rocm7.0), so allocations >~1 GB OOM regardless of arch. The gate works around
it two ways: GPU selection uses `rocm-smi` (not torch), and softmax runs a modest sweep via
`ROCDSL_SOFTMAX_SHAPES` so its default ~1 GB shape doesn't trip the quirk. The softmax **kernel**
itself compiles and runs correctly on gfx90a.

## Memory model: what scopes and orderings mean on gfx90a

The scalar atomics in `flydsl.expr.rocdl.atomic` (imported as `rocdl_atomic`) and `fx.atomic_load` / `_store` / `fence` take `scope=` and `ordering=`. On CDNA2 they map as follows.

| `scope=` | LLVM sync scope | gfx90a effect |
|---|---|---|
| `"device"` / `"agent"` | `agent` | `glc` on the access: bypasses the per-CU vector L1, coherent across all CUs of the GCD |
| `"workgroup"` / `"block"` | `workgroup` | L1 is already coherent within a CU; no cache bits needed |
| `"wave"` / `"wavefront"` | `wavefront` | lockstep within a wave |
| `"thread"` / `"singlethread"` | `singlethread` | no cross-lane guarantee |
| `"sys"` / `"system"` | *(default)* | **unavailable — raises.** Needs `sc0`/`sc1`, which CDNA2 does not have |

Ordering is not cosmetic; it changes the emitted ISA. At device scope on gfx90a:

- `ordering="acquire"` (or `fx.fence(ordering="acquire")`) emits `s_waitcnt vmcnt(0)`
  followed by `buffer_wbinvl1_vol`, invalidating the per-CU L1 so subsequent *plain* loads
  see another workgroup's writes.
- `ordering="release"` (or `fx.fence(ordering="release")`) emits `s_waitcnt vmcnt(0)`
  before the store, so the payload is visible before the flag is.
- `ordering="relaxed"` emits neither.

A producer publishing a tile and then releasing a consumer's counter therefore needs
either a release-ordered atomic or a `fence(ordering="release")` ahead of a relaxed one;
the consumer needs the acquire counterpart. `relaxed` on both sides does not reliably
*reproduce* a stale read at small scale on this chip (a `glc` spin load tends to pull
fresh lines anyway), so the regression test in `tests/kernels/test_scalar_atomics.py`
asserts the correct variants never observe a torn payload, and the ISA difference above is
the evidence that the knob is load-bearing.

Note that `fx.rocdl.s_wait_asynccnt` is a gfx1250 counter and does not exist on gfx90a.
CDNA2 retires `buffer_load ... lds` through `vmcnt`, so the producer→consumer handoff for
a global→LDS copy waits with `fx.rocdl.s_waitcnt`.

## Persistent kernels: keep the claim and the loop-exit flag out of divergent branches

A persistent grid (workgroups looping on a shared cursor until the work runs out) can be
made to **hang** on this toolchain by an innocuous-looking spelling. The pattern that
breaks:

```python
running = fx.Int32(1)
while running == 1:
    claimed = fx.Int32(0)
    if lane == 0:                                    # divergent claim
        claimed = rocdl_atomic.atomic_add(cursors, 0, 1)
    slot = fx.wave_broadcast(claimed, src_lane=0)
    if slot >= ntasks:
        running = fx.Int32(0)                        # exit flag set inside an scf.if
    else:
        ...
```

The emitted MLIR is correct — one `scf.while` with `running` threaded through both
`scf.if` results. The AMDGPU structurizer nevertheless splits it into a **two-level loop
nest** whose inner level re-runs the body with the broadcast source reset to 0 and
**without re-running the claim**, so `slot` sticks at 0 and the workgroup never advances.
Writing the same thing with `block=(1,1,1)`, or with a wave-uniform claim, compiles to a
single-level loop and runs correctly — the trigger needs *both* the lane-divergent claim
feeding `wave_broadcast` and the `scf.if`-assigned exit flag.

Two rules make it robust:

1. **Predicate the claim's value, not its control flow.** Every lane issues the atomic;
   only the leader adds a nonzero amount, so the leader's returned old value is the claim
   and the wave takes no branch:

   ```python
   inc = fx.Int32(fx.arith.select(lane == 0, fx.Int32(1), fx.Int32(0)))
   claimed = rocdl_atomic.atomic_add(cursors, 0, inc, scope="device")
   slot = fx.wave_broadcast(claimed, src_lane=0)
   ```

2. **Compute the exit flag as a value**, `running = select(cond, 1, 0)`, rather than
   assigning it inside an `scf.if`.

Lane-divergent `if` blocks *inside* the body (the task itself, the retire step) are fine —
it is specifically the claim and the exit condition that must stay uniform.
`tests/kernels/test_persistent_queue.py` is the regression test: an MPMC ready-queue over
a layered task graph, run at grid sizes up to 4×#CU with a bounded spin so a regression
fails instead of wedging the GPU.

## Status

All gfx90a bring-up work (Tiers 0–2, int8 enablement, split-K HGEMM port) is **complete**, as is
the toolchain work needed to express a persistent megakernel on this arch:

| Capability | State | Coverage |
|---|---|---|
| Runtime-bounded `scf.for` with tiled copy / MMA in the body | works; compile is O(1) in the trip count | `tests/kernels/test_dynamic_loop_gemm.py` |
| Device-scope integer atomics, fences, `fx.wave_broadcast` | works | `tests/kernels/test_scalar_atomics.py` |
| Persistent on-device MPMC ready-queue | works up to 4×#CU | `tests/kernels/test_persistent_queue.py` |
| 32-bit async global→LDS DMA + double-buffered prefetch | works | `tests/kernels/test_lds_async_copy.py` |
| Copy-atom ↔ MMA-fragment width mismatch | rejected at trace time | `tests/kernels/test_copy_atom_contiguity.py` |
| Closure-sensitive JIT cache keys | fixed | `tests/unit/test_jit_cache_key_completeness.py` |
| 64/128-bit async LDS DMA, `scope="sys"` atomics | fail-fast | as above |

Remaining gaps are hardware-fundamental (no FP8/FP4/MX, no packed bf16 atomic, no CDNA4 ops, no
`sc0`/`sc1` so no system-scope atomics) and fail-fast cleanly.
