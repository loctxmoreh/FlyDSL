# Developer Environment Setup (from source)

This guide walks through building FlyDSL from source into an isolated, reproducible
developer environment managed with [`uv`](https://docs.astral.sh/uv/). It targets the
case of a **shared ROCm box without root**, possibly with a **small root partition**,
where you must build the pinned LLVM/MLIR yourself.

For the packaged (PyPI) install and the minimal build steps, see
[`installation.rst`](installation.rst). This guide adds the environment setup around
those steps and the problems you are likely to hit on a locked-down machine.

> **gfx90a fork.** This branch is the gfx90a (MI250 / CDNA2) fork trunk. gfx90a is
> experimental and not in the official support matrix (CDNA3+); what works and what fails
> fast is tracked in [`gfx90a_triage.md`](gfx90a_triage.md). The build steps below are
> identical to upstream; only the validation step (§9) differs on gfx90a.

> Paths below such as `/path/to/FlyDSL` and `/path/to/big-volume` are placeholders;
> substitute your own.

---

## 1. Assess the box first

Know your ROCm version, GPU arch, Python, core count, and — importantly — **which
filesystem has space**, before building anything.

```bash
cat /opt/rocm/.info/version                 # ROCm version
rocminfo | grep -m1 -A1 'Name:.*gfx'         # GPU arch (gfx90a on MI250)
python3 --version                            # need 3.10+ (this guide uses 3.12)
nproc; free -g                               # parallelism / RAM budget
df -h /                                       # <-- watch the root partition
```

**Disk is the most common surprise.** A full LLVM/MLIR build needs ~40–60 GB of build
objects plus a ~7 GB install tree, and PyTorch's ROCm wheel is ~3.5 GB. If root `/` is
small, put **everything** — repo, venv, `uv` cache, LLVM build — on a roomy volume:

```bash
df -h /                        # e.g. only ~80 G free  -> do NOT build here
df -h /path/to/big-volume      # e.g. 16 T free         -> build here
```

The LLVM helper script builds into `../llvm-project` **relative to the repo**, so simply
checking the repo out onto the roomy volume keeps the heavy artifacts off root.

---

## 2. Create the Python environment with `uv`

`uv` gives a fast, isolated venv and dependency resolver. Create the venv from the system
Python so the compiled MLIR bindings match the interpreter you run at test time:

```bash
cd /path/to/FlyDSL
uv venv --python 3.12 .venv
source .venv/bin/activate
```

> **Gotcha — `uv venv` does not seed `pip`.** `scripts/build_llvm.sh` calls a bare
> `pip install ...`. Seed pip into the venv so that line resolves inside the venv instead
> of falling back to a (possibly absent) system pip:
>
> ```bash
> uv pip install pip
> ```

---

## 3. Install build tools without root

On a box without `sudo`, install the toolchain **into the venv** as wheels rather than
system packages. `cmake`, `ninja`, and `patchelf` all ship as PyPI wheels:

```bash
uv pip install cmake ninja patchelf nanobind numpy pybind11
```

Verify they resolve to the venv (not a system copy):

```bash
which cmake ninja patchelf   # all should be under .venv/bin/
cmake --version              # 4.x is fine (see the policy note in §5)
```

> **Gotcha — `patchelf` is required by the build.** The embedded-bindings step in
> `python/mlir_flydsl/CMakeLists.txt` runs `patchelf --set-rpath` on the copied MLIR
> runtime libs. If `patchelf` is missing, the build fails at the very last step
> (`patchelf: command not found`).

---

## 4. Keep the build off the root partition

Redirect the compiler's temp directory onto the roomy volume so intermediate files never
land in `/tmp` on root:

```bash
export TMPDIR=/path/to/big-volume/tmp
mkdir -p "$TMPDIR"
```

Optional but recommended on a tight box: watch root free space in another shell and abort
the build if it drops dangerously low:

```bash
watch -n30 'df -BG --output=avail / | tail -1'
```

---

## 5. Build LLVM/MLIR (~30 min)

FlyDSL pins an exact upstream LLVM commit (`upstream.llvm_hash` in `thirdparty/llvm-build-info.json`) and needs MLIR
built **with nanobind Python bindings**. The ROCm-shipped compiler at `/opt/rocm/llvm`
**cannot** be reused — it ships no MLIR (`lib/cmake/mlir`, headers, bindings are all <!-- api-check: ignore -->
absent) and is AMD's fork at a different commit.

```bash
export CMAKE_POLICY_VERSION_MINIMUM=3.5     # see note below
bash scripts/build_llvm.sh -j"$(nproc)"
```

This clones `../llvm-project`, checks out the pinned commit, builds `mlir;clang;lld`
(Release + assertions, targets `X86;NVPTX;AMDGPU`), and installs to
`../llvm-project/mlir_install` (~7 GB) plus a tarball.

> **Gotcha — CMake 4.x policy.** CMake 4 removed compatibility with
> `cmake_minimum_required(VERSION < 3.5)`, which some LLVM subprojects still declare.
> Export `CMAKE_POLICY_VERSION_MINIMUM=3.5` before configuring to avoid a hard configure
> error. (Not needed if your `cmake` is 3.x.)

Point the FlyDSL build at the install prefix:

```bash
export MLIR_PATH=/path/to/llvm-project/mlir_install
```

Sanity-check the install:

```bash
test -d "$MLIR_PATH/lib/cmake/mlir" && "$MLIR_PATH/bin/mlir-opt" --version | head -3
```

---

## 6. Build FlyDSL

```bash
export HIP_PLATFORM=amd     # hip-config.cmake cannot auto-detect the platform
bash scripts/build.sh -j"$(nproc)"
```

Produces `build-fly/bin/fly-opt` and `build-fly/python_packages/flydsl/` with embedded
`_mlir` bindings (no external `mlir` wheel needed). `build.sh` auto-detects `MLIR_PATH`
from common locations if you don't export it.

---

## 7. Editable install

```bash
pip install -e .
```

Changes under `python/flydsl/` are then picked up immediately with no rebuild. Only C++
changes (dialects, passes, TableGen) require re-running `scripts/build.sh`.

---

## 8. Install PyTorch (for GPU tests and benchmarks)

PyTorch is **not** a hard dependency of the package, but GPU correctness tests and
benchmarks need it. Install the ROCm build matching your ROCm major version from the
PyTorch index (a wheel built for an older ROCm minor release generally runs on a newer
runtime of the same major version). The gfx90a gate was last validated with ROCm 7.2.2
and `torch 2.10+rocm7.0`:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/rocm7.0
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
```

> **Gotcha — slow installs on network filesystems.** If your venv and `uv` cache live on
> a network mount (NFS/CephFS), `uv` logs `Failed to reflink ... Operation not supported
> (os error 95), falling back` and does full byte-for-byte copies instead of
> copy-on-write links. Installs are then I/O-bound and slow (the multi-GB torch wheel
> especially) but correct. This is expected, not a hang — let it finish. Downloads are
> cached, so a re-run only pays the copy cost.

---

## 9. Verify the environment end-to-end

Confirm imports, GPU-arch detection, PyTorch device access, and a real kernel run:

```bash
python - <<'PY'
import flydsl
from flydsl.runtime.device import get_rocm_arch, is_rdna_arch
import torch
arch = get_rocm_arch()
print("flydsl", flydsl.__version__, "| arch", arch, "| is_rdna", is_rdna_arch(arch))
print("torch", torch.__version__, "| GPUs", torch.cuda.device_count(),
      "|", torch.cuda.get_device_name(0))
PY

# Full DSL -> MLIR -> ROCDL -> HSACO -> GPU execution smoke test:
HIP_VISIBLE_DEVICES=0 python examples/01-vectorAdd.py
```

Then run the validation suite.

**On gfx90a (MI250)**, use the fork's gate instead of `scripts/run_tests.sh`:

```bash
bash scripts/ci_gfx90a.sh                    # auto-selects the emptiest GPU via rocm-smi
HIP_VISIBLE_DEVICES=3 bash scripts/ci_gfx90a.sh   # or pin a GPU
```

It runs examples 01–05 plus `tests/kernels`, `tests/unit`, `tests/system` and
`tests/language` (excluding `large_shape`, `benchmark` and `multi_gpu`), and asserts
**pass/skip only**: zero core dumps and pytest exit 0. Logs and the JUnit XML land in
`build-fly/ci_gfx90a/`. It also sets `TMPDIR` (defaulting to a path on the author's
volume, so export your own `TMPDIR` first, see §4) and a reduced softmax shape sweep.

> **Why not `run_tests.sh` on gfx90a?** It picks a GPU with `torch.cuda.mem_get_info`,
> and on ROCm 7.2.2 + torch 2.10 `hipMemGetInfo` mis-reports free VRAM (about 1 GB free on
> an idle 64 GB GCD). That can select a busy GPU and makes allocations over about 1 GB
> OOM regardless of arch. `ci_gfx90a.sh` uses `rocm-smi` instead. See
> [`gfx90a_triage.md`](gfx90a_triage.md#known-environment-caveat-not-an-arch-boundary).

**On other architectures**, the broader suite auto-selects the GPU with most free VRAM:

```bash
bash scripts/run_tests.sh
```

> **Cosmetic warning.** `/opt/amdgpu/share/libdrm/amdgpu.ids: No such file or directory`
> printed by the ROCm runtime is harmless (a missing device-name lookup table) and does
> not affect execution.

---

## 10. Daily use & rebuilding

Activate the venv for any work; the build-time environment variables are only needed when
rebuilding the C++ layer:

```bash
source /path/to/FlyDSL/.venv/bin/activate            # Python-only work needs just this

# Rebuild after C++ / dialect / pass changes:
export MLIR_PATH=/path/to/llvm-project/mlir_install
export HIP_PLATFORM=amd CMAKE_POLICY_VERSION_MINIMUM=3.5
export TMPDIR=/path/to/big-volume/tmp
bash scripts/build.sh -j"$(nproc)"
```

Clear the kernel JIT cache if you see stale results after changing C++ passes:

```bash
export FLYDSL_RUNTIME_ENABLE_CACHE=0     # or: rm -rf ~/.flydsl/cache
```

---

## Troubleshooting quick reference

| Symptom | Cause | Fix |
|---|---|---|
| `pip: command not found` during `build_llvm.sh` | `uv venv` doesn't seed pip | `uv pip install pip` |
| Build fails at last step: `patchelf: command not found` | `patchelf` not on PATH | `uv pip install patchelf`, re-run `build.sh` (ninja resumes) |
| CMake configure error on `cmake_minimum_required` | CMake 4.x dropped `<3.5` policy compat | `export CMAKE_POLICY_VERSION_MINIMUM=3.5` |
| `uv` install extremely slow / `os error 95 ... reflink` | venv/cache on a network FS without CoW | Expected; let it finish. Downloads are cached. |
| `No module named flydsl` | not installed / built | `pip install -e .` after `build.sh` |
| MLIR `.so` load errors | loader can't find MLIR libs | `export LD_LIBRARY_PATH=$MLIR_PATH/lib:$LD_LIBRARY_PATH` |
| Root partition fills mid-build | temp/build on `/` | Put repo + `TMPDIR` on the roomy volume (§1, §4) |
| Allocations over ~1 GB OOM, or the wrong GPU is picked, on a mostly idle MI250 | `hipMemGetInfo` mis-reports free VRAM (ROCm 7.2.2 + torch 2.10) | Pin `HIP_VISIBLE_DEVICES`; use `scripts/ci_gfx90a.sh` (picks the GPU via `rocm-smi`) |
| Kernel fails or is skipped only on gfx90a | CDNA2 limitation (fail-fast by design) | See [`gfx90a_triage.md`](gfx90a_triage.md) |
