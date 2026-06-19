# Private FlashInfer icdf patch — setup runbook

How to keep the fused inverse-CDF (icdf) kernel changes **private** without a public
GitHub fork: store the FlashInfer changes as a **patch inside your (private) `vllm-qmc`
repo**, and apply it to an upstream FlashInfer checkout at build time. This avoids a
public fork entirely and sidesteps version skew (the patch can target whatever FlashInfer
version you actually build against).

Two kinds of changes are involved:
- **vLLM wiring** — lives directly in `vllm-qmc` (3 files).
- **FlashInfer kernel** — lives as a patch file `patches/flashinfer-icdf.patch` in `vllm-qmc`,
  applied to a fresh FlashInfer clone during build.

---

## A. One-time: package the changes onto a branch

### A1. Generate the patch from your working FlashInfer clone
The kernel edits currently live as uncommitted changes in
`/Users/myli/Projects/flashinfer-fork` (base commit `9c5ed7c`). Capture them:

```bash
cd /Users/myli/Projects/flashinfer-fork
git add -A                                   # -A so ICDF_SAMPLING.md (untracked) is included
git diff --cached > /tmp/flashinfer-icdf.patch
git reset                                    # unstage; working tree is left untouched
```

The patch captures, relative to base `9c5ed7c`:
- `include/flashinfer/sampling.cuh` (the kernels)
- `csrc/sampling.cu`, `csrc/flashinfer_sampling_binding.cu` (C++ bindings)
- `flashinfer/sampling.py`, `flashinfer/__init__.py` (Python wrappers)
- `ICDF_SAMPLING.md` (design doc — drop this hunk if you don't want it in FlashInfer)

### A2. Commit the patch + vLLM wiring on a separate branch in `vllm-qmc`
```bash
cd /Users/myli/Projects/vllm-qmc
git checkout -b icdf-fused-sampling
mkdir -p patches
cp /tmp/flashinfer-icdf.patch patches/flashinfer-icdf.patch

git add patches/flashinfer-icdf.patch \
        PRIVATE_FLASHINFER_SETUP.md \
        vllm/envs.py \
        vllm/v1/sample/ops/topk_topp_sampler.py \
        tests/v1/sample/test_lattice_stratified_sampling.py

git commit -m "Add fused icdf sampling: vLLM wiring + FlashInfer patch"
git push -u origin icdf-fused-sampling       # origin = your private github.com/probablyabot/vllm-qmc
```

Your `vllm-qmc` is your own repo, so this branch is as private as that repo is. Nothing
public-fork-shaped is created.

---

## B. Per-machine: clone, apply patch, build, test

Run this on the GPU box (or any fresh environment).

```bash
# 1. Clone your vLLM branch
git clone https://github.com/probablyabot/vllm-qmc.git
cd vllm-qmc
git checkout icdf-fused-sampling

# 2. Clone upstream FlashInfer (--recursive for submodules: cutlass, spdlog)
git clone --recursive https://github.com/flashinfer-ai/flashinfer.git
cd flashinfer
#    OPTIONAL: check out the exact version you build against, e.g.
#    git checkout v0.X.Y && git submodule update --init --recursive

# 3. Apply the patch (run from the FlashInfer repo root)
git apply --reject --whitespace=fix ../patches/flashinfer-icdf.patch
#    --reject: any hunk that does NOT apply cleanly is written to a *.orig.rej file
#              instead of aborting the whole apply — expected for the binding files
#              if your FlashInfer version differs from 0.6.x (see caveats).
#    Check for rejects:
git status --porcelain | grep '\.rej$' && echo "MANUAL MERGE NEEDED (see .rej files)" || echo "clean apply"

# 4. Build FlashInfer (JIT picks up the .cuh on first call)
pip install --no-build-isolation -e . -v
cd ..

# 5. Run the parity tests (gated on CUDA + the built kernel)
VLLM_USE_FLASHINFER_ICDF=1 python -m pytest \
    tests/v1/sample/test_lattice_stratified_sampling.py -v
```

A green parity run is the correctness gate — the kernels have **not** been validated on
hardware yet.

---

## C. Verify the patch applies before committing (optional dry run)

```bash
cd /path/to/a/fresh/flashinfer
git apply --check ../patches/flashinfer-icdf.patch && echo "applies cleanly" || echo "needs merge"
#   --check tests without modifying anything.
```

---

## Caveats

- **Version skew.** The patch was generated against FlashInfer `main` (~0.6.x, TVM-FFI
  bindings). The kernel in `include/flashinfer/sampling.cuh` is version-stable, but the
  `csrc/*.cu` and `flashinfer/*.py` binding hunks may `.rej` against a different version
  whose binding ABI differs. When that happens, open the `.rej` file and hand-merge the
  small binding additions (they're additive: two new ops + their exports/wrappers).
- **Submodules.** Always clone FlashInfer with `--recursive`, or the build fails.
- **Where the kernel runs from.** This patch-in-repo flow patches a *fresh* FlashInfer
  clone. If your existing `tools/flashinfer-build.sh` already clones+builds FlashInfer,
  add the `git apply ../patches/flashinfer-icdf.patch` step into that script right after
  its clone step, so the patch is applied automatically on every build.
- **Regenerating the patch.** If you change the kernel again in `flashinfer-fork`, re-run
  step **A1** and re-commit `patches/flashinfer-icdf.patch`.
- **Dropping the design doc.** If you don't want `ICDF_SAMPLING.md` landing inside
  FlashInfer, delete that file's hunk from the patch (or generate the patch with
  `git diff --cached -- ':!ICDF_SAMPLING.md'`).
