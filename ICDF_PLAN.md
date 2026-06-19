# ICDF fused sampling — validation & completion plan

Forward-looking plan to take the fused inverse-CDF (icdf) sampler from
"written but unvalidated" to "validated, measured, and merged." For the *design*
see `ICDF_SAMPLING.md` (inside `patches/flashinfer-icdf.patch`); for *setup*
see `PRIVATE_FLASHINFER_SETUP.md`.

## Current state

- **Written, not compiled or run on a GPU.** ~1,100 lines across two repos.
- Committed to branch `icdf-fused-sampling` on `vllm-qmc`:
  - vLLM wiring: `vllm/envs.py` (`VLLM_USE_FLASHINFER_ICDF`),
    `vllm/v1/sample/ops/topk_topp_sampler.py` (dispatch + wrappers + fused
    fast-path, torch `icdf_sample` fallback), parity tests.
  - `patches/flashinfer-icdf.patch` — the FlashInfer kernel (radix-select),
    applied to an upstream checkout at build time.
  - `PRIVATE_FLASHINFER_SETUP.md` — the runbook.
- The kernel is **radix-select** (fixed-pass, draw-free); correct by hand on a
  worked example, but no GPU has touched it.

## Definition of done

1. FlashInfer fork builds with the patch applied.
2. Standalone kernel sanity check matches a torch reference (~100% token match).
3. Parity tests pass (and actually *run*, not skip).
4. End-to-end lattice/stratified generation matches the torch path.
5. Perf measured vs the torch path; decision recorded.
6. Decision on where the kernel permanently lives + whether bit-determinism is needed.

## Plan (run on the GPU box)

### Phase 0 — Build (prereq)
Follow `PRIVATE_FLASHINFER_SETUP.md` §B: clone vLLM branch, clone upstream
FlashInfer `--recursive`, `git apply --reject patches/flashinfer-icdf.patch`,
then `pip install --no-build-isolation -e .`. Check for `.rej` files (version
skew on the binding hunks) and hand-merge if any.

### Phase 1 — Isolated kernel sanity (fastest signal, no vLLM)
Directly call `flashinfer.sampling.icdf_sampling_from_probs` /
`top_k_top_p_icdf_sampling_from_probs` on random softmax probs and compare the
plain kernel to a torch descending-CDF reference
(`probs.sort(desc) → cumsum → searchsorted`). Want ~1.0 token match + residuals
in `[0,1)` + determinism across two calls. If this fails, fix before Phase 2.

### Phase 2 — Parity tests (correctness gate)
```bash
VLLM_USE_FLASHINFER_ICDF=1 python -m pytest \
    tests/v1/sample/test_lattice_stratified_sampling.py -v -rs
```
- `test_flashinfer_icdf_matches_torch` (batch {1,8,64} × nnz {50,200,1000,32768})
- `test_flashinfer_icdf_deterministic`
- `test_flashinfer_fused_icdf_matches_torch` (top_k {50,1000} × top_p {0.8,1.0})

`-rs` shows skip reasons. **SKIPPED ≠ pass** — a skip means the kernel wasn't
picked up (not built, or flag unset).

### Phase 3 — End-to-end vLLM
Run a short lattice and stratified generation with `VLLM_USE_FLASHINFER_ICDF=1`,
and the same with the flag off (torch path). Token sequences should match
closely. Re-run the QMC low-discrepancy sanity checks to confirm the residual
carry-forward still behaves.

### Phase 4 — Benchmark (harness not yet written)
Measure plain-icdf vs fused-icdf vs the torch `apply_top_k_top_p → softmax →
icdf_sample` path across batch × vocab. Expect the win at small batch
(latency/sync-bound); confirm it doesn't regress at large batch (5–9 fixed HBM
passes vs torch's single sort). Deliverable: a `benchmarks/` script + a results
table appended here.

### Phase 5 — Decisions / follow-ups
- **Kernel home:** patch-in-repo is the current choice; wire
  `git apply patches/flashinfer-icdf.patch` into `tools/flashinfer-build.sh` so
  every build applies it automatically.
- **Bit-determinism:** histograms use shared `atomicAdd` (deterministic only up
  to float-add reordering). If QMC reproducibility needs bit-exactness, replace
  with an ordered reduction (slower) — decide based on measured run-to-run drift.
- **Top-p boundary:** the kernel keeps `S = {prob ≥ t_filter}` (includes the
  nucleus crosser); may differ from torch's mask by one token on rare rows. The
  fused parity test quantifies this — decide whether the gap is acceptable.

## Risks to watch
- **Version skew** — binding hunks (`csrc/*`, `flashinfer/*.py`) may `.rej`
  against a FlashInfer version ≠ 0.6.x; the `.cuh` kernel is stable.
- **Submodules** — always clone FlashInfer `--recursive` or the build fails.
- **Determinism** — see Phase 5; ~1e-7 jitter can flip a token only at exact
  bucket edges.

## References
- Design: `ICDF_SAMPLING.md` (inside `patches/flashinfer-icdf.patch`)
- Setup runbook: `PRIVATE_FLASHINFER_SETUP.md`
- Patch: `patches/flashinfer-icdf.patch`
