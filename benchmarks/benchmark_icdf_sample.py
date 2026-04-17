#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Benchmark: old vs new icdf_sample.

Old: probs.sort(vocab) + cumsum(vocab)  → [batch, vocab] intermediates
New: topk(max_nnz)    + cumsum(max_nnz) → [batch, max_nnz] intermediates
     (also has a no-sort fast-path when probs are pre-sorted)

Run with:
    python benchmarks/benchmark_icdf_sample.py
    python benchmarks/benchmark_icdf_sample.py --batch-sizes 1 16 128 --top-ks 50 500 32000
"""

import argparse
import gc
from dataclasses import dataclass, field

import torch


# ---------------------------------------------------------------------------
# Inline implementations (so we can compare without patching the module)
# ---------------------------------------------------------------------------

def icdf_sample_old(probs: torch.Tensor, u: torch.Tensor):
    """Original: sort + cumsum over full vocab."""
    u_col = u.unsqueeze(1)
    sorted_p, sorted_idx = probs.sort(dim=-1, descending=True)
    cdf = sorted_p.cumsum(dim=-1)
    pos = torch.searchsorted(cdf, u_col).clamp(max=probs.shape[-1] - 1)
    next_tokens = sorted_idx.gather(1, pos).squeeze(1)
    samp_p = sorted_p.gather(1, pos)
    lower = cdf.gather(1, pos) - samp_p
    updated_u = (
        (u_col - lower) / samp_p.clamp(min=1e-30)
    ).squeeze(1).clamp(0.0, 1.0 - 1e-6)
    return next_tokens, updated_u


def icdf_sample_new(probs: torch.Tensor, u: torch.Tensor):
    """New: topk(max_nnz) + cumsum(max_nnz) — avoids full-vocab sort/cumsum."""
    u_col = u.unsqueeze(1)

    # probs are in vocab order (not sorted); use topk to limit work to
    # the nonzero region instead of sorting/cumsumming all vocab entries.
    k = int((probs > 0).sum(dim=-1).max().item())

    sorted_p, sorted_idx = probs.topk(k, dim=-1, sorted=True)
    cdf = sorted_p.cumsum(dim=-1)
    pos = torch.searchsorted(cdf, u_col).clamp(max=k - 1)
    next_tokens = sorted_idx.gather(1, pos).squeeze(1)
    samp_p = sorted_p.gather(1, pos)
    lower = cdf.gather(1, pos) - samp_p
    updated_u = (
        (u_col - lower) / samp_p.clamp(min=1e-30)
    ).squeeze(1).clamp(0.0, 1.0 - 1e-6)
    return next_tokens, updated_u


# ---------------------------------------------------------------------------
# Test-data helpers
# ---------------------------------------------------------------------------

def make_probs_after_topk(
    batch: int,
    vocab: int,
    top_k: int,
    device: str = "cuda",
) -> torch.Tensor:
    """Simulate post-top-k softmax probs (vocab-order, not sorted).

    Mirrors what apply_top_k_top_p_pytorch produces: top_k entries are
    nonzero (Zipf-distributed) at random vocab positions, the rest are 0.
    """
    top_k = min(top_k, vocab)
    ranks = torch.arange(1, top_k + 1, dtype=torch.float32, device=device)
    raw = ranks.pow(-1.1)
    raw = raw / raw.sum()                                      # [top_k]

    probs = torch.zeros(batch, vocab, dtype=torch.float32, device=device)
    for i in range(batch):
        idx = torch.randperm(vocab, device=device)[:top_k]
        probs[i].scatter_(0, idx, raw)
    return probs


def make_u(batch: int, device: str = "cuda") -> torch.Tensor:
    return torch.rand(batch, dtype=torch.float32, device=device)


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------

@dataclass
class Result:
    label: str
    batch: int
    vocab: int
    top_k: int
    time_ms: float
    peak_mem_mb: float
    tokens: torch.Tensor = field(repr=False)


def bench(fn, probs, u, warmup=10, iters=50) -> tuple[float, float]:
    """Return (avg_time_ms, peak_mem_MB)."""
    # Warmup
    for _ in range(warmup):
        fn(probs, u)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends   = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        starts[i].record()
        fn(probs, u)
        ends[i].record()

    torch.cuda.synchronize()
    times = [starts[i].elapsed_time(ends[i]) for i in range(iters)]
    peak_mb = torch.cuda.max_memory_allocated() / 1024**2
    return sum(times) / len(times), peak_mb


def run_all(
    batch_sizes: list[int],
    vocab_size: int,
    top_ks: list[int],
    warmup: int,
    iters: int,
    device: str = "cuda",
) -> list[Result]:
    results: list[Result] = []

    for batch in batch_sizes:
        for top_k in top_ks:
            probs = make_probs_after_topk(batch, vocab_size, top_k, device=device)
            u = make_u(batch, device=device)

            for label, fn in [("old", icdf_sample_old), ("new", icdf_sample_new)]:
                gc.collect()
                torch.cuda.empty_cache()
                t, mem = bench(fn, probs, u, warmup=warmup, iters=iters)
                tokens, _ = fn(probs, u)
                results.append(Result(
                    label=label,
                    batch=batch,
                    vocab=vocab_size,
                    top_k=top_k,
                    time_ms=t,
                    peak_mem_mb=mem,
                    tokens=tokens,
                ))
            del probs, u
            gc.collect()
            torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def print_table(results: list[Result]):
    print()
    print("=" * 110)
    print("icdf_sample benchmark: old (full-vocab sort+cumsum) vs new (topk(max_nnz)+cumsum)")
    print("=" * 110)
    hdr = (
        f"{'batch':>6} {'top_k':>7}  "
        f"{'old (ms)':>10} {'new (ms)':>10} {'speedup':>8}  "
        f"{'old mem MB':>11} {'new mem MB':>11}"
    )
    print(hdr)
    print("-" * 110)

    prev_batch = None
    it = iter(results)
    for old, new in zip(it, it):
        if old.batch != prev_batch and prev_batch is not None:
            print()
        prev_batch = old.batch
        assert old.label == "old" and new.label == "new"
        speedup = old.time_ms / new.time_ms if new.time_ms > 0 else float("inf")
        print(
            f"{old.batch:>6} {old.top_k:>7}  "
            f"{old.time_ms:>10.4f} {new.time_ms:>10.4f} {speedup:>7.2f}x  "
            f"{old.peak_mem_mb:>11.2f} {new.peak_mem_mb:>11.2f}"
        )
    print("=" * 110)


def verify_correctness(vocab: int = 1024, top_k: int = 50, batch: int = 8):
    """Sanity-check: both implementations return valid token ids."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    probs = make_probs_after_topk(batch, vocab, top_k, device=device)
    u = make_u(batch, device=device)
    tok_old, _ = icdf_sample_old(probs, u)
    tok_new, _ = icdf_sample_new(probs, u)
    assert tok_old.shape == (batch,), f"old shape {tok_old.shape}"
    assert tok_new.shape == (batch,), f"new shape {tok_new.shape}"
    assert (tok_old >= 0).all() and (tok_old < vocab).all(), "old out-of-range"
    assert (tok_new >= 0).all() and (tok_new < vocab).all(), "new out-of-range"
    # Same u → same tokens expected (deterministic)
    assert torch.equal(tok_old, tok_new), (
        f"token mismatch:\n  old={tok_old}\n  new={tok_new}"
    )
    print("Correctness check passed.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark old vs new icdf_sample implementations"
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+",
                        default=[1, 8, 32, 128])
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--top-ks", type=int, nargs="+",
                        default=[50, 200, 1000, 32768],
                        help="Nonzero vocab sizes after top-k filtering (last = no filter)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. This benchmark requires a GPU.")
        return

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"batch sizes : {args.batch_sizes}")
    print(f"vocab size  : {args.vocab_size}")
    print(f"top-ks      : {args.top_ks}  (last entry = no filtering)")
    print(f"iterations  : {args.warmup} warmup + {args.iters} timed")

    if not args.no_verify:
        verify_correctness(vocab=args.vocab_size, top_k=args.top_ks[0])

    results = run_all(
        batch_sizes=args.batch_sizes,
        vocab_size=args.vocab_size,
        top_ks=args.top_ks,
        warmup=args.warmup,
        iters=args.iters,
    )
    print_table(results)


if __name__ == "__main__":
    main()
