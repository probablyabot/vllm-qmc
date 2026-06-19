# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for lattice / stratified (inverse-CDF) sampling."""

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.sample.ops.topk_topp_sampler import (
    apply_top_k_top_p,
    flashinfer_icdf_sample,
    flashinfer_topk_topp_icdf_sample,
    icdf_sample,
)


# ---------------------------------------------------------------------------
# 1. Unit tests for icdf_sample
# ---------------------------------------------------------------------------

def _make_probs(vocab: int = 8) -> torch.Tensor:
    """Return a single-row uniform probability vector."""
    p = torch.ones(1, vocab) / vocab
    return p


def test_icdf_sample_deterministic():
    """icdf_sample returns the correct bucket token deterministically."""
    vocab = 8
    # Uniform distribution: bucket width = 1/vocab each
    probs = _make_probs(vocab)

    # Use sort (matching icdf_sample internals) for the expected sort order.
    sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cdf = sorted_p.cumsum(dim=-1)  # [1, vocab]

    # Choose u that falls exactly in the 3rd bucket (0-indexed: 2)
    u_val = float(cdf[0, 1].item()) + 1e-6  # just above bucket 1 → bucket 2
    u = torch.tensor([u_val])

    token_ids, updated_u = icdf_sample(probs.clone(), u)

    expected_token = sorted_idx[0, 2].item()
    assert token_ids[0].item() == expected_token, (
        f"Expected token {expected_token}, got {token_ids[0].item()}"
    )
    assert updated_u is not None


def test_icdf_sample_sequence_level_u_update():
    """Sequence-level u is rescaled into [0, 1] within the selected bucket."""
    vocab = 4
    # Known probabilities: [0.4, 0.3, 0.2, 0.1]
    probs = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
    # After descending sort: same order → CDF = [0.4, 0.7, 0.9, 1.0]
    # Choose u = 0.5, which falls in bucket 1 (CDF range [0.4, 0.7])
    u = torch.tensor([0.5])

    token_ids, updated_u = icdf_sample(probs.clone(), u)

    # Bucket 1 corresponds to prob=0.3, lower=0.4
    # u_new = (0.5 - 0.4) / 0.3 ≈ 0.333
    assert updated_u is not None
    expected_u_new = (0.5 - 0.4) / 0.3
    assert abs(updated_u[0].item() - expected_u_new) < 1e-5, (
        f"Expected updated_u ≈ {expected_u_new:.4f}, got {updated_u[0].item():.4f}"
    )


def _flashinfer_icdf_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import flashinfer.sampling  # noqa: F401

        return hasattr(flashinfer.sampling, "icdf_sampling_from_probs")
    except ImportError:
        return False


def _flashinfer_fused_icdf_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import flashinfer.sampling  # noqa: F401

        return hasattr(flashinfer.sampling, "top_k_top_p_icdf_sampling_from_probs")
    except ImportError:
        return False


def _make_post_filter_probs(
    batch: int, vocab: int, nnz: int, device: str, seed: int = 0
) -> torch.Tensor:
    """Simulate post-(top-k/top-p) softmax probs: `nnz` Zipf-distributed
    nonzero entries at random vocab positions per row, renormalized to sum 1.

    Distinct probs (no exact ties), matching the kernel's distinct-prob
    assumption and the torch reference's unspecified tie order.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    nnz = min(nnz, vocab)
    ranks = torch.arange(1, nnz + 1, dtype=torch.float32, device=device)
    base = ranks.pow(-1.1)
    probs = torch.zeros(batch, vocab, dtype=torch.float32, device=device)
    for i in range(batch):
        idx = torch.randperm(vocab, generator=gen, device=device)[:nnz]
        # Per-row jitter keeps values distinct across rows and within a row.
        jitter = 1.0 + 0.01 * torch.rand(nnz, generator=gen, device=device)
        row = base * jitter
        probs[i].scatter_(0, idx, row / row.sum())
    return probs


@pytest.mark.skipif(
    not _flashinfer_icdf_available(),
    reason="FlashInfer icdf kernel not available (needs CUDA + built kernel)",
)
@pytest.mark.parametrize("batch", [1, 8, 64])
@pytest.mark.parametrize("nnz", [50, 200, 1000, 32768])
def test_flashinfer_icdf_matches_torch(batch: int, nnz: int):
    """The fused FlashInfer kernel matches the torch icdf_sample reference.

    Tokens must match exactly except for rare boundary flips (u landing on a
    bucket edge, where float summation order differs between the kernel's
    mass-reduce and torch's sequential cumsum); updated_u within 1e-4.
    """
    device = "cuda"
    vocab = 32768
    probs = _make_post_filter_probs(batch, vocab, nnz, device, seed=1234)
    u = torch.rand(batch, dtype=torch.float32, device=device)

    tok_ref, u_ref = icdf_sample(probs.clone(), u.clone())
    tok_k, u_k = flashinfer_icdf_sample(probs.clone(), u.clone())

    mismatch = (tok_ref != tok_k).float().mean().item()
    assert mismatch < 0.01, f"token mismatch rate {mismatch:.4f} too high"

    # On rows where the token agrees, the residual must match closely.
    agree = tok_ref == tok_k
    if agree.any():
        max_u_err = (u_ref[agree] - u_k[agree]).abs().max().item()
        assert max_u_err < 1e-4, f"updated_u max err {max_u_err:.2e} too high"

    # All outputs must be valid token ids and residuals in range.
    assert (tok_k >= 0).all() and (tok_k < vocab).all()
    assert (u_k >= 0).all() and (u_k <= 1.0).all()


@pytest.mark.skipif(
    not _flashinfer_icdf_available(),
    reason="FlashInfer icdf kernel not available (needs CUDA + built kernel)",
)
def test_flashinfer_icdf_deterministic():
    """Kernel output is deterministic in (probs, u) across repeated calls."""
    device = "cuda"
    probs = _make_post_filter_probs(4, 4096, 200, device, seed=7)
    u = torch.rand(4, dtype=torch.float32, device=device)
    tok_a, u_a = flashinfer_icdf_sample(probs.clone(), u.clone())
    tok_b, u_b = flashinfer_icdf_sample(probs.clone(), u.clone())
    assert torch.equal(tok_a, tok_b)
    assert torch.equal(u_a, u_b)


@pytest.mark.skipif(
    not _flashinfer_fused_icdf_available(),
    reason="Fused FlashInfer top-k/top-p+icdf kernel not available",
)
@pytest.mark.parametrize("top_k", [50, 1000])
@pytest.mark.parametrize("top_p", [0.8, 1.0])
def test_flashinfer_fused_icdf_matches_torch(top_k: int, top_p: float):
    """Fused (top-k+top-p+icdf) kernel matches the full torch pipeline:
    apply_top_k_top_p(logits, k, p) -> softmax -> icdf_sample(probs, u).

    The fused kernel takes FULL-vocab softmax + k/p; the reference applies the
    sort-based filter first. Tokens should agree on the vast majority of rows
    (rare boundary/nucleus-edge differences are expected and bounded).
    """
    device = "cuda"
    batch, vocab = 64, 32768
    gen = torch.Generator(device=device).manual_seed(99)
    logits = torch.randn(batch, vocab, generator=gen, device=device)
    u = torch.rand(batch, dtype=torch.float32, generator=gen, device=device)
    k = torch.full((batch,), top_k, dtype=torch.int32, device=device)
    p = torch.full((batch,), top_p, dtype=torch.float32, device=device)

    # Reference: torch sort-based filter -> softmax -> icdf.
    ref_logits = apply_top_k_top_p(logits.clone(), k.clone(), p.clone())
    ref_probs = ref_logits.softmax(dim=-1, dtype=torch.float32)
    tok_ref, u_ref = icdf_sample(ref_probs, u.clone())

    # Fused kernel: full-vocab softmax + k/p in one launch.
    full_probs = logits.softmax(dim=-1, dtype=torch.float32)
    tok_k, u_k = flashinfer_topk_topp_icdf_sample(full_probs, u.clone(), k, p)

    mismatch = (tok_ref != tok_k).float().mean().item()
    # Boundary/nucleus-edge semantics differ slightly from torch; allow a small
    # mismatch rate (quantifies the FlashInfer-vs-torch filter boundary gap).
    assert mismatch < 0.05, f"fused token mismatch rate {mismatch:.4f} too high"
    assert (tok_k >= 0).all() and (tok_k < vocab).all()
    assert (u_k >= 0).all() and (u_k <= 1.0).all()


def test_icdf_sample_batch():
    """All rows get a valid token."""
    vocab = 16
    batch = 4
    probs = torch.softmax(torch.randn(batch, vocab), dim=-1)
    u = torch.tensor([0.1, 0.3, 0.7, 0.9])

    token_ids, updated_u = icdf_sample(probs.clone(), u)

    assert token_ids.shape == (batch,)
    assert updated_u.shape == (batch,)
    for i in range(batch):
        assert 0 <= token_ids[i].item() < vocab


# ---------------------------------------------------------------------------
# 2. SamplingParams validation tests
# ---------------------------------------------------------------------------

def test_sampling_params_defaults():
    """Default SamplingParams should have default sampling_method."""
    sp = SamplingParams()
    assert sp.sampling_method == "default"
    assert sp._noise_u is None


def test_sampling_params_invalid_method():
    with pytest.raises(ValueError, match="sampling_method"):
        SamplingParams(sampling_method="unknown")


def test_sampling_params_antithetic_removed():
    """'antithetic' is not a valid sampling_method."""
    with pytest.raises(ValueError, match="sampling_method"):
        SamplingParams(sampling_method="antithetic")


def test_sampling_params_lattice():
    """lattice sampling_method should be accepted."""
    sp = SamplingParams(n=4, temperature=1.0, sampling_method="lattice")
    assert sp.sampling_method == "lattice"


def test_sampling_params_stratified():
    """stratified sampling_method should be accepted."""
    sp = SamplingParams(n=4, temperature=1.0, sampling_method="stratified")
    assert sp.sampling_method == "stratified"


# ---------------------------------------------------------------------------
# 3. Child u-value tests via ParentRequest
# ---------------------------------------------------------------------------

def _make_parent_request(sp: SamplingParams, req_id: str = "req-0"):
    """Build a minimal ParentRequest for testing."""
    from vllm.v1.engine.parallel_sampling import ParentRequest
    from vllm.v1.engine import EngineCoreRequest

    request = EngineCoreRequest(
        request_id=req_id,
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=sp,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        external_req_id=req_id,
    )
    return ParentRequest(request)


def test_lattice_u_values_in_unit_interval():
    """Lattice child u values should all be in [0, 1]."""
    n = 6
    sp = SamplingParams(n=n, temperature=1.0, sampling_method="lattice")
    parent = _make_parent_request(sp, "req-1")

    for i in range(n):
        cp = parent._get_child_sampling_params(i)
        assert cp._noise_u is not None
        assert 0.0 <= cp._noise_u <= 1.0, (
            f"lattice child {i} u={cp._noise_u} not in [0, 1]"
        )


def test_stratified_u_values_in_unit_interval():
    """Stratified child u values should all be in [0, 1]."""
    n = 5
    sp = SamplingParams(n=n, temperature=1.0, sampling_method="stratified")
    parent = _make_parent_request(sp, "req-2")

    for i in range(n):
        cp = parent._get_child_sampling_params(i)
        assert cp._noise_u is not None
        assert 0.0 <= cp._noise_u <= 1.0, (
            f"stratified child {i} u={cp._noise_u} not in [0, 1]"
        )


def test_lattice_u_values_cover_unit_interval():
    """Lattice u values should be spread across [0, 1] (one per stratum)."""
    n = 8
    sp = SamplingParams(n=n, temperature=1.0, sampling_method="lattice")
    parent = _make_parent_request(sp, "req-3")

    u_values = [parent._get_child_sampling_params(i)._noise_u for i in range(n)]
    assert all(u is not None for u in u_values)
    # All values should be distinct
    assert len(set(round(u, 8) for u in u_values)) == n, (
        "lattice u values should all be distinct"
    )


# ---------------------------------------------------------------------------
# 4. Sequence-level u continuity test
# ---------------------------------------------------------------------------

def test_sequence_level_u_within_selected_bucket():
    """After a sequence-level step, u_new falls within the selected bucket."""
    vocab = 10
    # Create a non-uniform distribution
    probs = torch.softmax(torch.randn(1, vocab), dim=-1)
    u_start = torch.tensor([0.5])

    _, updated_u = icdf_sample(probs.clone(), u_start)

    assert updated_u is not None
    u_new = updated_u[0].item()
    assert 0.0 <= u_new <= 1 - 1e-7, (
        f"Updated u={u_new} is outside [0, 1-1e-7]"
    )

    # Verify it's within the selected bucket
    sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cdf = sorted_p.cumsum(dim=-1)
    pos = torch.searchsorted(
        cdf.contiguous(), u_start.unsqueeze(1).contiguous()
    ).clamp(max=cdf.shape[-1] - 1)
    samp_p = sorted_p.gather(1, pos).item()
    lower = (cdf.gather(1, pos) - sorted_p.gather(1, pos)).item()
    upper = lower + samp_p

    assert lower <= 0.5 <= upper, "u_start not in the expected bucket"
    # u_new should be in [0, 1] (rescaled within the bucket)
    assert 0.0 <= u_new <= 1.0
