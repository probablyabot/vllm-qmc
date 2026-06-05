# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random
from copy import copy
from typing import cast

import torch

from vllm.outputs import CompletionOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.metrics.stats import IterationStats


class ParentRequest:
    """Info, state & processing for parallel sampling request.

    Store parent request ID and sampling params.
    Facilitate generating child request sampling params.
    """

    request_id: str
    external_req_id: str
    sampling_params: SamplingParams

    # To track the completion of child requests
    child_requests: set[str]

    # To aggregate child completions when not streaming
    output_aggregator: list[CompletionOutput]

    # To find the max number of generated tokens across all children
    max_num_generation_tokens: int

    # To efficiently obtain child sampling params
    cached_child_sampling_params: SamplingParams | None

    def __init__(self, request: EngineCoreRequest) -> None:
        assert request.external_req_id is not None
        sampling_params = request.params
        self.request_id = request.request_id
        self.external_req_id = request.external_req_id
        self.sampling_params = sampling_params

        self.child_requests = set()
        self.output_aggregator = (
            [cast(CompletionOutput, None)] * sampling_params.n
            if (sampling_params.output_kind == RequestOutputKind.FINAL_ONLY)
            else []
        )
        self.max_num_generation_tokens = 0
        self.cached_child_sampling_params = None

        # For lattice / stratified: pick a group-level base seed when the user
        # did not provide one, then precompute one u value per child.
        self._base_seed: int | None = (
            random.randint(0, 2**31 - 1)
            if sampling_params.sampling_method != "default"
            and sampling_params.seed is None
            else None
        )
        # Each child's noise: a length-1 list for lattice/stratified (initial
        # u, CRN-forwarded), or a length-max_tokens list for sobol.
        self._child_noise_u: list[list[float]] | None = None
        method = sampling_params.sampling_method
        if method != "default":
            base_seed = (
                sampling_params.seed
                if sampling_params.seed is not None
                else self._base_seed
            )
            assert base_seed is not None
            gen = torch.Generator()
            gen.manual_seed(base_seed)
            n = sampling_params.n
            if method == "lattice":
                offset = torch.rand(1, generator=gen).item()
                self._child_noise_u = [[((i / n) + offset) % 1.0] for i in range(n)]
            elif method == "stratified":
                u_base = torch.rand(n, generator=gen)
                self._child_noise_u = [
                    [(i + u_base[i].item()) / n] for i in range(n)
                ]
            elif method == "sobol":
                # Draw n unscrambled Sobol points in [0, 1]^max_tokens and
                # apply a random shift (mod 1) shared across all n points
                # (Cranley-Patterson rotation). Row i is child i's per-token
                # noise vector; column t is the u value used at token position
                # t. draw_base2 produces 2^m points (the only count for which
                # Sobol's balance properties hold); we draw the smallest
                # 2^m >= n and slice to n.
                assert sampling_params.max_tokens is not None
                dim = sampling_params.max_tokens
                sobol = torch.quasirandom.SobolEngine(
                    dimension=dim, scramble=False, seed=base_seed
                )
                m = (n - 1).bit_length()  # ceil(log2(n)), with n=1 -> m=0
                points = sobol.draw_base2(m, dtype=torch.float32)[:n]  # [n, dim]
                shift = torch.rand(dim, generator=gen, dtype=torch.float32)
                points = (points + shift) % 1.0
                # Avoid the 0.0 endpoint that SobolEngine can emit; icdf_sample
                # clamps below 1 - 1e-7 already.
                points = points.clamp_(min=1e-7, max=1.0 - 1e-7)
                self._child_noise_u = [points[i].tolist() for i in range(n)]

    def _get_child_sampling_params(
        self,
        index: int,
    ) -> SamplingParams:
        """Efficiently obtain child `sampling_params`

        If `sampling_params.seed` is not `None` then
        each child request requires a unique clone of
        parent `sampling_params` with a unique seed.

        For non-default sampling methods, each child gets a unique `_noise_u`
        value and caching is disabled.

        Args:
          index: index within `n` child requests

        Returns:
          Child `sampling_params` instance.
        """
        seed = self.sampling_params.seed
        method = self.sampling_params.sampling_method

        # For non-default methods, always build a fresh child with unique _noise_u
        if method != "default":
            child_sampling_params = copy(self.sampling_params)
            child_sampling_params.n = 1
            assert self._child_noise_u is not None
            child_sampling_params._noise_u = self._child_noise_u[index]

            if seed is not None:
                child_sampling_params.seed = seed + index
            return child_sampling_params

        # Default method: use caching when there is no per-request seed
        if self.cached_child_sampling_params:
            # Reuse child sampling_params data structure
            return self.cached_child_sampling_params
        # Build child sampling_params
        child_sampling_params = copy(self.sampling_params)
        child_sampling_params.n = 1
        if seed is None:
            # Cache child sampling_params for later reuse
            self.cached_child_sampling_params = child_sampling_params
        else:
            # Each child gets a clone with a unique seed
            child_sampling_params.seed = seed + index
        return child_sampling_params

    def get_child_info(self, index: int) -> tuple[str, SamplingParams]:
        """Get child request ID and sampling params.

        Args:
          index: index within `n` child requests.

        Returns:
          (request ID, sampling_params) tuple
        """
        child_req_id = f"{index}_{self.request_id}"
        self.child_requests.add(child_req_id)
        return child_req_id, self._get_child_sampling_params(index)

    @property
    def n(self) -> int:
        return self.sampling_params.n

    def get_outputs(
        self,
        child_request_id: str,
        completion_output: CompletionOutput,
    ) -> tuple[list[CompletionOutput], bool]:
        already_finished_and_returned: bool = False
        if completion_output.finished():
            if child_request_id in self.child_requests:
                self.child_requests.remove(child_request_id)
            else:
                # child request ID is not available in child_requests
                # which means the request had finished in previous
                # batch step and returned to the client earlier
                already_finished_and_returned = True

        if self.sampling_params.output_kind != RequestOutputKind.FINAL_ONLY:
            # If streaming, just return the current output
            #
            # DO NOT output finished and already returned child request to client again
            outputs = [] if already_finished_and_returned else [completion_output]
        else:
            # If not streaming, aggregate the n final outputs.
            self.output_aggregator[completion_output.index] = completion_output
            outputs = [] if self.child_requests else self.output_aggregator

        finished = not self.child_requests
        return outputs, finished

    def observe_num_generation_tokens(self, num_generation_tokens: int):
        self.max_num_generation_tokens = max(
            num_generation_tokens, self.max_num_generation_tokens
        )
        return self.max_num_generation_tokens

    @staticmethod
    def observe_finished_request(
        parent_req: "ParentRequest | None",
        iteration_stats: IterationStats,
        num_generation_tokens: int,
    ):
        n_param = parent_req.n if parent_req is not None else 1

        if parent_req is not None:
            num_generation_tokens = parent_req.observe_num_generation_tokens(
                num_generation_tokens
            )

        # Child requests finished, we can now record to iteration stats
        if parent_req is None or not parent_req.child_requests:
            iteration_stats.max_num_generation_tokens_iter.append(num_generation_tokens)
            iteration_stats.n_params_iter.append(n_param)
