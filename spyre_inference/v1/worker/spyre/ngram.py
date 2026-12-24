# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MRV2: Spyre N-gram speculator
(vllm/v1/worker/gpu/spec_decode/ngram/speculator.py).

Upstream's propose() runs as-is: its two Triton kernels are bound to csrc/ host ops
by kernels.bind(), so the matcher needs no device path and no Triton on Power/Z.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.v1.worker.gpu.spec_decode.ngram import speculator as upstream

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.states import RequestState


class SpyreNgramSpeculator(upstream.NgramGPUSpeculator):
    """Upstream N-gram, with host matcher kernels in place of Triton."""

    def __init__(
        self, vllm_config: "VllmConfig", device: torch.device, req_states: "RequestState"
    ) -> None:
        from spyre_inference.v1.sample.sampling_kernels import has_sampling_kernels
        from spyre_inference.v1.worker.spyre import kernels

        if kernels.use_triton():
            super().__init__(vllm_config, device, req_states)
            return
        try:
            host = torch.ops._spyre_C
        except Exception:
            host = None
        if not has_sampling_kernels() or host is None or not hasattr(
            host, "mrv2_ngram_scan"
        ):
            raise RuntimeError(
                "Spyre N-gram speculation needs the csrc/ host kernels "
                "(spyre_inference._C with mrv2_ngram_scan). Rebuild the extension."
            )
        # Upstream gates construction on Triton; the launch sites are replaced by
        # kernels.bind(), so only this check needs to be satisfied.
        previous_has_triton = upstream.HAS_TRITON
        upstream.HAS_TRITON = True
        try:
            super().__init__(vllm_config, device, req_states)
        finally:
            upstream.HAS_TRITON = previous_has_triton
