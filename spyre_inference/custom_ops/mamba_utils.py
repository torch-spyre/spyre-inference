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

"""Helpers shared by the Spyre state-space layers.

Each layer runs a compiled decode kernel per padded batch and a compiled prefill kernel per
chunk. The kernels read their rows and state slots through small index tensors and write
their output to a staging buffer.
"""

from __future__ import annotations

from functools import cache, lru_cache
from typing import Any

import torch

from spyre_inference.custom_ops.utils import convert


def decode_buckets(max_num_seqs: int) -> list[int]:
    """Decode batch sizes the kernel compiles at: powers of two, and ``max_num_seqs``."""
    sizes = {max_num_seqs}
    size = 1
    while size < max_num_seqs:
        sizes.add(size)
        size *= 2
    return sorted(sizes)


@lru_cache(maxsize=4096)
def cached_upload(
    role: str, values: tuple[float, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """A kernel's index or flag input. Every layer of a step reads the same ones, and each
    upload blocks the host, so a value is uploaded once rather than per layer.

    ``role`` names the kernel input. Two inputs with equal values (a decode row list and
    the null-block slots, a full chunk's read and write rows) would otherwise share one
    tensor, and a compiled kernel guards on its inputs aliasing: warmup would compile the
    aliased variant and serving recompile the other.

    An alternative is to build these tensors once per step in the layer's upstream metadata
    builder (``GDNAttentionMetadataBuilder``, ``Mamba2AttentionMetadataBuilder``), which
    hands them to every layer.
    """
    return convert(torch.tensor(values, dtype=dtype), device=device)


@cache
def output_staging(rows: int, width: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """``[rows + 1, width]``: the kernels write their rows here in-graph, and padded rows to
    the extra last one. Copied whole into the op's output once per step, so serving does no
    eager row-range copy, whose shape would change with every request. Shared by every
    layer, each of which copies it out before the next one runs."""
    return torch.zeros(rows + 1, width, dtype=dtype, device=device)


class SpyreMambaBase:
    """Placed before the upstream layer class: binds Spyre's state tensors and copies the
    output staging into the op's output."""

    def bind_kv_cache(self, kv_cache: Any) -> None:
        # Spyre allocates each state as its own tensor (kv_cache_setup), not as a raw
        # page that upstream would re-view per state.
        if isinstance(kv_cache, tuple):
            self.kv_cache = kv_cache
            return
        super().bind_kv_cache(kv_cache)

    def _flush_output(self, output: torch.Tensor) -> None:
        rows, width = output.shape
        output.copy_(output_staging(rows, width, output.dtype, output.device)[:rows])
