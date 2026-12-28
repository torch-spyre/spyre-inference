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

"""Final online-softmax normalization with optional attention sinks (gpt-oss).

``sinks.normalize`` is the last step of every sink-carrying page-attention prefill:
it divides by the softmax denominator after adding each head's sink logit, with the
running max lifted to the sink first so no exponent exceeds 0 in fp16. These tests
pin the math against a float64 oracle, in both tile layouts the kernels feed it.
"""

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available

from spyre_inference.v1.attention.ops import sinks

pytestmark = pytest.mark.attention

_DTYPE = torch.float16
# vLLM's own float16 bound for these ops (see tests/custom_ops/test_rms_norm.py).
_ATOL, _RTOL = 1e-2, 2e-3


@pytest.fixture()
def device(request):
    device_mode = request.param
    if device_mode == "spyre" and not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device(device_mode)


@pytest.mark.parametrize("device", ["cpu", "spyre"], indirect=True)
def test_none_sinks_is_plain_division(device):
    tile_max = torch.randn(2, 2, 17, 1, dtype=_DTYPE, device=device)
    tile_sum = torch.rand(2, 2, 17, 1, dtype=_DTYPE, device=device) + 1.0
    tile_output = torch.randn(2, 2, 17, 32, dtype=_DTYPE, device=device)

    out = sinks.normalize(tile_max, tile_sum, tile_output, None)

    assert torch.equal(out.cpu(), (tile_output / tile_sum).cpu())


def _reference(tile_max, tile_sum, tile_output, sinks_):
    new_max = torch.maximum(tile_max.double(), sinks_.double())
    rescale = torch.exp(tile_max.double() - new_max)
    denom = tile_sum.double() * rescale + torch.exp(sinks_.double() - new_max)
    return tile_output.double() * rescale / denom


def _to(device, *tensors):
    return [t.to(device=device, dtype=_DTYPE) for t in tensors]


def _random_state(*leading, device):
    gen = torch.Generator().manual_seed(0)
    tile_max = torch.randn(*leading, 1, generator=gen) * 2
    tile_sum = torch.rand(*leading, 1, generator=gen) * 50 + 1.0
    tile_output = torch.randn(*leading, 32, generator=gen)
    # gpt-oss-20b's sinks span -2.45..8.19. The call site unsqueezes [heads, ..., 1] to
    # broadcast over the query-row axis, so sinks carry two trailing size-1 axes.
    sinks_ = torch.rand(*leading[:-1], 1, 1, generator=gen) * 10.7 - 2.5
    return _to(device, tile_max, tile_sum, tile_output, sinks_)


@pytest.mark.parametrize("device", ["cpu", "spyre"], indirect=True)
@pytest.mark.parametrize("grouped", [True, False])
def test_matches_float64_reference(device, grouped):
    """[heads, kv_groups, rows, 1] tiles (grouped) and [heads, rows, 1] (ungrouped)."""
    leading = (2, 3, 17) if grouped else (2, 17)
    tile_max, tile_sum, tile_output, sinks_ = _random_state(*leading, device=device)

    out = sinks.normalize(tile_max, tile_sum, tile_output, sinks_)

    ref = _reference(tile_max.cpu(), tile_sum.cpu(), tile_output.cpu(), sinks_.cpu())
    assert out.shape == tile_output.shape and out.dtype == _DTYPE
    assert torch.allclose(out.cpu().double(), ref, atol=_ATOL, rtol=_RTOL)


@pytest.mark.parametrize("device", ["cpu", "spyre"], indirect=True)
def test_dominant_sink_takes_nearly_all_the_mass(device):
    gen = torch.Generator().manual_seed(1)
    tile_max = torch.randn(2, 3, 16, 1, generator=gen) * 2
    tile_sum = torch.rand(2, 3, 16, 1, generator=gen) * 50 + 1.0
    tile_output = torch.randn(2, 3, 16, 32, generator=gen)
    sinks_ = tile_max + 8.0  # the sink outbids the running max; exp(-8) stays normal fp16
    tile_max, tile_sum, tile_output, sinks_ = _to(device, tile_max, tile_sum, tile_output, sinks_)

    out = sinks.normalize(tile_max, tile_sum, tile_output, sinks_)

    ref = _reference(tile_max.cpu(), tile_sum.cpu(), tile_output.cpu(), sinks_.cpu())
    # The output shrinks to exp(-8) of the no-sink scale; fp16 cannot carry it in atol.
    assert torch.allclose(out.cpu().double(), ref, atol=1e-5, rtol=2e-2)


@pytest.mark.parametrize("device", ["cpu", "spyre"], indirect=True)
def test_negligible_sink_reduces_to_plain_division(device):
    gen = torch.Generator().manual_seed(2)
    tile_max = torch.randn(2, 3, 16, 1, generator=gen) * 2
    tile_sum = torch.rand(2, 3, 16, 1, generator=gen) * 50 + 1.0
    tile_output = torch.randn(2, 3, 16, 32, generator=gen)
    sinks_ = tile_max - 25.0  # exp underflows to exactly 0 in fp16
    tile_max, tile_sum, tile_output, sinks_ = _to(device, tile_max, tile_sum, tile_output, sinks_)

    out = sinks.normalize(tile_max, tile_sum, tile_output, sinks_)

    assert torch.equal(out.cpu(), (tile_output / tile_sum).cpu())


@pytest.mark.parametrize("device", ["cpu", "spyre"], indirect=True)
def test_large_positive_sink_stays_finite(device):
    """The max is lifted to the sink first, so no exponent exceeds 0 and nothing infs."""
    gen = torch.Generator().manual_seed(3)
    tile_max = torch.randn(2, 3, 16, 1, generator=gen) * 2
    tile_sum = torch.rand(2, 3, 16, 1, generator=gen) * 50 + 1.0
    tile_output = torch.randn(2, 3, 16, 32, generator=gen)
    sinks_ = torch.full((2, 3, 1, 1), 30.0)  # exp(30) overflows fp16 outright
    tile_max, tile_sum, tile_output, sinks_ = _to(device, tile_max, tile_sum, tile_output, sinks_)

    out = sinks.normalize(tile_max, tile_sum, tile_output, sinks_)

    ref = _reference(tile_max.cpu(), tile_sum.cpu(), tile_output.cpu(), sinks_.cpu())
    assert torch.isfinite(out.float()).all()
    assert torch.allclose(out.cpu().double(), ref, atol=1e-5, rtol=2e-2)


@pytest.mark.parametrize("device", ["cpu", "spyre"], indirect=True)
def test_sink_broadcasts_over_the_query_row_axis(device):
    """The prefill call site unsqueezes [heads, groups, 1] to broadcast over rows."""
    gen = torch.Generator().manual_seed(4)
    tile_max = torch.randn(2, 3, 9, 1, generator=gen) * 2
    tile_sum = torch.rand(2, 3, 9, 1, generator=gen) * 50 + 1.0
    tile_output = torch.randn(2, 3, 9, 32, generator=gen)
    sinks_ = torch.rand(2, 3, 1, generator=gen) * 10 - 2.5
    tile_max, tile_sum, tile_output, sinks_src = _to(
        device, tile_max, tile_sum, tile_output, sinks_
    )

    out = sinks.normalize(tile_max, tile_sum, tile_output, sinks_src.unsqueeze(-1))

    sinks_ref = sinks_src.cpu().unsqueeze(-1)
    ref = _reference(tile_max.cpu(), tile_sum.cpu(), tile_output.cpu(), sinks_ref)
    assert torch.allclose(out.cpu().double(), ref, atol=_ATOL, rtol=_RTOL)
