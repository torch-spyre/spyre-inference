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

"""
Test Spyre RoPE custom op correctness against upstream CPU reference implementations.
"""

import pytest
import torch

LLAMA3_ROPE_PARAMS = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 4096,
}

YARN_ROPE_PARAMS = {
    "rope_type": "yarn",
    "factor": 4.0,
    "original_max_position_embeddings": 2048,
    "extrapolation_factor": 1,
    "attn_factor": 1,
    "beta_fast": 32,
    "beta_slow": 1,
}

# Gemma-4 full-attention "proportional" RoPE: partial_rotary_factor<1, but
# Gemma4RotaryEmbedding sets rotary_dim==head_size and identity-pads the rest, so the
# neox full-rotary path applies unchanged. (partial=0.25, theta=1e6 = real 31B config.)
GEMMA4_ROPE_PARAMS = {
    "rope_type": "proportional",
    "partial_rotary_factor": 0.25,
    "rope_theta": 1_000_000.0,
}
# head_size values for the proportional path; the 2x2 inner dim head_size//2 is
# stick-aligned for both (512->256, 256->128).
GEMMA4_HEAD_SIZES = [512, 256]

# 2x2 inner dim stick-aligned (64, 128): the CPU tests that call _rotate_neox_2x2 directly.
ALIGNED_HEAD_SIZES = [128, 256]
# 64 adds a sub-stick half (32), which forward_oot routes to the split-free path.
HEAD_SIZES = [64, *ALIGNED_HEAD_SIZES]

# Neox partial rotary, (head_size, partial_rotary_factor), all on the split-free path:
# 64 of 128 (GLM-4.x, MiniMax-M3), 64 of 256 (Qwen3-Next; Qwen3.5/Qwen4 attention), and 128 of
# 256, whose half is stick-aligned but would still need a slice of each head for 2x2.
PARTIAL_ROTARY = [(128, 0.5), (256, 0.25), (256, 0.5)]

# M-RoPE, (head_size, partial_rotary_factor, mrope_section, mrope_interleaved):
# Qwen3.5/3.6 and Qwen4 (partial, interleaved: the split-free cache), Qwen2-VL/Qwen2.5-VL
# (chunked) and Qwen3-VL (interleaved), both full rotary on the 2x2 cache.
MROPE = [
    (256, 0.25, [11, 11, 10], True),
    (128, 1.0, [16, 24, 24], False),
    (128, 1.0, [24, 20, 20], True),
]


def _mrope(head_size, partial_rotary_factor, mrope_section, mrope_interleaved, max_position):
    from vllm.model_executor.layers.rotary_embedding import get_rope

    return get_rope(
        head_size,
        max_position,
        is_neox_style=True,
        rope_parameters={
            "rope_type": "default",
            "partial_rotary_factor": partial_rotary_factor,
            "mrope_section": mrope_section,
            "mrope_interleaved": mrope_interleaved,
        },
        dtype=torch.float16,
        mrope_positions_factor=1,
    )


def _make_qk(num_tokens, num_q_heads, num_kv_heads, head_size, flatten):
    """Build (query, key) on CPU as 2D [T, H*D] (production) or 3D [T, H, D]."""
    query = torch.randn(num_tokens, num_q_heads, head_size, dtype=torch.float16)
    key = torch.randn(num_tokens, num_kv_heads, head_size, dtype=torch.float16)
    if flatten:
        query = query.reshape(num_tokens, num_q_heads * head_size)
        key = key.reshape(num_tokens, num_kv_heads * head_size)
    return query, key


@pytest.mark.rotary
def test_llama3_rotary_oot_registration(default_vllm_config):
    """Verify get_rope(rope_type='llama3') resolves to SpyreLlama3RotaryEmbedding."""
    from vllm.model_executor.layers.rotary_embedding import get_rope

    from spyre_inference.custom_ops.rotary_embedding import SpyreLlama3RotaryEmbedding

    rope = get_rope(
        head_size=128,
        max_position=2048,
        is_neox_style=True,
        rope_parameters=LLAMA3_ROPE_PARAMS,
        dtype=torch.float16,
    )

    assert isinstance(rope, SpyreLlama3RotaryEmbedding), (
        f"Expected SpyreLlama3RotaryEmbedding, got {type(rope).__name__}"
    )


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", ALIGNED_HEAD_SIZES)
def test_rotation_math_matches_reference_cpu(default_vllm_config, head_size):
    """CPU-only: host gather + _rotate_neox_2x2 match forward_native without a
    Spyre device, so the core rotation formula is validated on dev laptops where the
    forward_oot tests skip. Stick-aligned inner dims (128->64, 256->128) exercise the
    pure-view rotation path."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    from spyre_inference.custom_ops.rotary_embedding import _rotate_neox_2x2

    torch.manual_seed(11)
    max_position, num_tokens, num_heads = 2048, 32, 4
    rope = get_rope(head_size, max_position, is_neox_style=True, dtype=torch.float16)

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long)
    query = torch.randn(num_tokens, num_heads * head_size, dtype=torch.float16)
    key = torch.randn(num_tokens, num_heads * head_size, dtype=torch.float16)

    rot = rope._get_rotation_cache().index_select(0, positions).to(torch.float16)
    assert rot.device.type == "cpu"
    actual_query = _rotate_neox_2x2(query, rot, head_size)
    actual_key = _rotate_neox_2x2(key, rot, head_size)

    expected_query, expected_key = RotaryEmbedding.forward_native(rope, positions, query, key)
    torch.testing.assert_close(actual_query.float(), expected_query.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(actual_key.float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("flatten", [True, False])
def test_split_free_rotation_matches_reference_cpu(default_vllm_config, flatten):
    """CPU-only: head_size=64 takes the split-free path; its cache layout, rotate_half
    matrix and _rotate_neox_split_free match forward_native without a Spyre device."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    from spyre_inference.custom_ops.rotary_embedding import _rotate_neox_split_free

    head_size = 64
    torch.manual_seed(11)
    max_position, num_tokens = 2048, 32
    rope = get_rope(head_size, max_position, is_neox_style=True, dtype=torch.float16)
    assert rope._rotate_half is not None

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long)
    query, key = _make_qk(num_tokens, 8, 2, head_size, flatten)

    cos_sin = rope._get_device_rotation_cache().index_select(0, positions)
    cos_sin = cos_sin.view(-1, 2, head_size).to(torch.float16)
    actual_query = _rotate_neox_split_free(query, cos_sin, rope._rotate_half, head_size)
    actual_key = _rotate_neox_split_free(key, cos_sin, rope._rotate_half, head_size)

    expected_query, expected_key = RotaryEmbedding.forward_native(rope, positions, query, key)
    torch.testing.assert_close(actual_query.float(), expected_query.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(actual_key.float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(4, 4), (8, 2)])
@pytest.mark.parametrize("flatten", [True, False])
@pytest.mark.unit_smoke(rows=["False-4-4-128"])
def test_rotary_forward_oot_on_spyre(
    default_vllm_config,
    head_size,
    num_q_heads,
    num_kv_heads,
    flatten,
):
    """forward_oot runs the 2x2 rotation on Spyre and matches forward_native across
    head_size (stick-aligned 128/256), GQA, and 2D/3D layouts."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    torch.manual_seed(42)
    max_position, num_tokens = 2048, 32

    rope = get_rope(
        head_size=head_size,
        max_position=max_position,
        is_neox_style=True,
        dtype=torch.float16,
    )

    rope.to("spyre")

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long).to("spyre")
    query, key = _make_qk(num_tokens, num_q_heads, num_kv_heads, head_size, flatten)

    actual_query, actual_key = rope.forward_oot(positions, query.to("spyre"), key.to("spyre"))

    expected_query, expected_key = RotaryEmbedding.forward_native(
        rope, positions.cpu(), query.cpu(), key.cpu()
    )

    assert actual_query.device.type == "spyre"
    # The CPU cache is the source; a device-resident copy is gathered on Spyre.
    assert rope._rotation_cache is not None and rope._rotation_cache.device.type == "cpu"
    assert (
        rope._device_rotation_cache is not None
        and rope._device_rotation_cache.device.type == "spyre"
    )
    torch.testing.assert_close(
        actual_query.cpu().float(), expected_query.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(actual_key.cpu().float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("flatten", [True, False])
@pytest.mark.unit_smoke(rows=["True-128"])
def test_llama3_rotary_forward_oot_on_spyre(default_vllm_config, head_size, flatten):
    """Llama3 (scaled) rotation runs on Spyre and matches forward_native across head_size
    and 2D/3D layouts, confirming the 2x2 cache inherits llama3 frequency scaling via the
    MRO."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.rotary_embedding.llama3_rope import Llama3RotaryEmbedding

    torch.manual_seed(42)
    max_position, num_tokens, num_heads = 2048, 32, 4
    rope = get_rope(
        head_size=head_size,
        max_position=max_position,
        is_neox_style=True,
        rope_parameters=LLAMA3_ROPE_PARAMS,
        dtype=torch.float16,
    )
    rope.to("spyre")

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long).to("spyre")
    query, key = _make_qk(num_tokens, num_heads, num_heads, head_size, flatten)

    actual_query, actual_key = rope.forward_oot(positions, query.to("spyre"), key.to("spyre"))
    expected_query, expected_key = Llama3RotaryEmbedding.forward_native(
        rope, positions.cpu(), query.cpu(), key.cpu()
    )

    torch.testing.assert_close(
        actual_query.cpu().float(), expected_query.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(actual_key.cpu().float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", HEAD_SIZES)
def test_rotary_forward_oot_key_none_on_spyre(default_vllm_config, head_size):
    """forward_oot(..., key=None) returns (rotated_query, None) on Spyre."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    torch.manual_seed(0)
    max_position, num_tokens, num_heads = 2048, 16, 4
    rope = get_rope(head_size, max_position, is_neox_style=True, dtype=torch.float16)
    rope.to("spyre")

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long).to("spyre")
    query = torch.randn(num_tokens, num_heads * head_size, dtype=torch.float16)

    actual_query, actual_key = rope.forward_oot(positions, query.to("spyre"), None)
    assert actual_key is None

    expected_query, _ = RotaryEmbedding.forward_native(rope, positions.cpu(), query.cpu(), None)
    torch.testing.assert_close(
        actual_query.cpu().float(), expected_query.float(), atol=1e-2, rtol=1e-2
    )


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", HEAD_SIZES)
def test_rotary_sel_cache_isolated_across_layers(default_vllm_config, head_size):
    """Two distinct rope modules (different rope_theta -> different rotations) each keep
    their own device rotation cache; each forward_oot gathers from its own cache and
    matches its own reference. A cache mixup would rotate with the wrong frequencies and
    fail the per-module assert_close."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    torch.manual_seed(1)
    max_position, num_tokens, nh = 2048, 32, 4
    rope_a = get_rope(head_size, max_position, is_neox_style=True, dtype=torch.float16)
    rope_b = get_rope(
        head_size,
        max_position,
        is_neox_style=True,
        rope_parameters={"rope_theta": 1000000.0},
        dtype=torch.float16,
    )
    rope_a.to("spyre")
    rope_b.to("spyre")

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long).to("spyre")
    qa = torch.randn(num_tokens, nh * head_size, dtype=torch.float16)
    qb = torch.randn(num_tokens, nh * head_size, dtype=torch.float16)

    aqa, _ = rope_a.forward_oot(positions, qa.to("spyre"))
    aqb, _ = rope_b.forward_oot(positions, qb.to("spyre"))

    eqa, _ = RotaryEmbedding.forward_native(rope_a, positions.cpu(), qa, None)
    eqb, _ = RotaryEmbedding.forward_native(rope_b, positions.cpu(), qb, None)
    torch.testing.assert_close(aqa.cpu().float(), eqa.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(aqb.cpu().float(), eqb.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", HEAD_SIZES)
def test_rope_device_cache_gather_returns_spyre_slice(default_vllm_config, head_size):
    """forward_oot's in-graph gather (index_select over the device-resident rotation
    cache) returns the per-token row on Spyre, viewable as [T, 2, 2, rotary_dim//2]."""
    from vllm.model_executor.layers.rotary_embedding import get_rope

    max_position, num_tokens = 2048, 32
    rope = get_rope(head_size, max_position, is_neox_style=True, dtype=torch.float16)
    rope.to("spyre")

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long).to("spyre")
    cache = rope._get_device_rotation_cache()
    rot = cache.index_select(0, positions.flatten())
    assert rot.device.type == "spyre"
    assert tuple(rot.shape) == (num_tokens, 2 * head_size)
    inner = rope.rotary_dim // 2
    assert tuple(rot.view(-1, 2, 2, inner).shape) == (num_tokens, 2, 2, inner)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size,partial_rotary_factor", PARTIAL_ROTARY)
@pytest.mark.parametrize("flatten", [True, False])
@pytest.mark.parametrize("scaling", [{}, YARN_ROPE_PARAMS], ids=["default", "yarn"])
def test_partial_rotation_matches_reference_cpu(
    default_vllm_config, head_size, partial_rotary_factor, flatten, scaling
):
    """CPU-only: a partial rotary's identity-padded cache and rotate_half matrix rotate
    the first rotary_dim dims as forward_native does and pass the rest through unchanged,
    with and without YaRN's rescaled frequencies."""
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    from spyre_inference.custom_ops.rotary_embedding import _rotate_neox_split_free

    torch.manual_seed(11)
    max_position, num_tokens = 2048, 32
    rope = _fresh_rope(
        head_size=head_size,
        max_position=max_position,
        is_neox_style=True,
        rope_parameters={**scaling, "partial_rotary_factor": partial_rotary_factor},
        dtype=torch.float16,
    )
    rotary_dim = rope.rotary_dim
    assert rotary_dim == int(head_size * partial_rotary_factor) and rope._rotate_half is not None

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long)
    query, key = _make_qk(num_tokens, 8, 2, head_size, flatten)

    cos_sin = rope._get_device_rotation_cache().index_select(0, positions)
    cos_sin = cos_sin.view(-1, 2, head_size).to(torch.float16)
    actual_query = _rotate_neox_split_free(query, cos_sin, rope._rotate_half, head_size)
    actual_key = _rotate_neox_split_free(key, cos_sin, rope._rotate_half, head_size)

    expected_query, expected_key = RotaryEmbedding.forward_native(rope, positions, query, key)
    torch.testing.assert_close(actual_query.float(), expected_query.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(actual_key.float(), expected_key.float(), atol=1e-2, rtol=1e-2)
    for actual, x in ((actual_query, query), (actual_key, key)):
        heads = (num_tokens, -1, head_size)
        assert torch.equal(actual.view(heads)[..., rotary_dim:], x.view(heads)[..., rotary_dim:])


@pytest.mark.rotary
@pytest.mark.parametrize("head_size,partial_rotary_factor", PARTIAL_ROTARY)
@pytest.mark.parametrize("flatten", [True, False])
def test_rotary_partial_forward_oot_on_spyre(
    default_vllm_config, head_size, partial_rotary_factor, flatten
):
    """Neox partial rotary runs split-free on Spyre and matches forward_native; the dims
    past rotary_dim pass through bit for bit."""
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    torch.manual_seed(42)
    max_position, num_tokens = 2048, 32
    rope = _fresh_rope(
        head_size=head_size,
        max_position=max_position,
        is_neox_style=True,
        rope_parameters={"partial_rotary_factor": partial_rotary_factor},
        dtype=torch.float16,
    )
    rope.to("spyre")
    assert rope._rotate_half is not None, "a partial rotary takes the split-free path"

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long)
    query, key = _make_qk(num_tokens, 8, 2, head_size, flatten)
    device_query, device_key = query.to("spyre"), key.to("spyre")
    actual_query, actual_key = rope.forward_oot(positions.to("spyre"), device_query, device_key)

    # Compared on the card: the copy there rounds fp16 to DLFloat16's 9 fraction bits, so
    # the host input and the device output differ by an ulp in about half the elements.
    rotary_dim, heads = rope.rotary_dim, (num_tokens, -1, head_size)
    for actual, x in ((actual_query, device_query), (actual_key, device_key)):
        passed = actual.view(heads)[..., rotary_dim:] - x.view(heads)[..., rotary_dim:]
        assert passed.abs().max().item() == 0

    expected_query, expected_key = RotaryEmbedding.forward_native(rope, positions, query, key)
    torch.testing.assert_close(
        actual_query.cpu().float(), expected_query.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(actual_key.cpu().float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
def test_partial_rotary_with_padded_head_raises(default_vllm_config):
    """fix_padded_rope's narrower original-frequency cache only lines up with a full
    rotary; a partial one pairs dims at its padded rotary_dim, so its rotation would be
    wrong. The platform refuses to pad such a model; the rope refuses too."""
    padded = _fresh_rope(
        head_size=128,
        max_position=2048,
        is_neox_style=True,
        rope_parameters={"partial_rotary_factor": 0.5},
        dtype=torch.float16,
    )
    original = _fresh_rope(
        head_size=96,
        max_position=2048,
        is_neox_style=True,
        rope_parameters={"partial_rotary_factor": 0.5},
        dtype=torch.float16,
    )
    # As fix_padded_rope injects it.
    padded.cos_sin_cache = original.cos_sin_cache.to(padded.cos_sin_cache.dtype)
    padded._rotation_cache = padded._device_rotation_cache = None

    with pytest.raises(NotImplementedError, match="partial rotary with a padded head_dim"):
        padded._get_device_rotation_cache()


@pytest.mark.rotary
def test_rotary_non_neox_config_raises(default_vllm_config):
    """gptj/interleaved (is_neox_style=False) rotary is rejected at construction: only
    neox rotary is implemented."""
    from vllm.model_executor.layers.rotary_embedding import get_rope

    with pytest.raises(NotImplementedError):
        get_rope(
            head_size=128,
            max_position=2048,
            is_neox_style=False,
            dtype=torch.float16,
        )


@pytest.mark.rotary
def test_mrope_oot_registration(default_vllm_config):
    """get_rope with an mrope_section resolves to SpyreMRotaryEmbedding."""
    from spyre_inference.custom_ops.rotary_embedding import SpyreMRotaryEmbedding

    rope = _mrope(*MROPE[0], max_position=2048)
    assert isinstance(rope, SpyreMRotaryEmbedding), type(rope).__name__


@pytest.mark.rotary
def test_mrope_without_sections_moves_and_rotates_text(default_vllm_config):
    """A config that names mrope_section but leaves it unset still builds an
    MRotaryEmbedding: it must move without axis masks and rotate 1-D positions."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    rope = get_rope(
        256,
        2048,
        is_neox_style=True,
        rope_parameters={"partial_rotary_factor": 0.25, "mrope_section": None},
        dtype=torch.float16,
    )
    assert not rope.mrope_section
    rope.to("cpu")
    positions = torch.randint(0, 2048, (8,))
    query, key = _make_qk(8, 4, 1, 256, flatten=True)
    actual_query, _ = rope.forward_oot(positions, query, key)
    expected_query, _ = MRotaryEmbedding.forward_native(rope, positions, query, key)
    torch.testing.assert_close(actual_query.float(), expected_query.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size,partial,mrope_section,interleaved", MROPE)
def test_mrope_rotation_matches_reference_cpu(
    default_vllm_config, head_size, partial, mrope_section, interleaved
):
    """CPU-only: forward_oot's per-axis gather and column masks match upstream's M-RoPE
    for distinct T/H/W positions, and 1-D positions match plain RoPE."""
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    torch.manual_seed(11)
    max_position, num_tokens = 2048, 32
    rope = _mrope(head_size, partial, mrope_section, interleaved, max_position)
    query, key = _make_qk(num_tokens, 8, 2, head_size, flatten=True)
    for positions in (
        torch.randint(0, max_position, (3, num_tokens)),
        torch.randint(0, max_position, (num_tokens,)),
    ):
        actual_query, actual_key = rope.forward_oot(positions, query, key)
        expected_query, expected_key = MRotaryEmbedding.forward_native(rope, positions, query, key)
        torch.testing.assert_close(
            actual_query.float(), expected_query.float(), atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(actual_key.float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size,partial,mrope_section,interleaved", MROPE)
@pytest.mark.parametrize("flatten", [True, False])
def test_mrope_forward_oot_on_spyre(
    default_vllm_config, head_size, partial, mrope_section, interleaved, flatten
):
    """M-RoPE with distinct T/H/W positions runs on Spyre and matches upstream's."""
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    torch.manual_seed(42)
    max_position, num_tokens = 2048, 32
    rope = _mrope(head_size, partial, mrope_section, interleaved, max_position)
    rope.to("spyre")

    positions = torch.randint(0, max_position, (3, num_tokens))
    query, key = _make_qk(num_tokens, 8, 2, head_size, flatten)
    actual_query, actual_key = rope.forward_oot(
        positions.to("spyre"), query.to("spyre"), key.to("spyre")
    )

    expected_query, expected_key = MRotaryEmbedding.forward_native(rope, positions, query, key)
    torch.testing.assert_close(
        actual_query.cpu().float(), expected_query.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(actual_key.cpu().float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("num_tokens", [4, 64, 100])
def test_mrope_compiled_on_spyre(default_vllm_config, num_tokens):
    """Compiled, as a block graph runs it, with positions uploaded as the model wrapper
    uploads them. 4 tokens: a gather by the flattened positions would not lower. 64: rows
    outermost. 100: not whole sticks, so the positions keep the default layout."""
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    from spyre_inference.v1.worker.spyre.model_wrapper import mrope_positions_to_spyre

    torch.manual_seed(42)
    max_position = 2048
    rope = _mrope(*MROPE[0], max_position=max_position)
    rope.to("spyre")

    positions = torch.randint(0, max_position, (3, num_tokens))
    query, key = _make_qk(num_tokens, 8, 2, MROPE[0][0], flatten=True)
    actual_query, actual_key = torch.compile(rope.forward_oot, dynamic=False)(
        mrope_positions_to_spyre(positions, torch.device("spyre")),
        query.to("spyre"),
        key.to("spyre"),
    )

    expected_query, expected_key = MRotaryEmbedding.forward_native(rope, positions, query, key)
    torch.testing.assert_close(
        actual_query.cpu().float(), expected_query.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(actual_key.cpu().float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
def test_yarn_rotary_oot_registration(default_vllm_config):
    """Verify get_rope(rope_type='yarn') resolves to SpyreYaRNScalingRotaryEmbedding."""
    from vllm.model_executor.layers.rotary_embedding import get_rope

    from spyre_inference.custom_ops.rotary_embedding import SpyreYaRNScalingRotaryEmbedding

    rope = get_rope(
        head_size=128,
        max_position=8192,
        is_neox_style=True,
        rope_parameters=YARN_ROPE_PARAMS,
        dtype=torch.float16,
    )

    assert isinstance(rope, SpyreYaRNScalingRotaryEmbedding), (
        f"Expected SpyreYaRNScalingRotaryEmbedding, got {type(rope).__name__}"
    )


@pytest.mark.rotary
@pytest.mark.parametrize(
    "yarn_params",
    [
        YARN_ROPE_PARAMS,
        {
            "rope_type": "yarn",
            "factor": 2.0,
            "original_max_position_embeddings": 2048,
        },
        {
            "rope_type": "yarn",
            "factor": 8.0,
            "original_max_position_embeddings": 4096,
            "attn_factor": 2.0,
            "beta_fast": 64,
            "beta_slow": 2,
        },
    ],
    ids=["factor4_defaults", "factor2_defaults", "factor8_custom_params"],
)
@pytest.mark.parametrize("head_size", ALIGNED_HEAD_SIZES)
def test_yarn_rotation_math_matches_reference_cpu(default_vllm_config, yarn_params, head_size):
    """CPU-only: host gather + _rotate_neox_2x2 match forward_native for YaRN,
    validating that the scaled cos/sin cache produced by YaRN is correctly transformed
    into the 2x2 rotation matrix format across different scaling factors and parameters."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
        YaRNScalingRotaryEmbedding,
    )

    from spyre_inference.custom_ops.rotary_embedding import _rotate_neox_2x2

    torch.manual_seed(77)
    max_position = int(yarn_params["original_max_position_embeddings"] * yarn_params["factor"])
    num_tokens, num_heads = 32, 4
    rope = get_rope(
        head_size,
        max_position,
        is_neox_style=True,
        rope_parameters=yarn_params,
        dtype=torch.float16,
    )

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long)
    query = torch.randn(num_tokens, num_heads * head_size, dtype=torch.float16)
    key = torch.randn(num_tokens, num_heads * head_size, dtype=torch.float16)

    rot = rope._get_rotation_cache().index_select(0, positions).to(torch.float16)
    assert rot.device.type == "cpu"
    actual_query = _rotate_neox_2x2(query, rot, head_size)
    actual_key = _rotate_neox_2x2(key, rot, head_size)

    expected_query, expected_key = YaRNScalingRotaryEmbedding.forward_native(
        rope, positions, query, key
    )
    torch.testing.assert_close(actual_query.float(), expected_query.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(actual_key.float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("flatten", [True, False])
def test_yarn_rotary_forward_oot_on_spyre(default_vllm_config, head_size, flatten):
    """YaRN rotation runs on Spyre and matches forward_native across head_size
    and 2D/3D layouts, confirming the 2x2 cache inherits YaRN frequency scaling
    (interpolation + extrapolation blending + mscale) via the MRO."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
        YaRNScalingRotaryEmbedding,
    )

    torch.manual_seed(42)
    max_position, num_tokens, num_heads = 8192, 32, 4
    rope = get_rope(
        head_size=head_size,
        max_position=max_position,
        is_neox_style=True,
        rope_parameters=YARN_ROPE_PARAMS,
        dtype=torch.float16,
    )
    rope.to("spyre")

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long).to("spyre")
    query, key = _make_qk(num_tokens, num_heads, num_heads, head_size, flatten)

    actual_query, actual_key = rope.forward_oot(positions, query.to("spyre"), key.to("spyre"))
    expected_query, expected_key = YaRNScalingRotaryEmbedding.forward_native(
        rope, positions.cpu(), query.cpu(), key.cpu()
    )

    torch.testing.assert_close(
        actual_query.cpu().float(), expected_query.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(actual_key.cpu().float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", GEMMA4_HEAD_SIZES)
def test_gemma4_rotary_oot_registration(default_vllm_config, head_size):
    """Verify get_rope(rope_type='proportional') resolves to SpyreGemma4RotaryEmbedding
    and sets rotary_dim==head_size (satisfying the mixin's guard, not raising)."""
    from vllm.model_executor.layers.rotary_embedding import get_rope

    from spyre_inference.custom_ops.rotary_embedding import SpyreGemma4RotaryEmbedding

    rope = get_rope(
        head_size=head_size,
        max_position=8192,
        is_neox_style=True,
        rope_parameters=GEMMA4_ROPE_PARAMS,
        dtype=torch.float16,
    )

    assert isinstance(rope, SpyreGemma4RotaryEmbedding), (
        f"Expected SpyreGemma4RotaryEmbedding, got {type(rope).__name__}"
    )
    assert rope.rotary_dim == rope.head_size == head_size
    # Proportional: only rope_angles pairs are rotated; the rest are identity-padded.
    assert rope.rope_angles == int(head_size * 0.25) // 2
    assert rope.nope_angles == head_size // 2 - rope.rope_angles


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", GEMMA4_HEAD_SIZES)
def test_gemma4_rotation_math_matches_reference_cpu(default_vllm_config, head_size):
    """CPU-only: host gather + _rotate_neox_2x2 match forward_native for the
    proportional (partial-rotary, identity-padded) config, so the 2x2 cache carries the
    non-rotated identity frequencies. Runs where the forward_oot test skips."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    from spyre_inference.custom_ops.rotary_embedding import _rotate_neox_2x2

    torch.manual_seed(31)
    max_position, num_tokens, num_heads = 2048, 32, 4
    rope = get_rope(
        head_size,
        max_position,
        is_neox_style=True,
        rope_parameters=GEMMA4_ROPE_PARAMS,
        dtype=torch.float16,
    )

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long)
    query = torch.randn(num_tokens, num_heads * head_size, dtype=torch.float16)
    key = torch.randn(num_tokens, num_heads * head_size, dtype=torch.float16)

    rot = rope._get_rotation_cache().index_select(0, positions).to(torch.float16)
    assert rot.device.type == "cpu"
    actual_query = _rotate_neox_2x2(query, rot, head_size)
    actual_key = _rotate_neox_2x2(key, rot, head_size)

    expected_query, expected_key = RotaryEmbedding.forward_native(rope, positions, query, key)
    torch.testing.assert_close(actual_query.float(), expected_query.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(actual_key.float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", GEMMA4_HEAD_SIZES)
@pytest.mark.parametrize("flatten", [True, False])
@pytest.mark.unit_smoke(rows=["False-256"])
def test_gemma4_rotary_forward_oot_on_spyre(default_vllm_config, head_size, flatten):
    """Proportional RoPE runs on Spyre and matches forward_native across head_size and
    2D/3D layouts, inheriting the partial-rotary identity padding via the MRO (the real
    Gemma-4-31B full-attn RoPE path)."""
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    torch.manual_seed(42)
    max_position, num_tokens, num_heads = 8192, 32, 4
    rope = get_rope(
        head_size=head_size,
        max_position=max_position,
        is_neox_style=True,
        rope_parameters=GEMMA4_ROPE_PARAMS,
        dtype=torch.float16,
    )

    rope.to("spyre")

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long).to("spyre")
    query, key = _make_qk(num_tokens, num_heads, num_heads, head_size, flatten)

    actual_query, actual_key = rope.forward_oot(positions, query.to("spyre"), key.to("spyre"))
    expected_query, expected_key = RotaryEmbedding.forward_native(
        rope, positions.cpu(), query.cpu(), key.cpu()
    )

    torch.testing.assert_close(
        actual_query.cpu().float(), expected_query.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(actual_key.cpu().float(), expected_key.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", HEAD_SIZES)
def test_yarn_cos_sin_cache_has_mscale(default_vllm_config, head_size):
    """YaRN's cos_sin_cache incorporates the mscale factor, producing magnitudes
    distinct from base RoPE. This ensures the scaling is not silently lost."""
    from vllm.model_executor.layers.rotary_embedding import get_rope

    max_position = 8192
    rope_yarn = get_rope(
        head_size,
        max_position,
        is_neox_style=True,
        rope_parameters=YARN_ROPE_PARAMS,
        dtype=torch.float16,
    )
    rope_base = get_rope(
        head_size,
        max_position,
        is_neox_style=True,
        dtype=torch.float16,
    )

    assert not torch.allclose(
        rope_yarn.cos_sin_cache[:2048], rope_base.cos_sin_cache[:2048], atol=1e-4
    ), "YaRN cos_sin_cache should differ from base RoPE due to mscale and freq blending"


def _fresh_rope(**kwargs):
    """get_rope memoizes instances globally; these tests need an unprimed one."""
    from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT, get_rope

    _ROPE_DICT.clear()
    return get_rope(**kwargs)


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", HEAD_SIZES)
def test_device_rotation_cache_is_2d_row_gathered(default_vllm_config, head_size):
    """The device cache is flattened to 2D so it can be stickified rows-outermost."""
    max_position = 2048
    rope = _fresh_rope(
        head_size=head_size,
        max_position=max_position,
        is_neox_style=True,
        dtype=torch.float16,
    )
    rope.to("spyre")

    assert rope._rotation_cache.shape == (max_position, 2, 2, head_size // 2)
    assert rope._device_rotation_cache.shape == (max_position, 2 * head_size)
    assert rope._device_rotation_cache.device.type == "spyre"


@pytest.mark.rotary
def test_rotary_matches_native_at_high_positions(default_vllm_config):
    """Positions far above a served context still rotate correctly: the whole cache
    stays addressable, so no bound on max_model_len is implied."""
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    torch.manual_seed(11)
    max_position, num_tokens, num_heads, head_size = 131072, 16, 4, 128
    rope = _fresh_rope(
        head_size=head_size,
        max_position=max_position,
        is_neox_style=True,
        dtype=torch.float16,
    )
    rope.to("spyre")

    positions = torch.randint(max_position - 1024, max_position, (num_tokens,), dtype=torch.long)
    query, key = _make_qk(num_tokens, num_heads, num_heads, head_size, True)

    actual_query, actual_key = rope.forward_oot(
        positions.to("spyre"), query.to("spyre"), key.to("spyre")
    )
    expected_query, expected_key = RotaryEmbedding.forward_native(
        rope, positions, query.clone(), key.clone()
    )

    torch.testing.assert_close(
        actual_query.cpu().float(), expected_query.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(actual_key.cpu().float(), expected_key.float(), atol=1e-2, rtol=1e-2)


# gpt-oss: get_rope(head_dim=64, dtype=torch.float32) with this YaRN config.
GPT_OSS_ROPE_PARAMS = {
    "rope_type": "yarn",
    "rope_theta": 150000,
    "factor": 32.0,
    "original_max_position_embeddings": 4096,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "truncate": False,
}


@pytest.mark.rotary
@pytest.mark.parametrize(
    "head_size,partial_rotary_factor",
    [(64, 1.0), (128, 1.0), (128, 0.5)],
    ids=["split_free", "2x2", "partial"],
)
def test_fp32_requested_cache_follows_model_dtype(
    default_vllm_config, head_size, partial_rotary_factor
):
    """A rope built with dtype=torch.float32 keeps its cache and rotate_half matrix in the
    model dtype, so the baked rotation cannot promote fp16 q/k to fp32 in the graph.
    64 and a partial rotary take the split-free path, a full 128 the 2x2 path."""
    rope = _fresh_rope(
        head_size=head_size,
        max_position=4096,
        is_neox_style=True,
        rope_parameters={**GPT_OSS_ROPE_PARAMS, "partial_rotary_factor": partial_rotary_factor},
        dtype=torch.float32,
    )

    assert rope.cos_sin_cache.dtype == torch.float16
    assert (rope._rotate_half is not None) == (head_size == 64 or partial_rotary_factor < 1)
    if rope._rotate_half is not None:
        assert rope._rotate_half.dtype == torch.float16
    assert rope._get_device_rotation_cache().dtype == torch.float16


@pytest.mark.rotary
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("flatten", [True, False])
def test_fp32_requested_rope_forward_oot_on_spyre(default_vllm_config, head_size, flatten):
    """gpt-oss's rope (YaRN, cache requested in fp32) rotates fp16 q/k on Spyre, returns
    fp16, and matches forward_native on the split-free (64) and 2x2 (128) paths."""
    from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import (
        YaRNScalingRotaryEmbedding,
    )

    torch.manual_seed(42)
    max_position, num_tokens = 4096, 32
    rope = _fresh_rope(
        head_size=head_size,
        max_position=max_position,
        is_neox_style=True,
        rope_parameters=GPT_OSS_ROPE_PARAMS,
        dtype=torch.float32,
    )
    rope.to("spyre")

    positions = torch.randint(0, max_position, (num_tokens,), dtype=torch.long)
    query, key = _make_qk(num_tokens, 8, 1, head_size, flatten)

    actual_query, actual_key = rope.forward_oot(
        positions.to("spyre"), query.to("spyre"), key.to("spyre")
    )
    expected_query, expected_key = YaRNScalingRotaryEmbedding.forward_native(
        rope, positions, query.clone(), key.clone()
    )

    assert actual_query.dtype == torch.float16 and actual_key.dtype == torch.float16
    torch.testing.assert_close(
        actual_query.cpu().float(), expected_query.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(actual_key.cpu().float(), expected_key.float(), atol=1e-2, rtol=1e-2)
