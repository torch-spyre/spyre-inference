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

"""Encoder attention: block slots on the decoder's batched decode kernel. The CPU tests drive
the traced forward with the kernels uncompiled and ``for_each_tile`` as a Python loop; the
device test compiles them."""

from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from spyre_testing_plugin.attn_helpers import use_python_for_each_tile
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.v1.attention.backend import AttentionType, CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec, EncoderOnlyAttentionSpec

from spyre_inference.v1.attention.backends import spyre_attn
from spyre_inference.v1.attention.backends import spyre_encoder_attn as encoder_attn
from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionMetadataBuilder
from spyre_inference.v1.attention.backends.spyre_encoder_attn import (
    SpyreEncoderAttentionImpl,
    encoder_body_shapes,
    encoder_slot_tables,
    forced_encoder_lens,
    inline_warmup_kinds,
    install_encoder,
    plan_encoder_step,
)
from spyre_inference.v1.worker.spyre_shape_bucketer import EncoderRows

pytestmark = [pytest.mark.attention, pytest.mark.encoder_attention]


def _build_metadata(
    num_query_heads: int,
    num_kv_heads: int,
    head_size: int,
    block_size: int,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    spec_cls: type[AttentionSpec] = EncoderOnlyAttentionSpec,
    causal: bool = False,
):
    """Use the real SpyreAttentionMetadataBuilder to construct metadata."""
    from vllm.config import get_current_vllm_config

    # Reuse the VllmConfig set up by the `default_vllm_config` fixture and
    # stub the head-count methods the builder reads.
    vllm_config = get_current_vllm_config()
    vllm_config.model_config.get_num_attention_heads = Mock(return_value=num_query_heads)
    vllm_config.model_config.get_num_kv_heads = Mock(return_value=num_kv_heads)
    # The builder asserts these agree, and derives its padding buckets from the
    # cache_config one, so a test block_size has to be set in both places.
    vllm_config.cache_config.block_size = block_size

    # Defaults to the spec upstream hands an ENCODER_ONLY group, not a plain
    # AttentionSpec: build() branches on it to skip the KV-cache fields, so a plain
    # one would exercise a path production never takes.
    kv_cache_spec = spec_cls(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.float16,
    )

    builder = SpyreAttentionMetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["layers.0.self_attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )

    max_query_len = int((query_start_loc[1:] - query_start_loc[:-1]).max().item())
    max_seq_len = int(seq_lens.max().item())
    num_actual_tokens = int(query_start_loc[-1].item())

    common_metadata = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        num_reqs=len(seq_lens),
        num_actual_tokens=num_actual_tokens,
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
        block_table_tensor=block_table,
        slot_mapping=slot_mapping,
        causal=causal,
    )

    return builder.build(
        common_prefix_len=0,
        common_attn_metadata=common_metadata,
    )


def _uncompiled(monkeypatch) -> None:
    """The compiled kernels as the functions they trace, so CPU tests need no compiler."""
    use_python_for_each_tile(monkeypatch)
    monkeypatch.setattr(encoder_attn, "_batched_decode_compiled", spyre_attn.batched_decode)
    # Eager CPU index_copy_ takes an int64 index; the device kernel takes the int32 one.
    monkeypatch.setattr(
        encoder_attn,
        "_scatter_rows_compiled",
        lambda dst, rows, src: spyre_attn._scatter_rows_kernel(dst, rows.long(), src),
    )
    monkeypatch.setattr(
        encoder_attn, "_to_tiles_and_pages_compiled", encoder_attn._to_tiles_and_pages
    )
    monkeypatch.setattr(encoder_attn, "_from_tiles_compiled", encoder_attn._from_tiles)
    monkeypatch.setattr(encoder_attn, "_inline_attention_compiled", encoder_attn._inline_attention)


def _run_forward(query_lens, *, rows, heads, kv_heads, max_model_len, causal=False, device="cpu"):
    """The encoder forward over one laid-out body; returns its output and its inputs."""
    head_size, dtype = 64, torch.float16
    device = torch.device(device)
    impl = SpyreEncoderAttentionImpl(
        num_heads=heads, head_size=head_size, scale=head_size**-0.5, num_kv_heads=kv_heads
    )
    impl._shapes = {rows: encoder_body_shapes(max_model_len, rows)}
    impl.staging_buffers(device)
    starts = torch.tensor([0, *torch.tensor(query_lens).cumsum(0).tolist()], dtype=torch.int32)
    md = _build_metadata(
        num_query_heads=heads,
        num_kv_heads=kv_heads,
        head_size=head_size,
        block_size=64,
        seq_lens=torch.tensor(query_lens, dtype=torch.int32),
        query_start_loc=starts,
        block_table=torch.zeros(len(query_lens), 1, dtype=torch.int32),
        slot_mapping=torch.zeros(sum(query_lens), dtype=torch.int64),
        causal=causal,
    )
    md.apply_causal_mask = causal
    plan = plan_encoder_step([md], shapes=impl._shapes[rows], device=device, dtype=dtype)
    assert plan is not None and md.encoder_plan is plan
    generator = torch.Generator().manual_seed(0)
    q = torch.randn(rows, heads * head_size, generator=generator).to(dtype)
    k, v = (torch.randn(rows, kv_heads * head_size, generator=generator).to(dtype) for _ in "kv")
    layer = SimpleNamespace(
        num_heads=heads, num_kv_heads=kv_heads, head_size=head_size, layer_name="l0", impl=impl
    )

    def op(query, key, value, out, name):
        impl.forward(None, query, key, value, None, md, out)

    with patch.object(torch.ops.vllm, "unified_attention_with_output", op, create=True):
        out = MethodType(encoder_attn._spyre_encoder_attention_forward, layer)(
            *(t.to(device) for t in (q, k, v))
        )
    return out.cpu(), (q, k, v), plan


def _reference(q, k, v, start, n, heads, kv_heads, causal):
    qs = q[start : start + n].float().view(n, heads, 64).transpose(0, 1)
    ks, vs = (t[start : start + n].float().view(n, kv_heads, 64).transpose(0, 1) for t in (k, v))
    out = F.scaled_dot_product_attention(qs, ks, vs, is_causal=causal, enable_gqa=heads != kv_heads)
    return out.transpose(0, 1)


@torch.inference_mode()
@pytest.mark.parametrize(
    "query_lens, rows, heads, kv_heads, max_model_len, causal",
    [
        ([300, 120, 45], 1024, 4, 4, 512, False),
        ([500, 64, 1, 129], 1024, 4, 4, 512, False),
        ([64] * 16, 1024, 4, 4, 512, False),
        ([40, 64, 7, 1], 1024, 4, 4, 512, False),
        ([40, 64, 7], 1024, 4, 4, 512, True),
        ([50, 64], 1024, 8, 2, 512, False),
        ([77, 77, 50, 128], 1024, 4, 4, 512, True),
        ([300, 45], 1024, 8, 2, 512, False),
        ([77, 50], 1024, 8, 2, 512, True),
        ([300, 120] + [64] * 30, 4096, 4, 4, 512, False),
        ([1500, 300, 64], 2048, 4, 4, 2048, False),
        ([2048], 2048, 4, 4, 2048, False),
        ([700, 900, 64], 2048, 8, 2, 2048, False),
        ([700, 100], 2048, 4, 4, 2048, True),
        ([3000, 100], 4096, 8, 2, 4096, False),
        ([300, 120, 45], 2048, 4, 4, 2048, False),
        ([40, 64, 7], 2048, 8, 2, 2048, True),
    ],
    ids=[
        "mixed",
        "page-boundaries",
        "full-body",
        "one-tile",
        "one-tile-causal",
        "one-tile-gqa",
        "causal",
        "gqa",
        "gqa-causal",
        "wide-body-groups",
        "long-with-short",
        "long-fills-body",
        "two-long-gqa",
        "causal-long",
        "long-gqa-wide-body",
        "short-long-context",
        "one-tile-long-context-gqa-causal",
    ],
)
def test_encoder_forward_matches_per_sequence_attention(
    default_vllm_config, monkeypatch, query_lens, rows, heads, kv_heads, max_model_len, causal
) -> None:
    """Each request gets its own attention, bidirectional or causal, whatever kernel serves it,
    and every pad row stays finite, since the next layer's linears and LayerNorm read them."""
    _uncompiled(monkeypatch)
    out, (q, k, v), plan = _run_forward(
        query_lens,
        rows=rows,
        heads=heads,
        kv_heads=kv_heads,
        max_model_len=max_model_len,
        causal=causal,
    )
    assert out.shape == (rows, heads * 64)
    assert torch.isfinite(out).all()
    for start, n in zip(plan.layout.starts, query_lens):
        want = _reference(q, k, v, start, n, heads, kv_heads, causal)
        got = out[start : start + n].float().view(n, heads, 64)
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


def test_block_slot_tables_walk_each_request_once_per_tile() -> None:
    """A tile reads its own request's pages in order, one per chunk, and the chunk count is
    the longest request's page count; a tile no request owns stays finite on page 0."""
    layout = EncoderRows.tiles([130, 64], 512)
    (call,) = encoder_slot_tables(layout, 2, 1, False, torch.float16)
    tiles, ids, mask = call.tiles, call.ids, call.mask

    assert (
        not call.shared
        and tiles == list(range(8))
        and ids.shape == (3, 8)
        and mask.shape == (3, 8, 2, 1, 64)
    )
    assert ids[:, :3].tolist() == [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
    assert ids[:, 3].tolist() == [3, 0, 0]
    # The 130-token request's last page holds two real keys.
    assert (mask[2, 0, :, 0, :2] == 0).all() and torch.isinf(mask[2, 0, :, 0, 2:]).all()
    assert torch.isinf(mask[1:, 3]).all(), "the one-page request walks one chunk"
    assert (mask[0, 4:] == torch.finfo(torch.float16).min).all(), "pad tiles stay finite"


def test_a_long_request_gets_shared_page_calls_of_its_own() -> None:
    """Past eight pages a request's tiles run in calls of their own, 32 tiles each, that read
    the same two pages per chunk; the short requests share a call that walks only their pages,
    and filler entries stay finite."""
    layout = EncoderRows.tiles([2500, 100], 4096)
    calls = encoder_slot_tables(layout, 2, 1, False, torch.float16)

    assert [c.shared for c in calls] == [True, True, False]
    first, second, short = calls
    assert first.tiles == list(range(32)) and second.tiles[:8] == list(range(32, 40))
    assert first.ids.shape == (20, 2) and first.ids[0].tolist() == [0, 1]
    assert first.ids[19].tolist() == [38, 39]
    assert first.mask.shape == (20, 32, 2, 1, 128)
    # 2500 tokens leave 4 real keys on page 39, the second page of chunk 19.
    assert (first.mask[19, 0, :, 0, 64:68] == 0).all()
    assert torch.isinf(first.mask[19, 0, :, 0, 68:]).all()
    assert (second.mask[0, 8:] == torch.finfo(torch.float16).min).all(), "fillers stay finite"
    assert short.ids.shape == (2, 32) and short.tiles[:2] == [40, 41]
    assert short.ids[:, :2].tolist() == [[40, 40], [41, 41]]


@pytest.mark.parametrize(
    "max_model_len, rows, want",
    [
        (512, 2048, [512] * 4),
        (300, 2048, [320] * 6 + [128]),
        (2048, 2048, [512, 1536]),
        (8192, 4096, [512, 3584]),
        (1024, 1024, [64, 960]),
        (64, 64, [64]),
    ],
)
def test_warmup_lens_fill_the_body_at_the_most_work(max_model_len, rows, want) -> None:
    """Short requests at their most chunks, and a long request where one fits, so both kinds of
    call compile."""
    lens = forced_encoder_lens(max_model_len, rows)
    assert lens == want
    assert EncoderRows.tiles(lens, rows).is_packed()


@pytest.mark.parametrize(
    "max_model_len, rows, kinds",
    [
        (512, 2048, ("one_tile",)),
        (2048, 2048, ("short", "one_tile")),
        (8192, 2048, ("short", "one_tile")),
        (8192, 4096, ()),
    ],
)
def test_warmup_reaches_every_block_graph_of_an_inline_body(max_model_len, rows, kinds) -> None:
    """A body of one call's tiles runs short steps inline, so warmup compiles them too: short
    requests only, where the most work holds a long one, and a request per tile. A wider body
    always takes the opaque op."""
    shapes = encoder_body_shapes(max_model_len, rows)
    assert inline_warmup_kinds(shapes) == kinds
    if "short" in kinds:
        assert all(n <= 512 for n in forced_encoder_lens(max_model_len, rows, kind="short"))


def test_a_sub_stick_head_is_refused(default_vllm_config) -> None:
    """The platform pads pooling models' heads to 64; anything that slips past fails loudly."""
    impl = SpyreEncoderAttentionImpl(num_heads=4, head_size=32, scale=0.18, num_kv_heads=4)
    layer = SimpleNamespace(
        attn_type=AttentionType.ENCODER_ONLY,
        impl=impl,
        head_size=32,
        head_size_v=32,
        num_heads=4,
        num_kv_heads=4,
        layer_name="layers.0.attn",
    )
    with pytest.raises(NotImplementedError, match="not a whole stick"):
        install_encoder([layer])


@torch.inference_mode()
@pytest.mark.parametrize(
    "query_lens, rows, max_model_len",
    [
        ([300, 120, 45], 2048, 512),
        ([40, 64, 10, 33, 1], 2048, 512),
        ([64] * 32, 2048, 512),
        ([1500, 300, 64], 2048, 2048),
        ([900, 700, 300], 2048, 2048),
        ([3000, 100], 4096, 4096),
        ([300, 120, 45], 2048, 2048),
        ([40, 64, 10, 33, 1], 2048, 8192),
    ],
    ids=[
        "short",
        "one-tile",
        "one-tile-full",
        "long-with-short",
        "two-long",
        "long-wide-body",
        "short-long-context",
        "one-tile-long-context",
    ],
)
def test_encoder_forward_on_device(default_vllm_config, query_lens, rows, max_model_len) -> None:
    """The compiled kernels on the card, against per-sequence attention."""
    if not spyre_available():
        pytest.skip("Spyre device not available")
    torch.zeros(64).to("spyre")
    out, (q, k, v), plan = _run_forward(
        query_lens, rows=rows, heads=16, kv_heads=16, max_model_len=max_model_len, device="spyre"
    )
    assert torch.isfinite(out).all()
    for start, n in zip(plan.layout.starts, query_lens):
        want = _reference(q, k, v, start, n, 16, 16, False)
        got = out[start : start + n].float().view(n, 16, 64)
        torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)


def test_attention_sinks_are_rejected(default_vllm_config):
    """openai_privacy_filter passes sinks to an encoder-only layer, and nothing upstream
    screens it out on Spyre. These kernels never read sinks, so without the raise it would
    silently run plain attention."""
    with pytest.raises(NotImplementedError, match="does not support attention sinks"):
        SpyreEncoderAttentionImpl(
            num_heads=8,
            head_size=64,
            scale=0.125,
            num_kv_heads=8,
            sinks=torch.zeros(8, dtype=torch.float16),
        )


def _profile_metadata(spec_cls, *, max_model_len: int, prompt_len: int, num_seqs: int):
    """Metadata for warmup's profiling batch: every sequence at the full body size.

    Upstream ``_dummy_run`` sets ``seq_lens = num_tokens`` for every request
    regardless of how it split the token budget, so this is what the builder sees
    when the pooling warmup loop runs its largest body bucket.
    """
    from vllm.config import get_current_vllm_config

    get_current_vllm_config().model_config.max_model_len = max_model_len
    return _build_metadata(
        num_query_heads=4,
        num_kv_heads=4,
        head_size=64,
        block_size=128,
        seq_lens=torch.full((num_seqs,), prompt_len, dtype=torch.int32),
        query_start_loc=torch.arange(0, (num_seqs + 1) * prompt_len, prompt_len).to(torch.int32),
        block_table=torch.zeros((num_seqs, 8), dtype=torch.int32),
        slot_mapping=torch.zeros(num_seqs * prompt_len, dtype=torch.int64),
        spec_cls=spec_cls,
    )


def test_encoder_build_skips_kv_cache_fields(default_vllm_config) -> None:
    meta = _profile_metadata(EncoderOnlyAttentionSpec, max_model_len=512, prompt_len=64, num_seqs=2)
    assert meta.padded_num_blocks is None
    assert not meta.attention_mask_stacks
    assert meta.page_index_tables_cpu is None
    assert meta.active_block_indices is None
    # Everything SpyreEncoderAttentionImpl.forward actually reads.
    assert meta.num_seqs == 2
    assert meta.num_actual_tokens == 128
    assert meta.seq_lens.tolist() == [64, 64]
    assert meta.query_start_loc.tolist() == [0, 64, 128]


def test_encoder_build_survives_a_body_bucket_past_max_model_len(default_vllm_config) -> None:
    """A pooling model whose max_model_len is under the top body bucket still builds.

    The two ladders are keyed on different quantities: the num_blocks buckets come
    from max_model_len, while the body buckets a pooling model warms come from
    max_num_batched_tokens. all-MiniLM-L6-v2 and all-roberta-large-v1 derive
    max_model_len=256 and get a 512-token top body bucket, so warmup profiled 4
    blocks against a 2-block ladder and the engine died at init.
    """
    meta = _profile_metadata(
        EncoderOnlyAttentionSpec, max_model_len=256, prompt_len=512, num_seqs=1
    )
    assert meta.padded_num_blocks is None

    # Same input on the paged builder still raises: the guard is what makes the
    # encoder case work, not a widened ladder.
    with pytest.raises(AssertionError, match="exceeds the largest recorded bucket"):
        _profile_metadata(AttentionSpec, max_model_len=256, prompt_len=512, num_seqs=1)
