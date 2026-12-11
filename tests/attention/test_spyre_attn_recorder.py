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

"""Tests for the attention graph recorder.

These check that recording compiles a graph for every variant the bucketer
enumerates, and that a subsequent dispatch compiles nothing more. The count comes
from Dynamo's own ``unique_graphs`` counter, since Dynamo is what decides whether a
dispatch reuses a graph. The tests that record run on Spyre pages, so the guards
are the ones serving trips. Tests that only check what gets recorded stub out
``forward`` and compile nothing.
"""

import logging
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from spyre_testing_plugin.attn_helpers import (
    use_per_bucket_decode,
    use_python_for_each_tile,
    use_static_pages,
)
from spyre_testing_plugin.pytest_plugin import spyre_available
from torch._dynamo.utils import counters
from vllm.config import get_current_vllm_config
from vllm.logger import _print_warning_once
from vllm.v1.kv_cache_interface import AttentionSpec, FullAttentionSpec

from spyre_inference import envs
from spyre_inference.v1.attention.backends.spyre_attn import (
    SpyreAttentionBackend,
    SpyreAttentionImpl,
    SpyreAttentionMetadataBuilder,
    _build_query_row_tables,
    _mirror_mask_stack,
    batched_decode,
)
from spyre_inference.v1.attention.ops.page_attn_prefill import (
    page_attn_prefill_kernel,
)
from spyre_inference.v1.attention.spyre_attn_bucketer import (
    SpyreAttnBucket,
    SpyreAttnBucketer,
)
from spyre_inference.v1.attention.warmup import record_attention_graphs

pytestmark = pytest.mark.attention

NUM_HEADS = 4
NUM_KV_HEADS = 2
HEAD_SIZE = 64
BLOCK_SIZE = 64
NUM_PAGES = 8
# Touches 5 of NUM_PAGES pages for decode and 6 for a 64-token query.
WINDOW = 4 * BLOCK_SIZE


def compiles() -> int:
    """Graphs Dynamo has compiled so far, process-wide."""
    return counters["stats"]["unique_graphs"]


@pytest.fixture()
def impl(default_vllm_config, monkeypatch):
    # These tests check the num_blocks bucket, which a page range would replace.
    use_static_pages(monkeypatch)
    # Dynamo caches on the kernel's code object, shared by every impl in the
    # process, so an earlier test's graphs would hide a recorder that compiled none.
    torch._dynamo.reset()
    # __init__ reads the block size, which the decode kernel's page reshape bakes in.
    get_current_vllm_config().cache_config.block_size = BLOCK_SIZE
    return SpyreAttentionImpl(
        num_heads=NUM_HEADS,
        head_size=HEAD_SIZE,
        scale=1.0 / (HEAD_SIZE**0.5),
        num_kv_heads=NUM_KV_HEADS,
        sliding_window=None,
    )


SPEC = AttentionSpec(
    block_size=BLOCK_SIZE, num_kv_heads=NUM_KV_HEADS, head_size=HEAD_SIZE, dtype=torch.float16
)


@pytest.fixture()
def spyre_device():
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


@pytest.fixture()
def stub_forward(impl, monkeypatch):
    """Record without tracing: what gets recorded comes from build()'s metadata alone."""
    monkeypatch.setattr(impl, "forward", MagicMock())


@pytest.fixture()
def kv_cache(spyre_device):
    return SpyreAttentionImpl.allocate_pages(NUM_PAGES, SPEC, spyre_device)


def _make_builder(kv_cache_spec, backend=SpyreAttentionBackend) -> SpyreAttentionMetadataBuilder:
    vllm_config = get_current_vllm_config()
    vllm_config.model_config.get_num_attention_heads = MagicMock(return_value=NUM_HEADS)
    vllm_config.model_config.get_num_kv_heads = MagicMock(return_value=NUM_KV_HEADS)
    vllm_config.cache_config.block_size = BLOCK_SIZE
    # A sequence spans at most the cache, so every page count build() pads to records.
    vllm_config.model_config.max_model_len = NUM_PAGES * BLOCK_SIZE
    return backend.get_builder_cls()(
        kv_cache_spec=kv_cache_spec,
        layer_names=["layers.0.self_attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )


@pytest.fixture()
def builder(default_vllm_config):
    """The real metadata builder the recorder records through, built as
    ``tests.attention.test_spyre_attn._build_metadata`` does."""
    return _make_builder(
        AttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
            dtype=torch.float16,
        )
    )


@pytest.fixture()
def sliding_window_builder(default_vllm_config):
    """A builder whose layers attend through a ``WINDOW``-token sliding window."""
    return _make_builder(
        FullAttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
            head_size_v=HEAD_SIZE,
            dtype=torch.float16,
            sliding_window=WINDOW,
        )
    )


def make_bucketer(
    max_model_len=256,
    max_num_batched_tokens=64,
    max_num_seqs=8,
    declare_pages=False,
    sliding_window=None,
    # Too wide for two pages per core: 32 shared slots.
    kv_row=(16, 128),
):
    config = MagicMock()
    config.cache_config.block_size = BLOCK_SIZE
    config.model_config.max_model_len = max_model_len
    config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens
    config.scheduler_config.max_num_seqs = max_num_seqs
    return SpyreAttnBucketer(
        config, declare_pages=declare_pages, sliding_window=sliding_window, kv_row=kv_row
    )


def make_window_bucketer():
    """The bucketer of ``sliding_window_builder``'s window, over the whole cache."""
    return make_bucketer(
        max_model_len=NUM_PAGES * BLOCK_SIZE, declare_pages=True, sliding_window=WINDOW
    )


def _recordable(bucketer, pages: int = NUM_PAGES) -> list[SpyreAttnBucket]:
    return [v for v in bucketer.variants() if v.num_blocks <= pages]


@pytest.mark.parametrize("query_bucket", [16, 64])
def test_mixed_batch_mask_matches_recorded_strides(builder, monkeypatch, query_bucket):
    from spyre_testing_plugin.attn_helpers import _padded_mask_metadata

    use_static_pages(monkeypatch)
    monkeypatch.setenv("SPYRE_ATTN_QUERY_BUCKETS", "1,16,64,128")
    envs.clear_env_cache()
    cfg = get_current_vllm_config()
    monkeypatch.setattr(cfg.scheduler_config, "max_num_batched_tokens", 128)
    builder._attn_bucketer = SpyreAttnBucketer(cfg)
    recorded = builder.build_for_variant(SpyreAttnBucket(1, query_bucket))
    query_len = recorded.max_query_len
    mixed = _padded_mask_metadata(
        [(query_len, BLOCK_SIZE), (query_len, 3 * BLOCK_SIZE + 1)],
        block_size=BLOCK_SIZE,
        num_query_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        max_num_blocks=4,
    )
    assert mixed.aligned_query_lens == [query_bucket, query_bucket]
    assert mixed.padded_num_blocks == [NUM_PAGES, NUM_PAGES]
    torch.testing.assert_close(
        _mirror_mask_stack(mixed, 0, torch.device("cpu")),
        _mirror_mask_stack(recorded, 0, torch.device("cpu")),
        rtol=0,
        atol=0,
        check_stride=True,
    )


@pytest.mark.parametrize("shape", [(1, 16, 64), (4, 1, 64), (1, 1, 64)])
def test_mask_mirror_normalizes_singleton_strides_and_keeps_its_cached_copy(shape):
    source = torch.arange(4096, dtype=torch.float32)
    stack = source[64 : 64 + shape[0] * shape[1] * shape[2]].view(shape)
    stack = stack.as_strided(
        shape, tuple(1 if size == 1 else stride for size, stride in zip(shape, stack.stride()))
    )
    metadata = SimpleNamespace(
        attention_mask_stacks=[stack],
        attention_mask_stacks_device=None,
        num_seqs=1,
        page_range=None,
        seq_page_range=lambda seq_idx: None,
    )
    mirrored = _mirror_mask_stack(metadata, 0, torch.device("cpu"))
    torch.testing.assert_close(mirrored, stack, rtol=0, atol=0)
    assert mirrored.stride() == (shape[1] * shape[2], shape[2], 1)
    assert _mirror_mask_stack(metadata, 0, torch.device("cpu")) is mirrored


@pytest.mark.parametrize("pinned", [True, False])
def test_a_pinned_builder_ignores_the_metadatas_causality(builder, pinned):
    """A draft's groups share one KV group, whose single causal value would otherwise
    apply to every draft layer."""
    builder.causal_override = pinned
    bucket = SpyreAttnBucket(1, 16)
    for requested in (True, False):
        assert builder.build_for_variant(bucket, causal=requested).causal is pinned


def test_non_causal_draft_variant_keeps_future_block_tokens_visible(
    default_vllm_config, monkeypatch
):
    backend = SpyreAttentionBackend
    assert backend.supports_non_causal()
    builder = _make_builder(
        AttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
            dtype=torch.float16,
        ),
        backend=backend,
    )
    bucket = SpyreAttnBucket(1, 16)
    bidirectional = builder.build_for_variant(bucket, causal=False)
    causal = builder.build_for_variant(bucket, causal=True)
    assert bidirectional.causal is False
    assert not bidirectional.apply_causal_mask
    assert causal.apply_causal_mask
    visible = bidirectional.attention_mask_stacks[0][0, : bidirectional.max_query_len]
    assert torch.all(visible == 0)
    mask = causal.attention_mask_stacks[0]
    assert mask[0, 0, -1] == torch.finfo(mask.dtype).min

    # Exercise the kernel bodies on CPU without the Spyre tiled-loop lowering.
    use_python_for_each_tile(monkeypatch)
    shape = backend.get_kv_cache_shape(1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
    k_pages, v_pages = (torch.zeros(shape, dtype=torch.float16) for _ in range(2))
    v_pages[0, :, -1] = 1
    for metadata, expected in ((bidirectional, 1 / BLOCK_SIZE), (causal, 0.0)):
        padded_query_len = metadata.aligned_query_lens[0]
        result = page_attn_prefill_kernel(
            query=torch.zeros(padded_query_len, NUM_HEADS, HEAD_SIZE, dtype=torch.float16),
            query_row_index=torch.arange(padded_query_len, dtype=torch.int32),
            k_pages=k_pages,
            v_pages=v_pages,
            page_index_table=torch.zeros(1, 32, dtype=torch.int32),
            mask_stack=metadata.attention_mask_stacks[0],
            scale=1 / HEAD_SIZE**0.5,
            num_blocks=1,
            padded_query_len=padded_query_len,
            num_heads=NUM_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
        )
        torch.testing.assert_close(result[0], torch.full_like(result[0], expected), rtol=0, atol=0)


@pytest.mark.parametrize(
    "causal,expected",
    [
        ([True, False], [True, False]),
        ([False, True], [False, True]),
        ([True, True], [True]),
        ([False, False], [False]),
    ],
)
def test_attention_recording_shares_only_layers_with_matching_causality(
    impl, kv_cache, builder, monkeypatch, causal, expected
):
    layers = {str(i): SimpleNamespace(impl=impl) for i in range(len(causal))}
    record = MagicMock(return_value=1)
    monkeypatch.setattr(impl, "record_graphs", record)
    count = record_attention_graphs(
        layers,
        dict.fromkeys(layers, kv_cache),
        dict.fromkeys(layers, builder),
        causal_by_layer=dict(zip(layers, causal, strict=True)),
    )
    assert count == len(expected)
    assert [call.kwargs["causal"] for call in record.call_args_list] == expected


def test_attention_recording_requires_causality_for_every_layer(impl, kv_cache, builder):
    with pytest.raises(KeyError, match="draft"):
        record_attention_graphs(
            {"draft": SimpleNamespace(impl=impl)},
            {"draft": kv_cache},
            {"draft": builder},
            causal_by_layer={},
        )


@pytest.mark.parametrize("causal", [False, True])
def test_recorder_passes_explicit_causality_to_metadata(
    impl, kv_cache, builder, monkeypatch, causal
):
    builder._attn_bucketer = make_bucketer()
    forward = MagicMock()
    monkeypatch.setattr(impl, "forward", forward)
    monkeypatch.setattr(SpyreAttnBucketer, "batched_decode_variants", lambda self: [])
    impl.record_graphs(SimpleNamespace(), kv_cache, builder, causal=causal)
    assert forward.call_count > 0
    assert all(call.args[5].causal is causal for call in forward.call_args_list)


def _record(impl, kv_cache, builder) -> int:
    """``record_graphs`` as the runner calls it; ``forward`` ignores the layer."""
    return impl.record_graphs(MagicMock(), kv_cache, builder)


def _dispatch(impl, builder, kv_cache, num_blocks, padded_query_len):
    """Invoke the kernel the way a batch of this shape would; the empty ``recorded``
    set forces a re-trace, so an already-traced variant must hit its cached graph."""
    impl._record_one(
        SpyreAttnBucket(num_blocks, padded_query_len), MagicMock(), kv_cache, builder, set()
    )


def _dispatch_batched(impl, builder, kv_cache, bucket):
    """``_dispatch`` for the batched decode kernel.

    The recorder's page budget is unbounded so this traces whatever the bucket realizes
    onto, the way a request would; ``forward`` still applies dispatch's own page bound.
    """
    impl._record_batched_one(bucket, MagicMock(), kv_cache, builder, set(), sys.maxsize)


def _run_step(impl, builder, kv_cache, seq_lens, per_seq_only=False):
    """Run one real step of ``(query_len, kv_len)`` sequences, laid on consecutive pages."""
    from vllm.v1.attention.backend import CommonAttentionMetadata

    query_lens = torch.tensor([q for q, _ in seq_lens], dtype=torch.int32)
    kv_lens = torch.tensor([kv for _, kv in seq_lens], dtype=torch.int32)
    num_seqs, num_tokens = len(seq_lens), int(query_lens.sum())
    max_blocks = -(-int(kv_lens.max()) // BLOCK_SIZE)
    query_start_loc = torch.cat([torch.zeros(1, dtype=torch.int32), query_lens.cumsum(0)]).to(
        torch.int32
    )
    metadata = builder.build(
        common_prefix_len=0,
        common_attn_metadata=CommonAttentionMetadata(
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc,
            seq_lens=kv_lens,
            num_reqs=num_seqs,
            num_actual_tokens=num_tokens,
            max_query_len=int(query_lens.max()),
            max_seq_len=int(kv_lens.max()),
            block_table_tensor=torch.arange(num_seqs * max_blocks, dtype=torch.int32).reshape(
                num_seqs, max_blocks
            ),
            slot_mapping=torch.zeros(num_tokens, dtype=torch.int64),
            causal=True,
        ),
        per_seq_only=per_seq_only,
    )
    q_staging, out_staging = impl._staging_buffers(kv_cache[0].device)
    impl.forward(MagicMock(), q_staging, q_staging, q_staging, kv_cache, metadata, out_staging)
    return metadata


class TestRecordGraphs:
    @pytest.fixture(autouse=True)
    def _per_seq_only(self, monkeypatch):
        """These counts are the per-seq recorder's; the batched ones are
        TestRecordBatchedDecode's."""
        monkeypatch.setattr(SpyreAttnBucketer, "batched_decode_variants", lambda self: [])

    @pytest.mark.usefixtures("stub_forward")
    def test_records_every_enumerated_variant(self, impl, kv_cache, builder):
        bucketer = builder._attn_bucketer = make_bucketer()

        recorded = _record(impl, kv_cache, builder)

        assert recorded == len(_recordable(bucketer)) > 0

    def test_dispatch_after_recording_compiles_nothing(self, impl, kv_cache, builder):
        """The acceptance criterion: no request compiles a new variant.

        Rounds sizes the way production does, so a bucket the enumeration misses
        shows up here.
        """
        bucketer = builder._attn_bucketer = make_bucketer()
        before = compiles()
        _record(impl, kv_cache, builder)
        assert compiles() > before, "recording compiled nothing"

        snapshot = compiles()
        for kv_len in (1, 60, 64, 200, 256):
            for query_len in (1, 5, 32, 64):
                if query_len > kv_len:
                    continue
                padded_query_len = bucketer.find_query_bucket(query_len)
                num_blocks = bucketer._round_up(
                    (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE, bucketer.blocks_buckets(query_len > 1)
                )
                assert padded_query_len is not None and num_blocks is not None
                if num_blocks > NUM_PAGES:
                    continue
                _dispatch(impl, builder, kv_cache, num_blocks, padded_query_len)

        assert compiles() == snapshot

    def test_re_recording_compiles_nothing(self, impl, kv_cache, builder):
        builder._attn_bucketer = make_bucketer()
        first = _record(impl, kv_cache, builder)

        snapshot = compiles()
        assert _record(impl, kv_cache, builder) == first
        assert compiles() == snapshot

    def test_layer_with_equal_graph_key_shares_the_recorded_graphs(self, impl, kv_cache, builder):
        """Another layer's impl and pages, with an equal key, compile nothing new."""
        bucketer = builder._attn_bucketer = make_bucketer()
        _record(impl, kv_cache, builder)
        other = SpyreAttentionImpl(
            num_heads=NUM_HEADS,
            head_size=HEAD_SIZE,
            scale=impl.scale,
            num_kv_heads=NUM_KV_HEADS,
        )
        other_cache = SpyreAttentionImpl.allocate_pages(NUM_PAGES, SPEC, kv_cache[0].device)
        assert other.graph_key() == impl.graph_key()

        snapshot = compiles()
        for bucket in _recordable(bucketer):
            _dispatch(other, builder, other_cache, bucket.num_blocks, bucket.padded_query_len)
        assert compiles() == snapshot

    @pytest.mark.parametrize("attr", ["num_heads", "scale"])
    def test_graph_key_tells_apart_per_layer_kernel_scalars(self, impl, attr):
        base = impl.graph_key()
        setattr(impl, attr, getattr(impl, attr) * 2)
        assert impl.graph_key() != base

    def test_graph_key_tells_apart_sink_layers(self, impl):
        """Sinks are a kernel input, so a sink layer cannot replay a no-sink layer's graphs."""
        sink_impl = SpyreAttentionImpl(
            num_heads=NUM_HEADS,
            head_size=HEAD_SIZE,
            scale=impl.scale,
            num_kv_heads=NUM_KV_HEADS,
            sinks=torch.zeros(NUM_HEADS),
        )
        assert sink_impl.graph_key() != impl.graph_key()

    def test_sliding_window_steps_run_the_recorded_graphs(
        self, impl, kv_cache, sliding_window_builder
    ):
        """Every page count a window walks, up to the end of its range, runs a graph warmup
        recorded."""
        from torch_spyre._inductor import config as ts_config

        # Not monkeypatch: its undo deletes a config-module entry, hiding it for later tests.
        with ts_config.patch(min_reserved_dim_size=1, max_buckets=32):
            bucketer = sliding_window_builder._attn_bucketer = make_window_bucketer()
            assert _record(impl, kv_cache, sliding_window_builder) == len(_recordable(bucketer))

            snapshot = compiles()
            walked: dict[bool, set[int]] = {False: set(), True: set()}
            for query_len, kv_len in [
                *[(1, kv_len) for kv_len in (1, 100, 192, 256, 300)],
                *[(2, 2), (64, 150), (64, 200), (64, 300), (64, 400)],
            ]:
                # The per-sequence kernels, a decode included, as on a batched decode miss.
                metadata = _run_step(
                    impl, sliding_window_builder, kv_cache, [(query_len, kv_len)], per_seq_only=True
                )
                walked[query_len > 1].add(int(metadata.attention_mask_stacks[0].shape[0]))
            assert compiles() == snapshot

        assert walked == {False: {1, 2, 3, 4, 5}, True: {2, 3, 4, 5, 6}}

    @pytest.mark.usefixtures("stub_forward")
    def test_collapsing_without_a_sliding_window_warns(
        self, impl, kv_cache, builder, caplog, monkeypatch
    ):
        """Without a window every bucket must realize onto itself; drift is a bug."""
        builder._attn_bucketer = make_bucketer()
        monkeypatch.setattr(
            builder, "_pad_num_blocks", lambda n, prefill=False: min(n * 2, NUM_PAGES) if n else 0
        )

        with caplog.at_level(logging.WARNING):
            _record(impl, kv_cache, builder)

        assert "bucketer and build() have diverged" in caplog.text

    @pytest.mark.usefixtures("stub_forward")
    def test_a_sliding_window_records_at_the_end_of_its_range(
        self, impl, kv_cache, sliding_window_builder, caplog
    ):
        """A window walks fewer pages than its variants are recorded at, so warmup pads it
        up to them: torch-spyre traces its kernels at the end of the range, as full
        attention's, whatever it makes of the size a graph is traced at."""
        from torch_spyre._inductor import config as ts_config

        with ts_config.patch(min_reserved_dim_size=1, max_buckets=32):
            bucketer = sliding_window_builder._attn_bucketer = make_window_bucketer()
            for v in bucketer.variants():
                metadata = sliding_window_builder.build_for_variant(v)
                assert metadata.active_block_indices is not None
                assert len(set(metadata.active_block_indices[0])) < v.num_blocks
                assert metadata.attention_mask_stacks[0].shape[0] == v.num_blocks

            with caplog.at_level(logging.WARNING):
                _record(impl, kv_cache, sliding_window_builder)

        assert "diverged" not in caplog.text

    @pytest.mark.usefixtures("stub_forward")
    def test_prefill_rounding_onto_its_page_granularity_is_quiet(
        self, impl, builder, caplog, spyre_device
    ):
        """With a page range build() rounds a prefill page count up to the prefill
        granularity, which is not drift."""
        from torch_spyre._inductor import config as ts_config

        # Not monkeypatch: its undo deletes a config-module entry, hiding it for later tests.
        with ts_config.patch(min_reserved_dim_size=2, max_buckets=32):
            # 20 pages, which prefill rounds up to 24.
            builder._attn_bucketer = make_bucketer(
                max_model_len=20 * BLOCK_SIZE, max_num_batched_tokens=16, declare_pages=True
            )
            assert builder.attn_bucketer.prefill_page_range["max"] == 24
            kv_cache = SpyreAttentionImpl.allocate_pages(24, SPEC, spyre_device)

            with caplog.at_level(logging.WARNING):
                recorded = _record(impl, kv_cache, builder)

        assert recorded == len(builder.attn_bucketer.variants())
        assert "diverged" not in caplog.text

    @pytest.mark.usefixtures("stub_forward")
    def test_skips_variants_exceeding_the_page_allocation(self, impl, kv_cache, builder):
        """A page count sized from max_model_len can outrun a small KV cache."""
        bucketer = builder._attn_bucketer = make_bucketer(max_model_len=4096)

        recorded = _record(impl, kv_cache, builder)

        assert bucketer.variants() and recorded == len(_recordable(bucketer)) == 0

    def test_real_metadata_dispatch_compiles_nothing(self, impl, kv_cache, builder):
        """The acceptance criterion, driven from real builder metadata.

        Unlike ``test_dispatch_after_recording_compiles_nothing``, this builds
        metadata for unbucketed kv_lens and dispatches on the block counts
        ``build()`` actually produced for them.
        """
        from spyre_testing_plugin.attn_helpers import _padded_mask_metadata

        # The builder's own bucketer, derived from the live config, since
        # _padded_mask_metadata builds its metadata from that same config.
        bucketer = builder.attn_bucketer
        _record(impl, kv_cache, builder)

        snapshot = compiles()
        for query_len, kv_len in [(1, 1), (1, 65), (1, 200), (7, 65), (32, 300), (33, 300)]:
            metadata = _padded_mask_metadata(
                [(query_len, kv_len)],
                block_size=BLOCK_SIZE,
                num_query_heads=NUM_HEADS,
                num_kv_heads=NUM_KV_HEADS,
                head_size=HEAD_SIZE,
                max_num_blocks=NUM_PAGES,
            )
            assert metadata.padded_num_blocks is not None
            num_blocks = metadata.padded_num_blocks[0]
            assert num_blocks in bucketer.blocks_buckets(), (
                f"kv_len={kv_len} produced an unrecorded block count {num_blocks}"
            )
            _dispatch(impl, builder, kv_cache, num_blocks, metadata.aligned_query_lens[0])

        assert compiles() == snapshot

    def test_mixed_batch_dispatch_compiles_nothing(self, impl, kv_cache, builder):
        """A mixed batch dispatches two query widths; both must be recorded."""
        from spyre_testing_plugin.attn_helpers import _padded_mask_metadata

        _record(impl, kv_cache, builder)

        snapshot = compiles()
        metadata = _padded_mask_metadata(
            [(32, 300), (1, 200), (1, 65)],
            block_size=BLOCK_SIZE,
            num_query_heads=NUM_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
            max_num_blocks=NUM_PAGES,
        )
        assert metadata.aligned_query_lens[0] > 1
        assert metadata.aligned_query_lens[1:] == [1, 1]
        assert metadata.padded_num_blocks is not None

        for seq_idx, aligned in enumerate(metadata.aligned_query_lens):
            num_blocks = metadata.padded_num_blocks[seq_idx]
            assert num_blocks <= NUM_PAGES, "variant would have been skipped when recording"
            _dispatch(impl, builder, kv_cache, num_blocks, aligned)

        assert compiles() == snapshot

    def test_mixed_batch_row_tables_keep_their_own_width(self, impl, kv_cache):
        """The recorded key is not enough: the row table's width is a guard too."""
        from spyre_testing_plugin.attn_helpers import _padded_mask_metadata

        metadata = _padded_mask_metadata(
            [(32, 300), (1, 200), (1, 65)],
            block_size=BLOCK_SIZE,
            num_query_heads=NUM_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
            max_num_blocks=NUM_PAGES,
        )
        aligned = metadata.aligned_query_lens
        assert aligned[0] > 1 and aligned[1:] == [1, 1], "not a mixed batch"

        row_tables = _build_query_row_tables(metadata, torch.device("cpu"))

        widths = [(t.shape[-1], al) for t, al in zip(row_tables, aligned)]
        assert all(got == want for got, want in widths), (
            f"row-table widths {widths} (got, want) differ from the recorder's, so these "
            "sequences dispatch to an unrecorded graph"
        )

    def test_a_real_step_through_forward_compiles_nothing(self, impl, kv_cache, builder):
        """Record, then run a real step: a runtime batch — its own block table, mask
        tiles and row tables, none synthesized — must reuse the recorded graphs."""
        from spyre_testing_plugin.attn_helpers import _padded_mask_metadata

        _record(impl, kv_cache, builder)

        # A 4-block table over two sequences keeps every page id inside the
        # cache, so the kernel's gather reads real pages.
        metadata = _padded_mask_metadata(
            [(32, 200), (1, 65)],
            block_size=BLOCK_SIZE,
            num_query_heads=NUM_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
            max_num_blocks=4,
        )
        aligned = metadata.aligned_query_lens
        assert aligned[0] > 1 and aligned[1] == 1, "not a mixed batch"

        # The buffers attn_layer hands forward() in production.
        q_staging, out_staging = impl._staging_buffers(kv_cache[0].device)

        snapshot = compiles()
        impl.forward(MagicMock(), q_staging, q_staging, q_staging, kv_cache, metadata, out_staging)

        assert compiles() == snapshot

    @pytest.mark.usefixtures("stub_forward")
    def test_a_failing_variant_does_not_abort_the_pass(self, impl, kv_cache, builder, monkeypatch):
        """One bad variant must not take down engine startup."""
        bucketer = builder._attn_bucketer = make_bucketer()
        calls = {"n": 0}
        real = impl._record_one

        def flaky(bucket, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("synthetic lowering failure")
            return real(bucket, *args, **kwargs)

        monkeypatch.setattr(impl, "_record_one", flaky)
        recorded = _record(impl, kv_cache, builder)

        assert recorded == calls["n"] - 1 == len(_recordable(bucketer)) - 1

    def test_recording_nothing_warns(self, impl, kv_cache, builder, monkeypatch, caplog):
        """A pass that records nothing degrades to first-use compiles; say so loudly."""
        builder._attn_bucketer = make_bucketer()

        def always_fails(*args, **kwargs):
            raise RuntimeError("synthetic lowering failure")

        monkeypatch.setattr(impl, "_record_one", always_fails)
        _print_warning_once.cache_clear()

        with caplog.at_level(logging.WARNING):
            assert _record(impl, kv_cache, builder) == 0

        assert "every shape will compile on first use" in caplog.text


@pytest.mark.parametrize("num_blocks", [1, 2, 4])
def test_one_token_variant_records_the_per_seq_kernel(builder, monkeypatch, num_blocks):
    """Per-seq variants are built with the batched path off, so recording the one-token
    variant runs the per-seq loop rather than the batched decode kernel."""

    metadata = builder.build_for_variant(SpyreAttnBucket(num_blocks, 1))

    assert metadata.padded_num_seqs is None


class TestRecompileLimit:
    @pytest.mark.usefixtures("stub_forward")
    def test_limit_is_raised_during_recording_and_restored(self, impl, kv_cache, builder):
        """Dynamo's accumulated limit is global, so more buckets than it allows would
        otherwise stop compiling partway through and fall back to eager."""
        bucketer = builder._attn_bucketer = make_bucketer()
        before = torch._dynamo.config.accumulated_recompile_limit
        seen = []

        real = impl._record_one

        def spy(*args, **kwargs):
            seen.append(torch._dynamo.config.accumulated_recompile_limit)
            return real(*args, **kwargs)

        impl._record_one = spy
        _record(impl, kv_cache, builder)

        assert seen and min(seen) >= len(bucketer.variants())
        assert torch._dynamo.config.accumulated_recompile_limit == before

    def test_limit_is_restored_even_when_recording_raises(
        self, impl, kv_cache, builder, monkeypatch
    ):
        before = torch._dynamo.config.accumulated_recompile_limit
        builder._attn_bucketer = make_bucketer()
        monkeypatch.setattr(
            impl, "_record_all", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        )
        with pytest.raises(RuntimeError):
            _record(impl, kv_cache, builder)
        assert torch._dynamo.config.accumulated_recompile_limit == before


class TestRecordBatchedDecode:
    """Recording the batched decode kernel's variants."""

    # entries = num_seqs * blocks_per_chunk tops out at the core count, so a cache
    # this wide clears the recorder's page-budget skip for every variant. The
    # per-seq recorder is still bounded by NUM_PAGES, hence the two page counts.
    PAGES = 64

    @pytest.fixture()
    def wide_cache(self, spyre_device):
        return SpyreAttentionImpl.allocate_pages(self.PAGES, SPEC, spyre_device)

    @classmethod
    def _recordable_batched(cls, bucketer, pages: int | None = None) -> list:
        pages = cls.PAGES if pages is None else pages
        return [
            v for v in bucketer.batched_decode_variants() if v.num_seqs * v.blocks_per_chunk < pages
        ]

    def _expected(self, bucketer, batched: int) -> int:
        return len(_recordable(bucketer, self.PAGES)) + batched

    @pytest.mark.usefixtures("stub_forward")
    def test_records_every_enumerated_batched_variant(self, impl, wide_cache, builder):
        bucketer = builder._attn_bucketer = make_bucketer()

        recorded = _record(impl, wide_cache, builder)

        batched = self._recordable_batched(bucketer)
        assert len(batched) == len(bucketer.batched_decode_variants()), (
            "the cache is too small to record the whole enumeration, so this would not cover it"
        )
        assert recorded == self._expected(bucketer, len(batched))

    @pytest.mark.usefixtures("stub_forward")
    def test_skips_batched_variants_exceeding_the_page_allocation(self, impl, kv_cache, builder):
        """The gather's entry axis, not the block count, is what a small cache bounds."""
        bucketer = builder._attn_bucketer = make_bucketer()

        recorded = _record(impl, kv_cache, builder)

        batched = self._recordable_batched(bucketer, pages=NUM_PAGES)
        assert len(batched) < len(bucketer.batched_decode_variants())
        assert recorded == len(_recordable(bucketer)) + len(batched)

    def test_re_recording_compiles_nothing(self, impl, wide_cache, builder):
        builder._attn_bucketer = make_bucketer()
        first = _record(impl, wide_cache, builder)

        snapshot = compiles()
        assert _record(impl, wide_cache, builder) == first
        assert compiles() == snapshot

    @pytest.mark.parametrize("kernels", ["per_bucket", "shared_slots"])
    def test_sliding_window_batches_run_the_recorded_graphs(
        self, impl, wide_cache, sliding_window_builder, kernels, monkeypatch, caplog
    ):
        """Decode batches under a window run graphs warmup recorded, at the end of their
        chunk range, whichever chunk count their windows need."""
        from torch_spyre._inductor import config as ts_config

        if kernels == "per_bucket":
            use_per_bucket_decode(monkeypatch)
        # Not monkeypatch: its undo deletes a config-module entry, hiding it for later tests.
        with ts_config.patch(min_reserved_dim_size=1, max_buckets=32):
            bucketer = sliding_window_builder._attn_bucketer = make_window_bucketer()
            # Every step below is all decode, so the per-sequence kernels would go unused.
            monkeypatch.setattr(bucketer, "variants", lambda: [])
            batched = self._recordable_batched(bucketer)
            assert len(batched) == len(bucketer.batched_decode_variants())
            with caplog.at_level(logging.WARNING):
                recorded = _record(impl, wide_cache, sliding_window_builder)
            shared = bucketer.shared_slot_variants()
            assert (kernels == "shared_slots") == bool(shared)
            assert recorded == self._expected(bucketer, len(batched) + len(shared))
            assert "diverged" not in caplog.text

            snapshot = compiles()
            plans = []
            # Windows of 4 pages each, of 1 to 5, a smaller batch size, and of 5 pages each.
            for kv_lens in (
                [512] * 8,
                [1, 100, 192, 256, 300, 320, 400, 512],
                [300, 100, 1],
                [400] * 8,
            ):
                metadata = _run_step(
                    impl, sliding_window_builder, wide_cache, [(1, kv) for kv in kv_lens]
                )
                assert metadata.chunk_page_ids_cpu is not None and metadata.blocks_per_chunk
                num_chunks = metadata.chunk_page_ids_cpu.shape[0] // metadata.blocks_per_chunk
                plans.append((num_chunks, metadata.chunk_range is not None))
            assert compiles() == snapshot

        if kernels == "per_bucket":
            # Only eight sequences need two chunks of 4 pages for 5.
            assert plans == [(1, True), (2, True), (1, False), (2, True)]
        else:
            # Shared by length, 32 block slots hold every batch but eight windows of 5 pages.
            assert plans == [(1, True), (1, True), (1, True), (2, True)]

    def test_batched_dispatch_after_recording_compiles_nothing(self, impl, wide_cache, builder):
        """The acceptance criterion: no batched decode batch compiles a new variant.

        Dispatch goes through ``build()`` and ``forward()``, so a drift between the
        builder's chunking and what the bucketer enumerates shows up here.
        """
        bucketer = builder._attn_bucketer = make_bucketer()
        _record(impl, wide_cache, builder)

        snapshot = compiles()
        for bucket in self._recordable_batched(bucketer):
            _dispatch_batched(impl, builder, wide_cache, bucket)
        assert compiles() == snapshot

    def test_unstaged_decode_reaches_the_recorded_batched_kernels(self, impl, wide_cache, builder):
        """An unstaged decode reaches the batched kernels warmup recorded."""
        # Only the kernel's graphs are counted: the eager staging copies compile per row count.
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list

        bucketer = builder._attn_bucketer = make_bucketer()
        _record(impl, wide_cache, builder)
        device = wide_cache[0].device

        traced = len(_debug_get_cache_entry_list(batched_decode.__code__))
        assert traced > 0
        for bucket in self._recordable_batched(bucketer):
            metadata = builder.build_for_batched_decode_variant(bucket)
            rows = torch.zeros(bucket.num_seqs, NUM_HEADS, HEAD_SIZE, dtype=torch.float16)
            query, output = rows.to(device), rows.clone().to(device)
            impl.forward(MagicMock(), query, query, query, wide_cache, metadata, output)
        assert len(_debug_get_cache_entry_list(batched_decode.__code__)) == traced

    def test_real_decode_batch_lands_on_a_recorded_key(self, builder, monkeypatch):
        """A batch the scheduler could hand over must realize a key warmup enumerated."""
        from spyre_testing_plugin.attn_helpers import _padded_mask_metadata

        # The per-bucket keys; test_shared_slot_dispatch_lands_on_a_recorded_shared_slot_kernel
        # covers the shared-slot kernel. Rebuilt after the switch, from the live config
        # _padded_mask_metadata builds from.
        use_per_bucket_decode(monkeypatch)
        bucketer = _make_builder(builder.kv_cache_spec).attn_bucketer
        keys = {
            (v.num_seqs, v.blocks_per_chunk, v.num_chunks)
            for v in bucketer.batched_decode_variants()
        }

        for num_seqs in (1, 2):
            for kv_len in (65, 200):
                metadata = _padded_mask_metadata(
                    [(1, kv_len)] * num_seqs,
                    block_size=BLOCK_SIZE,
                    num_query_heads=NUM_HEADS,
                    num_kv_heads=NUM_KV_HEADS,
                    head_size=HEAD_SIZE,
                    max_num_blocks=NUM_PAGES,
                )
                assert metadata.padded_num_seqs is not None, "builder declined the batched path"
                assert metadata.chunk_page_ids_cpu is not None
                key = (
                    metadata.padded_num_seqs,
                    metadata.blocks_per_chunk,
                    metadata.chunk_page_ids_cpu.shape[0] // metadata.blocks_per_chunk,
                )
                assert key in keys, f"num_seqs={num_seqs} kv_len={kv_len} realized {key}"


@pytest.mark.parametrize("num_seqs", [1, 2, 4, 8])
def test_dynamic_chunk_dispatch_lands_on_a_recorded_kernel(builder, monkeypatch, num_seqs):
    """Every decode batch runs a kernel that warmup recorded: the dynamic kernel at a chunk
    count in its range, a single chunk included, or the num_blocks bucket's kernel for a batch
    size without a chunk range."""
    from torch_spyre._inductor import config as ts_config
    from vllm.v1.attention.backend import CommonAttentionMetadata

    # The per-bucket kernels; test_shared_slot_dispatch_lands_on_a_recorded_shared_slot_kernel
    # covers the shared-slot kernels.
    use_per_bucket_decode(monkeypatch)
    max_model_len = 2048
    max_blocks = max_model_len // BLOCK_SIZE
    # Restores the limits the bucketer sets. Not monkeypatch: its undo deletes a
    # config-module entry, hiding it for later tests.
    with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
        bucketer = builder._attn_bucketer = make_bucketer(
            max_model_len=max_model_len, declare_pages=True
        )
        variants = bucketer.batched_decode_variants()
        for v in variants:
            md = builder.build_for_batched_decode_variant(v)
            realized = (
                md.blocks_per_chunk,
                md.chunk_page_ids_cpu.shape[0] // md.blocks_per_chunk,
                md.chunk_range is not None,
            )
            assert realized == (v.blocks_per_chunk, v.num_chunks, v.dynamic_chunks), v
        bucketed = {
            (v.num_seqs, v.blocks_per_chunk, v.num_chunks) for v in variants if not v.dynamic_chunks
        }
        dynamic = {
            (v.num_seqs, v.blocks_per_chunk): v.num_chunks for v in variants if v.dynamic_chunks
        }

        for kv_len in range(65, max_model_len + 1, 97):
            seq_lens = torch.tensor(
                [max(1, kv_len - 50 * i) for i in range(num_seqs)], dtype=torch.int32
            )
            md = builder.build(
                common_prefix_len=0,
                common_attn_metadata=CommonAttentionMetadata(
                    query_start_loc=torch.arange(num_seqs + 1, dtype=torch.int32),
                    query_start_loc_cpu=torch.arange(num_seqs + 1, dtype=torch.int32),
                    seq_lens=seq_lens,
                    num_reqs=num_seqs,
                    num_actual_tokens=num_seqs,
                    max_query_len=1,
                    max_seq_len=int(seq_lens.max()),
                    block_table_tensor=torch.arange(
                        num_seqs * max_blocks, dtype=torch.int32
                    ).reshape(num_seqs, max_blocks),
                    slot_mapping=torch.zeros(num_seqs, dtype=torch.int64),
                    causal=True,
                    is_prefilling=torch.zeros(num_seqs, dtype=torch.bool),
                ),
            )
            assert md.padded_num_seqs is not None, "builder declined the batched path"
            num_chunks = md.chunk_page_ids_cpu.shape[0] // md.blocks_per_chunk
            if md.chunk_range is None:
                key = (md.padded_num_seqs, md.blocks_per_chunk, num_chunks)
                assert key in bucketed, f"{kv_len=} realized {key}"
                continue
            key = (md.padded_num_seqs, md.blocks_per_chunk)
            assert key in dynamic, f"{kv_len=} realized {key}"
            assert md.chunk_range["min"] <= num_chunks <= dynamic[key]
            # Only the chunks the longest sequence needs, past the range minimum.
            needed = -(-int(seq_lens.max()) // (BLOCK_SIZE * md.blocks_per_chunk))
            assert num_chunks == max(needed, md.chunk_range["min"]), f"{kv_len=}"


class TestRecordCascadeDecode:
    """Recording the cascade decode kernels' variants (SPYRE_ATTN_CASCADE)."""

    # As in TestRecordBatchedDecode: wide enough that the gather bound skips nothing.
    PAGES = 256

    @pytest.fixture()
    def cascade_cache(self, spyre_device):
        return SpyreAttentionImpl.allocate_pages(self.PAGES, SPEC, spyre_device)

    @pytest.fixture()
    def cascade_bucketer(self, builder, monkeypatch):
        monkeypatch.setenv("SPYRE_ATTN_CASCADE", "1")
        envs.clear_env_cache()
        from torch_spyre._inductor import config as ts_config

        with ts_config.patch(min_reserved_dim_size=1, max_buckets=256):
            bucketer = builder._attn_bucketer = make_bucketer(
                max_model_len=self.PAGES * BLOCK_SIZE, declare_pages=True
            )
            yield bucketer
        envs.clear_env_cache()

    @pytest.fixture()
    def cascade_only(self, cascade_bucketer, monkeypatch):
        """``cascade_bucketer`` with the other enumerations silenced, so a recorded count is
        the cascade variants alone."""
        monkeypatch.setattr(cascade_bucketer, "variants", lambda: [])
        monkeypatch.setattr(cascade_bucketer, "batched_decode_variants", lambda: [])
        monkeypatch.setattr(cascade_bucketer, "shared_slot_variants", lambda: [])
        return cascade_bucketer

    def test_the_flag_off_enumerates_no_cascade_variants(self, builder, monkeypatch):
        monkeypatch.delenv("SPYRE_ATTN_CASCADE", raising=False)
        envs.clear_env_cache()
        assert make_bucketer(declare_pages=True).cascade_variants() == []
        envs.clear_env_cache()

    def test_the_other_recorders_keep_their_own_path(self, builder, cascade_bucketer):
        """Warmup's batched and per-seq variants point every block at page 0, which
        detection would read as a perfect shared prefix: those recordings must stay on the
        path dispatch reaches for them, or the kernel they trace is the wrong one."""
        for v in cascade_bucketer.batched_decode_variants() + cascade_bucketer.variants():
            if hasattr(v, "blocks_per_chunk"):
                md = builder.build_for_batched_decode_variant(v)
            else:
                md = builder.build_for_variant(v)
            assert md.cascade_prefix_blocks == 0, v

    @pytest.mark.usefixtures("stub_forward")
    def test_records_every_enumerated_cascade_variant(
        self, impl, cascade_cache, builder, cascade_only
    ):
        variants = cascade_only.cascade_variants()
        assert variants, "the bucketer enumerated no cascade variants to record"
        assert _record(impl, cascade_cache, builder) == len(variants)

    def test_each_variant_realizes_the_key_it_asked_for(self, builder, cascade_bucketer, caplog):
        """The anti-drift check: build() must land on the plan the bucketer enumerated."""
        for v in cascade_bucketer.cascade_variants():
            md = builder.build_for_cascade_variant(v, self.PAGES)
            realized = (
                md.padded_num_seqs,
                md.cascade_entries,
                md.cascade_page_ids_cpu.shape[0] // md.cascade_entries,
                md.blocks_per_chunk,
                md.chunk_page_ids_cpu.shape[0] // md.blocks_per_chunk,
            )
            assert realized == (
                v.num_seqs,
                v.entries,
                v.prefix_chunks,
                v.blocks_per_chunk,
                v.suffix_chunks,
            ), v

    def test_cascade_dispatch_after_recording_compiles_nothing(
        self, impl, cascade_cache, builder, cascade_only
    ):
        """The acceptance criterion: no cascade batch compiles a new variant."""
        _record(impl, cascade_cache, builder)

        snapshot = compiles()
        for bucket in cascade_only.cascade_variants():
            impl._record_cascade_one(bucket, MagicMock(), cascade_cache, builder, set(), self.PAGES)
        assert compiles() == snapshot

    def test_real_cascade_batches_land_on_a_recorded_kernel(self, builder, cascade_bucketer):
        """Every prefix/suffix split a step can produce must realize an enumerated key."""
        from vllm.v1.attention.backend import CommonAttentionMetadata

        keys = {
            (v.num_seqs, v.entries, v.blocks_per_chunk) for v in cascade_bucketer.cascade_variants()
        }
        assert keys
        num_seqs = 8
        for prefix_blocks in (1, 17, 64, 65, 200, self.PAGES - 1):
            block_table = torch.arange(num_seqs * self.PAGES, dtype=torch.int32).reshape(
                num_seqs, self.PAGES
            )
            block_table[1:, :prefix_blocks] = block_table[0, :prefix_blocks]
            qsl = torch.arange(num_seqs + 1, dtype=torch.int32)
            md = builder.build(
                common_prefix_len=0,
                common_attn_metadata=CommonAttentionMetadata(
                    query_start_loc=qsl,
                    query_start_loc_cpu=qsl,
                    seq_lens=torch.full((num_seqs,), self.PAGES * BLOCK_SIZE, dtype=torch.int32),
                    num_reqs=num_seqs,
                    num_actual_tokens=num_seqs,
                    max_query_len=1,
                    max_seq_len=self.PAGES * BLOCK_SIZE,
                    block_table_tensor=block_table,
                    slot_mapping=torch.zeros(num_seqs, dtype=torch.int64),
                    causal=True,
                    is_prefilling=torch.zeros(num_seqs, dtype=torch.bool),
                ),
            )
            if not md.cascade_prefix_blocks:
                # The gate declined this split; the plain batched path serves it.
                continue
            key = (md.padded_num_seqs, md.cascade_entries, md.blocks_per_chunk)
            assert key in keys, f"{prefix_blocks=} realized {key}"
            prefix_chunks = md.cascade_page_ids_cpu.shape[0] // md.cascade_entries
            suffix_chunks = md.chunk_page_ids_cpu.shape[0] // md.blocks_per_chunk
            recorded = [v for v in cascade_bucketer.cascade_variants() if key[:1] == (v.num_seqs,)]
            assert prefix_chunks <= max(v.prefix_chunks for v in recorded), prefix_blocks
            assert suffix_chunks <= max(v.suffix_chunks for v in recorded), prefix_blocks
