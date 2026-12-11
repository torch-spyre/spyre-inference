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

import gc
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from spyre_testing_plugin.attn_helpers import (
    _build_metadata,
    _fused_qkv_kv_views,
    _padded_mask_metadata,
    assert_close_outliers,
    drop_cpu_device_layouts,
    random_block_tables,
    ref_attn,
    register_attn_layer,
    split_by_chunk,
    use_per_bucket_decode,
    use_python_for_each_tile,
    use_static_pages,
)
from spyre_testing_plugin.pytest_plugin import spyre_available
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backend import AttentionType
from vllm.v1.kv_cache_interface import AttentionSpec

from spyre_inference import envs
from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.attention import spyre_attn_bucketer
from spyre_inference.v1.attention.backends import spyre_attn
from spyre_inference.v1.attention.backends.spyre_attn import (
    SpyreAttentionBackend,
    SpyreAttentionImpl,
    SpyreAttentionMetadataBuilder,
    SpyrePagedKVCache,
    _build_query_row_tables,
    _mirror_mask_stack,
    _prefill_page_group,
    _prefill_page_group_for_range,
)
from spyre_inference.v1.attention.backends.spyre_encoder_attn import SpyreEncoderAttentionImpl
from spyre_inference.v1.attention.ops.batched_decode import (
    batched_decode_kernel,
)
from spyre_inference.v1.attention.ops.layout import INT32_ELEMS_PER_STICK
from spyre_inference.v1.attention.ops.page_attn_prefill import (
    page_attn_prefill_kernel,
)
from spyre_inference.v1.attention.ops.reshape_and_cache import (
    quantize_kv,
    reshape_and_cache_kernel,
)
from spyre_inference.v1.attention.spyre_attn_bucketer import MIN_PREFILL_PAGES, SpyreAttnBucketer

pytestmark = pytest.mark.attention


DTYPE = torch.float16


@pytest.fixture()
def configure_device(request, monkeypatch):
    """Configure overwrite_f and cache device based on the device_mode parameter.

    The spyre card check is done lazily here (not at import time) to avoid
    claiming the device before subprocess-based tests have a chance to run.
    """

    device_mode = request.param
    if device_mode == "spyre" and not spyre_available():
        pytest.skip("Spyre device not available")
    return device_mode


@pytest.fixture()
def configure_compilation(request, monkeypatch):
    """Configure torch.compile mode for tests."""
    import torch
    from vllm.config import get_cached_compilation_config
    from vllm.config.compilation import CompilationMode

    mode_name = request.param
    compilation_mode = getattr(CompilationMode, mode_name)

    # Reset dynamo cache first to ensure config changes take effect
    torch._dynamo.reset()

    cfg = get_cached_compilation_config()
    original_mode = cfg.mode

    # Store original torch._dynamo config
    original_limit = torch._dynamo.config.accumulated_recompile_limit

    cfg.mode = compilation_mode
    # Increase recompilation limit: the page-attention kernel is specialized
    # (and so recompiled) per unique (num_blocks, padded_query_len)
    torch._dynamo.config.accumulated_recompile_limit = 1024

    yield mode_name

    # Cleanup: reset mode and limits
    cfg.mode = original_mode
    torch._dynamo.config.accumulated_recompile_limit = original_limit
    torch._dynamo.reset()


def _fresh_pages(
    num_blocks: int,
    num_kv_heads: int,
    block_size: int,
    head_size: int,
    device: torch.device,
    dtype: torch.dtype = DTYPE,
    fp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zeroed pages, through the impl so they carry the production layout.

    Host-populating a cache with that layout pinned is numerically wrong, so every write
    below goes through the impl too.
    """
    if device.type != "spyre":
        shape = (num_blocks, num_kv_heads, block_size, head_size)
        page_dtype = torch.float8_e4m3fn if fp8 else dtype
        return torch.zeros(shape, dtype=page_dtype), torch.zeros(shape, dtype=page_dtype)
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        # Upstream's spec dtype for an fp8 cache.
        dtype=torch.uint8 if fp8 else dtype,
    )
    cache = SpyreAttentionImpl.allocate_pages(num_blocks, spec, device)
    return cache.k_pages, cache.v_pages


def _write(impl, kv_cache, key, value, slots, device) -> None:
    impl.do_kv_cache_update(None, key, value, kv_cache, impl.kv_write_index(slots, device))


@torch.inference_mode()
def _run_spyre_attn_test(
    seq_lens: list[tuple[int, int]],
    block_size: int,
    sliding_window: int | None,
    configure_compilation: str,
    configure_device: str,
    soft_cap: float | None = None,
    use_sinks: bool = False,
    tolerance: tuple[float, float] | None = None,
    num_query_heads: int = 32,
    num_kv_heads: int = 8,
    head_size: int = 128,
    dtype: torch.dtype = DTYPE,
    kv_cache_dtype: str = "auto",
    kv_scales: tuple[float, float] = (1.0, 1.0),
    expect_query_widths: set[int] | None = None,
    num_blocks: int = 256,
    stale_cache: bool = False,
) -> None:
    """Shared test body: validate SpyreAttentionImpl against a reference implementation.

    Seeds the cache entirely through the impl's store, history included: the device
    layout cannot be reproduced by a host-populated transfer.
    """
    from vllm.config import get_current_vllm_config

    # SpyreAttentionImpl and the metadata builder both read the dtype off the VllmConfig.
    get_current_vllm_config().model_config.dtype = dtype
    torch.set_default_device("cpu")
    set_random_seed(0)

    # gpt-oss-20b's sinks span -2.45..8.19: from negligible to most of the softmax mass.
    sinks = torch.linspace(-2.5, 8.5, num_query_heads).to(dtype) if use_sinks else None
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    assert num_query_heads % num_kv_heads == 0
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
    key = torch.randn(sum(query_lens), num_kv_heads, head_size, dtype=dtype)
    value = torch.randn(sum(query_lens), num_kv_heads, head_size, dtype=dtype)

    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens_tensor = torch.tensor(kv_lens, dtype=torch.int32)

    # Widened to the recorder's num_blocks buckets, as a real engine's block table is, so
    # build()'s padding isn't suppressed by an exactly-sized table. The extra entries point
    # at pages no sequence owns, so they cannot alias live KV.
    max_num_blocks_per_seq = (max(kv_lens) + block_size - 1) // block_size
    # The bucketer must see this test's block_size, not the fixture default.
    bucketer_config = get_current_vllm_config()
    bucketer_config.cache_config.block_size = block_size
    buckets = SpyreAttnBucketer(bucketer_config).blocks_buckets()
    padded_width = SpyreAttnBucketer._round_up(max_num_blocks_per_seq, buckets)
    if padded_width is not None:
        max_num_blocks_per_seq = max(max_num_blocks_per_seq, padded_width)
    block_tables = random_block_tables(kv_lens, max_num_blocks_per_seq, block_size, num_blocks)

    k_expected = torch.zeros(num_blocks, num_kv_heads, block_size, head_size, dtype=dtype)
    v_expected = torch.zeros(num_blocks, num_kv_heads, block_size, head_size, dtype=dtype)
    hist_k, hist_v, hist_slots = [], [], []
    slot_mapping: list[int] = []
    q_offset = 0
    for seq_idx in range(num_seqs):
        query_len, kv_len = query_lens[seq_idx], kv_lens[seq_idx]
        historical_len = kv_len - query_len
        if historical_len > 0:
            hk = torch.randn(historical_len, num_kv_heads, head_size, dtype=dtype)
            hv = torch.randn(historical_len, num_kv_heads, head_size, dtype=dtype)
            for token_idx in range(historical_len):
                blk = int(block_tables[seq_idx, token_idx // block_size].item())
                off = token_idx % block_size
                k_expected[blk, :, off] = hk[token_idx]
                v_expected[blk, :, off] = hv[token_idx]
                hist_slots.append(blk * block_size + off)
            hist_k.append(hk)
            hist_v.append(hv)
        for token_idx in range(historical_len, kv_len):
            blk = int(block_tables[seq_idx, token_idx // block_size].item())
            off = token_idx % block_size
            k_expected[blk, :, off] = key[q_offset + token_idx - historical_len]
            v_expected[blk, :, off] = value[q_offset + token_idx - historical_len]
            slot_mapping.append(blk * block_size + off)
        q_offset += query_len
    slot_mapping_t = torch.tensor(slot_mapping, dtype=torch.int64)

    attn_metadata = _build_metadata(
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        seq_lens=kv_lens_tensor,
        query_start_loc=cu_query_lens,
        block_table=block_tables,
        slot_mapping=slot_mapping_t,
        sliding_window=sliding_window,
        dtype=dtype,
    )

    # After _build_metadata: the impl reads cache_config.block_size at construction.
    attn_impl = SpyreAttentionImpl(
        num_heads=num_query_heads,
        head_size=head_size,
        scale=scale,
        num_kv_heads=num_kv_heads,
        sliding_window=sliding_window,
        kv_cache_dtype=kv_cache_dtype,
        logits_soft_cap=soft_cap,
        sinks=sinks,
    )
    assert attn_impl.block_size == block_size

    dispatched_widths: set[int] = set()
    if expect_query_widths is not None:
        real_run = attn_impl._run_page_attn

        def spy_run(
            query, row_table, k_pages, v_pages, index_table, mask_stack, nb, page_range, pql, out
        ):
            dispatched_widths.add(pql)
            return real_run(
                query,
                row_table,
                k_pages,
                v_pages,
                index_table,
                mask_stack,
                nb,
                page_range,
                pql,
                out,
            )

        attn_impl._run_page_attn = spy_run

    cache_device = torch.device(configure_device)
    fp8 = attn_impl.kv_cache_fp8
    k_scale, v_scale = kv_scales
    attn_impl.prepare_kv_scales(Mock(_k_scale_float=k_scale, _v_scale_float=v_scale))
    k_pages, v_pages = _fresh_pages(
        num_blocks, num_kv_heads, block_size, head_size, cache_device, dtype, fp8
    )
    if stale_cache:
        # Another request's KV in every slot the store below leaves alone: a slot the masks
        # miss then moves the output far from the reference.
        k_pages.fill_(2.0)
        v_pages.fill_(5.0)
    kv_cache = SpyrePagedKVCache(k_pages=k_pages, v_pages=v_pages)

    # The attention layer, not forward(), owns the KV write (see attn_layer.py).
    if hist_slots:
        _write(
            attn_impl,
            kv_cache,
            convert(torch.cat(hist_k), cache_device),
            convert(torch.cat(hist_v), cache_device),
            torch.tensor(hist_slots, dtype=torch.int64),
            cache_device,
        )
    key_src, value_src = _fused_qkv_kv_views(query, key, value, cache_device)
    _write(attn_impl, kv_cache, key_src, value_src, slot_mapping_t, cache_device)

    if fp8:
        # The cache holds K / k_scale and V / v_scale in e4m3: the reference reads what was
        # stored, and the stored bytes are checked first, so a bad store and a bad read fail
        # apart.
        k_expected = quantize_kv(k_expected, k_scale, torch.float8_e4m3fn)
        v_expected = quantize_kv(v_expected, v_scale, torch.float8_e4m3fn)
        for name, pages, expected in (("K", k_pages, k_expected), ("V", v_pages, v_expected)):
            # Through the device's fp8 -> fp16 conversion: the stored order is QFP8CH, so a
            # raw byte copy would read shuffled. The device conversion rounds a few values
            # one e4m3 step (2^-3 relative) from the host cast, mostly below the smallest
            # normal (2^-6); a misplaced or misordered store is off by far more.
            stored = pages.to(dtype).to("cpu").float()
            torch.testing.assert_close(
                stored,
                expected.float(),
                atol=2**-6,
                rtol=2**-3,
                msg=lambda m, name=name: f"fp8 {name} store: {m}",
            )
        k_expected = (k_expected.float() * k_scale).to(dtype)
        v_expected = (v_expected.float() * v_scale).to(dtype)

    # NaN, not empty: every row is expected to be written, so a store that lands nowhere
    # fails below instead of passing on whatever the allocator gave.
    output = torch.full_like(query, float("nan")).to(cache_device)
    attn_impl.forward(
        layer=None,
        query=convert(query, cache_device),
        key=key_src,
        value=value_src,
        kv_cache=kv_cache,
        attn_metadata=attn_metadata,
        output=output,
    )

    if expect_query_widths is not None:
        assert dispatched_widths == expect_query_widths, (
            f"query widths dispatched: expected {expect_query_widths}, "
            f"got {sorted(dispatched_widths)}"
        )

    ref_output = ref_attn(
        query=query,
        # ref_attn indexes a page's token axis first.
        key_cache=k_expected.permute(0, 2, 1, 3),
        value_cache=v_expected.permute(0, 2, 1, 3),
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        block_size=block_size,
        scale=scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        sinks=sinks,
    )

    if tolerance is not None:
        atol, rtol = tolerance
    else:
        atol, rtol = (0.3, 0.2) if max(query_lens) >= 32 else (0.2, 0.2)
    assert_close_outliers(
        output.to("cpu"),
        ref_output,
        max_outliers=5,
        atol=atol,
        rtol=rtol,
        outlier_atol=atol * 2,
        outlier_rtol=rtol * 2,
    )

    # Release Spyre DMA mappings eagerly. Python doesn't free the KV-page tensors between
    # tests until GC runs, but the Spyre VFIO driver keeps DMA regions mapped until the
    # storage is actually released. Accumulated mappings across many tests in one pytest
    # process can exhaust the VFIO address-space table (RAS::VFIO::MapDMAFailed).
    if configure_device == "spyre":
        del k_pages, v_pages, kv_cache, output
        gc.collect()


_SHAPES = [
    pytest.param([(1, 128)], id="decode_single", marks=pytest.mark.attention_smoke),
    pytest.param([(1, 300), (1, 64), (1, 512)], id="decode_batch"),
    pytest.param([(64, 64)], id="prefill_single", marks=pytest.mark.attention_smoke),
    pytest.param([(128, 128), (64, 200)], id="prefill_batch"),
    pytest.param([(64, 300), (1, 128)], id="mixed_batch"),
    # Unbucketed kv_lens: build() appends fully-masked padded blocks, which must leave the
    # output unchanged.
    pytest.param([(32, 65)], id="kv_padded_prefill"),
]

_DEVICE_MODES = [pytest.param("spyre", "STOCK_TORCH_COMPILE", id="device_spyre-compiled")]


# Residency is a property of the layout plan rather than a result, so it is not asserted.
@pytest.mark.parametrize("seq_lens", _SHAPES)
@pytest.mark.parametrize(
    ("configure_device", "configure_compilation"), _DEVICE_MODES, indirect=True
)
def test_spyre_attn_core(default_vllm_config, seq_lens, configure_compilation, configure_device):
    _run_spyre_attn_test(
        seq_lens=seq_lens,
        block_size=128,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
    )


@pytest.mark.parametrize(
    "seq_lens",
    [
        # context_len on a block boundary vs. mid-block hits different boundary tiles.
        pytest.param([(64, 256)], id="chunk_on_block_boundary"),
        pytest.param([(48, 300)], id="unaligned_chunk_mid_block"),
    ],
)
@pytest.mark.parametrize(
    ("configure_device", "configure_compilation"), _DEVICE_MODES, indirect=True
)
def test_spyre_attn_chunked_prefill(
    default_vllm_config, seq_lens, configure_compilation, configure_device
):
    _run_spyre_attn_test(
        seq_lens=seq_lens,
        block_size=128,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
    )


@pytest.mark.parametrize(
    ("configure_device", "configure_compilation"), _DEVICE_MODES, indirect=True
)
def test_prefill_walks_its_own_page_range(
    default_vllm_config, monkeypatch, configure_compilation, configure_device
):
    """A prefill sequence walks the prefill page range, 8 pages per loop step."""
    walks = {}
    real_run = spyre_attn._run_with_capped_cores

    def spy_run(output_units, fn, /, **kwargs):
        walks[kwargs["padded_query_len"]] = (kwargs["page_range"], kwargs.get("page_group"))
        return real_run(output_units, fn, **kwargs)

    monkeypatch.setattr(spyre_attn, "_run_with_capped_cores", spy_run)

    # The fixture's max_model_len 2048 at block 64 is 32 pages, enough for prefill to get
    # a range of its own. 18 pages of prefill KV round up to 24.
    _run_spyre_attn_test(
        seq_lens=[(64, 1100)],
        block_size=64,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        # 8 x 128 query heads keep prefill page grouping eligible.
        num_query_heads=8,
        num_kv_heads=2,
    )

    ((prefill_range, prefill_group),) = walks.values()
    assert prefill_range is not None and prefill_range["granularity"] == 8
    assert prefill_group == 8


@pytest.mark.parametrize(
    ("seq_lens", "sliding_window"),
    [
        pytest.param([(1, 256), (32, 256)], None, id="mixed"),
        pytest.param([(32, 256)], 64, id="sliding_window"),
    ],
)
@pytest.mark.parametrize(
    ("configure_device", "configure_compilation"), _DEVICE_MODES, indirect=True
)
def test_spyre_attn_bfloat16(
    default_vllm_config, seq_lens, sliding_window, configure_compilation, configure_device
):
    """The kernels at bf16: KV cache and masks follow the model dtype.

    TP1 only, matching the platform: bf16 with TP>1 is rejected as all_reduce is fp16-only.
    """
    _run_spyre_attn_test(
        seq_lens=seq_lens,
        block_size=128,
        sliding_window=sliding_window,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        dtype=torch.bfloat16,
    )


def test_kernel_blocks_are_cache_block_size(monkeypatch):
    """The kernels run at cache_config.block_size only: upstream keeps a block of that size
    whole and splits a block the hybrid manager grew (gemma-4's 256-token global group)
    into it, without padding either one's page."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.kv_cache_interface import FullAttentionSpec
    from vllm.v1.worker.utils import customize_attention_spec, select_common_block_size

    from spyre_inference.v1.attention.backends import spyre_attn
    from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionBackend

    backend = SpyreAttentionBackend
    vllm_config = VllmConfig()
    vllm_config.cache_config.block_size = 128
    with set_current_vllm_config(vllm_config):
        for block_size in (128, 256):
            spec = customize_attention_spec(
                backend,
                FullAttentionSpec(
                    block_size=block_size, num_kv_heads=2, head_size=512, dtype=torch.float16
                ),
            )
            assert select_common_block_size(block_size, [backend], [spec]) == 128
            assert spec.page_size_bytes % spec.get_block_stride_alignment() == 0
    # Without a config only the stick constrains the block size.
    monkeypatch.setattr(spyre_attn, "get_current_vllm_config_or_none", lambda: None)
    assert backend.get_supported_kernel_block_sizes() == [MultipleOf(64)]


def test_block_size_validation():
    """Test that SpyreAttentionMetadataBuilder validates block_size alignment.

    The Spyre paged attention backend requires block_size to be a multiple of 64
    for proper stick alignment during torch.compile. This test verifies the
    validation raises ValueError for invalid block sizes and accepts valid ones.
    """
    from vllm.config import CacheConfig, ModelConfig, VllmConfig
    from vllm.config.compilation import CompilationConfig

    model_config = ModelConfig(
        model="Qwen/Qwen3-0.6B",
        max_model_len=1,
        dtype=torch.float16,
        trust_remote_code=True,
    )
    model_config.get_num_attention_heads = Mock(return_value=8)
    model_config.get_num_kv_heads = Mock(return_value=2)

    # Test invalid block sizes
    invalid_block_sizes = [1, 8, 16, 32, 63, 100]
    for block_size in invalid_block_sizes:
        cache_config = CacheConfig(block_size=block_size)

        compilation_config = CompilationConfig(custom_ops=["all"])

        vllm_config = VllmConfig(
            model_config=model_config,
            cache_config=cache_config,
            compilation_config=compilation_config,
        )
        # The platform's own check_and_update_config already rounds an invalid
        # block_size up to a multiple of 64 during VllmConfig construction, so
        # restore the invalid value here to exercise the builder's own check.
        vllm_config.cache_config.block_size = block_size
        kv_cache_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.float16,
        )
        register_attn_layer(vllm_config, "test")
        with pytest.raises(ValueError, match="must be a multiple of 64"):
            SpyreAttentionMetadataBuilder(
                kv_cache_spec=kv_cache_spec,
                layer_names=["test"],
                vllm_config=vllm_config,
                device=torch.device("cpu"),
            )

    # Test valid block sizes
    valid_block_sizes = [64, 128, 256, 512]
    for block_size in valid_block_sizes:
        cache_config = CacheConfig(block_size=block_size)

        compilation_config = CompilationConfig(custom_ops=["all"])

        vllm_config = VllmConfig(
            model_config=model_config,
            cache_config=cache_config,
            compilation_config=compilation_config,
        )
        kv_cache_spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.float16,
        )
        register_attn_layer(vllm_config, "test")
        builder = SpyreAttentionMetadataBuilder(
            kv_cache_spec=kv_cache_spec,
            layer_names=["test"],
            vllm_config=vllm_config,
            device=torch.device("cpu"),
        )
        assert builder.block_size == block_size


def test_supported_dtypes_includes_bfloat16():
    """Nothing selects bf16 by default, but `--dtype bfloat16` has to reach the kernels
    rather than be rejected during backend selection."""
    from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionBackend

    assert torch.float16 in SpyreAttentionBackend.supported_dtypes
    assert torch.bfloat16 in SpyreAttentionBackend.supported_dtypes
    assert "bfloat16" in SpyreAttentionBackend.supported_kv_cache_dtypes


def test_kv_cache_dtype_that_disagrees_with_the_model_is_rejected(default_vllm_config):
    """The kernels read a page at model dtype with no cast on the way in, so an explicit
    `--kv-cache-dtype` naming the other 2-byte dtype has to fail at construction."""
    from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionImpl

    kwargs = dict(num_heads=8, head_size=64, scale=0.125, num_kv_heads=8)
    for accepted in ("auto", "float16"):
        assert SpyreAttentionImpl(kv_cache_dtype=accepted, **kwargs) is not None

    with pytest.raises(ValueError, match="does not match the model dtype"):
        SpyreAttentionImpl(kv_cache_dtype="bfloat16", **kwargs)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8_e5m2", "fp8_inc", "nvfp4", "fp8_per_token_head"])
def test_unsupported_quantized_kv_cache_dtype_is_named(default_vllm_config, kv_cache_dtype):
    """Upstream sizes these as uint8 bytes like fp8, so the constructor is the only guard
    against storing them as e4m3; the message names the dtypes Spyre does take."""
    with pytest.raises(ValueError, match=f"{kv_cache_dtype} is not supported on Spyre.*fp8_e4m3"):
        SpyreAttentionImpl(
            num_heads=8, head_size=128, scale=1.0, num_kv_heads=2, kv_cache_dtype=kv_cache_dtype
        )


def test_attention_sinks_are_held_kv_major(default_vllm_config):
    """gpt-oss passes one sink logit per query head. The kernels index heads kv-major,
    ``[num_kv_heads, num_queries_per_kv]``, which is upstream's flat head order reshaped;
    a transposed reshape would pair each sink with another head and fail no shape check.
    Values are read only when first used, after the weight loader has filled them."""
    from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionImpl

    kwargs = dict(num_heads=8, head_size=64, scale=0.125, num_kv_heads=2)
    assert SpyreAttentionImpl(sinks=None, **kwargs)._device_sinks(torch.device("cpu")) is None

    sinks = torch.nn.Parameter(torch.empty(8, dtype=torch.float32), requires_grad=False)
    impl = SpyreAttentionImpl(sinks=sinks, **kwargs)
    sinks.data.copy_(torch.arange(8, dtype=torch.float32))
    held = impl._device_sinks(torch.device("cpu"))
    assert held.dtype == torch.float16
    torch.testing.assert_close(held, torch.arange(8, dtype=torch.float16).reshape(2, 4, 1))

    with pytest.raises(ValueError, match="one logit per query head"):
        SpyreAttentionImpl(sinks=torch.zeros(2, dtype=torch.float16), **kwargs)


@pytest.mark.parametrize(
    "configure_device",
    [pytest.param("spyre", id="device_spyre")],
    indirect=True,
)
def test_attention_sinks_follow_the_parameter_moved_to_spyre(
    default_vllm_config, monkeypatch, configure_device
):
    """gpt-oss and granite register the sinks on their own attention module, so the impl
    must see a reload's write to that Parameter after ``model.to("spyre")``. A host-only test
    cannot see this: only the move to Spyre could swap the Parameter."""
    from vllm.model_executor.layers.attention.attention import Attention

    from spyre_inference.v1.worker.model_load import move_model_to_spyre

    # move_model_to_spyre patches the class for good; restore it after the test.
    monkeypatch.setattr(Attention, "_apply", Attention._apply)
    model = torch.nn.Module()
    model.sinks = torch.nn.Parameter(torch.arange(8, dtype=torch.float16), requires_grad=False)
    model.attn = torch.nn.Module()
    model.attn.impl = SpyreAttentionImpl(
        num_heads=8, head_size=64, scale=0.125, num_kv_heads=2, sinks=model.sinks
    )
    device = torch.device("spyre")

    move_model_to_spyre(model, device)
    assert model.sinks.device.type == "spyre"

    model.sinks.data.copy_(torch.full((8,), 3.0, dtype=torch.float16))
    model.attn.impl.process_weights_after_loading(torch.float16)
    torch.testing.assert_close(
        model.attn.impl._device_sinks(device).cpu(),
        torch.full((2, 4, 1), 3.0, dtype=torch.float16),
    )


@pytest.mark.parametrize("impl_cls", [SpyreAttentionImpl, SpyreEncoderAttentionImpl])
def test_alibi_is_rejected(default_vllm_config, impl_cls):
    """The backstop behind the platform's `uses_alibi` check, which is a heuristic over HF
    config fields; without the raise a model it misses would run without its positional bias."""
    with pytest.raises(NotImplementedError, match="ALiBi is not supported"):
        impl_cls(num_heads=8, head_size=64, scale=0.125, num_kv_heads=8, alibi_slopes=[0.5] * 8)


def test_sliding_window_none_equivalence(default_vllm_config):
    """Verify sliding_window=None produces identical results to full attention.

    This is a regression test to ensure the sliding window code path doesn't
    affect the standard full attention behavior.
    """

    torch.set_default_device("cpu")
    set_random_seed(0)

    num_query_heads, num_kv_heads = 32, 8
    head_size = 128
    block_size = 64
    num_blocks = 256
    dtype = torch.float16

    # Single sequence: query_len=32, kv_len=256
    query_len, kv_len = 32, 256

    k_pages_cpu = torch.zeros(num_blocks, block_size, num_kv_heads, head_size, dtype=dtype)
    v_pages_cpu = torch.zeros(num_blocks, block_size, num_kv_heads, head_size, dtype=dtype)

    # Pre-populate KV cache
    for i in range(kv_len):
        block_idx = i // block_size
        block_offset = i % block_size
        k_pages_cpu[block_idx][block_offset] = torch.randn(num_kv_heads, head_size, dtype=dtype)
        v_pages_cpu[block_idx][block_offset] = torch.randn(num_kv_heads, head_size, dtype=dtype)

    cu_query_lens = torch.tensor([0, query_len], dtype=torch.int32)
    kv_lens_tensor = torch.tensor([kv_len], dtype=torch.int32)
    max_num_blocks = (kv_len + block_size - 1) // block_size
    block_tables = torch.zeros((1, max_num_blocks), dtype=torch.int32)
    block_tables[0, : (kv_len + block_size - 1) // block_size] = torch.arange(
        (kv_len + block_size - 1) // block_size
    )

    slot_mapping = torch.arange(query_len, dtype=torch.int64) + (kv_len - query_len)

    # Build metadata with sliding_window=None
    metadata_none = _build_metadata(
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        seq_lens=kv_lens_tensor,
        query_start_loc=cu_query_lens,
        block_table=block_tables,
        slot_mapping=slot_mapping,
        sliding_window=None,
    )

    # Build metadata with sliding_window=256 (larger than seq_len, effectively None)
    metadata_swa = _build_metadata(
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        seq_lens=kv_lens_tensor,
        query_start_loc=cu_query_lens,
        block_table=block_tables,
        slot_mapping=slot_mapping,
        sliding_window=256,
    )

    # Compare masks - they should be identical when window doesn't bind
    mask_none = metadata_none.attention_mask_stacks[0][0]
    mask_swa = metadata_swa.attention_mask_stacks[0][0]

    assert torch.equal(mask_none, mask_swa), (
        "Masks differ when sliding_window >= seq_len. "
        f"Max diff: {(mask_none - mask_swa).abs().max().item()}"
    )


def _builder_over(layers: dict[str, dict]) -> SpyreAttentionMetadataBuilder:
    from vllm.config import get_current_vllm_config

    vllm_config = get_current_vllm_config()
    vllm_config.model_config.get_num_attention_heads = Mock(return_value=4)
    vllm_config.cache_config.block_size = 64
    for name, attrs in layers.items():
        register_attn_layer(vllm_config, name, **attrs)
    spec = AttentionSpec(block_size=64, num_kv_heads=4, head_size=64, dtype=torch.float16)
    return SpyreAttentionMetadataBuilder(spec, list(layers), vllm_config, torch.device("cpu"))


def test_builder_reads_window_and_attention_type_from_its_layers(default_vllm_config):
    """vLLM 0.35 keeps the window and attention type only on the layers, not the spec."""
    windowed = _builder_over({"a": {"sliding_window": 512}, "b": {"sliding_window": 512}})
    assert (windowed.sliding_window, windowed._encoder_only) == (512, False)
    encoder = _builder_over(
        {"a": {"attn_type": AttentionType.ENCODER_ONLY}, "b": {"attn_type": AttentionType.ENCODER}}
    )
    assert (encoder.sliding_window, encoder._encoder_only) == (None, True)
    mixed = _builder_over({"a": {"attn_type": AttentionType.ENCODER_ONLY}, "b": {}})
    assert not mixed._encoder_only
    # Upstream builds one for a mixed group before the window split replaces it.
    mixed_windows = _builder_over({"a": {"sliding_window": 512}, "b": {}})
    with pytest.raises(ValueError, match="disagree on sliding_window"):
        mixed_windows.build(0, MagicMock())


def test_sliding_window_boundary_conditions(default_vllm_config):
    """Test sliding window at boundary conditions.

    Tests:
    - seq_len == sliding_window (window exactly fits)
    - seq_len == sliding_window + 1 (one token beyond window)
    - Mixed batch with different seq_lens
    """

    torch.set_default_device("cpu")
    set_random_seed(0)

    num_query_heads, num_kv_heads = 8, 2
    head_size = 128
    block_size = 64
    sliding_window = 4

    # Test 1: seq_len == sliding_window (exactly 4 tokens)
    kv_len_eq = sliding_window
    query_len_eq = 1  # decode step
    context_len_eq = kv_len_eq - query_len_eq  # 3

    seq_lens_eq = torch.tensor([kv_len_eq], dtype=torch.int32)
    query_start_loc_eq = torch.tensor([0, query_len_eq], dtype=torch.int32)
    block_tables_eq = torch.zeros((1, 1), dtype=torch.int32)
    slot_mapping_eq = torch.tensor([context_len_eq], dtype=torch.int64)

    metadata_eq = _build_metadata(
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        seq_lens=seq_lens_eq,
        query_start_loc=query_start_loc_eq,
        block_table=block_tables_eq,
        slot_mapping=slot_mapping_eq,
        sliding_window=sliding_window,
    )

    # Query at position 3 (absolute) should attend to [0, 1, 2, 3] - all 4 tokens
    mask_eq = metadata_eq.attention_mask_stacks[0][0]
    attended_eq = (mask_eq[0] == 0).nonzero().flatten().tolist()
    assert attended_eq == [0, 1, 2, 3], f"Expected [0,1,2,3], got {attended_eq}"

    # Test 2: seq_len == sliding_window + 1 (5 tokens, window binds)
    kv_len_gt = sliding_window + 1
    query_len_gt = 1  # decode step
    context_len_gt = kv_len_gt - query_len_gt  # 4

    seq_lens_gt = torch.tensor([kv_len_gt], dtype=torch.int32)
    query_start_loc_gt = torch.tensor([0, query_len_gt], dtype=torch.int32)
    block_tables_gt = torch.zeros((1, 1), dtype=torch.int32)
    slot_mapping_gt = torch.tensor([context_len_gt], dtype=torch.int64)

    metadata_gt = _build_metadata(
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        seq_lens=seq_lens_gt,
        query_start_loc=query_start_loc_gt,
        block_table=block_tables_gt,
        slot_mapping=slot_mapping_gt,
        sliding_window=sliding_window,
    )

    # Query at position 4 (absolute) should attend to [1, 2, 3, 4] - 4 tokens
    mask_gt = metadata_gt.attention_mask_stacks[0][0]
    attended_gt = (mask_gt[0] == 0).nonzero().flatten().tolist()
    assert attended_gt == [1, 2, 3, 4], f"Expected [1,2,3,4], got {attended_gt}"

    # Test 3: Mixed batch - one seq within window, one beyond
    kv_len_mixed = [sliding_window, sliding_window + 5]  # [4, 9]
    context_lens_mixed = [3, 8]

    num_seqs_mixed = 2
    seq_lens_mixed = torch.tensor(kv_len_mixed, dtype=torch.int32)
    query_start_loc_mixed = torch.tensor([0, 1, 2], dtype=torch.int32)
    max_blocks_mixed = (max(kv_len_mixed) + block_size - 1) // block_size
    block_tables_mixed = torch.zeros((num_seqs_mixed, max_blocks_mixed), dtype=torch.int32)
    for s in range(num_seqs_mixed):
        block_tables_mixed[s, : (kv_len_mixed[s] + block_size - 1) // block_size] = torch.arange(
            (kv_len_mixed[s] + block_size - 1) // block_size
        )

    slot_mapping_mixed = torch.tensor(
        [context_lens_mixed[0], context_lens_mixed[1]], dtype=torch.int64
    )

    metadata_mixed = _build_metadata(
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        seq_lens=seq_lens_mixed,
        query_start_loc=query_start_loc_mixed,
        block_table=block_tables_mixed,
        slot_mapping=slot_mapping_mixed,
        sliding_window=sliding_window,
    )

    # Seq 0 (kv_len=4): query at position 3, attends to [0, 1, 2, 3]
    mask_mixed_0 = metadata_mixed.attention_mask_stacks[0][0]
    attended_mixed_0 = (mask_mixed_0[0] == 0).nonzero().flatten().tolist()
    assert attended_mixed_0 == [0, 1, 2, 3], f"Seq 0: expected [0,1,2,3], got {attended_mixed_0}"

    # Seq 1 (kv_len=9): query at position 8, attends to [5, 6, 7, 8]
    mask_mixed_1 = metadata_mixed.attention_mask_stacks[1][0]
    attended_mixed_1 = (mask_mixed_1[0] == 0).nonzero().flatten().tolist()
    assert attended_mixed_1 == [5, 6, 7, 8], f"Seq 1: expected [5,6,7,8], got {attended_mixed_1}"


def test_mask_stacks_are_mirrored_lazily_per_sequence(default_vllm_config, monkeypatch):
    """Only requested stacks transfer, once each, with their exact byte volume."""
    torch.set_default_device("cpu")

    block_size = 64
    metadata = _padded_mask_metadata(
        [(1, 512), (1, 320), (7, 320), (33, 512)],
        block_size=block_size,
        max_num_blocks=_num_blocks_buckets(block_size)[-1],
    )

    stacks_cpu = metadata.attention_mask_stacks
    assert stacks_cpu is not None
    assert stacks_cpu[0].shape[0] > 1
    assert stacks_cpu[1].storage_offset() > 0
    assert len({stack.shape[1] for stack in stacks_cpu}) > 1

    calls: list[torch.Tensor] = []

    def counting_convert(tensor, device=None, dtype=None):
        calls.append(tensor)
        return tensor.clone(memory_format=torch.contiguous_format)

    monkeypatch.setattr(spyre_attn, "convert", counting_convert)

    # Equivalent to a fully batched decode returning before any per-sequence read.
    assert calls == []
    assert metadata.attention_mask_stacks_device is None

    # Equivalent to a mixed batch reading only its per-sequence suffix. A later
    # layer taking the same path reuses both mirrors.
    suffix = {
        seq_idx: _mirror_mask_stack(metadata, seq_idx, torch.device("cpu")) for seq_idx in (2, 3)
    }
    torch.testing.assert_close(calls, [stacks_cpu[2], stacks_cpu[3]], rtol=0, atol=0)
    assert sum(t.numel() * t.element_size() for t in calls) == sum(
        stacks_cpu[i].numel() * stacks_cpu[i].element_size() for i in (2, 3)
    )
    for seq_idx in (2, 3):
        assert _mirror_mask_stack(metadata, seq_idx, torch.device("cpu")) is suffix[seq_idx]
    torch.testing.assert_close(calls, [stacks_cpu[2], stacks_cpu[3]], rtol=0, atol=0)

    # A later layer that cannot use batched decode fills only the missing prefix.
    prefix = {
        seq_idx: _mirror_mask_stack(metadata, seq_idx, torch.device("cpu")) for seq_idx in (0, 1)
    }
    torch.testing.assert_close(
        calls, [stacks_cpu[2], stacks_cpu[3], stacks_cpu[0], stacks_cpu[1]], rtol=0, atol=0
    )
    assert metadata.attention_mask_stacks_device is not None
    for seq_idx, stack_device in (prefix | suffix).items():
        assert metadata.attention_mask_stacks_device[seq_idx] is stack_device
        assert torch.equal(stack_device, stacks_cpu[seq_idx])
        assert stack_device.is_contiguous()
        assert stack_device.storage_offset() == 0


def test_one_token_extend_joins_the_batched_decode_prefix(default_vllm_config, monkeypatch):
    """A one-token extend, which MRV2 marks as prefilling, joins the batched decode prefix."""
    torch.set_default_device("cpu")
    query_start_loc = torch.tensor([0, 1, 2, 66], dtype=torch.int32)
    metadata = _build_metadata(
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        block_size=64,
        seq_lens=torch.tensor([300, 500, 256], dtype=torch.int32),
        query_start_loc=query_start_loc,
        block_table=torch.arange(3 * 8, dtype=torch.int32).reshape(3, 8),
        slot_mapping=torch.arange(66, dtype=torch.int64),
        is_prefilling=torch.tensor([False, True, True]),
    )
    assert metadata.num_decode_seqs == 2
    assert metadata.num_decode_tokens == 2
    assert metadata.padded_num_seqs is not None


@pytest.mark.parametrize(
    ("seq_lens", "builds_tables"),
    [
        pytest.param([(1, 256)] * 4, False, id="all_decode"),
        pytest.param([(1, 256), (1, 256), (7, 256)], True, id="mixed"),
    ],
)
def test_page_index_tables_skipped_on_a_fully_batched_step(
    default_vllm_config, monkeypatch, seq_lens, builds_tables
):
    """A step the batched kernel fully serves uploads no per-sequence index table."""
    torch.set_default_device("cpu")
    drop_cpu_device_layouts(monkeypatch)
    metadata = _padded_mask_metadata(seq_lens, block_size=64)
    assert metadata.padded_num_seqs is not None
    assert metadata.num_decode_seqs == sum(q == 1 for q, _ in seq_lens)

    attn_impl = SpyreAttentionImpl(num_heads=32, head_size=128, scale=128**-0.5, num_kv_heads=8)
    dispatched: list[int] = []
    monkeypatch.setattr(attn_impl, "_batched_decode_preconditions_met", lambda *a: True)
    monkeypatch.setattr(attn_impl, "_run_batched_decode_dispatch", lambda *a: dispatched.append(1))

    class _TablesBuilt(Exception):
        pass

    def built(*args):
        # Stop before the per-sequence kernels, which this CPU test cannot run.
        raise _TablesBuilt

    monkeypatch.setattr(attn_impl, "build_index_tables", built)

    query = torch.zeros(len(seq_lens), 32, 128, dtype=torch.float16)
    output = torch.empty_like(query)
    pages = torch.empty(0)
    args = (query, pages, pages, metadata, output, torch.device("cpu"))
    if builds_tables:
        with pytest.raises(_TablesBuilt):
            attn_impl._online_softmax_attention(*args)
    else:
        assert attn_impl._online_softmax_attention(*args) is output
        assert metadata.kernel_index_tables is None
    assert dispatched == [1]


@pytest.mark.parametrize(
    ("seq_lens", "grouped"),
    [
        # One sequence decodes as one 32-page chunk: the gather a one-row query fails.
        pytest.param([(1, 128)], False, id="single_decode"),
        pytest.param([(1, 256)] * 4, False, id="decode_batch"),
        pytest.param([(1, 256), (1, 256), (7, 256)], False, id="mixed"),
        pytest.param([(1, 2000)] + [(1, 200)] * 4, True, id="jagged"),
    ],
)
@pytest.mark.parametrize("kernels", ["per_bucket", "shared_slots"])
def test_an_unstaged_query_reaches_the_batched_kernel_through_the_staging_buffers(
    default_vllm_config, monkeypatch, seq_lens, grouped, kernels
):
    """An unstaged query still reaches the batched kernel through the staging buffers."""
    from vllm.config import get_current_vllm_config

    torch.set_default_device("cpu")
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    envs.clear_env_cache()
    drop_cpu_device_layouts(monkeypatch)
    if kernels == "per_bucket":
        use_per_bucket_decode(monkeypatch)
    else:
        # The jagged batch fits one chunk of 64 shared block slots, so it is not split.
        grouped = False
    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 8
    cfg.model_config.max_model_len = 8192
    metadata = _padded_mask_metadata(seq_lens, block_size=64)
    assert (metadata.decode_groups is not None) == grouped
    if len(seq_lens) == 1:
        slots = 32 if kernels == "per_bucket" else 64
        assert (metadata.padded_num_seqs, metadata.blocks_per_chunk) == (1, slots)

    impl = SpyreAttentionImpl(num_heads=32, head_size=128, scale=128**-0.5, num_kv_heads=8)
    q_staging, out_staging = impl.staging_buffers(torch.device("cpu"))
    # Rows no stub writes keep this, so the copy back to the caller is checked too.
    out_staging.fill_(5.0)
    batched_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    page_attn_queries: list[torch.Tensor] = []

    def batched_kernel(
        query_dev,
        rep_row_ids,
        k_pages,
        v_pages,
        chunks,
        mask,
        chunk_range,
        b_seqs,
        bpc,
        bs,
        out,
        slot_onehot=None,
        verify_len=1,
    ):
        batched_calls.append((query_dev, out))
        # The rows the kernel writes: the seq bucket's, or the shared-slot kernel's.
        out[: b_seqs * verify_len if slot_onehot is None else slot_onehot.shape[1]] = 7.0
        return out

    def page_attn(query, row_table, k_pages, v_pages, index_table, mask, n, rng, width, out):
        page_attn_queries.append(query)
        return out

    def scatter_rows(dst, rows, src):
        # CPU stand-in for the compiled store: eager index_copy_ needs an int64 index.
        return dst.index_copy_(0, rows.long(), src[: rows.shape[0]])

    monkeypatch.setattr(impl, "_run_batched_decode", batched_kernel)
    monkeypatch.setattr(impl, "_run_page_attn", page_attn)
    monkeypatch.setattr(spyre_attn, "_scatter_rows_compiled", scatter_rows)

    num_tokens = sum(q for q, _ in seq_lens)
    query = torch.randn(num_tokens, 32, 128, dtype=torch.float16)
    output = torch.full_like(query, float("nan"))
    pages = torch.zeros(200, 8, 64, 128, dtype=torch.float16)
    impl.forward(
        layer=None,
        query=query,
        key=None,
        value=None,
        kv_cache=SpyrePagedKVCache(k_pages=pages, v_pages=pages),
        attn_metadata=metadata,
        output=output,
    )

    expected_out = impl._group_staging if grouped else out_staging
    assert len(batched_calls) == (len(metadata.decode_groups) if grouped else 1)
    for query_dev, out in batched_calls:
        assert query_dev is q_staging, "the batched kernel read the caller's query"
        assert out is expected_out, "the batched kernel wrote outside the staging buffers"
    assert all(q is q_staging for q in page_attn_queries)
    torch.testing.assert_close(q_staging[:num_tokens], query)
    num_decode = metadata.num_decode_seqs
    assert torch.all(output[:num_decode] == 7.0), "decode rows did not reach the caller"
    assert torch.equal(output[num_decode:], out_staging[num_decode:num_tokens]), (
        "prefill rows did not reach the caller"
    )
    if kernels == "per_bucket":
        assert torch.all(output[num_decode:] == 5.0), "the batched kernel wrote a prefill row"
    # The shared-slot kernel writes all its rows, a mixed step's prefill rows included; the
    # per-sequence loop, stubbed out here, then overwrites those.


def test_empty_mask_stack_cannot_be_mirrored(default_vllm_config):
    torch.set_default_device("cpu")
    metadata = _padded_mask_metadata([(1, 0), (1, 65)], max_num_blocks=4)

    with pytest.raises(AssertionError, match="empty mask stack"):
        _mirror_mask_stack(metadata, 0, torch.device("cpu"))


class _StubAttentionLayer:
    """Enough of `Attention` for `attn_layer.install` to decide and patch."""

    def __init__(self, attn_type: str):
        self.attn_type = attn_type
        self.impl = Mock(spec=["do_kv_cache_update", "kv_slot_views", "kv_write_index"])
        self.kv_sharing_target_layer_name = None
        self.query_quant = None
        self.kv_cache: list[torch.Tensor] = []


def test_install_patches_layers_not_the_attention_class():
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backend import AttentionType

    from spyre_inference.v1.attention import attn_layer

    class_forward = Attention.forward
    decoder = _StubAttentionLayer(AttentionType.DECODER)
    encoder = _StubAttentionLayer(AttentionType.ENCODER_ONLY)

    holder = attn_layer.install([decoder, encoder])

    assert Attention.forward is class_forward
    assert decoder.spyre_slots is holder
    assert decoder.forward.__func__ is attn_layer._spyre_attention_forward
    assert not hasattr(encoder, "spyre_slots")
    assert not hasattr(encoder, "forward")

    # No cache bound, so there is no device to mirror onto and nothing to publish.
    holder.publish_null(8)
    assert holder.slots is None


def test_kv_sharing_layer_is_staged_but_never_writes_the_cache():
    """A KV-sharing layer still needs the staging buffers, or the decode kernel sees a
    bucket-sized query and recompiles; its K/V are None and its cache is the target's."""
    from types import MethodType

    from vllm.v1.attention.backend import AttentionType

    from spyre_inference.v1.attention import attn_layer

    layer = _StubAttentionLayer(AttentionType.DECODER)
    layer.kv_sharing_target_layer_name = "layers.0.self_attn.attn"
    layer.num_heads, layer.num_kv_heads, layer.head_size, layer.head_size_v = 2, 1, 4, 4
    layer.layer_name = "layers.1.self_attn.attn"
    staged = (torch.zeros(8, 2, 4), torch.full((8, 2, 4), 7.0))
    layer.impl.staging_buffers = MagicMock(return_value=staged)

    holder = attn_layer.install([layer])
    assert layer.forward.__func__ is attn_layer._spyre_attention_forward
    holder.slots = torch.zeros(3, dtype=torch.int64)

    seen = []
    with patch.object(
        torch.ops.vllm,
        "unified_attention_with_output",
        lambda q, k, v, out, name, **kw: seen.append(q),
        create=True,
    ):
        out = MethodType(attn_layer._spyre_attention_forward, layer)(
            torch.ones(3, 8), torch.ones(3, 4), torch.ones(3, 4)
        )

    layer.impl.do_kv_cache_update.assert_not_called()
    assert seen[0] is staged[0], "the kernel must see the constant-shaped staging buffer"
    assert torch.equal(out, torch.full((3, 8), 7.0))


@pytest.mark.parametrize("max_num_seqs", [4, 5, 6, 8, 10, 16, 32])
@pytest.mark.parametrize("max_model_len", [512, 1536, 2048, 4096, 10000])
def test_batched_decode_chunking_covers_every_block(
    default_vllm_config,
    max_num_seqs: int,
    max_model_len: int,
) -> None:
    """Every block of every sequence reaches a chunk, for any bucket pair.

    blocks_per_chunk is capped, not chosen as a divisor, so the block axis has to
    be padded up to a multiple of it. Neither bucket lattice is all powers of two
    -- powers_of_two_up_to appends n itself -- so an uneven pair is reachable
    from ordinary engine args (max_model_len=1536 gives 12 blocks, and 8 does not
    divide 12). Getting this wrong drops the tail blocks and then raises on the
    mask reshape, i.e. crashes a decode step. Card-free on purpose: the
    integration tests all land on power-of-two buckets, where it cannot fire.
    """
    from vllm.config import get_current_vllm_config

    torch.set_default_device("cpu")
    block_size = 128
    num_kv_heads, head_size = 2, 64

    vllm_config = get_current_vllm_config()
    vllm_config.scheduler_config.max_num_seqs = max_num_seqs
    vllm_config.model_config.max_model_len = max_model_len

    max_blocks = (max_model_len + block_size - 1) // block_size
    # Longest sequence the config allows: the block bucket is picked off the
    # real block count, so this is what reaches the lattice's top entry.
    ctx = max_model_len

    for num_seqs in range(1, max_num_seqs + 1):
        seq_lens = torch.full((num_seqs,), ctx, dtype=torch.int32)
        query_start_loc = torch.arange(num_seqs + 1, dtype=torch.int32)
        block_table = torch.arange(num_seqs * max_blocks, dtype=torch.int32).reshape(
            num_seqs, max_blocks
        )
        slot_mapping = (seq_lens.to(torch.int64) - 1) + torch.arange(num_seqs) * ctx

        md = _build_metadata(
            num_query_heads=num_kv_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            block_size=block_size,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            block_table=block_table,
            slot_mapping=slot_mapping,
        )

        # A batch past SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS runs as grouped calls, which
        # together hold every sequence and each cover their own the same way.
        calls = [md] if md.decode_groups is None else md.decode_groups
        assert md.decode_groups is not None or md.blocks_per_chunk is not None, (
            f"batched decode declined num_seqs={num_seqs}, which it should accept"
        )
        if md.decode_groups is not None:
            rows = sorted(r for g in md.decode_groups for r in g.rows_cpu.tolist())
            assert rows == list(range(num_seqs))
        for call in calls:
            bpc = call.blocks_per_chunk
            padded = call.padded_batch_blocks
            assert bpc is not None and padded is not None
            assert padded % bpc == 0, (
                f"max_num_seqs={max_num_seqs} max_model_len={max_model_len} "
                f"num_seqs={num_seqs}: {padded} blocks is not a multiple of "
                f"blocks_per_chunk={bpc}"
            )
            assert padded >= max_blocks, (
                f"max_num_seqs={max_num_seqs} max_model_len={max_model_len} "
                f"num_seqs={num_seqs}: chunks cover {padded} of {max_blocks} blocks"
            )
            # The mask carries the same axis, so a mismatch here is the reshape that
            # would have raised inside build(). Its KV axis is materialized.
            mask = call.mask_by_chunk_cpu
            assert mask is not None
            assert mask.shape == (padded, call.padded_num_seqs, num_kv_heads, 1, block_size)


def test_batched_decode_mask_follows_the_layers_num_kv_heads(
    default_vllm_config,
) -> None:
    """The decode mask's KV axis follows the layer's head count.

    A model with per-layer head counts (gemma-4) has attention layers whose
    num_kv_heads is not `model_config.get_num_kv_heads()`. Taking the model-level
    count asks for the wrong number of elements, so every batched-decode variant
    fails to compile.
    """
    from vllm.config import get_current_vllm_config

    torch.set_default_device("cpu")
    block_size = 128
    # This group's own counts; get_num_kv_heads() reports 8 below, the 4x-too-wide
    # broadcast this guards against.
    num_kv_heads, num_query_heads, head_size = 2, 4, 64

    vllm_config = get_current_vllm_config()
    vllm_config.scheduler_config.max_num_seqs = 1
    vllm_config.model_config.max_model_len = 2048

    num_seqs = 1
    ctx = 256
    blocks_per_seq = ctx // block_size
    seq_lens = torch.full((num_seqs,), ctx, dtype=torch.int32)
    query_start_loc = torch.arange(num_seqs + 1, dtype=torch.int32)
    block_table = torch.arange(num_seqs * blocks_per_seq, dtype=torch.int32).reshape(
        num_seqs, blocks_per_seq
    )
    slot_mapping = (seq_lens.to(torch.int64) - 1) + torch.arange(num_seqs) * ctx

    md = _build_metadata(
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        block_table=block_table,
        slot_mapping=slot_mapping,
        model_num_kv_heads=8,
    )

    assert md.blocks_per_chunk is not None, "batched decode declined this batch"
    assert md.mask_by_chunk_cpu is not None
    assert md.mask_by_chunk_cpu.shape[2] == num_kv_heads, (
        f"mask carries {md.mask_by_chunk_cpu.shape[2]} KV heads; this group has {num_kv_heads}"
    )
    # This layer is GQA (4 query heads over 2 KV heads), so a materialized
    # query-group axis would double the transfer for nothing; it broadcasts instead.
    assert md.mask_by_chunk_cpu.shape[3] == 1, (
        f"query-group axis is {md.mask_by_chunk_cpu.shape[3]} wide; it should broadcast "
        f"in the kernel, not be transferred {num_query_heads // num_kv_heads} times"
    )
    # The add the kernel actually performs, one chunk at a time: the mask tile must
    # broadcast against the score tile.
    scores = torch.zeros(
        md.blocks_per_chunk,
        md.padded_num_seqs,
        num_kv_heads,
        num_query_heads // num_kv_heads,
        block_size,
    )
    masked = scores + md.mask_by_chunk_cpu.narrow(0, 0, md.blocks_per_chunk)
    assert masked.shape == scores.shape


def _decode_reference_fp32(
    query: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    page_ids: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
    num_kv_heads: int,
    qpk: int,
    head_size: int,
) -> torch.Tensor:
    """Per-sequence softmax over each sequence's own blocks, no chunking.

    k/v_pages: [pages, KV, block_size, D]. page_ids: [num_seqs, num_blocks].
    mask: [num_seqs, num_blocks, block_size].
    """
    num_seqs, num_blocks = page_ids.shape
    out = torch.zeros(num_seqs, num_kv_heads * qpk, head_size, dtype=torch.float32)
    for s in range(num_seqs):
        q = query[s].reshape(num_kv_heads, qpk, head_size)
        k = torch.cat([k_pages[page_ids[s, b]].transpose(0, 1) for b in range(num_blocks)], dim=0)
        v = torch.cat([v_pages[page_ids[s, b]].transpose(0, 1) for b in range(num_blocks)], dim=0)
        # [KV, qpk, kv_len]
        scores = torch.einsum("hqd,thd->hqt", q, k) * scale + mask[s].reshape(-1)
        probs = torch.softmax(scores, dim=-1)
        out[s] = torch.einsum("hqt,thd->hqd", probs, v).reshape(num_kv_heads * qpk, head_size)
    return out.reshape(num_seqs, num_kv_heads * qpk, head_size)


@pytest.mark.parametrize(
    ("kv_lens", "sliding_window"),
    [
        pytest.param([256, 512, 128, 384, 256, 512, 128, 384], None, id="no_window_ragged"),
        pytest.param([64, 512, 512, 512], None, id="no_window_short_first"),
        pytest.param([1, 128, 128, 128], None, id="no_window_zero_full_blocks"),
        pytest.param([512, 512, 512, 512], 256, id="window_uniform"),
    ],
)
def test_bucketed_block_ids_match_scalar_fill(
    default_vllm_config, monkeypatch, kv_lens: list[int], sliding_window: int | None
) -> None:
    # The per-bucket [C*J, B] fill; the shared-slot layout has its own tests.
    use_per_bucket_decode(monkeypatch)
    block_size = 64
    seq_lens = [(1, kv) for kv in kv_lens]
    metadata = _padded_mask_metadata(seq_lens, block_size=block_size, sliding_window=sliding_window)
    assert metadata.chunk_page_ids_cpu is not None
    assert metadata.blocks_per_chunk is not None
    assert metadata.padded_num_seqs is not None

    got = metadata.chunk_page_ids_cpu
    assert got.shape[0] == metadata.padded_batch_blocks
    bt = metadata.block_table
    active = metadata.active_block_indices
    b_blocks = got.shape[0]
    for s, kv in enumerate(kv_lens):
        abs_blocks = (
            active[s] if active is not None else list(range((kv + block_size - 1) // block_size))
        )
        n_use = min(len(abs_blocks), b_blocks)
        for b in range(n_use):
            assert got[b, s].item() == bt[s, abs_blocks[b]].item(), (
                f"seq={s} block={b}: got {got[b, s].item()}, expected {bt[s, abs_blocks[b]].item()}"
            )
        for b in range(n_use, b_blocks):
            assert got[b, s].item() == 0, f"seq={s} block={b} (past end): got {got[b, s].item()}"


def _seq_mask(metadata, seq_idx: int) -> torch.Tensor:
    """Concatenate a sequence's per-block mask tiles into [aligned_q, num_blocks*block]."""
    return torch.cat(list(metadata.attention_mask_stacks[seq_idx]), dim=-1)


@pytest.mark.parametrize(
    "seq_lens",
    [
        pytest.param([(7, 256)], id="prefill_q7_pads_to_32"),
        pytest.param([(1, 256)], id="decode_q1_clamp_lower_bound"),
        pytest.param([(33, 512)], id="prefill_q33_pads_to_64"),
        pytest.param([(32, 256)], id="prefill_q32_exact_no_padding"),
    ],
)
def test_padded_mask_rows_equal_last_real_row(default_vllm_config, seq_lens):
    """Padded query rows carry row query_len-1's mask, not a fully-masked row."""
    torch.set_default_device("cpu")
    query_len = seq_lens[0][0]
    metadata = _padded_mask_metadata(seq_lens)

    aligned = metadata.aligned_query_lens[0]
    if query_len == 1:
        assert aligned == 1
        return
    assert aligned >= query_len

    mask = _seq_mask(metadata, 0)
    last_real = mask[query_len - 1]
    for row in range(query_len, aligned):
        assert torch.equal(mask[row], last_real), (
            f"padded row {row} differs from last real row {query_len - 1}"
        )


@pytest.mark.parametrize(
    "seq_lens",
    [
        pytest.param([(7, 256)], id="prefill_q7"),
        pytest.param([(1, 320)], id="decode_q1"),
        pytest.param([(40, 512)], id="prefill_q40"),
        # Unbucketed kv_lens, so build() appends fully-masked padded blocks
        # (given a table with headroom -- see max_num_blocks above): 65 -> 2
        # real blocks, already a bucket; 300 -> 5 real padded to 8; 513 -> 9
        # real padded to 16.
        pytest.param([(7, 65)], id="prefill_q7_padded_blocks"),
        pytest.param([(1, 300)], id="decode_q1_padded_blocks"),
        pytest.param([(40, 513)], id="prefill_q40_padded_blocks"),
    ],
)
def test_padded_mask_rows_are_not_fully_masked(default_vllm_config, seq_lens):
    """No mask row is fully masked: attn = tile_output / tile_sum would be NaN."""
    torch.set_default_device("cpu")
    metadata = _padded_mask_metadata(seq_lens, max_num_blocks=_num_blocks_buckets()[-1])
    mask = _seq_mask(metadata, 0)
    mask_min = torch.finfo(torch.float16).min

    open_per_row = (mask > mask_min).sum(dim=-1)
    assert (open_per_row > 0).all(), f"fully-masked row(s) at {(open_per_row == 0).nonzero()}"


def test_padded_mask_rows_isolated_across_sequences(default_vllm_config):
    """A packed batch's padded rows never take a neighbour's mask."""
    torch.set_default_device("cpu")
    seq_lens = [(7, 256), (33, 512), (1, 128)]
    metadata = _padded_mask_metadata(seq_lens)
    aligned = metadata.aligned_query_lens
    assert aligned[2] == 1
    assert aligned[0] > 1 and aligned[1] > 1

    for seq_idx, (query_len, _) in enumerate(seq_lens):
        mask = _seq_mask(metadata, seq_idx)
        assert mask.shape[0] == aligned[seq_idx]
        last_real = mask[query_len - 1]
        for row in range(query_len, aligned[seq_idx]):
            assert torch.equal(mask[row], last_real), (
                f"seq {seq_idx} padded row {row} does not match its own row {query_len - 1}"
            )


@pytest.mark.parametrize(
    "sliding_window",
    [pytest.param(None, id="full_attention"), pytest.param(128, id="sliding_window128")],
)
def test_per_sequence_masks_match_a_solo_build(default_vllm_config, monkeypatch, sliding_window):
    """Each sequence's mask must not depend on who else is in its batch."""
    monkeypatch.setenv("SPYRE_ATTN_QUERY_BUCKETS", "1,8,64,512")
    torch.set_default_device("cpu")
    seq_lens = [(7, 256), (33, 512), (1, 128), (40, 300)]
    # Headroom for the padded block counts, as a real engine's table has.
    table_width = _num_blocks_buckets()[-1]

    batched = _padded_mask_metadata(
        seq_lens, sliding_window=sliding_window, max_num_blocks=table_width
    )
    assert sorted(set(batched.aligned_query_lens)) == [1, 8, 64]

    for seq_idx, one in enumerate(seq_lens):
        solo = _padded_mask_metadata(
            [one], sliding_window=sliding_window, max_num_blocks=table_width
        )
        assert batched.aligned_query_lens[seq_idx] == solo.aligned_query_lens[0]
        assert torch.equal(_seq_mask(batched, seq_idx), _seq_mask(solo, 0))


def test_query_row_table_clamp_matches_mask_clamp(default_vllm_config):
    """The gather's row table and the mask clamp padded rows to the same row."""
    torch.set_default_device("cpu")
    seq_lens = [(7, 256), (33, 512)]
    metadata = _padded_mask_metadata(seq_lens)

    row_tables = _build_query_row_tables(metadata, torch.device("cpu"))
    starts = metadata.query_start_loc[:-1].tolist()

    for seq_idx, (query_len, _) in enumerate(seq_lens):
        aligned = metadata.aligned_query_lens[seq_idx]
        rows = row_tables[seq_idx][:aligned].tolist()
        expected = [starts[seq_idx] + min(q, query_len - 1) for q in range(aligned)]
        assert rows == expected, f"seq {seq_idx} row table {rows} != {expected}"
        assert row_tables[seq_idx].storage_offset() == 0


@pytest.mark.parametrize(
    "seq_lens",
    [
        pytest.param([(7, 256)], id="prefill_q7"),
        pytest.param([(33, 512)], id="prefill_q33"),
    ],
)
def test_sliding_window_padded_mask_rows_equal_last_real_row(default_vllm_config, seq_lens):
    """Same padded-row invariant on the sliding-window path (_build_single_tile)."""
    torch.set_default_device("cpu")
    query_len = seq_lens[0][0]
    metadata = _padded_mask_metadata(seq_lens, sliding_window=128)

    aligned = metadata.aligned_query_lens[0]
    mask = _seq_mask(metadata, 0)
    last_real = mask[query_len - 1]
    for row in range(query_len, aligned):
        assert torch.equal(mask[row], last_real), (
            f"padded row {row} differs from last real row {query_len - 1}"
        )


def test_sliding_window_block_skip_unaffected_by_clamp(default_vllm_config):
    """Clamping padded rows forward must not change which blocks stay active."""
    torch.set_default_device("cpu")
    block_size, window = 64, 128
    query_len, kv_len = 7, 512
    metadata = _padded_mask_metadata(
        [(query_len, kv_len)], block_size=block_size, sliding_window=window
    )

    context_len = kv_len - query_len
    first_active = max(0, context_len - window + 1) // block_size
    num_blocks = (kv_len + block_size - 1) // block_size
    real_active = list(range(first_active, num_blocks))
    assert metadata.active_block_indices is not None
    # Three pages, within the page range, so nothing is padded.
    assert metadata.active_block_indices[0] == real_active


def test_a_one_page_sliding_window_prefill_walks_two_pages(default_vllm_config):
    """A window's prefill takes the prefill floor too: one page would let its unused slots
    into the output. The second page repeats the first under a fully masked tile."""
    torch.set_default_device("cpu")
    metadata = _padded_mask_metadata([(7, 7)], block_size=64, sliding_window=128)

    assert metadata.active_block_indices == [[0] * MIN_PREFILL_PAGES]
    padded = metadata.attention_mask_stacks[0][1:]
    assert torch.equal(padded, torch.full_like(padded, torch.finfo(padded.dtype).min))


def test_sliding_window_mask_and_page_rows_share_active_block_order(default_vllm_config):
    """Mask row i and page-table row i describe the same active logical block."""
    torch.set_default_device("cpu")
    block_size, window = 64, 128
    query_len, kv_len = 1, 512
    num_blocks = kv_len // block_size
    # Physical pages deliberately run opposite to logical blocks, so accidentally
    # treating either row number as a page id cannot pass.
    block_table = torch.arange(100, 100 + num_blocks, dtype=torch.int32).flip(0).unsqueeze(0)
    metadata = _build_metadata(
        num_query_heads=8,
        num_kv_heads=2,
        head_size=64,
        block_size=block_size,
        seq_lens=torch.tensor([kv_len], dtype=torch.int32),
        query_start_loc=torch.tensor([0, query_len], dtype=torch.int32),
        block_table=block_table,
        slot_mapping=torch.tensor(
            [int(block_table[0, -1]) * block_size + block_size - 1], dtype=torch.int64
        ),
        sliding_window=window,
    )

    active = metadata.active_block_indices
    stacks = metadata.attention_mask_stacks
    tables = metadata.page_index_tables_cpu
    assert active is not None and stacks is not None and tables is not None
    assert active[0][0] > 0
    assert stacks[0].shape[0] == tables[0].shape[0] == len(active[0])

    mask_min = torch.finfo(stacks[0].dtype).min
    open_positions = []
    for row, logical_block in enumerate(active[0]):
        assert tables[0][row, 0] == block_table[0, logical_block]
        open_offsets = (stacks[0][row, 0] > mask_min).nonzero().flatten().tolist()
        open_positions.extend(logical_block * block_size + offset for offset in open_offsets)
    assert open_positions == list(range(kv_len - window, kv_len))


def _num_blocks_buckets(block_size: int = 64) -> list[int]:
    """The recorder's num_blocks buckets for the fixture's config."""
    from vllm.config import get_current_vllm_config

    vllm_config = get_current_vllm_config()
    vllm_config.cache_config.block_size = block_size
    return SpyreAttnBucketer(vllm_config).blocks_buckets()


@pytest.mark.parametrize("kv_len", [65, 256, 300, 1025])
def test_padded_num_blocks_lands_on_a_bucket(default_vllm_config, monkeypatch, kv_len):
    # A page range keeps each sequence's own page count, so test the bucketed path.
    use_static_pages(monkeypatch)
    torch.set_default_device("cpu")
    (expected,) = _num_blocks_buckets()

    metadata = _padded_mask_metadata([(1, kv_len)], max_num_blocks=expected)

    assert metadata.padded_num_blocks == [expected]
    assert metadata.attention_mask_stacks[0].shape[0] == expected
    # One table per sequence, sized to that sequence's own active-block count.
    assert [t.shape[0] for t in metadata.page_index_tables_cpu] == [expected]


def test_padded_tiles_are_finfo_min_and_prefix_is_unchanged(default_vllm_config, monkeypatch):
    """Padded blocks are exactly finfo.min; the real prefix is bit-identical
    regardless of how much headroom the block table has beyond the bucket
    build() actually pads to -- build() always pads to a bucket (no unpadded
    fallback), so both tables here must have at least that much headroom."""
    # A page range pads nothing, so test the bucketed path.
    use_static_pages(monkeypatch)
    torch.set_default_device("cpu")
    block_size = 64
    kv_len, query_len = 300, 32
    real_blocks = (kv_len + block_size - 1) // block_size
    buckets = _num_blocks_buckets()

    narrow = _padded_mask_metadata(
        [(query_len, kv_len)], block_size=block_size, max_num_blocks=buckets[-1]
    )
    assert narrow.padded_num_blocks[0] > real_blocks

    mask_min = torch.finfo(torch.float16).min
    for b in range(real_blocks, narrow.padded_num_blocks[0]):
        tile = narrow.attention_mask_stacks[0][b]
        assert torch.equal(tile, torch.full_like(tile, mask_min)), f"block {b} is not finfo.min"

    # The real prefix must be bit-identical regardless of extra table
    # headroom past the bucket build() actually uses.
    wide = _padded_mask_metadata(
        [(query_len, kv_len)], block_size=block_size, max_num_blocks=buckets[-1] * 2
    )
    assert wide.padded_num_blocks == narrow.padded_num_blocks
    for b in range(real_blocks):
        assert torch.equal(narrow.attention_mask_stacks[0][b], wide.attention_mask_stacks[0][b]), (
            f"real block {b} changed"
        )


@pytest.mark.parametrize("declare_pages", [False, True], ids=["bucketed", "declared"])
def test_zero_kv_len_stays_at_zero_blocks(default_vllm_config, monkeypatch, declare_pages):
    """Zero real blocks must not be padded: a fully-masked tile would divide by zero."""
    if not declare_pages:
        use_static_pages(monkeypatch)
    torch.set_default_device("cpu")
    metadata = _padded_mask_metadata([(1, 0), (1, 65)], max_num_blocks=_num_blocks_buckets()[-1])

    assert metadata.padded_num_blocks[0] == 0
    assert metadata.attention_mask_stacks[0].shape[0] == 0
    if not declare_pages:
        assert metadata.padded_num_blocks[1] == _num_blocks_buckets()[-1]


def test_sliding_window_is_left_unpadded(default_vllm_config):
    torch.set_default_device("cpu")
    metadata = _padded_mask_metadata(
        [(7, 300)], block_size=64, sliding_window=128, max_num_blocks=_num_blocks_buckets()[-1]
    )
    assert metadata.padded_num_blocks is None


def test_spyre_attn_write_index(default_vllm_config):
    """kv_write_index maps a slot to the row holding each of that token's heads."""
    from vllm.config import get_current_vllm_config

    block_size, num_kv_heads = 64, 4
    get_current_vllm_config().cache_config.block_size = block_size
    impl = SpyreAttentionImpl(num_heads=8, head_size=64, scale=1.0, num_kv_heads=num_kv_heads)

    slots = torch.tensor([0, 3, block_size, 5 * block_size + 63], dtype=torch.int64)
    per_head = impl.kv_write_index(slots, torch.device("cpu"))

    assert len(per_head) == num_kv_heads
    for h, rows in enumerate(per_head):
        assert rows.shape == slots.shape
        # Its own allocation, not a row of a [KV, T] tensor (torch-spyre#3851).
        assert rows.storage_offset() == 0
        for t, slot in enumerate(slots.tolist()):
            block, offset = divmod(slot, block_size)
            assert rows[t] == (block * num_kv_heads + h) * block_size + offset
    # Every destination distinct: two writes sharing a row would silently drop one.
    stacked = torch.stack(per_head)
    assert stacked.unique().numel() == stacked.numel()


def test_fp8_kv_cache_dtype(default_vllm_config):
    assert "fp8" in SpyreAttentionBackend.supported_kv_cache_dtypes

    impl = SpyreAttentionImpl(
        num_heads=8, head_size=128, scale=1.0, num_kv_heads=2, kv_cache_dtype="fp8"
    )
    assert impl.kv_cache_fp8
    # A float8 stick is 128 elements wide.
    with pytest.raises(ValueError, match="head_size % 128"):
        SpyreAttentionImpl(
            num_heads=8, head_size=64, scale=1.0, num_kv_heads=2, kv_cache_dtype="fp8"
        )


def test_encoder_layers_ignore_an_fp8_cache_dtype(default_vllm_config):
    """Upstream hands encoder layers the engine's cache dtype, but they keep no cache."""
    from vllm.v1.attention.backend import AttentionType

    from spyre_inference.v1.attention.backends.spyre_encoder_attn import (
        SpyreEncoderAttentionImpl,
    )

    impl = SpyreEncoderAttentionImpl(
        num_heads=8,
        head_size=64,
        scale=1.0,
        num_kv_heads=2,
        kv_cache_dtype="fp8",
        attn_type=AttentionType.ENCODER_ONLY,
    )
    assert not impl.kv_cache_fp8


def test_fp8_kv_scales_mirror_the_layer_floats(default_vllm_config):
    impl = SpyreAttentionImpl(
        num_heads=8, head_size=128, scale=1.0, num_kv_heads=2, kv_cache_dtype="fp8"
    )
    layer = Mock(_k_scale_float=0.25, _v_scale_float=0.5)
    impl.prepare_kv_scales(layer)
    assert impl._kernel_kv_scales() == (0.25, 0.5)
    assert impl._read_scales() == (0.25, 0.5)
    # A model-dtype cache passes v_scale=None, so its kernels trace as before.
    plain = SpyreAttentionImpl(num_heads=8, head_size=128, scale=1.0, num_kv_heads=2)
    plain.prepare_kv_scales(layer)
    assert plain._kernel_kv_scales() == (None, None)
    assert plain._read_scales() == (1.0, None)


def test_fp8_quantize_saturates():
    """The float8 cast maps an overflow to NaN; the store must clamp first."""
    x = torch.tensor([1e4, -1e4, 3.0], dtype=DTYPE)
    stored = quantize_kv(x, 0.05, torch.float8_e4m3fn)
    assert stored.float().tolist() == [448.0, -448.0, 60.0]


def _fp8_pages(num_pages, num_kv_heads, block_size, head_size, k_scale, v_scale):
    """Random head-major pages stored as float8, and the model-dtype pages they decode to."""
    k = (torch.randn(num_pages, num_kv_heads, block_size, head_size) * 3).to(DTYPE)
    v = torch.randn(num_pages, num_kv_heads, block_size, head_size).to(DTYPE)
    k8 = quantize_kv(k, k_scale, torch.float8_e4m3fn)
    v8 = quantize_kv(v, v_scale, torch.float8_e4m3fn)
    return (
        k8,
        v8,
        (k8.float() * k_scale).to(DTYPE),
        (v8.float() * v_scale).to(DTYPE),
    )


def _fp8_layer(k_scale, v_scale, **attrs):
    """An fp8-cache attention layer whose upstream-resolved scales are (k_scale, v_scale)."""
    from vllm.model_executor.layers.attention.attention import Attention

    layer = Mock(spec=Attention)
    layer.impl = SpyreAttentionImpl(
        num_heads=8, head_size=128, scale=1.0, num_kv_heads=2, kv_cache_dtype="fp8"
    )
    layer._k_scale_float, layer._v_scale_float = k_scale, v_scale
    layer.kv_sharing_target_layer_name = None
    for name, value in attrs.items():
        setattr(layer, name, value)
    return layer


def _resolve(layers, static_forward_context=None):
    from spyre_inference.v1.worker.model_load import resolve_kv_scales

    model = Mock(modules=Mock(return_value=layers))
    return resolve_kv_scales(model, static_forward_context or {})


def _warnings(monkeypatch):
    from spyre_inference.v1.worker import model_load

    warnings = []
    monkeypatch.setattr(model_load.logger, "warning_once", lambda msg, *args: warnings.append(msg))
    return warnings


def test_distinct_kv_scales_warn_about_warmup(default_vllm_config, monkeypatch):
    """Each distinct (k_scale, v_scale) pair is its own compile, so startup says so."""
    first, other = _fp8_layer(0.25, 0.5), _fp8_layer(0.25, 0.5)
    warnings = _warnings(monkeypatch)

    _resolve([first, other])
    assert warnings == [], "one shared pair compiles once"
    other._k_scale_float = 0.125
    _resolve([first, other])
    assert len(warnings) == 1 and "distinct" in warnings[0]


def test_per_head_kv_scales_warn(default_vllm_config, monkeypatch):
    """Upstream reduces a per-head scheme to its max scale; the cache cannot do better."""
    layer = _fp8_layer(0.25, 0.5, _k_scale=torch.tensor([0.25, 0.025]))
    warnings = _warnings(monkeypatch)

    _resolve([layer])

    assert layer.impl._kernel_kv_scales() == (0.25, 0.5)
    assert len(warnings) == 1 and "per-head" in warnings[0]


def test_kv_sharing_layer_reads_with_its_target_scales(default_vllm_config, monkeypatch):
    """A layer reading another's cache dequantizes with the scales that cache was written at."""
    target = _fp8_layer(0.05, 0.02)
    # A sharing layer stores nothing, so a calibrated checkpoint leaves its own at 1.0.
    reader = _fp8_layer(1.0, 1.0, kv_sharing_target_layer_name="layers.0.attn")
    _resolve([reader, target], {"layers.0.attn": target})

    assert reader.impl._kernel_kv_scales() == (0.05, 0.02)


def test_kv_sharing_layer_and_target_must_agree_on_fp8(default_vllm_config, monkeypatch):
    """A reader whose target skipped fp8 through kv_cache_dtype_skip_layers would decode
    fp16 pages as fp8, so it fails at load and names the setting."""
    target = _fp8_layer(1.0, 1.0)
    target.impl.kv_cache_fp8 = False
    reader = _fp8_layer(
        1.0, 1.0, layer_name="layers.1.attn", kv_sharing_target_layer_name="layers.0.attn"
    )
    with pytest.raises(ValueError, match="kv_cache_dtype_skip_layers"):
        _resolve([reader, target], {"layers.0.attn": target})


def test_reload_weights_refreshes_the_kv_scales(default_vllm_config, monkeypatch):
    """A reload passes its arguments through, re-reads the scales, and re-warms only on a
    change, so an armed compile guard never sees the new scales mid-request."""
    import contextlib
    from types import SimpleNamespace

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from spyre_inference.v1.worker import compile_guard
    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2

    layer = _fp8_layer(0.25, 0.5)
    runner = object.__new__(SpyreModelRunnerV2)
    monkeypatch.setattr(runner, "get_model", lambda: Mock(modules=Mock(return_value=[layer])))
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    _resolve([layer])
    calls, warmups, allowed = [], [], []
    new_k_scale = 0.25

    @contextlib.contextmanager
    def allow_compile(reason):
        allowed.append(True)
        yield
        allowed.pop()

    def reprocess(self, *args, **kwargs):
        calls.append((args, kwargs))
        layer._k_scale_float = new_k_scale

    monkeypatch.setattr(GPUModelRunner, "reload_weights", reprocess)
    monkeypatch.setattr(compile_guard, "allow_compile", allow_compile)
    monkeypatch.setattr(runner, "warming_up_model", lambda: warmups.append(bool(allowed)))

    runner.reload_weights(weights_path="/ckpt", is_checkpoint_format=False)
    assert calls == [((), {"weights_path": "/ckpt", "is_checkpoint_format": False})]
    assert warmups == [], "unchanged scales leave every graph valid"

    new_k_scale = 0.125
    runner.reload_weights()
    assert layer.impl._kernel_kv_scales() == (0.125, 0.5)
    assert warmups == [True], "a change re-warms once, with the compile guard suspended"


def _prefill_case(num_blocks: int, page_group: int, soft_cap: float, sinks: bool = False):
    kv, qpk, d, block, query_len = 2, 2, 16, 16, 7
    set_random_seed(0)
    # Non-contiguous page ids: a grouped gather must follow the table, not a range.
    page_table = torch.zeros(num_blocks, INT32_ELEMS_PER_STICK, dtype=torch.int32)
    page_table[:, 0] = (torch.arange(num_blocks) * 3 + 1) % (num_blocks + 2)
    mask_stack = torch.zeros(num_blocks, query_len, block)
    mask_stack[-1, :, block // 2 :] = torch.finfo(torch.float32).min
    return dict(
        query=torch.randn(query_len + 1, kv * qpk, d),
        query_row_index=torch.arange(query_len, dtype=torch.int32),
        k_pages=torch.randn(num_blocks + 2, kv, block, d),
        v_pages=torch.randn(num_blocks + 2, kv, block, d),
        page_index_table=page_table,
        mask_stack=mask_stack,
        scale=d**-0.5,
        num_blocks=num_blocks,
        padded_query_len=query_len,
        num_heads=kv * qpk,
        num_kv_heads=kv,
        head_size=d,
        logits_soft_cap=soft_cap,
        sinks=torch.randn(kv, qpk, 1) if sinks else None,
        page_group=page_group,
    )


@pytest.mark.parametrize("for_each_tile", [False, True], ids=["loop", "for_each_tile"])
@pytest.mark.parametrize("page_group", [2, 4, 8])
def test_prefill_page_group_matches_one_page_per_update(monkeypatch, page_group, for_each_tile):
    """Grouping reassociates the online softmax, so the result must not move."""
    if not for_each_tile:
        use_python_for_each_tile(monkeypatch)
    torch.set_default_device("cpu")
    for soft_cap, sinks in ((0.0, False), (30.0, False), (0.0, True)):
        expected = page_attn_prefill_kernel(**_prefill_case(8, 1, soft_cap, sinks))
        actual = page_attn_prefill_kernel(**_prefill_case(8, page_group, soft_cap, sinks))
        assert actual.shape == expected.shape
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "num_blocks,num_heads,head_size,expected",
    [
        (4, 8, 128, 1),
        (8, 8, 128, 2),
        (16, 8, 128, 4),
        (32, 8, 128, 8),
        (256, 8, 128, 8),
        (13, 8, 128, 1),
        # A sliding window's block count: gemma-4-26B at TP4, window 1024, 1024-row query.
        (17, 4, 256, 1),
        (18, 8, 128, 2),
        (256, 4, 256, 8),
        (256, 16, 128, 1),
        (256, 32, 128, 1),
        (256, 4, 512, 1),
    ],
)
def test_prefill_page_group_selection(num_blocks, num_heads, head_size, expected):
    assert _prefill_page_group(num_blocks, num_heads, head_size) == expected


def test_prefill_page_group_divides_every_block_count():
    """The kernel rejects a group that does not divide num_blocks, and a sliding window's
    block count is not a bucket, so every count must get a divisor."""
    for num_blocks in range(1, 1025):
        assert num_blocks % _prefill_page_group(num_blocks, 8, 128) == 0, num_blocks


@pytest.mark.parametrize(
    "granularity, num_heads, head_size, expected",
    [(8, 8, 128, 8), (1, 8, 128, 1), (8, 16, 128, 1)],
)
def test_prefill_page_group_for_range_divides_the_granularity(
    granularity, num_heads, head_size, expected
):
    page_range = {"min": 16, "max": 256, "granularity": granularity}
    assert _prefill_page_group_for_range(page_range, num_heads, head_size) == expected


def test_prefill_page_group_must_divide_num_blocks():
    torch.set_default_device("cpu")
    with pytest.raises(ValueError, match="positive divisor"):
        page_attn_prefill_kernel(**_prefill_case(6, 4, 0.0))


def test_prefill_page_group_keeps_the_group_as_a_batch_axis(monkeypatch):
    """No traced tensor merges the group into the token axis; one K/V gather per group."""
    from torch.fx.experimental.proxy_tensor import make_fx

    use_python_for_each_tile(monkeypatch)
    torch.set_default_device("cpu")
    page_group, num_blocks, block_size = 4, 8, 16
    case = _prefill_case(num_blocks, page_group, 0.0)
    names = [k for k, v in case.items() if isinstance(v, torch.Tensor)]
    rest = {k: v for k, v in case.items() if k not in names}
    traced = make_fx(lambda *a: page_attn_prefill_kernel(**dict(zip(names, a)), **rest))(
        *(case[k] for k in names)
    )

    merged = page_group * block_size
    for node in traced.graph.nodes:
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor):
            assert merged not in tuple(value.shape), f"{node.format_node()} merged the group axis"
    gathers = [n for n in traced.graph.nodes if "index_select" in str(n.target)]
    assert len(gathers) == 2 * (num_blocks // page_group) + 1


def test_fp8_prefill_reads_match_the_dequantized_cache(monkeypatch):
    """A float8 cache read through the scales equals the model-dtype read of its values."""

    use_python_for_each_tile(monkeypatch)
    set_random_seed(0)
    num_kv_heads, qpk, head_size, block_size, num_blocks, padded_q = 2, 4, 128, 64, 3, 4
    num_heads = num_kv_heads * qpk
    k_scale, v_scale = 0.05, 0.02
    k8, v8, k_dq, v_dq = _fp8_pages(6, num_kv_heads, block_size, head_size, k_scale, v_scale)

    query = torch.randn(padded_q, num_heads, head_size).to(DTYPE)
    rows = torch.arange(padded_q, dtype=torch.int32)
    index_table = torch.zeros(num_blocks, INT32_ELEMS_PER_STICK, dtype=torch.int32)
    index_table[:, 0] = torch.tensor([4, 1, 3])
    mask = torch.zeros(num_blocks, padded_q, block_size, dtype=DTYPE)
    mask[-1, :, 40:] = float("-inf")
    common = dict(
        query=query,
        query_row_index=rows,
        page_index_table=index_table,
        mask_stack=mask,
        num_blocks=num_blocks,
        padded_query_len=padded_q,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
    )
    scale = head_size**-0.5

    got = page_attn_prefill_kernel(
        **common, k_pages=k8, v_pages=v8, scale=scale * k_scale, v_scale=v_scale
    )
    want = page_attn_prefill_kernel(**common, k_pages=k_dq, v_pages=v_dq, scale=scale)
    torch.testing.assert_close(got, want, atol=1e-2, rtol=1e-2)


def test_fp8_decode_batch_reads_match_the_dequantized_cache(monkeypatch):
    use_python_for_each_tile(monkeypatch)
    set_random_seed(0)
    num_kv_heads, qpk, head_size, block_size = 2, 4, 128, 64
    num_seqs, bpc, num_chunks = 2, 2, 3
    k_scale, v_scale = 0.05, 0.02
    k8, v8, k_dq, v_dq = _fp8_pages(6, num_kv_heads, block_size, head_size, k_scale, v_scale)

    query = torch.randn(num_seqs, num_kv_heads * qpk, head_size).to(DTYPE)
    rep_row_ids = torch.arange(num_seqs, dtype=torch.int64).repeat(bpc)
    page_ids = torch.randint(0, 6, (num_chunks * bpc, num_seqs), dtype=torch.int64)
    mask = torch.zeros(num_chunks * bpc, num_seqs, 1, 1, block_size, dtype=DTYPE)
    mask[-1, ..., 32:] = float("-inf")
    page_ids, mask = split_by_chunk(page_ids, mask, bpc)
    scale = head_size**-0.5
    common = dict(
        query=query,
        rep_row_ids=rep_row_ids,
        chunk_page_ids=page_ids,
        mask_by_chunk=mask,
        num_seqs=num_seqs,
        blocks_per_chunk=bpc,
        num_kv_heads=num_kv_heads,
        num_queries_per_kv=qpk,
        block_size=block_size,
        head_size=head_size,
        entry_local=page_ids.shape[0] > 1,
    )

    got = batched_decode_kernel(
        **common, k_pages=k8, v_pages=v8, scale=scale * k_scale, v_scale=v_scale
    )
    want = batched_decode_kernel(**common, k_pages=k_dq, v_pages=v_dq, scale=scale)
    torch.testing.assert_close(got, want, atol=1e-2, rtol=1e-2)


_SLOT_CASES = [
    # One token is the decode shape and its own failure mode: a fused-QKV source at
    # T == 1 is flagged contiguous at a nonzero offset, which the kernel works around.
    ("single_token", [2], [17]),
    ("single_block", [0, 0, 0], [0, 1, 63]),
    ("across_blocks", [0, 2, 5], [7, 0, 63]),
    ("repeat_block", [3, 3, 3, 1], [0, 31, 63, 5]),
]


@pytest.mark.parametrize(
    "configure_device",
    [pytest.param("spyre", id="device_spyre")],
    indirect=True,
)
@pytest.mark.parametrize(
    "label,block_indices,block_offsets", _SLOT_CASES, ids=[c[0] for c in _SLOT_CASES]
)
@pytest.mark.parametrize("source_layout", ["contiguous", "qkv_split"])
def test_spyre_attn_scatter(
    default_vllm_config, configure_device, label, block_indices, block_offsets, source_layout
):
    """The store writes exactly the mapped rows and leaves every other row zero.

    Zero rather than a sentinel fill: the fill would go through this same store.
    """
    import warnings

    from spyre_testing_plugin.attn_helpers import _fused_qkv_kv_views
    from torch_spyre.ops.fallbacks import FallbackWarning
    from vllm.config import get_current_vllm_config

    set_random_seed(0)
    num_tokens = len(block_indices)
    num_kv_heads, head_size, block_size = 8, 128, 64
    num_blocks = max(block_indices) + 1
    cache_device = torch.device(configure_device)
    slots = torch.tensor(
        [b * block_size + o for b, o in zip(block_indices, block_offsets)], dtype=torch.int64
    )

    key = torch.randn(num_tokens, num_kv_heads, head_size, dtype=DTYPE)
    value = torch.randn(num_tokens, num_kv_heads, head_size, dtype=DTYPE)

    get_current_vllm_config().cache_config.block_size = block_size
    impl = SpyreAttentionImpl(
        num_heads=num_kv_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
    )

    k_actual, v_actual = _fresh_pages(num_blocks, num_kv_heads, block_size, head_size, cache_device)
    kv_cache = SpyrePagedKVCache(k_pages=k_actual, v_pages=v_actual)

    k_expected = torch.zeros((num_blocks, num_kv_heads, block_size, head_size), dtype=DTYPE)
    v_expected = k_expected.clone()
    for t, (block, offset) in enumerate(zip(block_indices, block_offsets)):
        k_expected[block, :, offset] = key[t]
        v_expected[block, :, offset] = value[t]

    if source_layout == "qkv_split":
        query = torch.randn(num_tokens, num_kv_heads, head_size, dtype=DTYPE)
        key_src, value_src = _fused_qkv_kv_views(query, key, value, cache_device)
    else:
        key_src, value_src = convert(key, cache_device), convert(value, cache_device)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FallbackWarning)
        _write(impl, kv_cache, key_src, value_src, slots, cache_device)

    fallback_msgs = [str(w.message) for w in caught if issubclass(w.category, FallbackWarning)]
    assert not any("index_copy" in m for m in fallback_msgs), (
        f"the head-major KV scatter fell back to CPU: {fallback_msgs}"
    )

    torch.testing.assert_close(k_actual.to("cpu"), k_expected, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(v_actual.to("cpu"), v_expected, atol=1e-2, rtol=1e-2)

    del k_actual, v_actual, kv_cache
    gc.collect()


@pytest.mark.parametrize("num_kv_heads", [1, 4, 8])
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_store_fuses_to_one_kernel(default_vllm_config, num_kv_heads, configure_device):
    """A partial fusion would leave the V writes and later heads outside the returned K
    view ``attn_layer`` orders the read against: a race, not a slowdown."""
    import torch._inductor.metrics as inductor_metrics

    set_random_seed(0)
    block_size, head_size, num_blocks, num_tokens = 64, 128, 32, 8
    cache_device = torch.device(configure_device)

    k_pages, v_pages = _fresh_pages(num_blocks, num_kv_heads, block_size, head_size, cache_device)
    key = convert(torch.randn(num_tokens, num_kv_heads, head_size, dtype=DTYPE), cache_device)
    value = convert(torch.randn(num_tokens, num_kv_heads, head_size, dtype=DTYPE), cache_device)
    slots = torch.arange(num_tokens, dtype=torch.int64)
    base = torch.div(slots, block_size, rounding_mode="floor") * num_kv_heads * block_size
    rows = [
        convert(base + slots % block_size + h * block_size, cache_device)
        for h in range(num_kv_heads)
    ]

    # Its own compile, so the count covers this store alone rather than an artifact a
    # previous test already built.
    torch._dynamo.reset()
    store = torch.compile(reshape_and_cache_kernel, dynamic=False)
    inductor_metrics.reset()
    store(key, value, k_pages.view(-1, head_size), v_pages.view(-1, head_size), rows)

    assert inductor_metrics.generated_kernel_count == 1, (
        f"the head-major store lowered to {inductor_metrics.generated_kernel_count} kernels "
        f"at num_kv_heads={num_kv_heads}; only a fully fused store keeps the returned K "
        "view a dependency for every write"
    )

    del k_pages, v_pages
    gc.collect()
    torch._dynamo.reset()


@pytest.mark.parametrize("seq_lens", _SHAPES)
# Unit scales are a checkpoint without a kv_cache_scheme; the others a calibrated one.
@pytest.mark.parametrize("kv_scales", [(1.0, 1.0), (0.05, 0.02)], ids=["unit", "scaled"])
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_fp8_kv_cache(
    default_vllm_config, seq_lens, kv_scales, configure_compilation, configure_device
):
    _run_spyre_attn_test(
        seq_lens=seq_lens,
        block_size=128,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        kv_cache_dtype="fp8",
        kv_scales=kv_scales,
    )


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_dispatches_by_query_width(
    default_vllm_config, monkeypatch, configure_compilation, configure_device
):
    """A decode row takes the batched kernel and a wider query the per-sequence one."""

    called = []

    def spy(name, fn):
        def wrapper(*args, **kwargs):
            called.append(name)
            return fn(*args, **kwargs)

        return wrapper

    # Patched before the impl is built: __init__ reads these globals into the impl.
    monkeypatch.setattr(
        spyre_attn,
        "_batched_decode_compiled",
        spy("batched", spyre_attn._batched_decode_compiled),
    )
    monkeypatch.setattr(
        spyre_attn,
        "_page_attn_prefill_compiled",
        spy("prefill", spyre_attn._page_attn_prefill_compiled),
    )

    _run_spyre_attn_test(
        seq_lens=[(1, 300), (64, 200)],
        block_size=128,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
    )

    assert sorted(called) == ["batched", "prefill"], called


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_one_kernel_serves_every_page_count(
    default_vllm_config,
    monkeypatch,
    configure_compilation,
    configure_device,
):
    """One compiled prefill kernel serves every page count up to max_model_len, one page
    included, and matches the reference."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    from torch_spyre._inductor import config as ts_config

    walked: set[int] = set()
    run = SpyreAttentionImpl._run_page_attn

    def recording(self, query, row_table, k_pages, v_pages, index_table, *args):
        walked.add(index_table.shape[0])
        return run(self, query, row_table, k_pages, v_pages, index_table, *args)

    monkeypatch.setattr(SpyreAttentionImpl, "_run_page_attn", recording)
    # The fixture's max_model_len 2048 at block size 128 gives a range of 1 to 16 pages. The
    # kernel compiles at 16, as in warmup, and is reused at smaller counts, which prefill
    # rounds up to 8.
    query_len = 64
    kernel_code = spyre_attn.page_attn_prefill.__code__
    # Restores the MIN_RESERVED_DIM_SIZE the bucketer sets. Not monkeypatch: its undo deletes a
    # config-module entry, hiding it for later tests.
    with ts_config.patch(min_reserved_dim_size=8):
        for kv_len in (2048, query_len + 10, 300, 1000):
            _run_spyre_attn_test(
                seq_lens=[(query_len, kv_len)],
                block_size=128,
                sliding_window=None,
                configure_compilation=configure_compilation,
                configure_device=configure_device,
                # 8 x 128 query heads keep prefill page grouping eligible.
                num_query_heads=8,
                num_kv_heads=2,
            )
            assert len(_debug_get_cache_entry_list(kernel_code)) == 1, f"recompiled at {kv_len=}"
    assert walked == {16, 8}


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_ungrouped_prefill_walks_its_own_page_count(
    default_vllm_config,
    monkeypatch,
    configure_compilation,
    configure_device,
):
    """An ungrouped prefill walks its own page count, floored at two, on one compiled kernel."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    from torch_spyre._inductor import config as ts_config

    walked: set[int] = set()
    run = SpyreAttentionImpl._run_page_attn

    def recording(self, query, row_table, k_pages, v_pages, index_table, *args):
        walked.add(index_table.shape[0])
        return run(self, query, row_table, k_pages, v_pages, index_table, *args)

    monkeypatch.setattr(SpyreAttentionImpl, "_run_page_attn", recording)
    query_len = 64
    kernel_code = spyre_attn.page_attn_prefill.__code__
    # Restores the MIN_RESERVED_DIM_SIZE the bucketer sets. Not monkeypatch: its undo deletes a
    # config-module entry, hiding it for later tests.
    with ts_config.patch(min_reserved_dim_size=8):
        for kv_len in (2048, query_len + 10, 300, 1000):
            _run_spyre_attn_test(
                seq_lens=[(query_len, kv_len)],
                block_size=128,
                sliding_window=None,
                configure_compilation=configure_compilation,
                configure_device=configure_device,
                # 32 x 128 query heads are too wide for prefill page grouping.
                num_query_heads=32,
                num_kv_heads=8,
            )
            assert len(_debug_get_cache_entry_list(kernel_code)) == 1, f"recompiled at {kv_len=}"
    # 16 pages for 2048, the two-page floor for one page, then 3 and 8 pages of their own.
    assert walked == {16, 2, 3, 8}, walked


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_one_sliding_window_kernel_serves_every_page_count(
    default_vllm_config,
    monkeypatch,
    configure_compilation,
    configure_device,
):
    """A window's prefill kernel, compiled at the end of its page range as warmup records
    it, serves every page count the window walks below that, and matches the reference."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    from torch_spyre._inductor import config as ts_config
    from vllm.config import get_current_vllm_config

    # A 256-token window and 64-token queries span up to 4 of the 128-token pages, which the
    # first kv_len walks.
    get_current_vllm_config().scheduler_config.max_num_batched_tokens = 64
    walked: list[int] = []
    run = SpyreAttentionImpl._run_page_attn

    def recording(self, query, row_table, k_pages, v_pages, index_table, *args):
        walked.append(index_table.shape[0])
        return run(self, query, row_table, k_pages, v_pages, index_table, *args)

    monkeypatch.setattr(SpyreAttentionImpl, "_run_page_attn", recording)
    kernel_code = spyre_attn.page_attn_prefill.__code__
    # Restores the MIN_RESERVED_DIM_SIZE the bucketer sets. Not monkeypatch: its undo deletes a
    # config-module entry, hiding it for later tests.
    with ts_config.patch(min_reserved_dim_size=8):
        for kv_len in (419, 2048, 100):
            _run_spyre_attn_test(
                seq_lens=[(64, kv_len)],
                block_size=128,
                sliding_window=256,
                configure_compilation=configure_compilation,
                configure_device=configure_device,
                num_query_heads=8,
                num_kv_heads=2,
            )
            assert len(_debug_get_cache_entry_list(kernel_code)) == 1, f"recompiled at {kv_len=}"
    assert walked == [4, 3, 2]


@pytest.mark.parametrize(
    ("seq_len", "walked", "num_kv_heads"),
    [((7, 7), [2], 2), ((1, 11), [], 2), ((1, 11), [], 1)],
    ids=["prefill", "decode", "decode_one_kv_head"],
)
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_one_page_masks_stale_slots(
    default_vllm_config,
    monkeypatch,
    seq_len,
    walked,
    num_kv_heads,
    configure_compilation,
    configure_device,
):
    """At a max_model_len of two pages prefill takes the per-sequence page range. A one-page
    sequence must still mask its page's stale slots: prefill covers two pages, and decode
    runs batched, with one KV head too (tests/e2e/test_kv_cache_determinism.py)."""
    from vllm.config import get_current_vllm_config

    get_current_vllm_config().model_config.max_model_len = 2 * 128
    pages: list[int] = []
    run = SpyreAttentionImpl._run_page_attn

    def recording(self, query, row_table, k_pages, v_pages, index_table, *args):
        pages.append(index_table.shape[0])
        return run(self, query, row_table, k_pages, v_pages, index_table, *args)

    monkeypatch.setattr(SpyreAttentionImpl, "_run_page_attn", recording)
    _run_spyre_attn_test(
        seq_lens=[seq_len],
        block_size=128,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        num_query_heads=8,
        num_kv_heads=num_kv_heads,
        stale_cache=True,
    )
    assert pages == walked, pages


# Which batched decode kernels a decode batch of up to 32 sequences runs on.
_BATCHED_DECODE_KERNELS = ["per_bucket", "shared_slots"]


def _use_batched_decode_kernels(monkeypatch, kernels: str) -> None:
    """The chunk counts below assume 32 block slots per chunk, so the shared-slot kernels take
    32 here; ``test_spyre_attn_narrow_kv_row_shares_64_slots_and_matches_reference`` covers 64."""
    monkeypatch.setattr(
        spyre_attn_bucketer,
        "shared_block_slots",
        lambda *args, **kwargs: 32,
    )
    if kernels == "per_bucket":
        use_per_bucket_decode(monkeypatch)


@pytest.mark.parametrize(
    ("num_seqs", "num_kv_heads"), [(8, 2), (32, 2), (32, 1)], ids=["8", "32", "32_one_kv_head"]
)
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
@pytest.mark.parametrize("kernels", _BATCHED_DECODE_KERNELS)
def test_spyre_attn_one_chunk_batched_decode_masks_stale_slots(
    default_vllm_config,
    monkeypatch,
    num_seqs,
    num_kv_heads,
    configure_compilation,
    configure_device,
    kernels,
):
    """Batched decode at one chunk of its dynamic chunk count masks its pages' stale slots too,
    on the per-bucket kernel and on the shared-slot one. At 32 sequences a per-bucket chunk is
    a single page of each, with one KV head too."""
    _use_batched_decode_kernels(monkeypatch, kernels)
    chunks: list[tuple[int, bool]] = []
    run = SpyreAttentionImpl._run_batched_decode

    def recording(
        self,
        query_dev,
        rep_row_ids,
        k_pages,
        v_pages,
        chunk_page_ids,
        mask_by_chunk,
        chunk_range,
        *args,
    ):
        chunks.append((chunk_page_ids.shape[0], chunk_range is not None))
        return run(
            self,
            query_dev,
            rep_row_ids,
            k_pages,
            v_pages,
            chunk_page_ids,
            mask_by_chunk,
            chunk_range,
            *args,
        )

    monkeypatch.setattr(SpyreAttentionImpl, "_run_batched_decode", recording)
    _run_spyre_attn_test(
        seq_lens=[(1, 100)] * num_seqs,
        block_size=128,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        num_query_heads=8,
        num_kv_heads=num_kv_heads,
        stale_cache=True,
    )
    assert chunks == [(1, True)], chunks


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
@pytest.mark.parametrize("kernels", _BATCHED_DECODE_KERNELS)
def test_spyre_attn_one_batched_kernel_serves_every_chunk_count(
    default_vllm_config,
    monkeypatch,
    batched_decode_calls,
    configure_compilation,
    configure_device,
    kernels,
):
    """Every decode batch runs one compiled kernel, at every chunk count from one up to
    max_model_len and for ragged batches too, and matches the reference."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    from torch_spyre._C import get_reserved_dims
    from torch_spyre._inductor import config as ts_config

    chunk_counts: list[int] = []
    run = SpyreAttentionImpl._run_batched_decode

    def recording(self, query_dev, rep_row_ids, k_pages, v_pages, chunk_page_ids, *args):
        assert get_reserved_dims(chunk_page_ids), "the chunk count is not dynamic"
        chunk_counts.append(chunk_page_ids.shape[0])
        return run(self, query_dev, rep_row_ids, k_pages, v_pages, chunk_page_ids, *args)

    monkeypatch.setattr(SpyreAttentionImpl, "_run_batched_decode", recording)
    _use_batched_decode_kernels(monkeypatch, kernels)
    # The fixture's max_model_len 2048 at block size 128 is 16 pages. At eight sequences a
    # chunk holds 4 pages of each, so the kernel runs 1 to 4 chunks: compiled at 4, then
    # reused at the others. The shared-slot kernel splits these batches into 1 to 4 chunks
    # too.
    kernel_code = spyre_attn.batched_decode.__code__
    # Restores the limits the bucketer sets. Not monkeypatch: its undo deletes a
    # config-module entry, hiding it for later tests.
    with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
        for seq_lens in (
            [(1, 2048)] * 8,
            [(1, 100)] * 8,
            [(1, 500 - 50 * i) for i in range(8)],
            [(1, 600)] * 8,
            [(1, 1100 - 60 * i) for i in range(8)],
            [(1, 1600), (1, 520)] * 4,
        ):
            batched_decode_calls.clear()
            _run_spyre_attn_test(
                seq_lens=seq_lens,
                block_size=128,
                sliding_window=None,
                configure_compilation=configure_compilation,
                configure_device=configure_device,
                num_query_heads=8,
                num_kv_heads=2,
            )
            assert batched_decode_calls, "the batch fell back to the per-seq loop"
            assert len(_debug_get_cache_entry_list(kernel_code)) == 1, f"recompiled at {seq_lens}"
    assert set(chunk_counts) == {1, 2, 3, 4}, chunk_counts


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_one_sliding_window_batched_kernel_serves_every_chunk_count(
    default_vllm_config,
    monkeypatch,
    batched_decode_calls,
    configure_compilation,
    configure_device,
):
    """A window's shared-slot decode kernel, compiled at the end of its chunk range as
    warmup records it, serves every chunk count below that, and matches the reference."""
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    from torch_spyre._C import get_reserved_dims
    from torch_spyre._inductor import config as ts_config

    chunk_counts: list[int] = []
    run = SpyreAttentionImpl._run_batched_decode

    def recording(self, query_dev, rep_row_ids, k_pages, v_pages, chunk_page_ids, *args):
        assert get_reserved_dims(chunk_page_ids), "the chunk count is not dynamic"
        chunk_counts.append(chunk_page_ids.shape[0])
        return run(self, query_dev, rep_row_ids, k_pages, v_pages, chunk_page_ids, *args)

    monkeypatch.setattr(SpyreAttentionImpl, "_run_batched_decode", recording)
    _use_batched_decode_kernels(monkeypatch, "shared_slots")
    # A 1024-token window touches up to 9 of the 128-token pages: 3 chunks at eight
    # sequences of 3 shared slots each, which the first batch walks.
    kernel_code = spyre_attn.batched_decode.__code__
    # Restores the limits the bucketer sets. Not monkeypatch: its undo deletes a
    # config-module entry, hiding it for later tests.
    with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
        for kv_len in (1100, 2048, 100):
            batched_decode_calls.clear()
            _run_spyre_attn_test(
                seq_lens=[(1, kv_len)] * 8,
                block_size=128,
                sliding_window=1024,
                configure_compilation=configure_compilation,
                configure_device=configure_device,
                num_query_heads=8,
                num_kv_heads=2,
            )
            assert batched_decode_calls, "the batch fell back to the per-seq loop"
            assert len(_debug_get_cache_entry_list(kernel_code)) == 1, f"recompiled at {kv_len=}"
    assert chunk_counts == [3, 2, 1], chunk_counts


@pytest.mark.parametrize(
    ("seq_lens", "use_sinks", "token_budget"),
    [
        pytest.param([(1, 7000), (1, 200), (1, 200), (1, 200)], False, None, id="long_and_shorts"),
        # Long enough to stay two groups when the chunk count is dynamic, which makes one
        # batch cheaper than it is with buckets.
        pytest.param([(1, 8000), (1, 4000), (1, 1000), (1, 300)], False, None, id="graded"),
        pytest.param(
            [(1, 7000), (1, 200), (1, 200), (1, 200), (64, 300)], False, None, id="with_prefill"
        ),
        # Sinks barely move the 7000-token row, so the short group is what catches a miss.
        pytest.param(
            [(1, 7000), (1, 200), (1, 200), (1, 200)], True, None, id="long_and_shorts_sinks"
        ),
        # Decodes fill the budget: one spare staging row, and the short group pads by three.
        pytest.param([(1, 7000)] + [(1, 200)] * 5 + [(1, 7000)] * 2, False, 8, id="full_budget"),
    ],
)
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_grouped_decode_matches_reference(
    default_vllm_config,
    monkeypatch,
    seq_lens,
    use_sinks,
    token_budget,
    configure_compilation,
    configure_device,
):
    from vllm.config import get_current_vllm_config

    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    # The per-bucket kernels: the shared-slot kernel runs each of these batches as one call.
    use_per_bucket_decode(monkeypatch)
    envs.clear_env_cache()
    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 8
    cfg.model_config.max_model_len = 8192
    if token_budget is not None:
        cfg.scheduler_config.max_num_batched_tokens = token_budget

    groups_run = _spy_grouped_decode(monkeypatch)

    _run_spyre_attn_test(
        seq_lens=seq_lens,
        block_size=128,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        use_sinks=use_sinks,
    )

    assert groups_run == [2], f"expected one grouped step of two groups, got {groups_run}"


def _spy_grouped_decode(monkeypatch) -> list[int]:
    """Record the group count of each grouped decode step."""
    groups_run = []
    run_grouped = SpyreAttentionImpl._run_grouped_decode

    def spy(self, query_dev, k_pages, v_pages, attn_metadata, output, device):
        groups_run.append(len(attn_metadata.decode_groups))
        return run_grouped(self, query_dev, k_pages, v_pages, attn_metadata, output, device)

    monkeypatch.setattr(SpyreAttentionImpl, "_run_grouped_decode", spy)
    return groups_run


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_shared_slot_grouped_decode_matches_reference(
    default_vllm_config, monkeypatch, configure_compilation, configure_device
):
    """One long sequence beside 31 short ones takes 32 chunks as one shared-slot call of 32
    block slots and one chunk each as two. Each group writes all 32 rows; the store keeps every
    row."""
    from vllm.config import get_current_vllm_config

    # 64 slots would fit the batch in one chunk.
    monkeypatch.setattr(
        spyre_attn_bucketer,
        "shared_block_slots",
        lambda *args, **kwargs: 32,
    )
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    envs.clear_env_cache()
    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 32
    cfg.model_config.max_model_len = 4096
    groups_run = _spy_grouped_decode(monkeypatch)

    _run_spyre_attn_test(
        seq_lens=[(1, 4096)] + [(1, 100)] * 31,
        block_size=128,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
    )

    assert groups_run == [2], f"expected one grouped step of two groups, got {groups_run}"


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_shared_slot_batch_past_the_chunk_cap_splits_and_matches_reference(
    default_vllm_config, monkeypatch, configure_compilation, configure_device
):
    """With SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS=4, 8 decode sequences that need 7 chunks together
    run as two calls of 4 chunks or fewer, with jagged grouping off."""
    from vllm.config import get_current_vllm_config

    monkeypatch.setenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", "4")
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "0")
    envs.clear_env_cache()
    monkeypatch.setattr(
        spyre_attn_bucketer,
        "shared_block_slots",
        lambda *args, **kwargs: 32,
    )
    cfg = get_current_vllm_config()
    cfg.scheduler_config.max_num_seqs = 8
    cfg.model_config.max_model_len = 4096
    groups_run = _spy_grouped_decode(monkeypatch)

    _run_spyre_attn_test(
        seq_lens=[(1, 4000)] * 4 + [(1, 3000), (1, 2000), (1, 1000), (1, 100)],
        block_size=128,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
    )

    assert groups_run == [2], f"expected one grouped step of two groups, got {groups_run}"


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_a_48_page_kv_cache_runs_batched_decode_on_32_slots(
    default_vllm_config, monkeypatch, batched_decode_calls, configure_compilation, configure_device
):
    """A KV cache of 48 pages cannot take a 64-page gather, so the builder shares 32 block
    slots, and decode still runs batched instead of one sequence at a time."""
    from vllm.config import get_current_vllm_config

    widths: set[int] = set()
    run = SpyreAttentionImpl._run_batched_decode

    def recording(self, query_dev, rep_row_ids, k_pages, v_pages, chunk_page_ids, *args):
        widths.add(chunk_page_ids.shape[1])
        return run(self, query_dev, rep_row_ids, k_pages, v_pages, chunk_page_ids, *args)

    monkeypatch.setattr(SpyreAttentionImpl, "_run_batched_decode", recording)
    get_current_vllm_config().cache_config.num_gpu_blocks = 48
    _run_spyre_attn_test(
        seq_lens=[(1, 1000), (1, 700), (1, 300), (1, 130)],
        block_size=128,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        num_query_heads=8,
        num_kv_heads=2,
        num_blocks=48,
    )
    assert batched_decode_calls, "the batch fell back to the per-seq loop"
    assert widths == {32}, widths


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_narrow_kv_row_shares_64_slots_and_matches_reference(
    default_vllm_config, monkeypatch, batched_decode_calls, configure_compilation, configure_device
):
    """2 KV heads of 128 fit two pages per core, so a jagged decode batch shares 64 block
    slots per chunk and matches the reference."""
    from torch_spyre._inductor import config as ts_config

    widths: set[int] = set()
    run = SpyreAttentionImpl._run_batched_decode

    def recording(self, query_dev, rep_row_ids, k_pages, v_pages, chunk_page_ids, *args):
        widths.add(chunk_page_ids.shape[1])
        return run(self, query_dev, rep_row_ids, k_pages, v_pages, chunk_page_ids, *args)

    envs.clear_env_cache()
    monkeypatch.setattr(SpyreAttentionImpl, "_run_batched_decode", recording)
    with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
        _run_spyre_attn_test(
            seq_lens=[(1, 2048), (1, 1500), (1, 700), (1, 300), (1, 130)],
            block_size=128,
            sliding_window=None,
            configure_compilation=configure_compilation,
            configure_device=configure_device,
            num_query_heads=8,
            num_kv_heads=2,
        )
    assert batched_decode_calls, "the batch fell back to the per-seq loop"
    assert widths == {64}, widths


@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_block_sizes(
    default_vllm_config, block_size, configure_compilation, configure_device
):
    """block_size sets the row stride between a token's heads, so the store's index
    arithmetic changes with it."""
    _run_spyre_attn_test(
        seq_lens=[(1, 300), (64, 200)],
        block_size=block_size,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
    )


@pytest.mark.parametrize("seq_lens", [pytest.param([(1, 300), (64, 200)], id="mixed_batch")])
@pytest.mark.parametrize("sliding_window", [64, 256])
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_sliding_window(
    default_vllm_config, seq_lens, sliding_window, configure_compilation, configure_device
):
    _run_spyre_attn_test(
        seq_lens=seq_lens,
        block_size=64,
        sliding_window=sliding_window,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
    )


@pytest.mark.parametrize("seq_lens", [pytest.param([(1, 300), (64, 200)], id="mixed_batch")])
@pytest.mark.parametrize("soft_cap", [30.0])
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_soft_cap(
    default_vllm_config, seq_lens, soft_cap, configure_compilation, configure_device
):
    _run_spyre_attn_test(
        seq_lens=seq_lens,
        block_size=64,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        soft_cap=soft_cap,
    )


@pytest.mark.parametrize(
    ("seq_lens", "sliding_window"),
    [
        pytest.param([(1, 300), (64, 200)], None, id="mixed"),
        pytest.param([(1, 300), (64, 200)], 128, id="mixed_sliding_window(128)"),
        # kv 512 at block 64 spans several chunks, so the batched kernel's per-slot merge
        # runs and must count each sink once.
        pytest.param([(1, 512), (1, 300), (1, 64)], None, id="multi_seq_decode"),
    ],
)
# One KV head cannot tell the kv-major sink order from a transposed one; two can.
@pytest.mark.parametrize(
    "num_kv_heads", [pytest.param(1, id="8q_1kv"), pytest.param(2, id="8q_2kv")]
)
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_sinks(
    default_vllm_config,
    monkeypatch,
    seq_lens,
    sliding_window,
    num_kv_heads,
    configure_compilation,
    configure_device,
):
    """Attention sinks (gpt-oss: 64 q / 8 kv heads, head_dim 64; 8 / 1 per rank at TP8)."""
    calls: list[str] = []
    real_decode_fn = spyre_attn._batched_decode_compiled

    def spy(*args, **kwargs):
        calls.append("multi_seq")
        return real_decode_fn(*args, **kwargs)

    # Patched before the impl is built: __init__ reads this global into the impl.
    monkeypatch.setattr(spyre_attn, "_batched_decode_compiled", spy)
    _run_spyre_attn_test(
        seq_lens=seq_lens,
        block_size=64,
        sliding_window=sliding_window,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        use_sinks=True,
        # Measured within 0.007 of the reference; dropping the sinks moves the output by up
        # to 0.3 here, which the default 0.2 + 20% bound would absorb.
        tolerance=(0.05, 0.05),
        num_query_heads=8,
        num_kv_heads=num_kv_heads,
        head_size=64,
    )
    assert calls, "the decode rows fell back to the per-seq loop"


@pytest.mark.parametrize(
    "num_query_heads,num_kv_heads",
    [pytest.param(8, 8, id="mha"), pytest.param(8, 1, id="mqa")],
)
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_head_configs(
    default_vllm_config, num_query_heads, num_kv_heads, configure_compilation, configure_device
):
    _run_spyre_attn_test(
        seq_lens=[(1, 300), (64, 200)],
        block_size=64,
        sliding_window=None,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
    )


@pytest.mark.parametrize(
    "sliding_window", [pytest.param(64, id="window"), pytest.param(None, id="one_page_context")]
)
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_one_kv_head_compiles_a_single_page_kernel(
    default_vllm_config, monkeypatch, sliding_window, configure_compilation, configure_device
):
    """A lone KV head on a lone page compiles at a static page count: a sliding-window
    layer, which keeps power-of-two page counts, and a max_model_len of one page, which has
    no page range. The decode runs batched."""
    from vllm.config import get_current_vllm_config

    if sliding_window is None:
        get_current_vllm_config().model_config.max_model_len = 128
    pages: list[int] = []
    run = SpyreAttentionImpl._run_page_attn

    def recording(self, query, row_table, k_pages, v_pages, index_table, *args):
        pages.append(index_table.shape[0])
        return run(self, query, row_table, k_pages, v_pages, index_table, *args)

    monkeypatch.setattr(SpyreAttentionImpl, "_run_page_attn", recording)
    _run_spyre_attn_test(
        seq_lens=[(1, 100)],
        block_size=128,
        sliding_window=sliding_window,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        num_query_heads=8,
        num_kv_heads=1,
    )
    assert pages == [], pages


@pytest.mark.parametrize(
    "num_seqs,b_seqs,num_blocks,bpc,num_kv_heads,qpk,ragged",
    [
        pytest.param(4, 4, 8, 8, 2, 1, False, id="one_chunk"),
        pytest.param(4, 4, 8, 2, 2, 1, False, id="four_chunks"),
        pytest.param(4, 4, 8, 1, 2, 1, False, id="bpc_1"),
        pytest.param(3, 4, 8, 4, 2, 1, False, id="padded_batch_rows"),
        pytest.param(4, 4, 8, 2, 2, 4, True, id="gqa_ragged"),
        pytest.param(5, 8, 12, 4, 1, 2, True, id="uneven_buckets_ragged"),
        pytest.param(4, 4, 12, 8, 2, 1, True, id="padded_block_axis_ragged"),
    ],
)
def test_multi_seq_decode_matches_fp32_reference(
    num_seqs: int,
    b_seqs: int,
    num_blocks: int,
    bpc: int,
    num_kv_heads: int,
    qpk: int,
    ragged: bool,
    monkeypatch,
) -> None:
    """The head-major page read and reduction agree with a full-sequence reference.

    Card-free and fp32, so it pins the reduction, the read and the entry-major, kv-minor
    row order the mask is broadcast in, rather than the fp16 tolerances.
    """
    use_python_for_each_tile(monkeypatch)

    torch.set_default_device("cpu")
    set_random_seed(0)

    block_size, head_size = 16, 8
    num_heads = num_kv_heads * qpk
    padded_blocks = ((num_blocks + bpc - 1) // bpc) * bpc
    scale = 0.5

    n_pages = padded_blocks * b_seqs + 1
    query = torch.randn(num_seqs, num_heads * head_size, dtype=torch.float32)
    k_pages = torch.randn(n_pages, num_kv_heads, block_size, head_size, dtype=torch.float32)
    v_pages = torch.randn(n_pages, num_kv_heads, block_size, head_size, dtype=torch.float32)

    # Page 0 is the padding page, exactly as the builder leaves it.
    page_ids = torch.zeros(b_seqs, padded_blocks, dtype=torch.int64)
    mask = torch.full((b_seqs, padded_blocks, block_size), float("-inf"), dtype=torch.float32)
    for s in range(num_seqs):
        n_use = max(1, num_blocks - s) if ragged else num_blocks
        tail = (block_size // 2) if ragged else block_size
        kv_len = (n_use - 1) * block_size + tail
        for b in range(n_use):
            page_ids[s, b] = 1 + s * padded_blocks + b
            mask[s, b, : min(block_size, kv_len - b * block_size)] = 0.0
    mask[num_seqs:, 0] = torch.finfo(torch.float16).min
    mask.masked_fill_(torch.isneginf(mask), torch.finfo(torch.float32).min)

    rep_row_ids = torch.arange(b_seqs, dtype=torch.int64).clamp(max=num_seqs - 1)
    rep_row_ids = rep_row_ids.repeat(bpc)
    # One index row per page, in int64 for eager CPU indexing.
    chunk_page_ids = page_ids.t().contiguous()
    mask_by_chunk = (
        mask.transpose(0, 1)
        .unsqueeze(2)
        .unsqueeze(3)
        .expand(padded_blocks, b_seqs, num_kv_heads, qpk, block_size)
        .contiguous()
    )
    chunk_page_ids, mask_by_chunk = split_by_chunk(chunk_page_ids, mask_by_chunk, bpc)

    query_padded = torch.zeros(b_seqs, num_heads * head_size, dtype=torch.float32)
    query_padded[:num_seqs] = query

    actual = batched_decode_kernel(
        query=query_padded,
        rep_row_ids=rep_row_ids,
        k_pages=k_pages,
        v_pages=v_pages,
        chunk_page_ids=chunk_page_ids,
        mask_by_chunk=mask_by_chunk,
        scale=scale,
        num_seqs=b_seqs,
        blocks_per_chunk=bpc,
        num_kv_heads=num_kv_heads,
        num_queries_per_kv=qpk,
        block_size=block_size,
        head_size=head_size,
        entry_local=chunk_page_ids.shape[0] > 1,
    )
    expected = _decode_reference_fp32(
        query_padded,
        k_pages,
        v_pages,
        page_ids,
        mask,
        scale,
        num_kv_heads,
        qpk,
        head_size,
    )

    assert torch.isfinite(actual[:num_seqs]).all()
    torch.testing.assert_close(actual[:num_seqs], expected[:num_seqs], atol=1e-5, rtol=1e-5)


def test_batched_decode_chunk_range_uploads_to_a_cpu_target(default_vllm_config, monkeypatch):
    """The upstream backend tests run batched decode on a CPU target. A batch with a dynamic
    chunk count then uploads its indices without ``dynamic=``, which only a copy to Spyre
    takes, as the per-sequence page ranges do."""
    from spyre_testing_plugin.attn_helpers import _build_metadata, drop_cpu_device_layouts
    from vllm.config import get_current_vllm_config

    torch.set_default_device("cpu")
    envs.clear_env_cache()
    # What the upstream tests run under: the Spyre layouts are dropped for a CPU target.
    drop_cpu_device_layouts(monkeypatch)
    get_current_vllm_config().model_config.max_model_len = 8192
    num_kv_heads, head_size, block_size = 2, 64, 64
    md = _build_metadata(
        num_query_heads=8,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        seq_lens=torch.tensor([5 * block_size], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        block_table=1 + torch.arange(8192 // block_size, dtype=torch.int32).reshape(1, -1),
        slot_mapping=torch.zeros(1, dtype=torch.int64),
    )
    assert md.chunk_range is not None, "the batch must run a dynamic chunk count"
    impl = SpyreAttentionImpl(
        num_heads=8, head_size=head_size, scale=head_size**-0.5, num_kv_heads=num_kv_heads
    )
    impl._mirror_batched_decode_indices(md, torch.device("cpu"))
    assert md.blocks_per_chunk is not None and md.padded_num_seqs is not None
    entries = md.blocks_per_chunk * md.padded_num_seqs
    chunks = md.chunk_page_ids_cpu.shape[0] // md.blocks_per_chunk
    assert md.chunk_page_ids_dev.shape == (chunks, entries, 1)
    assert md.mask_by_chunk_dev.shape[0] == chunks


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
def test_spyre_attn_batched_decode_uses_plain_page_ids(default_vllm_config, configure_compilation):
    """The batched kernel gathers whole pages, so its index is the builder's page ids.

    Guards against folding them onto ``page * KV + kv`` again: that moves the same bytes
    with num_kv_heads times the gather entries, which measured ~2x the kernel time.

    The fold's premise is that it buys LX residency, as it does for the per-sequence kernel.
    It does not here: the whole-page gather is already LX-resident, so the fold is a dead end
    rather than a tuning gap.
    """
    from spyre_testing_plugin.attn_helpers import _build_metadata

    torch.set_default_device("cpu")
    num_query_heads, num_kv_heads, head_size, block_size = 8, 4, 64, 64
    num_seqs, blocks_per_seq = 8, 4

    query_start_loc = torch.arange(num_seqs + 1, dtype=torch.int32)
    block_table = 1 + torch.arange(num_seqs * blocks_per_seq, dtype=torch.int32).reshape(
        num_seqs, blocks_per_seq
    )
    attn_metadata = _build_metadata(
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        seq_lens=torch.full((num_seqs,), blocks_per_seq * block_size, dtype=torch.int32),
        query_start_loc=query_start_loc,
        block_table=block_table,
        slot_mapping=torch.zeros(num_seqs, dtype=torch.int64),
    )
    impl = SpyreAttentionImpl(
        num_heads=num_query_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
    )

    # More pages than one chunk's 64 block slots gather: a gather of the whole cache faults the
    # device (torch-spyre#4033), so dispatch declines it.
    pages = torch.empty(2 * 64 + 1)
    assert impl._batched_decode_preconditions_met(attn_metadata, pages), (
        "an all-decode batch of 8 must reach the batched path, or the test proves nothing"
    )
    assert attn_metadata.chunk_page_ids_cpu is not None
    assert attn_metadata.padded_num_seqs is not None
    assert attn_metadata.blocks_per_chunk is not None
    table = attn_metadata.chunk_page_ids_cpu
    assert table.shape == (
        attn_metadata.padded_batch_blocks,
        attn_metadata.padded_num_seqs,
    )
    assert table.dtype == torch.int32


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
def test_dispatch_declines_a_gather_spanning_the_cache(default_vllm_config, configure_compilation):
    """Dispatch keeps the recorder's page bound, so it never reaches a variant warmup skipped.

    Two decode seqs of two blocks each over a three-page cache is the TP2 gemma-4 shape
    that compiled the skipped variant mid-serving and hit a torch-spyre codegen assert.
    """
    from spyre_testing_plugin.attn_helpers import _build_metadata

    torch.set_default_device("cpu")
    num_query_heads, num_kv_heads, head_size, block_size = 8, 2, 64, 64
    num_seqs, blocks_per_seq = 2, 2

    attn_metadata = _build_metadata(
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        seq_lens=torch.full((num_seqs,), blocks_per_seq * block_size, dtype=torch.int32),
        query_start_loc=torch.arange(num_seqs + 1, dtype=torch.int32),
        block_table=torch.ones(num_seqs, blocks_per_seq, dtype=torch.int32),
        slot_mapping=torch.zeros(num_seqs, dtype=torch.int64),
    )
    impl = SpyreAttentionImpl(
        num_heads=num_query_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
    )
    assert attn_metadata.padded_num_seqs is not None
    assert attn_metadata.blocks_per_chunk is not None
    entries = attn_metadata.padded_num_seqs * attn_metadata.blocks_per_chunk

    for num_pages, reachable in ((entries + 1, True), (entries, False), (entries - 1, False)):
        pages = torch.empty(num_pages)
        assert impl._batched_decode_preconditions_met(attn_metadata, pages) is reachable


@pytest.mark.parametrize("k", [2, 5, 8])
@pytest.mark.parametrize(
    "layout",
    [
        pytest.param({}, id="gqa"),
        # gpt-oss: sinks, and a window that starts mid-block.
        pytest.param(
            dict(
                sliding_window=128, use_sinks=True, num_query_heads=64, num_kv_heads=8, head_size=64
            ),
            id="window128_sinks",
        ),
    ],
)
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_verification_widths(
    default_vllm_config,
    speculative_decoding,
    monkeypatch,
    k,
    layout,
    configure_compilation,
    configure_device,
):
    """Speculative verification on the per-sequence kernel, at its own 1 + k query bucket.

    None of these widths is a power of two, and the kernel's int32 query-row index ends
    mid-stick at each.
    """
    speculative_decoding(k)
    # The batched kernel serves these otherwise; the per-sequence loop is its fallback.
    monkeypatch.setattr(
        SpyreAttentionMetadataBuilder, "_batched_decode_call_plan", lambda *a, **k: None
    )
    _run_spyre_attn_test(
        # Distinct first query rows, one verification across a page boundary, and one short of
        # its k drafts, which pads up to the bucket.
        seq_lens=[(1 + k, 256), (1 + k, 130), (2, 300), (1 + k, 388)],
        block_size=128,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        tolerance=(0.05, 0.05),
        expect_query_widths={1 + k},
        **{"sliding_window": None, **layout},
    )


@pytest.fixture()
def batched_decode_calls(monkeypatch):
    """Count the batched dispatches.

    A fall back to the per-seq loop still matches the reference, so without the count the
    tests below would pass while testing nothing.
    """
    calls: list[bool] = []
    original = SpyreAttentionImpl._run_batched_decode

    def counting(self, *args, **kwargs):
        calls.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SpyreAttentionImpl, "_run_batched_decode", counting)
    return calls


@pytest.mark.parametrize(
    "seq_lens,soft_cap,sliding_window",
    [
        pytest.param(
            [(1, 256), (1, 512), (1, 128), (1, 384)] * 2, None, None, id="bucket_exact(N=8)"
        ),
        pytest.param(
            [(1, 128), (1, 256), (1, 384), (1, 512), (1, 128)],
            None,
            None,
            id="bucket_pad(N=5_bucket=8)",
        ),
        # Leading decode prefix batched, trailing prefill through the per-seq loop.
        pytest.param([(1, 256)] * 4 + [(64, 256)], None, None, id="mixed_decode_prefix(N=4+1)"),
        pytest.param([(1, 256), (1, 512), (1, 128), (1, 384)], 50.0, None, id="soft_cap(N=4)"),
        # Windowed: the active blocks are a strict suffix of each sequence's blocks.
        pytest.param(
            [(1, 768), (1, 896), (1, 1024), (1, 1152), (1, 1280), (1, 768)],
            None,
            512,
            id="window512_mixed_offsets(N=6)",
        ),
        pytest.param([(1, 512)] * 8, None, 128, id="window128_single_active(N=8)"),
        pytest.param([(1, 768)] * 8, None, 500, id="window500_unaligned(N=8)"),
    ],
)
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_batched_decode_correctness(
    default_vllm_config,
    batched_decode_calls,
    seq_lens,
    soft_cap,
    sliding_window,
    configure_compilation,
    configure_device,
):
    """The batched decode kernel against the CPU reference.

    Not bit-exact with the per-seq loop and cannot be: the chunked reduction sums in a
    different order under one shared max.
    """
    _run_spyre_attn_test(
        seq_lens=seq_lens,
        block_size=128,
        sliding_window=sliding_window,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        soft_cap=soft_cap,
        # Measured within 0.004 of the reference; dropping the window moves the output by
        # up to 0.25, which the default 0.2 + 20% bound would absorb.
        tolerance=(0.05, 0.05) if sliding_window is not None else None,
    )
    assert batched_decode_calls, "the batch fell back to the per-seq loop"


@pytest.mark.parametrize(
    "seq_lens,soft_cap,sliding_window",
    [
        pytest.param([(4, 256), (4, 512), (4, 128), (4, 384)], None, None, id="verify(N=4)"),
        pytest.param([(4, 256), (4, 384), (4, 130)], None, None, id="verify_pad(N=3_bucket=4)"),
        # Verification rows straddling a block boundary.
        pytest.param([(4, 129), (4, 130), (4, 131), (4, 256)], None, None, id="verify_boundary"),
        pytest.param([(4, 256)] * 4 + [(64, 256)], None, None, id="verify_prefix_plus_prefill"),
        # A verification short of k drafts pads its slot, first in the batch or not.
        pytest.param([(4, 256), (4, 384), (2, 128), (4, 512)], None, None, id="non_uniform"),
        pytest.param([(3, 256), (4, 384), (1, 128), (4, 512)], None, None, id="short_first"),
        pytest.param([(4, 256), (4, 512), (4, 128), (4, 384)], 50.0, None, id="verify_soft_cap"),
        # Plain decode under speculative decoding pads to the verification width.
        pytest.param([(1, 256), (1, 512)], None, None, id="plain_decode_padded"),
        pytest.param([(1, 256), (3, 512)] + [(64, 256)], None, None, id="short_plus_prefill"),
        # Each verification row has its own window start; at 128 they straddle a block.
        pytest.param([(4, 258), (4, 512), (2, 300), (4, 384)], None, 128, id="window128"),
        pytest.param([(4, 768)] * 4, None, 500, id="window500_unaligned"),
    ],
)
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_batched_verify_correctness(
    default_vllm_config,
    speculative_decoding,
    batched_decode_calls,
    seq_lens,
    soft_cap,
    sliding_window,
    configure_compilation,
    configure_device,
):
    """Speculative verification (k = 3) through the batched kernel, against the CPU
    reference; GQA with 8 KV heads, so the fold of the verify tokens is exercised."""
    speculative_decoding(3)
    _run_spyre_attn_test(
        seq_lens=seq_lens,
        block_size=128,
        sliding_window=sliding_window,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        soft_cap=soft_cap,
        # As for plain decode: the default bound would absorb a dropped window.
        tolerance=(0.05, 0.05) if sliding_window is not None else None,
    )
    assert batched_decode_calls, "the batch fell back to the per-seq loop"


@pytest.mark.parametrize("k", [2, 5])
@pytest.mark.parametrize("num_seqs", [1, 2, 4, 5, 8])
@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
def test_spyre_attn_one_chunk_batched_verify_off_stick_widths(
    default_vllm_config,
    speculative_decoding,
    batched_decode_calls,
    k,
    num_seqs,
    configure_compilation,
    configure_device,
):
    """gpt-oss's windowed layers at verification widths that do not divide an int32 stick.

    At k = 2 and 5 a row index padded to whole sticks and sliced after the gather gave outputs off
    by as much as their own size.
    """
    speculative_decoding(k)
    _run_spyre_attn_test(
        # The verification rows' windows touch 3 pages.
        seq_lens=[(1 + k, 388)] * num_seqs,
        block_size=128,
        sliding_window=128,
        configure_compilation=configure_compilation,
        configure_device=configure_device,
        use_sinks=True,
        num_query_heads=64,
        num_kv_heads=8,
        head_size=64,
        # Measured within 0.008 of the reference.
        tolerance=(0.05, 0.05),
    )
    assert batched_decode_calls, "the batch fell back to the per-seq loop"


@pytest.mark.parametrize(
    "configure_compilation",
    [pytest.param("STOCK_TORCH_COMPILE", id="compiled")],
    indirect=True,
)
@pytest.mark.parametrize(
    "configure_device", [pytest.param("spyre", id="device_spyre")], indirect=True
)
@pytest.mark.parametrize(
    "mode",
    ["bucketed", "dynamic", "shared_slots"],
)
def test_spyre_attn_warmup_records_a_batched_decode_variant(
    default_vllm_config,
    monkeypatch,
    batched_decode_calls,
    configure_compilation,
    configure_device,
    mode,
):
    """Warmup can trace this layout's batched kernel, so serving does not compile it.

    One bucket, not the whole enumeration: what matters is that the recorder reaches the
    folded gather through builder-produced metadata. The dynamic bucket is the one kernel
    past one chunk, the shared-slot bucket the dynamic kernel of every batch size.
    """
    import sys
    from unittest.mock import MagicMock

    from torch_spyre._inductor import config as ts_config
    from vllm.config import get_current_vllm_config

    from spyre_inference.v1.attention.backends.spyre_attn import (
        SpyreAttentionMetadataBuilder,
    )
    from spyre_inference.v1.attention.spyre_attn_bucketer import SpyreAttnBucketer

    if mode != "shared_slots":
        use_per_bucket_decode(monkeypatch)
    torch.set_default_device("cpu")
    num_query_heads, num_kv_heads, head_size, block_size = 8, 2, 64, 64
    num_seqs, num_pages = 4, 64

    vllm_config = get_current_vllm_config()
    vllm_config.model_config.get_num_attention_heads = Mock(return_value=num_query_heads)
    vllm_config.model_config.get_num_kv_heads = Mock(return_value=num_kv_heads)
    vllm_config.cache_config.block_size = block_size
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=num_kv_heads, head_size=head_size, dtype=DTYPE
    )
    register_attn_layer(vllm_config, "layers.0.self_attn")
    builder = SpyreAttentionMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=["layers.0.self_attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )
    impl = SpyreAttentionImpl(
        num_heads=num_query_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
    )
    device = torch.device(configure_device)

    kv_cache = SpyreAttentionImpl.allocate_pages(num_pages, spec, device)

    # Restores the limits the bucketer sets. Not monkeypatch: its undo deletes a
    # config-module entry, hiding it for later tests.
    with ts_config.patch(min_reserved_dim_size=8, max_buckets=32):
        # A KV row too wide for two pages per core, so 32 shared slots: a 64-page gather
        # would select the whole 64-page cache (torch-spyre#4033).
        builder._attn_bucketer = SpyreAttnBucketer(
            vllm_config, declare_pages=mode != "bucketed", kv_row=(16, 128)
        )
        if mode == "shared_slots":
            # 32 sequences of one block slot each over the 32 pages.
            bucket = builder.attn_bucketer.shared_slot_variants()[0]
            assert (bucket.num_seqs, bucket.num_chunks, bucket.dynamic_chunks) == (32, 32, True)
        else:
            # max_model_len 2048 at block size 64 is 32 pages: at 4 sequences, 4 chunks of 8
            # pages each.
            (bucket,) = [
                v
                for v in builder.attn_bucketer.batched_decode_variants()
                if v.num_seqs == num_seqs
                and v.dynamic_chunks == (mode == "dynamic")
                and v.num_chunks > 1
            ]
        realized = impl._record_batched_one(
            bucket, MagicMock(), kv_cache, builder, set(), sys.maxsize
        )

    assert realized == (
        bucket.num_seqs,
        bucket.blocks_per_chunk,
        bucket.num_chunks,
        bucket.dynamic_chunks,
        bucket.shared_slots,
        bucket.verify_len,
    )
    assert (mode == "bucketed") == (not bucket.dynamic_chunks)
    assert batched_decode_calls, "the recorder traced the per-seq loop, not the batched kernel"

    del kv_cache
    gc.collect()


@pytest.mark.parametrize(
    "k,num_kv_heads,qpk", [(3, 2, 4), (2, 12, 1), (2, 2, 4)], ids=["k3_gqa", "k2_mha", "k2_gqa"]
)
@pytest.mark.parametrize(
    "seq_lens,num_batched",
    [
        pytest.param([(4, 70), (4, 200), (4, 129)], 3, id="verify_padded_batch"),
        # Verification rows straddling a block boundary each get their own cutoff.
        pytest.param([(4, 128), (4, 130), (4, 66), (4, 64)], 4, id="verify_block_boundary"),
        # A verification the scheduler could not give all k drafts pads its slot.
        pytest.param([(4, 90), (4, 200), (2, 100), (4, 70)], 4, id="non_uniform_prefix"),
        pytest.param([(3, 90), (1, 200), (4, 129), (2, 70)], 4, id="short_first"),
        # Under a 100-token window, these rows' window starts straddle a block boundary.
        pytest.param([(4, 230), (4, 166), (2, 229), (4, 40)], 4, id="window_start_straddles"),
    ],
)
@pytest.mark.parametrize("use_sinks", [False, True], ids=["no_sinks", "sinks"])
@pytest.mark.parametrize("sliding_window", [None, 100], ids=["full", "window100"])
@pytest.mark.parametrize("kernels", ["per_bucket", "shared_slots"])
def test_batched_verify_matches_fp32_reference(
    default_vllm_config,
    speculative_decoding,
    monkeypatch,
    seq_lens,
    num_batched,
    k,
    num_kv_heads,
    qpk,
    use_sinks,
    sliding_window,
    kernels,
) -> None:
    """Builder metadata for speculative verification through the batched kernel, card-free
    in fp32 against ``ref_attn``; several KV heads, so a head/token mix-up cannot hide. A
    sliding window gives each verification row its own window start (gpt-oss, gemma)."""
    from spyre_testing_plugin.attn_helpers import _build_metadata, ref_attn

    use_python_for_each_tile(monkeypatch)
    if kernels == "per_bucket":
        use_per_bucket_decode(monkeypatch)
    else:
        # The windowed batches always fit one chunk, for which no kernel is declared.
        monkeypatch.setattr(
            spyre_attn_bucketer,
            "_shared_slot_chunk_range",
            lambda *a, **kw: {"min": 1, "max": 16, "granularity": 1},
        )
    speculative_decoding(k)
    torch.set_default_device("cpu")
    set_random_seed(0)
    # The fixture's widths are k = 3's; a narrower verification truncates them.
    seq_lens = [(min(q, k + 1), kv) for q, kv in seq_lens]

    block_size, head_size = 64, 64
    num_heads = num_kv_heads * qpk
    scale = head_size**-0.5
    query_lens = [q for q, _ in seq_lens]
    kv_lens = [kv for _, kv in seq_lens]
    num_tokens = sum(query_lens)

    max_blocks = 4
    num_pages = len(seq_lens) * max_blocks + 1
    # Distinct pages per sequence; page 0 stays the padding page.
    block_table = (
        torch.arange(len(seq_lens) * max_blocks, dtype=torch.int32).reshape(len(seq_lens), -1) + 1
    )
    k_tm = torch.randn(num_pages, block_size, num_kv_heads, head_size)
    v_tm = torch.randn(num_pages, block_size, num_kv_heads, head_size)
    query = torch.randn(num_tokens, num_heads, head_size)
    # Distinct per head, so a sink tiled onto the wrong verify row or head shows.
    sinks = torch.linspace(-2.5, 8.5, num_heads) if use_sinks else None

    md = _build_metadata(
        num_query_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        seq_lens=torch.tensor(kv_lens, dtype=torch.int32),
        query_start_loc=torch.tensor([0, *query_lens], dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        ),
        block_table=block_table,
        slot_mapping=torch.arange(num_tokens, dtype=torch.int64),
        sliding_window=sliding_window,
    )
    assert md.padded_num_seqs is not None, "the builder declined the batched path"
    assert md.decode_query_len == k + 1
    assert md.num_decode_seqs == num_batched
    shared = kernels == "shared_slots"
    assert (md.slot_onehot_cpu is not None) == shared
    out_seqs = md.shared_slot_seqs if shared else md.padded_num_seqs
    assert md.mask_by_chunk_cpu.shape[2:4] == (1, k + 1)
    # The gather index fills whole int32 sticks, with no padding rows to drop.
    gathered = md.padded_num_seqs * md.blocks_per_chunk * (k + 1)
    assert md.rep_row_ids_cpu.shape[0] % 32 == 0
    assert md.rep_row_ids_cpu.shape[0] == gathered

    # Staging-shaped: wider than every gathered row, as the impl's buffer is.
    staging = torch.zeros(512, num_heads, head_size)
    staging[:num_tokens] = query
    # Head-major pages; ref_attn reads the token-major ones they come from.
    k_pages = k_tm.permute(0, 2, 1, 3).contiguous()
    v_pages = v_tm.permute(0, 2, 1, 3).contiguous()
    chunk_page_ids, mask_by_chunk = split_by_chunk(
        md.chunk_page_ids_cpu, md.mask_by_chunk_cpu.float(), md.blocks_per_chunk
    )
    actual = batched_decode_kernel(
        query=staging,
        rep_row_ids=md.rep_row_ids_cpu,
        k_pages=k_pages,
        v_pages=v_pages,
        chunk_page_ids=chunk_page_ids,
        mask_by_chunk=mask_by_chunk,
        scale=scale,
        num_seqs=md.padded_num_seqs,
        blocks_per_chunk=md.blocks_per_chunk,
        num_kv_heads=num_kv_heads,
        num_queries_per_kv=qpk,
        block_size=block_size,
        head_size=head_size,
        entry_local=True,
        verify_len=md.decode_query_len,
        sinks=None if sinks is None else sinks.reshape(num_kv_heads, qpk, 1),
        slot_onehot=md.slot_onehot_cpu.float() if shared else None,
    )

    expected = ref_attn(
        query=query,
        key_cache=k_tm,
        value_cache=v_tm,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_table,
        block_size=block_size,
        scale=scale,
        sliding_window=sliding_window,
        sinks=sinks,
    )
    n = md.num_decode_tokens
    assert actual.shape == (out_seqs * (k + 1), num_heads, head_size)
    assert md.batched_out_rows == out_seqs * (k + 1)
    assert torch.isfinite(actual).all(), "a padded row would publish NaN through the store"
    rows = md.decode_out_rows_cpu
    assert (rows is None) == all(q == k + 1 for q in query_lens[:num_batched])
    if rows is not None:
        # The store's scatter: real tokens to their query rows, padding past the batch.
        real = rows < num_tokens
        assert int(real.sum()) == n
        published = torch.empty_like(actual[:n])
        published[rows[real].long()] = actual[real]
        actual = published
    torch.testing.assert_close(actual[:n], expected[:n], atol=1e-4, rtol=1e-4)


def test_plain_decode_prefix_under_speculative_decoding_pads_slots(
    default_vllm_config, speculative_decoding, monkeypatch
) -> None:
    """Warmup records only the verification width, so a width-1 prefix runs at that width,
    each sequence's spare rows repeating its token and storing to the scratch row."""
    from spyre_testing_plugin.attn_helpers import _padded_mask_metadata
    from vllm.config import get_current_vllm_config

    use_per_bucket_decode(monkeypatch)
    speculative_decoding(3)
    md = _padded_mask_metadata([(1, 100), (1, 200)], num_kv_heads=2, num_query_heads=8)
    assert md.decode_query_len == 4
    assert md.padded_num_seqs is not None
    scratch = get_current_vllm_config().scheduler_config.max_num_batched_tokens
    rows = md.decode_out_rows_cpu.reshape(md.padded_num_seqs, 4)
    assert rows[:2, 0].tolist() == [0, 1]
    assert (rows[:2, 1:] == scratch).all() and (rows[2:] == scratch).all()
    # Every entry of a sequence gathers its one query row.
    gathered = md.rep_row_ids_cpu.reshape(-1, md.padded_num_seqs, 4)
    assert (gathered[:, 0] == 0).all() and (gathered[:, 1] == 1).all()


def test_jagged_verification_shares_block_slots_by_length(
    default_vllm_config, speculative_decoding
) -> None:
    """One long verification does not make the short ones walk its chunks, and a plain-decode
    row among them pads its slot."""
    from spyre_testing_plugin.attn_helpers import _padded_mask_metadata
    from vllm.config import get_current_vllm_config

    cfg = get_current_vllm_config()
    cfg.model_config.max_model_len = 16384
    speculative_decoding(3)
    blocks = [200, 5, 5, 5, 5]
    seqs = [(4, 64 * b) for b in blocks]
    seqs[2] = (1, 64 * blocks[2])
    md = _padded_mask_metadata(seqs, num_kv_heads=2, num_query_heads=8, block_size=64)
    assert md.decode_groups is None
    slots, rows = md.blocks_per_chunk, md.shared_slot_seqs
    assert (md.padded_num_seqs, slots, rows) == (1, 64, 16)
    # The per-bucket kernel of 8 sequences would run 200 / 4 = 50.
    assert md.padded_batch_blocks // slots == 4
    onehot = md.slot_onehot_cpu.reshape(slots, rows)
    gathered = md.rep_row_ids_cpu.reshape(slots, 4)
    starts = md.query_start_loc.tolist()
    for s, (query_len, _) in enumerate(seqs):
        own = gathered[onehot[:, s] > 0]
        assert len(own) >= -(-blocks[s] // 4)
        assert (own == starts[s] + torch.arange(4).clamp(max=query_len - 1)).all()
    # Every output row stores once: real tokens to their query rows, the rest to scratch.
    out = md.decode_out_rows_cpu
    assert out.shape[0] == md.batched_out_rows == rows * 4
    scratch = cfg.scheduler_config.max_num_batched_tokens
    assert out[out != scratch].tolist() == list(range(starts[-1]))


@pytest.mark.parametrize(
    "per_batch_size,threshold", [(None, 4), ([(1, 3), (8, 1)], 1)], ids=["fixed_k", "per_batch_k"]
)
def test_reorder_threshold_follows_the_batched_verification_width(
    default_vllm_config, speculative_decoding, per_batch_size, threshold
) -> None:
    """A per-batch-size k has no batched verify kernel, so plain decodes must stay ahead
    of verifications in the reordered batch, where the batched decode kernel takes them."""
    from vllm.config import get_current_vllm_config

    speculative_decoding(3)
    vllm_config = get_current_vllm_config()
    vllm_config.speculative_config.num_speculative_tokens_per_batch_size = per_batch_size
    vllm_config.model_config.get_num_attention_heads = Mock(return_value=8)
    vllm_config.model_config.get_num_kv_heads = Mock(return_value=2)
    vllm_config.cache_config.block_size = 64
    builder = SpyreAttentionMetadataBuilder(
        kv_cache_spec=AttentionSpec(
            block_size=64, num_kv_heads=2, head_size=64, dtype=torch.float16
        ),
        layer_names=["layers.0.self_attn"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
    )
    assert builder.reorder_batch_threshold == threshold


def test_verify_fallbacks_count_only_unserved_requests(
    default_vllm_config, speculative_decoding, monkeypatch
) -> None:
    from spyre_testing_plugin.attn_helpers import _padded_mask_metadata

    speculative_decoding(3)
    spyre_attn.reset_verify_fallback_stats()
    seqs = [(4, 100), (0, 64), (2, 200)]
    _padded_mask_metadata(seqs, num_kv_heads=2, num_query_heads=8)
    stats = spyre_attn._VERIFY_FALLBACKS["layers.0.self_attn"]
    # The zero-length row has no query: neither served nor left over.
    assert stats == {"steps": 1}

    monkeypatch.setattr(
        SpyreAttentionMetadataBuilder, "_batched_decode_call_plan", lambda *a, **k: None
    )
    _padded_mask_metadata(seqs, num_kv_heads=2, num_query_heads=8)
    assert stats == {"steps": 2, "fallback_steps": 1, "fallback_seqs": 2}

    spyre_attn.reset_verify_fallback_stats()
    assert not stats
