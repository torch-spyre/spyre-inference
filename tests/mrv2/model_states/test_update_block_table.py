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

"""update_block_table(build(table A), table B) equals build(table B), field by field; only
builders whose metadata vLLM can key on spec and builder type opt into it; the metadata it
derives share their device copies; and prepare_attn shares metadata across same-spec groups as
vLLM's runner does once it gates on that flag."""

import dataclasses
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
from spyre_testing_plugin.attn_helpers import register_attn_layer
from vllm.config import get_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
)
from vllm.v1.worker.gpu import attn_utils
from vllm.v1.worker.utils import AttentionGroup

from spyre_inference import envs
from spyre_inference.v1.attention.backends import spyre_attn
from spyre_inference.v1.attention.backends.spyre_attn import (
    SpyreAttentionBackend,
    SpyreAttentionImpl,
    SpyreAttentionMetadataBuilder,
    SpyrePagedKVCache,
    reuse_metadata_across_groups,
)
from spyre_inference.v1.worker.spyre import attn_groups
from spyre_inference.v1.worker.spyre.model_states.default import SpyreDefaultModelState

from .state_fakes import make_config, make_input_batch

BS = 128


def _config(max_model_len=2048):
    cfg = get_current_vllm_config()
    cfg.model_config.get_num_attention_heads = Mock(return_value=4)  # ty: ignore[invalid-assignment]
    cfg.model_config.get_num_kv_heads = Mock(return_value=1)  # ty: ignore[invalid-assignment]
    cfg.cache_config.block_size = BS
    cfg.model_config.max_model_len = max_model_len
    return cfg


def _builder(window, max_model_len=2048):
    cfg = _config(max_model_len)
    spec = AttentionSpec(block_size=BS, num_kv_heads=1, head_size=256, dtype=torch.float16)
    # The builder reads its window from its layers, not the spec (0.35 folded
    # Full/SlidingWindowSpec into AttentionSpec).
    register_attn_layer(cfg, "layers.0.self_attn", sliding_window=window)
    return SpyreAttentionMetadataBuilder(spec, ["layers.0.self_attn"], cfg, torch.device("cpu"))


def _common(query_lens, seq_lens, bt, first_slot=0):
    qsl = torch.tensor([0, *torch.tensor(query_lens).cumsum(0).tolist()], dtype=torch.int32)
    n = int(qsl[-1])
    return CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        num_reqs=len(seq_lens),
        num_actual_tokens=n,
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=bt,
        slot_mapping=torch.arange(first_slot, first_slot + n, dtype=torch.int64),
        causal=True,
        is_prefilling=torch.tensor([q > 1 for q in query_lens]),
    )


def _eq(a, b, path):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(a, b), path
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _eq(x, y, f"{path}[{i}]")
    elif dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            if f.name in ("metadata", "rows_dev"):
                continue
            _eq(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
    else:
        assert a == b, (path, a, b)


@pytest.mark.parametrize("window", [None, 512])
@pytest.mark.parametrize(
    "query_lens,seq_lens,max_model_len",
    [
        # Decode on the shared-slot kernels.
        ([1] * 8, [1030 + 7 * i for i in range(8)], 2048),
        # A one-page sequence below the page range's minimum: padded with its last page.
        ([1] * 4, [100, 700, 1500, 2000], 2048),
        ([1, 1, 300], [900, 1200, 812], 2048),
        ([512], [1536], 2048),
        # More sequences than the shared-slot kernels take: the batched kernel's layout, and
        # without a window jagged decode groups on both kernels.
        ([1] * 73, [8191] * 3 + [129 + i for i in range(70)], 8192),
    ],
)
def test_update_block_table_matches_build(
    default_vllm_config, monkeypatch, window, query_lens, seq_lens, max_model_len
):
    b0 = _builder(window, max_model_len)
    b1 = _builder(window, max_model_len)
    g = torch.Generator().manual_seed(0)
    width = max_model_len // BS
    bt_a = torch.randint(1, 5000, (len(seq_lens), width), dtype=torch.int32, generator=g)
    bt_b = torch.randint(1, 5000, (len(seq_lens), width), dtype=torch.int32, generator=g)
    md_a = b0.build(0, _common(query_lens, seq_lens, bt_a))
    cb = _common(query_lens, seq_lens, bt_b, first_slot=sum(query_lens))
    published = []
    monkeypatch.setattr(b1, "publish_slot_mapping", published.append)
    upd = b1.update_block_table(md_a, bt_b, cb.slot_mapping)
    assert len(published) == 1 and published[0] is cb.slot_mapping
    ref = b1.build(0, cb)
    for f in dataclasses.fields(ref):
        _eq(getattr(upd, f.name), getattr(ref, f.name), f.name)


@pytest.mark.parametrize("device_type", ["cpu", "spyre"])
@pytest.mark.parametrize(
    "window,query_lens,seq_lens",
    [
        pytest.param(None, [1, 3, 9], [1100, 1300, 1500], id="mixed_full"),
        pytest.param(512, [1, 3, 9], [1100, 1300, 1500], id="mixed_window"),
        pytest.param(None, [1] * 73, [8191] * 3 + [129 + i for i in range(70)], id="grouped"),
    ],
)
def test_rebound_metadata_shares_device_copies(
    default_vllm_config, monkeypatch, device_type, window, query_lens, seq_lens
):
    monkeypatch.setenv("SPYRE_ATTN_QUERY_BUCKETS", "1,4,16,128")
    monkeypatch.setenv("SPYRE_JAGGED_DECODE", "1")
    envs.clear_env_cache()
    cfg = _config(8192)
    cfg.scheduler_config.max_num_batched_tokens = 128
    cfg.scheduler_config.max_num_seqs = 128
    builder = _builder(window, 8192)
    bt_a = torch.arange(1, len(seq_lens) * 64 + 1, dtype=torch.int32).reshape(-1, 64)
    bt_b = bt_a + 5000
    c = _common(query_lens, seq_lens, bt_a)
    md_a = builder.build(0, c)
    md_b = builder.update_block_table(md_a, bt_b, c.slot_mapping)
    other = builder.build(0, _common(query_lens, seq_lens, bt_b))
    assert md_a.mirror_cache is md_b.mirror_cache
    assert other.mirror_cache is not md_a.mirror_cache

    # Keep construction, rebinding and dispatch real; only transfers and device kernels
    # are stubbed, including for the Spyre dynamic-layout upload branch.
    upload = Mock(side_effect=lambda host, *args, **kwargs: host.clone())
    monkeypatch.setattr(spyre_attn, "convert", upload)
    impl = object.__new__(SpyreAttentionImpl)
    impl.staging_rows = 129
    query, output = (torch.empty(impl.staging_rows, 1, dtype=torch.float16) for _ in range(2))
    impl._staging = (query, output)
    impl._group_staging = torch.empty_like(output)
    monkeypatch.setattr(impl, "_run_page_attn", Mock(return_value=output))
    monkeypatch.setattr(impl, "_run_batched_decode", Mock())
    monkeypatch.setattr(spyre_attn, "_scatter_rows_compiled", Mock())
    pages = SimpleNamespace(device=torch.device(device_type), shape=(10000,))
    cache = SpyrePagedKVCache(pages, pages)

    def run(md):
        before = upload.call_count
        impl.forward(None, query, None, None, cache, md, output)
        count = upload.call_count - before
        impl.forward(None, query, None, None, cache, md, output)
        assert upload.call_count == before + count
        if len(query_lens) == 73:
            assert md.decode_groups is not None
            assert {g.shared_slot_seqs is not None for g in md.decode_groups} == {False, True}
            calls = [g.metadata for g in md.decode_groups]
            shared = [g.rows_dev for g in md.decode_groups]
            page_ids = []
        else:
            assert md.decode_groups is None
            assert md.aligned_query_lens == [1, 4, 16]
            assert md.attention_mask_stacks_device[0] is None
            shared = [*md.query_row_tables, *md.attention_mask_stacks_device[1:]]
            page_ids = list(md.kernel_index_tables)
            calls = [md]
        for call in calls:
            shared.extend([call.rep_row_ids_dev, call.mask_by_chunk_dev])
            page_ids.append(call.chunk_page_ids_dev)
        assert all(isinstance(t, torch.Tensor) for t in shared + page_ids)
        return shared, page_ids, count

    shared_a, pages_a, count_a = run(md_a)
    shared_b, pages_b, count_b = run(md_b)
    shared_other, pages_other, count_other = run(other)
    for a, b, independent in zip(shared_a, shared_b, shared_other, strict=True):
        assert a is b and a is not independent
        torch.testing.assert_close(a, independent, rtol=0, atol=0)
    for a, b, independent in zip(pages_a, pages_b, pages_other, strict=True):
        assert a is not b and b is not independent
        assert not torch.equal(a, b)
        torch.testing.assert_close(b, independent, rtol=0, atol=0)
    assert count_a == count_other
    assert count_a - count_b == len(shared_a)
    assert any("dynamic" in call.kwargs for call in upload.call_args_list) == (
        device_type == "spyre"
    )


def test_shared_build_needs_scope_and_spec(default_vllm_config):
    full, full2, swa, draft = _builder(None), _builder(None), _builder(512), _builder(None)
    draft.causal_override = True
    c = _common([1, 1], [1100, 1300], torch.randint(1, 5000, (2, 16), dtype=torch.int32))
    with reuse_metadata_across_groups():
        md = full.build(0, c)
        assert full2.build(0, c).attention_mask_stacks is md.attention_mask_stacks
        # Another window is another spec.
        assert swa.build(0, c).attention_mask_stacks is not md.attention_mask_stacks
        # A draft's builder opts out.
        assert draft.build(0, c).attention_mask_stacks is not md.attention_mask_stacks
    assert full2.build(0, c).attention_mask_stacks is not md.attention_mask_stacks


def test_window_split_groups_share_no_metadata(default_vllm_config, monkeypatch):
    # With the hybrid manager off, gemma-3's layers reach the split as one group and its
    # window groups keep the merged spec.
    cfg = _config()
    windows = {"layers.0.self_attn": 512, "layers.1.self_attn": None}
    for name, window in windows.items():
        register_attn_layer(cfg, name, sliding_window=window)
    layers = {name: cfg.compilation_config.static_forward_context[name] for name in windows}
    monkeypatch.setattr(attn_groups, "get_layers_from_vllm_config", lambda *a: layers)
    spec = AttentionSpec(block_size=BS, num_kv_heads=1, head_size=256, dtype=torch.float16)
    kv_cache_config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {name: FullAttentionManager.layer_config(spec) for name in windows}
            )
        ],
    )
    groups = [[AttentionGroup(SpyreAttentionBackend, list(windows), spec, 0)]]
    assert attn_groups.split_by_window(groups, kv_cache_config, cfg, torch.device("cpu"), [])
    builders = [group.metadata_builders[0] for group in groups[0]]
    c = _common([1, 1], [1100, 1300], torch.randint(1, 5000, (2, 16), dtype=torch.int32))
    with reuse_metadata_across_groups():
        mds = [b.build(0, c) for b in builders]
    for b, md in zip(builders, mds):
        ref = b.build(0, c)
        for f in dataclasses.fields(ref):
            _eq(getattr(md, f.name), getattr(ref, f.name), f.name)


def _prepare_attn(builders, batch, block_tables):
    state = SpyreDefaultModelState(
        make_config(),  # ty: ignore[invalid-argument-type]
        nn.Module(),
        None,
        torch.device("cpu"),
        torch.device("cpu"),
    )
    groups = [
        [
            AttentionGroup(
                backend=None,  # ty: ignore[invalid-argument-type]
                layer_names=[f"layer.{i}"],
                kv_cache_spec=b.kv_cache_spec,
                kv_cache_group_id=i,
                metadata_builders=[b],
            )
        ]
        for i, b in enumerate(builders)
    ]
    slot_mappings = torch.arange(len(builders) * batch.num_tokens_after_padding).view(
        len(builders), -1
    )
    return state.prepare_attn(
        batch,
        CUDAGraphMode.NONE,
        block_tables,
        slot_mappings,
        groups,
        SimpleNamespace(kv_cache_groups=[None] * len(builders)),
    )


_CASES = [([1, 1, 300], [899, 1199, 512])]


def _check_prepare_attn_shares(window, query_lens, num_computed, windows=None):
    g = torch.Generator().manual_seed(2)
    block_tables = tuple(
        torch.randint(1, 5000, (len(query_lens), 16), dtype=torch.int32, generator=g)
        for _ in range(3)
    )
    batch = make_input_batch(query_lens, num_computed=num_computed)
    # Groups 0 and 2 share a spec; group 1's window differs from theirs.
    if windows is None:
        windows = [window, 256 if window is not None else 1024, window]
    md = _prepare_attn([_builder(w) for w in windows], batch, block_tables)
    assert md["layer.2"].attention_mask_stacks is md["layer.0"].attention_mask_stacks
    if windows[1] == windows[0]:
        assert md["layer.1"].attention_mask_stacks is md["layer.0"].attention_mask_stacks
    else:
        assert md["layer.1"].attention_mask_stacks is not md["layer.0"].attention_mask_stacks
    seq_lens = [c + q for c, q in zip(num_computed, query_lens)]
    for i, layer in enumerate(md):
        ref = _builder(windows[i]).build(0, _common(query_lens, seq_lens, block_tables[i]))
        for f in dataclasses.fields(ref):
            # The runner's slot mappings are its own; update_block_table's are checked above.
            if f.name != "slot_mapping":
                _eq(getattr(md[layer], f.name), getattr(ref, f.name), f"{layer}.{f.name}")


@pytest.mark.parametrize("window", [None, 512])
@pytest.mark.parametrize("query_lens,num_computed", _CASES)
def test_runner_shares_metadata_across_same_spec_groups(
    default_vllm_config, monkeypatch, window, query_lens, num_computed
):
    # A runner that gates the reuse on supports_update_block_table alone, as after
    # vllm-project/vllm#70132; before it, the reuse also requires a Mamba spec.
    # 0.35 carries no window on the spec, so a spec-only reuse key cannot tell a
    # windowed group from a full-attention group of the same spec — the simulation
    # uses one window throughout. Cross-window isolation is Spyre's own scope's job,
    # asserted by test_prepare_attn_shares_as_the_runner_would.
    monkeypatch.setattr(attn_utils, "MambaSpec", object, raising=False)
    monkeypatch.delattr(SpyreDefaultModelState, "prepare_attn", raising=False)
    _check_prepare_attn_shares(window, query_lens, num_computed, windows=[window, window, window])


@pytest.mark.parametrize("window", [None, 512])
@pytest.mark.parametrize("query_lens,num_computed", _CASES)
def test_prepare_attn_shares_as_the_runner_would(
    default_vllm_config, window, query_lens, num_computed
):
    """SpyreDefaultModelState.prepare_attn's scope on a runner that reuses metadata for
    Mamba groups only, as before vllm-project/vllm#70132."""
    _check_prepare_attn_shares(window, query_lens, num_computed)
