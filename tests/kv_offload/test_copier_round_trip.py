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

import uuid

import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_available
from transformers import AutoConfig
from vllm.v1.kv_cache_interface import FullAttentionSpec

from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionImpl, SpyrePagedKVCache
from spyre_inference.v1.kv_offload import SpyreKvDmaCopier

MODEL = "ibm-ai-platform/micro-g3.3-8b-instruct-1b"
NUM_BLOCKS = 4
BLOCK_ID = 1


@pytest.fixture
def device() -> torch.device:
    if not spyre_available():
        pytest.skip("Spyre device not available")
    return torch.device("spyre")


@pytest.fixture
def make_pool(device):
    from torch_spyre._C import (
        PoolConfig,
        PoolStatus,
        attach_pool,
        create_pool,
        destroy_pool,
        detach_pool,
    )

    owned = []

    def _make(num_slots: int, slot_bytes: int):
        config = PoolConfig(f"kv-offload-copier-{uuid.uuid4().hex}", num_slots, slot_bytes)
        status, descriptor = create_pool(config)
        assert status == PoolStatus.Ok and descriptor is not None
        status, pool = attach_pool(descriptor)
        assert status == PoolStatus.Ok
        owned.append((descriptor, pool))
        return pool

    yield _make
    for descriptor, pool in reversed(owned):
        detach_pool(pool)
        destroy_pool(descriptor)


def _cache(block_size: int, device: torch.device) -> SpyrePagedKVCache:
    cfg = AutoConfig.from_pretrained(MODEL)
    spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=cfg.num_key_value_heads,
        head_size=cfg.hidden_size // cfg.num_attention_heads,
        dtype=torch.float16,
    )
    return SpyreAttentionImpl.allocate_pages(NUM_BLOCKS, spec, device)


def _round_trip(block_size: int, device: torch.device, make_pool) -> None:
    torch.manual_seed(0)
    source = _cache(block_size, device)
    for pages in source:
        pages.copy_(torch.randn(pages.shape, dtype=pages.dtype))
    reload = _cache(block_size, device)
    copier = SpyreKvDmaCopier()
    # K and V are separate caches, each with its own slot.
    pool = make_pool(num_slots=2, slot_bytes=copier.page_bytes(source.k_pages))

    for slot_id, (src, dst) in enumerate(zip(source, reload)):
        copier.copy_d2h(src, BLOCK_ID, pool, slot_id)
        copier.copy_h2d(dst, BLOCK_ID, pool, slot_id)

        expected = torch.zeros(dst.shape, dtype=dst.dtype)
        expected[BLOCK_ID] = src.cpu()[BLOCK_ID]
        assert torch.equal(dst.cpu(), expected)  # only BLOCK_ID moved


def test_round_trip_real_model_small_slot(device, make_pool) -> None:
    _round_trip(16, device, make_pool)  # 32 KiB page


def test_round_trip_real_model_large_slot(device, make_pool) -> None:
    _round_trip(1024, device, make_pool)  # 2 MiB page


def test_rejects_page_view(device, make_pool) -> None:
    cache = _cache(16, device).k_pages
    copier = SpyreKvDmaCopier()
    pool = make_pool(num_slots=1, slot_bytes=copier.page_bytes(cache))
    with pytest.raises(RuntimeError, match="expected a rank 4 KV cache"):
        copier.copy_d2h(cache[BLOCK_ID], 0, pool, 0)


def test_copy_never_allocates(device, make_pool, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _cache(16, device).k_pages
    source.copy_(torch.randn(source.shape, dtype=source.dtype))
    reload = _cache(16, device).k_pages
    copier = SpyreKvDmaCopier()
    pool = make_pool(num_slots=1, slot_bytes=copier.page_bytes(source))

    for fn in ("empty", "zeros", "empty_like", "zeros_like", "randn", "tensor"):

        def _forbidden(*args, _fn=fn, **kwargs):
            raise AssertionError(f"copier allocated via torch.{_fn}")

        monkeypatch.setattr(torch, fn, _forbidden)

    copier.copy_d2h(source, BLOCK_ID, pool, 0)
    copier.copy_h2d(reload, BLOCK_ID, pool, 0)

    monkeypatch.undo()
    assert torch.equal(reload.cpu()[BLOCK_ID], source.cpu()[BLOCK_ID])
