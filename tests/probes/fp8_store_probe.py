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

"""Body of test_spyre_fp8_store_with_sdsc_reuse_faults, run as a script.

In a subprocess because the fault it probes (torch-spyre#7169) leaves the device stream
in error state, which would fail every later test of the pytest process.
"""

import torch
from torch_spyre._inductor import config as spyre_config
from vllm.v1.kv_cache_interface import AttentionSpec

from spyre_inference.v1.attention.backends.spyre_attn import SpyreAttentionImpl
from spyre_inference.v1.attention.ops.reshape_and_cache import (
    quantize_kv,
    reshape_and_cache_kernel,
)

NUM_BLOCKS, KV, BS, D = 8, 8, 128, 128
SCALES = (0.05, 0.02)


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("spyre")
    spec = AttentionSpec(block_size=BS, num_kv_heads=KV, head_size=D, dtype=torch.uint8)
    k_pages, v_pages = SpyreAttentionImpl.allocate_pages(NUM_BLOCKS, spec, device)
    k_rows, v_rows = k_pages.view(-1, D), v_pages.view(-1, D)
    k_ref = torch.zeros(NUM_BLOCKS, KV, BS, D, dtype=torch.float8_e4m3fn)
    v_ref = torch.zeros_like(k_ref)
    # The production store graph, with SDSC reuse on and no stale kernel-cache hit.
    store = torch.compile(reshape_and_cache_kernel, dynamic=False)
    slot = 0
    for num_tokens in (127, 300, 1):
        key = torch.randn(num_tokens, KV, D, dtype=torch.float16)
        value = torch.randn(num_tokens, KV, D, dtype=torch.float16)
        slots = torch.arange(slot, slot + num_tokens)
        slot += num_tokens
        block, off = slots // BS, slots % BS
        base = block * KV * BS + off
        index = torch.stack([base + h * BS for h in range(KV)]).to(torch.int32).to(device)
        with spyre_config.patch(sdsc_cache=True, spyre_kernel_cache=False):
            store(
                key.to(device),
                value.to(device),
                k_rows,
                v_rows,
                index,
                k_scale=SCALES[0],
                v_scale=SCALES[1],
            )
        k_ref[block, :, off] = quantize_kv(key, SCALES[0], torch.float8_e4m3fn)
        v_ref[block, :, off] = quantize_kv(value, SCALES[1], torch.float8_e4m3fn)
    # Through the device's fp8 -> fp16 conversion, as test_spyre_attn_fp8_kv_cache reads it.
    for got, ref in ((k_pages, k_ref), (v_pages, v_ref)):
        stored = got.to(torch.float16).to("cpu").float()
        torch.testing.assert_close(stored, ref.float(), atol=2**-6, rtol=2**-3)
    print("OK")


if __name__ == "__main__":
    main()
