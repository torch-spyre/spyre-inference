# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law and agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU checks for ``head_major_kv_layout``, the paged KV cache's device layout.

The kernel gathers one (page, kv_head) row per step, so the folded row must stay
whole at device position 0. A float8 cache is tagged QFP8CH, the in-stick order
``spyre.qfp8ch`` writes and the fp8 -> fp16 read expects; nothing else asserts it.
"""

import pytest
import torch
from torch_spyre._C import DataFormats, ElementArrangement

from spyre_inference.v1.attention.ops.layout import head_major_kv_layout


def test_fp16_layout_geometry():
    layout = head_major_kv_layout(6, 16, 128, torch.float16)
    assert list(layout.device_size) == [6, 16, 2, 64]
    assert list(layout.stride_map) == [2048, 128, 64, 1]
    assert dict(layout.valid_elements) == {(0,): 6, (1,): 16, (2, 3): 128}
    assert layout.element_arrangement == ElementArrangement.STANDARD
    assert layout.device_dtype == DataFormats.SEN169_FP16


def test_bf16_shares_the_fp16_stick_layout():
    fp16 = head_major_kv_layout(4, 16, 64, torch.float16)
    bf16 = head_major_kv_layout(4, 16, 64, torch.bfloat16)
    assert list(bf16.device_size) == list(fp16.device_size)
    assert list(bf16.stride_map) == list(fp16.stride_map)
    assert dict(bf16.valid_elements) == dict(fp16.valid_elements)
    assert bf16.element_arrangement == ElementArrangement.STANDARD
    assert bf16.device_dtype == DataFormats.SEN169_FP16


def test_fp8_cache_is_tagged_qfp8ch():
    layout = head_major_kv_layout(4, 16, 64, torch.float8_e4m3fn)
    assert list(layout.device_size) == [4, 16, 1, 128]
    assert list(layout.stride_map) == [1024, 64, 128, 1]
    assert dict(layout.valid_elements) == {(0,): 4, (1,): 16, (2, 3): 64}
    assert layout.element_arrangement == ElementArrangement.QFP8CH
    assert layout.device_dtype == DataFormats.SEN143_FP8


def test_fp8_layout_rounds_sticks_up_for_a_128_wide_head():
    layout = head_major_kv_layout(2, 8, 128, torch.float8_e4m3fn)
    assert list(layout.device_size) == [2, 8, 1, 128]
    assert dict(layout.valid_elements) == {(0,): 2, (1,): 8, (2, 3): 128}


def test_head_size_short_of_a_full_stick_rounds_up_and_declares_the_padding():
    layout = head_major_kv_layout(2, 16, 100, torch.float16)
    assert list(layout.device_size) == [2, 16, 2, 64]
    assert dict(layout.valid_elements) == {(0,): 2, (1,): 16, (2, 3): 100}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn])
def test_strides_pack_the_page_row_against_the_head_dim(dtype):
    layout = head_major_kv_layout(3, 8, 128, dtype)
    assert layout.stride_map[0] == layout.stride_map[1] * 8
    assert layout.stride_map[-1] == 1
