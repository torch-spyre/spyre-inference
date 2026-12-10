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

import sys
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest
import torch

from spyre_inference.v1.kv_offload.physical import inspect_page_geometry


@pytest.fixture
def native_metadata(monkeypatch):
    pages = SimpleNamespace(
        device=SimpleNamespace(type="spyre"),
        dtype=torch.float16,
        ndim=4,
        shape=(4, 2, 8, 64),
        storage_offset=lambda: 0,
        is_contiguous=lambda: True,
    )
    layout = SimpleNamespace(
        device_size=[8, 8, 1, 64],
        stride_map=[512, 64, 64, 1],
        device_dtype="fp16",
        element_arrangement="standard",
        valid_elements={(0,): 8, (1,): 8, (2, 3): 64},
    )
    chunk = SimpleNamespace(domain_id=1, region_id=2, offset=128, size=8192)
    address = SimpleNamespace(total_size=8192, num_chunks=1, chunks=lambda: [chunk])
    native = ModuleType("torch_spyre._C")
    native.__dict__.update(
        ElementArrangement=SimpleNamespace(STANDARD="standard"),
        get_elem_in_stick=lambda dtype: 64,
        get_device_dtype=lambda dtype: "fp16",
        get_spyre_tensor_layout=lambda tensor: layout,
        get_composite_address=lambda tensor: address,
        get_device_size_in_bytes=lambda tensor_layout: 8192,
    )
    monkeypatch.setitem(sys.modules, "torch_spyre", ModuleType("torch_spyre"))
    monkeypatch.setitem(sys.modules, "torch_spyre._C", native)
    return pages, layout, address, chunk


def test_checked_device_geometry(native_metadata):
    pages, _, _, _ = native_metadata
    geometry = inspect_page_geometry(cast(torch.Tensor, pages))
    assert geometry.page_size_bytes == 2048
    assert geometry.alignment == 128
    assert geometry.allocation == (1, 2, 128, 8192)


@pytest.mark.parametrize(
    "case",
    [
        "device",
        "dtype",
        "rank",
        "offset",
        "contiguity",
        "prefix",
        "padded_head",
        "device_shape",
        "device_stride",
        "encoding",
        "valid_elements",
        "allocation_size",
        "chunks",
        "chunk_size",
        "chunk_alignment",
    ],
)
def test_bad_physical_metadata_fails_before_transfer(native_metadata, case):
    pages, layout, address, chunk = native_metadata
    if case == "device":
        pages.device.type = "cpu"
    elif case == "dtype":
        pages.dtype = torch.bfloat16
    elif case == "rank":
        pages.ndim = 2
    elif case == "offset":
        pages.storage_offset = lambda: 128
    elif case == "contiguity":
        pages.is_contiguous = lambda: False
    elif case == "prefix":
        pages.shape = (2, 2, 8, 64)
    elif case == "padded_head":
        pages.shape = (4, 2, 8, 32)
    elif case == "device_shape":
        layout.device_size = [8, 8, 1, 1, 64]
    elif case == "device_stride":
        layout.stride_map = [64, 512, 64, 1]
    elif case == "encoding":
        layout.element_arrangement = "qfp8ch"
    elif case == "valid_elements":
        layout.valid_elements = {}
    elif case == "allocation_size":
        address.total_size *= 2
    elif case == "chunks":
        address.num_chunks = 2
    elif case == "chunk_size":
        chunk.size //= 2
    else:
        chunk.offset = 1
    with pytest.raises((ValueError, NotImplementedError)):
        inspect_page_geometry(cast(torch.Tensor, pages))
