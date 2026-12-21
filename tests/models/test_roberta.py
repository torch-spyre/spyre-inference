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

"""``max_model_len`` has to fit the table an offset position embedding indexes into.

The runner offsets RoBERTa positions by ``pad_token_id + 1`` before the embedding gather,
so a 514-row table holds 512 usable positions. Rectangular padding also consumes
position-table entries, so the largest declared rectangle must fit this usable range.

The same offset is applied on the host on the packed (ragged) preprocess path: the
encoder-only state derives it once from the HF config and adds it to every position
id before they are copied up. These tests cover that probe and that host add.
"""

from types import SimpleNamespace

import pytest
import torch

from spyre_inference.models.roberta import (
    cap_max_model_len_for_position_offset,
    offset_host_positions,
    roberta_position_delta,
)


def _model_config(
    *,
    architectures=("XLMRobertaForSequenceClassification",),
    max_model_len=514,
    rows=514,
    pad_token_id=1,
    position_embedding_type="absolute",
):
    hf_config = SimpleNamespace(
        architectures=list(architectures),
        max_position_embeddings=rows,
        pad_token_id=pad_token_id,
        position_embedding_type=position_embedding_type,
    )
    return SimpleNamespace(hf_config=hf_config, max_model_len=max_model_len)


def test_caps_to_what_the_offset_table_can_index():
    config = _model_config(max_model_len=514)
    cap_max_model_len_for_position_offset(config)
    assert config.max_model_len == 512  # 514 rows - pad_token_id 1 - 1


def test_leaves_a_fitting_max_model_len_alone():
    config = _model_config(max_model_len=512)
    cap_max_model_len_for_position_offset(config)
    assert config.max_model_len == 512


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"architectures": ("BertForSequenceClassification",)}, id="not_roberta"),
        pytest.param({"position_embedding_type": "rotary"}, id="not_absolute"),
        pytest.param({"rows": None}, id="rows_unknown"),
        pytest.param({"pad_token_id": None}, id="pad_token_unknown"),
    ],
)
def test_no_op_when_it_does_not_apply(kwargs):
    config = _model_config(max_model_len=4096, **kwargs)
    cap_max_model_len_for_position_offset(config)
    assert config.max_model_len == 4096


def _hf_config(
    *,
    architectures=("XLMRobertaForSequenceClassification",),
    pad_token_id=1,
    position_embedding_type="absolute",
):
    kwargs = {"architectures": architectures, "pad_token_id": pad_token_id}
    if position_embedding_type is not None:
        kwargs["position_embedding_type"] = position_embedding_type
    return SimpleNamespace(**kwargs)


def test_delta_is_pad_token_plus_one():
    assert roberta_position_delta(_hf_config(pad_token_id=1)) == 2
    assert roberta_position_delta(_hf_config(pad_token_id=2)) == 3


@pytest.mark.parametrize(
    "architectures",
    [
        ("RobertaForSequenceClassification",),
        ("XLMRobertaModel",),
        ("BertForSequenceClassification", "RobertaForTokenClassification"),
    ],
    ids=["roberta", "xlm-roberta", "roberta_second_arch"],
)
def test_delta_matches_any_roberta_architecture(architectures):
    assert roberta_position_delta(_hf_config(architectures=architectures)) == 2


def test_delta_defaults_to_absolute_when_position_type_is_unset():
    assert roberta_position_delta(_hf_config(position_embedding_type=None)) == 2


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(None, id="no_hf_config"),
        pytest.param(SimpleNamespace(), id="no_attributes"),
        pytest.param(_hf_config(architectures=None), id="architectures_none"),
        pytest.param(
            _hf_config(architectures=("BertForSequenceClassification",)), id="not_roberta"
        ),
        pytest.param(_hf_config(position_embedding_type="rotary"), id="rotary"),
        pytest.param(_hf_config(pad_token_id=None), id="pad_token_none"),
        pytest.param(
            SimpleNamespace(
                architectures=["XLMRobertaModel"], position_embedding_type="absolute"
            ),
            id="pad_token_missing",
        ),
    ],
)
def test_delta_is_zero_when_it_does_not_apply(config):
    assert roberta_position_delta(config) == 0


def test_offset_positions_adds_delta_on_the_host():
    positions = torch.tensor([0, 1, 2, 13], dtype=torch.int64)
    shifted = offset_host_positions(positions, 2)
    assert shifted.dtype == torch.int64
    assert shifted.device.type == "cpu"
    assert shifted.tolist() == [2, 3, 4, 15]


def test_offset_positions_returns_the_input_when_delta_is_zero():
    positions = torch.arange(4, dtype=torch.int64)
    assert offset_host_positions(positions, 0) is positions


def test_offset_positions_widens_int32_to_int64_without_mutating_input():
    positions = torch.tensor([0, 5, 30], dtype=torch.int32)
    shifted = offset_host_positions(positions, 2)
    assert shifted.dtype == torch.int64
    assert shifted.tolist() == [2, 7, 32]
    assert positions.tolist() == [0, 5, 30]


def test_offset_positions_handles_an_empty_tensor():
    shifted = offset_host_positions(torch.empty(0, dtype=torch.int64), 2)
    assert shifted.dtype == torch.int64
    assert shifted.numel() == 0
