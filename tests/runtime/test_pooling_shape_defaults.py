# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The pooling branch of ``apply_config_platform_defaults``: how ``max_num_seqs``,
the scheduler token cap and ``compile_sizes`` land on the encoder shape tables.

The single-body budget path lives in test_platform.py
(``test_apply_config_gives_pooling_one_body_shape``). These cover what it does
not: the ``max_num_seqs`` lowering to the widest short rectangle, a multi-body
(long-context) model's per-tier buckets with the scheduler cap restored to the
largest body, and a user-set ``compile_sizes`` on the pooling path — including
the empty list opt-out (#911).
"""

import logging


def _pooling_config(*, max_model_len=512, max_num_seqs=4, max_num_batched_tokens=512,
                    compile_sizes=None):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from vllm.config import CompilationMode

    vllm_config = MagicMock()
    vllm_config.model_config.enforce_eager = False
    vllm_config.model_config.runner_type = "pooling"
    vllm_config.model_config.max_model_len = max_model_len
    vllm_config.model_config.is_multimodal_model = False
    # No absolute-position RoBERTa: cap_max_model_len_for_position_offset returns early.
    vllm_config.model_config.hf_config = SimpleNamespace(architectures=["BertModel"])
    vllm_config.scheduler_config.max_num_seqs = max_num_seqs
    vllm_config.scheduler_config.max_num_batched_tokens = max_num_batched_tokens
    vllm_config.compilation_config.mode = CompilationMode.STOCK_TORCH_COMPILE
    vllm_config.compilation_config.custom_ops = ["all"]
    # None requests pooling defaults. A MagicMock here is not None and would
    # skip that path (#638).
    vllm_config.compilation_config.compile_sizes = compile_sizes
    return vllm_config


def test_max_num_seqs_is_lowered_to_the_widest_short_rectangle(caplog):
    """512-row body at one stick per token: 8 lanes is all the shortest length
    carries, so 32 sequences would never batch wider than 8 at that length."""
    from spyre_inference.platform import TorchSpyrePlatform

    cfg = _pooling_config(max_model_len=512, max_num_seqs=32)
    with caplog.at_level(logging.WARNING, logger="spyre_inference.platform"):
        TorchSpyrePlatform.apply_config_platform_defaults(cfg)

    assert cfg.scheduler_config.max_num_seqs == 8
    assert cfg.scheduler_config.max_num_batched_tokens == 512
    assert cfg.compilation_config.compile_sizes == [512]
    assert any(
        "Lowering pooling max_num_seqs 32 -> 8" in r.getMessage() for r in caplog.records
    )


def test_max_num_seqs_at_the_widest_rectangle_is_kept(caplog):
    from spyre_inference.platform import TorchSpyrePlatform

    cfg = _pooling_config(max_model_len=512, max_num_seqs=8)
    with caplog.at_level(logging.WARNING, logger="spyre_inference.platform"):
        TorchSpyrePlatform.apply_config_platform_defaults(cfg)

    assert cfg.scheduler_config.max_num_seqs == 8
    assert not any("Lowering pooling" in r.getMessage() for r in caplog.records)


def test_long_model_gets_one_body_per_tier_and_the_cap_is_the_largest():
    """Above the 2048-row fast body, each power-of-two tier is its own compile size;
    the scheduler cap is restored to the largest body so one max-length sequence
    stays schedulable."""
    from spyre_inference.platform import TorchSpyrePlatform

    cfg = _pooling_config(max_model_len=4096, max_num_seqs=4, max_num_batched_tokens=2048)
    TorchSpyrePlatform.apply_config_platform_defaults(cfg)

    assert cfg.compilation_config.compile_sizes == [2048, 4096]
    assert cfg.scheduler_config.max_num_batched_tokens == 4096
    assert cfg.scheduler_config.max_num_seqs == 4


def test_user_compile_sizes_win_on_the_pooling_path():
    from spyre_inference.platform import TorchSpyrePlatform

    cfg = _pooling_config(compile_sizes=[256])
    TorchSpyrePlatform.apply_config_platform_defaults(cfg)

    assert cfg.compilation_config.compile_sizes == [256]


def test_empty_compile_sizes_opt_out_keeps_the_body_cap():
    """An explicit empty list disables bucketing and must not trip the
    max(compile_sizes) cap in the caller — the scheduler keeps the body (#911)."""
    from spyre_inference.platform import TorchSpyrePlatform

    cfg = _pooling_config(compile_sizes=[])
    TorchSpyrePlatform.apply_config_platform_defaults(cfg)

    assert cfg.compilation_config.compile_sizes == []
    assert cfg.scheduler_config.max_num_batched_tokens == 512
