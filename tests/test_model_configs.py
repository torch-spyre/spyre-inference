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

"""Tests for the Spyre model registry (model_configs.yaml + Python loader)."""

import pytest
from spyre_testing_plugin.tags import record_serving_capability

from spyre_inference.config import (
    DeviceConfig,
    ModelEntry,
    ServingConfig,
    lookup_config,
    model_registry,
)


def test_registry_loads_without_error():
    reg = model_registry()
    assert isinstance(reg, dict)
    assert len(reg) > 0


def test_every_entry_is_a_model_entry():
    for model_id, entry in model_registry().items():
        assert isinstance(entry, ModelEntry), f"bad type for {model_id}"
        assert entry.model_id == model_id


def test_every_entry_has_at_least_one_config():
    for model_id, entry in model_registry().items():
        assert entry.serving_configs, f"{model_id} has no serving_configs"


def test_all_configs_are_typed():
    for model_id, entry in model_registry().items():
        for cfg in entry.serving_configs:
            assert isinstance(cfg, ServingConfig), f"{model_id}: unexpected type {type(cfg)}"
            assert isinstance(cfg.device_config, DeviceConfig)


@pytest.mark.parametrize(
    "model_id",
    [
        "google/gemma-3-1b-it",
        "google/gemma-4-26B-A4B-it",
        "ibm-granite/granite-4.1-8b",
        "ibm-granite/granite-4.1-8b-fp8",
        "ibm-granite/granite-vision-4.1-4b",
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-roberta-large-v1",
        "openai/clip-vit-base-patch32",
        "ibm-granite/granite-embedding-30m-english",
        "ibm-granite/granite-embedding-125m-english",
        "ibm-granite/granite-embedding-278m-multilingual",
        "intfloat/multilingual-e5-large",
        "FacebookAI/roberta-large-mnli",
        "dslim/bert-base-NER",
        "Jean-Baptiste/roberta-large-ner-english",
        "BAAI/bge-reranker-large",
        "BAAI/bge-reranker-v2-m3",
    ],
)
def test_known_models_are_present(model_id):
    assert model_id in model_registry(), f"{model_id} missing from registry"


_DECLARED = [
    (m, cfg, e.platforms) for m, e in model_registry().items() for cfg in e.serving_configs
]


@pytest.mark.parametrize(
    "model_id,cfg,platforms",
    _DECLARED,
    ids=[f"{m}-tp{c.tp_size}-{c.max_model_len}-{c.max_num_seqs}" for m, c, _ in _DECLARED],
)
def test_declared_serving_config(model_id, cfg, platforms, record_property):
    """Each registry serving config, as a declared `model_serving` capability."""
    record_serving_capability(
        record_property,
        model_id,
        "declared",
        cfg.tp_size,
        cfg.max_model_len,
        cfg.max_num_seqs,
        platforms=",".join(platforms or []),
    )


def test_config_positive_fields():
    for model_id, entry in model_registry().items():
        for cfg in entry.serving_configs:
            assert cfg.tp_size >= 1, f"{model_id}: tp_size < 1"
            assert cfg.max_model_len > 0, f"{model_id}: max_model_len <= 0"
            assert cfg.max_num_seqs > 0, f"{model_id}: max_num_seqs <= 0"


def test_config_tp_size_is_power_of_two():
    for model_id, entry in model_registry().items():
        for cfg in entry.serving_configs:
            tp = cfg.tp_size
            assert tp & (tp - 1) == 0, f"{model_id}: tp_size={tp} is not a power of two"


def test_device_config_env_vars_are_dict():
    for model_id, entry in model_registry().items():
        for cfg in entry.serving_configs:
            assert isinstance(cfg.device_config.env_vars, dict), (
                f"{model_id}: device_config.env_vars is not a dict"
            )


def test_num_gpu_blocks_override_is_positive_or_none():
    for model_id, entry in model_registry().items():
        for cfg in entry.serving_configs:
            override = cfg.device_config.num_gpu_blocks_override
            if override is not None:
                assert override > 0, (
                    f"{model_id}: num_gpu_blocks_override={override} is not positive"
                )


def test_platforms_field_is_list_or_none():
    for model_id, entry in model_registry().items():
        assert entry.platforms is None or isinstance(entry.platforms, list), (
            f"{model_id}: platforms must be a list or None"
        )


def test_platforms_contain_only_valid_values():
    from spyre_inference.config import _VALID_PLATFORMS

    for model_id, entry in model_registry().items():
        if entry.platforms is None:
            continue
        invalid = set(entry.platforms) - _VALID_PLATFORMS
        assert not invalid, f"{model_id}: unknown platform(s) {invalid}"


def test_lookup_config_returns_matching_entry():
    cfg = lookup_config("google/gemma-3-1b-it", tp_size=1, max_model_len=32768)
    assert cfg is not None
    assert cfg.tp_size == 1
    assert cfg.max_model_len == 32768


def test_lookup_config_returns_none_for_missing_model():
    assert lookup_config("not/a-real-model", tp_size=1, max_model_len=4096) is None


def test_lookup_config_returns_none_for_missing_combination():
    assert lookup_config("google/gemma-3-1b-it", tp_size=4, max_model_len=32768) is None


def test_registry_is_cached():
    """model_registry() must return the same dict object on repeated calls."""
    assert model_registry() is model_registry()


def test_registry_yaml_has_no_duplicate_keys():
    """yaml.safe_load keeps only the last of two same-named keys, so a duplicated model
    entry would silently drop a declared serving config with no error anywhere."""
    import collections
    from pathlib import Path

    import yaml

    from spyre_inference import config as config_module

    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def _construct_mapping(loader, node, deep=False):
        keys = [loader.construct_object(key, deep=True) for key, _ in node.value]
        counts = collections.Counter(keys)
        duplicates = sorted(repr(key) for key, n in counts.items() if n > 1)
        if duplicates:
            raise ValueError(f"duplicate key(s) {', '.join(duplicates)}")
        return yaml.SafeLoader.construct_mapping(loader, node, deep)

    UniqueKeyLoader.construct_mapping = _construct_mapping
    yaml.load(
        Path(config_module.__file__).with_name("model_configs.yaml").read_text(),
        Loader=UniqueKeyLoader,
    )


@pytest.mark.parametrize(
    "model_id",
    ["ibm-granite/granite-3.3-8b-instruct", "ibm-granite/granite-4.1-8b-fp8"],
)
def test_granite_tp1_configs_are_declared(model_id):
    """The duplicated entries declared a TP1/4096 config next to a TP4/32768 one;
    safe_load kept only the TP4 and dropped TP1 with no trace."""
    cfg = lookup_config(model_id, tp_size=1, max_model_len=4096)
    assert cfg is not None
    assert cfg.tp_size == 1
    assert cfg.max_model_len == 4096
