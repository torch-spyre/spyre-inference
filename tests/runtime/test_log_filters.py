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

import ast
import importlib.util
import logging
from pathlib import Path

import pytest
import torch

from spyre_inference import log_filters
from spyre_inference.log_filters import FILTERS


def _source(module_name: str) -> str:
    # Read, not imported: some logging modules (grpc_server) need optional dependencies.
    spec = importlib.util.find_spec(module_name)
    assert spec is not None and spec.origin, f"vLLM has no module {module_name}"
    return Path(spec.origin).read_text()


def _string_constants(module_name: str) -> set[str]:
    # Adjacent literals are one Constant in the AST, so a template split over lines matches.
    tree = ast.parse(_source(module_name))
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


@pytest.mark.parametrize("entry", FILTERS, ids=lambda e: e.template[:40])
def test_template_still_logged_by_vllm(entry):
    _source(entry.logger)
    source = entry.source or entry.logger
    assert entry.template in _string_constants(source), (
        f"{source} no longer logs {entry.template!r}. Find the message in the new vLLM "
        "source first: if it was reworded, update the entry in spyre_inference/log_filters.py "
        "and its row in docs/contributing/vllm-upgrade-procedure.md (Step 2b); delete both "
        "only if the message is gone."
    )


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


_CASTS = [e for e in FILTERS if e.template.startswith("Attempted")]
_SSM_RESET = next(e.template for e in FILTERS if e.template.startswith("Reset SSM"))


def _emit(name: str, msg: str, *args) -> list[str]:
    log_filters.install()
    target = logging.getLogger(name)
    handler = _Collect()
    level, disabled = target.level, target.disabled
    target.addHandler(handler)
    target.setLevel(logging.DEBUG)
    target.disabled = False
    try:
        target.warning(msg, *args)
    finally:
        target.removeHandler(handler)
        target.setLevel(level)
        target.disabled = disabled
    return handler.messages


@pytest.mark.parametrize("entry", FILTERS, ids=lambda e: e.template[:40])
def test_other_messages_on_the_logger_pass(entry):
    assert _emit(entry.logger, "spyre-marker %s", 1) == ["spyre-marker 1"]


@pytest.mark.parametrize(
    "entry", [e for e in FILTERS if e.drop is None], ids=lambda e: e.template[:40]
)
def test_unconditional_entries_drop(entry):
    args = (1,) * entry.template.count("%")
    assert _emit(entry.logger, entry.template, *args) == []


@pytest.mark.parametrize("entry", _CASTS, ids=lambda e: e.logger.rsplit(".", 1)[-1])
@pytest.mark.parametrize(
    "weight, param, dropped",
    [
        (torch.bfloat16, torch.float16, True),
        (torch.float32, torch.float16, True),
        (torch.int8, torch.float16, False),
        (torch.float8_e4m3fn, torch.float16, False),
        (torch.float16, torch.bfloat16, False),
    ],
)
def test_weight_cast_dropped_only_for_the_platform_cast(entry, weight, param, dropped):
    out = _emit(entry.logger, entry.template, "w", weight, param)
    assert (out == []) is dropped


@pytest.mark.parametrize("backend, dropped", [("none", True), ("gdn", False), ("mamba", False)])
def test_ssm_reset_dropped_only_without_ssm_state(backend, dropped):
    out = _emit("vllm.platforms.cpu", _SSM_RESET, backend)
    assert (out == []) is dropped
