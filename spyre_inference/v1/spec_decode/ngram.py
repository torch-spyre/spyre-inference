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

"""Spyre envelope for upstream N-gram speculative decoding.

N-gram has no draft model: upstream's ``NgramGPUSpeculator`` scans each request's
dense token history and is MRV2-only. This module owns the Spyre defaults (small K,
short lookup window), the startup validation, and the speculator-class override that
keeps the upstream speculator on host kernels instead of Triton.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

NGRAM_METHODS = ("ngram", "ngram_gpu")
# The host matcher sizes its suffix window for this maximum; keep in sync with kMaxN
# in csrc/cpu/mrv2_ngram_kernels.cpp.
MAX_PROMPT_LOOKUP = 64

# Verification is close to linear in verified tokens on Spyre, so upstream's default
# depth is too expensive. K=2 is the design default; the benchmark sweeps 1-4.
DEFAULT_NUM_SPECULATIVE_TOKENS = 2
DEFAULT_PROMPT_LOOKUP_MIN = 2
DEFAULT_PROMPT_LOOKUP_MAX = 4

_SPYRE_NGRAM_SPECULATOR = (
    "spyre_inference.v1.worker.spyre.ngram.SpyreNgramSpeculator"
)


def is_ngram(spec: Any) -> bool:
    """Whether ``spec`` selects upstream N-gram speculation."""
    return spec is not None and getattr(spec, "method", None) in NGRAM_METHODS


def normalize_ngram_config(engine_args: Any) -> None:
    """Apply Spyre defaults before vLLM builds ``SpeculativeConfig``.

    N-gram can be selected in the dict or through ``--spec-method``/
    ``--spec-model``; those flags are merged into the dict after this hook runs.
    A user-set value always wins; only missing fields are defaulted.
    """
    raw_spec = getattr(engine_args, "speculative_config", None)
    spec = (
        {key.replace("-", "_"): value for key, value in raw_spec.items()}
        if isinstance(raw_spec, dict)
        else {}
    )
    flag_method = getattr(engine_args, "spec_method", None)
    flag_model = getattr(engine_args, "spec_model", None)
    flag_tokens = getattr(engine_args, "spec_tokens", None)

    method = spec.get("method") or flag_method
    model = str(spec.get("model") or flag_model or "").lower()
    if method == "[ngram]":
        method = "ngram"
    if method is None and model in ("ngram", "[ngram]"):
        method = "ngram"
    if method not in NGRAM_METHODS:
        return

    normalized = dict(spec)
    if flag_method is None:
        normalized["method"] = method
    if normalized.get("num_speculative_tokens") is None and flag_tokens is None:
        normalized["num_speculative_tokens"] = DEFAULT_NUM_SPECULATIVE_TOKENS
    if (
        normalized.get("prompt_lookup_min") is None
        and normalized.get("prompt_lookup_max") is None
    ):
        normalized["prompt_lookup_min"] = DEFAULT_PROMPT_LOOKUP_MIN
        normalized["prompt_lookup_max"] = DEFAULT_PROMPT_LOOKUP_MAX
    engine_args.speculative_config = normalized
    if getattr(engine_args, "enable_prefix_caching", None) is None:
        # The Spyre V2 runner has no copy-on-write block copies (#1240).
        engine_args.enable_prefix_caching = False


def validate_ngram_config(config: Any) -> None:
    """Reject an N-gram configuration the Spyre V2 runner cannot serve."""
    spec = getattr(config, "speculative_config", None)
    if not is_ngram(spec):
        return

    model_config = config.model_config
    if getattr(model_config, "runner_type", "generate") != "generate":
        raise ValueError("Spyre N-gram speculative decoding needs a generate model.")
    if getattr(model_config, "is_multimodal_model", False):
        raise ValueError(
            "Spyre N-gram speculative decoding supports text-only targets; "
            "multimodal token histories are not validated."
        )
    if getattr(config.cache_config, "enable_prefix_caching", False):
        raise ValueError(
            "Disable prefix caching for Spyre N-gram: the Spyre V2 runner does "
            "not implement copy-on-write block copies."
        )
    if getattr(spec, "rejection_sample_method", "standard") != "standard":
        raise ValueError(
            "Spyre N-gram supports rejection_sample_method='standard' only; "
            "the block, FLy and synthetic samplers are not ported to host kernels."
        )

    k = spec.num_speculative_tokens
    if not isinstance(k, int) or k < 1:
        raise ValueError(f"num_speculative_tokens must be a positive integer, got {k!r}.")
    if k > 8:
        logger.warning(
            "num_speculative_tokens=%d verifies %d tokens per request; on Spyre the "
            "step cost grows with that width. Benchmark K=1-4 first.",
            k,
            k + 1,
        )

    min_n = spec.prompt_lookup_min
    max_n = spec.prompt_lookup_max
    if min_n is None or max_n is None:
        raise ValueError("N-gram speculative decoding requires prompt_lookup_min/max.")
    if not 1 <= min_n <= max_n:
        raise ValueError(
            f"Expected 1 <= prompt_lookup_min <= prompt_lookup_max, got {min_n} and {max_n}."
        )
    if max_n > MAX_PROMPT_LOOKUP:
        raise ValueError(
            f"prompt_lookup_max must be <= {MAX_PROMPT_LOOKUP}, got {max_n}; "
            "the host matcher sizes its suffix window for that maximum."
        )
    if max_n > 16:
        logger.warning(
            "prompt_lookup_max=%d scans up to %d-token windows per position; "
            "the host matcher cost grows with it.",
            max_n,
            max_n,
        )
    if max_n > model_config.max_model_len:
        logger.warning(
            "prompt_lookup_max=%d exceeds max_model_len=%d; longer windows can "
            "never match.",
            max_n,
            model_config.max_model_len,
        )

    budget = config.scheduler_config.max_num_batched_tokens
    if budget is not None:
        if budget < k + 1:
            raise ValueError(
                f"max_num_batched_tokens={budget} cannot schedule one {k + 1}-token "
                "verification step. Raise it to at least num_speculative_tokens + 1."
            )

    compilation_config = getattr(config, "compilation_config", None)
    sizes = getattr(compilation_config, "compile_sizes", None)
    if sizes:
        if max(sizes) < k + 1:
            raise ValueError(
                f"compile_sizes={sorted(sizes)} has no bucket for a {k + 1}-token "
                "verification step. Add num_speculative_tokens + 1."
            )
        first = min(size for size in sizes if size >= k + 1)
        if first > 2 * (k + 1):
            logger.warning(
                "compile_sizes has no bucket between %d and %d verification tokens; "
                "a short verify batch pads to %d. Add %d for the smallest batch.",
                k + 1,
                2 * (k + 1),
                first,
                k + 1,
            )


@contextmanager
def spyre_ngram_speculator_override() -> Iterator[None]:
    """Point upstream's N-gram method at the Spyre speculator for one construction.

    Upstream resolves ``speculator_config.speculator_class`` while the model runner is
    built. The override is scoped so it cannot leak into a later engine or test; the
    upstream platform hook for this is the first upstreaming item in the design.
    """
    from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramSpeculatorConfig

    previous = NgramSpeculatorConfig.speculator_class
    NgramSpeculatorConfig.speculator_class = _SPYRE_NGRAM_SPECULATOR
    try:
        yield
    finally:
        NgramSpeculatorConfig.speculator_class = previous
