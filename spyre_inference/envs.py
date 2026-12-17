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

"""Central registry for spyre-inference environment variables.

Every ``SPYRE_*`` knob lives in ``environment_variables`` below. Read one as a
module attribute (``spyre_inference.envs.SPYRE_NUM_CPUS``); the value is
computed from the environment on first access and then cached, so set the env
var before the value is first read. ``docs/user_guide/env_vars.md`` renders the
table below directly from this file, so keep each entry's comment accurate.
"""

import os
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    # Declarations so type checkers and IDEs resolve the lazily-provided
    # module attributes. Keep in sync with ``environment_variables``.
    SPYRE_DEVICES: str | None = None
    SPYRE_MRV2_KERNELS: str = "host"
    SPYRE_COMPILE_GRANULARITY: str = "block"
    SPYRE_COMPILE_GUARD: str = "warn"
    SPYRE_ATTN_PROFILING: bool = False
    SPYRE_ATTN_QUERY_BUCKETS: str | None = None
    SPYRE_ATTN_MAX_CORES: int = 0
    SPYRE_JAGGED_DECODE: bool = True
    SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS: int = 32
    SPYRE_BLOCKED_TRANSPOSE: bool = True
    SPYRE_KERNEL_CACHE: bool = False
    SPYRE_LOGITS_CPU_GATHER: bool = False
    SPYRE_DEVICE_GREEDY: bool = True
    SPYRE_MAX_NUM_PARTIAL_PREFILLS: int = 1
    SPYRE_MOE_GATHERED_MAX_TOKENS: int = 8
    SPYRE_MOE_CHUNKS: int | None = None
    SPYRE_MOE_PREP_THREADS: int = 0
    SPYRE_MOE_IMPL: str = "current"
    SPYRE_MOE_SPARSE_MIN_TOKENS: int = 2560
    SPYRE_NUM_CPUS: int = 0
    SPYRE_PARALLEL_WARMUP_PRECOMPILE: int = 0
    SPYRE_UPDATE_THREAD_CONFIG: bool = True
    SPYRE_VISION_BLOCKS_PER_STEP: int | None = None

_cache: dict[str, Any] = {}


# --8<-- [start:env-vars-definition]
def _default_sparse_min_tokens() -> int:
    """2560 tokens on the torch-spyre the sparse path is tuned for (it has
    nested_tile_read_elision and the fix that lets sparse_moe._token_split_hint keep
    the expert matmuls from splitting K), 4608 elsewhere."""
    try:
        from torch_spyre._inductor import config as spyre_config
    except ImportError:
        return 4608
    return 2560 if hasattr(spyre_config, "nested_tile_read_elision") else 4608


environment_variables: dict[str, Callable[[], Any]] = {
    # Comma-separated Spyre device indices to run on, mapping each tensor-parallel
    # local rank to a physical card. Unset lets the runtime pick the default device(s).
    "SPYRE_DEVICES": lambda: os.getenv("SPYRE_DEVICES"),
    # What runs Model Runner V2's (MRV2's) Triton kernels:
    #  - "host": the csrc/ host ops kernels.bind() puts in their place; vLLM never
    #    sees Triton (default, every arch)
    #  - "triton": upstream's kernels on triton-cpu (x86 only; the parity reference,
    #    installed by the opt-in triton-cpu dependency group)
    "SPYRE_MRV2_KERNELS": lambda: os.getenv("SPYRE_MRV2_KERNELS") or "host",
    # Granularity of the decoder's torch.compile graph:
    #  - "block": compile one transformer block at a time (default)
    #  - "model": compile the whole model as a single graph
    "SPYRE_COMPILE_GRANULARITY": lambda: os.getenv("SPYRE_COMPILE_GRANULARITY") or "block",
    # What to do when a model block, attention kernel or the lm_head compiles *after*
    # warmup, which costs a full Inductor compile mid-request:
    #  - "off": nothing
    #  - "warn": log each distinct violation (default)
    #  - "error": raise. Use in CI to keep a warmup-coverage regression from landing,
    #    bearing in mind it catches most but not all: torch runs its compile-start
    #    callbacks only when a process-wide pending counter goes 0 -> 1, so a compile
    #    starting while another is in flight goes unreported.
    # torch-spyre compiles every eager aten op, so those compiles continue for the
    # whole run; they are never reported.
    "SPYRE_COMPILE_GUARD": lambda: os.getenv("SPYRE_COMPILE_GUARD") or "warn",
    # When "1", wrap attention forward/softmax in torch.profiler.record_function
    # spans for kineto trace capture. Off by default: profiled runs are not
    # wall-clock comparable.
    "SPYRE_ATTN_PROFILING": lambda: bool(int(os.getenv("SPYRE_ATTN_PROFILING", "0"))),
    # Comma-separated query_len buckets to record, unset uses the default buckets
    # [1] + multiples of min(512, max_num_batched_tokens) up to max_num_batched_tokens.
    "SPYRE_ATTN_QUERY_BUCKETS": lambda: os.getenv("SPYRE_ATTN_QUERY_BUCKETS"),
    # Core cap for the attention compile only, leaving the rest of the model on all 32.
    # "0" (default) lets the LX path pick its own cap and leaves the others uncapped.
    "SPYRE_ATTN_MAX_CORES": lambda: int(os.getenv("SPYRE_ATTN_MAX_CORES", "0")),
    # When "1" (default), a decode batch spanning several KV buckets runs one batched
    # dispatch per bucket group instead of padding every sequence to the longest.
    "SPYRE_JAGGED_DECODE": lambda: bool(int(os.getenv("SPYRE_JAGGED_DECODE", "1"))),
    # The most chunks, the for_each_tile loop count, one shared-slot batched decode call runs:
    # "32" by default. A shorter range costs every launch less host time; a batch needing more
    # chunks runs as several calls. Raised to what one max_model_len sequence needs if it is
    # below. "0" or below: no cap, the range reaches what max_num_seqs sequences at
    # max_model_len need, so a batch never splits.
    "SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS": lambda: int(
        os.getenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", "32")
    ),
    # When "1" (default), build each linear layer's transposed weight on the host in
    # blocks of source rows. A plain `w.t().contiguous()` copies on one thread; the
    # blocked copy runs on torch's CPU threads and cuts model load time. Bit-identical.
    # Set to "0" when torch runs far more threads than the CPUs it gets (e.g. with
    # SPYRE_UPDATE_THREAD_CONFIG=0 in a CPU-limited pod): there it is slower.
    "SPYRE_BLOCKED_TRANSPOSE": lambda: bool(int(os.getenv("SPYRE_BLOCKED_TRANSPOSE", "1"))),
    # When "1", reuse compiled Spyre kernels across processes by caching them on
    # disk. Off by default. TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 disables the cache
    # even when this flag is enabled.
    "SPYRE_KERNEL_CACHE": lambda: os.getenv("SPYRE_KERNEL_CACHE", "0") == "1",
    # When "1", each TP rank copies only its vocab shard of the logits to the host and the
    # shards are gathered on the CPU. Needs OMP_WAIT_POLICY=PASSIVE (spinning OpenMP
    # threads otherwise slow the next step).
    "SPYRE_LOGITS_CPU_GATHER": lambda: os.getenv("SPYRE_LOGITS_CPU_GATHER", "0") == "1",
    # On by default: an all-greedy batch with no penalties, masks, logprobs or structured
    # outputs takes torch.argmax on the card and copies back only the token ids, for the
    # models device_greedy.model_supported lists. "0" turns it off. With tensor parallel each
    # card takes the argmax over its vocab shard and only the [B] values and ids are gathered.
    "SPYRE_DEVICE_GREEDY": lambda: os.getenv("SPYRE_DEVICE_GREEDY", "1") == "1",
    # Maximum number of sequences allowed to prefill in the same batch. "1" (default)
    # serialises prefills, so a batch spends the whole token budget on one prompt
    # instead of topping itself up with a short chunk of the next. Any non-positive
    # value removes the cap, as does a pooling runner, which never decodes.
    "SPYRE_MAX_NUM_PARTIAL_PREFILLS": lambda: int(os.getenv("SPYRE_MAX_NUM_PARTIAL_PREFILLS", "1")),
    # Largest packed-token count handled by a compiled loop of single-token gathered kernels.
    # Larger batches use one all-expert kernel because its fixed weight-read cost is amortized.
    # "8" (default) is measured on gemma-4-26B-A4B: gathered wins up to 8 at TP1 and TP4.
    "SPYRE_MOE_GATHERED_MAX_TOKENS": lambda: int(os.getenv("SPYRE_MOE_GATHERED_MAX_TOKENS", "8")),
    # Override the automatically selected hidden-axis chunk count for gathered MoE. Unset
    # derives it from top_k, stick alignment and the core count.
    "SPYRE_MOE_CHUNKS": lambda: (
        int(value) if (value := os.getenv("SPYRE_MOE_CHUNKS")) is not None else None
    ),
    # Threads that relayout and copy the routed-expert stacks of different MoE layers to the
    # device at the same time during load. "0" (default) uses min(8, torch threads), this
    # worker's share of the CPU budget, at most 16; "1" prepares one layer after another.
    "SPYRE_MOE_PREP_THREADS": lambda: int(os.getenv("SPYRE_MOE_PREP_THREADS", "0")),
    "SPYRE_MOE_IMPL": lambda: os.getenv("SPYRE_MOE_IMPL", "current"),
    # Smallest prefill chunk SPYRE_MOE_IMPL=sparse/sparse_prefill routes through the
    # RFC 48 sparse experts. Every expert runs at least one tile at a fixed cost per
    # tile, so smaller chunks are faster on the current path. Gemma 4 26B-A4B layer 0
    # (TP1, real router), current/sparse ms: with K-split expert matmuls 124/151 at 4096
    # tokens and 267/155 at 6144; with the token-split hint 61/67 at 2048, 74/66 at 2560.
    "SPYRE_MOE_SPARSE_MIN_TOKENS": lambda: int(
        os.getenv("SPYRE_MOE_SPARSE_MIN_TOKENS") or _default_sparse_min_tokens()
    ),
    # Forked processes compiling the warm-up buckets' graphs side by side; "0" (default)
    # compiles them in order. Capped at this rank's torch thread count. Each one takes about
    # 1 GB of host memory (torch-spyre's measurement).
    "SPYRE_PARALLEL_WARMUP_PRECOMPILE": lambda: int(
        os.getenv("SPYRE_PARALLEL_WARMUP_PRECOMPILE", "0")
    ),
    # CPU budget used to size thread pools. "0" (default) auto-detects the budget
    # (cgroup CPU quota, then physical core count).
    "SPYRE_NUM_CPUS": lambda: int(os.getenv("SPYRE_NUM_CPUS", "0")),
    # When "1" (default), clamp the CPU threading env vars (OMP_NUM_THREADS and
    # friends) to the detected budget to avoid thread oversubscription in
    # CPU-limited containers. Set to "0" to leave them untouched and only warn.
    "SPYRE_UPDATE_THREAD_CONFIG": lambda: bool(int(os.getenv("SPYRE_UPDATE_THREAD_CONFIG", "1"))),
    # Vision encoder blocks run per engine step while other requests are
    # running, so an image's encoder pass spreads over several steps instead of stalling
    # every running decode for its whole length. The image's prefill waits until its pass
    # completes. Unset (default): 10 for Gemma 4, 8 for Ministral, 7 for Granite Vision, off
    # otherwise; an empty value counts as unset. "0" encodes each image in one step. Compiled
    # vision towers only.
    "SPYRE_VISION_BLOCKS_PER_STEP": lambda: (
        int(value) if (value := os.getenv("SPYRE_VISION_BLOCKS_PER_STEP")) else None
    ),
}
# --8<-- [end:env-vars-definition]


def __getattr__(name: str) -> Any:
    if name in _cache:
        return _cache[name]
    if name in environment_variables:
        value = environment_variables[name]()
        _cache[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return list(environment_variables.keys())


def clear_env_cache() -> None:
    """Drop cached values so the next access re-reads the environment."""
    _cache.clear()
