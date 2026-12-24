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

"""Shared helpers for e2e tests."""

from __future__ import annotations

import gc
import os

from spyre_testing_plugin.hf_revisions import hf_revision


def generate(
    model: str,
    tp: int,
    enforce_eager: bool,
    compilation_config: dict | None = None,
    hf_overrides=None,
) -> list[list[int]]:
    """Run vllm.LLM.generate and return per-prompt token-id lists.

    Shuts down the engine and waits for Spyre device release before returning.
    The post-shutdown assertion sits outside the ``finally`` block so a
    generate failure does not mask the device-release failure's own traceback.
    """
    from spyre_testing_plugin.vfio_reaper import wait_until_card_free
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        revision=hf_revision(model),
        tokenizer_revision=hf_revision(model),
        tensor_parallel_size=tp,
        dtype="float16",
        enforce_eager=enforce_eager,
        max_model_len=128,
        max_num_seqs=2,
        **({"compilation_config": compilation_config} if compilation_config is not None else {}),
        **({"hf_overrides": hf_overrides} if hf_overrides is not None else {}),
    )
    try:
        outs = llm.generate(
            ["Hello, world!", "The capital of France is"],
            SamplingParams(max_tokens=8, temperature=0.0),
        )
        result = [list(o.outputs[0].token_ids) for o in outs]
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=60)
        del llm
        gc.collect()
        freed = wait_until_card_free(exclude_pids={os.getpid()}, timeout=60)
    # Outside the finally, where a generate failure would mask this check's own.
    assert freed, "Spyre devices were not released after LLM shutdown"
    return result


def check_sliced_image_behind_decode(
    llm, text_conversation: list, image_conversation: list, max_tokens: int
) -> None:
    """Send a text request and an image request together, and check the image was encoded
    over several steps to what one encoder call gives.

    Needs ``max_num_seqs=2``, ``SPYRE_MAX_NUM_PARTIAL_PREFILLS=1`` and
    ``VLLM_ALLOW_INSECURE_SERIALIZATION=1``, which ``collective_rpc`` needs for the probes.
    """
    from vllm import SamplingParams

    def record_slices(worker):
        manager = worker.model_runner.model_state.encoder_runner.cudagraph_manager
        manager.advances, manager.finished = 0, []
        run_slices, finish_item = manager.run_slices, manager.finish_item

        def recording_run(slices, device):
            manager.advances += sum(n is not None for n in slices.run.values())
            return run_slices(slices, device)

        def recording_finish(state, mm_kwargs):
            import torch

            output = finish_item(state, mm_kwargs)
            (one_shot,) = manager.execute(mm_kwargs)
            # Compared here: tensors come back from collective_rpc as strings.
            try:
                torch.testing.assert_close(output.cpu(), one_shot.cpu())
                manager.finished.append(None)
            except AssertionError as mismatch:
                manager.finished.append(str(mismatch))
            return output

        manager.run_slices, manager.finish_item = recording_run, recording_finish

    def recorded_slices(worker):
        manager = worker.model_runner.model_state.encoder_runner.cudagraph_manager
        return manager.advances, manager.finished

    llm.collective_rpc(record_slices)
    outputs = llm.chat(
        [text_conversation, image_conversation],
        [
            # Long enough to keep decoding until the image's pass finishes.
            SamplingParams(max_tokens=64, temperature=0.0),
            SamplingParams(max_tokens=max_tokens, temperature=0.0),
        ],
    )

    assert all(o.outputs[0].text.strip() for o in outputs), "empty generation"
    ((advances, finished),) = llm.collective_rpc(recorded_slices)
    assert advances > 0, "the image was encoded in one step, not sliced"
    (mismatch,) = finished
    assert mismatch is None, mismatch
