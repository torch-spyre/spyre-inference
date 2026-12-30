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

"""Device random sampling, checked on CPU.

The card runs the same functions with torch-spyre's stateless Threefry RNG, which is
stubbed here with a per-row seeded CPU generator. ``gumbel_max_token_ids`` is the argmax
of the masked scores plus Gumbel noise; it is not the host Gumbel kernel's token.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from spyre_testing_plugin.pytest_plugin import spyre_device_count

from spyre_inference.v1.sample import device_greedy
from spyre_inference.v1.sample import device_random as dr

VOCAB = 64
PADDED = 96
NUM_REQS = 4


def _field(values) -> SimpleNamespace:
    return SimpleNamespace(np=np.asarray(values))


def _runner(
    *,
    temperature=0.8,
    top_k=VOCAB,
    top_p=1.0,
    min_p=0.0,
    needs=None,
    other=False,
    ready=True,
    tp=1,
    pp=1,
    logprobs=None,
    **overrides,
):
    """The attributes ``eligible`` reads, for NUM_REQS plain temperature requests."""
    n = NUM_REQS
    own = (temperature != 1.0) or (top_k != VOCAB) or (top_p != 1.0)
    states = SimpleNamespace(
        vocab_size=VOCAB,
        temperature=_field(np.full(n, temperature, np.float32)),
        top_k=_field(np.full(n, top_k, np.int32)),
        top_p=_field(np.full(n, top_p, np.float32)),
        min_p=_field(np.full(n, min_p, np.float32)),
    )
    sampler = SimpleNamespace(
        trace_replay_state=None,
        return_sampling_mask=False,
        compute_nans=False,
        sampling_states=states,
        needs_logits_processing=np.full(n, own if needs is None else needs),
        may_mask_logits=np.full(n, other),
        get_logprobs_dims=lambda idx: logprobs,
    )
    parallel = SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=pp)
    runner = SimpleNamespace(
        device_random_ready=ready,
        vllm_config=SimpleNamespace(parallel_config=parallel),
        speculator=None,
        batch_sharder=None,
        sampler=sampler,
    )
    for name, value in overrides.items():
        setattr(sampler if hasattr(sampler, name) else runner, name, value)
    return runner


def _batch(structured: bool = False, num_reqs: int = NUM_REQS) -> SimpleNamespace:
    return SimpleNamespace(
        num_reqs=num_reqs,
        idx_mapping_np=np.arange(num_reqs),
        has_structured_output_reqs=structured,
    )


def test_plain_temperature_batch_is_eligible() -> None:
    assert dr.eligible(_runner(), _batch(), None)
    assert dr.eligible(_runner(temperature=1.0, needs=False), _batch(), None)


def test_tensor_parallel_is_eligible_from_tp_min_rows() -> None:
    assert dr.eligible(_runner(tp=4), _batch(), None)
    assert dr.eligible(_runner(tp=4), _batch(num_reqs=device_greedy.TP_MIN_ROWS), None)
    assert not dr.eligible(_runner(tp=4), _batch(num_reqs=1), None)
    assert not dr.eligible(_runner(pp=2), _batch(), None)


def test_anything_else_stays_on_the_host() -> None:
    assert not dr.eligible(_runner(ready=False), _batch(), None)
    assert not dr.eligible(_runner(temperature=0.0), _batch(), None)  # greedy rows
    assert not dr.eligible(_runner(min_p=0.1), _batch(), None)
    # top-k and top-p do not compile on torch-spyre yet
    assert not dr.eligible(_runner(top_k=8), _batch(), None)
    assert not dr.eligible(_runner(top_p=0.9), _batch(), None)
    assert not dr.eligible(_runner(), _batch(structured=True), None)
    assert not dr.eligible(_runner(), _batch(), object())  # grammar bitmask
    assert not dr.eligible(_runner(logprobs=(1, 0)), _batch(), None)
    assert not dr.eligible(_runner(speculator=object()), _batch(), None)
    assert not dr.eligible(_runner(compute_nans=True), _batch(), None)
    assert not dr.eligible(_runner(return_sampling_mask=True), _batch(), None)
    assert not dr.eligible(_runner(trace_replay_state=object()), _batch(), None)
    assert not dr.eligible(_runner(masked_token_ids=torch.tensor([1, 2])), _batch(), None)


@pytest.mark.parametrize("temperature", [float("nan"), float("inf"), -0.5])
def test_invalid_temperatures_stay_on_the_host(temperature) -> None:
    runner = _runner(temperature=temperature)
    assert not dr.eligible(runner, _batch(), None)
    reason = dr.temperature_only_refusal(runner.sampler, np.arange(NUM_REQS), require_sampled=True)
    assert reason == "an invalid temperature"


@pytest.mark.parametrize("attr", ["sampling_states", "may_mask_logits", "needs_logits_processing"])
def test_missing_sampler_state_stays_on_the_host(attr) -> None:
    runner = _runner()
    delattr(runner.sampler, attr)
    assert not dr.eligible(runner, _batch(), None)
    assert dr.temperature_only_refusal(runner.sampler, np.arange(NUM_REQS)) == (
        "the sampler state cannot be read"
    )


def test_malformed_sampler_state_stays_on_the_host() -> None:
    runner = _runner()
    runner.sampler.sampling_states.temperature = SimpleNamespace(np=42)
    assert not dr.eligible(runner, _batch(), None)
    assert dr.temperature_only_refusal(runner.sampler, np.arange(NUM_REQS)) == (
        "the sampler state cannot be read"
    )


def test_penalties_and_other_processors_stay_on_the_host() -> None:
    # Plain temperature 1.0 needs no processing, so a row that still needs it has a
    # penalty, logit bias, bad words or a thinking budget.
    assert not dr.eligible(_runner(temperature=1.0, needs=True), _batch(), None)
    # With T=0.8 the temperature already sets needs_logits_processing, so only
    # may_mask_logits shows the penalty (the case a card run let through).
    assert not dr.eligible(_runner(temperature=0.8, other=True), _batch(), None)
    assert not dr.eligible(_runner(temperature=1.0, needs=False, other=True), _batch(), None)
    assert dr.eligible(_runner(temperature=0.8, other=False), _batch(), None)


def test_sampling_context_restores() -> None:
    assert not dr.sampling_active()
    with dr.activated():
        assert dr.sampling_active()
    assert not dr.sampling_active()


def _fake_uniform(keys: torch.Tensor, cols: int) -> torch.Tensor:
    """CPU stand-in for ``stateless_uniform``: one seeded row per key row, a prefix
    of the same stream for any wider ``cols`` (the stateless op's property)."""
    if keys.dim() == 4:
        seeds = keys[0, :, 0, 0].to(torch.int64)
    else:
        seeds = keys.to(torch.int64)
    rows = seeds.shape[0]
    out = torch.empty(rows, cols)
    for row, seed in enumerate(seeds.tolist()):
        out[row] = torch.rand(cols, generator=torch.Generator().manual_seed(int(seed) & 0x7FFFFFFF))
    return out.clamp(1e-7, 1 - 2**-24)


def _gumbel_reference(values: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    uniform = _fake_uniform(keys, values.shape[-1])
    return torch.argmax(values + (-torch.log(-torch.log1p(-uniform))), dim=-1)


def test_gumbel_max_matches_argmax_of_scores_plus_gumbel(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    torch.manual_seed(0)
    logits = torch.randn(4, VOCAB).half()
    temperature = torch.tensor([0.7, 1.0, 1.3, 0.5])
    keys = torch.tensor([3, 4, 5, 6])
    mask = dr.padding_mask(VOCAB, VOCAB, logits.device)
    got = dr.gumbel_max_token_ids(logits, mask, temperature, keys)
    values = logits.masked_fill(mask, float("-inf")).float() / temperature.unsqueeze(1)
    assert torch.equal(got, _gumbel_reference(values, keys))


def test_gumbel_row_depends_only_on_its_key(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    torch.manual_seed(1)
    row = torch.randn(1, VOCAB).half()
    logits = torch.cat([torch.randn(2, VOCAB).half(), row])
    mask = dr.padding_mask(VOCAB, VOCAB, logits.device)
    alone = dr.gumbel_max_token_ids(row, mask, torch.ones(1), torch.tensor([9]))
    batch = dr.gumbel_max_token_ids(logits, mask, torch.ones(3), torch.tensor([1, 2, 9]))
    assert torch.equal(alone, batch[2:])


def test_padding_columns_take_no_mass(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    logits = torch.full((6, PADDED), -1.0).half()
    logits[:, VOCAB:] = 100  # the lm_head pad columns would win without the mask
    logits[:, 3] = 4
    mask = dr.padding_mask(PADDED, VOCAB, logits.device)
    for seed in range(5):
        keys = torch.arange(6) + 10 * seed
        got = dr.gumbel_max_token_ids(logits, mask, torch.ones(6), keys)
        assert int(got.max()) < VOCAB


@pytest.mark.parametrize("tp", [2, 4])
def test_tp_partials_with_token_id_noise_combine_to_the_tp1_draw(monkeypatch, tp: int) -> None:
    """A token id gets the same uniform on every rank as at TP1; the host pack/combine
    then picks the same winner as the full-vocab Gumbel max."""
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    torch.manual_seed(2)
    rows = 4
    logits = torch.randn(rows, PADDED).half()
    logits[:, VOCAB:] = 100
    pad_mask = dr.padding_mask(PADDED, VOCAB, logits.device)
    temperature = torch.tensor([0.6, 0.8, 1.0, 0.5])
    keys = torch.tensor([31, 32, 33, 34])
    expected = dr.gumbel_max_token_ids(logits, pad_mask, temperature, keys)

    per_rank = PADDED // tp
    gathered = []
    for rank in range(tp):
        start = rank * per_rank
        shard = logits[:, start : start + per_rank]
        local_mask = pad_mask[start : start + per_rank]
        values, ids = dr.gumbel_partial(
            shard, local_mask, temperature, keys, full_cols=PADDED, start=start
        )
        gathered.append(device_greedy.pack_shard(lambda v=values, i=ids: (v, i), start, rows))
    combined = device_greedy.combine_shards(gathered, rows)
    assert torch.equal(combined, expected.to(torch.int64))
    assert int(combined.max()) < VOCAB


def test_sample_runs_the_draw_uncompiled(monkeypatch) -> None:
    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    logits = torch.randn(2, VOCAB).half()
    mask = dr.padding_mask(VOCAB, VOCAB, logits.device)
    keys = torch.tensor([1, 2])
    ids = dr.sample(logits, mask, torch.ones(2), keys, compile_kernel=False)
    assert torch.equal(ids, dr.gumbel_max_token_ids(logits, mask, torch.ones(2), keys))


def test_argmax_skips_the_nan_pass_only_on_the_card() -> None:
    scores = torch.tensor([[0.0, 3.0, 1.0]])
    assert int(dr._argmax(scores)) == 1
    dr._NAN_FIRST = False
    try:
        assert int(dr._argmax(scores)) == 1  # a CPU tensor still takes torch.argmax
    finally:
        dr._NAN_FIRST = True


def test_temperature_is_uploaded_only_when_it_changes(monkeypatch) -> None:
    sent = []
    monkeypatch.setattr(dr, "_temperature_cache", None)
    from spyre_inference.custom_ops import utils

    monkeypatch.setattr(utils, "convert", lambda t, device=None, **_: sent.append(t) or t)
    device = torch.device("cpu")
    first = dr._device_temperature(torch.full((4,), 0.8), device)
    assert dr._device_temperature(torch.full((4,), 0.8), device) is first
    assert len(sent) == 1
    changed = dr._device_temperature(torch.tensor([0.8, 0.8, 0.8, 0.5]), device)
    assert changed is not first and len(sent) == 2
    assert dr._device_temperature(torch.full((8,), 0.8), device) is not changed  # new row count
    assert len(sent) == 3


def test_a_runner_without_the_flag_stays_on_the_host() -> None:
    assert not dr.eligible(SimpleNamespace(), _batch(), None)


def _sample_runner(logits: torch.Tensor, seeds, positions, temperatures):
    """A fake MRV2 runner for ``sample_batch``: state tensors plus a model_state that
    returns the supplied (bucket-padded) logits."""
    import numpy as np

    n = len(seeds)
    states = SimpleNamespace(
        seeds=SimpleNamespace(np=np.asarray(seeds)),
        temperature=SimpleNamespace(np=np.asarray(temperatures, dtype=np.float32)),
    )
    logits_indices = torch.arange(n, dtype=torch.long)
    hidden = torch.zeros(8, 4)
    input_batch = SimpleNamespace(
        idx_mapping_np=np.arange(n),
        logits_indices=logits_indices,
        positions=torch.tensor(positions + [0] * (8 - n), dtype=torch.int64),
        num_reqs=n,
        seq_lens=torch.tensor([10] * n, dtype=torch.int32),
        cu_num_logits=torch.arange(n + 1, dtype=torch.int32),
        idx_mapping=torch.arange(n, dtype=torch.int32),
    )

    class ModelState:
        def compute_sample_logits(self, h):
            return logits

    class Model:
        lm_head = SimpleNamespace(
            shard_indices=SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=VOCAB)
        )

    runner = SimpleNamespace(
        sampler=SimpleNamespace(sampling_states=states),
        model_state=ModelState(),
        model=Model(),
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.zeros(n))),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)
        ),
    )
    return runner, hidden, input_batch


def test_sample_batch_draws_for_real_rows_and_drops_bucket_extras(monkeypatch) -> None:
    import vllm.v1.worker.gpu.input_batch as vllm_input_batch

    monkeypatch.setattr(dr, "_stateless_uniform", _fake_uniform)
    torch.manual_seed(3)
    logits = torch.randn(8, VOCAB).half()
    seeds, positions, temps = [1, 2, 3], [10, 11, 12], [0.8, 0.6, 1.0]
    runner, hidden, batch = _sample_runner(logits, seeds, positions, temps)
    calls = []
    monkeypatch.setattr(
        dr,
        "_logits_processor",
        lambda r: SimpleNamespace(spyre_compile_enabled=False, org_vocab_size=VOCAB),
    )
    seen_keys = {}

    def fake_keys(s, p):
        seen_keys["args"] = (list(s), list(p))
        return torch.tensor(s, dtype=torch.int64)

    monkeypatch.setattr(dr, "row_keys", fake_keys)
    monkeypatch.setattr(
        vllm_input_batch,
        "get_num_sampled_and_rejected",
        lambda num_sampled, seq_lens, cu, idx, prefill: (
            calls.append(1),
            (num_sampled, torch.zeros_like(num_sampled)),
        )[1],
    )
    expected_logits = logits[:3]
    expected = dr.gumbel_max_token_ids(
        expected_logits,
        dr.padding_mask(VOCAB, VOCAB, logits.device),
        torch.tensor(temps, dtype=torch.float32),
        torch.tensor(seeds, dtype=torch.int64),
    )
    output, num_sampled, num_rejected = dr.sample_batch(runner, hidden, batch)
    assert output.sampled_token_ids.squeeze(1).tolist() == expected.tolist()
    assert output.sampled_token_ids.dtype == torch.int64
    assert output.sampled_token_ids.shape == (3, 1)
    assert seen_keys["args"] == (seeds + [0] * 5, positions + [0] * 5)
    assert calls == [1]


def _tp_random_worker(rank: int, world_size: int, port: int, logits, temps, seeds) -> None:
    import torch.distributed as dist
    import vllm.distributed.parallel_state as ps
    from vllm.distributed.parallel_state import GroupCoordinator

    from spyre_inference.v1.sample import device_random as child_dr

    child_dr._stateless_uniform = _fake_uniform
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    ps._TP = GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=rank,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        group_name="tp",
    )
    full = logits.shape[1]
    per_rank = full // world_size
    start = rank * per_rank
    shard = logits[:, start : start + per_rank]
    mask = child_dr.padding_mask(per_rank, max(0, min(VOCAB, start + per_rank) - start), "cpu")
    keys = torch.tensor(seeds, dtype=torch.int64)
    ids = child_dr.sample_tp(
        shard,
        mask,
        torch.tensor(temps, dtype=torch.float32),
        keys,
        start=start,
        full_cols=full,
        compile_kernel=False,
    )
    expected = child_dr.gumbel_max_token_ids(
        logits, child_dr.padding_mask(full, VOCAB, "cpu"), torch.tensor(temps), keys
    )
    assert ids.tolist() == expected.tolist()
    dist.destroy_process_group()


def test_sample_tp_gathers_and_combines_rank_winners() -> None:
    import socket

    import torch.multiprocessing as mp

    world_size = 2
    torch.manual_seed(4)
    logits = torch.randn(4, PADDED).half()
    logits[:, VOCAB:] = 100
    temps = [0.6, 0.8, 1.0, 0.5]
    seeds = [11, 12, 13, 14]
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_tp_random_worker, args=(world_size, port, logits, temps, seeds), nprocs=world_size)


def test_forward_keeps_logits_on_the_card_when_sampling_is_active(monkeypatch) -> None:
    from spyre_inference.custom_ops.logits_processor import SpyreLogitsProcessor

    class Proc(SpyreLogitsProcessor):
        def __init__(self):
            self.org_vocab_size = VOCAB
            self.head_dtype = None
            self.scale = 1.0
            self.soft_cap = None
            self.logits_as_input = False

    torch.manual_seed(5)
    table = torch.randn(8, VOCAB).half()
    head = SimpleNamespace(
        tp_size=4,
        quant_method=SimpleNamespace(apply=lambda layer, x, bias=None: table[: x.shape[0]]),
    )
    hidden = torch.zeros(3, 4, dtype=torch.float16)
    proc = Proc()
    proc.soft_cap = 30.0
    proc.scale = 0.5

    # Under activated(), forward uses the base _apply_head (card logits) and applies
    # the cap and scale on the card, without gathering a TP>1 shard.
    def no_host_copy(*args, **kwargs):
        raise AssertionError("the host-copying _apply_head ran under sampling_active")

    monkeypatch.setattr(SpyreLogitsProcessor, "_apply_head", no_host_copy)
    monkeypatch.setattr(
        SpyreLogitsProcessor,
        "_gather_logits",
        lambda *args, **kwargs: pytest.fail("the active draw gathered the logits"),
    )
    with dr.activated():
        logits = Proc.forward(proc, head, hidden)
    expected = torch.tanh(table[:3] / 30.0) * 30.0 * 0.5
    assert torch.allclose(logits, expected)
    with pytest.raises(AssertionError, match="host-copying"):
        Proc.forward(proc, head, hidden)


def test_card_gumbel_draw_is_deterministic_and_in_vocab() -> None:
    from spyre_testing_plugin.pytest_plugin import spyre_available

    if not spyre_available():
        pytest.skip("requires Spyre hardware")
    from spyre_inference.custom_ops.utils import convert

    device = torch.device("spyre")
    torch.manual_seed(6)
    logits = torch.randn(4, PADDED).half()
    logits[:, VOCAB:] = 100
    mask = dr.padding_mask(PADDED, VOCAB, device)
    logits_dev = convert(logits, device=device)
    temps = torch.tensor([0.6, 0.8, 1.0, 0.5], dtype=torch.float32)
    keys = dr.row_keys([1, 2, 3, 4], [5, 6, 7, 8])
    got = dr.sample(logits_dev, mask, temps, keys, compile_kernel=True)
    got_cpu = convert(got, device="cpu").to(torch.int64)
    assert got_cpu.shape == (4,)
    assert int(got_cpu.max()) < VOCAB
    again = dr.sample(logits_dev, mask, temps, keys, compile_kernel=True)
    assert torch.equal(got_cpu, convert(again, device="cpu").to(torch.int64))

    # A clearly peaked row picks its peak despite the Gumbel noise, while pad
    # columns left at +100 (masked to -inf) stay out of reach.
    peaked = torch.full((4, PADDED), -50.0, dtype=torch.float16)
    peaked[:, VOCAB:] = 100
    targets = torch.tensor([5, 17, 63, 0])
    peaked[torch.arange(4), targets] = 50.0
    picked = dr.sample(convert(peaked, device=device), mask, temps, keys, compile_kernel=True)
    assert convert(picked, device="cpu").to(torch.int64).tolist() == targets.tolist()

    # The nan_first=False argmax arm runs under compile and matches torch.argmax.
    from vllm.platforms import current_platform

    dr._NAN_FIRST = False
    try:
        compiled = torch.compile(
            dr._argmax,
            backend=current_platform.simple_compile_backend,
            fullgraph=True,
            dynamic=False,
        )
        scores = convert(torch.tensor([[0.0, 3.0, 1.0], [2.0, 0.0, 1.0]]), device=device)
        assert convert(compiled(scores), device="cpu").tolist() == [1, 0]
    finally:
        dr._NAN_FIRST = True


def test_card_tp_partials_with_global_noise_match_the_full_draw() -> None:
    from spyre_testing_plugin.pytest_plugin import spyre_available

    if not spyre_available():
        pytest.skip("requires Spyre hardware")
    from spyre_inference.custom_ops.utils import convert

    device = torch.device("spyre")
    full, vocab, tp = 256, 192, 2
    per_rank = full // tp
    torch.manual_seed(7)
    logits = torch.randn(4, full).half()
    logits[:, vocab:] = 100
    logits_dev = convert(logits, device=device)
    mask_full = dr.padding_mask(full, vocab, device)
    temps = torch.tensor([0.6, 0.8, 1.0, 0.5], dtype=torch.float32)
    keys = dr.row_keys([1, 2, 3, 4], [5, 6, 7, 8])
    temps_dev = convert(temps, device=device)
    keys_dev = convert(keys, device=device)
    expected = convert(
        dr.sample(logits_dev, mask_full, temps, keys, compile_kernel=True), device="cpu"
    ).to(torch.int64)

    gathered = []
    for rank in range(tp):
        start = rank * per_rank
        shard = convert(logits[:, start : start + per_rank].contiguous(), device=device)
        num_real = max(0, min(vocab, start + per_rank) - start)
        mask = dr.padding_mask(per_rank, num_real, device)
        values, ids = dr._tp_kernel(True)(shard, mask, temps_dev, keys_dev, full, start)
        gathered.append(
            device_greedy.pack_shard(
                lambda v=values, i=ids: (convert(v, device="cpu"), convert(i, device="cpu")),
                start,
                4,
            )
        )
    combined = device_greedy.combine_shards(gathered, 4)
    assert torch.equal(combined, expected)


def _warm_runner(compute_logits):
    shard = SimpleNamespace(
        org_vocab_start_index=0, org_vocab_end_index=VOCAB, padded_org_vocab_end_index=VOCAB
    )
    wrapper = SimpleNamespace(
        lm_head=SimpleNamespace(shard_indices=shard, org_vocab_size_padded=VOCAB),
        compute_logits=compute_logits,
    )
    return SimpleNamespace(
        model=wrapper,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)
        ),
    )


def test_warm_compiles_the_draw_on_card_logits(monkeypatch) -> None:
    monkeypatch.setattr(
        dr,
        "_logits_processor",
        lambda r: SimpleNamespace(spyre_compile_enabled=False, org_vocab_size=VOCAB),
    )
    monkeypatch.setattr(dr, "_logits_on_card", lambda logits: True)
    monkeypatch.setattr(dr, "row_keys", lambda s, p: torch.tensor(s))
    seen = {}
    monkeypatch.setattr(
        dr,
        "sample",
        lambda logits, mask, temp, keys, *, compile_kernel: seen.update(
            rows=logits.shape[0], compile=compile_kernel
        )
        or torch.zeros(logits.shape[0], dtype=torch.long),
    )
    logits = torch.zeros(3, VOCAB, dtype=torch.float16)
    runner = _warm_runner(lambda h: logits)
    assert dr.warm(runner, torch.zeros(3, 4)) is True
    assert seen == {"rows": 3, "compile": False}


def test_warm_refuses_cpu_logits_and_draw_failures(monkeypatch) -> None:
    monkeypatch.setattr(
        dr,
        "_logits_processor",
        lambda r: SimpleNamespace(spyre_compile_enabled=False, org_vocab_size=VOCAB),
    )
    cpu_runner = _warm_runner(lambda h: torch.zeros(h.shape[0], VOCAB))
    assert dr.warm(cpu_runner, torch.zeros(3, 4)) is False

    def boom(h):
        raise RuntimeError("draw failed")

    assert dr.warm(_warm_runner(boom), torch.zeros(3, 4)) is False


def test_warm_refuses_an_out_of_vocabulary_draw(monkeypatch) -> None:
    monkeypatch.setattr(
        dr,
        "_logits_processor",
        lambda r: SimpleNamespace(spyre_compile_enabled=False, org_vocab_size=VOCAB),
    )
    monkeypatch.setattr(dr, "_logits_on_card", lambda logits: True)
    monkeypatch.setattr(dr, "row_keys", lambda s, p: torch.tensor(s))
    logits = torch.zeros(2, VOCAB, dtype=torch.float16)
    runner = _warm_runner(lambda h: logits)
    monkeypatch.setattr(
        dr,
        "sample",
        lambda *a, **k: torch.tensor([0, VOCAB], dtype=torch.long),
    )
    assert dr.warm(runner, torch.zeros(2, 4)) is False


def test_sample_batch_takes_the_tp_path_when_enabled(monkeypatch) -> None:
    import vllm.v1.worker.gpu.input_batch as vllm_input_batch

    torch.manual_seed(8)
    logits = torch.randn(8, VOCAB).half()
    seeds, positions, temps = [1, 2, 3], [10, 11, 12], [0.8, 0.6, 1.0]
    runner, hidden, batch = _sample_runner(logits, seeds, positions, temps)
    runner.model.lm_head = SimpleNamespace(
        shard_indices=SimpleNamespace(org_vocab_start_index=128, org_vocab_end_index=192),
        org_vocab_size_padded=384,
    )
    monkeypatch.setattr(
        dr,
        "_logits_processor",
        lambda r: SimpleNamespace(spyre_compile_enabled=False, org_vocab_size=384),
    )
    monkeypatch.setattr(dr, "_tp_size", lambda r: 4)
    monkeypatch.setattr(dr, "row_keys", lambda s, p: torch.tensor(s, dtype=torch.int64))
    monkeypatch.setattr(
        vllm_input_batch,
        "get_num_sampled_and_rejected",
        lambda num_sampled, *args: (num_sampled, torch.zeros_like(num_sampled)),
    )
    seen = {}

    def fake_sample_tp(logits, mask, temperature, keys, *, start, full_cols, compile_kernel):
        seen.update(
            rows=logits.shape[0],
            temps=temperature.tolist(),
            keys=keys.tolist(),
            start=start,
            full_cols=full_cols,
            compile_kernel=compile_kernel,
        )
        return torch.arange(logits.shape[0], dtype=torch.int64) + 4

    monkeypatch.setattr(dr, "sample_tp", fake_sample_tp)
    output, _, _ = dr.sample_batch(runner, hidden, batch)
    assert output.sampled_token_ids.squeeze(1).tolist() == [4, 5, 6]
    assert seen.pop("temps") == pytest.approx(temps + [1.0] * 5)
    assert seen == {
        "rows": 8,
        "keys": seeds + [0] * 5,
        "start": 128,
        "full_cols": 384,
        "compile_kernel": False,
    }


def _tp_cols_runner(tp: int, *, start: int, end: int, padded: int | None = 384):
    head = SimpleNamespace(
        shard_indices=SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=end),
    )
    if padded is not None:
        head.org_vocab_size_padded = padded
    return SimpleNamespace(
        model=SimpleNamespace(lm_head=head),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=1)
        ),
    )


def test_tp_full_cols_reads_the_padded_vocab_and_rejects_an_oversized_shard(monkeypatch) -> None:
    monkeypatch.setattr(
        dr,
        "_logits_processor",
        lambda r: SimpleNamespace(spyre_compile_enabled=False, org_vocab_size=288),
    )
    single = _tp_cols_runner(1, start=0, end=64)
    assert dr._tp_full_cols(single, torch.zeros(2, 64)) == 64
    runner = _tp_cols_runner(4, start=256, end=384)
    assert dr._tp_full_cols(runner, torch.zeros(2, 128)) == 384
    # The shard's padded width may not extend past the padded full vocabulary.
    with pytest.raises(RuntimeError, match="exceeds"):
        dr._tp_full_cols(runner, torch.zeros(2, 192))
    with pytest.raises(RuntimeError, match="org_vocab_size_padded"):
        dr._tp_full_cols(_tp_cols_runner(4, start=0, end=64, padded=None), torch.zeros(2, 64))


def test_warm_tp_agrees_the_preconditions_and_runs_the_tp_draw(monkeypatch) -> None:
    monkeypatch.setattr(
        dr,
        "_logits_processor",
        lambda r: SimpleNamespace(spyre_compile_enabled=False, org_vocab_size=VOCAB),
    )
    monkeypatch.setattr(dr, "_logits_on_card", lambda logits: True)
    monkeypatch.setattr(dr, "row_keys", lambda s, p: torch.tensor(s))
    logits = torch.zeros(3, VOCAB, dtype=torch.float16)
    runner = _warm_runner(lambda h: logits)
    runner.vllm_config.parallel_config.tensor_parallel_size = 4
    seen = {}
    monkeypatch.setattr(
        dr,
        "_tp_all_ok",
        lambda ok, tp: seen.update(agreed=(ok, tp)) or ok,
    )
    monkeypatch.setattr(
        dr,
        "sample_tp",
        lambda logits, mask, temp, keys, *, start, full_cols, compile_kernel: seen.update(
            draw=(logits.shape[0], start, full_cols, compile_kernel)
        )
        or torch.zeros(logits.shape[0], dtype=torch.long),
    )
    assert dr.warm(runner, torch.zeros(3, 4)) is True
    assert seen == {
        "agreed": (True, 4),
        "draw": (3, 0, VOCAB, False),
    }


def test_warm_tp_disarms_when_another_rank_refuses(monkeypatch) -> None:
    monkeypatch.setattr(
        dr,
        "_logits_processor",
        lambda r: SimpleNamespace(spyre_compile_enabled=False, org_vocab_size=VOCAB),
    )
    monkeypatch.setattr(dr, "_logits_on_card", lambda logits: True)
    logits = torch.zeros(3, VOCAB, dtype=torch.float16)
    runner = _warm_runner(lambda h: logits)
    runner.vllm_config.parallel_config.tensor_parallel_size = 4
    monkeypatch.setattr(dr, "_tp_all_ok", lambda ok, tp: False)
    monkeypatch.setattr(dr, "sample_tp", lambda *a, **k: pytest.fail("the draw ran while disarmed"))
    assert dr.warm(runner, torch.zeros(3, 4)) is False


@pytest.mark.uses_subprocess
@pytest.mark.distributed_tp4
@pytest.mark.skipif(
    spyre_device_count() < 4,
    reason="needs >=4 Spyre cards; skipping TP=4 on-card random test",
)
def test_card_tp4_draw_matches_the_full_draw(run_tp_probe) -> None:
    # Each card draws its shard partial with full-vocab token-id noise, the host
    # pack/gather/combine picks the winner, and the TP preconditions agree.
    run_tp_probe("device_random_tp", world_size=4, timeout=600.0)


def test_runner_takes_the_random_path_only_when_eligible(monkeypatch) -> None:
    from spyre_inference.v1.sample import device_greedy as dg
    from spyre_inference.v1.sample import device_verify as dv
    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2

    runner = object.__new__(SpyreModelRunnerV2)
    runner.device_greedy_ready = False
    marker = (object(), object(), object())
    monkeypatch.setattr(dg, "eligible", lambda *args: False)
    monkeypatch.setattr(dr, "eligible", lambda *args: True)
    monkeypatch.setattr(dr, "sample_batch", lambda *args: marker)
    assert runner.sample(torch.zeros(1, 1), object(), None) is marker

    host = (object(), object(), object())
    monkeypatch.setattr(dr, "eligible", lambda *args: False)
    monkeypatch.setattr(dv, "refusal_reason", lambda *args: "a test refusal")
    monkeypatch.setattr(
        SpyreModelRunnerV2.__mro__[1], "sample", lambda self, *args: host, raising=False
    )
    assert runner.sample(torch.zeros(1, 1), object(), None) is host
