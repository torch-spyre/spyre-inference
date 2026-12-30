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
"""TP=N probe dispatcher.

Each probe exercises one collective on a real spyreccl device_group.
The shared `main()` prologue handles env-rendezvous, vllm config, and
worker-distributed-env init, then dispatches to the requested probe.

Tests invoke this via the `run_tp_probe` fixture in
tests/plugin/spyre_testing_plugin/pytest_plugin.py, which spawns one
subprocess per rank. To run a probe directly for debugging:

    RANK=0 WORLD_SIZE=2 LOCAL_RANK=0 LOCAL_WORLD_SIZE=2 \\
    MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 \\
    python tests/probes/tp_probe.py --probe native_all_reduce

(Spawn a second shell with RANK=1 to actually complete the collective.)

This file is run as a script in a subprocess; it is never imported by
the main pytest process. That keeps `torch_spyre` out of the parent
process — same architectural rule as the rest of the spyre-touching
tests in this directory.
"""

import argparse
import os
import sys

import torch
import torch.distributed as dist


def probe_native_all_reduce(device, device_group, world_size, rank):
    """Raw `dist.all_reduce` on the spyreccl device_group."""
    t = torch.full((1024,), float(rank + 1), dtype=torch.float16, device=device)
    dist.all_reduce(t, group=device_group)
    expected = float(sum(range(1, world_size + 1)))
    torch.testing.assert_close(t.cpu(), torch.full_like(t.cpu(), expected))


def probe_native_all_gather_list(device, device_group, world_size, rank):
    """Raw `dist.all_gather` (list form) on the spyreccl device_group."""
    t = torch.full((1024,), float(rank + 1), dtype=torch.float16, device=device)
    out_list = [torch.empty((1024,), dtype=torch.float16, device=device) for _ in range(world_size)]
    dist.all_gather(out_list, t, group=device_group)
    for r, o in enumerate(out_list):
        torch.testing.assert_close(o.cpu(), torch.full((1024,), float(r + 1), dtype=torch.float16))


def probe_native_gather(device, device_group, world_size, rank):
    """Raw `dist.gather` to rank 0 on the spyreccl device_group."""
    t = torch.full((1024,), float(rank + 1), dtype=torch.float16, device=device)
    if rank == 0:
        gather_list = [
            torch.empty((1024,), dtype=torch.float16, device=device) for _ in range(world_size)
        ]
    else:
        gather_list = None
    dist.gather(t, gather_list, dst=0, group=device_group)
    if rank == 0:
        for r, o in enumerate(gather_list):
            torch.testing.assert_close(
                o.cpu(), torch.full((1024,), float(r + 1), dtype=torch.float16)
            )


def _group_name(device_group):
    from torch.distributed._functional_collectives import _resolve_group_name

    return _resolve_group_name(device_group)


def probe_functional_all_reduce_eager(device, device_group, world_size, rank):
    """`_c10d_functional.all_reduce` in eager, via spyreccl's native allreduce."""
    t = torch.full((1024,), float(rank + 1), dtype=torch.float16, device=device)
    out = torch.ops._c10d_functional.all_reduce(t, "sum", _group_name(device_group))
    out = torch.ops._c10d_functional.wait_tensor(out)
    expected = float(sum(range(1, world_size + 1)))
    torch.testing.assert_close(out.cpu(), torch.full((1024,), expected, dtype=torch.float16))


def probe_compiled_all_reduce(device, device_group, world_size, rank):
    """`_c10d_functional.all_reduce` compiled, lowering to `spyre::all_reduce_async`."""
    gn = _group_name(device_group)

    def fn(x):
        y = x * 2.0
        out = torch.ops._c10d_functional.all_reduce(y, "sum", gn)
        return torch.ops._c10d_functional.wait_tensor(out)

    t = torch.full((1024,), float(rank + 1), dtype=torch.float16, device=device)
    out = torch.compile(fn, dynamic=False)(t)
    expected = 2.0 * float(sum(range(1, world_size + 1)))
    torch.testing.assert_close(out.cpu(), torch.full((1024,), expected, dtype=torch.float16))


def probe_compiled_all_reduce_multi_round(device, device_group, world_size, rank):
    """`_c10d_functional.all_reduce` compiled, 64 sequential rounds reusing one WSI."""
    gn = _group_name(device_group)
    num_rounds = 64

    def fn(x):
        for _ in range(num_rounds):
            out = torch.ops._c10d_functional.all_reduce(x, "sum", gn)
            x = torch.ops._c10d_functional.wait_tensor(out)
        return x

    t = torch.full((1024,), float(rank + 1), dtype=torch.float16, device=device)
    out = torch.compile(fn, dynamic=False)(t)
    # fp16 saturates after num_rounds sums; no exact value check, just shape
    assert out.shape == t.shape


def probe_compiled_all_reduce_multi_block(device, device_group, world_size, rank):
    """`_c10d_functional.all_reduce` compiled, 32 separately-compiled block fns × 2 rounds."""
    gn = _group_name(device_group)
    num_blocks = 32

    def make_block_fn():
        def block_fn(x):
            # two all_reduces per block, same shape (mimics attn + mlp)
            out = torch.ops._c10d_functional.all_reduce(x, "sum", gn)
            x = torch.ops._c10d_functional.wait_tensor(out)
            out = torch.ops._c10d_functional.all_reduce(x, "sum", gn)
            x = torch.ops._c10d_functional.wait_tensor(out)
            return x

        return torch.compile(block_fn, dynamic=False)

    block_fns = [make_block_fn() for _ in range(num_blocks)]

    t = torch.full((1024,), float(rank + 1), dtype=torch.float16, device=device)
    for fn in block_fns:
        t = fn(t)
    for _ in range(4):
        for fn in block_fns:
            t = fn(t)
    assert t.shape == torch.Size([1024])


def _all_gather_lastdim(x, world_size, gn):
    """vLLM's concat-style all_gather along the last dim, functional-collective form."""
    input_size = x.size()
    out = torch.ops._c10d_functional.all_gather_into_tensor(x, world_size, gn)
    out = torch.ops._c10d_functional.wait_tensor(out)
    out = out.reshape((world_size,) + tuple(input_size))
    out = out.movedim(0, x.dim() - 1)
    return out.reshape(tuple(input_size[:-1]) + (world_size * input_size[-1],))


def probe_compiled_all_gather_lastdim(device, device_group, world_size, rank):
    """Compiled all_gather along the last dim on a stick-aligned width."""
    gn = _group_name(device_group)
    width = 256
    t = torch.full((1, width), float(rank + 1), dtype=torch.float16, device=device)
    out = torch.compile(lambda x: _all_gather_lastdim(x, world_size, gn), dynamic=False)(t)
    out_cpu = out.cpu()
    assert tuple(out_cpu.shape) == (1, width * world_size), out_cpu.shape
    for r in range(world_size):
        torch.testing.assert_close(
            out_cpu[:, r * width : (r + 1) * width],
            torch.full((1, width), float(r + 1), dtype=torch.float16),
        )


def probe_compiled_all_gather_lastdim_unaligned(device, device_group, world_size, rank):
    """Compiled all_gather on a NON-stick-aligned width. Expected to fail.

    24608 is the per-rank vocab-parallel logits width for micro-g3.3-8b at TP=2,
    the shape that forced the padding in `SpyreCommunicator.all_gather`. Reshaping
    cannot rescue it: 24608 = 32 * 769 has no factor of 64.
    """
    gn = _group_name(device_group)
    width = 24608
    t = torch.full((1, width), float(rank + 1), dtype=torch.float16, device=device)
    out = torch.compile(lambda x: _all_gather_lastdim(x, world_size, gn), dynamic=False)(t)
    out_cpu = out.cpu()
    assert tuple(out_cpu.shape) == (1, width * world_size), out_cpu.shape
    for r in range(world_size):
        torch.testing.assert_close(
            out_cpu[:, r * width : (r + 1) * width],
            torch.full((1, width), float(r + 1), dtype=torch.float16),
        )


def _vision_pattern(patches, rank, device):
    """Position-dependent values, so a layout scramble cannot pass as correct. ``idx %
    97`` stays under 2048, where fp16 is exact, so the reduction is bit-exact."""
    idx = torch.arange(patches * 1024, dtype=torch.int32)
    values = (idx % 97).to(torch.float16) * float(rank + 1)
    return values.reshape(1, patches, 1024).to(device)


def probe_all_reduce_vision_rank3(device, device_group, world_size, rank):
    """The vision o_proj reduction. 528 patches once made deeptools' L3 scheduler assert
    building the rank-3 sum kernel; 3120 always built."""
    gn = _group_name(device_group)
    scale = float(sum(range(1, world_size + 1)))
    for patches in (528, 3120):
        t = _vision_pattern(patches, rank, device)
        out = torch.ops._c10d_functional.all_reduce(t, "sum", gn)
        out = torch.ops._c10d_functional.wait_tensor(out)
        expected = _vision_pattern(patches, 0, "cpu") * scale
        torch.testing.assert_close(out.cpu(), expected, atol=0.0, rtol=0.0)
        print(f"[rank {rank}] patches={patches} rank-3 all_reduce exact")


def _all_reduce_rank2_exact(device, device_group, world_size, rank, rows, hidden):
    gn = _group_name(device_group)
    idx = torch.arange(rows * hidden, dtype=torch.int32)
    base = (idx % 97).to(torch.float16).reshape(rows, hidden)
    t = (base * float(rank + 1)).to(device)
    out = torch.ops._c10d_functional.all_reduce(t, "sum", gn)
    out = torch.ops._c10d_functional.wait_tensor(out)
    expected = base * float(sum(range(1, world_size + 1)))
    torch.testing.assert_close(out.cpu(), expected, atol=0.0, rtol=0.0)


def probe_all_reduce_rank2(device, device_group, world_size, rank):
    """A rank-2 [3, 4096] reduction."""
    _all_reduce_rank2_exact(device, device_group, world_size, rank, 3, 4096)


def probe_all_reduce_rank2_prefill(device, device_group, world_size, rank):
    """gemma-4-26B's 64-token prefill reduction, which once found no core split."""
    _all_reduce_rank2_exact(device, device_group, world_size, rank, 64, 2816)


def probe_all_reduce_hidden5120_decode(device, device_group, world_size, rank):
    """Ministral's 1-token TP row-parallel decode. Expected to fail.

    Eager, spyre-comms cannot build a work schedule for this shape and
    `dxp_standalone` exits 1; compiled, the same shape lowers to
    `spyre::all_reduce_async` and works. The mechanism is not stick alignment --
    [1, 5120] is 80 sticks (80 % 32 == 16) and compiles, while 322560 elements
    (5040 sticks, also % 32 == 16) does not. Which sizes build is still unexplained.
    """
    gn = _group_name(device_group)
    t = torch.full((1, 5120), float(rank + 1), dtype=torch.float16, device=device)
    out = torch.ops._c10d_functional.all_reduce(t, "sum", gn)
    out = torch.ops._c10d_functional.wait_tensor(out)
    expected = float(sum(range(1, world_size + 1)))
    torch.testing.assert_close(out.cpu(), torch.full((1, 5120), expected, dtype=torch.float16))


def probe_compiled_all_reduce_padded(device, device_group, world_size, rank):
    """The padded decode reduction as the compiled decoder runs it: eager passes, but
    compiled the pad/all_reduce/unpad go through Inductor's reinplacing and layout
    passes. The unpadded controls isolate the padding from the collective."""
    from spyre_inference.v1.pool import select_rows

    gn = _group_name(device_group)
    scale = float(sum(range(1, world_size + 1)))
    base = (torch.arange(5120, dtype=torch.int32) % 97).to(torch.float16)

    def padded_block(x):
        padded = torch.nn.functional.pad(x, (0, 0, 0, 1))
        out = torch.ops._c10d_functional.all_reduce(padded, "sum", gn)
        out = torch.ops._c10d_functional.wait_tensor(out)
        return select_rows(out, torch.arange(1, dtype=torch.int32, device=out.device))

    def plain_block(x):
        out = torch.ops._c10d_functional.all_reduce(x, "sum", gn)
        return torch.ops._c10d_functional.wait_tensor(out)

    # Every config runs even after one fails: an unpadded collective that is also
    # corrupt would mean padding is a symptom, not the cause.
    configs = (
        ("plain[2,5120]", plain_block, 2),
        ("padded[1,5120]", padded_block, 1),
        ("plain[1,5120]", plain_block, 1),
    )
    failures = []
    for name, body, rows in configs:
        fns = [torch.compile(body, dynamic=False) for _ in range(32)]
        kept = []
        try:
            for i, fn in enumerate(fns):
                t = ((base + float(i)) * float(rank + 1)).reshape(1, 5120)
                t = t.expand(rows, 5120).contiguous().to(device)
                kept.append(fn(t))
        except Exception as exc:  # noqa: BLE001 -- an unbuildable config is a result
            print(f"[rank {rank}] {name} compiled: RAISED {type(exc).__name__}: {exc}")
            failures.append(name)
            continue

        bad = []
        for i, got in enumerate(kept):
            want = ((base + float(i)) * scale).reshape(1, 5120).expand(rows, 5120).contiguous()
            if not torch.equal(got.cpu(), want):
                bad.append(i)
        if bad:
            got = kept[bad[0]].cpu()
            want = ((base + float(bad[0])) * scale).reshape(1, 5120).expand(rows, 5120).contiguous()
            idx = (got != want).nonzero()[0]
            print(
                f"[rank {rank}] {name} compiled: {len(bad)}/32 blocks corrupted "
                f"(first={bad[0]}), element {idx.tolist()} got {got[tuple(idx)]} "
                f"want {want[tuple(idx)]}"
            )
            failures.append(name)
        else:
            print(f"[rank {rank}] {name} compiled: 32 blocks exact")

    if failures:
        raise AssertionError(f"corrupted under compile: {failures}")


def probe_device_random_tp(device, device_group, world_size, rank):
    """Device random sampling at TP: each card's shard partial with full-vocab
    token-id noise combines to the TP1 draw, and the host agreement agrees."""
    import torch

    from spyre_inference.v1.sample import device_random as dr

    ok_true = dr._tp_all_ok(True, world_size)
    ok_false = dr._tp_all_ok(rank != world_size - 1, world_size)
    assert ok_true is True, (rank, ok_true)
    assert ok_false is False, (rank, ok_false)

    full, vocab, rows = 512, 384, 4
    per_rank = full // world_size
    torch.manual_seed(11)
    host = torch.randn(rows, full).half()
    host[:, vocab:] = 100.0
    temps = torch.tensor([0.6, 0.8, 1.0, 0.5], dtype=torch.float32)
    keys = dr.row_keys([21, 22, 23, 24], [30, 31, 32, 33])
    start = rank * per_rank
    num_real = max(0, min(vocab, start + per_rank) - start)
    shard = host[:, start : start + per_rank].contiguous().to(device)
    mask = dr.padding_mask(per_rank, num_real, device)
    got = dr.sample_tp(
        shard,
        mask,
        temps,
        keys,
        start=start,
        full_cols=full,
        compile_kernel=True,
    )
    expected = (
        dr.sample(
            host.to(device),
            dr.padding_mask(full, vocab, device),
            temps,
            keys,
            compile_kernel=True,
        )
        .cpu()
        .to(torch.int64)
    )
    assert got.tolist() == expected.tolist(), (rank, got.tolist(), expected.tolist())
    assert max(got.tolist()) < vocab


def probe_device_reductions_tp(device, device_group, world_size, rank):
    """Temperature-scaled verify reductions at TP: each card reduces its vocab
    shard, the host pack/gather/combine matches the full-vocab reference."""
    import torch
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    from spyre_inference.custom_ops.utils import convert
    from spyre_inference.v1.sample import device_reductions as dr

    rows, full, vocab = 4, 512, 384
    per_rank = full // world_size
    torch.manual_seed(13)
    raw = torch.randn(rows, full).half()
    raw[:, vocab:] = 100.0
    temps = torch.tensor([0.6, 0.0, 0.8, 0.5], dtype=torch.float32)
    start = rank * per_rank
    num_real = max(0, min(vocab, start + per_rank) - start)
    shard = raw[:, start : start + per_rank].contiguous().to(device)
    mask = (torch.arange(per_rank) < num_real).reshape(1, -1).to(device)
    temp_dev = temps.to(device)

    def local():
        values, ids, lse = dr.shard_reductions(shard, mask, temperature=temp_dev)
        return (
            convert(values, device="cpu"),
            convert(ids, device="cpu"),
            convert(lse, device="cpu"),
        )

    packed = dr.pack_reductions(local, start, rows)
    tp = get_tp_group()
    gathered = [torch.empty_like(packed) for _ in range(tp.world_size)]
    dist.all_gather(gathered, packed, group=tp.cpu_group)
    values, ids, lse = dr.combine_reductions(gathered, rows)
    values = values.to(torch.float32)
    lse = lse.to(torch.float32)
    ok, detail = dr.crosscheck(raw, values, lse, vocab, temperature=temps)
    assert ok, (rank, detail)
    scale = dr.temperature_scale(temps).reshape(-1, 1)
    reference = (raw.float() / scale).masked_fill(torch.arange(full) >= vocab, float("-inf"))
    assert ids[:, 0].tolist() == reference.argmax(-1).tolist(), rank


PROBES = {
    "compiled_all_reduce_padded": probe_compiled_all_reduce_padded,
    "all_reduce_vision_rank3": probe_all_reduce_vision_rank3,
    "all_reduce_rank2": probe_all_reduce_rank2,
    "all_reduce_rank2_prefill": probe_all_reduce_rank2_prefill,
    "all_reduce_hidden5120_decode": probe_all_reduce_hidden5120_decode,
    "native_all_reduce": probe_native_all_reduce,
    "native_all_gather_list": probe_native_all_gather_list,
    "native_gather": probe_native_gather,
    "functional_all_reduce_eager": probe_functional_all_reduce_eager,
    "compiled_all_reduce": probe_compiled_all_reduce,
    "compiled_all_reduce_multi_round": probe_compiled_all_reduce_multi_round,
    "compiled_all_reduce_multi_block": probe_compiled_all_reduce_multi_block,
    "compiled_all_gather_lastdim": probe_compiled_all_gather_lastdim,
    "compiled_all_gather_lastdim_unaligned": probe_compiled_all_gather_lastdim_unaligned,
    "device_random_tp": probe_device_random_tp,
    "device_reductions_tp": probe_device_reductions_tp,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", required=True, choices=sorted(PROBES))
    args = parser.parse_args()

    os.environ["VLLM_PLUGINS"] = "spyre_inference"
    os.environ.setdefault("VLLM_USE_AOT_COMPILE", "0")

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    # A no-op unless TORCH_DEVICE_BACKEND_AUTOLOAD=0 disabled the import-time autoload.
    import torch_spyre

    torch_spyre._autoload()

    torch.spyre.set_device(local_rank)

    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.platforms import current_platform
    from vllm.plugins import load_general_plugins
    from vllm.v1.worker.gpu_worker import init_worker_distributed_environment

    load_general_plugins()

    cfg = EngineArgs(
        model="facebook/opt-125m",
        tensor_parallel_size=world_size,
        dtype="float16",
        enforce_eager=True,
        distributed_executor_backend="external_launcher",
    ).create_engine_config()

    with set_current_vllm_config(cfg):
        init_worker_distributed_environment(
            cfg,
            rank,
            distributed_init_method="env://",
            local_rank=local_rank,
            backend=current_platform.dist_backend,
        )

        import vllm.distributed.parallel_state as ps

        device_group = ps._TP.device_group
        device = torch.device(f"spyre:{local_rank}")

        PROBES[args.probe](device, device_group, world_size, rank)

    dist.destroy_process_group()

    # Hard-exit this throwaway per-rank subprocess. Tears down all running threads
    # so it doesn't rely on correctness of dist.destroy_process_group().
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
