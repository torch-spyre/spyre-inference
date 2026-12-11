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

"""Spyre ``QwenGatedDeltaNetAttention`` kernels against an fp32 token-by-token recurrence.

The kernels read and write the state slots in-graph, so each case checks the slots it
updated and that it left every other slot alone. The reference is HF's
``torch_recurrent_gated_delta_rule`` after the causal conv, with upstream's
``RMSNormGated`` on top, so a prefill that runs in chunks has to agree with it at every
chunk boundary. ``A_log`` and ``dt_bias`` span Qwen3.6-35B-A3B's checkpoint ranges, where
some heads forget their state within a step and others barely decay.

The ``cpu`` arm runs the kernel bodies eagerly in fp32 and checks the math; the
``spyre`` arm compiles them in fp16. Shapes are Qwen3.6-35B-A3B's / Qwen4-35B-A3B's per
card at TP4: 4 key heads and 8 value heads of 128, conv width 4.
"""

import pytest
import torch
import torch.nn.functional as F
from spyre_testing_plugin.pytest_plugin import spyre_available

HK, HV, DK, DV, K = 4, 8, 128, 128, 4
KD, VD = HK * DK, HV * DV
CD = 2 * KD + VD
SLOTS = 9
EPS = 1e-6
# fp16 inputs and state on device: relative L2 error against fp32 stays near 1e-2.
_RTOL = {"cpu": 1e-4, "spyre": 2e-2}

DEVICES = [
    "cpu",
    pytest.param(
        "spyre", marks=pytest.mark.skipif(not spyre_available(), reason="needs a Spyre card")
    ),
]


def _rel(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.cpu().float() - expected).norm() / expected.norm()).item()


@pytest.fixture(params=["silu", "sigmoid"])
def params(request):
    """Qwen3.6 gates the output with silu, Qwen4 with a sigmoid."""
    gen = torch.Generator().manual_seed(0)
    rnd = lambda *s, sc=0.5: torch.randn(*s, generator=gen) * sc  # noqa: E731
    return {
        "conv_w": rnd(CD, K, sc=0.3),
        "A_log": torch.empty(HV).uniform_(-4.0, 4.3, generator=gen),
        "dt_bias": torch.empty(HV).uniform_(-5.0, 15.0, generator=gen),
        "norm_w": 0.9 + 0.05 * torch.randn(DV, generator=gen),
        "gate": request.param,
        "rnd": rnd,
    }


def _recurrence(qkvz, ba, conv_state, ssm_state, p):
    """fp32 reference over ``qkvz`` [T, CD + VD] and ``ba`` [T, 2 HV] from the given states."""
    from transformers.models.qwen3_next.modeling_qwen3_next import (
        torch_recurrent_gated_delta_rule,
    )
    from vllm.model_executor.layers.layernorm import RMSNormGated

    qkvz, ba = qkvz.float(), ba.float()
    tokens = qkvz.shape[0]
    window = torch.cat([conv_state.float(), qkvz[:, :CD]], 0)
    taps = sum(window[k : k + tokens] * p["conv_w"][:, k] for k in range(K))
    q, k, v = F.silu(taps).split([KD, KD, VD], -1)
    b, a = ba.split([HV, HV], -1)
    q = q.view(1, tokens, HK, DK).repeat_interleave(HV // HK, 2)
    k = k.view(1, tokens, HK, DK).repeat_interleave(HV // HK, 2)
    g = -p["A_log"].exp() * F.softplus(a + p["dt_bias"])
    y, state = torch_recurrent_gated_delta_rule(
        q,
        k,
        v.view(1, tokens, HV, DV),
        g=g[None],
        beta=b.sigmoid()[None],
        # HF keeps the state [Dk, V]; vLLM's slot is [V, Dk].
        initial_state=ssm_state.float().transpose(-1, -2)[None],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    z = qkvz[:, CD:].view(tokens, HV, DV)
    y = RMSNormGated.forward_static(
        y[0], z, p["norm_w"], EPS, torch.float32, norm_before_gate=True, activation=p["gate"]
    )
    return y.reshape(tokens, VD), window[tokens:], state[0].transpose(-1, -2)


class _Layer:
    """The attributes ``SpyreQwenGatedDeltaNetAttention``'s ``_decode`` / ``_prefill`` read,
    without building the vLLM layer (which needs a TP group, a model config and weights).
    """

    tp_size = 1
    num_k_heads, num_v_heads, head_k_dim, head_v_dim = HK, HV, DK, DV
    key_dim, value_dim = KD, VD
    conv_kernel_size = K

    def __init__(self, p, device, conv_cache, ssm_cache, max_num_seqs=4):
        from spyre_inference.custom_ops import qwen_gdn_linear_attn as m

        cls = m.SpyreQwenGatedDeltaNetAttention
        for name in (
            "_consts",
            "_pad_rows",
            "_flush_output",
            "_decode",
            "_prefill",
        ):
            setattr(self, name, getattr(cls, name).__get__(self))
        from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

        self.chunk_size = FLA_CHUNK_SIZE
        self.decode_buckets = m.decode_buckets(max_num_seqs)
        self._spyre_consts = self._spyre_staging = None
        self.A_log, self.dt_bias = p["A_log"], p["dt_bias"]
        self.conv1d = torch.nn.Module()
        self.conv1d.weight = torch.nn.Parameter(p["conv_w"][:, None, :])
        self.norm = torch.nn.Module()
        self.norm.weight = torch.nn.Parameter(p["norm_w"])
        self.norm.eps, self.norm.activation = EPS, p["gate"]
        if device == "spyre":
            self.kv_cache = _serving_states(conv_cache.half(), ssm_cache.half())
        else:
            self.kv_cache = (conv_cache.clone(), ssm_cache.clone())


def _serving_states(conv_cache, ssm_cache):
    """The states on device in the layout serving allocates them in, filled from the host."""
    from vllm.v1.kv_cache_interface import MambaSpec

    from spyre_inference.v1.worker.kv_cache_setup import _allocate_mamba_states

    spec = MambaSpec(
        shapes=(tuple(conv_cache.shape[1:]), tuple(ssm_cache.shape[1:])),
        dtypes=(conv_cache.dtype, ssm_cache.dtype),
        block_size=1,
    )
    # A layout-pinned allocation does not start the runtime; serving has loaded the
    # model by then.
    torch.spyre.synchronize()
    states = _allocate_mamba_states(conv_cache.shape[0], spec, torch.device("spyre"))
    for state, host in zip(states, (conv_cache, ssm_cache)):
        state.copy_(host)
    return states


@pytest.fixture
def kernels(monkeypatch, device):
    """On the host the kernel bodies run eagerly: the fp32 math, without Inductor."""
    from spyre_inference.custom_ops import qwen_gdn_linear_attn as m

    if device == "cpu":
        monkeypatch.setattr(m, "_decode_compiled", m._decode_step)
        monkeypatch.setattr(m, "_prefill_compiled", m._prefill_chunk)


def _inputs(p, device, rows):
    """Projections as the kernels see them: fp32 on the host, fp16 on the device."""
    rnd = p["rnd"]
    qkvz, ba = rnd(rows, CD + VD), rnd(rows, 2 * HV, sc=1.0)
    if device == "spyre":
        qkvz, ba = qkvz.half().float(), ba.half().float()
        return qkvz, ba, qkvz.half().to("spyre"), ba.half().to("spyre")
    return qkvz, ba, qkvz, ba


def _states(p, device):
    rnd = p["rnd"]
    conv, ssm = rnd(SLOTS, K - 1, CD), rnd(SLOTS, HV, DV, DK, sc=0.1)
    if device == "spyre":
        conv, ssm = conv.half().float(), ssm.half().float()
    return conv, ssm


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 3, 4])
def test_decode_step_matches_the_recurrence(params, device, kernels, batch):
    """A decode batch, padded to the next bucket, through the layer's own dispatch.

    The projections carry more rows than the batch (the body bucket), as in serving.
    """
    conv_cache, ssm_cache = _states(params, device)
    slots = torch.tensor([3, 7, 1, 5][:batch])
    qkvz, ba, qkvz_in, ba_in = _inputs(params, device, 8)
    expected = [
        _recurrence(qkvz[i : i + 1], ba[i : i + 1], conv_cache[s], ssm_cache[s], params)
        for i, s in enumerate(slots.tolist())
    ]
    layer = _Layer(params, device, conv_cache, ssm_cache)
    out = torch.zeros(8, VD, dtype=qkvz_in.dtype).to(device)
    layer._decode(qkvz_in, ba_in, batch, slots, out)
    layer._flush_output(out)
    y, d_conv, d_ssm = out.cpu(), layer.kv_cache[0].cpu(), layer.kv_cache[1].cpu()
    for i, s in enumerate(slots.tolist()):
        assert _rel(y[i : i + 1], expected[i][0]) < _RTOL[device]
        assert _rel(d_conv[s], expected[i][1]) < _RTOL[device]
        assert _rel(d_ssm[s], expected[i][2]) < _RTOL[device]
    # Slot 0 is the null block that padded rows update.
    untouched = [s for s in range(1, SLOTS) if s not in slots.tolist()]
    # Only the fp16 host/device round trip: dl16 drops one bit of fp16.
    torch.testing.assert_close(d_ssm[untouched].float(), ssm_cache[untouched], atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(
        d_conv[untouched].float(), conv_cache[untouched], atol=4e-3, rtol=1e-3
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tokens", [37, 64, 2 * 64 + 37])
@pytest.mark.parametrize("has_initial_state", [False, True])
def test_prefill_chunks_match_the_recurrence(params, device, kernels, tokens, has_initial_state):
    """Chunked from a state slot and back, a partial last chunk padded to the kernel.

    The sequence starts at a non-zero row of larger projections, as a prefill does
    behind a step's decode rows.
    """
    slot, start = 6, 3
    qkvz, ba, qkvz_in, ba_in = _inputs(params, device, start + tokens + 5)
    conv_cache, ssm_cache = _states(params, device)
    init_conv = conv_cache[slot] if has_initial_state else torch.zeros(K - 1, CD)
    init_ssm = ssm_cache[slot] if has_initial_state else torch.zeros(HV, DV, DK)
    y_ref, conv_ref, ssm_ref = _recurrence(
        qkvz[start : start + tokens], ba[start : start + tokens], init_conv, init_ssm, params
    )
    layer = _Layer(params, device, conv_cache, ssm_cache)
    out = torch.zeros(qkvz.shape[0], VD, dtype=qkvz_in.dtype).to(device)
    layer._prefill(qkvz_in, ba_in, start, start + tokens, slot, has_initial_state, out)
    layer._flush_output(out)
    assert _rel(out.cpu()[start : start + tokens], y_ref) < _RTOL[device]
    assert _rel(layer.kv_cache[0].cpu()[slot], conv_ref) < _RTOL[device]
    assert _rel(layer.kv_cache[1].cpu()[slot], ssm_ref) < _RTOL[device]


@pytest.mark.parametrize("repeated_keys", [False, True])
def test_unit_lower_inverse_matches_the_triangular_solve(repeated_keys):
    """The doubling inverse against ``solve_triangular`` at the kernel's chunk size.

    Repeated keys make every entry of the system 1, where a Neumann series' powers reach
    ``C(63, 31) ~ 1e18`` before cancelling; the doubling keeps every factor bounded.
    """
    from spyre_inference.custom_ops.qwen_gdn_linear_attn import (
        _unit_lower_inverse,
        inverse_quadrants,
    )

    length = 64
    gen = torch.Generator().manual_seed(0)
    if repeated_keys:
        a = torch.ones(HV, length, length)
    else:
        k = F.normalize(torch.randn(HV, length, DK, generator=gen), dim=-1)
        a = torch.rand(HV, length, 1, generator=gen) * (k @ k.transpose(1, 2))
    a = a.tril(-1)
    eye = torch.eye(length)
    expected = torch.linalg.solve_triangular(eye + a, eye.expand_as(a), upper=False)
    got = _unit_lower_inverse(a, eye, tuple(inverse_quadrants(length)))
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_cached_uploads_of_different_inputs_do_not_alias():
    """Equal values for two kernel inputs stay two tensors: a compiled kernel guards on its
    inputs aliasing, and warmup's null-block slots equal a one-row decode's row list, so a
    shared tensor there left serving to recompile the kernels."""
    from spyre_inference.custom_ops.mamba_utils import cached_upload

    cpu = torch.device("cpu")
    rows = cached_upload("rows", (0,), torch.int64, cpu)
    assert cached_upload("slots", (0,), torch.int64, cpu) is not rows
    assert cached_upload("rows", (0,), torch.int64, cpu) is rows
