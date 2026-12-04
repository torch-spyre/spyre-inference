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

"""Encoder-only (bidirectional) self-attention for Spyre, without a KV cache.

Selected by ``TorchSpyrePlatform.get_attn_backend_cls`` for ENCODER/ENCODER_ONLY
layers. Two paths over the step's body buffer (``encoder_body_budgets``): a
rectangle, when the batch fits one, where Q/K/V already *are* the ``[B, L]`` grid the
runner laid out; otherwise the packed buffer, with requests grouped by their own extent
and each group a fused gather/attend/scatter. The runner picks once per step and records
the choice as the type of ``attn_metadata.encoder_plan``, so no compiled region branches
on it. The ragged path always crosses the opaque ``unified_attention_with_output``. The
rectangular path does too unless ``install_encoder`` traced it into the block graph
(compiled, stick-aligned head size), in which case each rectangle is a block graph of its
own and the impl below is reached only on the ragged path.

Three torch-spyre constraints shape the design:

* A compile input's ``storage_offset`` is a Dynamo guard (torch-spyre#4449, which
  closed #3770), so rows are gathered with ``index_select``: slicing would recompile per
  offset.
* There is no on-device ``arange`` or ``full``, so index and mask tensors are host-built
  and reach the device in one ``convert`` per plan.
* SDPA decomposes to ``amax`` then ``exp(scores - max)``, which NaNs a fully masked row.
  Hence the ``finfo.min / 2`` mask fill and the one attendable key a pad lane gets.
"""

from __future__ import annotations

import types
import weakref
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import ClassVar, cast

import torch
import torch.nn.functional as F
from vllm.config import CompilationMode, get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import Attention
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.attention.backend import AttentionLayer, AttentionType

from spyre_inference import envs
from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.attention.backends.spyre_attn import (
    SpyreAttentionBackend,
    SpyreAttentionImpl,
    SpyreAttentionMetadata,
    SpyrePagedKVCache,
)
from spyre_inference.v1.worker import compile_guard
from spyre_inference import envs
from spyre_inference.v1.worker.spyre_shape_bucketer import (
    encoder_lane_starts,
    encoder_pack,
    encoder_rectangle_for_batch,
    encoder_shape_tables,
    group_width_caps,
)

# One Spyre stick of fp16, in tokens. A padded length that is a multiple of this
# keeps the row-index table stick-aligned and the matmul's contraction dimension
# aligned, and it is the width of a shared mask tile. Encoder attention has no KV
# cache and so no block walk -- this is alignment, not a block size.
ENCODER_LEN_ALIGNMENT = 64

logger = init_logger(__name__)


def _alignment_units_for(length: int) -> int:
    """Stick-aligned units covering ``length``, rounded up to a power of two.

    Encoder self-attention has ``q_len == kv_len``, so this fixes the sequence's
    padded extent (``units * ENCODER_LEN_ALIGNMENT``) -- the attention kernel's cache
    has one length axis, not two. Rounding to a power of two keeps that axis to a
    handful of buckets, at the cost of padding a request up to the next one: a
    260-token request attends over 512, not 320.
    """
    return next_power_of_2(cdiv(length, ENCODER_LEN_ALIGNMENT))


def encoder_index_dtype(device: torch.device) -> torch.dtype:
    """int32 on Spyre, which has no int64 and whose compiled ``index_copy_``
    takes it; int64 everywhere else, where eager ``index_copy_`` rejects int32.
    """
    return torch.int32 if device.type == "spyre" else torch.int64


def encoder_row_table(start: int, query_len: int, extent: int, dtype: torch.dtype) -> torch.Tensor:
    """One sequence's absolute rows, pad lanes clamped to its last real row.

    ``extent`` is a multiple of ``ENCODER_LEN_ALIGNMENT`` and therefore of
    ``INT32_ELEMS_PER_STICK``, so the table is stick-aligned with no extra pad.

    The clamp makes the scatter write one destination row repeatedly. That is benign
    -- every duplicate lane attends exactly the real keys, as the last real row does
    (a key-pad mask depends only on the KV column, and a causal row past the last real
    one still sees all of them), so each carries the same value -- but ``index_copy_``
    with duplicate indices is formally undefined in
    PyTorch, so ``build_encoder_plan`` asserts the intent rather than leaving it
    implicit.
    """
    return torch.arange(extent, dtype=dtype).clamp(max=query_len - 1) + start


def encoder_key_pad_mask(
    extent: int, kv_lens: Sequence[int], dtype: torch.dtype, causal: bool = False
) -> torch.Tensor:
    """Additive key-pad ``[N, 1, 1, extent]``, one row per sequence, on the host.

    Head and query axes stay 1 and broadcast: an encoder mask depends only on the KV
    column, since every query row -- real or padding -- attends to exactly the real
    keys. ``causal`` adds the query axis (``[N, 1, extent, extent]``) and the
    triangular constraint; key 0 stays attendable from every row, so no row is
    fully masked.

    ``finfo.min / 2``, not ``finfo.min`` or ``-inf``: the fill is *added* to a score,
    and in fp16 ``finfo.min + score`` saturates to ``-inf``, which then NaNs through
    SDPA's ``exp(scores - amax)``. Halving leaves the headroom.

    Built whole on the host so a group's rows concatenate there and reach the device
    in one ``convert``. Assembling it from cached device tiles instead left an eager
    ``cat`` on the device, which torch-spyre compiled per tile pattern -- and warmup
    could not cover those, having only ever built masks with ``kv_len == extent``.
    """
    lens = torch.tensor(list(kv_lens), dtype=torch.int32).unsqueeze(1)
    pos = torch.arange(extent, dtype=torch.int32).unsqueeze(0)
    attend = pos < lens
    if causal:
        attend = attend.unsqueeze(1) & (pos.unsqueeze(2) >= pos.unsqueeze(1))
    row = torch.where(
        attend,
        torch.zeros((), dtype=dtype),
        torch.tensor(torch.finfo(dtype).min / 2, dtype=dtype),
    )
    if causal:
        return row.view(len(lens), 1, extent, extent).contiguous()
    return row.view(len(lens), 1, 1, extent).contiguous()


def encoder_block_mask(
    extent: int,
    width: int,
    query_lens: Sequence[int],
    row_starts: Sequence[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Additive block-diagonal ``[width, 1, extent, extent]`` for a bin-packed grid.

    Each request attends only its own rows. A pad row attends its lane's first key, so no
    softmax row is all-masked; its output is never read.
    """
    neg = torch.finfo(dtype).min / 2
    mask = torch.full((width, 1, extent, extent), neg, dtype=dtype)
    mask[:, 0, :, 0] = 0
    for start, n in zip(row_starts, query_lens):
        lane, off = divmod(start, extent)
        mask[lane, 0, off : off + n, :] = neg
        mask[lane, 0, off : off + n, off : off + n] = 0
    return mask


# Segment ids per lane for the device-built block mask; a lane's pad rows take the last.
_MASK_SEGMENTS = 64
_segment_ids: dict[tuple[int, torch.device], torch.Tensor] = {}


@torch.compile(dynamic=False)
def _block_mask_from_segments(seg: torch.Tensor, ids: torch.Tensor, neg: float) -> torch.Tensor:
    # One-hot matmul, not seg[..., None] == seg[..., None, :]: that column broadcast has
    # no stick layout. Same-segment pairs dot to exactly 1, others to 0.
    onehot = (seg[:, None, :] == ids[None]).to(seg.dtype)
    return ((torch.bmm(onehot.transpose(1, 2), onehot) - 1.0) * -neg).unsqueeze(1)


def encoder_block_mask_on(
    extent: int,
    width: int,
    query_lens: Sequence[int],
    row_starts: Sequence[int],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """``encoder_block_mask`` on ``device``. On Spyre, uploads one segment id per row and
    builds the mask there: H2D is byte-bound, and the mask is ``extent`` times larger.
    Pad rows attend each other rather than key 0; their output is never read either way."""
    lanes = Counter(start // extent for start in row_starts)
    if device.type != "spyre" or max(lanes.values()) >= _MASK_SEGMENTS:
        return convert(encoder_block_mask(extent, width, query_lens, row_starts, dtype), device)
    seg = torch.full((width, extent), float(_MASK_SEGMENTS - 1), dtype=dtype)
    flat, nth = seg.view(-1), Counter()
    for start, n in zip(row_starts, query_lens):
        lane = start // extent
        flat[start : start + n] = nth[lane]
        nth[lane] += 1
    key = (extent, device)
    if key not in _segment_ids:
        ids = torch.arange(_MASK_SEGMENTS, dtype=dtype)[:, None].expand(-1, extent)
        _segment_ids[key] = convert(ids.contiguous(), device)
    return _block_mask_from_segments(
        convert(seg, device), _segment_ids[key], torch.finfo(dtype).min / 2
    )


def _host_pad_head_dim(x: torch.Tensor, padded: int) -> torch.Tensor:
    """Widen the head dim to a whole stick, via the host.

    Below one stick several heads share a stick, and no device op -- compiled or
    eager -- can touch the per-head view that implies ("Unexpected stick expression
    d2 + 32*(Mod(d1, 2))"). ``convert`` is opaque, so the round trip is what escapes
    it; ``F.pad`` and a device ``cat``/``contiguous`` cannot. Zeros leave ``QK^T``
    unchanged and zero the extra output columns.
    """
    if x.shape[-1] == padded:
        return x
    device = x.device
    on_host = convert(x, "cpu") if device.type == "spyre" else x
    on_host = F.pad(on_host.contiguous(), (0, padded - x.shape[-1]))
    return convert(on_host, device) if device.type == "spyre" else on_host


def _widen_head_dim(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    num_heads: int,
    padded_head_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Q/K/V widened to ``padded_head_size``, plus a fresh output buffer that shape.

    Spyre addresses the head dim in 64-element sticks, so a sub-stick head size has to
    run at the padded width throughout, on our own output rather than the caller's.
    ``_narrow_head_dim_into`` puts the result back.
    """
    return (
        _host_pad_head_dim(query, padded_head_size),
        _host_pad_head_dim(key, padded_head_size),
        _host_pad_head_dim(value, padded_head_size),
        convert(
            torch.zeros((output.shape[0], num_heads, padded_head_size), dtype=output.dtype),
            output.device,
        ),
    )


def _narrow_head_dim_into(padded: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    """Copy ``padded``'s real head columns into ``output``, and return ``output``.

    Narrowed on the host, then written through the flattened views, whose rows are a
    whole number of sticks -- a device-side narrow of the head dim is the per-head view
    ``_host_pad_head_dim`` cannot express.
    """
    rows = output.shape[0]
    on_host = convert(padded, "cpu")[..., : output.shape[-1]].contiguous()
    output.reshape(rows, -1).copy_(convert(on_host.reshape(rows, -1), output.device))
    return output


def _encoder_rect_kernel(
    query,
    key,
    value,
    mask,
    scale,
    width,
    extent,
    num_heads,
    num_kv_heads,
    head_size,
):
    """Rectangular path: view ``[B*L, H, D]`` as the grid, attend, un-view. One graph.

    The reshapes stay inside the graph so the layout change is the matmul's problem
    rather than standalone d2d copies; these kernels are dispatch-bound, so the
    launch count is what matters.

    ``enable_gqa`` lets SDPA broadcast the KV heads itself, keeping operands 4-D: the
    rank-5 tensor an explicit expand would build is rejected by
    ``insert_restickify_padding``.
    """
    q = query.view(width, extent, num_heads, head_size).transpose(1, 2)
    k = key.view(width, extent, num_kv_heads, head_size).transpose(1, 2)
    v = value.view(width, extent, num_kv_heads, head_size).transpose(1, 2)
    own = envs.SPYRE_ENCODER_OWN_ATTN and mask is not None
    pieces = encoder_attn_head_pieces(width, extent, num_heads, num_kv_heads) if own else None
    if own and encoder_attn_fits_untiled(width, extent, num_heads, num_kv_heads):
        attn = _untiled_attention(q, k, v, mask, scale)
    elif pieces:
        # One lane too big for plain softmax on all heads: plain softmax per slice of heads.
        n = num_heads // pieces
        attn = torch.cat(
            [
                _untiled_attention(q[:, i : i + n], k[:, i : i + n], v[:, i : i + n], mask, scale)
                for i in range(0, num_heads, n)
            ],
            dim=1,
        )
    elif own and encoder_attn_fits_tiled(extent, num_heads, num_kv_heads, head_size):
        attn = _tiled_attention(q, k, v, mask, scale)
    else:
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            scale=scale,
            is_causal=False,
            enable_gqa=(num_heads != num_kv_heads),
        )
    return attn.transpose(1, 2).reshape(width * extent, num_heads, head_size)


def _lx_score_elements(per_row: int = 0) -> int:
    """fp16 elements of score-shaped buffers that fit in LX across all cores. Plain softmax keeps
    two score copies live, a loop body two score blocks plus three query-shaped rows
    (``per_row``), the counts torch-spyre's SDPA planner uses."""
    from torch_spyre._inductor import config
    from torch_spyre._inductor.scratchpad.allocator import _lx_planning_size

    return config.sencores * _lx_planning_size() // 2 - per_row


def encoder_attn_fits_untiled(width: int, extent: int, num_heads: int, num_kv_heads: int) -> bool:
    """The step's scores fit on chip: the planner leaves exactly these rectangles untiled
    (test_untiled_rule_matches_the_planner)."""
    return (
        num_heads == num_kv_heads
        and 2 * width * num_heads * extent * extent <= _lx_score_elements()
    )


def encoder_attn_head_pieces(
    width: int, extent: int, num_heads: int, num_kv_heads: int
) -> int | None:
    """Fewest equal head slices whose scores fit untiled, for one lane too big for all heads.
    Splitting heads is cheaper than looping over keys only on one lane: with more lanes the
    slices cost more than projection-level head groups (bert.py)."""
    if width != 1 or encoder_attn_fits_untiled(width, extent, num_heads, num_kv_heads):
        return None
    return next(
        (
            p
            for p in range(2, num_heads + 1)
            if num_heads % p == 0
            and encoder_attn_fits_untiled(1, extent, num_heads // p, num_kv_heads // p)
        ),
        None,
    )


def _untiled_attention(q, k, v, mask, scale):
    """One-block softmax attention as plain ops, the sequence torch-spyre's SDPA emits
    when it does not tile: no planner, so a planner change cannot move it."""
    scores = torch.matmul(q.contiguous() * scale, k.transpose(-1, -2).contiguous()) + mask
    probs = torch.exp(scores - torch.amax(scores, dim=-1).unsqueeze(-1)).contiguous()
    return torch.matmul(probs, v) / probs.sum(dim=-1).unsqueeze(-1)


# Smallest key block of the own loop: 128 measured slower than SDPA.
_MIN_KV_BLOCK = 256


def _kv_block(rows: int, extent: int, head_size: int) -> int | None:
    """Largest key block (a power of two up to the lane) whose scores fit for ``rows`` query rows
    on chip; one step past it the block spills to HBM."""
    block = next_power_of_2(extent)
    while block >= _MIN_KV_BLOCK:
        if extent % block == 0 and 2 * rows * block <= _lx_score_elements(3 * rows * head_size):
            return block
        block //= 2
    return None


def encoder_attn_fits_tiled(extent: int, num_heads: int, num_kv_heads: int, head_size: int) -> bool:
    """One lane's key block fits. Splitting a lane's query rows re-reads every key per chunk and
    measured slower than SDPA, so a longer lane takes SDPA."""
    return (
        num_heads == num_kv_heads and _kv_block(extent * num_heads, extent, head_size) is not None
    )


def _tiled_attention(q, k, v, mask, scale):
    """Online softmax over key blocks of the sequence dim, the loop body torch-spyre's SDPA emits
    when its planner KV-tiles, at the largest block that fits instead of a planned one. A body whose
    smallest block does not fit runs it per chunk of lanes, as the planner tiles the batch."""
    width, heads, extent, head_size = q.shape
    q = q.contiguous()
    lanes = max(
        d
        for d in range(1, width + 1)
        if width % d == 0 and _kv_block(d * extent * heads, extent, head_size) is not None
    )
    block = cast(int, _kv_block(lanes * extent * heads, extent, head_size))
    if lanes == width:
        out = _kv_loop(q, k, v, mask, scale, block)
    else:
        out = torch.cat(
            [
                _kv_loop(
                    q[w : w + lanes],
                    k[w : w + lanes],
                    v[w : w + lanes],
                    mask[w : w + lanes],
                    scale,
                    block,
                )
                for w in range(0, width, lanes)
            ]
        )
    # Materialize [B, L, H, D] as SDPA does: the out-proj cannot read the loop's head-major
    # result through a [B*L, H*D] view.
    return out.transpose(1, 2).contiguous().transpose(1, 2)


def _kv_loop(q, k, v, mask, scale, block):
    from torch_spyre._inductor.wsr import for_each_tile

    def body(carry, tiles):
        run_max, run_den, run_out = carry
        q_blk, k_blk, v_blk, m_blk = tiles
        scores = torch.matmul(q_blk, k_blk.transpose(-1, -2).contiguous()) + m_blk
        block_max = torch.amax(scores, dim=-1)
        correction = torch.exp(torch.clamp_max(run_max - block_max, 0.0))
        new_max = torch.maximum(run_max, block_max)
        probs = torch.exp(scores - new_max.unsqueeze(-1))
        new_den = run_den * correction + probs.sum(dim=-1)
        new_out = run_out * correction.unsqueeze(-1) + torch.matmul(probs.contiguous(), v_blk)
        return (new_max, new_den, new_out), None

    # Head-major q and carries: a carry with q's [B, L, H, D] strides leaves the out-proj an
    # unreadable view. Reduced [..., L] max/sum carries, built as SDPA does (amax of a 64-wide dim).
    acc = (*q.shape[:-1], 64)
    init = (
        torch.full(acc, float("-inf"), device=q.device, dtype=q.dtype).amax(dim=-1),
        torch.zeros(acc, device=q.device, dtype=q.dtype).amax(dim=-1),
        torch.zeros_like(q),
    )
    (_, den, out), _ = for_each_tile(
        body,
        (q * scale, k, v, mask),
        dims=(None, -2, -2, -1),
        tile_size=block,
        init=init,
    )
    return out / den.unsqueeze(-1)


def _encoder_rect_kernel_out(
    out,
    query,
    key,
    value,
    mask,
    scale,
    width,
    extent,
    num_heads,
    num_kv_heads,
    head_size,
):
    """As above, writing the layer's output buffer inside the same graph."""
    out.copy_(
        _encoder_rect_kernel(
            query, key, value, mask, scale, width, extent, num_heads, num_kv_heads, head_size
        )
    )
    return out


def _encoder_gather_kernel(query, key, value, row_index):
    """Pull one group's rows out of the step's body buffer.

    Compiled alone for the eager/no-store path only; the fused kernel below inlines
    it. Keyed on ``(query.shape[0], row_index.shape[0])`` -- the body buffer is one
    fixed size, so that is effectively the group's row count alone.
    """
    q_rows = query.index_select(0, row_index)
    k_rows = key.index_select(0, row_index)
    v_rows = value.index_select(0, row_index)
    return q_rows, k_rows, v_rows


def _encoder_sdpa_kernel(
    q_rows,
    k_rows,
    v_rows,
    mask,
    scale,
    group,
    num_heads,
    num_kv_heads,
    head_size,
):
    """Masked bidirectional attention over ``group`` sequences of equal padded length.

    ``group == 1`` is the ordinary single-sequence case, so this serves both.
    """
    extent = q_rows.shape[0] // group
    q = q_rows.reshape(group, extent, num_heads, head_size).transpose(1, 2)
    k = k_rows.reshape(group, extent, num_kv_heads, head_size).transpose(1, 2)
    v = v_rows.reshape(group, extent, num_kv_heads, head_size).transpose(1, 2)
    attn = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        scale=scale,
        is_causal=False,
        enable_gqa=(num_heads != num_kv_heads),
    )
    return attn.transpose(1, 2).reshape(group * extent, num_heads, head_size)


def _encoder_fused_kernel(
    out,
    row_index,
    query,
    key,
    value,
    mask,
    scale,
    group,
    num_heads,
    num_kv_heads,
    head_size,
):
    """Ragged path: gather, attend and store one group of equal-extent requests.

    Attention accounts for most of a step's jobplan launches, and each launch carries
    its own parameter upload, so collapsing three graphs into one is a device-path
    saving rather than host bookkeeping. The copies themselves do not get cheaper:
    ``index_select`` is charged for its source and ``index_copy_`` for its
    destination whatever graph they sit in.

    Keyed on ``(out.shape[0], group, extent)``. ``out`` is the body buffer, which is
    now one fixed size, so the key is the declared ``(width, extent)`` pair alone --
    that is what took this family from one graph per (buffer, width, extent) triple
    to one per pair.
    """
    q_rows, k_rows, v_rows = _encoder_gather_kernel(query, key, value, row_index)
    attn = _encoder_sdpa_kernel(
        q_rows, k_rows, v_rows, mask, scale, group, num_heads, num_kv_heads, head_size
    )
    out.index_copy_(0, row_index, attn)
    return out


_encoder_rect_compiled = torch.compile(_encoder_rect_kernel, dynamic=False)
_encoder_rect_out_compiled = torch.compile(_encoder_rect_kernel_out, dynamic=False)
_encoder_gather_compiled = torch.compile(_encoder_gather_kernel, dynamic=False)
_encoder_sdpa_compiled = torch.compile(_encoder_sdpa_kernel, dynamic=False)
_encoder_fused_compiled = torch.compile(_encoder_fused_kernel, dynamic=False)

for _kernel in (
    _encoder_rect_kernel,
    _encoder_rect_kernel_out,
    _encoder_gather_kernel,
    _encoder_sdpa_kernel,
    _encoder_fused_kernel,
):
    compile_guard.watch(_kernel, f"encoder attention kernel {_kernel.__name__}")


@dataclass
class EncoderRectPlan:
    """Rectangular path: the whole batch is one ``[width, extent]`` rectangle."""

    extent: int
    width: int
    mask: torch.Tensor
    """``[width, 1, 1, extent]`` additive key-pad (``[width, 1, extent, extent]`` when
    causal), already on the device."""
    query_lens: list[int]
    """Real length per request. The runner uses it to lay out the grid and, when
    packed-order pooling is needed, to compact hidden states afterwards. The ragged
    lengths were already read off the metadata here."""
    row_starts: list[int] | None = None
    """Grid row of each request when the batch is bin-packed (several per lane, the mask
    block-diagonal); ``None`` for one request per lane, at ``i * extent``."""

    @property
    def starts(self) -> list[int]:
        if self.row_starts is not None:
            return self.row_starts
        return encoder_lane_starts(len(self.query_lens), self.extent)


@dataclass
class EncoderGroupPlan:
    """Ragged path: one group of equal-extent requests inside the packed buffer.

    A group of one is the ordinary single-request case, so this covers both.
    """

    starts: list[int]
    query_lens: list[int]
    extent: int
    row_table: torch.Tensor
    mask: torch.Tensor

    @property
    def group(self) -> int:
        return len(self.starts)


def build_encoder_plan(
    attn_metadata: SpyreAttentionMetadata,
    *,
    rectangles: Sequence[tuple[int, int]],
    width_cap_for: dict[int, int],
    device: torch.device,
    dtype: torch.dtype,
    batched: bool,
    binpack: bool | None = None,
) -> EncoderRectPlan | list[EncoderGroupPlan]:
    """Choose the path for this step and build what its kernels need.

    Module-level and query-free so the runner can call it before the model runs: inside
    a traced region its D2H reads and H2D converts would become graph nodes.

    ``query_start_loc``, not ``seq_lens``: query length *is* kv length here, and
    upstream's ``_dummy_run`` puts the whole padded token count in ``seq_lens``.

    The masks are causal iff the metadata's ``apply_causal_mask`` is set. ``binpack``
    (default ``SPYRE_ENCODER_BINPACK``) lets a batch no rectangle holds one per lane share
    lanes before it falls back to the ragged groups.
    """
    if binpack is None:
        binpack = envs.SPYRE_ENCODER_BINPACK
    causal = attn_metadata.apply_causal_mask
    query_start_loc = attn_metadata.query_start_loc.cpu().tolist()
    seq_lens = attn_metadata.seq_lens.cpu().tolist()
    # The body pads past num_actual_tokens; those rows are not a request.
    num_tokens = attn_metadata.num_actual_tokens

    members: list[tuple[int, int, int]] = []  # (start, query_len, kv_len)
    for seq_idx in range(attn_metadata.num_seqs):
        start = int(query_start_loc[seq_idx])
        query_len = int(query_start_loc[seq_idx + 1]) - start
        if start >= num_tokens or query_len <= 0:
            continue
        query_len = min(query_len, num_tokens - start)
        members.append((start, query_len, min(int(seq_lens[seq_idx]), query_len)))

    max_len = max((m[1] for m in members), default=0)
    # A dropped request shifts every later lane, and the pooler addresses rows by its
    # own cumsum over all requests, so the grid would be misaligned rather than padded.
    rect = (
        encoder_rectangle_for_batch(len(members), max_len, rectangles)
        if len(members) == attn_metadata.num_seqs
        else None
    )
    if rect is not None:
        extent, width = rect
        # Batch-pad lanes get one attendable key, not zero: an all-masked query row
        # NaNs inside SDPA's softmax. Their output is never read.
        kv_lens = [m[2] for m in members] + [1] * (width - len(members))
        return EncoderRectPlan(
            extent=extent,
            width=width,
            mask=convert(encoder_key_pad_mask(extent, kv_lens, dtype, causal), device),
            query_lens=[m[1] for m in members],
        )
    # Bin-packing: a batch too wide for one request per lane shares lanes instead of
    # taking the ragged groups. Bidirectional only (the block mask has no causal form),
    # and only where attention is traced in, the one path that warms the block mask.
    packed = (
        # Not into a one-lane rectangle: attention there grows with the square of the body.
        encoder_pack([m[1] for m in members], [r for r in rectangles if r[1] > 1])
        if binpack
        and not causal
        and encoder_inline_active()
        and len(members) == attn_metadata.num_seqs
        and all(m[2] == m[1] for m in members)
        else None
    )
    if packed is not None:
        extent, width, row_starts = packed
        query_lens = [m[1] for m in members]
        return EncoderRectPlan(
            extent=extent,
            width=width,
            mask=encoder_block_mask_on(extent, width, query_lens, row_starts, dtype, device),
            query_lens=query_lens,
            row_starts=row_starts,
        )

    by_extent: dict[int, list[tuple[int, int, int]]] = {}
    for member in members:
        extent = _alignment_units_for(member[1]) * ENCODER_LEN_ALIGNMENT
        by_extent.setdefault(extent, []).append(member)

    index_dtype = encoder_index_dtype(device)

    def plan(chunk: list[tuple[int, int, int]], extent: int) -> EncoderGroupPlan:
        # The row table's pad lanes repeat the last real row, so the scatter writes it
        # several times. Sound either way: the non-causal mask ignores the query axis,
        # and the causal one puts every pad position past the real keys.
        assert all(m[1] >= 1 for m in chunk), "a zero-length request has no row to clamp onto"
        return EncoderGroupPlan(
            starts=[m[0] for m in chunk],
            query_lens=[m[1] for m in chunk],
            extent=extent,
            row_table=convert(
                torch.cat([encoder_row_table(m[0], m[1], extent, index_dtype) for m in chunk]),
                device,
            ),
            # Concatenated, not stacked: member order along dim 0 is what the
            # kernel's batch dim indexes.
            mask=convert(
                encoder_key_pad_mask(extent, [m[2] for m in chunk], dtype, causal), device
            ),
        )

    plans: list[EncoderGroupPlan] = []
    for extent, group in sorted(by_extent.items()):
        if not batched:
            plans.extend(plan([m], extent) for m in group)
            continue
        # Descending power-of-two chunks, not padding up to `cap`: padding would attend
        # phantom sequences. Default 1 keeps an undeclared extent correct, at one compile.
        cap = width_cap_for.get(extent, 1)
        offset = 0
        while offset < len(group):
            chunk = min(1 << ((len(group) - offset).bit_length() - 1), cap)
            plans.append(plan(group[offset : offset + chunk], extent))
            offset += chunk
    return plans


def forced_rect_plan(
    extent: int, width: int, dtype: torch.dtype, device: torch.device, causal: bool
) -> EncoderRectPlan:
    """Warmup's declared rectangle, ignoring the dummy batch's own shape.

    Upstream's ``_dummy_run`` splits its tokens evenly over ``max_num_seqs``, so it only
    ever lands on the shortest rectangle. Lengths of exactly ``extent`` make
    ``sum(query_lens)`` the body row count, which keeps the grid expansion an identity.
    The mask takes the group's causality, as its real plans do.
    """
    return EncoderRectPlan(
        extent=extent,
        width=width,
        mask=convert(encoder_key_pad_mask(extent, [extent] * width, dtype, causal), device),
        query_lens=[extent] * width,
    )


def forced_packed_plan(
    extent: int, width: int, dtype: torch.dtype, device: torch.device
) -> EncoderRectPlan:
    """Warmup's bin-packed variant of a rectangle: the same identity grid under a
    block-diagonal mask, whose shape is what the traced block graph keys on."""
    lens, starts = [extent] * width, encoder_lane_starts(width, extent)
    return EncoderRectPlan(
        extent=extent,
        width=width,
        mask=encoder_block_mask_on(extent, width, lens, starts, dtype, device),
        query_lens=lens,
        row_starts=starts,
    )


def plan_encoder_step(
    metadatas: Iterable[object],
    *,
    rectangles: Sequence[tuple[int, int]],
    width_cap_for: dict[int, int],
    device: torch.device,
    dtype: torch.dtype,
    batched: bool,
    forced_rect: tuple[int, int] | None = None,
    forced_packed: bool = False,
) -> EncoderRectPlan | list[EncoderGroupPlan] | None:
    """Give each encoder metadata object its own plan, with its own causality; return the last."""
    plan = None
    seen: set[int] = set()
    causal: set[bool] = set()
    for md in metadatas:
        if id(md) in seen or not hasattr(md, "encoder_plan"):
            continue
        seen.add(id(md))
        encoder_md = cast(SpyreAttentionMetadata, md)
        causal.add(encoder_md.apply_causal_mask)
        if encoder_md.encoder_plan is None:
            if forced_rect is not None and forced_packed:
                plan = forced_packed_plan(*forced_rect, dtype, device)
            elif forced_rect is not None:
                plan = forced_rect_plan(*forced_rect, dtype, device, encoder_md.apply_causal_mask)
            else:
                plan = build_encoder_plan(
                    encoder_md,
                    rectangles=rectangles,
                    width_cap_for=width_cap_for,
                    device=device,
                    dtype=dtype,
                    batched=batched,
                )
            encoder_md.encoder_plan = plan
        else:
            plan = encoder_md.encoder_plan

    # The traced rectangle reads one published mask in every inlined layer, so groups
    # that differ in causality cannot share it.
    if isinstance(plan, EncoderRectPlan) and encoder_inline_active() and len(causal) > 1:
        raise NotImplementedError(
            "Encoder attention groups mix causal and bidirectional masks; the traced "
            "rectangle path publishes one mask for all of them."
        )
    return plan


class SpyreEncoderAttentionImpl(SpyreAttentionImpl):
    """Bidirectional encoder self-attention (no KV cache).

    The platform selects this impl for ENCODER/ENCODER_ONLY layers (see
    ``TorchSpyrePlatform.get_attn_backend_cls``). ``forward`` reads the step's plan
    off the metadata and runs the path that plan's type names; it never decides the
    path itself, so every layer in the stack agrees.

    Causality is per attention group, read off the metadata's ``apply_causal_mask``:
    ``EncoderOnlyAttention`` layers arrive bidirectional, ``CausalEncoderOnlyAttention``
    layers (CLIP text, ``models/clip.py``) causal.
    """

    keeps_kv_cache: ClassVar[bool] = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Upstream checks supports_sink() on CUDA/ROCm only, and these kernels never read
        # the sinks (openai_privacy_filter passes them), so this is the only guard.
        if self._sinks_source is not None:
            raise NotImplementedError("Spyre encoder attention does not support attention sinks")
        # `== STOCK`, not `!= NONE`: a CompilationConfig that never went through the
        # platform hook leaves mode unset (Python None), which `!= NONE` would wrongly
        # treat as compiled. The platform resolves compiled runs to STOCK, which is also
        # what the `default_vllm_config` test fixture ends up with.
        mode = get_current_vllm_config().compilation_config.mode
        self._compile_attn = mode == CompilationMode.STOCK_TORCH_COMPILE
        if self._compile_attn:
            self._rect_fn = _encoder_rect_compiled
            self._rect_out_fn = _encoder_rect_out_compiled
            self._gather_fn = _encoder_gather_compiled
            self._sdpa_fn = _encoder_sdpa_compiled
            self._fused_fn = _encoder_fused_compiled
        else:
            self._rect_fn = _encoder_rect_kernel
            self._rect_out_fn = _encoder_rect_kernel_out
            self._gather_fn = _encoder_gather_kernel
            self._sdpa_fn = _encoder_sdpa_kernel
            self._fused_fn = _encoder_fused_kernel
        # get_current_vllm_config() only works at construction time; forward() runs
        # through a custom-op boundary that loses the context.
        config = get_current_vllm_config()
        tables = encoder_shape_tables(config)
        self._rectangles = list(tables.rectangles)
        self._groups_by_rows = dict(tables.tier_groups)
        self._budgets = set(tables.budgets)
        self._width_caps_by_rows = {
            rows: group_width_caps(groups) for rows, groups in tables.tier_groups
        }
        self._warmed_rows: set[int] = set()

    def record_graphs(self, *args, **kwargs) -> int:
        """Nothing to page: ``warm_kernels`` traces every declared shape instead."""
        return 0

    def _run_rect(self, out, query, key, value, plan_mask, width, extent, heads, kv_heads, dim):
        if out is None:
            return self._rect_fn(
                query,
                key,
                value,
                plan_mask,
                self.scale,
                width,
                extent,
                heads,
                kv_heads,
                dim,
            )
        return self._rect_out_fn(
            out,
            query,
            key,
            value,
            plan_mask,
            self.scale,
            width,
            extent,
            heads,
            kv_heads,
            dim,
        )

    def _run_gather(self, query, key, value, row_index):
        return self._gather_fn(query, key, value, row_index)

    def _run_attn(self, q_rows, k_rows, v_rows, mask, group, heads, kv_heads, dim):
        return self._sdpa_fn(
            q_rows,
            k_rows,
            v_rows,
            mask,
            self.scale,
            group,
            heads,
            kv_heads,
            dim,
        )

    def _run_fused(self, out, row_index, query, key, value, mask, group, heads, kv_heads, dim):
        return self._fused_fn(
            out,
            row_index,
            query,
            key,
            value,
            mask,
            self.scale,
            group,
            heads,
            kv_heads,
            dim,
        )

    def warm_kernels(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
        causal: bool = False,
    ) -> int:
        """Trace every declared shape, on the caller's own tensors.

        A Spyre tensor's device layout is part of its cache key, and neither a fused-QKV
        ``query`` (a strided view) nor ``output`` (a view of a 2-D allocation) is
        reproduced by a same-shaped fresh tensor. Writing into the caller's ``output`` is
        safe: the real work right after overwrites every real request's rows.

        A buffer that is not one of the declared bodies warms nothing -- every shape
        is sized against its own body, so a different row count indexes out of bounds.
        Each body is traced once; a longer model has several.

        ``causal`` is the group's ``apply_causal_mask``: a causal mask is
        ``[N, 1, L, L]`` rather than ``[N, 1, 1, L]``, a different compiled variant.
        """
        rows = query.shape[0]
        if rows in self._warmed_rows or rows not in self._budgets:
            return 0
        self._warmed_rows.add(rows)
        dtype, device = query.dtype, query.device
        index_dtype = encoder_index_dtype(device)
        traced = 0

        # Traced in, a rectangle's shape *is* a block graph, warmed by the runner's
        # per-rectangle dummy runs; tracing it here would compile a kernel nothing calls.
        rectangles = (
            []
            if encoder_inline_active()
            else [(extent, width) for extent, width in self._rectangles if extent * width == rows]
        )
        for extent, width in rectangles:
            mask = convert(encoder_key_pad_mask(extent, [extent] * width, dtype, causal), device)
            self._run_rect(
                output, query, key, value, mask, width, extent, num_heads, num_kv_heads, head_size
            )
            traced += 1

        for width, extent in self._groups_by_rows.get(rows, ()):
            row_index = convert(
                torch.cat([encoder_row_table(0, extent, extent, index_dtype)] * width),
                device,
            )
            mask = convert(encoder_key_pad_mask(extent, [extent] * width, dtype, causal), device)
            self._run_fused(
                output,
                row_index,
                query,
                key,
                value,
                mask,
                width,
                num_heads,
                num_kv_heads,
                head_size,
            )
            traced += 1
        return traced

    def forward(  # ty: ignore[invalid-method-override]
        self,
        layer: AttentionLayer,
        query: torch.Tensor,  # [num_tokens, num_heads, head_size]
        key: torch.Tensor,  # [num_tokens, num_kv_heads, head_size]
        value: torch.Tensor,  # [num_tokens, num_kv_heads, head_size]
        kv_cache: SpyrePagedKVCache,
        attn_metadata: SpyreAttentionMetadata,
        output: torch.Tensor,  # [num_tokens, num_heads, head_size]
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, kv_cache, output_scale, output_block_scale
        if attn_metadata is None:
            return output

        num_heads = query.shape[1]
        num_kv_heads = key.shape[1]
        head_size = query.shape[2]

        # Everything runs where the result lands. A real step already has all four on
        # the same device; unit tests hand in host activations.
        if query.device != output.device:
            query = convert(query, output.device)
            key = convert(key, output.device)
            value = convert(value, output.device)

        plan = attn_metadata.encoder_plan
        if plan is None:
            # Fallback for a caller that did not pre-build one. Ragged path only: the grid
            # layout is a contract with ``_preprocess``, so a rectangle the runner did
            # not lay out would read the wrong rows. Caps are for this buffer's body;
            # ``query.shape[0]`` is that row count. An unknown count keeps each group
            # at width 1 rather than borrowing the largest body's cap.
            plan = build_encoder_plan(
                attn_metadata,
                rectangles=(),
                width_cap_for=self._width_caps_by_rows.get(query.shape[0], {}),
                device=query.device,
                dtype=query.dtype,
                batched=self._compile_attn,
            )
            attn_metadata.encoder_plan = plan

        # A sub-stick head size runs the whole attention widened to a stick, on our own
        # output buffer; `caller_output` is the narrow one to write back into at the end.
        caller_output = output
        head_pad = -head_size % ENCODER_LEN_ALIGNMENT
        if head_pad:
            query, key, value, output = _widen_head_dim(
                query, key, value, output, num_heads, head_size + head_pad
            )
            head_size += head_pad

        # Re-checked per call: vLLM hands out a fresh output buffer per layer.
        fused_store_ok = (
            self._compile_attn
            and output.dtype == query.dtype
            # A nonzero offset is a separate compiled variant (torch-spyre#4449), so
            # store through our own buffer instead of specialising per buffer.
            and output.storage_offset() == 0
            and output.is_contiguous()
        )

        if fused_store_ok:
            # Here, not in the runner's warmup: a Spyre tensor's device layout is part of
            # the compile cache key, so the declared shapes must be traced against these
            # buffers. Self-guarded, so only the first call of the run does the work.
            self.warm_kernels(
                query,
                key,
                value,
                output,
                num_heads,
                num_kv_heads,
                head_size,
                attn_metadata.apply_causal_mask,
            )

        if isinstance(plan, EncoderRectPlan):
            self._forward_rect(plan, query, key, value, output, fused_store_ok, head_size)
        else:
            self._forward_groups(plan, query, key, value, output, fused_store_ok, head_size)

        if output is not caller_output:
            return _narrow_head_dim_into(output, caller_output)
        return output

    def _forward_rect(self, plan, query, key, value, output, fused_store_ok, head_size) -> None:
        num_heads, num_kv_heads = query.shape[1], key.shape[1]
        if fused_store_ok:
            self._run_rect(
                output,
                query,
                key,
                value,
                plan.mask,
                plan.width,
                plan.extent,
                num_heads,
                num_kv_heads,
                head_size,
            )
            return
        attn = self._run_rect(
            None,
            query,
            key,
            value,
            plan.mask,
            plan.width,
            plan.extent,
            num_heads,
            num_kv_heads,
            head_size,
        )
        output.copy_(attn)

    def _forward_groups(self, plans, query, key, value, output, fused_store_ok, head_size) -> None:
        """Each group writes a disjoint row set, so order is immaterial."""
        num_heads, num_kv_heads = query.shape[1], key.shape[1]
        for plan in plans:
            if fused_store_ok:
                self._run_fused(
                    output,
                    plan.row_table,
                    query,
                    key,
                    value,
                    plan.mask,
                    plan.group,
                    num_heads,
                    num_kv_heads,
                    head_size,
                )
                continue
            q_rows, k_rows, v_rows = self._run_gather(query, key, value, plan.row_table)
            attn = self._run_attn(
                q_rows,
                k_rows,
                v_rows,
                plan.mask,
                plan.group,
                num_heads,
                num_kv_heads,
                head_size,
            )
            for i, (start, query_len) in enumerate(zip(plan.starts, plan.query_lens)):
                base = i * plan.extent
                output[start : start + query_len] = attn[base : base + query_len]


class SpyreEncoderAttentionBackend(SpyreAttentionBackend):
    """Encoder-only (no KV cache) variant of the Spyre backend."""

    # These layers have no KV cache, but vLLM still hands encoder-only specs a
    # zero-filled slot mapping, so upstream must skip `unified_kv_cache_update` entirely.
    forward_includes_kv_cache_update: bool = True

    @staticmethod
    def get_impl_cls() -> type[SpyreEncoderAttentionImpl]:
        return SpyreEncoderAttentionImpl


_ORIG_ATTENTION_FORWARD = Attention.forward


class EncoderGrid:
    """This step's ``[width, 1, 1, extent]`` mask (``[width, 1, extent, extent]`` when
    causal), or ``None`` off the rectangular path.

    ``(width, extent)`` is read from the mask's *shape*, not off the step's plan: ``view``
    needs both as trace-time ints, and the plan is a fresh object every step, so Dynamo
    would guard on attributes of an ever-changing identity instead of on a static shape.
    ``attn_metadata[layer_name]`` cannot serve either -- vLLM hoists layer names into
    opaque graph inputs (torch >= 2.11), so that lookup does not resolve at trace time.
    """

    def __init__(self) -> None:
        self.mask: torch.Tensor | None = None

    def publish(self, mask: torch.Tensor | None) -> None:
        self.mask = mask


_encoder_grid = EncoderGrid()
_inline_layers: weakref.WeakSet[Attention] = weakref.WeakSet()


def encoder_grid() -> EncoderGrid:
    return _encoder_grid


def encoder_inline_active() -> bool:
    return len(_inline_layers) > 0


def publish_encoder_grid(plan: object) -> None:
    """Publish a rectangle's mask, or ``None`` for the ragged path.

    The ragged path must keep publishing ``None``: it dispatches once per group, so tracing
    it in would make the block graph's *structure* depend on the step's group multiset --
    unbounded, and impossible to warm at startup.
    """
    _encoder_grid.publish(plan.mask if isinstance(plan, EncoderRectPlan) else None)


def _spyre_encoder_attention_forward(
    self: Attention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output_shape: torch.Size | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Trace the rectangular path into the caller's graph; anything else falls through.

    Deliberately bypasses the impl: going through it would re-enter ``torch.compile`` for
    the already-compiled kernel inside a traced region. The fallthrough is upstream's own
    ``forward`` rather than a copy, so the ragged path is untouched.
    """
    mask = _encoder_grid.mask
    # The inline path returns [tokens, num_heads * head_size], so a caller asking for any
    # other output shape or dtype has to take the fallthrough.
    if mask is None or output_dtype not in (None, query.dtype) or output_shape is not None:
        return _ORIG_ATTENTION_FORWARD(self, query, key, value, output_shape, output_dtype)

    num_heads, num_kv_heads = self.num_heads, self.num_kv_heads
    head_size = self.head_size
    attn = _encoder_rect_kernel(
        query.view(-1, num_heads, head_size),
        key.view(-1, num_kv_heads, head_size),
        value.view(-1, num_kv_heads, head_size),
        mask,
        self.impl.scale,
        mask.shape[0],
        mask.shape[-1],
        num_heads,
        num_kv_heads,
        head_size,
    )
    return attn.reshape(-1, num_heads * head_size)


def _inline_refusal(layer: Attention) -> str | None:
    if not isinstance(layer.impl, SpyreEncoderAttentionImpl):
        return f"impl is {type(layer.impl).__name__}, not the Spyre encoder impl"
    if not layer.impl._compile_attn:
        return "attention is eager, so there is no outer graph to fuse into"
    if layer.head_size != layer.head_size_v:
        return f"head_size {layer.head_size} != head_size_v {layer.head_size_v}"
    if layer.head_size % ENCODER_LEN_ALIGNMENT:
        # _widen_head_dim round-trips through the host, which cannot be traced at all.
        return (
            f"head_size {layer.head_size} is not a whole {ENCODER_LEN_ALIGNMENT}-element "
            "stick, so attention has to run widened via the host"
        )
    return None


def install_encoder(layers: Iterable[Attention]) -> EncoderGrid:
    """Bind the traced forward onto eligible encoder layers."""
    encoder = [
        layer
        for layer in layers
        if layer.attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY)
    ]
    if not encoder:
        return _encoder_grid

    refusal = next((r for r in map(_inline_refusal, encoder) if r is not None), None)
    if refusal is not None:
        logger.info("Encoder attention stays behind the opaque op: %s.", refusal)
        return _encoder_grid

    for layer in encoder:
        layer.forward = types.MethodType(  # ty: ignore[invalid-assignment]
            _spyre_encoder_attention_forward, layer
        )
        _inline_layers.add(layer)
    logger.info("Tracing encoder attention into the outer graph for %d layers.", len(encoder))
    return _encoder_grid
