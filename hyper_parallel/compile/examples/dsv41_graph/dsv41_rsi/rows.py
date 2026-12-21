# Copyright 2026 Huawei Technologies Co., Ltd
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
# ============================================================================
"""Distribute the largest Engram Newton–Schulz job across the FSDP group."""

from __future__ import annotations

from typing import Any, Callable, Iterable

import torch
import torch.distributed as dist

from hyper_parallel.core.optimizer.muon import (
    _resolve_ns_coefficients,
    compute_muon_slice_scale,
)

WKV = (25600, 6144)


def row_ns(
    weight: torch.Tensor, coefficients: Iterable, eps: float, rank: int, size: int, assemble: Callable
) -> torch.Tensor:
    """Partition M only. No partial dot products or cross-rank floating-point sums."""
    if weight.dtype != torch.bfloat16:
        raise TypeError("only the pinned BF16 Muon path is supported")
    if weight.ndim != 2 or weight.size(0) <= weight.size(1) or weight.size(1) % size:
        raise ValueError("expected a tall, evenly divisible Engram matrix")
    x = weight.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    n = x.shape[0] // size
    start = rank * n
    # Replicate the exact normalized view and the update, computing only
    # this rank's rows of each matrix product. Preserve the original strides.
    for a, b, c in coefficients:
        left = x.narrow(0, start, n).mT.contiguous().mT
        gram = torch.matmul(left, x.mT)
        full_gram = assemble(gram)
        square = torch.matmul(gram, full_gram)
        gram.mul_(b).add_(square.mul_(c))
        product = torch.matmul(gram, x)
        x.mul_(a).add_(assemble(product))
    return x.mT


def gather(tensor: torch.Tensor, pg: dist.ProcessGroup, on_transfer: Callable | None = None) -> torch.Tensor:
    """Assemble independent result rows, draining pending communication on errors."""
    peers = dist.get_world_size(pg)
    result = tensor.new_empty(peers * tensor.shape[0], tensor.shape[1])
    send = tensor.contiguous()
    if on_transfer is None:
        dist.all_gather_into_tensor(result, send, group=pg)
    else:
        work = dist.all_gather_into_tensor(result, send, group=pg, async_op=True)
        try:
            on_transfer()
        finally:
            work.wait()
    return result


def update(
    opt: Any,
    p: torch.Tensor,
    weight: torch.Tensor,
    group: dict,
    pg: dist.ProcessGroup,
    on_transfer: Callable | None = None,
) -> torch.Tensor:
    """Apply the row-distributed Newton-Schulz update to the Engram projection."""

    if (
        opt.ns_transform_fn is not None
        or opt.zeropower_fn is not None
        or tuple(weight.shape) != WKV
        or dist.get_world_size(pg) != 8
    ):
        raise RuntimeError("unexpected Newton–Schulz transform or shard group")
    _, views = opt._reshape_ns_input(p, weight)
    if len(views) != 1 or views[0] is not weight:
        raise RuntimeError("Engram requires an untransformed matrix")
    coeffs = _resolve_ns_coefficients(group["ns_steps"], group["ns_variant"], group["ns_coefficients"])
    rank = dist.get_rank(pg)
    delta = row_ns(weight, coeffs, group["ns_epsilon"], rank, 8, lambda t: gather(t, pg, on_transfer))
    scale = compute_muon_slice_scale(
        delta, group["matched_adamw_rms"], zero_rms_scale_mode=group["zero_rms_scale_mode"]
    )
    if group["apply_lr_in_update"]:
        scale *= -group["lr"]
    # FSDP row layout is along the original tall axis.
    part = delta.chunk(8, dim=0)[rank].contiguous()
    return part.mul_(scale).to(torch.bfloat16)
