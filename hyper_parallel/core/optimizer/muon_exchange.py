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
"""Route equal FSDP row shards to their Muon compute owners and return only local updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Iterator

import torch
import torch.distributed as dist


class Owners(dict):
    """The coordinate mapping and packing order for a single shard axis."""

    def __init__(self, coordinates: dict, world: int, shared: tuple) -> None:
        super().__init__(coordinates)
        self.by_rank = [[] for _ in range(world)]
        self.sizes = [0] * world
        self.shared = shared


@dataclass
class Transfer:
    """Buffers kept alive until the reverse communication finishes."""

    owners: Owners
    inputs: torch.Tensor
    outputs: torch.Tensor
    local: dict


def plan(params: list, coordinates: dict, world: int, shared: tuple = ()) -> Owners:
    """Partition a vector of contiguous row-sharded matrices by NS owner."""
    owners = Owners(coordinates, world, shared)
    for p in params:
        (owner,) = coordinates[p]
        if p.shape[0] % world or not 0 <= owner < world:
            raise ValueError("expected evenly row-sharded parameters")
        count = p.numel() // world
        owners.by_rank[owner].append((p, owners.sizes[owner], count))
        owners.sizes[owner] += count
    # Some HCCL versions reject zero-size peers. Keep these cells inert.
    owners.sizes = [size or 256 for size in owners.sizes]
    return owners


def pack_local(owners: Owners, shards: dict) -> torch.Tensor:
    """Pack local row shards in the destination order of the exchange."""
    sample = next(iter(shards.values()))
    chunks = []
    for group in owners.by_rank:
        if not group:
            chunks.append(sample.new_zeros(256))
        for p, _, size in group:
            chunks.append(shards[p].reshape(size))
    return torch.cat(chunks)


def unpack_owner(owners: Owners, rank: int, received: torch.Tensor) -> dict:
    """Restore each full matrix assigned to this compute rank."""
    rows = received.view(len(owners.sizes), owners.sizes[rank])
    return {p: rows[:, offset : offset + size].contiguous().view(p.shape) for p, offset, size in owners.by_rank[rank]}


def pack_owner(owners: Owners, rank: int, updates: dict, device: torch.device) -> torch.Tensor:
    """Pack the update slices to send back to their parameter owners."""
    world = len(owners.sizes)
    columns = [updates[p].reshape(world, count).to(torch.bfloat16) for p, _, count in owners.by_rank[rank]]
    if not columns:
        return torch.zeros(world * owners.sizes[rank], device=device, dtype=torch.bfloat16)
    return torch.cat(columns, dim=1).reshape(-1)


def local_updates(owners: Owners, received: torch.Tensor) -> Iterator[tuple]:
    """Yield only the valid slices in the returned buffers."""
    for values, group in zip(received.split(owners.sizes), owners.by_rank):
        for p, offset, count in group:
            yield p, values.narrow(0, offset, count)


class OwnerInputs(dict):
    """Full local inputs and independent row-parallel products from this batch."""

    def __init__(self, values: dict, shared: dict, pg: dist.ProcessGroup) -> None:
        super().__init__(values)
        self.shared = shared
        self.pg = pg


def exchange_inputs(
    params: list,
    inputs: list,
    coords: dict,
    pg: dist.ProcessGroup,
    row_minimum: int,
    overlap_work: Callable | None,
) -> tuple[OwnerInputs, Owners]:
    """Exchange complete input rows with their assigned rank, joining even if local work fails."""
    world, rank = dist.get_world_size(pg), dist.get_rank(pg)
    shards = dict(zip(params, inputs, strict=True))
    shared = {}
    regular = []
    for param, tensor in shards.items():
        if (
            row_minimum
            and param.ndim == 2
            and param.numel() >= row_minimum
            and param.size(0) > param.size(1)
            and param.size(1) % world == 0
            and tensor.dtype == torch.bfloat16
        ):
            shared[param] = gather(tensor.view(-1, param.size(1)), pg)
        else:
            regular.append(param)
    owners = plan(regular, coords, world, tuple(shared))
    send = pack_local(owners, shards)
    received = send.new_empty(world * owners.sizes[rank])
    work = dist.all_to_all_single(received, send, [owners.sizes[rank]] * world, owners.sizes, group=pg, async_op=True)
    try:
        if overlap_work is not None:
            overlap_work()
    finally:
        work.wait()
    return OwnerInputs(unpack_owner(owners, rank, received), shared, pg), owners


def launch_return(transfer: Transfer, pg: dist.ProcessGroup) -> list[dist.Work]:
    """Start the reverse exchange. The caller retains both buffers until completion."""
    sizes = transfer.owners.sizes
    return [
        dist.all_to_all_single(
            transfer.outputs, transfer.inputs, sizes, [sizes[dist.get_rank(pg)]] * len(sizes), group=pg, async_op=True
        )
    ]


def row_ns(
    weight: torch.Tensor, coefficients: Iterable, eps: float, rank: int, size: int, assemble: Callable
) -> torch.Tensor:
    """Partition M only. No partial dot products or cross-rank floating-point sums."""
    if weight.dtype != torch.bfloat16:
        raise TypeError("row-parallel Muon requires BF16 input")
    if (
        size < 1
        or not 0 <= rank < size
        or weight.ndim != 2
        or weight.size(0) <= weight.size(1)
        or weight.size(1) % size
    ):
        raise ValueError("expected a tall matrix with evenly divisible columns")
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
