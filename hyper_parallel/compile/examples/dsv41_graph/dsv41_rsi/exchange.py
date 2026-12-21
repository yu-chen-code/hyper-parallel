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
"""Graph-only Muon transport for equal dim-0 FSDP shards.

A rank only needs the matrices on which it will run Newton-Schulz. Exchange
local momentum slices by compute owner, then reverse the transfer with the
updated slices. The grouping, arithmetic and update order remain Muon's.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterator

import torch
import torch.distributed as dist

from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.muon_shard import build_pad_ns_inputs
from hyper_parallel.core.optimizer.swap_muon import MuonSwapAdapter

from .placement import Placement
from .rows import WKV, update
from .rows import gather as full_matrix

COUNTS = Counter()
PLACEMENT = {}


class Owners(dict):
    """The normal coordinate mapping with its agreed, single-axis transfer plan."""


@dataclass
class Transfer:
    """Buffers kept alive until the reverse communication finishes."""

    owners: Owners
    inputs: torch.Tensor
    outputs: torch.Tensor


def plan(params: list, coordinates: dict, world: int) -> Owners:
    """Partition a vector of contiguous row-sharded matrices by NS owner."""
    owners = Owners(coordinates)
    owners.by_rank = [[] for _ in range(world)]
    owners.sizes = [0] * world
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
    columns = [updates[p].view(world, count).to(torch.bfloat16) for p, _, count in owners.by_rank[rank]]
    if not columns:
        return torch.zeros(world * owners.sizes[rank], device=device, dtype=torch.bfloat16)
    return torch.cat(columns, dim=1).reshape(-1)


def local_updates(owners: Owners, received: torch.Tensor) -> Iterator[tuple]:
    """Yield only the valid slices in the returned buffers."""
    for values, group in zip(received.split(owners.sizes), owners.by_rank):
        for p, offset, count in group:
            yield p, values.narrow(0, offset, count)


class Routed(dict):
    """Private copies independent of the lifetime of swappable momentum."""

    shared = None


@dataclass
class Pending:
    """Deferred owner computation with the original parameter assignment."""

    data: Routed
    group: dict
    size: int
    owners: Owners = None
    rank: int = -1
    device: object = None
    pg: object = None


def rebalance(params: list, coords: dict, loads: list[int], shape: Callable) -> dict:
    """Place entire shape groups without splitting or merging their NS batches."""
    groups = {}
    for p in params:
        groups.setdefault((shape(tuple(p.shape)), coords[p]), []).append(p)

    def cost(pack):
        return sum(p.numel() * min(shape(tuple(p.shape))) for p in pack)

    used, result = {}, {}
    for (key, _), pack in sorted(groups.items(), key=lambda item: -cost(item[1])):
        busy = used.setdefault(key, set())
        rank = min((i for i in range(len(loads)) if i not in busy), key=loads.__getitem__)
        busy.add(rank)
        loads[rank] += cost(pack)
        result.update((p, (rank,)) for p in pack)
    return result


def install(
    defer: bool = False, planned: bool = False, rows: bool = False, interleave: bool = False, local_stream: bool = False
) -> None:
    """Install the selected overrides in this dedicated training process."""

    if getattr(Muon, "_rsi_exchange", False):
        raise RuntimeError("transport already installed")
    gather_base = Muon._gather_shard_inputs
    pack_base = Muon._pack_shard_updates
    launch_base = Muon._launch_shard_axis_broadcasts
    apply_base = Muon._apply_shard_updates
    compute_base = Muon._compute_shard_updates
    pending, loads = [], {}
    if planned:
        schedule = Placement(8)

    def gather(
        self,
        params,
        param_to_ns_input,
        hsdp_assign,
        shard_compute_coord,
        buffer_cache,
        fallback_dtype=None,
        overlap_work=None,
        owner_buffer_cache=None,
    ):
        pgs = hsdp_assign.shard_pgs
        axes = hsdp_assign.layout_spec.shard_axes
        world = dist.get_world_size(pgs[0]) if len(pgs) == 1 and pgs[0] is not None else 1
        if world != 8 or len(axes) != 1 or axes[0][1] != 0 or not params or any(p.shape[0] % world for p in params):
            COUNTS["fallback"] += 1
            return gather_base(
                self,
                params,
                param_to_ns_input,
                hsdp_assign,
                shard_compute_coord,
                buffer_cache,
                fallback_dtype,
                overlap_work,
                owner_buffer_cache,
            )
        rank = dist.get_rank(pgs[0])
        index = {item.param: item.index for item in hsdp_assign.owned_records}
        coords = {p: shard_compute_coord.get(index[p], (0,)) for p in params}
        delay = defer and not hsdp_assign.is_replicated and self.post_update_fn is None
        ns = build_pad_ns_inputs(params, param_to_ns_input, self._param_shard_metadata, fallback_dtype=fallback_dtype)
        shards = dict(zip(params, ns))
        shared = None
        if rows and delay:
            large = [p for p in params if tuple(p.shape) == WKV]
            if large:
                (p,) = large
                shard = shards[p].view(WKV[0] // world, WKV[1])
                shared = (p, full_matrix(shard, pgs[0]))
                params = [q for q in params if q is not p]
        if delay:
            coords = rebalance(params, coords, loads.setdefault(pgs[0], [0] * world), self._shape_to_core_shape)
            if planned:
                if dist.get_process_group_ranks(pgs[0]) != list(range(8)):
                    raise ValueError("global placement requires the eight-rank FSDP group in rank order")
                coords = schedule.place(params, coords, self._shape_to_core_shape)
        owners = plan(params, coords, world)
        packed = pack_local(owners, shards)
        delivered = packed.new_empty(world * owners.sizes[rank])
        work = dist.all_to_all_single(
            delivered, packed, [owners.sizes[rank]] * world, owners.sizes, group=pgs[0], async_op=True
        )
        try:
            if overlap_work is not None:
                overlap_work()
        finally:
            work.wait()
        COUNTS["gather"] += 1
        data = unpack_owner(owners, rank, delivered)
        if delay:
            data = Routed(data)
            data.shared = shared
        return data, owners

    def compute(self, gathered_inputs, group, shard_size):
        if isinstance(gathered_inputs, Routed):
            return Pending(gathered_inputs, group, shard_size)
        return compute_base(self, gathered_inputs, group, shard_size)

    def pack(params, my_updates, param_compute_coord, local_coords, device, buffer_cache=None):
        owners = param_compute_coord
        if isinstance(my_updates, Pending):
            my_updates.owners = owners
            my_updates.rank = local_coords[0]
            my_updates.device = device
            return my_updates
        if not isinstance(owners, Owners):
            return pack_base(params, my_updates, owners, local_coords, device, buffer_cache)
        packed = pack_owner(owners, local_coords[0], my_updates, device)
        return Transfer(owners, packed, packed.new_empty(sum(owners.sizes)))

    def launch(packed, pg, dim_idx, downstream_coords):
        if isinstance(packed, Pending):
            packed.pg = pg
            return []
        if not isinstance(packed, Transfer):
            return launch_base(packed, pg, dim_idx, downstream_coords)
        sizes = packed.owners.sizes
        COUNTS["scatter"] += 1
        # The pipeline's pending object owns both buffers until work.wait().
        return [
            dist.all_to_all_single(
                packed.outputs, packed.inputs, sizes, [sizes[dist.get_rank(pg)]] * len(sizes), group=pg, async_op=True
            )
        ]

    def apply(self, packed, group, hsdp_assign):
        if isinstance(packed, Pending):
            if packed.pg is None or packed.group is not group or hsdp_assign.is_replicated:
                raise RuntimeError("invalid deferred Muon transport")
            pending.append((self, packed, hsdp_assign))
            return
        if not isinstance(packed, Transfer):
            return apply_base(self, packed, group, hsdp_assign)
        local, updates = [], []
        for p, values in local_updates(packed.owners, packed.outputs):
            target = to_local_if_dtensor(p.data)
            local.append(target)
            updates.append(values.view(target.shape))
        if not local:
            if not rows or packed.owners:
                raise RuntimeError("empty Muon exchange")
            # This assignment contained the distributed Engram job only.
            COUNTS["apply"] += 1
            return
        if group["weight_decay"]:
            torch._foreach_mul_(local, 1.0 - group["lr"] * group["weight_decay"])
        torch._foreach_add_(local, updates, alpha=1.0 if group["apply_lr_in_update"] else -group["lr"])
        COUNTS["apply"] += 1

    Muon._gather_shard_inputs = gather
    if defer:
        base_finish = MuonSwapAdapter.finish_step
        auxiliary = None

        def finish(adapter, step_context):
            nonlocal auxiliary
            if local_stream:
                if auxiliary is None:
                    auxiliary = torch.npu.Stream()
                primary = torch.npu.current_stream()
                # All owner tensors have already joined the caller stream.
                auxiliary.wait_stream(primary)
            if planned:
                schedule.finish()
                PLACEMENT.update(schedule.report)
            # Independent momentum inputs were packed by gather. All ranks
            # compute their private NS batches before the first reverse DMA.
            sends, works, seen, distributed = [], [], set(), []
            jobs = iter(pending)

            def consume():
                opt, item, assignment = next(jobs)
                if opt is not adapter.optimizer or not seen.isdisjoint(item.owners):
                    raise RuntimeError("deferred Muon requires distinct parameters")
                seen.update(item.owners)
                updates = compute_base(opt, item.data, item.group, item.size)
                blob = pack(None, updates, item.owners, (item.rank,), item.device)
                sends.append((blob, item, assignment))
                item.data.clear()

            def on_transfer():
                # Exchange only independent local matrix products here.
                # Keep the original order of the reverse collectives.
                if len(sends) < len(pending):
                    if not local_stream:
                        consume()
                    else:
                        # Only local matrix products run on this stream. HCCL
                        # launches remain in their original order on primary.
                        item = pending[len(sends)][1]
                        with torch.npu.stream(auxiliary):
                            for tensor in item.data.values():
                                tensor.record_stream(auxiliary)
                            consume()
                            blob = sends[-1][0]
                            blob.inputs.record_stream(primary)
                            blob.outputs.record_stream(primary)
                    COUNTS["interleaved"] += 1

            try:
                if rows:
                    for opt, item, _ in pending:
                        if item.data.shared is not None:
                            p, weight = item.data.shared
                            seen.add(p)
                            value = update(opt, p, weight, item.group, item.pg, on_transfer if interleave else None)
                            distributed.append((p, value, item.group))
                            item.data.shared = None
                            del weight
                    if len(distributed) != 1:
                        raise RuntimeError("expected a single distributed Engram matrix")
                while len(sends) < len(pending):
                    consume()
                if local_stream:
                    primary.wait_stream(auxiliary)
                    COUNTS["joined"] += 1
                for blob, item, _ in sends:
                    works.extend(launch(blob, item.pg, 0, ()))
            finally:
                pending.clear()
                loads.clear()
                for work in works:
                    work.wait()
            for blob, item, assignment in sends:
                apply(adapter.optimizer, blob, item.group, assignment)
                COUNTS["deferred"] += 1
            for p, value, group in distributed:
                local = to_local_if_dtensor(p.data)
                if group["weight_decay"]:
                    torch._foreach_mul_([local], 1.0 - group["lr"] * group["weight_decay"])
                factor = 1.0 if group["apply_lr_in_update"] else -group["lr"]
                torch._foreach_add_([local], [value.view(local.shape)], alpha=factor)
                COUNTS["engram_rows"] += 1
            return base_finish(adapter, step_context)

        MuonSwapAdapter.finish_step = finish
        Muon._compute_shard_updates = compute
    Muon._pack_shard_updates = staticmethod(pack)
    Muon._launch_shard_axis_broadcasts = staticmethod(launch)
    Muon._apply_shard_updates = apply
    Muon._rsi_exchange = True
