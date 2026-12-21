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
"""Intra-step overlap of packed optimizer DMA with the joint graph and Muon.

Only the pinned HP runtime used by this driver is supported. Its partitioner,
per-batch math, autograd and Muon completion protocol are left untouched.
One device slice per packed slot removes the double buffer reuse dependency.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any, Iterable
from unittest.mock import patch

import torch

from .frozen import StaticPlan


def validate_ranges(plans: Iterable, sizes: dict) -> None:
    """Every active slot is transferred once and only once. Reject stale views."""
    cursor = dict.fromkeys(sizes, 0)
    for plan in plans:
        for dtype, region in plan.regions.items():
            if dtype not in cursor or region.host_offset != cursor[dtype] or region.numel < 0:
                raise RuntimeError("invalid packed optimizer region")
            cursor[dtype] += region.numel
    if cursor != sizes:
        raise RuntimeError("incomplete packed optimizer coverage")


def _defer(*args):
    # Per-batch waits existed for double buffer reuse. We own a distinct
    # slice per batch until the entire optimizer chain has been drained.
    pass


class Leaf:
    """One packed optimizer and its step-local device buffers."""

    def __init__(self, runtime: Any, chain: Any) -> None:
        self.rt, self.chain = runtime, chain
        self.host = dict(runtime._host_buffers)
        self.layout = runtime._host_layout_signature
        self.sent = set()
        self.buffers = {}
        self.started = False

    def stage(self, stack: ExitStack) -> None:
        """Start the host-to-device copy and install per-batch slot bindings."""
        rt = self.rt
        if not self.host or rt._packed_batch_plans or rt._packed_tail_event is not None:
            raise RuntimeError("expected idle, initialized packed swap state")
        stream = rt._get_copy_stream()
        with torch.no_grad(), rt.stream_context(stream):
            for key, tensor in self.host.items():
                self.buffers[key] = tensor.to(self.chain.device, non_blocking=True)
                self.chain.counts["h2d"] += tensor.numel() * tensor.element_size()
        for name, fn in (
            ("begin_packed_step", self.begin),
            ("enqueue_packed_prefetch", _defer),
            ("wait_packed_prefetch", _defer),
            ("activate_packed_batch", self.activate),
            ("enqueue_packed_offload_prefetch", self.offload),
            ("wait_packed_offload", _defer),
            ("finish_packed_offload", _defer),
            ("end_packed_step", _defer),
        ):
            stack.enter_context(patch.object(rt, name, fn))

    def begin(self, batches: list) -> None:
        """Validate the packed ranges and establish copy-stream dependencies."""
        rt = self.rt
        self.chain.barrier()
        if (
            self.started
            or rt._host_layout_signature != self.layout
            or rt._host_buffers.keys() != self.host.keys()
            or any(rt._host_buffers[k] is not v for k, v in self.host.items())
        ):
            raise RuntimeError("staged optimizer layout changed before consumption")
        plans = [rt._build_packed_batch_plan(b) for b in batches]
        validate_ranges(plans, {k: t.numel() for k, t in self.host.items()})
        rt._packed_batch_plans = plans
        self.started = True

    def activate(self, batch_index: int, staging_index: int) -> None:
        """Bind this batch to its disjoint staging-buffer slices."""
        for dtype, region in self.rt._packed_batch_plans[batch_index].regions.items():
            for slot in region.slots:
                view = self.buffers[dtype].narrow(0, slot.host_offset, slot.numel).view(slot.shape)
                self.rt._bind_packed_slot(slot, view)
                slot.state, slot.event = "device", None

    def offload(self, batch_index: int, next_index: int, staging_index: int) -> None:
        """Queue updated optimizer slots for return to their host backing store."""
        rt = self.rt
        if batch_index in self.sent:
            raise RuntimeError("duplicate swap offload")
        stream = rt._get_copy_stream()
        fence = rt._record_current_stream_event()
        with rt.stream_context(stream):
            rt.wait_event(fence, stream)
            for dtype, region in rt._packed_batch_plans[batch_index].regions.items():
                span = (0, region.host_offset, region.numel)
                host = self.host[dtype].narrow(*span)
                host.copy_(self.buffers[dtype].narrow(*span), non_blocking=True)
                self.chain.counts["d2h"] += host.numel() * host.element_size()
                for slot in region.slots:
                    slot.state = "d2h"
            rt._packed_tail_event = rt.record_event(stream)
        self.sent.add(batch_index)

    def drain(self) -> None:
        """Restore the original runtime and release staging buffers."""
        # The original HP cleanup synchronizes the copy stream, restores host
        # views, and handles a partially updated batch on the exception path.
        self.rt.end_packed_step()
        self.buffers.clear()


class StagedSwap:
    """Coordinate DMA and restore the trainer's optimizer runtime after each step."""

    def __init__(self, trainer: Any, cache: bool = False, stream_wait: bool = False) -> None:
        opt = trainer.base.optimizer
        if not hasattr(opt, "chained_optimizers"):
            opt = opt.optimizer
        self.runtimes = [leaf.runtime for leaf in opt.chained_optimizers]
        self.stream_wait = stream_wait
        self.plans = []
        if cache:
            self.plans = [StaticPlan(leaf.adapter) for leaf in opt.chained_optimizers]
        if len(self.runtimes) != 2 or not all(r.packed_enabled for r in self.runtimes):
            raise RuntimeError("expected two packed swap optimizers")
        self.device = torch.device("npu", torch.npu.current_device())
        self.stack = None
        step = trainer.base.step_optimizers_and_schedulers

        def update(*args, **kwargs):
            try:
                result = step(*args, **kwargs)
            except BaseException:
                self.close()
                raise
            self.close(check=True)
            return result

        trainer.base.step_optimizers_and_schedulers = update

    def start(self) -> None:
        """Stage both optimizer leaves for the current training step."""
        if self.stack is not None:
            raise RuntimeError("expected one microbatch per optimizer step")
        self.fenced = False
        self.counts = {"h2d": 0, "d2h": 0}
        self.stack = ExitStack()
        self.leaves = []
        try:
            for rt in self.runtimes:
                leaf = Leaf(rt, self)
                self.leaves.append(leaf)
                self.stack.callback(leaf.drain)
                leaf.stage(self.stack)
            for plan in self.plans:
                plan.install(self.stack)
        except BaseException:
            self.close()
            raise

    def barrier(self) -> None:
        """Join both copy streams before using the optimizer slots."""
        # All graph grad outputs have already joined the current stream.
        # Only packed state is produced on separate copy streams.
        if not self.fenced:
            if self.stream_wait:
                current = torch.npu.current_stream(self.device)
                for rt in self.runtimes:
                    current.wait_stream(rt._get_copy_stream())
                self.counts["stream_waits"] = len(self.runtimes)
            else:
                torch.npu.synchronize(self.device)
            self.fenced = True

    def close(self, check: bool = False) -> None:
        """Drain outstanding work and release step-local references."""
        if self.stack is None:
            return
        stack, self.stack = self.stack, None
        stack.close()
        if check and (
            not all(leaf.sent for leaf in self.leaves)
            or not self.counts["h2d"]
            or self.counts["h2d"] != self.counts["d2h"]
        ):
            raise RuntimeError("incomplete staged optimizer transfer")
        self.leaves.clear()
