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
"""Replay the pinned optimizer's static unit layout, never its gradient values."""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any
from unittest.mock import patch


def signature(adapter: Any) -> tuple:
    """Describe the current layout without retaining step-dependent gradients."""
    opt = adapter.optimizer
    shape = []
    for group in opt.param_groups:
        members = []
        for p in group["params"]:
            g = p.grad
            members.append((id(p), None if g is None else (tuple(g.shape), g.dtype, g.device, g.layout)))
        shape.append((id(group), group.get("amsgrad"), tuple(members)))
    slots = []
    for key, slot in adapter._slots.items():
        slots.append(
            (
                key,
                id(slot),
                slot.packed,
                slot.swappable,
                slot.host_offset,
                slot.numel,
                slot.shape,
                slot.dtype,
                slot.device,
                id(slot.cpu_tensor),
            )
        )
    for ident, (param, key) in adapter._packed_state_bindings.items():
        slot = adapter._slots[id(param), key]
        if id(slot) != ident or opt.state[param][key] is not slot.tensor:
            raise RuntimeError("optimizer state rebound during schedule replay")
    return (
        tuple(shape),
        tuple(slots),
        id(getattr(opt, "_hsdp_assignment_batches", None)),
        adapter.runtime._host_layout_signature,
    )


class StaticPlan:
    """Learn after lazy initialization. This runner never resets parameters."""

    def __init__(self, adapter: Any) -> None:
        self.adapter = adapter
        self.units = None
        self.replays = 0

    def install(self, stack: ExitStack) -> None:
        """Install the selected overrides in this dedicated training process."""
        adapter = self.adapter
        if self.units is None:
            original = adapter.prepare_pipeline

            def remember(batches, step_context):
                original(batches, step_context)
                self.capture(batches, step_context)

            stack.enter_context(patch.object(adapter, "prepare_pipeline", remember))
        else:
            stack.enter_context(patch.object(adapter, "prepare_step", self.prepare))
            stack.enter_context(patch.object(adapter, "partition_update_units", self.partition))
            stack.enter_context(patch.object(adapter, "prepare_pipeline", self.ready))
        stack.callback(self.clear)

    def capture(self, batches: list, context: dict) -> None:
        """Record the validated batch order after lazy optimizer initialization."""
        self.muon = "broadcaster" in context
        if set(context) != ({"units", "broadcaster"} if self.muon else {"units"}):
            raise RuntimeError("unknown swap context")
        if self.muon:
            self.broadcast = type(context["broadcaster"])
        self.units = context["units"]
        self.batches = batches
        if not self.units or sorted(map(id, self.units)) != sorted(id(u) for b in batches for u in b):
            raise RuntimeError("unexpected swap partition")
        self.expected = signature(self.adapter)

    def prepare(self) -> dict:
        """Create an isolated asset view and deterministic image-caption samples."""
        adapter = self.adapter
        if signature(adapter) != self.expected:
            raise RuntimeError("parameter, gradient or swap layout changed")
        if self.muon or adapter.is_new_adamw:
            for group in adapter.optimizer.param_groups:
                group["step"] = (group.get("step") or 0) + 1
        context = {"units": self.units}
        if self.muon:
            context["broadcaster"] = self.broadcast(adapter.optimizer)
        else:
            for unit in self.units:
                unit.grad = unit.param.grad
        return context

    def partition(self, units: list, step_context: dict) -> list:
        """Recover the cached batches only when the update units match."""
        if units is not self.units or step_context["units"] is not self.units:
            raise RuntimeError("unexpected update unit identity")
        return self.batches

    def ready(self, batches: list, step_context: dict) -> None:
        """Verify the replay order before any staged state is consumed."""
        if batches is not self.batches or step_context["units"] is not self.units:
            raise RuntimeError("unexpected optimizer batches")
        self.replays += 1

    def clear(self) -> None:
        """Release references to gradients before the next step."""
        if self.units and not self.muon:
            for unit in self.units:
                unit.grad = None
