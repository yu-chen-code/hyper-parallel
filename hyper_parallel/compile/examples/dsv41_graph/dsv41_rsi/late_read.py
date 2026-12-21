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
"""Defer only the host-side observation of VLM scalars for one-microbatch training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator
from unittest.mock import patch

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Metric:
    """Defer a scalar read without changing Python division precision."""

    tensor: object
    divisor: int = 1

    def __truediv__(self, denominator: int) -> Metric:
        # HP divides loss and each log scalar on the host. Using tensor
        # division here would round at tensor precision instead of double.
        if not isinstance(denominator, int) or denominator < 1:
            raise ValueError("expected positive integer token count")
        return Metric(self.tensor, self.divisor * denominator)

    def read(self) -> float:
        """Resolve the current scalar after the required synchronization."""
        return self.tensor.item() / self.divisor


class TokenCount:
    """Get the current batch denominator before launching the joint graph."""

    def __init__(self, base: Any) -> None:
        # The first loss names are registered during postforward. The VLM
        # count already exists before that point. Check its family on return.
        self.key = "foundation_tokens"
        self.source = base.current_token_counts[self.key]
        mesh = base.mesh.dp_cp_mesh
        if (
            base.num_micro_batches != 1
            or self.source.numel() != 1
            or self.source.dtype not in (torch.int32, torch.int64)
            or mesh is None
            or mesh.size() != 8
        ):
            raise RuntimeError("expected one EP8/FSDP8 microbatch with integer token count")
        self.version = self.source._version
        self.total = (0 + self.source.detach()).to(base.device)
        dist.all_reduce(self.total, op=dist.ReduceOp.SUM, group=mesh.get_group())
        self.host = torch.empty_like(self.total, device="cpu", pin_memory=True)
        self.host.copy_(self.total, non_blocking=True)
        self.ready = torch.npu.Event()
        self.ready.record()

    def read(self, base: Any, check: bool) -> int:
        """Resolve the current scalar after the required synchronization."""
        if (
            base.loss_names[0].split("_loss", 1)[0] + "_tokens" != self.key
            or self.source is not base.current_token_counts[self.key]
            or self.source._version != self.version
            or self.key not in base.step_token_counts
        ):
            raise RuntimeError("token count changed during forward")
        self.ready.synchronize()
        count = max(self.host.item(), 1)
        if check and count != base._loss_denominator():
            raise ValueError("early token count differs from trainer")
        return count


def train_step(trainer: Any, iterator: Iterator, check: bool) -> dict:
    """Preserve HP VLM callbacks, optimizer, scheduler and scalar arithmetic."""
    # VLM dependencies are optional for CPU-only metric and denominator checks.
    from hyper_parallel.trainer.vlm_trainer import memory_profiler, synchronize

    base = trainer.base
    if (
        base.num_micro_batches != 1
        or base.graph_pipeline_enabled
        or getattr(base.model, "_hp_pipeline_partition", None) is not None
    ):
        raise RuntimeError("delayed metrics require a single non-PP joint graph")
    memory_profiler.step()
    base.begin_loss_step()
    trainer.on_step_begin()
    base.model_integration.begin_step(base.state.global_step + 1)
    synchronize()
    base.model_reshard(0, 1)
    base.configure_fsdp_gradient_sync(0, 1)
    base.begin_fsdp_runtime_diagnostics(0)
    trainer.early_count = None
    loss, values = trainer.forward_backward_step(iterator)
    count = trainer.early_count.read(base, check)
    trainer.early_count = None
    metrics = {key: Metric(val) for key, val in values.items()}
    with patch.object(base, "_loss_denominator", return_value=count):
        normalized, norm = base.prepare_optimizer_step(Metric(loss), metrics)
    base.step_optimizers_and_schedulers()
    base.state.global_step += 1
    result = {"loss": normalized.read(), "grad_norm": float(norm)}
    observed = {k: val.read() for k, val in metrics.items()}
    base._end_model_integration_step(dict(result))
    trainer.on_step_end(loss_dict=observed, **result)
    trainer.readback = {
        "step": base.state.global_step,
        "tokens": count,
        "cross_checked": check,
        "deferred_values": 1 + len(metrics),
    }
    return result
