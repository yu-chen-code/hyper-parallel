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
"""Paired post-sharding tensor checks. Never used during timing or profiling."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

from hyper_parallel.core.utils.clip_grad import _get_local_grad


def local(t: torch.Tensor) -> torch.Tensor:
    """Return the local shard or a plain tensor."""
    return t.to_local() if hasattr(t, "to_local") else t


@torch.no_grad()
def snapshot(trainer: Any, kind: str, step: int) -> str:
    """Hash the unpadded shards, recording missing gradients explicitly."""
    rank = int(os.environ["RANK"])
    path = Path(f"tensors{rank}.jsonl")
    table = {}
    for name, param in trainer.base.model.named_parameters():
        value = _get_local_grad(param) if kind == "grad" else local(param)
        shape = trainer.logical_shapes[name]
        if not all(shape):
            # The compiler represents an empty eager shard with one padded row.
            if value is not None and value.numel() and torch.count_nonzero(value).item():
                raise ValueError(f"nonzero padded shard: {name}")
            continue
        if value is None:
            table[name] = None
            continue
        if tuple(value.shape) != shape:
            if name.endswith((".mlp.gate.bias", ".mlp.gate.bias_vl")) and tuple(value.shape) == (8,) and shape == (1,):
                value = value.narrow(0, rank, 1)
            else:
                raise ValueError(f"unexpected {kind} shape: {name} {value.shape} vs {shape}")
        host = value.detach().contiguous().cpu()
        h = hashlib.sha256(host.reshape(-1).view(torch.uint8).numpy()).hexdigest()
        table[name] = [str(host.dtype), list(host.shape), h]
    if not any(table.values()):
        raise ValueError(f"no {kind} tensors to verify")
    line = json.dumps(dict(step=step, kind=kind, tensors=table), sort_keys=True)
    with path.open("a", encoding="utf8") as stream:
        print(line, file=stream)
    return hashlib.sha256(line.encode()).hexdigest()


def instrument(trainer: Any) -> None:
    """Capture gradients immediately before the trainer normalizes them."""
    prepare = trainer.base.prepare_optimizer_step

    def before_clip(*args, **kwargs):
        trainer.gradient_hash = snapshot(trainer, "grad", trainer.base.state.global_step + 1)
        return prepare(*args, **kwargs)

    trainer.base.prepare_optimizer_step = before_clip
