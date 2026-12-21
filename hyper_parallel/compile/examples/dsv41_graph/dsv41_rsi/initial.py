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
"""Initialize all policies from the same post-partition eager weight shards."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
import torch.distributed as dist


def local_params(model: torch.nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield the detached local parts in the model's parameter order."""
    for name, value in model.named_parameters():
        yield name, (value.to_local() if hasattr(value, "to_local") else value).detach()


def bind_initialization(trainer: Any, request: dict, digest: Callable, emit: Callable) -> None:
    """Use eager FSDP shards as the canonical layout, before any optimizer step."""
    model = trainer.base.model
    rank = dist.get_rank()
    if dist.get_world_size() != 8 or trainer.base.num_micro_batches != 1:
        raise ValueError("expected eight ranks and one microbatch")
    trainer.experts = [m for m in model.modules() if "DeepseekV41MegaMoeExperts" in type(m).__name__]
    root = Path(os.environ["RSI_INITIAL"]) / f"tier{request['tier']}"
    root.mkdir(parents=True, exist_ok=True)
    shard = root / f"rank{rank}.pt"

    @torch.no_grad()
    def after_partition():
        tensors = dict(local_params(model))
        schema = {k: [list(v.shape), str(v.dtype)] for k, v in tensors.items()}
        Path(f"layout{rank}.json").write_text(json.dumps(schema, sort_keys=True))
        if request["policy"] == "eager" and not shard.exists():
            tmp = shard.with_suffix(".partial")
            with tmp.open("xb") as file:
                torch.save({k: v.cpu() for k, v in tensors.items()}, file)
            tmp.rename(shard)
        else:
            reference = torch.load(shard, map_location="cpu", weights_only=True, mmap=True)
            if reference.keys() != tensors.keys():
                raise ValueError(f"parameter names differ: {sorted(reference.keys() ^ tensors.keys())[:3]}")
            for name, value in tensors.items():
                original = reference[name]
                # Uneven FSDP tails are empty in eager, padded in the FX graph.
                if (
                    name.endswith((".attn_hc.scale", ".ffn_hc.scale", ".engram.k_weight", ".engram.q_weight"))
                    and value.dtype == original.dtype
                    and value.shape[0] == 1
                    and original.shape == (0, *value.shape[1:])
                ):
                    value.zero_()
                    tensors[name] = value.narrow(0, 0, 0)
                    continue
                # Only these non-trainable routing biases are replicated by the
                # joint graph but sharded across eager FSDP ranks.
                if (
                    name.endswith((".mlp.gate.bias", ".mlp.gate.bias_vl"))
                    and value.shape == (8,)
                    and original.shape == (1,)
                    and original.dtype == value.dtype
                ):
                    part = original.to(value.device)
                    dist.all_gather_into_tensor(value, part)
                    tensors[name] = value.narrow(0, rank, 1)
                    continue
                if value.shape != original.shape or value.dtype != original.dtype:
                    raise ValueError(f"layout mismatch {name}: {value.shape} vs {original.shape}")
                value.copy_(original)
        trainer.logical_shapes = {k: tuple(v.shape) for k, v in tensors.items()}
        initial = digest(tensors.items())
        emit(
            rank=rank,
            world=dist.get_world_size(),
            device=torch.npu.get_device_name(),
            initial=initial,
            experts=len(trainer.experts),
            engram=any("engram" in name for name in tensors),
        )
        del tensors

    if trainer.base.graph_compiler is None:
        after_partition()
    else:
        trainer.base.graph_compiler.add_post_compile_hook(after_partition)
