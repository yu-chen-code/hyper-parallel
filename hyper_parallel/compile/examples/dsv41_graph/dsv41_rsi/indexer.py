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
"""Dynamic graph boundaries for HP's chunked native DSA selection and KL.

The Python loops still run the original kernels with the live tensor lengths.
Only discrete selections and the KL function's existing no-grad calculation
are opaque. Gradients follow the original HP autograd function.
"""

from importlib import import_module
from typing import Optional

import torch
from torch import Tensor


def _selection(indexer, number):
    select = indexer._select_indices
    source = indexer.is_candidate_source
    size = indexer.candidate_block_size
    count = indexer.candidate_topk_blocks
    topk = indexer.index_topk

    @torch.library.custom_op(f"hp_rsi::select_{number}", mutates_args=())
    def choose(
        query: Tensor,
        key: Tensor,
        weights: Tensor,
        candidates: Optional[Tensor],
        minimum: Optional[Tensor],
        upper: Optional[Tensor],
    ) -> tuple[Tensor, Tensor]:
        selected, blocks = select(query, key, weights, candidates, 0, None, minimum, None, upper)
        if blocks is None:
            blocks = query.new_empty((0,), dtype=torch.int32)
        return selected, blocks

    @choose.register_fake
    def fake(query, key, weights, candidates, minimum, upper):
        width = key.shape[1] if candidates is None else candidates.shape[-1] * size
        chosen = query.new_empty((*query.shape[:2], min(width, topk)), dtype=torch.int32)
        shape = (*query.shape[:2], min((width + size - 1) // size, count)) if source else (0,)
        return chosen, query.new_empty(shape, dtype=torch.int32)

    def run(query, key, weights, candidates, offset, reduce_sum, minimum, segments, upper):
        if offset or reduce_sum is not None or segments is not None:
            raise ValueError("symbolic indexer expects TP1 CP1 and tensor packing metadata")
        selected, blocks = choose(query.detach(), key.detach(), weights.detach(), candidates, minimum, upper)
        return selected, blocks if source else None

    indexer._select_indices = run


def install_indexer(model: torch.nn.Module) -> None:
    """Install once in a dedicated torchrun process, only for the symbolic graph."""
    module = import_module("hyper_parallel.components.ops.impl.dsa.indexer_kl")
    original = module._SharedCompressedIndexerKLLoss

    class Saved:
        def save_for_backward(self, *tensors):
            self.tensors = tensors

    @torch.library.custom_op("hp_rsi::kl_and_grads", mutates_args=())
    def calculate(
        query: Tensor,
        key: Tensor,
        weight: Tensor,
        teacher: Tensor,
        bank: Tensor,
        ids: Tensor,
        sinks: Tensor,
        scale: float,
        coefficient: float,
        chunk: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        saved = Saved()
        loss = original.forward(saved, query, key, weight, teacher, bank, ids, sinks, scale, coefficient, chunk, None)
        return loss, *saved.tensors

    @calculate.register_fake
    def fake(query, key, weight, teacher, bank, ids, sinks, scale, coefficient, chunk):
        return (
            query.new_empty((), dtype=torch.float32),
            *(torch.empty_like(arg, dtype=torch.float32) for arg in (query, key, weight)),
        )

    class ChunkedKL(original):
        @staticmethod
        def forward(ctx, query, key, weight, teacher, bank, ids, sinks, scale, coefficient, chunk, reduce_sum):
            if reduce_sum is not None or not isinstance(bank, Tensor):
                raise ValueError("symbolic KL requires TP1 and unquantized compressed keys")
            loss, dq, dk, dw = calculate(
                query.detach(), key.detach(), weight.detach(), teacher, bank, ids, sinks, scale, coefficient, chunk
            )
            ctx.save_for_backward(dq, dk, dw)
            return loss

    module._SharedCompressedIndexerKLLoss = ChunkedKL
    for index, layer in enumerate(model.modules()):
        if hasattr(layer, "_select_indices") and hasattr(layer, "index_topk"):
            _selection(layer, index)
