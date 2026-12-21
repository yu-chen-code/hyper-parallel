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
"""Single-image, fixed-width, variable-height symbolic input adapter."""

from __future__ import annotations

from typing import Any, Iterator

from hyper_parallel.models.deepseek_v41.adapter.data.image_layout import ImageLayout
from hyper_parallel.models.deepseek_v41.adapter.data.image_processor import TEXT


def varied_batch(source: Iterator, step: int) -> Iterator[dict]:
    """Select real 39x39/42x39 ViT inputs and vary the actual decoder length."""
    # Separate changes in text and image geometry, then return to both shapes.
    tall, half = [(False, False), (True, False), (False, True), (True, True), (False, False), (True, True)][step]
    for _ in range(24):
        batch = next(source)
        if batch["image_vit_grid_hw"].tolist() == [[42 if tall else 39, 39]]:
            break
    else:
        raise ValueError("requested image shape unavailable in the input stream")
    if half:
        batch = dict(batch)
        length = batch["input_ids"].shape[1] // 2
        # Keep the image and a prefix of the caption as one causal document.
        for name in ("input_ids", "labels", "token_types", "loss_mask", "position_ids"):
            if name in batch:
                batch[name] = batch[name][:, :length].contiguous()
        if batch["cu_seq_lens"].ndim != 1 or batch["cu_seq_lens"][1].item() < length:
            raise ValueError("expected a single full caption before truncation")
        batch["cu_seq_lens"] = batch["cu_seq_lens"].new_tensor([0, length])
        batch["labels"] = batch["labels"].clone()
        batch["labels"][..., -1] = -100
        if "loss_mask" in batch:
            batch["loss_mask"] = batch["loss_mask"].clone()
            batch["loss_mask"][..., -1] = 0
        if (batch["token_types"][..., -1] != TEXT).any():
            raise ValueError("would truncate a visual block")
    return iter([batch])


def install(compiler: Any) -> None:
    """Move one changing grid dimension from pytree context into SymInt math."""

    original_forward = compiler.forward_backward
    original_train = compiler.train_fn
    compiler.dynamic_arg_dims = None
    # The released aligner accepts concrete integer grids only. Build the
    # channel-major 3x3 blocks as tensor views and use its premerged API.
    aligner = compiler.model.model.aligner
    project = aligner.forward
    if aligner.downsample_ratio != 3:
        raise ValueError("the grid adapter requires spatial merge ratio 3")

    def merge(hidden_states, grid_height, grid_width):
        blocks = hidden_states.reshape(grid_height // 3, 3, grid_width // 3, 3, -1)
        merged = blocks.permute(0, 2, 4, 1, 3).reshape(-1, aligner.w1.in_features)
        return project(merged, input_is_merged=True)

    aligner.forward = merge

    def forward(*, model_inputs, **others):
        fields = dict(model_inputs)
        layout = fields.pop("image_layout")
        if len(layout.grids) != 1:
            raise ValueError("symbolic adapter requires exactly one image")
        h, w, rows, cols = layout.grids[0]
        if (w, cols, rows * 3, h * w) != (39, 13, h, fields["pixel_values"].shape[0]):
            raise ValueError("expected a multiple of three rows and 39 ViT columns")
        if layout.positions.numel() != rows * (cols + 1) + 2:
            raise ValueError("inconsistent projected image span")
        fields["image_positions"] = layout.positions
        return original_forward(model_inputs=fields, **others)

    def train(model, model_inputs, labels, current_token_counts):
        fields = dict(model_inputs)
        height = fields["pixel_values"].shape[0] // 39
        grid = (height, 39, height // 3, 13)
        fields["image_layout"] = ImageLayout((grid,), fields.pop("image_positions"))
        return original_train(model, fields, labels, current_token_counts)

    compiler.forward_backward = forward
    compiler.train_fn = train
