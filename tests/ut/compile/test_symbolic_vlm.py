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
"""CPU replay checks for V4.1 image geometry, index selection and sparse KL."""

import unittest
from types import SimpleNamespace

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils import _pytree

from hyper_parallel.components.modules.attention.compressed_sparse_attention2.indexer import CSA2Indexer
from hyper_parallel.components.ops.impl.dsa.indexer_kl import native_dsa_indexer_kl
from hyper_parallel.models.deepseek_v41.adapter.data.image_layout import DynamicImageLayout, ImageLayout


class TestSymbolicVlm(unittest.TestCase):
    """Trace once and replay changed lengths against native eager tensor operations."""

    def test_dynamic_height(self) -> None:
        """The changing height is inferred from live patches, never stored in pytree context."""
        spec = None
        for height in (39, 42, 39):
            pixels = torch.empty(height * 39, 3, 2, 2)
            layout = ImageLayout(((height, 39, height // 3, 13),), torch.arange(height // 3 * 14 + 2))
            dynamic = DynamicImageLayout.from_image(layout, pixels, 39)
            leaves, current = _pytree.tree_flatten(dynamic)
            self.assertEqual(len(leaves), 1)
            if spec is None:
                spec = current
            self.assertEqual(current, spec)
            resolved = _pytree.tree_unflatten(leaves, spec).resolve(pixels)
            self.assertEqual(resolved.grids, layout.grids)
            self.assertIs(resolved.positions, layout.positions)
            with self.assertRaisesRegex(ValueError, "width"):
                DynamicImageLayout.from_image(layout, pixels, 42)
            with self.assertRaisesRegex(ValueError, "span"):
                DynamicImageLayout.from_image(ImageLayout(layout.grids, layout.positions[1:]), pixels, 39)

    @staticmethod
    def _inputs(length):
        return torch.randn(1, length, 2, 4), torch.randn(1, length // 2, 4), torch.randn(1, length, 2)

    def test_index_replay(self) -> None:
        """Include multiple chunks, a partial chunk and both sides of the top-k bound."""
        policy = SimpleNamespace(
            is_candidate_source=True,
            uses_candidates=False,
            compress_ratio=2,
            index_topk=5,
            candidate_topk_blocks=2,
            candidate_block_size=2,
            query_chunk_size=3,
        )

        def select(query, key, weight):
            return CSA2Indexer._select_indices(policy, query, key, weight, None, 0, None, None, None)

        traced = make_fx(select, tracing_mode="symbolic")(*self._inputs(12))
        self.assertIn("csa2_select_indices", traced.code)
        for size in (12, 6, 16, 12):
            inputs = self._inputs(size)
            torch.testing.assert_close(traced(*inputs), select(*inputs), rtol=0, atol=0)

    def test_sparse_kl_replay(self) -> None:
        """Match the original loss and all three student gradients after a sequence change."""

        def run(query, key, weight, ids):
            loss = native_dsa_indexer_kl(
                query,
                key,
                weight,
                query.detach().transpose(1, 2),
                key.detach(),
                ids,
                query.new_zeros(2),
                attention_scale=0.5,
                loss_coeff=0.01,
                query_chunk_size=4,
            )
            return loss, *torch.autograd.grad(loss, (query, key, weight))

        def inputs(size):
            values = [value.requires_grad_() for value in self._inputs(size)]
            return (*values, torch.randint(-1, size // 2, (1, size, 3), dtype=torch.int32))

        traced = make_fx(run, tracing_mode="symbolic")(*inputs(12))
        self.assertIn("csa2_indexer_kl_grads", traced.code)
        for size in (12, 6, 14):
            batch = inputs(size)
            torch.testing.assert_close(traced(*batch), run(*batch), rtol=0, atol=0)
