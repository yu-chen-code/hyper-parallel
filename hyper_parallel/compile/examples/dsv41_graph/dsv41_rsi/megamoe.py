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
"""Use the graph kernel's probability placement for both paths."""

from __future__ import annotations

from typing import Any

from hyper_parallel.models.deepseek_v41.adapter.distributed.megamoe import (
    DeepseekV41MegaMoeExperts,
)
from hyper_parallel.models.replacement import module_replacement


@module_replacement
class AlignedDeepseekV41MegaMoeExperts(DeepseekV41MegaMoeExperts):
    """Keep eager autograd, but apply router probabilities before FC2 in BF16."""

    def configure(self, ep_group: Any, top_k: int) -> None:
        """Use matching BF16 router probability placement in eager and graph mode."""
        if self._graph_compiler:
            return super().configure(ep_group, top_k)
        # The custom executor is optional on hosts without Ascend extensions.
        from hyper_multicore import (
            MegaMoeExperts,
            MegaMoeNumericsOptions,
            SwiGLUParameters,
        )
        from hyper_multicore.experimental import MegaMoeTuningOptions

        if self._executor is not None or self.dispatch_mode != "push":
            raise ValueError("requires a fresh BF16 push executor")
        self._executor = MegaMoeExperts(
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_experts=self.global_experts,
            top_k=top_k,
            ep_group=ep_group,
            activation=SwiGLUParameters(clamp_limit=self.swiglu_limit),
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
            tuning_options=MegaMoeTuningOptions(
                dispatch_mode="push",
                initial_capacity_factor=self.initial_capacity_factor,
                capacity_growth_factor=self.capacity_growth_factor,
            ),
        )
