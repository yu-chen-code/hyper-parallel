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
"""Plan independent Newton–Schulz updates across repeated eight-way exchanges.

The first step records the real partition order. The plan for later steps is
derived solely from replicated metadata, never from rank-local timings.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Iterable, Iterator


def jobs(shapes: Iterable, ranks: list) -> Iterator[tuple]:
    """Preserve each original shape batch exactly, including its member order."""
    groups = defaultdict(list)
    for index, pair in enumerate(zip(shapes, ranks, strict=True)):
        groups[pair].append(index)
    for (shape, _), indices in groups.items():
        a, b = sorted(shape)
        # X @ X.T, A @ A, B @ X for each iteration. Five is a common factor.
        yield a * a * (2 * b + a) * len(indices), shape, indices


def plan(records: list, world: int) -> tuple[list, list, list]:
    """Longest processing time first, keeping same-shape jobs on distinct ranks."""
    loads = [0] * world
    previous = [0] * world
    used = defaultdict(set)
    owners, tasks = [], []
    for batch, (shapes, ranks) in enumerate(records):
        if not ranks or any(rank not in range(world) for rank in ranks):
            raise ValueError("invalid Muon placement")
        owners.append([-1] * len(shapes))
        for cost, shape, slots in jobs(shapes, ranks):
            previous[ranks[slots[0]]] += cost
            tasks.append((cost, batch, shape, slots))
    for cost, batch, shape, indices in sorted(tasks, key=lambda task: -task[0]):
        unavailable = used[batch, shape]
        selected = min((r for r in range(world) if r not in unavailable), key=loads.__getitem__)
        unavailable.add(selected)
        loads[selected] += cost
        for slot in indices:
            owners[batch][slot] = selected
    if any(-1 in batch for batch in owners) or sum(loads) != sum(previous):
        raise RuntimeError("incomplete cross-batch placement")
    if max(loads) > max(previous):
        owners = [list(ranks) for _, ranks in records]
        loads = previous.copy()
    return owners, previous, loads


class Placement:
    """Record one layout and reuse it only if all shapes and ranks match."""

    def __init__(self, world: int) -> None:
        self.world = world
        self.records = []
        self.targets = None
        self.cursor = 0
        self.report = {}

    def place(self, params: list, coords: dict, core_shape: Callable) -> dict:
        """Look up the owner of each matrix in an unchanged layout."""
        record = (tuple(core_shape(tuple(p.shape)) for p in params), tuple(coords[p][0] for p in params))
        i = self.cursor
        self.cursor += 1
        if self.targets is None:
            self.records.append(record)
            return coords
        if i >= len(self.records) or record != self.records[i]:
            raise ValueError("Muon shard schedule changed during replay")
        return {p: (r,) for p, r in zip(params, self.targets[i], strict=True)}

    def finish(self) -> None:
        """Finalize a complete sweep before reusing its placement."""
        if not self.records or self.cursor != len(self.records):
            raise ValueError("incomplete Muon step")
        if self.targets is None:
            self.targets, before, after = plan(self.records, self.world)
            self.report = dict(
                batches=self.cursor, predicted_peak_before=max(before), predicted_peak_after=max(after), replay=False
            )
        else:
            self.report["replay"] = True
        self.cursor = 0
