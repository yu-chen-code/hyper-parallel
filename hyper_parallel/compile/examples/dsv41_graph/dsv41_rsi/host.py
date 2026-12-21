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
"""Optional A2 CPU affinity and one-element host input pipeline."""

from __future__ import annotations

import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterator


def topology(text: str, allowed: set[int]) -> list[list[int]]:
    """Split a shared NUMA CPU list evenly among its local devices."""
    nodes = {}
    for line in text.splitlines():
        fields = line.split()
        if not fields or fields[-1].casefold() == "affinity" or not re.fullmatch(r"NPU[0-7]", fields[0]):
            continue
        cpus = set()
        for token in fields[-1].split(","):
            ends = list(map(int, token.split("-")))
            if not 1 <= len(ends) <= 2 or not 0 <= ends[0] <= ends[-1] < 65536:
                raise ValueError("invalid CPU affinity")
            cpus.update(range(ends[0], ends[-1] + 1))
        nodes[int(fields[0][3:])] = sorted(cpus.intersection(allowed))
    if set(nodes) != set(range(8)):
        raise ValueError("expected A2 topology for eight visible NPUs")
    result = []
    for rank in range(8):
        group = sorted(i for i, cpus in nodes.items() if cpus == nodes[rank])
        result.append(nodes[rank][group.index(rank) :: len(group)])
    union = {cpu for row in result for cpu in row}
    if any(len(row) < 2 for row in result) or sum(map(len, result)) != len(union):
        raise ValueError("insufficient or overlapping CPU sets")
    return result


def affinity_plan() -> list[list[int]]:
    """Return optional per-rank CPU sets in physical device order."""
    if os.getenv("RSI_LOCALITY") != "1":
        return []
    if os.getenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7") != "0,1,2,3,4,5,6,7":
        raise ValueError("affinity requires identity physical device order")
    text = subprocess.check_output(["npu-smi", "info", "-t", "topo"], text=True, timeout=12)
    return topology(text, os.sched_getaffinity(0))


class OneAhead:
    """Run only the synchronous CPU loader in a worker with bounded lookahead.

    No device operations or collectives run in the worker. The last step does
    not fetch beyond the measured run. Each future carries any loader error.
    """

    def __init__(self, source: Iterator, count: int) -> None:
        self.source, self.left = source, count
        self.pending = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rsi-input")

    def __iter__(self) -> OneAhead:
        return self

    def __next__(self) -> Any:
        if not self.left:
            raise StopIteration
        try:
            item = next(self.source) if self.pending is None else self.pending.result()
            self.left -= 1
            if self.left:
                self.pending = self.worker.submit(next, self.source)
            else:
                self.close()
            return item
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Drain outstanding work and release step-local references."""
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.pending = None
        self.left = 0
