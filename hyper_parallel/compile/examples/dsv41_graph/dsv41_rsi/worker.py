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
"""Set CPU placement before importing the training backend."""

from __future__ import annotations

import json
import os
from pathlib import Path


def main() -> None:
    """Run this entry point for one isolated experiment."""
    plan = json.loads(Path("contract.json").read_text())["affinity"]
    if plan:
        cpus = set(plan[int(os.environ["LOCAL_RANK"])])
        if not cpus or not cpus <= os.sched_getaffinity(0):
            raise ValueError("invalid worker affinity")
        os.sched_setaffinity(0, cpus)
    # Set affinity before the NPU runtime initializes its worker threads.
    from .train import main as train

    train()


if __name__ == "__main__":
    main()
