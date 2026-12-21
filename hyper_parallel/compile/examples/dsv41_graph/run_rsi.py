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
"""Run a fresh paired VLM experiment or verify existing measurements offline."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

from dsv41_rsi.recipe import PHASES, POLICIES, TIERS
from dsv41_rsi.verify import verify

EXAMPLE = Path(__file__).resolve().parent
REPOSITORY = EXAMPLE.parents[3]
ORDER = ("check", "dynamic", "bench", "profile")


def _environment(output: Path, assets: Path, affinity: bool) -> dict[str, str]:
    spec = find_spec("hyper_parallel")
    expected = REPOSITORY / "hyper_parallel" / "__init__.py"
    if spec is None or not spec.origin or not expected.samefile(spec.origin):
        raise RuntimeError("Install HyperParallel from this checkout with python -m pip install -e .")
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", "engram-b4096.json"):
        if not (assets / filename).is_file():
            raise FileNotFoundError(assets / filename)
    env = os.environ.copy()
    env.update(
        HP_ROOT=str(REPOSITORY),
        RSI_ASSETS=str(assets),
        RSI_INITIAL=str(output / "initial"),
        RSI_LOCALITY=str(int(affinity)),
        PYTHONHASHSEED="0",
        TOKENIZERS_PARALLELISM="false",
        HCCL_DETERMINISTIC="true",
        CLOSE_MATMUL_K_SHIFT="1",
        PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
        PYTHONPATH=os.pathsep.join(filter(None, (str(EXAMPLE), env.get("PYTHONPATH")))),
    )
    return env


def _run(path: Path, policy: str, tier: int, phase: str, env: dict[str, str]) -> None:
    path.mkdir(parents=True, exist_ok=False)
    commands = [
        ["dsv41_rsi.recipe", policy, str(tier), phase],
        ["torch.distributed.run", "--standalone", "--nproc_per_node=8", "--module", "dsv41_rsi.worker"],
    ]
    with (path / "log").open("xb") as log:
        for command in commands:
            result = subprocess.run(
                [sys.executable, "-m", *command], env=env, cwd=path, stdout=log, stderr=subprocess.STDOUT, check=False
            )
            if result.returncode:
                (path / "rc").write_text(str(result.returncode), encoding="utf-8")
                raise RuntimeError(f"Failed {policy}/{phase}, see {path / 'log'}")
        (path / "rc").write_text("0", encoding="utf-8")
        if phase == "profile":
            attribution = subprocess.run(
                [sys.executable, "-m", "dsv41_rsi.diagnose", "--run", "."],
                env=env,
                cwd=path,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if attribution.returncode:
                print(f"Optional kernel attribution unavailable for {policy}. Retaining step tables.", file=sys.stderr)


def main() -> int:
    """Run eager first in every phase. Only a full four-phase run can pass all gates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New run directory, or existing root with --verify-only")
    parser.add_argument("--assets", type=Path, help="Prepared model configuration, tokenizer and Engram metadata")
    parser.add_argument("--policy", choices=sorted(set(POLICIES) - {"eager"}), default="late_read")
    parser.add_argument("--tier", type=int, choices=range(len(TIERS)), default=0)
    parser.add_argument("--phase", choices=("all", *ORDER), default="all")
    parser.add_argument("--affinity", action="store_true", help="Pin each worker to its local Ascend CPU set")
    parser.add_argument("--verify-only", action="store_true", help="Read local receipts without launching workers")
    args = parser.parse_args()
    root = args.output.resolve()
    if not args.verify_only:
        if not args.assets:
            parser.error("--assets is required to run training")
        env = _environment(root, args.assets.resolve(), args.affinity)
        root.mkdir(parents=True, exist_ok=False)
    phases = ORDER if args.phase == "all" else (args.phase,)
    paths = {}
    for phase in phases:
        pair = (root / "eager" / phase, root / args.policy / phase)
        if not args.verify_only:
            for path, name in zip(pair, ("eager", args.policy), strict=True):
                _run(path, name, args.tier, phase, env)
        paths[phase] = pair
        receipt = verify(paths, args.policy, args.tier)
        if not args.verify_only:
            (root / "result.json").write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
            if receipt["failures"] or any(not item.get("exact", True) for item in receipt["results"].values()):
                break
    print(json.dumps(receipt, indent=2, allow_nan=False))
    if args.phase != "all":
        # Missing phases are intentional in a diagnostic invocation.
        failed = [issue for issue in receipt["issues"] if not issue.startswith("missing ")]
        return 0 if not failed and not receipt["failures"] and args.phase in receipt["results"] else 2
    return 0 if receipt["passed"] and set(paths) == set(PHASES) else 2


if __name__ == "__main__":
    raise SystemExit(main())
