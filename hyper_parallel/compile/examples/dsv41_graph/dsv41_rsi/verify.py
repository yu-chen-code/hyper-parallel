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
"""Replay independent receipts from a paired eager and graph step directory."""

from __future__ import annotations

from .evidence import compare, gates, phase_identity, require
from .feedback import profile_feedback


def verify(paths: dict, policy: str, tier: int) -> dict:
    """Check all requested phases and require four valid pairs for full acceptance."""
    results, errors = {}, {}
    residual = {}
    version = None
    for phase, (a, b) in paths.items():
        try:
            pair = compare(a, b, policy, tier, phase)
            current = phase_identity(b)
            require(version is None or version == current, "source, topology or initialization differs between phases")
            version = current
            if phase == "profile":
                residual = profile_feedback(b)
            results[phase] = pair
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            errors[phase] = str(exc)
    issues = gates(results)
    return dict(
        policy=policy,
        tier=tier,
        results=results,
        failures=errors,
        issues=issues,
        passed=not issues and not errors,
        source=version[0] if version else None,
        profile_residual=residual,
    )
