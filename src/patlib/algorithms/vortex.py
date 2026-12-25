"""vortex アルゴリズム（design.md §2.5、specification.md §7.2 Vortex trap）.

focus 位相に m·ψᵢ を加算する。ψᵢ はターゲットを通る z 軸まわりの素子方位角、
m はトポロジカルチャージ（既定 1、0 で focus と同一）。
軸上の素子（方位角不定）は atan2(0, 0) = 0 として有限値にする。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from patlib.algorithms.base import PATAlgorithm, PATState, TargetsLike, as_target_points
from patlib.algorithms.registry import register
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.physics.focus import focus_phases
from patlib.physics.gorkov import single_frequency


@register("vortex")
class VortexTrapAlgorithm(PATAlgorithm):
    """位相渦（方位角チャージ）トラップ."""

    def solve(
        self, array: TransducerArray, medium: Medium, targets: TargetsLike, **params: Any
    ) -> PATState:
        target = as_target_points(targets)[0]
        charge = int(params.get("charge", 1))

        positions = array.positions()
        azimuth = np.arctan2(positions[:, 1] - target[1], positions[:, 0] - target[0])
        phases = focus_phases(array, medium, tuple(target)) + charge * azimuth
        return PATState(
            phases=phases.tolist(),
            frequency=single_frequency(array),
            metadata={"algorithm": "vortex", "target": target.tolist(), "charge": charge},
        )
