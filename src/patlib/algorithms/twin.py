"""twin アルゴリズム（design.md §2.5、specification.md §7.2 Twin trap）.

focus 位相に対し、ターゲットを通る分割面の片側の素子へ π を加算する。
分割面は既定で y-z 面（法線 +x）。パラメータ angle [rad] で z 軸まわりに回転する。
分割面上（符号 0）の素子は正側へ決定的に割り当てる（実行毎に不変）。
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


@register("twin")
class TwinTrapAlgorithm(PATAlgorithm):
    """分割 π 加算による双子トラップ."""

    def solve(
        self, array: TransducerArray, medium: Medium, targets: TargetsLike, **params: Any
    ) -> PATState:
        target = as_target_points(targets)[0]
        angle = float(params.get("angle", 0.0))
        normal = np.array([np.cos(angle), np.sin(angle), 0.0])

        phases = focus_phases(array, medium, tuple(target))
        side = (array.positions() - target) @ normal
        phases = phases + np.where(side >= 0.0, np.pi, 0.0)  # 面上（0）は正側に決定的割当
        return PATState(
            phases=phases.tolist(),
            frequency=single_frequency(array),
            metadata={"algorithm": "twin", "target": target.tolist(), "angle": angle},
        )
