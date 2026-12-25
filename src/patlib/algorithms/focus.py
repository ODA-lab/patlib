"""focus アルゴリズム（design.md §2.5、specification.md §7.2）.

位相共役 φᵢ = −k·rᵢ。physics.focus を内部利用する。
ターゲット点列の先頭 1 点のみ使用（単一トラップ）。
"""

from __future__ import annotations

from typing import Any

from patlib.algorithms.base import PATAlgorithm, PATState, TargetsLike, as_target_points
from patlib.algorithms.registry import register
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.physics.focus import focus_phases
from patlib.physics.gorkov import single_frequency


@register("focus")
class FocusAlgorithm(PATAlgorithm):
    """単一焦点の位相共役."""

    def solve(
        self, array: TransducerArray, medium: Medium, targets: TargetsLike, **params: Any
    ) -> PATState:
        target = tuple(as_target_points(targets)[0])
        phases = focus_phases(array, medium, target)
        return PATState(
            phases=phases.tolist(),
            frequency=single_frequency(array),
            metadata={"algorithm": "focus", "target": list(target)},
        )
