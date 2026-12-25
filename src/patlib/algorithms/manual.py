"""manual アルゴリズム（design.md §2.5）.

与えられた位相列をそのまま返す（検証・実測再現用）。長さは素子数と一致すること。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from patlib.algorithms.base import PATAlgorithm, PATState, TargetsLike
from patlib.algorithms.registry import register
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.physics.gorkov import single_frequency


@register("manual")
class ManualAlgorithm(PATAlgorithm):
    """位相列の恒等再現."""

    def solve(
        self, array: TransducerArray, medium: Medium, targets: TargetsLike, **params: Any
    ) -> PATState:
        if "phases" not in params:
            raise ValueError("manual アルゴリズムにはパラメータ phases（位相列）が必要です")
        phases = np.asarray(params["phases"], dtype=np.float64)
        n = len(array.transducers)
        if phases.shape != (n,):
            raise ValueError(f"位相列の長さ {phases.shape} が素子数 {n} と一致しません")
        return PATState(
            phases=phases.tolist(),
            frequency=single_frequency(array),
            metadata={"algorithm": "manual"},
        )
