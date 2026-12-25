"""伝播モデルの共通境界（design.md §3）.

「(アレイ, 媒質, 観測点群) → 複素音圧」の境界は Phase 1 以降のモデル追加
（ピストン指向性・実測伝達関数）でも変更しない。
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from patlib.core.types import Precision
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium


class PropagationModel(Protocol):
    """伝播モデルの共通インターフェース."""

    def compute_pressure(
        self,
        array: TransducerArray,
        medium: Medium,
        points: np.ndarray,
        precision: Precision = "single",
    ) -> np.ndarray:
        """観測点群 (..., 3) [m] における複素音圧 (...) [Pa] を返す."""
        ...
