"""PATAlgorithm 共通インターフェース（design.md §2.5、specification.md §7.1）.

アルゴリズムは伝播モデル・表示を知らない。入力は
(アレイ, 媒質, ターゲット点列, パラメータ)、出力は PATState のみ。
ターゲットは (K, 3) の点列で受け、単一トラップのアルゴリズムは先頭 1 点を使う
（Phase 2 の GS-PAT / Diff-PAT が同じ I/F に載る）。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from patlib.models.array import TransducerArray
from patlib.models.medium import Medium

#: ターゲット点列の型: (K, 3) [m] に変換可能な配列様
TargetsLike = Any


class PATState(BaseModel):
    """アルゴリズム出力の共通形式（specification.md §7.1）."""

    model_config = ConfigDict(frozen=True)

    phases: list[float] = Field(description="素子駆動位相 [rad]（素子順）")
    amplitudes: list[float] | None = Field(default=None, description="素子振幅スケール（省略可）")
    frequency: float = Field(gt=0, description="駆動周波数 [Hz]")
    objective_values: list[float] = Field(default_factory=list)
    convergence_history: list[float] = Field(default_factory=list)
    runtime: float = Field(default=0.0, ge=0, description="solve 所要時間 [s]")
    metadata: dict[str, Any] = Field(default_factory=dict)

    def phases_array(self) -> np.ndarray:
        """位相を NumPy 配列 (N,) で返す."""
        return np.asarray(self.phases, dtype=np.float64)

    def amplitudes_array(self) -> np.ndarray | None:
        """振幅を NumPy 配列 (N,) で返す（未指定なら None）."""
        if self.amplitudes is None:
            return None
        return np.asarray(self.amplitudes, dtype=np.float64)


def as_target_points(targets: TargetsLike) -> np.ndarray:
    """ターゲットを (K, 3) [m] の NumPy 配列に正規化する."""
    pts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 1:
        raise ValueError(f"ターゲットは (K, 3) の点列が必要です: shape={pts.shape}")
    return pts


class PATAlgorithm(ABC):
    """PAT アルゴリズムの抽象基底。solve をオーバーライドし、呼び出しは run を使う."""

    #: レジストリ登録名（register デコレータが設定する）
    name: ClassVar[str] = ""

    def initialize(  # noqa: B027 -- 任意フックのため抽象化しない
        self, array: TransducerArray, medium: Medium, targets: TargetsLike, **params: Any
    ) -> None:
        """任意の前処理フック（既定は何もしない）."""

    @abstractmethod
    def solve(
        self, array: TransducerArray, medium: Medium, targets: TargetsLike, **params: Any
    ) -> PATState:
        """駆動値を解き PATState を返す（runtime は run が記録する）."""

    def diagnostics(self) -> dict[str, Any]:
        """直近 solve の診断情報（既定は空）."""
        return {}

    def run(
        self, array: TransducerArray, medium: Medium, targets: TargetsLike, **params: Any
    ) -> PATState:
        """initialize → solve を実行し、runtime を記録した PATState を返す."""
        self.initialize(array, medium, targets, **params)
        start = time.perf_counter()
        state = self.solve(array, medium, targets, **params)
        return state.model_copy(update={"runtime": time.perf_counter() - start})
