"""アレイモデル（design.md §4、specification.md §5.1 / §8）.

素子リストの保持・検証と正方格子ファクトリ。JAX 計算層へは
positions()/normals()/... の NumPy 配列アクセサ経由で受け渡す。
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from patlib.models.transducer import Transducer

Vec3 = tuple[float, float, float]

#: 既定ピッチ [m]（MA40S4S 外径 9.9 mm に基づく実装可能な近傍値、design.md §3）
DEFAULT_PITCH_M = 0.010


class TransducerArray(BaseModel):
    """素子の集合。空のアレイは許さない（design.md §6）."""

    model_config = ConfigDict(frozen=True)

    name: str
    transducers: list[Transducer] = Field(min_length=1)

    @classmethod
    def square_grid(
        cls,
        n: int,
        pitch: float = DEFAULT_PITCH_M,
        center: Vec3 = (0.0, 0.0, 0.0),
        normal: Vec3 = (0.0, 0.0, 1.0),
        name: str = "square_grid",
        **transducer_overrides: object,
    ) -> TransducerArray:
        """n×n 正方格子（原点対称、既定は +z 向き）を生成する."""
        if n < 1:
            raise ValueError(f"素子数 n は 1 以上が必要です: {n}")
        if pitch <= 0:
            raise ValueError(f"pitch（素子ピッチ）は正の値が必要です: {pitch}")
        offsets = (np.arange(n) - (n - 1) / 2.0) * pitch
        transducers = [
            Transducer(
                id=iy * n + ix,
                position=(center[0] + offsets[ix], center[1] + offsets[iy], center[2]),
                normal=normal,
                **transducer_overrides,
            )
            for iy in range(n)
            for ix in range(n)
        ]
        return cls(name=name, transducers=transducers)

    @classmethod
    def opposed_pair(
        cls,
        n: int,
        pitch: float = DEFAULT_PITCH_M,
        *,
        separation: float,
        center: Vec3 = (0.0, 0.0, 0.0),
        name: str = "opposed_pair",
        **transducer_overrides: object,
    ) -> TransducerArray:
        """対向アレイ: n×n 正方格子 2 枚を距離 separation で向かい合わせる.

        下段は z = center.z で +z 向き、上段は z = center.z + separation で
        −z 向き。素子 id は下段 0〜n²−1、上段 n²〜2n²−1 で一意。
        """
        if n < 1:
            raise ValueError(f"素子数 n は 1 以上が必要です: {n}")
        if pitch <= 0:
            raise ValueError(f"pitch（素子ピッチ）は正の値が必要です: {pitch}")
        if separation <= 0:
            raise ValueError(f"separation（アレイ間距離）は正の値が必要です: {separation}")
        offsets = (np.arange(n) - (n - 1) / 2.0) * pitch
        layers = (
            (0, center[2], (0.0, 0.0, 1.0)),
            (n * n, center[2] + separation, (0.0, 0.0, -1.0)),
        )
        transducers = [
            Transducer(
                id=id_offset + iy * n + ix,
                position=(center[0] + offsets[ix], center[1] + offsets[iy], z),
                normal=normal,
                **transducer_overrides,
            )
            for id_offset, z, normal in layers
            for iy in range(n)
            for ix in range(n)
        ]
        return cls(name=name, transducers=transducers)

    # ---- JAX 計算層への受け渡し用アクセサ（NumPy） ----

    def positions(self) -> np.ndarray:
        """素子位置 (N, 3) [m]."""
        return np.array([t.position for t in self.transducers], dtype=np.float64)

    def normals(self) -> np.ndarray:
        """素子法線 (N, 3)（単位ベクトル）."""
        return np.array([t.normal for t in self.transducers], dtype=np.float64)

    def phases(self) -> np.ndarray:
        """駆動位相 (N,) [rad]."""
        return np.array([t.phase for t in self.transducers], dtype=np.float64)

    def amplitudes(self) -> np.ndarray:
        """駆動振幅スケール (N,)."""
        return np.array([t.amplitude for t in self.transducers], dtype=np.float64)

    def enabled_mask(self) -> np.ndarray:
        """有効フラグ (N,)."""
        return np.array([t.enabled for t in self.transducers], dtype=bool)

    def radii(self) -> np.ndarray:
        """素子半径 (N,) [m]."""
        return np.array([t.radius for t in self.transducers], dtype=np.float64)

    def frequencies(self) -> np.ndarray:
        """素子周波数 (N,) [Hz]."""
        return np.array([t.frequency for t in self.transducers], dtype=np.float64)

    def with_drive(
        self, phases: np.ndarray, amplitudes: np.ndarray | None = None
    ) -> TransducerArray:
        """駆動位相（と任意で振幅）を差し替えた新しいアレイを返す."""
        if len(phases) != len(self.transducers):
            raise ValueError(
                f"位相数 {len(phases)} が素子数 {len(self.transducers)} と一致しません"
            )
        new_ts = []
        for i, t in enumerate(self.transducers):
            update: dict[str, object] = {"phase": float(phases[i])}
            if amplitudes is not None:
                update["amplitude"] = float(amplitudes[i])
            new_ts.append(t.model_copy(update=update))
        return self.model_copy(update={"transducers": new_ts})
