"""Murata MA40S4S 特性データ（design.md §2）.

出典: docs/ma40s4s/ma40s4s_simulator.html（データシート読取り済み参照実装）
- 校正定数: データシート Table.3（120 dB SPL @ 30 cm, 40 kHz, 10 Vrms 正弦波連続駆動）
- 指向性: データシート Fig.3 をピクセル処理で読取り（1° 走査、Hampel + Gaussian 平滑、
  左右平均、5° 刻みで代表化）。±90° 内にサイドローブはなく単調減衰

このモジュールはデータのみを持つ。物理式は propagation 層にある。
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

import numpy as np

#: 基準 SPL [dB]（Table.3: 30 cm, 10 Vrms）
SPL_REF_DB: Final[float] = 120.0

#: 基準距離 [m]
R_REF_M: Final[float] = 0.30

#: 基準駆動電圧 [Vrms]（振幅スケール 1.0 に対応）
V_REF_RMS: Final[float] = 10.0

#: 公称周波数 [Hz]
NOMINAL_FREQUENCY_HZ: Final[float] = 40e3

#: 素子半径 [m]（外径 9.9 mm）
RADIUS_M: Final[float] = 4.95e-3

#: 指向性テーブルの角度刻み [deg]
ANGLE_STEP_DEG: Final[float] = 5.0

_DIRECTIVITY_TABLE: Final[tuple[tuple[float, float], ...]] = (
    (0.0, 0.00),
    (5.0, -0.20),
    (10.0, -0.40),
    (15.0, -1.07),
    (20.0, -1.45),
    (25.0, -2.14),
    (30.0, -2.91),
    (35.0, -3.62),
    (40.0, -4.34),
    (45.0, -5.27),
    (50.0, -6.44),
    (55.0, -8.65),
    (60.0, -10.59),
    (65.0, -11.57),
    (70.0, -11.75),
    (75.0, -12.58),
    (80.0, -14.19),
    (85.0, -16.49),
    (90.0, -18.53),
)


def _readonly(values: list[float]) -> np.ndarray:
    arr = np.array(values, dtype=np.float64)
    arr.setflags(write=False)
    return arr


#: 指向性テーブル: 角度 [deg]（0〜90、偶対称、|θ|>90° は 90° 値でクランプ）
DIRECTIVITY_ANGLES_DEG: Final[np.ndarray] = _readonly([a for a, _ in _DIRECTIVITY_TABLE])

#: 指向性テーブル: 減衰 [dB]
DIRECTIVITY_DB: Final[np.ndarray] = _readonly([d for _, d in _DIRECTIVITY_TABLE])

#: 出典メタデータ
SOURCE: Final = MappingProxyType(
    {
        "device": "Murata MA40S4S",
        "reference": "docs/ma40s4s/ma40s4s_simulator.html",
        "calibration": "datasheet Table.3 (120 dB SPL @ 30 cm, 40 kHz, 10 Vrms)",
        "directivity": "datasheet Fig.3, pixel-extracted, 5 deg step, left/right averaged",
    }
)
