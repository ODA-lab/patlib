"""Focus 位相計算（design.md §1、specification.md §7.2 Focus）.

各素子から焦点までの伝播位相 k·r を打ち消す位相共役 φ_i = −k_i·r_i を与え、
焦点で全素子の寄与を同位相にする。指向性・吸収は振幅のみに効くため
位相計算には関与しない。
"""

from __future__ import annotations

import numpy as np

from patlib.models.array import TransducerArray
from patlib.models.medium import Medium

Vec3 = tuple[float, float, float]


def focus_phases(array: TransducerArray, medium: Medium, focal_point: Vec3) -> np.ndarray:
    """単一焦点の駆動位相 (N,) [rad] を返す（wrap しない）."""
    positions = array.positions()
    distances = np.linalg.norm(positions - np.asarray(focal_point, dtype=np.float64), axis=1)
    wavenumbers = 2.0 * np.pi * array.frequencies() / medium.sound_speed
    return -wavenumbers * distances
