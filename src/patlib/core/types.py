"""共通型定義と数値精度設定（design.md §4）.

内部単位はすべて SI。精度は complex64 を既定とし、テスト・検証時に
complex128 へ切り替えられる（specification.md §14）。
"""

from __future__ import annotations

from typing import Literal

import numpy as np

Precision = Literal["single", "double"]

DEFAULT_PRECISION: Precision = "single"

_COMPLEX_DTYPES: dict[str, type] = {"single": np.complex64, "double": np.complex128}
_FLOAT_DTYPES: dict[str, type] = {"single": np.float32, "double": np.float64}

# 座標・ベクトルは長さ 3 の float 列として扱う
Vector3 = tuple[float, float, float]


def complex_dtype(precision: Precision = DEFAULT_PRECISION) -> type:
    """精度名に対応する複素 dtype を返す."""
    return _COMPLEX_DTYPES[precision]


def float_dtype(precision: Precision = DEFAULT_PRECISION) -> type:
    """精度名に対応する実数 dtype を返す."""
    return _FLOAT_DTYPES[precision]
