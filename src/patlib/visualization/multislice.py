"""複数スライス並置のための断面切り出し（subvolume-analysis design §2.4）.

軸平行の等間隔断面を N 枚、3D ボリューム結果（全体または領域）から切り出す純関数群。
描画（3D 積層・2D ギャラリー）は pyvista_view 側で行い、ここは配列と座標だけを扱う。
位置は格子点への最近傍で丸める（補間なし。位置は実際に使った格子座標を返す）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from patlib.core.grid import Grid

#: 並置できる断面の枚数上限（cross-cutting.md）
MAX_SLICES = 64

AXES = ("x", "y", "z")
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class SliceImage:
    """1 枚の軸平行断面."""

    axis: str  # 法線軸 "x" / "y" / "z"
    position: float  # 法線軸上の位置 [m]（格子点に丸めた値）
    index: int  # 法線軸上の格子インデックス
    image: np.ndarray  # 2D 配列 (rows, cols)
    row_axis: str  # 行方向の軸名
    col_axis: str  # 列方向の軸名
    extent: tuple[float, float, float, float]  # (col_min, col_max, row_min, row_max) [m]


def _validate(axis: str, count: int) -> int:
    if axis not in AXES:
        raise ValueError(f"未知の軸です: {axis!r}（x / y / z）")
    if count < 1 or count > MAX_SLICES:
        raise ValueError(f"断面の枚数は 1〜{MAX_SLICES} が必要です: {count}")
    return _AXIS_INDEX[axis]


def slice_positions(
    grid: Grid, axis: str, count: int, span: tuple[float, float] | None = None
) -> np.ndarray:
    """法線軸上の等間隔な断面位置 [m]（count=1 は範囲中央）."""
    k = _validate(axis, count)
    lo, hi = grid.bounds[k] if span is None else span
    if not hi > lo:
        raise ValueError(f"{axis} 軸の範囲が退化しています: {lo}, {hi}")
    if count == 1:
        return np.array([(lo + hi) / 2.0])
    return np.linspace(lo, hi, count)


def extract_slices(
    field: np.ndarray,
    grid: Grid,
    axis: str,
    count: int,
    span: tuple[float, float] | None = None,
) -> list[SliceImage]:
    """スカラー場 (Nz, Ny, Nx) から軸平行断面を count 枚切り出す."""
    k = _validate(axis, count)
    axes_m = grid.axes("double")
    positions = slice_positions(grid, axis, count, span)
    # field の軸順は (z, y, x)。法線軸 k の field 上の軸番号は 2 - k
    field_axis = 2 - k
    others = [a for a in AXES if a != axis]  # 残り 2 軸（field 上では (row, col) の順に並ぶ）
    row_axis, col_axis = others[1], others[0]  # field の先行軸が行（例: z 断面 → 行 y、列 x）
    row_coords = axes_m[_AXIS_INDEX[row_axis]]
    col_coords = axes_m[_AXIS_INDEX[col_axis]]
    extent = (
        float(col_coords[0]),
        float(col_coords[-1]),
        float(row_coords[0]),
        float(row_coords[-1]),
    )
    slices: list[SliceImage] = []
    for pos in positions:
        index = int(np.argmin(np.abs(axes_m[k] - pos)))
        image = np.take(field, index, axis=field_axis)
        slices.append(
            SliceImage(
                axis=axis,
                position=float(axes_m[k][index]),
                index=index,
                image=np.asarray(image),
                row_axis=row_axis,
                col_axis=col_axis,
                extent=extent,
            )
        )
    return slices


def gallery_shape(count: int) -> tuple[int, int]:
    """2D ギャラリーの格子配置 (rows, cols)（横長優先）."""
    cols = int(np.ceil(np.sqrt(count)))
    rows = int(np.ceil(count / cols))
    return rows, cols
