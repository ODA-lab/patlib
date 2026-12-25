"""断面ブラシ（塗り）の状態モデル（optimization-loop design §2.2）.

塗りは全体 Grid のボクセル単位で保持する（bool 配列 (Nz, Ny, Nx)）。
断面上でのブラシ操作は「軸平行断面の格子インデックス」に丸めて塗るため、
断面の再計算や表示更新と独立に保持でき、任意の断面へ再投影できる。
描画・物理計算はここに書かない。
"""

from __future__ import annotations

import numpy as np

from patlib.core.grid import Grid

AXES = ("x", "y", "z")
_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}

#: ブラシ既定半径 [m]（cross-cutting.md）
DEFAULT_BRUSH_RADIUS_M = 2e-3


def plane_axis(normal) -> str | None:
    """法線が軸平行なら軸名、そうでなければ None（任意法線面では塗れない）."""
    n = np.asarray(normal, dtype=float)
    norm = np.linalg.norm(n)
    if norm < 1e-12:
        return None
    n = np.abs(n / norm)
    k = int(np.argmax(n))
    return AXES[k] if n[k] > 1.0 - 1e-6 else None


class PaintMask:
    """全体 Grid 上の塗り領域。塗る／消す／全消去／取り消し（1 手）."""

    def __init__(self, grid: Grid, radius: float = DEFAULT_BRUSH_RADIUS_M) -> None:
        self.grid = grid
        self._radius = 0.0
        self.radius = radius
        nx, ny, nz = grid.divisions
        self.mask = np.zeros((nz, ny, nx), dtype=bool)
        self._undo: np.ndarray | None = None
        #: 直方体囲み（design §2.2 更新 2026-09-01）: ドラッグごとに置き換え（履歴なし）
        self._box_mask: np.ndarray | None = None
        self.box_bounds: tuple[tuple, tuple] | None = None

    # ---- 設定 ----

    @property
    def radius(self) -> float:
        return self._radius

    @radius.setter
    def radius(self, value: float) -> None:
        if not (np.isfinite(value) and value > 0.0):
            raise ValueError(f"ブラシ半径は正の有限値が必要です: {value}")
        self._radius = float(value)

    # ---- 操作 ----

    def can_paint(self, normal) -> bool:
        return plane_axis(normal) is not None

    def paint(self, normal, point_xyz, erase: bool = False) -> int:
        """軸平行断面上の点 point_xyz [m] を中心に半径内のボクセルを塗る（erase=True で消す）.

        戻り値は変化したボクセル数。任意法線面なら 0（塗らない）。
        """
        axis = plane_axis(normal)
        if axis is None:
            return 0
        k = _AXIS_INDEX[axis]
        axes_m = self.grid.axes("double")
        plane_index = int(np.argmin(np.abs(axes_m[k] - point_xyz[k])))
        others = [a for a in (0, 1, 2) if a != k]
        # 面内 2 軸の距離で円形ブラシ
        coords = np.meshgrid(axes_m[others[0]], axes_m[others[1]], indexing="ij")
        dist2 = (coords[0] - point_xyz[others[0]]) ** 2 + (coords[1] - point_xyz[others[1]]) ** 2
        hit = dist2 <= self._radius**2
        if not hit.any():
            # ブラシが格子ピッチより細い場合も、最寄りの 1 格子点は必ず塗る
            hit.flat[int(np.argmin(dist2))] = True
        self._undo = self.mask.copy()
        # mask は (z, y, x) 順。hit は grid 軸番号の昇順 (others[0], others[1]) なので、
        # mask の面内 2D ビュー（残り 2 軸が z, y, x の順 = 降順）に合わせて転置する
        sel = self._plane_selector(k, plane_index)
        view = self.mask[sel]
        hit_zyx = hit.T
        before = int(view.sum())
        if erase:
            view[hit_zyx] = False
        else:
            view[hit_zyx] = True
        self.mask[sel] = view
        return abs(int(view.sum()) - before)

    def undo(self) -> bool:
        """直前 1 手を取り消す。履歴が無ければ False."""
        if self._undo is None:
            return False
        self.mask = self._undo
        self._undo = None
        return True

    def clear(self) -> None:
        """全消去（ブラシ塗りと直方体選択の両方）。undo で戻るのはブラシ分のみ."""
        self._undo = self.mask.copy()
        self.mask = np.zeros_like(self.mask)
        self.clear_box()

    def set_box(self, min_xyz, max_xyz) -> int:
        """直方体 [m] で囲む。内部のボクセルを選択し、以前の直方体は置き換える.

        格子中心を 1 つも含まない軸は箱中心に最寄りのボクセルへ丸める（ブラシと同じ流儀）。
        戻り値は選択ボクセル数。
        """
        lo = np.asarray(min_xyz, dtype=float)
        hi = np.asarray(max_xyz, dtype=float)
        if lo.shape != (3,) or hi.shape != (3,):
            raise ValueError(f"直方体は (3,) の min / max が必要です: {lo.shape} {hi.shape}")
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError(f"直方体の範囲に非有限値があります: {lo} {hi}")
        if not (lo < hi).all():
            raise ValueError(f"直方体は各軸で min < max が必要です: {lo} {hi}")
        axes_m = self.grid.axes("double")
        selectors = []
        for a in range(3):
            inside = (axes_m[a] >= lo[a]) & (axes_m[a] <= hi[a])
            if not inside.any():
                inside[int(np.argmin(np.abs(axes_m[a] - (lo[a] + hi[a]) / 2.0)))] = True
            selectors.append(inside)
        box = np.zeros_like(self.mask)
        box[np.ix_(selectors[2], selectors[1], selectors[0])] = True  # mask は (z, y, x)
        self._box_mask = box
        self.box_bounds = (tuple(lo), tuple(hi))
        return int(box.sum())

    def clear_box(self) -> None:
        """直方体選択を解除する（ブラシ塗りは残る）."""
        self._box_mask = None
        self.box_bounds = None

    def _combined(self) -> np.ndarray:
        """ブラシ塗りと直方体選択の和集合."""
        if self._box_mask is None:
            return self.mask
        return self.mask | self._box_mask

    # ---- 参照 ----

    @property
    def count(self) -> int:
        return int(self._combined().sum())

    def points(self) -> np.ndarray:
        """選択ボクセル中心の XYZ 座標 (N, 3) [m]（ブラシ∪直方体）。順序は z→y→x の昇順."""
        iz, iy, ix = np.nonzero(self._combined())  # C 順 = z, y, x の辞書順
        x, y, z = self.grid.axes("double")
        return np.stack([x[ix], y[iy], z[iz]], axis=-1)

    def voxel_size(self) -> np.ndarray:
        """ボクセル寸法 (3,) [m]（分割数 1 の軸は 0）."""
        return np.array(
            [
                (hi - lo) / (n - 1) if n > 1 else 0.0
                for (lo, hi), n in zip(self.grid.bounds, self.grid.divisions, strict=True)
            ]
        )

    def plane_mask(self, normal, position: float) -> np.ndarray | None:
        """断面（軸平行、法線軸上の位置 [m]）上の塗りを 2D bool 配列で返す（再投影）.

        戻り値の軸順は mask の残り 2 軸（z, y, x の順）。任意法線面なら None。
        """
        axis = plane_axis(normal)
        if axis is None:
            return None
        k = _AXIS_INDEX[axis]
        axes_m = self.grid.axes("double")
        index = int(np.argmin(np.abs(axes_m[k] - position)))
        return np.asarray(self._combined()[self._plane_selector(k, index)])

    @staticmethod
    def _plane_selector(k: int, index: int) -> tuple:
        """grid 軸 k（x=0,y=1,z=2）の index に対応する mask (z, y, x) のセレクタ."""
        sel: list = [slice(None)] * 3
        sel[2 - k] = index
        return tuple(sel)
