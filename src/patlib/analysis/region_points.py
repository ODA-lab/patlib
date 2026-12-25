"""領域座標リスト RegionPoints の出力・読込（optimization-loop design §2.3）.

- JSON: points [[x, y, z], ...] [m]、voxel_size [m]、grid、created、source_project
- CSV: ヘッダ x,y,z [m]
- 順序は z→y→x の昇順（決定的）。上限 10 万点
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from patlib.visualization.paint import PaintMask

#: 座標リストの点数上限（cross-cutting.md）
MAX_POINTS = 100_000


@dataclass(frozen=True)
class RegionPoints:
    points: np.ndarray  # (N, 3) [m]
    voxel_size: np.ndarray  # (3,) [m]
    metadata: dict = field(default_factory=dict)

    @property
    def count(self) -> int:
        return int(self.points.shape[0])

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        return self.points.min(axis=0), self.points.max(axis=0)


def _validate_points(points: np.ndarray, where: str = "") -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"{where}座標リストは (N, 3) が必要です: shape={pts.shape}")
    if pts.shape[0] == 0:
        raise ValueError(f"{where}領域が空です（0 点）")
    if pts.shape[0] > MAX_POINTS:
        raise ValueError(f"{where}点数 {pts.shape[0]} が上限 {MAX_POINTS} を超えています")
    bad = np.nonzero(~np.isfinite(pts).all(axis=1))[0]
    if bad.size:
        raise ValueError(f"{where}{int(bad[0]) + 1} 行目: 座標に非有限値があります")
    return pts


def sort_points(points: np.ndarray) -> np.ndarray:
    """z→y→x の昇順に並べる（決定的順序）."""
    order = np.lexsort((points[:, 0], points[:, 1], points[:, 2]))
    return points[order]


def from_paint(mask: PaintMask, source_project: str | None = None) -> RegionPoints:
    """PaintMask の塗りから座標リストを作る。空・上限超過は ValueError."""
    points = _validate_points(mask.points())
    grid = mask.grid
    metadata = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_project": source_project,
        "grid": {"bounds": [list(b) for b in grid.bounds], "divisions": list(grid.divisions)},
    }
    if getattr(mask, "box_bounds", None) is not None:
        lo, hi = mask.box_bounds
        metadata["box_bounds_mm"] = [[v * 1e3 for v in lo], [v * 1e3 for v in hi]]
    return RegionPoints(points=sort_points(points), voxel_size=mask.voxel_size(), metadata=metadata)


def write_json(region: RegionPoints, path: str | Path) -> None:
    data = {
        "points": region.points.tolist(),
        "voxel_size": region.voxel_size.tolist(),
        **{k: v for k, v in region.metadata.items()},
    }
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def read_json(path: str | Path) -> RegionPoints:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: JSON の解析に失敗しました: {exc}") from exc
    if not isinstance(data, dict) or "points" not in data:
        raise ValueError(f"{path}: 'points' キーがありません")
    try:
        points = np.asarray(data["points"], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: points の形状・型が不正です: {exc}") from exc
    points = _validate_points(points, where=f"{path}: ")
    voxel = np.asarray(data.get("voxel_size", [0.0, 0.0, 0.0]), dtype=np.float64)
    if voxel.shape != (3,):
        raise ValueError(f"{path}: voxel_size は 3 要素が必要です")
    metadata = {k: v for k, v in data.items() if k not in ("points", "voxel_size")}
    return RegionPoints(points=sort_points(points), voxel_size=voxel, metadata=metadata)


def write_csv(region: RegionPoints, path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["x", "y", "z"])
        for x, y, z in region.points:
            writer.writerow([repr(float(x)), repr(float(y)), repr(float(z))])


def read_csv(path: str | Path, voxel_size=(0.0, 0.0, 0.0)) -> RegionPoints:
    path = Path(path)
    rows: list[list[float]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or any(c not in reader.fieldnames for c in ("x", "y", "z")):
            raise ValueError(f"{path}: 必須列 x, y, z がありません")
        for line_no, row in enumerate(reader, start=2):
            try:
                rows.append([float(row["x"]), float(row["y"]), float(row["z"])])
            except (TypeError, ValueError):
                raise ValueError(f"{path}: {line_no} 行目: 数値に変換できません") from None
    points = _validate_points(np.asarray(rows, dtype=np.float64).reshape(-1, 3), f"{path}: ")
    return RegionPoints(
        points=sort_points(points), voxel_size=np.asarray(voxel_size, dtype=np.float64)
    )
