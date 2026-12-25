"""評価指標（optimization-loop design §2.4）.

指定領域（RegionPoints）における「鉛直方向の支持」を中心とした指標を集計する。
物理式は physics（Gor'kov・放射力）側にあり、ここは領域点での評価と集計のみ。

- fz_mean / fz_min: 放射力の鉛直成分 F_z [N] の平均・最小
- spl_mean: SPL [dB] の平均（RMS 音圧基準）
- well_depth: 領域内 U_eff の最小値に対する「殻（領域を 1 ボクセル膨張した外縁）」の最小値の差 [J]
  （正なら領域は周囲より低い = 井戸）
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from patlib.analysis.region_points import RegionPoints
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.physics.force import effective_potential, radiation_force
from patlib.propagation.point_source import PointSourceModel

METRIC_KEYS = ("fz_mean", "fz_min", "spl_mean", "well_depth")


@dataclass(frozen=True)
class Metrics:
    fz_mean: float
    fz_min: float
    spl_mean: float
    well_depth: float
    n_points: int
    deltas: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in METRIC_KEYS}

    def with_baseline(self, baseline: Metrics) -> Metrics:
        deltas = {k: getattr(self, k) - getattr(baseline, k) for k in METRIC_KEYS}
        return Metrics(
            self.fz_mean, self.fz_min, self.spl_mean, self.well_depth, self.n_points, deltas
        )


_OFFSETS = np.array(
    [
        (i, j, k)
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
        if (i, j, k) != (0, 0, 0)
    ],
    dtype=np.float64,
)


def shell_points(region: RegionPoints, layers: int = 1) -> np.ndarray:
    """領域を layers ボクセル膨張した外縁の点 (M, 3) [m]（領域点は含まない）."""
    if layers < 1:
        raise ValueError(f"殻の層数は 1 以上が必要です: {layers}")
    voxel = np.asarray(region.voxel_size, dtype=np.float64)
    if not np.all(np.isfinite(voxel)) or np.all(voxel <= 0.0):
        raise ValueError("ボクセル寸法が不明のため殻を作れません（voxel_size > 0 が必要）")
    step = np.where(voxel > 0.0, voxel, 1.0)
    scale = 1.0 / step
    inside = {tuple(np.round(p * scale).astype(int)) for p in region.points}
    frontier = set(inside)
    shell: set[tuple[int, int, int]] = set()
    for _ in range(layers):
        new: set[tuple[int, int, int]] = set()
        for p in frontier:
            for off in _OFFSETS:
                q = (p[0] + int(off[0]), p[1] + int(off[1]), p[2] + int(off[2]))
                if q not in inside and q not in shell:
                    new.add(q)
        shell |= new
        frontier = new
    if not shell:
        raise ValueError("殻が空です")
    keys = np.array(sorted(shell), dtype=np.float64)
    return keys * step


def evaluate(
    array: TransducerArray,
    medium: Medium,
    particle: Particle,
    region: RegionPoints,
    precision: str = "single",
    baseline: Metrics | None = None,
    shell_layers: int = 1,
) -> Metrics:
    """領域点での指標を計算する（領域点＋殻の点のみ計算。全体計算なし）."""
    if region.count == 0:
        raise ValueError("領域が空です（0 点）")
    pts = np.asarray(region.points, dtype=np.float64)
    force = np.asarray(radiation_force(array, medium, particle, pts, precision=precision))
    fz = force[:, 2]
    pressure = np.asarray(PointSourceModel().compute_pressure(array, medium, pts, precision))
    spl = 20.0 * np.log10(np.maximum(np.abs(pressure), 1e-12) / 20e-6)
    try:
        shell = shell_points(region, shell_layers)
        # 領域点＋殻点を 1 回の呼び出しで評価（JAX 呼び出し回数を減らす）
        u_all = np.asarray(
            effective_potential(
                array, medium, particle, np.concatenate([pts, shell]), precision=precision
            )
        )
        well_depth = float(u_all[len(pts) :].min() - u_all[: len(pts)].min())
    except ValueError:
        well_depth = float("nan")  # ボクセル寸法不明（CSV 由来等）は井戸深さを評価しない
    metrics = Metrics(
        fz_mean=float(fz.mean()),
        fz_min=float(fz.min()),
        spl_mean=float(spl.mean()),
        well_depth=well_depth,
        n_points=int(pts.shape[0]),
    )
    return metrics.with_baseline(baseline) if baseline is not None else metrics


def format_table(metrics: Metrics) -> str:
    """指標（と差分）の表を文字列で返す（CLI・報告用）."""
    lines = ["| 指標 | 値 | 差分 |", "|---|---:|---:|"]
    labels = {
        "fz_mean": "F_z 平均 [N]",
        "fz_min": "F_z 最小 [N]",
        "spl_mean": "SPL 平均 [dB]",
        "well_depth": "井戸深さ [J]",
    }
    for key in METRIC_KEYS:
        value = getattr(metrics, key)
        delta = metrics.deltas.get(key)
        delta_text = "" if delta is None else f"{delta:+.4g}"
        lines.append(f"| {labels[key]} | {value:.4g} | {delta_text} |")
    lines.append(f"| 点数 | {metrics.n_points} | |")
    return "\n".join(lines)
