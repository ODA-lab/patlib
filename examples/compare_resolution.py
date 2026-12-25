"""表示解像度の比較: 横置きアレイの中央付近を低解像度と高解像度で並べる.

デモの `--low-res N` / `--high-res N` は領域全体（160 mm 角）を N 分割するため、
刻みは 160/(N−1) mm になる。本スクリプトは同じ格子位置を中央付近だけ切り出して並べ、
粗い格子でローブ周囲の構造が失われ、ピーク値も取りこぼす様子を示す。
既定は 2 mm 刻み（81 分割）と、メモリ上限で作れる最高解像度（645 分割・0.25 mm）。

断面は既定で XZ 面（横軸 x、縦軸 z、重力は下向き）。twin の分割面（音圧ゼロ面）と
断面が重なる構成では、その面だけ自動的に λ/2 ずらす（横置き構成の XZ 面で発生）。

実行: python -m examples.compare_resolution [出力ディレクトリ] [低解像度] [高解像度] [xz|yz]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from patlib.algorithms.registry import resolve
from patlib.core.grid import Grid
from patlib.data import project
from patlib.propagation.point_source import PointSourceModel

REPO = Path(__file__).resolve().parent.parent

#: 既定のプロジェクト（横置き 16×16×2 + twin）
PROJECT = "examples/projects/opposed_horizontal_twin.yaml"

#: 中央付近の窓の半幅 [m]（ターゲットを中心に面内 2 方向）
WINDOW_HALF = 0.015

#: 既定の比較解像度（全体 160 mm 角に対する各軸分割数）
#: 645 は複素音圧 1 面が 2 GiB 上限に収まる最大分割（645³ = 1.96 GiB、刻み 0.25 mm）
DEFAULT_LOW = 81
DEFAULT_HIGH = 645

#: 断面の選択肢。縦軸はどちらも z（重力 −z）で、横軸が x か y かの違い
PLANES = ("xz", "yz")
DEFAULT_PLANE = "xz"

#: カラースケールの表示幅 [dB]（最大値からこの幅だけ下までを色分け）
DYNAMIC_RANGE_DB = 30.0

JP_FONTS = ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Hiragino Kaku Gothic Pro", "Yu Gothic")


def spl_of(p: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(p), 1e-12) / 20e-6)


def plane_axes(plane: str) -> tuple[int, int]:
    """(横軸の軸番号, 断面で固定する軸番号) を返す。縦軸は常に z（軸番号 2）."""
    if plane not in PLANES:
        raise ValueError(f"未知の断面です: {plane!r}（{', '.join(PLANES)}）")
    return (0, 1) if plane == "xz" else (1, 0)


def solve(project_path: str | Path):
    """プロジェクトを解き、駆動済みアレイ・設定・ターゲット・分割方向・波長を返す."""
    loaded = project.load(REPO / project_path)
    cfg = loaded.config
    params = dict(cfg.algorithm.params)
    targets = params.pop("targets")
    state = resolve(cfg.algorithm.name).run(loaded.array, cfg.medium, targets, **params)
    driven = loaded.array.with_drive(state.phases_array(), state.amplitudes_array())
    # twin の分割面（音圧ゼロ面）の法線。twin 以外は分割面を持たない
    if cfg.algorithm.name == "twin":
        angle = float(params.get("angle", 0.0))
        split = np.array([math.cos(angle), math.sin(angle), 0.0])
    else:
        split = np.zeros(3)
    return driven, cfg, tuple(float(v) for v in targets[0]), split, cfg.medium.wavelength(40e3)


def sample_window(
    driven,
    cfg,
    target,
    divisions: int,
    plane: str = DEFAULT_PLANE,
    offset_m: float = 0.0,
    precision: str = "single",
) -> dict:
    """全体を divisions 分割した格子のうち、中央付近の断面を取り出す."""
    bounds = cfg.grid.to_grids()[0].bounds
    axes = Grid(bounds=bounds, divisions=(divisions,) * 3).axes("double")
    h, k = plane_axes(plane)

    ik = int(np.argmin(np.abs(axes[k] - (target[k] + offset_m))))
    jh = np.flatnonzero(np.abs(axes[h] - target[h]) <= WINDOW_HALF)
    kz = np.flatnonzero(np.abs(axes[2] - target[2]) <= WINDOW_HALF)
    if len(jh) < 2 or len(kz) < 2:
        raise ValueError(f"窓に入る格子点が足りません（divisions={divisions}）")

    hh, zz = np.meshgrid(axes[h][jh], axes[2][kz], indexing="xy")
    pts = np.empty((hh.size, 3))
    pts[:, h] = hh.ravel()
    pts[:, 2] = zz.ravel()
    pts[:, k] = axes[k][ik]
    pressure = np.asarray(PointSourceModel().compute_pressure(driven, cfg.medium, pts, precision))
    spl = spl_of(pressure).reshape(zz.shape)

    pitch_mm = (bounds[h][1] - bounds[h][0]) / (divisions - 1) * 1e3
    half = pitch_mm / 2.0  # imshow のピクセルを格子点中心に合わせる
    return {
        "divisions": divisions,
        "pitch_mm": pitch_mm,
        "spl": spl,
        "extent": (
            axes[h][jh][0] * 1e3 - half,
            axes[h][jh][-1] * 1e3 + half,
            axes[2][kz][0] * 1e3 - half,
            axes[2][kz][-1] * 1e3 + half,
        ),
        "samples": (len(jh), len(kz)),
        "plane": plane,
        "h_axis": "xyz"[h],
        "fixed_axis": "xyz"[k],
        "fixed_mm": float(axes[k][ik]) * 1e3,
        "target_mm": (target[h] * 1e3, target[2] * 1e3),
    }


def apply_japanese_font(plt) -> None:
    from matplotlib import font_manager as fm

    available = {f.name for f in fm.fontManager.ttflist}
    for name in JP_FONTS:
        if name in available:
            plt.rcParams["font.family"] = name
            return


def run(
    out_dir: str | Path,
    low: int = DEFAULT_LOW,
    high: int = DEFAULT_HIGH,
    project_path: str | Path = PROJECT,
    plane: str = DEFAULT_PLANE,
    save_figure: bool = True,
) -> list[dict]:
    driven, cfg, target, split, wavelength = solve(project_path)
    # 断面が twin の分割面（音圧ゼロ面）と重なると真っ暗になるため、その場合だけ λ/2 ずらす
    _h, k = plane_axes(plane)
    offset = wavelength / 2.0 if abs(split[k]) > 0.5 else 0.0

    coarse = sample_window(driven, cfg, target, low, plane, offset)
    # 粗い格子が実際に取った面へ高解像度側も合わせる（別の面どうしを比べないため）
    fine_offset = coarse["fixed_mm"] * 1e-3 - target[k]
    results = [coarse, sample_window(driven, cfg, target, high, plane, fine_offset)]
    results[0]["label"] = f"低解像度（--low-res {low}、刻み {results[0]['pitch_mm']:.2f} mm）"
    results[1]["label"] = f"高解像度（--high-res {high}、刻み {results[1]['pitch_mm']:.2f} mm）"
    if save_figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        apply_japanese_font(plt)
        # ゼロ面は 10 dB 台まで落ちるため、最大から一定幅に絞ってローブ構造を見せる
        hi = max(float(r["spl"].max()) for r in results)
        lo = hi - DYNAMIC_RANGE_DB
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), constrained_layout=True)
        for ax, r in zip(axes, results, strict=True):
            image = ax.imshow(
                r["spl"],
                origin="lower",
                extent=r["extent"],
                aspect="equal",
                cmap="magma",
                vmin=lo,
                vmax=hi,
                interpolation="nearest",
            )
            note = f"\n{r['fixed_axis']} = {r['fixed_mm']:+.2f} mm 面"
            ax.set_title(r["label"] + note, fontsize=11)
            ax.set_xlabel(f"{r['h_axis']} [mm]")
            ax.set_ylabel("z [mm]（重力 ↓）")
            ax.plot(*r["target_mm"], "o", mfc="none", mec="lime", mew=1.8, ms=10)
            # 格子位置の違いで表示範囲がずれないよう、窓の寸法で揃える
            half_mm = WINDOW_HALF * 1e3
            ax.set_xlim(r["target_mm"][0] - half_mm, r["target_mm"][0] + half_mm)
            ax.set_ylim(r["target_mm"][1] - half_mm, r["target_mm"][1] + half_mm)
        fig.colorbar(image, ax=axes, label="SPL [dB]", shrink=0.92)
        path = Path(out_dir) / "resolution_comparison.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140)
        plt.close(fig)
        results[0]["figure"] = str(path)
    return results


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out_dir = Path(args[0]) if args else REPO / "docs" / "reports"
    low = int(args[1]) if len(args) > 1 else DEFAULT_LOW
    high = int(args[2]) if len(args) > 2 else DEFAULT_HIGH
    plane = args[3] if len(args) > 3 else DEFAULT_PLANE
    results = run(out_dir, low=low, high=high, plane=plane)
    for r in results:
        nh, nz = r["samples"]
        print(
            f"{r['label']}: 窓内 {nh}×{nz} 点、"
            f"{r['fixed_axis']} = {r['fixed_mm']:+.2f} mm 面、"
            f"SPL {r['spl'].min():.1f}〜{r['spl'].max():.1f} dB"
        )
    print(f"図を保存しました: {results[0].get('figure')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
