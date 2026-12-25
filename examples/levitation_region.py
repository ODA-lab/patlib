"""浮揚領域（F_z ≥ β·mg かつ井戸条件）の解像度依存性.

ビューアのオレンジボタン（levitation フィルタ）は、判定グリッドを表示解像度から分離して
各軸 32 分割に間引く（`engine.quantities.DEFAULT_LEVITATION_DIVISIONS`）。
領域 160 mm 角では刻み 5.16 mm となり、定在波の節間隔 λ/2 ≈ 4.3 mm を下回れない。
本スクリプトは同じ判定条件を、ビューア既定・2 mm・最高解像度の 3 通りで評価して並べる。

判定条件（`engine.quantities.levitation_mask` と同じ）:
- 支持条件: F_z / (m·g) ≥ β（既定 β = 1、すなわち F_z ≥ mg）
- 井戸条件: U_eff < U_min + δ·(U_max − U_min)（既定 δ = 0.05）
- U_min / U_max は領域全体の U_eff レンジ。ビューアに合わせて 32³ の全体格子から取る

実行: python -m examples.levitation_region [出力ディレクトリ] [xz|yz]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from examples.compare_resolution import (
    DEFAULT_PLANE,
    WINDOW_HALF,
    apply_japanese_font,
    plane_axes,
    solve,
)

from patlib.core.grid import Grid
from patlib.core.units import GRAVITY_M_S2
from patlib.engine.quantities import (
    DEFAULT_LEVITATION_BETA,
    DEFAULT_LEVITATION_DIVISIONS,
    DEFAULT_WELL_FRACTION,
)
from patlib.physics.force import effective_potential, radiation_force

REPO = Path(__file__).resolve().parent.parent

PROJECT = "examples/projects/opposed_horizontal_twin.yaml"

#: 比較する判定解像度（全体 160 mm 角に対する各軸分割数）
#: 32 はビューアのオレンジボタンが使う既定、81 は 2 mm 刻み、645 はメモリ上限の最高解像度
RESOLUTIONS = (DEFAULT_LEVITATION_DIVISIONS, 81, 645)


def reference_u_eff_range(driven, cfg, divisions: int = DEFAULT_LEVITATION_DIVISIONS):
    """井戸条件の基準となる U_eff レンジを、領域全体の格子から求める（ビューアと同じ）."""
    grid = Grid(bounds=cfg.grid.to_grids()[0].bounds, divisions=(divisions,) * 3)
    u_eff = effective_potential(driven, cfg.medium, cfg.particle, grid.points("single"), "single")
    return float(np.min(u_eff)), float(np.max(u_eff))


def evaluate_window(
    driven,
    cfg,
    target,
    divisions: int,
    plane: str,
    offset_m: float,
    u_range: tuple[float, float],
    beta: float = DEFAULT_LEVITATION_BETA,
    well_fraction: float = DEFAULT_WELL_FRACTION,
) -> dict:
    """中央付近の断面で支持条件・井戸条件・両者の積を評価する."""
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

    particle = cfg.particle
    u_eff = np.asarray(effective_potential(driven, cfg.medium, particle, pts, "single"))
    force = np.asarray(radiation_force(driven, cfg.medium, particle, pts, "single"))
    margin = force[:, 2] / (particle.mass * GRAVITY_M_S2)

    u_min, u_max = u_range
    threshold = u_min + well_fraction * (u_max - u_min)
    well = u_eff < threshold
    support = margin >= beta
    shape = zz.shape

    pitch_mm = (bounds[h][1] - bounds[h][0]) / (divisions - 1) * 1e3
    half = pitch_mm / 2.0
    return {
        "divisions": divisions,
        "pitch_mm": pitch_mm,
        "margin": margin.reshape(shape),
        "well": well.reshape(shape),
        "support": support.reshape(shape),
        "mask": (well & support).reshape(shape),
        "extent": (
            axes[h][jh][0] * 1e3 - half,
            axes[h][jh][-1] * 1e3 + half,
            axes[2][kz][0] * 1e3 - half,
            axes[2][kz][-1] * 1e3 + half,
        ),
        "samples": (len(jh), len(kz)),
        "h_axis": "xyz"[h],
        "fixed_axis": "xyz"[k],
        "fixed_mm": float(axes[k][ik]) * 1e3,
        "target_mm": (target[h] * 1e3, target[2] * 1e3),
    }


def run(
    out_dir: str | Path,
    project_path: str | Path = PROJECT,
    plane: str = DEFAULT_PLANE,
    resolutions: tuple[int, ...] = RESOLUTIONS,
    save_figure: bool = True,
) -> list[dict]:
    driven, cfg, target, split, wavelength = solve(project_path)
    _h, k = plane_axes(plane)
    # 断面が twin の分割面と重なる構成では λ/2 ずらす（compare_resolution と同じ扱い）
    offset = wavelength / 2.0 if abs(split[k]) > 0.5 else 0.0
    u_range = reference_u_eff_range(driven, cfg)

    results = [evaluate_window(driven, cfg, target, n, plane, offset, u_range) for n in resolutions]
    for r in results:
        r["u_eff_range"] = u_range
    if save_figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        apply_japanese_font(plt)
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch

        # どちらの条件がどこで満たされるかを 4 分類で塗り分ける
        colors = ["#1b1b1b", "#ff8c1a", "#3b7dd8", "#e03131"]
        labels = [
            "どちらも満たさない",
            "支持のみ（F_z >= mg）",
            "井戸のみ",
            "両方（＝浮揚領域）",
        ]
        cmap = ListedColormap(colors)
        fig, axes_ = plt.subplots(
            1, len(results), figsize=(4.2 * len(results), 4.8), constrained_layout=True
        )
        axes_ = np.atleast_1d(axes_)
        for ax, r in zip(axes_, results, strict=True):
            category = r["support"].astype(int) + 2 * r["well"].astype(int)
            ax.imshow(
                category,
                origin="lower",
                extent=r["extent"],
                aspect="equal",
                cmap=cmap,
                vmin=0,
                vmax=3,
                interpolation="nearest",
            )
            head = "ビューア既定" if r["divisions"] == DEFAULT_LEVITATION_DIVISIONS else "判定"
            ax.set_title(
                f"{head} {r['divisions']}³（刻み {r['pitch_mm']:.2f} mm）\n"
                f"{r['fixed_axis']} = {r['fixed_mm']:+.2f} mm 面\n"
                f"F_z/mg 最大 {r['margin'].max():.1f}・両方 {int(r['mask'].sum())} セル",
                fontsize=10,
            )
            ax.set_xlabel(f"{r['h_axis']} [mm]")
            ax.set_ylabel("z [mm]（重力 ↓）")
            ax.plot(*r["target_mm"], "o", mfc="none", mec="lime", mew=1.8, ms=10)
            half_mm = WINDOW_HALF * 1e3
            ax.set_xlim(r["target_mm"][0] - half_mm, r["target_mm"][0] + half_mm)
            ax.set_ylim(r["target_mm"][1] - half_mm, r["target_mm"][1] + half_mm)
        fig.legend(
            handles=[Patch(facecolor=c, label=t) for c, t in zip(colors, labels, strict=True)],
            loc="outside lower center",
            ncols=4,
            frameon=False,
        )
        path = Path(out_dir) / "levitation_region.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140)
        plt.close(fig)
        results[0]["figure"] = str(path)
    return results


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out_dir = Path(args[0]) if args else REPO / "docs" / "reports"
    plane = args[1] if len(args) > 1 else DEFAULT_PLANE
    results = run(out_dir, plane=plane)
    u_min, u_max = results[0]["u_eff_range"]
    print(f"井戸条件の基準 U_eff: {u_min:.3e} 〜 {u_max:.3e} J（δ = {DEFAULT_WELL_FRACTION}）")
    for r in results:
        nh, nz = r["samples"]
        print(
            f"判定 {r['divisions']:>3}³（刻み {r['pitch_mm']:.2f} mm・窓内 {nh}×{nz} 点）: "
            f"F_z/mg 最大 {r['margin'].max():7.2f}、"
            f"支持 {int(r['support'].sum()):>5} / 井戸 {int(r['well'].sum()):>5} / "
            f"両方 {int(r['mask'].sum()):>5} セル"
        )
    print(f"図を保存しました: {results[0].get('figure')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
