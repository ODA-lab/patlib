"""アレイ姿勢の比較: 音軸 ∥ 重力（縦置き）と 音軸 ⊥ 重力（横置き）.

重力は常に −z（実験室系で下向き）で固定であり、姿勢の違いは「アレイを回す」ことで表す。
本スクリプトは 2 つのプロジェクト（縦置き / 横置き）の XZ 断面 SPL を同じカラースケールで
並べ、重力の向き・アレイ面の位置・ターゲットを重ねて描く。

実行: python -m examples.compare_orientation [出力ディレクトリ]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from patlib.algorithms.registry import resolve
from patlib.core.grid import Grid
from patlib.data import project
from patlib.engine.field_service import FieldService

REPO = Path(__file__).resolve().parent.parent

#: (プロジェクト, 見出し, 音軸) — 音軸は素子法線の向き
CONFIGS = [
    ("examples/projects/opposed_twin.yaml", "縦置き（音軸 ∥ 重力）", "z"),
    ("examples/projects/opposed_horizontal_twin.yaml", "横置き（音軸 ⊥ 重力）", "x"),
]

#: 日本語ラベル用フォントの候補（先に見つかったものを使う）
JP_FONTS = ("Hiragino Sans", "Hiragino Kaku Gothic ProN", "Hiragino Kaku Gothic Pro", "Yu Gothic")


def spl_of(p: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(p), 1e-12) / 20e-6)


def node_spacing(values: np.ndarray, coords: np.ndarray, keep: slice) -> float:
    """音軸上の SPL 極小（節）の間隔の中央値 [m]。keep で素子面近傍を除外."""
    s, c = values[keep], coords[keep]
    minima = [i for i in range(1, len(s) - 1) if s[i] < s[i - 1] and s[i] < s[i + 1]]
    if len(minima) < 2:
        return float("nan")
    return float(np.median(np.diff(c[minima])))


def compute(project_path: str | Path, label: str, axis: str, slice_div: int = 512) -> dict:
    """プロジェクトを解いて XZ 断面（y = 0）の SPL を返す."""
    loaded = project.load(REPO / project_path)
    cfg = loaded.config
    params = dict(cfg.algorithm.params)
    targets = params.pop("targets")
    state = resolve(cfg.algorithm.name).run(loaded.array, cfg.medium, targets, **params)
    driven = loaded.array.with_drive(state.phases_array(), state.amplitudes_array())

    target = tuple(float(v) for v in targets[0])
    wavelength = cfg.medium.wavelength(40e3)
    # twin の分割面（音圧ゼロ面）が y = 0 にある構成では、XZ 断面がゼロ面と重なって
    # ほぼ真っ暗になる。その場合だけ断面を λ/2 だけ y にずらす（横置き構成で発生）
    angle = float(params.get("angle", 0.0)) if cfg.algorithm.name == "twin" else 0.0
    split_along_y = abs(math.sin(angle)) > 0.5
    y_offset = wavelength / 2.0 if split_along_y else 0.0

    # 断面のみ計算で駆動するため、ボリューム用グリッドは最小で足りる
    tiny = Grid(bounds=cfg.grid.to_grids()[0].bounds, divisions=(4, 4, 4))
    service = FieldService(driven, cfg.medium, tiny, tiny, slice_divisions=slice_div)
    origin = (target[0], target[1] + y_offset, target[2])
    service.submit_slice(state.phases_array(), (0.0, 1.0, 0.0), origin)
    service.process_pending()
    sl = service.current_slice()

    # 法線 y の面内基底は u = −x, v = z。列を反転して x 昇順に直す
    spl = spl_of(sl.pressure)[:, ::-1]
    x_m = -sl.u_coords[::-1] + target[0]
    z_m = sl.v_coords + target[2]

    # 音軸上の節間隔。分割面（x = 0 など）上は節と紛らわしいので λ/2 ずらした線でたどる
    if axis == "z":
        col = int(np.argmin(np.abs(x_m - (target[0] + wavelength / 2.0))))
        line, coords = spl[:, col], z_m
    else:
        row = int(np.argmin(np.abs(z_m - target[2])))
        line, coords = spl[row, :], x_m
    keep = slice(int(0.15 * len(coords)), int(0.85 * len(coords)))
    positions = driven.positions()
    return {
        "label": label,
        "axis": axis,
        "spl": spl,
        "x_mm": x_m * 1e3,
        "z_mm": z_m * 1e3,
        "target_mm": (target[0] * 1e3, target[2] * 1e3),
        "plate_mm": tuple(
            float(v) * 1e3
            for v in (
                positions[:, 0 if axis == "x" else 2].min(),
                positions[:, 0 if axis == "x" else 2].max(),
            )
        ),
        "spacing_m": node_spacing(line, coords, keep),
        "half_wavelength_m": wavelength / 2.0,
        "elements": len(driven.transducers),
        "y_offset_mm": y_offset * 1e3,
        "spl_max": float(spl.max()),
    }


def _apply_japanese_font(plt) -> None:
    from matplotlib import font_manager as fm

    available = {f.name for f in fm.fontManager.ttflist}
    for name in JP_FONTS:
        if name in available:
            plt.rcParams["font.family"] = name
            return


def _common_limits(results: list[dict]) -> tuple[tuple[float, float], tuple[float, float]]:
    """2 枚を直接比べられるよう、アレイ面まで含めた共通の軸範囲を返す."""
    # アレイ面の座標は音軸方向のもの。x 音軸なら横軸、z 音軸なら縦軸に効く
    xs = [v for r in results for v in (r["x_mm"][0], r["x_mm"][-1])]
    zs = [v for r in results for v in (r["z_mm"][0], r["z_mm"][-1])]
    xs += [v for r in results if r["axis"] == "x" for v in r["plate_mm"]]
    zs += [v for r in results if r["axis"] == "z" for v in r["plate_mm"]]
    pad = 6.0
    return (min(xs) - pad, max(xs) + pad), (min(zs) - pad, max(zs) + pad)


def _draw_panel(ax, r: dict, clim: tuple[float, float]):
    extent = (r["x_mm"][0], r["x_mm"][-1], r["z_mm"][0], r["z_mm"][-1])
    image = ax.imshow(
        r["spl"],
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="magma",
        vmin=clim[0],
        vmax=clim[1],
    )
    note = f"\ny = {r['y_offset_mm']:+.1f} mm 断面（分割面を避ける）" if r["y_offset_mm"] else ""
    ax.set_title(r["label"] + note)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("z [mm]（重力 −z）")
    ax.plot(*r["target_mm"], "o", mfc="none", mec="lime", mew=1.8, ms=10)
    # アレイ面の位置（表示領域の外側にあるため、縁に帯として示す）
    for pos in r["plate_mm"]:
        if r["axis"] == "z":
            ax.axhline(pos, color="deepskyblue", lw=3, clip_on=True)
        else:
            ax.axvline(pos, color="deepskyblue", lw=3, clip_on=True)
    # 重力の向き（常に −z）
    x0 = r["x_mm"][0] + 0.12 * (r["x_mm"][-1] - r["x_mm"][0])
    z0 = r["z_mm"][0] + 0.30 * (r["z_mm"][-1] - r["z_mm"][0])
    ax.annotate(
        "",
        xy=(x0, z0 - 0.16 * (r["z_mm"][-1] - r["z_mm"][0])),
        xytext=(x0, z0),
        arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 2.2},
    )
    ax.text(x0 + 3, z0 - 0.09 * (r["z_mm"][-1] - r["z_mm"][0]), "g", color="white", fontsize=13)
    return image


def run(out_dir: str | Path, slice_div: int = 512, save_figure: bool = True) -> list[dict]:
    results = [compute(path, label, axis, slice_div) for path, label, axis in CONFIGS]
    if save_figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        _apply_japanese_font(plt)
        lo = min(float(np.percentile(r["spl"], 2)) for r in results)
        hi = max(float(np.percentile(r["spl"], 99.9)) for r in results)
        xlim, zlim = _common_limits(results)
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True)
        for ax, r in zip(axes, results, strict=True):
            image = _draw_panel(ax, r, (lo, hi))
            ax.set_xlim(*xlim)
            ax.set_ylim(*zlim)
        fig.colorbar(image, ax=axes, label="SPL [dB]", shrink=0.92)
        path = Path(out_dir) / "orientation_comparison.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140)
        plt.close(fig)
        results[0]["figure"] = str(path)
    return results


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out_dir = Path(args[0]) if args else REPO / "docs" / "reports"
    results = run(out_dir)
    for r in results:
        ratio = r["spacing_m"] / r["half_wavelength_m"]
        print(
            f"{r['label']}: 素子 {r['elements']}、音軸 {r['axis']}、"
            f"節間隔 {r['spacing_m'] * 1e3:.2f} mm（λ/2 比 {ratio:.2f}）"
        )
    print(f"図を保存しました: {results[0].get('figure')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
