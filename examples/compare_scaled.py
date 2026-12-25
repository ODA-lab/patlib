"""縮小環境の同等性確認（optimization-loop plan P1、design §2.1）.

実寸（対向 16×16・面間 170 mm・領域 160 mm）と縮小（対向 8×8・面間 85 mm・領域 80 mm、
examples/projects/opt_small.yaml と同じ構成）で、中心焦点の XZ 断面（SPL・Gor'kov U）を
並べ、中心軸上の音圧節の間隔（定在波なら λ/2）とベッド（焦点直下の U 極小）を比較する。

実行: python -m examples.compare_scaled [出力ディレクトリ]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from patlib.core.grid import Grid
from patlib.engine.field_service import FieldService
from patlib.engine.quantities import QuantityService
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.physics.focus import focus_phases

CONFIGS = {
    "full (16x16, 170 mm)": {"n": 16, "separation": 0.170, "half": 0.08},
    "scaled (8x8, 85 mm)": {"n": 8, "separation": 0.085, "half": 0.04},
}


def spl_of(p: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(p), 1e-12) / 20e-6)


def node_spacing(spl_axis: np.ndarray, z_axis: np.ndarray, keep: slice) -> float:
    """中心軸上の SPL 極小（節）の間隔の中央値 [m]。keep で端（素子面近傍）を除外."""
    s = spl_axis[keep]
    z = z_axis[keep]
    minima = [i for i in range(1, len(s) - 1) if s[i] < s[i - 1] and s[i] < s[i + 1]]
    if len(minima) < 2:
        return float("nan")
    return float(np.median(np.diff(z[minima])))


def compute(name: str, cfg: dict, slice_div: int = 128) -> dict:
    array = TransducerArray.opposed_pair(n=cfg["n"], pitch=0.010, separation=cfg["separation"])
    medium = Medium()
    half, sep = cfg["half"], cfg["separation"]
    z0 = sep / 2.0
    bounds = ((-half, half), (-half, half), (sep * 0.03, sep * 0.97))
    tiny = Grid(bounds=bounds, divisions=(4, 4, 4))
    phases = focus_phases(array, medium, (0.0, 0.0, z0))
    driven = array.with_drive(phases)
    service = FieldService(driven, medium, tiny, tiny, slice_divisions=slice_div)
    service.submit_slice(phases, (0.0, 1.0, 0.0), (0.0, 0.0, z0))
    service.process_pending()
    sl = service.current_slice()
    qs = QuantityService(driven, medium, precision="single", particle=Particle(radius=0.5e-3))
    spl = spl_of(sl.pressure)[:, ::-1]  # 面内基底 u = -x → 列を x 昇順に
    u_field = qs.slice_scalar(sl, "gorkov")[:, ::-1]
    z_axis = sl.v_coords + z0
    center_col = spl.shape[1] // 2
    keep = slice(int(0.15 * len(z_axis)), int(0.85 * len(z_axis)))  # 素子面近傍を除外
    spacing = node_spacing(spl[:, center_col], z_axis, keep)
    wavelength = medium.wavelength(40e3)
    return {
        "name": name,
        "spl": spl,
        "gorkov": u_field,
        "x_mm": (-sl.u_coords[::-1]) * 1e3,
        "z_mm": z_axis * 1e3,
        "node_spacing_m": spacing,
        "half_wavelength_m": wavelength / 2.0,
        "spacing_ratio": spacing / (wavelength / 2.0),
        "bed_below_focus": bool(
            u_field[: spl.shape[0] // 2, center_col].min() < 0.0
        ),  # 焦点より下（z < z0）に負の U（井戸）があるか
    }


def run(out_dir: str | Path, slice_div: int = 128, save_figure: bool = True) -> list[dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [compute(name, cfg, slice_div) for name, cfg in CONFIGS.items()]
    if save_figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, len(results), figsize=(5.5 * len(results), 10))
        for col, r in enumerate(results):
            ext = (r["x_mm"][0], r["x_mm"][-1], r["z_mm"][0], r["z_mm"][-1])
            im = axes[0, col].imshow(
                r["spl"], origin="lower", extent=ext, cmap="viridis", aspect="equal"
            )
            axes[0, col].set_title(
                f"{r['name']}\nSPL [dB]; node spacing {r['node_spacing_m'] * 1e3:.2f} mm "
                f"(lambda/2 = {r['half_wavelength_m'] * 1e3:.2f} mm)"
            )
            fig.colorbar(im, ax=axes[0, col], fraction=0.046)
            lim = np.percentile(np.abs(r["gorkov"]), 99.5)
            im = axes[1, col].imshow(
                r["gorkov"],
                origin="lower",
                extent=ext,
                cmap="RdBu_r",
                vmin=-lim,
                vmax=lim,
                aspect="equal",
            )
            axes[1, col].set_title("Gor'kov U [J] (blue = well)")
            fig.colorbar(im, ax=axes[1, col], fraction=0.046)
            for ax in axes[:, col]:
                ax.set_xlabel("x [mm]")
                ax.set_ylabel("z [mm]")
        fig.suptitle("Full-scale vs scaled-down environment (center focus, XZ plane)")
        fig.tight_layout()
        fig.savefig(out_dir / "scaled_equivalence.png", dpi=110)
    return results


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = argv[0] if argv else "docs/reports"
    for r in run(out):
        print(
            f"{r['name']}: node spacing {r['node_spacing_m'] * 1e3:.2f} mm "
            f"(ratio to lambda/2 = {r['spacing_ratio']:.2f}), "
            f"bed below focus: {r['bed_below_focus']}"
        )
    print(f"saved: {Path(out) / 'scaled_equivalence.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
