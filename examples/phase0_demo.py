"""Phase 0/1 検証デモ（plan.md P11 / Phase 1 P15、spec.md §2 ユーザーフロー）.

既定構成: MA40S4S 16×16 正方格子（ピッチ 10 mm）＋単一焦点（Focus 位相）。

実行方法:
    python -m examples.phase0_demo                    # 片面アレイで可視化
    python -m examples.phase0_demo --array opposed    # 対向アレイ（定在波トラップ）
    python -m examples.phase0_demo --view slice       # 断面のみ可視化（3D 表現なし・軽量）
    python -m examples.phase0_demo --bench            # 表示なしの性能計測（ヘッドレス可）
    python -m examples.phase0_demo --low-res 32 --high-res 96   # 解像度を下げて軽く
    python -m examples.phase0_demo --spl-range 140 160          # SPL 140〜160 dB のみ 3D 表示
    python -m examples.phase0_demo --region -20 20 -20 20 65 105 --slices z 5   # 部分空間＋断面並置
    python -m examples.phase0_demo --project examples/projects/opt_small.yaml --paint-out bed.json

既定解像度は低 128³ / 高 384³ / 断面 512×512（2026-08-21 に引き上げ）。
高解像度 384³ の更新は CPU で数分かかるため、表示後にバックグラウンドで実行される。

可視化ウィンドウの操作:
- focus x/y/z スライダー: 焦点移動（操作中は断面のみ計算、停止後に自動で高解像度）
- 断面 plane widget / X・Y・Z ボタン / 右端スライダー: 輪切りの向きと位置
- 緑ボタン: 表示物理量の循環切替（SPL → … → Gor'kov → U_eff → |F| → 浮揚余裕率）
- オレンジボタン: 浮揚領域フィルタ ON/OFF（beta / well depth frac スライダーで閾値調整）
- iso threshold スライダー: 等値面の閾値
- 左クリック: クリック点の座標 [mm] と選択中物理量の値を表示（プローブ）

--view slice では 3D 表現（ボリューム・等値面・浮揚領域）と関連 UI を省略し、
断面＋右上インセットのみを直接計算（断面のみ計算）で表示する。高解像度
ボリューム計算を行わないため起動・焦点操作とも軽い。

終了時に計算・転送時間の計測レポートを標準出力へ表示する。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from patlib.core.grid import Grid, default_grids
from patlib.data import project
from patlib.engine.field_service import FieldService
from patlib.engine.timing import TimingReport
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.physics.focus import focus_phases
from patlib.visualization import multislice

#: 表示・解析領域 [m]: アレイ上方の 160×160×160 mm 立方体
DEFAULT_BOUNDS = ((-0.08, 0.08), (-0.08, 0.08), (0.005, 0.165))

#: 既定アレイ: MA40S4S 16×16、ピッチ 10 mm
DEFAULT_N = 16
DEFAULT_PITCH = 0.010

#: 既定焦点 [m]（片面アレイ）
DEFAULT_FOCUS = (0.0, 0.0, 0.05)

#: 対向アレイの素子面間距離 [m]（表示領域 160 mm を上下で挟む）
OPPOSED_SEPARATION = 0.17

#: アレイ構成の選択肢（--array オプション、ユーザー要望 2026-08-18）
ARRAY_KINDS = ("single", "opposed")

#: 表示モードの選択肢（--view オプション、ユーザー要望 2026-08-21）
VIEW_KINDS = ("volume", "slice")


def build_service(
    timing: TimingReport | None = None,
    array_kind: str = "single",
    low_res: int | None = None,
    high_res: int | None = None,
    project_path: str | Path | None = None,
) -> FieldService:
    """サービスを組み立てる。project_path 指定時はプロジェクト定義（アレイ・媒質・グリッド）."""
    if project_path is not None:
        # プロジェクトのグリッド（縮小環境では 8³/16³ など最適化用に粗い）は表示には使わず、
        # 領域だけ引き継いでデモ既定の表示解像度（低 128³ / 高 384³）を用いる。
        # --low-res / --high-res で変更可（ユーザー指摘 2026-08-22: 表示が粗くなる）
        loaded = project.load(project_path)
        array = loaded.array
        medium = loaded.config.medium
        bounds = loaded.config.grid.bounds
        low, high = default_grids(bounds)
    else:
        if array_kind == "single":
            array = TransducerArray.square_grid(n=DEFAULT_N, pitch=DEFAULT_PITCH)
        elif array_kind == "opposed":
            array = TransducerArray.opposed_pair(
                n=DEFAULT_N, pitch=DEFAULT_PITCH, separation=OPPOSED_SEPARATION
            )
        else:
            raise ValueError(f"未知のアレイ構成です: {array_kind!r}（{', '.join(ARRAY_KINDS)}）")
        medium = Medium()
        low, high = default_grids(DEFAULT_BOUNDS)
        bounds = DEFAULT_BOUNDS
    # --low-res / --high-res: 各軸分割数の上書き（既定 4 倍化に伴う調整口、2026-08-21）
    if low_res is not None:
        low = Grid(bounds=bounds, divisions=(low_res,) * 3)
    if high_res is not None:
        high = Grid(bounds=bounds, divisions=(high_res,) * 3)
    return FieldService(array=array, medium=medium, low_grid=low, high_grid=high, timing=timing)


def project_focus(project_path: str | Path) -> tuple[float, float, float]:
    """プロジェクトの既定焦点: algorithm.params.targets の先頭、無ければグリッド中心."""
    loaded = project.load(project_path)
    targets = loaded.config.algorithm.params.get("targets")
    if targets:
        return tuple(float(v) for v in targets[0])
    return tuple((lo + hi) / 2.0 for lo, hi in loaded.config.grid.bounds)


def default_focus(array_kind: str) -> tuple[float, float, float]:
    """既定焦点: 片面はアレイ上方 50 mm、対向は素子面間の中点."""
    if array_kind == "opposed":
        return (0.0, 0.0, OPPOSED_SEPARATION / 2.0)
    return DEFAULT_FOCUS


def run_bench(
    service: FieldService, repeats: int = 5, focus: tuple[float, float, float] = DEFAULT_FOCUS
) -> None:
    """表示なしの性能計測（design.md §7 + Phase 1 P15 の断面計測）."""
    service.warmup()
    phases = focus_phases(service.array, service.medium, focus)
    rng_offsets = np.linspace(-0.01, 0.01, repeats)
    for dx in rng_offsets:
        focal = (focus[0] + dx, focus[1], focus[2])
        phases = focus_phases(service.array, service.medium, focal)
        service.submit(phases, resolution="low")
        service.process_pending()
    # 断面のみ計算（操作中の応答経路、目標 100 ms 以下。T107）
    for dx in rng_offsets:
        focal = (focus[0] + dx, focus[1], focus[2])
        phases = focus_phases(service.array, service.medium, focal)
        service.submit_slice(phases, normal=(0.0, 0.0, 1.0), origin=focal)
        service.process_pending()
    service.submit(phases, resolution="high")
    service.process_pending()
    print(service.timing.format())


def run_viewer(
    service: FieldService,
    focus: tuple[float, float, float] = DEFAULT_FOCUS,
    view_mode: str = "volume",
    value_range: tuple[float, float] | None = None,
    region_grid: Grid | None = None,
    slices: tuple[str, int] | None = None,
    particle=None,
    paint_out: str | None = None,
) -> None:
    from patlib.visualization.pyvista_view import DisplayInitError, Phase0Viewer

    phases = focus_phases(service.array, service.medium, focus)
    service.warmup()
    service.submit(phases, resolution="low")
    service.process_pending()

    # 計算は別スレッド（worker=True）: 高解像度・領域の計算中も UI が応答し、進捗バーが出る
    viewer = Phase0Viewer(
        service,
        quantity="spl",
        view_mode=view_mode,
        value_range=value_range,  # --spl-range: SPL 表示時のボリューム値域
        value_range_quantity="spl",
        worker=True,
        particle=particle,
        paint_out=paint_out,  # --paint-out: ブラシ領域の出力先
    )
    viewer._focus = focus  # 焦点スライダーの初期値を構成に合わせる
    try:
        viewer.build(interactive=True)
    except DisplayInitError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if region_grid is not None:
        # --region: 部分空間を高解像度で計算し、全体に重畳（完了後に --slices を適用）
        viewer.submit_region("region", region_grid, phases)
        if slices is not None:
            viewer.request_multislice(slices[0], slices[1], region_name="region")
    elif slices is not None:
        viewer.request_multislice(slices[0], slices[1])
    if view_mode == "volume":
        n = service.grid("high").num_points
        print(
            f"高解像度ボリューム（{service.grid('high').divisions}, {n:,} 点）は"
            "バックグラウンドで計算されます（進捗はウィンドウ上部に表示）"
        )
        viewer._request_highres_upgrade()
    try:
        viewer.show()
    finally:
        viewer.close()
        print(service.timing.format())


def run_paint_box(
    service: FieldService,
    box_mm,
    paint_out: Path,
    project_path: str | Path | None = None,
) -> int:
    """直方体 [mm] で囲んだ低解像度ボクセルを座標リストへ出力する（ウィンドウなし）."""
    from patlib.analysis import region_points as rp
    from patlib.visualization.paint import PaintMask

    lo = tuple(v * 1e-3 for v in box_mm[0::2])
    hi = tuple(v * 1e-3 for v in box_mm[1::2])
    mask = PaintMask(service.grid("low"))
    try:
        count = mask.set_box(lo, hi)
        region = rp.from_paint(
            mask, source_project=None if project_path is None else str(project_path)
        )
    except ValueError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1
    json_path = Path(paint_out).with_suffix(".json")
    csv_path = Path(paint_out).with_suffix(".csv")
    rp.write_json(region, json_path)
    rp.write_csv(region, csv_path)
    print(f"直方体領域 {count} 点を出力: {json_path}, {csv_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="patlib Phase 0/1 検証デモ")
    parser.add_argument(
        "--bench", action="store_true", help="表示なしの性能計測モード（ヘッドレス可）"
    )
    parser.add_argument("--repeats", type=int, default=5, help="ベンチマークの反復回数")
    parser.add_argument(
        "--array",
        choices=ARRAY_KINDS,
        default="single",
        help="アレイ構成: single（片面 16×16）/ opposed（対向 16×16×2、定在波トラップ）",
    )
    parser.add_argument(
        "--view",
        choices=VIEW_KINDS,
        default="volume",
        help="表示モード: volume（3D + 断面）/ slice（断面のみ。3D 表現なし・軽量）",
    )
    parser.add_argument(
        "--low-res",
        type=int,
        default=None,
        help="低解像度ボリュームの各軸分割数（既定 128。CPU が重い場合は 32 等へ）",
    )
    parser.add_argument(
        "--high-res",
        type=int,
        default=None,
        help="高解像度ボリュームの各軸分割数（既定 384。CPU が重い場合は 96 等へ）",
    )
    parser.add_argument(
        "--spl-range",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        default=None,
        help="3D ボリュームで表示する SPL の範囲 [dB]（範囲外は透明。例: --spl-range 140 160）",
    )
    parser.add_argument(
        "--region",
        type=float,
        nargs=6,
        metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"),
        default=None,
        help="部分空間 [mm] を高解像度で計算して重畳表示（例: --region -20 20 -20 20 70 100）",
    )
    parser.add_argument(
        "--region-res",
        type=int,
        default=128,
        help="部分空間の各軸分割数（既定 128）",
    )
    parser.add_argument(
        "--slices",
        nargs=2,
        metavar=("AXIS", "N"),
        default=None,
        help="軸平行の断面を N 枚並置表示（例: --slices z 5。--region があれば領域を対象）",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=None,
        help="project.yaml からアレイ・媒質・グリッド・粒子を読み込んで起動（縮小環境など）",
    )
    parser.add_argument(
        "--paint-out",
        type=Path,
        default=None,
        help="ブラシで塗った領域の出力先（.json。同名 .csv も出力）",
    )
    parser.add_argument(
        "--paint-box",
        type=float,
        nargs=6,
        metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"),
        default=None,
        help="直方体 [mm] で領域を囲んで出力し、ウィンドウは開かない（--paint-out 必須。"
        "GUI の box 囲みで表示される数値をそのまま貼って再現できる）",
    )
    args = parser.parse_args(argv)
    if args.paint_box is not None:
        x0, x1, y0, y1, z0, z1 = args.paint_box
        if not (x0 < x1 and y0 < y1 and z0 < z1):
            parser.error("--paint-box は各軸で min < max が必要です")
        if args.paint_out is None:
            parser.error("--paint-box には --paint-out（出力先）が必要です")
    value_range = None
    if args.spl_range is not None:
        lo, hi = args.spl_range
        if not lo < hi:
            parser.error(f"--spl-range は LO < HI が必要です: {lo:g} {hi:g}")
        value_range = (lo, hi)
    region_grid = None
    if args.region is not None:
        x0, x1, y0, y1, z0, z1 = (v * 1e-3 for v in args.region)
        try:
            region_grid = Grid(
                bounds=((x0, x1), (y0, y1), (z0, z1)), divisions=(args.region_res,) * 3
            )
        except ValueError as exc:
            parser.error(f"--region が不正です: {exc}")
    slices = None
    if args.slices is not None:
        axis, count = args.slices
        try:
            count = int(count)
            multislice._validate(axis, count)
        except ValueError as exc:
            parser.error(f"--slices が不正です: {exc}")
        slices = (axis, count)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    particle = None
    try:
        service = build_service(
            array_kind=args.array,
            low_res=args.low_res,
            high_res=args.high_res,
            project_path=args.project,
        )
        if args.project is not None:
            focus = project_focus(args.project)
            particle = project.load(args.project).config.particle
        else:
            focus = default_focus(args.array)
    except (FileNotFoundError, ValueError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1
    if args.paint_box is not None:
        return run_paint_box(service, args.paint_box, args.paint_out, args.project)
    if args.bench:
        run_bench(service, repeats=args.repeats, focus=focus)
    else:
        run_viewer(
            service,
            focus=focus,
            view_mode=args.view,
            value_range=value_range,
            region_grid=region_grid,
            slices=slices,
            particle=particle,
            paint_out=None if args.paint_out is None else str(args.paint_out),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
