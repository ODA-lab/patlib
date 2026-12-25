"""PyVista 表示層（design.md §3、specification.md §5.4）.

独立ウィンドウでのボリューム表示・任意面断面・等値面・マウスプローブ・
焦点スライダーを提供する。物理計算はここに書かない。受け取るのは
engine 層からの NumPy 配列（FieldResult）とグリッド定義のみ。

表示座標は mm（表示層のみの単位変換、specification.md §14）。
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.interpolate import RegularGridInterpolator

from patlib.core import units
from patlib.core.grid import Grid, GridMemoryError
from patlib.engine.field_service import FieldResult, FieldService, ProgressEvent, SliceResult
from patlib.engine.quantities import (
    PHYSICS_QUANTITIES,
    QUANTITIES,
    QuantityService,
    scalar_field,
)
from patlib.engine.worker import ComputeWorker
from patlib.models.particle import Particle
from patlib.physics.focus import focus_phases
from patlib.visualization import multislice
from patlib.visualization.paint import PaintMask, plane_axis

# ウィンドウ内オーバーレイは VTK 既定フォントで描画できる ASCII のみを使う
_QUANTITY_LABELS = {
    "spl": "SPL [dB]",
    "rms": "RMS pressure [Pa]",
    "instantaneous": "Instantaneous [Pa]",
    "phase": "Phase [rad]",
    "gorkov": "Gor'kov U [J]",
    "u_eff": "U_eff [J]",
    "force_mag": "|F| [N]",
    "levitation_margin": "Levitation margin Fz/mg",
}

#: 左上ボタン列の横ピッチ [px]（ラベルが重ならない幅）
_BUTTON_PITCH = 84

#: 物理量ボタンの短縮ラベル（ASCII・8 文字以内）
_QUANTITY_SHORT = {
    "spl": "spl",
    "rms": "rms",
    "instantaneous": "inst",
    "phase": "phase",
    "gorkov": "gorkov",
    "u_eff": "u_eff",
    "force_mag": "|F|",
    "levitation_margin": "Fz/mg",
}

#: 右上インセットの配置（正規化ビューポート: 左下 x, 左下 y, 幅, 高さ）
_INSET_RECT = (0.70, 0.66, 0.28, 0.32)

#: 浮揚領域のカラーリング指標（specification.md §5.4）
_LEVITATION_COLORINGS = ("margin", "depth")

#: 表示モード: volume（3D + 断面）/ slice（断面のみ。3D 表現なし、ユーザー要望 2026-08-21）
VIEW_MODES = ("volume", "slice")


def range_opacity(
    field_min: float, field_max: float, lo: float, hi: float, n: int = 256
) -> tuple[tuple[float, float], np.ndarray]:
    """表示値域 [lo, hi] の外を完全透明にする不透明度伝達関数を作る.

    戻り値は (clim, opacity)。clim はデータ範囲と指定値域の両方を含む区間で、
    opacity は clim を n 等分した各レベルの不透明度（範囲内は値に比例して
    0.15→1.0 のランプ、範囲外は 0）。
    """
    clim = (min(float(field_min), float(lo)), max(float(field_max), float(hi)))
    levels = np.linspace(clim[0], clim[1], n)
    inside = (levels >= lo) & (levels <= hi)
    ramp = 0.15 + 0.85 * (levels - lo) / max(hi - lo, 1e-12)
    opacity = np.where(inside, ramp, 0.0)
    return clim, opacity


def _validate_value_range(value_range) -> tuple[float, float] | None:
    if value_range is None:
        return None
    try:
        lo, hi = (float(v) for v in value_range)
    except (TypeError, ValueError):
        raise ValueError(f"表示値域は (下限, 上限) の 2 値が必要です: {value_range!r}") from None
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi:
        raise ValueError(f"表示値域は 下限 < 上限 の有限値が必要です: ({lo}, {hi})")
    return (lo, hi)


def _main_scalar_bar_args(title: str) -> dict:
    """主表示物理量のカラーバー配置（中央下。右列のスライダー・プローブ表示を避ける）."""
    return {
        "title": title,
        "position_x": 0.36,
        "position_y": 0.02,
        "width": 0.38,
        "height": 0.05,
    }


class DisplayInitError(RuntimeError):
    """表示の初期化失敗（ヘッドレス環境等、design.md §5）."""


def probe_in_field(field: np.ndarray, grid: Grid, xyz: tuple) -> float | None:
    """観測点 xyz [m] の値を近傍格子から線形補間して返す。グリッド外は None."""
    x_ax, y_ax, z_ax = grid.axes()
    interp = RegularGridInterpolator(
        (z_ax, y_ax, x_ax), field, method="linear", bounds_error=False, fill_value=np.nan
    )
    value = float(interp((xyz[2], xyz[1], xyz[0])))
    return None if np.isnan(value) else value


def probe_value(result: FieldResult, quantity: str, xyz: tuple) -> float | None:
    """音圧派生量のプローブ読み値（Phase 0 互換 API）."""
    return probe_in_field(scalar_field(result, quantity), result.grid, xyz)


def field_to_image_data(
    field: np.ndarray, grid: Grid, extra: dict[str, np.ndarray] | None = None
) -> pv.ImageData:
    """スカラー場 (Nz, Ny, Nx) を PyVista ImageData（座標 mm）へ変換する."""
    nx, ny, nz = grid.divisions
    (x0, _), (y0, _), (z0, _) = grid.bounds
    spacing = tuple(
        units.m_to_mm((hi - lo) / (n - 1)) if n > 1 else 1.0
        for (lo, hi), n in zip(grid.bounds, grid.divisions, strict=True)
    )
    image = pv.ImageData(
        dimensions=(nx, ny, nz),
        origin=(units.m_to_mm(x0), units.m_to_mm(y0), units.m_to_mm(z0)),
        spacing=spacing,
    )
    # (Nz, Ny, Nx) の C 順 ravel は x が最速で VTK の点順序と一致する
    image.point_data["value"] = field.ravel().astype(np.float32)
    for name, values in (extra or {}).items():
        image.point_data[name] = values.ravel().astype(np.float32)
    image.point_data.active_scalars_name = "value"
    return image


def to_image_data(result: FieldResult, quantity: str) -> pv.ImageData:
    """FieldResult を PyVista ImageData（座標 mm）へ変換する（音圧派生量のみ）."""
    return field_to_image_data(scalar_field(result, quantity), result.grid)


def _slice_image_to_mesh(s: multislice.SliceImage) -> pv.ImageData:
    """軸平行断面 SliceImage を 3D 空間上の 1 層 ImageData（座標 mm）にする.

    点順序は x → y → z の順に最速で、SliceImage.image (rows, cols) の C 順 ravel と一致する
    （x 断面: 列 y・行 z、y 断面: 列 x・行 z、z 断面: 列 x・行 y）。
    """
    n_rows, n_cols = s.image.shape
    c0, c1, r0, r1 = (units.m_to_mm(v) for v in s.extent)
    d_col = (c1 - c0) / (n_cols - 1) if n_cols > 1 else 1.0
    d_row = (r1 - r0) / (n_rows - 1) if n_rows > 1 else 1.0
    pos = units.m_to_mm(s.position)
    if s.axis == "x":
        dims, origin, spacing = (1, n_cols, n_rows), (pos, c0, r0), (1.0, d_col, d_row)
    elif s.axis == "y":
        dims, origin, spacing = (n_cols, 1, n_rows), (c0, pos, r0), (d_col, 1.0, d_row)
    else:
        dims, origin, spacing = (n_cols, n_rows, 1), (c0, r0, pos), (d_col, d_row, 1.0)
    mesh = pv.ImageData(dimensions=dims, origin=origin, spacing=spacing)
    mesh.point_data["value"] = s.image.ravel().astype(np.float32)
    return mesh


class Phase0Viewer:
    """Phase 0 検証用の独立可視化ウィンドウ."""

    def __init__(
        self,
        service: FieldService,
        quantity: str = "spl",
        off_screen: bool = False,
        particle: Particle | None = None,
        view_mode: str = "volume",
        value_range: tuple[float, float] | None = None,
        value_range_quantity: str = "spl",
        worker: bool = False,
        paint_out: str | None = None,
    ) -> None:
        if quantity not in QUANTITIES:
            raise ValueError(f"未知の表示物理量です: {quantity!r}（{', '.join(QUANTITIES)}）")
        if view_mode not in VIEW_MODES:
            raise ValueError(f"未知の表示モードです: {view_mode!r}（{', '.join(VIEW_MODES)}）")
        if value_range_quantity not in QUANTITIES:
            raise ValueError(f"未知の表示物理量です: {value_range_quantity!r}")
        self.service = service
        self.quantity = quantity
        self.off_screen = off_screen
        #: slice のとき 3D 表現（ボリューム・等値面・浮揚包絡面）を描画しない
        self.view_mode = view_mode
        #: 3D ボリュームの表示値域（範囲外は透明。value_range_quantity 表示時のみ適用）
        self.value_range = _validate_value_range(value_range)
        self.value_range_quantity = value_range_quantity
        #: 物理派生量・浮揚領域の一元導出（表示層は物理式を持たない）
        self.quantities = QuantityService(
            service.array, service.medium, precision=service.precision, particle=particle
        )
        self._plotter: pv.Plotter | None = None
        self._volume_actor = None
        self._slice_actor = None
        self._contour_actor = None
        self._probe_text = None
        self._focus = self._initial_focus()
        self._interactive = False
        #: 断面インセット（右上の 2D 分布表示）関連
        self.current_image: pv.ImageData | None = None
        self.inset_widget = None
        self._mini_plotter: pv.Plotter | None = None
        self._inset_gravity_actor = None
        self._inset_gravity_text = None
        self._last_plane: tuple | None = None
        #: 既定の断面法線 = アレイの音軸（素子法線の平均が最大の軸）。縦置き（法線 z）なら
        #: 従来どおり XY 断面、横置き（法線 x）なら YZ 断面になり、どちらも「トラップを
        #: 正面から見た断面」を初期表示する（ユーザー要望 2026-09-28: 横置きで z を縦軸に）
        self._default_normal: tuple[float, float, float] = self._array_axis_normal()
        #: 断面の向き切替（X/Y/Z ボタン）と平行移動スライダー
        self.axis_buttons: list = []
        #: 左上ボタン列（ウィンドウリサイズ時に再配置する）: (widget, label_actor, 列番号)
        self._anchored_buttons: list[tuple] = []
        self._plane_widget = None
        self.slice_slider = None
        self._updating_slider = False
        #: アレイ素子の表示アクター
        self.array_actor = None
        #: 等値面の閾値（最大値レンジに対する比率、T105）
        self.iso_fraction = 0.8
        self.iso_slider = None
        #: 浮揚領域フィルタ（specification.md §5.4、design.md §2.4）
        self.levitation_on = False
        self.levitation_beta = 1.0
        self.levitation_delta = 0.05
        self.levitation_coloring = "margin"
        self.levitation_note: str | None = None
        self.levitation_button = None
        self._levitation_actor = None
        self._levitation_text_actor = None
        #: 物理量切替ボタンのラベルアクター
        self._quantity_text_actor = None
        #: 部分空間（領域）の重畳表示（subvolume-analysis design §2.4）
        self.region_actors: dict[str, object] = {}
        self._region_results: dict[str, FieldResult] = {}
        #: 進捗バー・告知（design §2.3・§5。VTK 既定フォントの制約で ASCII）
        self.progress_note: str | None = None
        self.notice: str | None = None
        self._progress_actor = None
        self._notice_actor = None
        #: 断面ブラシ（optimization-loop design §2.2）: 塗りは全体 Grid（低解像度）のボクセル単位
        self.paint = PaintMask(service.grid("low"))
        self.paint_on = False
        self.paint_out = paint_out
        self.paint_button = None
        self._paint_actor = None
        #: 直方体囲み（design §2.2 更新 2026-09-01）: ドラッグ可能なボックスウィジェット
        self.box_on = False
        self.box_button = None
        #: 右上インセット上での塗り・プローブ（design §2.2 更新 2026-09-01）
        #: 描画に使った平行投影カメラ (焦点, 面内右, 面内上, 半幅, 半高) [mm]
        self._inset_view: tuple | None = None
        self._inset_paint_actor = None
        self._last_inset_args: tuple | None = None
        #: インセット内で押した左ドラッグ（塗りに専有し、3D カメラ操作へは渡さない）
        self._inset_dragging = False
        self._inset_last_paint_mm: np.ndarray | None = None
        self._inset_observer_tags: dict[str, int] = {}
        #: 直近のプローブ表示文字列（オーバーレイと同内容）
        self.last_probe_text: str | None = None
        #: 複数スライス並置（design §2.4）: 3D 積層アクターと 2D ギャラリーウィンドウ
        self.multislice_actors: list = []
        self.gallery: pv.Plotter | None = None
        self._pending_multislice: tuple[str, int, str | None] | None = None
        #: 計算スレッド（worker=True）。描画は UI スレッドのみ。結果は tick() のイベント経由
        self.worker: ComputeWorker | None = None
        if worker:
            self.worker = ComputeWorker(service)
            self.worker.start()
        else:
            service.subscribe(self._on_result)
            service.subscribe_slice(self._on_slice_result)
            service.subscribe_region(self._on_region_result)
            service.on_progress = self._on_progress_event

    def _array_axis_normal(self) -> tuple[float, float, float]:
        """アレイの音軸（素子法線の絶対値平均が最大の軸）を単位ベクトルで返す.

        対向アレイのように法線が打ち消し合う構成でも軸が取れるよう、平均は絶対値で取る。
        法線が取れない場合は従来の +z を返す。
        """
        try:
            normals = np.abs(self.service.array.normals()).mean(axis=0)
        except Exception:  # noqa: BLE001 -- 表示既定の決定に失敗しても致命ではない
            return (0.0, 0.0, 1.0)
        if not np.isfinite(normals).all() or normals.max() <= 0.0:
            return (0.0, 0.0, 1.0)
        axis = int(np.argmax(normals))
        unit = [0.0, 0.0, 0.0]
        unit[axis] = 1.0
        return tuple(unit)

    def _initial_focus(self) -> tuple[float, float, float]:
        """初期焦点はグリッド中心（SI）."""
        return tuple((lo + hi) / 2.0 for lo, hi in self.service.grid("low").bounds)

    # ---- 構築 ----

    def build(self, interactive: bool = True) -> None:
        """ウィンドウとシーンを構築する。表示初期化失敗は DisplayInitError."""
        self._interactive = interactive
        try:
            self._plotter = pv.Plotter(
                off_screen=self.off_screen, title="patlib Phase 0 — Volume Window"
            )
        except Exception as exc:  # ヘッドレス等（design.md §5）
            raise DisplayInitError(
                "表示の初期化に失敗しました。ディスプレイのない環境では"
                " --bench（計算ベンチマークモード）を使用してください。"
            ) from exc
        self._plotter.add_axes()
        self._add_array_actor()
        result = self.service.current()
        if result is not None:
            self._rebuild_scene(result)
        # 3D ビューの軸とスケール（mm 目盛。アレイ・音場を含む全体に付く）
        self._plotter.show_bounds(
            xtitle="x [mm]",
            ytitle="y [mm]",
            ztitle="z [mm]",
            grid="back",
            location="outer",
            ticks="outside",
            font_size=10,
        )
        if interactive:
            self._add_widgets()

    def _add_array_actor(self) -> None:
        """アレイ素子を実寸の円板で描画し、駆動位相で色分けする.

        glyph は形状の +x 軸を法線ベクトルに揃えるため、円板は x 法線で
        生成する（+z 法線で作ると面が 90° 倒れる）。
        """
        array = self.service.array
        cloud = pv.PolyData(array.positions() * 1e3)  # m → mm
        cloud["normals"] = array.normals()
        phases = self.service.last_phases
        if phases is None:
            phases = array.phases()
        # 表示用に [-π, π) へ正規化（内部の位相は wrap しない）
        cloud["phase"] = np.mod(np.asarray(phases, dtype=float) + np.pi, 2.0 * np.pi) - np.pi
        radius_mm = float(array.radii().mean()) * 1e3
        disc = pv.Disc(inner=0.0, outer=radius_mm, c_res=24, normal=(1.0, 0.0, 0.0))
        self._array_glyphs = cloud.glyph(orient="normals", scale=False, geom=disc)
        self.array_actor = self._plotter.add_mesh(
            self._array_glyphs,
            scalars="phase",
            cmap="twilight",  # 循環カラーマップ（-π と π が同色）
            clim=(-np.pi, np.pi),
            scalar_bar_args={
                "title": "phase [rad]",
                "vertical": True,
                "position_x": 0.03,
                "position_y": 0.42,
                "width": 0.04,
                "height": 0.30,
            },
        )

    def _remove_main_scalar_bars(self) -> None:
        """表示物理量のカラーバーを取り除く（切替のたびに積み重なって文字が重なるのを防ぐ）."""
        if self._plotter is None:
            return
        main_titles = {v.split("  range")[0] for v in _QUANTITY_LABELS.values()}
        for title in list(self._plotter.scalar_bars.keys()):
            if title.split("  range")[0] in main_titles:
                with contextlib.suppress(Exception):
                    self._plotter.remove_scalar_bar(title)

    def _refresh_array_actor(self) -> None:
        """駆動位相の変化に合わせてアレイ円板の色を更新する."""
        if self.array_actor is not None:
            self._plotter.remove_actor(self.array_actor)
        self._add_array_actor()

    def _rebuild_scene(self, result: FieldResult) -> None:
        plotter = self._plotter
        field = self.quantities.scalar(result, self.quantity)
        image = field_to_image_data(field, result.grid)
        self.current_image = image
        label = _QUANTITY_LABELS[self.quantity]
        for actor in (self._volume_actor, self._slice_actor, self._contour_actor):
            if actor is not None:
                plotter.remove_actor(actor)
        self._volume_actor = None
        self._contour_actor = None
        self._remove_main_scalar_bars()
        if self.view_mode == "volume":
            volume_kwargs: dict = {"opacity": "sigmoid"}
            if self.value_range is not None and self.quantity == self.value_range_quantity:
                # 指定値域のボクセルのみ描画（範囲外は完全透明、--spl-range）
                lo, hi = self.value_range
                clim, opacity = range_opacity(float(field.min()), float(field.max()), lo, hi)
                # PyVista のカスタム不透明度配列は 0〜255（n_colors）スケールで解釈される
                volume_kwargs = {"opacity": opacity * 255.0, "clim": clim}
                label = f"{label}  range {lo:g}-{hi:g}"
            self._volume_actor = plotter.add_volume(
                image,
                scalars="value",
                cmap="viridis",
                scalar_bar_args=_main_scalar_bar_args(label),
                **volume_kwargs,
            )
        # 断面（非対話時は中央 XY 面。対話時は plane widget で任意法線）
        if self._interactive:
            latest = self.service.current_slice()
            if self.view_mode == "slice" and latest is not None and not latest.is_empty:
                # slice モードは直接計算の断面を正とし、物理量切替にも追従させる
                self._on_slice_result(latest)
            else:
                self._refresh_slice()  # 現在の plane 位置で断面と右上インセットを追従更新
        else:
            sliced = image.slice(normal=self._default_normal, origin=image.center)
            if sliced.n_points:
                self._slice_actor = plotter.add_mesh(
                    sliced, cmap="viridis", **self._slice_bar_kwargs()
                )
        self._refresh_contour()
        self._update_levitation()
        self._refresh_regions()

    # ---- 計算要求（同期 / ワーカー経由を切り替える） ----

    def _submit_volume(self, phases: np.ndarray, resolution: str) -> None:
        if self.worker is not None:
            self.worker.submit(phases, resolution)
        else:
            self.service.submit(phases, resolution=resolution)
            self.service.process_pending()

    def _submit_slice_request(self, phases: np.ndarray, normal, origin_m) -> None:
        if self.worker is not None:
            self.worker.submit_slice(phases, normal, origin_m)
        else:
            self.service.submit_slice(phases, normal, origin_m)
            self.service.process_pending()

    def submit_region(self, name: str, grid: Grid, phases: np.ndarray | None = None) -> None:
        """部分空間の計算を要求する。上限超過は告知して例外にしない（design §5）."""
        if phases is None:
            phases = self.service.last_phases
        if phases is None:
            phases = focus_phases(self.service.array, self.service.medium, self._focus)
        try:
            if self.worker is not None:
                self.worker.submit_region(name, phases, grid)
            else:
                self.service.submit_region(name, phases, grid)
                self.service.process_pending()
        except GridMemoryError as exc:
            self._set_notice(f"region '{name}' too large: {grid.divisions} (see log)")
            import logging

            logging.getLogger(__name__).warning("領域 %s は上限超過: %s", name, exc)

    # ---- 領域の重畳表示 ----

    #: 領域に対する物理派生量（Gor'kov 等）で進捗表示を出す点数の閾値（design §2.4）
    PHYSICS_PROGRESS_POINTS = 64**3

    def _on_region_result(self, name: str, result: FieldResult) -> None:
        """領域結果の完了通知: 領域ボリュームを全体表示に重ねる（slice モードでは描画しない）."""
        self._region_results[name] = result
        if self._plotter is None:
            return
        self._draw_region(name, result)
        pending = self._pending_multislice
        if pending is not None and pending[2] == name:
            self._pending_multislice = None
            self.show_multislice(pending[0], pending[1], region_name=name)
        self._plotter.render()

    def _region_scalar(self, name: str, result: FieldResult) -> np.ndarray:
        """領域結果の表示物理量。物理派生量で大きい領域は進捗表示を出してから計算する."""
        heavy = (
            self.quantity in PHYSICS_QUANTITIES
            and result.grid.num_points > self.PHYSICS_PROGRESS_POINTS
        )
        if heavy:
            self._set_progress(f"computing {self.quantity} for region '{name}' ...")
        try:
            return self.quantities.scalar(result, self.quantity)
        finally:
            if heavy:
                self._set_progress(None)

    def _draw_region(self, name: str, result: FieldResult) -> None:
        plotter = self._plotter
        old = self.region_actors.pop(name, None)
        if old is not None:
            plotter.remove_actor(old)
        if self.view_mode != "volume":
            return
        field = self._region_scalar(name, result)
        image = field_to_image_data(field, result.grid)
        kwargs: dict = {"opacity": "sigmoid"}
        if self.current_image is not None:
            kwargs["clim"] = self.current_image.get_data_range("value")
        if self.value_range is not None and self.quantity == self.value_range_quantity:
            lo, hi = self.value_range
            clim, opacity = range_opacity(float(field.min()), float(field.max()), lo, hi)
            kwargs = {"opacity": opacity * 255.0, "clim": clim}
        self.region_actors[name] = plotter.add_volume(
            image, scalars="value", cmap="viridis", show_scalar_bar=False, **kwargs
        )

    def _refresh_regions(self) -> None:
        """表示物理量・値域の変更に合わせて領域ボリュームを作り直す."""
        for name, result in list(self._region_results.items()):
            self._draw_region(name, result)

    # ---- 断面ブラシ（optimization-loop design §2.2・§2.3） ----

    def set_paint_mode(self, on: bool) -> None:
        """ブラシ ON/OFF。ON のあいだ左クリックはプローブではなく塗りになる."""
        self.paint_on = bool(on)
        if self._plotter is not None:
            self._plotter.render()

    def set_brush_radius(self, radius_mm: float) -> None:
        self.paint.radius = float(radius_mm) * 1e-3

    def paint_at(self, position_mm, erase: bool = False) -> int:
        """現在の切断面上の点 position_mm を中心に塗る（任意法線面では告知して塗らない）."""
        normal = self._last_plane[0] if self._last_plane is not None else self._default_normal
        if not self.paint.can_paint(normal):
            self._set_notice("painting requires an axis-aligned slice (use slice X/Y/Z)")
            return 0
        point_m = tuple(float(v) * 1e-3 for v in position_mm)
        changed = self.paint.paint(normal, point_m, erase=erase)
        self._refresh_paint_actor()
        return changed

    def undo_paint(self) -> bool:
        done = self.paint.undo()
        self._refresh_paint_actor()
        return done

    def clear_paint(self) -> None:
        self.paint.clear()
        self._refresh_paint_actor()

    def set_box_mode(self, on: bool) -> None:
        """直方体囲み ON/OFF。ON で 3D 内にドラッグ可能な直方体ウィジェットを表示する.

        OFF にしてもウィジェットが消えるだけで選択は保持される（export に含まれる）。
        """
        self.box_on = bool(on)
        if self._plotter is None:
            return
        if on:
            fx, fy, fz = (v * 1e3 for v in self._focus)
            half = 5.0  # 初期は焦点まわり 10 mm 立方 [mm]
            with contextlib.suppress(Exception):
                self._plotter.add_box_widget(
                    self._on_box_widget,
                    bounds=(fx - half, fx + half, fy - half, fy + half, fz - half, fz + half),
                    rotation_enabled=False,
                )
        else:
            with contextlib.suppress(Exception):
                self._plotter.clear_box_widgets()
            if self.paint.box_bounds is not None:
                self._set_notice("box widget hidden (selection kept; export includes it)")
        self._plotter.render()

    def _on_box_widget(self, box) -> None:
        """PyVista ボックスウィジェットのコールバック（box は PolyData、単位 mm）."""
        self._on_box_bounds(tuple(box.bounds))

    def _on_box_bounds(self, bounds_mm) -> None:
        """直方体範囲 [mm]（xmin, xmax, ymin, ymax, zmin, zmax）で選択を更新する."""
        x0, x1, y0, y1, z0, z1 = (float(v) for v in bounds_mm)
        try:
            n = self.paint.set_box(
                (x0 * 1e-3, y0 * 1e-3, z0 * 1e-3), (x1 * 1e-3, y1 * 1e-3, z1 * 1e-3)
            )
        except ValueError:
            self._set_notice("box bounds invalid (min < max required)")
            return
        self._set_notice(
            f"box x[{x0:.1f},{x1:.1f}] y[{y0:.1f},{y1:.1f}] z[{z0:.1f},{z1:.1f}] mm: {n} voxels"
        )
        self._refresh_paint_actor()

    def _refresh_paint_actor(self) -> None:
        """塗られたボクセル中心を 3D 点群で表示する."""
        if self._plotter is None:
            return
        if self._paint_actor is not None:
            self._plotter.remove_actor(self._paint_actor)
            self._paint_actor = None
        if self.paint.count:
            cloud = pv.PolyData(self.paint.points() * 1e3)
            self._paint_actor = self._plotter.add_mesh(
                cloud,
                color="magenta",
                point_size=9,
                render_points_as_spheres=True,
                opacity=0.8,
                name="paint_region",
            )
        self._refresh_inset()  # 右上インセットの重畳も更新（断面上の選択を再投影）
        self._plotter.render()

    def export_paint(self, path: str | None = None) -> tuple[Path, Path] | None:
        """塗り領域を JSON と CSV に出力する。空なら告知して None."""
        from patlib.analysis import region_points as rp

        if self.paint.count == 0:
            self._set_notice("nothing painted: turn on paint and click on the slice")
            return None
        target = Path(path or self.paint_out or "paint_region.json")
        try:
            region = rp.from_paint(self.paint)
        except ValueError:
            self._set_notice(f"export failed: {self.paint.count} points exceeds limit 100000")
            return None
        json_path = target.with_suffix(".json")
        csv_path = target.with_suffix(".csv")
        rp.write_json(region, json_path)
        rp.write_csv(region, csv_path)
        self._set_notice(f"saved {region.count} points: {json_path.name}, {csv_path.name}")
        return json_path, csv_path

    # ---- 複数スライス並置（design §2.4） ----

    def request_multislice(self, axis: str, count: int, region_name: str | None = None) -> None:
        """領域結果が届いたら複数スライスを表示する（到着前の予約）。全体対象なら即時表示."""
        multislice._validate(axis, count)
        if region_name is None or region_name in self._region_results:
            self.show_multislice(axis, count, region_name=region_name)
        else:
            self._pending_multislice = (axis, count, region_name)

    def show_multislice(
        self, axis: str, count: int, region_name: str | None = None, gallery: bool = True
    ) -> list[multislice.SliceImage]:
        """軸平行の等間隔断面を count 枚切り出し、3D に積層表示し 2D ギャラリーを開く."""
        if region_name is None:
            result = self.service.current()
            source = "volume"
        else:
            result = self._region_results.get(region_name)
            source = f"region '{region_name}'"
        if result is None:
            raise ValueError(f"複数スライスの対象がありません: {source}")
        field = (
            self.quantities.scalar(result, self.quantity)
            if region_name is None
            else self._region_scalar(region_name, result)
        )
        slices = multislice.extract_slices(field, result.grid, axis, count)
        self.clear_multislice()
        plotter = self._plotter
        if plotter is None:
            return slices
        clim = (float(field.min()), float(field.max()))
        for s in slices:
            mesh = _slice_image_to_mesh(s)  # 格子値をそのまま平面に載せる（端の位置でも確実）
            self.multislice_actors.append(
                plotter.add_mesh(
                    mesh, cmap="viridis", clim=clim, opacity=0.7, show_scalar_bar=False
                )
            )
        if gallery:
            self._open_gallery(slices, clim, source)
        plotter.render()
        return slices

    def clear_multislice(self) -> None:
        if self._plotter is not None:
            for actor in self.multislice_actors:
                self._plotter.remove_actor(actor)
        self.multislice_actors = []

    def _open_gallery(self, slices, clim, source: str) -> None:
        """2D ギャラリー（別ウィンドウ、格子配置、共通カラースケール、位置ラベル）."""
        if self.gallery is not None:
            self.gallery.close()
        rows, cols = multislice.gallery_shape(len(slices))
        self.gallery = pv.Plotter(
            shape=(rows, cols),
            off_screen=self.off_screen,
            window_size=(320 * cols, 320 * rows),
            title=f"patlib multi-slice ({source}, {_QUANTITY_LABELS[self.quantity]})",
        )
        for i, s in enumerate(slices):
            self.gallery.subplot(i // cols, i % cols)
            n_rows, n_cols = s.image.shape
            c0, c1, r0, r1 = (units.m_to_mm(v) for v in s.extent)
            img2d = pv.ImageData(
                dimensions=(n_cols, n_rows, 1),
                origin=(c0, r0, 0.0),
                spacing=(
                    (c1 - c0) / (n_cols - 1) if n_cols > 1 else 1.0,
                    (r1 - r0) / (n_rows - 1) if n_rows > 1 else 1.0,
                    1.0,
                ),
            )
            img2d.point_data["value"] = s.image.ravel().astype(np.float32)
            self.gallery.add_mesh(
                img2d,
                scalars="value",
                cmap="viridis",
                clim=clim,
                show_scalar_bar=(i == 0),
                scalar_bar_args={"title": _QUANTITY_LABELS[self.quantity]},
            )
            self.gallery.add_text(
                f"{s.axis} = {units.m_to_mm(s.position):.1f} mm  ({s.col_axis}-{s.row_axis})",
                font_size=8,
            )
            self.gallery.view_xy()
        if not self.off_screen:
            self.gallery.show(interactive_update=True)

    # ---- 進捗・告知 ----

    def _on_progress_event(self, event: ProgressEvent) -> None:
        """進捗イベント（started/chunk/interrupted/finished/failed）を進捗バー・告知へ反映する."""
        if event.kind == "failed":
            self._set_progress(None)
            self._set_notice(f"computation failed ({event.label}, see log)")
            import logging

            logging.getLogger(__name__).warning("計算 %s が失敗: %s", event.label, event.message)
            return
        if event.kind in ("finished", "interrupted"):
            self._set_progress(None)
            return
        if event.label == "slice":
            return  # 断面は数秒以内のため進捗バーを出さない
        total = max(event.total, 1)
        percent = int(100 * event.done / total)
        bar = "#" * (percent // 5) + "-" * (20 - percent // 5)
        remaining = (
            event.elapsed_s * (total - event.done) / event.done if event.done > 0 else float("nan")
        )
        rem_text = f"~{remaining:.0f}s left" if event.done > 0 else "estimating"
        self._set_progress(
            f"computing {event.label} [{bar}] {percent}% ({event.done}/{total})"
            f"  {event.elapsed_s:.0f}s elapsed, {rem_text}"
        )

    def _set_progress(self, text: str | None) -> None:
        self.progress_note = text
        if self._plotter is None:
            return
        if self._progress_actor is not None:
            self._plotter.remove_actor(self._progress_actor)
            self._progress_actor = None
        if text is not None:
            self._progress_actor = self._plotter.add_text(
                text, position=(0.40, 0.965), viewport=True, font_size=10, color="orange"
            )
        self._plotter.render()

    def _set_notice(self, text: str | None) -> None:
        self.notice = text
        if self._plotter is None:
            return
        if self._notice_actor is not None:
            self._plotter.remove_actor(self._notice_actor)
            self._notice_actor = None
        if text is not None:
            self._notice_actor = self._plotter.add_text(
                text, position=(0.40, 0.93), viewport=True, font_size=10, color="red"
            )
        self._plotter.render()

    def tick(self) -> None:
        """UI タイマー刻み: ワーカーのイベント消費と高解像度化（design §2.3）."""
        if self.worker is not None:
            for event in self.worker.poll():
                self._on_progress_event(event)
                if event.kind != "finished" or self._plotter is None:
                    continue
                if event.label in ("low", "high"):
                    result = self.service.current()
                    if result is not None:
                        self._on_result(result)
                elif event.label == "slice":
                    latest = self.service.current_slice()
                    if latest is not None:
                        self._on_slice_result(latest)
                elif event.label.startswith("region:"):
                    name = event.label.split(":", 1)[1]
                    result = self.service.current_region(name)
                    if result is not None:
                        self._on_region_result(name, result)
        if self.gallery is not None and not self.off_screen:
            with contextlib.suppress(Exception):
                self.gallery.update()
        self.maybe_upgrade()

    def _slice_bar_kwargs(self) -> dict:
        """断面メッシュのカラーバー設定（slice モードのみ断面側に表示する）."""
        if self.view_mode == "slice":
            return {
                "show_scalar_bar": True,
                "scalar_bar_args": _main_scalar_bar_args(_QUANTITY_LABELS[self.quantity]),
            }
        return {"show_scalar_bar": False}

    def _refresh_contour(self) -> None:
        """等値面を現在の閾値比率（iso_fraction）で再構築する."""
        if self.view_mode == "slice" or self.current_image is None:
            return
        if self._contour_actor is not None:
            self._plotter.remove_actor(self._contour_actor)
            self._contour_actor = None
        field = self.current_image.point_data["value"]
        iso_value = float(field.min() + self.iso_fraction * (field.max() - field.min()))
        contour = self.current_image.contour([iso_value], scalars="value")
        if contour.n_points:
            self._contour_actor = self._plotter.add_mesh(
                contour, opacity=0.4, cmap="viridis", show_scalar_bar=False, name="isosurface"
            )

    # ---- 表示物理量・等値面・浮揚領域の操作 ----

    def set_quantity(self, quantity: str) -> None:
        """表示物理量を切り替える（音圧系 + 物理派生量、T104）."""
        if quantity not in QUANTITIES:
            raise ValueError(f"未知の表示物理量です: {quantity!r}（{', '.join(QUANTITIES)}）")
        self.quantity = quantity
        self._refresh_quantity_label()
        result = self.service.current()
        if result is not None:
            self._rebuild_scene(result)
            self._plotter.render()

    def set_value_range(self, value_range: tuple[float, float] | None) -> None:
        """3D ボリュームの表示値域を変更する（None で解除）."""
        self.value_range = _validate_value_range(value_range)
        result = self.service.current()
        if self._plotter is not None and result is not None:
            self._rebuild_scene(result)
            self._plotter.render()

    def _cycle_quantity(self) -> None:
        index = QUANTITIES.index(self.quantity)
        self.set_quantity(QUANTITIES[(index + 1) % len(QUANTITIES)])

    def _refresh_quantity_label(self) -> None:
        if self._plotter is None:
            return
        if self._quantity_text_actor is not None:
            self._plotter.remove_actor(self._quantity_text_actor)
        top = self._plotter.window_size[1] - 52
        self._quantity_text_actor = self._plotter.add_text(
            f"Q: {_QUANTITY_SHORT[self.quantity]}",
            position=(12 + 3 * _BUTTON_PITCH, top - 22),
            font_size=9,
        )

    def set_iso_fraction(self, fraction: float) -> None:
        """等値面の閾値（レンジ比率 0〜1）を変更する（T105）."""
        if not (0.0 < fraction < 1.0):
            raise ValueError(f"等値面の閾値比率は (0, 1) が必要です: {fraction}")
        self.iso_fraction = float(fraction)
        self._refresh_contour()
        if self._plotter is not None:
            self._plotter.render()

    def set_levitation_filter(self, on: bool) -> None:
        """浮揚領域フィルタの ON/OFF（T111）."""
        self.levitation_on = bool(on)
        self._update_levitation()
        if self._plotter is not None:
            self._plotter.render()

    def set_levitation_thresholds(
        self, beta: float | None = None, well_fraction: float | None = None
    ) -> None:
        """浮揚領域の閾値（余裕率 β・井戸深さ比率 δ）を変更する."""
        if beta is not None:
            if beta < 0.0:
                raise ValueError(f"beta（浮揚余裕率の閾値）は 0 以上が必要です: {beta}")
            self.levitation_beta = float(beta)
        if well_fraction is not None:
            if not (0.0 < well_fraction <= 1.0):
                raise ValueError(
                    f"well_fraction（井戸深さ比率）は (0, 1] が必要です: {well_fraction}"
                )
            self.levitation_delta = float(well_fraction)
        if self.levitation_on:
            self._update_levitation()
            if self._plotter is not None:
                self._plotter.render()

    def set_levitation_coloring(self, mode: str) -> None:
        """浮揚領域のカラーリング指標を切り替える（margin: 余裕率 / depth: 井戸深さ）."""
        if mode not in _LEVITATION_COLORINGS:
            raise ValueError(
                f"未知のカラーリング指標です: {mode!r}（{', '.join(_LEVITATION_COLORINGS)}）"
            )
        self.levitation_coloring = mode
        if self.levitation_on:
            self._update_levitation()
            if self._plotter is not None:
                self._plotter.render()

    def _update_levitation(self) -> None:
        """浮揚領域を包絡面（マスク境界の等値面）として重畳表示する."""
        plotter = self._plotter
        if plotter is None:
            return
        if self._levitation_actor is not None:
            plotter.remove_actor(self._levitation_actor)
            self._levitation_actor = None
        if self._levitation_text_actor is not None:
            plotter.remove_actor(self._levitation_text_actor)
            self._levitation_text_actor = None
        self.levitation_note = None
        result = self.service.current()
        if self.view_mode == "slice" or not self.levitation_on or result is None:
            return

        # 初回は数秒かかる（粗視化グリッドでの U_eff・力計算。以後はキャッシュ即時）ため
        # 計算前に告知を描画しておく
        computing = plotter.add_text(
            "computing levitation region...",
            position=(0.40, 0.895),
            viewport=True,
            font_size=10,
            color="orange",
        )
        plotter.render()
        try:
            overlay = self.quantities.levitation_overlay(
                result, beta=self.levitation_beta, well_fraction=self.levitation_delta
            )
        finally:
            plotter.remove_actor(computing)
        if not overlay.mask.any():
            # 告知テキストは VTK 既定フォントの制約で ASCII のみ
            self.levitation_note = "no levitation region"
            self._levitation_text_actor = plotter.add_text(
                self.levitation_note,
                position=(0.40, 0.895),
                viewport=True,
                font_size=10,
                color="orange",
            )
            return

        if self.levitation_coloring == "margin":
            color = overlay.margin
            color_label = "Fz/mg"
        else:
            color = overlay.depth
            color_label = "well depth [J]"
        image = field_to_image_data(
            overlay.mask.astype(np.float32), overlay.grid, extra={"color": color}
        )
        boundary = image.contour([0.5], scalars="value")
        if boundary.n_points == 0:
            # マスクが全域 True 等で境界面が作れない場合も告知で知らせる
            self.levitation_note = "levitation region fills the view"
            self._levitation_text_actor = plotter.add_text(
                self.levitation_note,
                position=(0.40, 0.895),
                viewport=True,
                font_size=10,
                color="orange",
            )
            return
        self._levitation_actor = plotter.add_mesh(
            boundary,
            scalars="color",
            cmap="plasma",
            opacity=0.65,
            name="levitation_region",
            scalar_bar_args={
                "title": color_label,
                "vertical": True,
                "position_x": 0.03,
                "position_y": 0.05,
                "width": 0.04,
                "height": 0.30,
            },
        )

    def _add_slider(self, callback, rng, value, title, pointa, pointb, fmt="%.2f"):
        """コンパクトな共通スタイルのスライダー（可視化領域との重なりを抑える）.

        チューブ・ハンドル・ラベルを細身にし、配置はウィンドウの縁に寄せる。
        """
        widget = self._plotter.add_slider_widget(
            callback,
            rng,
            value=value,
            title=title,
            pointa=pointa,
            pointb=pointb,
            title_height=0.014,
            fmt=fmt,
            style="modern",
            slider_width=0.014,
            tube_width=0.005,
        )
        widget.GetRepresentation().SetLabelHeight(0.014)
        return widget

    def _add_widgets(self) -> None:
        plotter = self._plotter
        result = self.service.current()
        if result is not None:
            # 任意法線の断面 plane widget（分布は面上と右上インセットの両方に表示）
            center = self.current_image.center
            # slice モードは音場の 3D アクターが無くシーン境界が退化するため、
            # widget の配置範囲は表示領域（current_image）の bounds を明示する
            self._plane_widget = plotter.add_plane_widget(
                self._on_slice_move,
                normal=self._default_normal,
                origin=center,
                bounds=self.current_image.bounds,
            )
            self._add_axis_buttons()
            self._add_slice_position_slider()
            self._on_slice_move(self._default_normal, center)
        # focus スライダー: 左下隅へ短く積む（座標軸マークの右、可視化領域の外縁）
        bounds = self.service.grid("low").bounds
        labels = ("focus x [mm]", "focus y [mm]", "focus z [mm]")
        positions = [(0.16, 0.05), (0.16, 0.12), (0.16, 0.19)]
        for axis, ((lo, hi), label, pos) in enumerate(zip(bounds, labels, positions, strict=True)):
            self._add_slider(
                lambda value, a=axis: self._on_focus_slider(a, value),
                [units.m_to_mm(lo), units.m_to_mm(hi)],
                value=units.m_to_mm(self._focus[axis]),
                title=label,
                pointa=pos,
                pointb=(pos[0] + 0.16, pos[1]),
                fmt="%.0f",
            )
        top = plotter.window_size[1] - 52
        if self.view_mode == "volume":
            # 等値面・浮揚領域のスライダーは右端の縦列へ短く積む（T105 / T111）
            self.iso_slider = self._add_slider(
                self.set_iso_fraction,
                [0.05, 0.99],
                value=self.iso_fraction,
                title="iso threshold",
                pointa=(0.80, 0.08),
                pointb=(0.96, 0.08),
            )
            # 浮揚領域フィルタ: 切替ボタンと閾値スライダー（T111、design.md §2.4）
            x_px = 12 + 4 * _BUTTON_PITCH
            self.levitation_button = plotter.add_checkbox_button_widget(
                self.set_levitation_filter,
                value=self.levitation_on,
                position=(x_px, top),
                size=40,
                color_on="orange",
                color_off="gray",
            )
            levitation_text = plotter.add_text("levitation", position=(x_px, top - 22), font_size=9)
            self._anchored_buttons.append((self.levitation_button, levitation_text, 4))
            self._add_slider(
                lambda value: self.set_levitation_thresholds(beta=value),
                [0.0, 3.0],
                value=self.levitation_beta,
                title="levitation beta",
                pointa=(0.80, 0.15),
                pointb=(0.96, 0.15),
            )
            self._add_slider(
                lambda value: self.set_levitation_thresholds(well_fraction=value),
                [0.01, 0.5],
                value=self.levitation_delta,
                title="well depth frac",
                pointa=(0.80, 0.22),
                pointb=(0.96, 0.22),
            )
        # 表示物理量の切替ボタン（クリックで循環、T104）
        q_px = 12 + 3 * _BUTTON_PITCH
        quantity_button = plotter.add_checkbox_button_widget(
            lambda _state: self._cycle_quantity(),
            position=(q_px, top),
            size=40,
            color_on="lightgreen",
            color_off="lightgreen",
        )
        self._anchored_buttons.append((quantity_button, None, 3))  # ラベルは別管理
        self._refresh_quantity_label()
        # 断面ブラシ: ON/OFF ボタン（列 5）、出力ボタン（列 6）、半径スライダー（右列）
        p_px = 12 + 5 * _BUTTON_PITCH
        self.paint_button = plotter.add_checkbox_button_widget(
            self.set_paint_mode,
            value=self.paint_on,
            position=(p_px, top),
            size=40,
            color_on="magenta",
            color_off="gray",
        )
        paint_text = plotter.add_text("paint", position=(p_px, top - 22), font_size=9)
        self._anchored_buttons.append((self.paint_button, paint_text, 5))
        e_px = 12 + 6 * _BUTTON_PITCH
        export_button = plotter.add_checkbox_button_widget(
            lambda _state: self.export_paint(),
            position=(e_px, top),
            size=40,
            color_on="plum",
            color_off="plum",
        )
        export_text = plotter.add_text("export", position=(e_px, top - 22), font_size=9)
        self._anchored_buttons.append((export_button, export_text, 6))
        # 直方体囲み（列 7）: ドラッグで領域を囲む主手段（ユーザーフィードバック 2026-09-01）
        b_px = 12 + 7 * _BUTTON_PITCH
        self.box_button = plotter.add_checkbox_button_widget(
            self.set_box_mode,
            value=self.box_on,
            position=(b_px, top),
            size=40,
            color_on="cyan",
            color_off="gray",
        )
        box_text = plotter.add_text("box", position=(b_px, top - 22), font_size=9)
        self._anchored_buttons.append((self.box_button, box_text, 7))
        self._add_slider(
            self.set_brush_radius,
            [0.5, 20.0],
            value=self.paint.radius * 1e3,
            title="brush radius [mm]",
            pointa=(0.80, 0.29),
            pointb=(0.96, 0.29),
            fmt="%.1f",
        )
        plotter.track_click_position(callback=self._on_probe_click, side="left")
        # インセット上の左ボタン操作を横取りする（既定の優先度 0 より先に処理し、
        # インセット内なら中断フラグでカメラ回転・3D クリック追跡へ伝搬させない）
        with contextlib.suppress(Exception):
            interactor = plotter.iren.interactor
            for event, handler in (
                ("LeftButtonPressEvent", self._on_inset_press),
                ("MouseMoveEvent", self._on_inset_move),
                ("LeftButtonReleaseEvent", self._on_inset_release),
            ):
                self._inset_observer_tags[event] = interactor.AddObserver(event, handler, 10.0)
        self._probe_text = plotter.add_text("click to probe", position="lower_right", font_size=10)
        # ウィンドウリサイズ時にピクセル配置のボタン列を左上へ追従させる
        # （対話インタラクタが無い環境ではオブザーバ登録をスキップ）
        with contextlib.suppress(Exception):
            plotter.iren.add_observer("ConfigureEvent", lambda *_: self._place_top_controls())

    def _place_top_controls(self) -> None:
        """左上のボタン列とラベルを現在のウィンドウサイズに合わせて再配置する."""
        top = self._plotter.window_size[1] - 52
        for widget, text, column in self._anchored_buttons:
            x_px = 12 + column * _BUTTON_PITCH
            try:
                widget.GetRepresentation().PlaceWidget([x_px, x_px + 40, top, top + 40, 0.0, 0.0])
            except AttributeError:
                continue
            if text is not None:
                text.SetDisplayPosition(x_px, top - 22)
        self._refresh_quantity_label()
        self._plotter.render()

    # ---- 断面とインセット ----

    _AXIS_NORMALS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    def _add_axis_buttons(self) -> None:
        """切断面の向きを X/Y/Z 軸へスナップするボタン（ウィンドウ左上）.

        ラベルは VTK 既定フォントで描画できる ASCII のみ（CJK は表示されない）。
        """
        top = self._plotter.window_size[1] - 52
        for axis, label in enumerate("XYZ"):
            x_px = 12 + axis * _BUTTON_PITCH
            button = self._plotter.add_checkbox_button_widget(
                lambda _state, a=axis: self.snap_slice_axis(a),
                position=(x_px, top),
                size=40,
                color_on="lightblue",
                color_off="lightblue",
            )
            text = self._plotter.add_text(f"slice {label}", position=(x_px, top - 22), font_size=9)
            self.axis_buttons.append(button)
            self._anchored_buttons.append((button, text, axis))

    def _add_slice_position_slider(self) -> None:
        """切断面を法線方向へ平行移動するスライダー（右端縦、インセットの下）."""
        zlo, zhi = self.current_image.bounds[4], self.current_image.bounds[5]
        self.slice_slider = self._add_slider(
            self._on_slice_position_slider,
            [zlo, zhi],
            value=float(self.current_image.center[2]),
            title="",
            pointa=(0.975, 0.15),
            pointb=(0.975, 0.55),
            fmt="%.0f",
        )
        # 縦スライダーはタイトルが描画されないため明示ラベルを添える
        # （リサイズしても右端に留まるようビューポート正規化座標で配置する）
        self._plotter.add_text("slice pos [mm]", position=(0.90, 0.57), viewport=True, font_size=9)

    def snap_slice_axis(self, axis: int) -> None:
        """切断面の法線を指定軸に切り替える（通過点は現在の断面位置を維持）."""
        normal = self._AXIS_NORMALS[axis]
        origin = self._last_plane[1] if self._last_plane is not None else self.current_image.center
        self._set_plane(normal, origin)

    def set_slice_position(self, value_mm: float) -> None:
        """切断面を現在の法線方向に平行移動する（向きは変えない）."""
        if self._last_plane is not None:
            normal, origin = self._last_plane
        else:
            normal, origin = self._default_normal, self.current_image.center
        n = np.asarray(normal, dtype=float)
        o = np.asarray(origin, dtype=float)
        new_origin = o + (value_mm - float(np.dot(o, n))) * n
        self._set_plane(tuple(n), tuple(new_origin))

    def _on_slice_position_slider(self, value_mm: float) -> None:
        if self._updating_slider:
            return  # _sync_slice_slider による表示同期からの再入を無視
        self.set_slice_position(value_mm)

    def _set_plane(self, normal, origin) -> None:
        """plane widget の向き・位置をプログラムから設定し、表示を更新する."""
        if self._plane_widget is not None:
            try:
                self._plane_widget.SetNormal(*normal)
                self._plane_widget.SetOrigin(*origin)
            except AttributeError:
                # widget 実装が直接設定に対応しない場合は作り直す
                self._plotter.clear_plane_widgets()
                self._plane_widget = self._plotter.add_plane_widget(
                    self._on_slice_move,
                    normal=normal,
                    origin=origin,
                    bounds=self.current_image.bounds,
                )
        self._on_slice_move(normal, origin)

    def _slice_position_range(self, normal) -> tuple[float, float]:
        """現在の法線方向へ表示領域の 8 隅を射影した移動可能範囲 [mm]."""
        b = self.current_image.bounds
        corners = [(x, y, z) for x in b[0:2] for y in b[2:4] for z in b[4:6]]
        distances = [float(np.dot(c, normal)) for c in corners]
        return min(distances), max(distances)

    def _sync_slice_slider(self, normal, origin) -> None:
        """スライダーの範囲・値を現在の断面に合わせる（再入ガード付き）."""
        if self.slice_slider is None:
            return
        self._updating_slider = True
        try:
            lo, hi = self._slice_position_range(normal)
            representation = self.slice_slider.GetRepresentation()
            representation.SetMinimumValue(lo)
            representation.SetMaximumValue(hi)
            representation.SetValue(float(np.dot(origin, normal)))
        finally:
            self._updating_slider = False

    def _on_slice_move(self, normal, origin) -> None:
        """plane widget の操作: 3D 断面・右上インセット・位置スライダーを更新する."""
        self._last_plane = (tuple(normal), tuple(origin))
        self._sync_slice_slider(normal, origin)
        if self.view_mode == "slice" and self._interactive:
            # slice モードはボリュームの内挿ではなく断面のみ計算（直接計算）で駆動する
            self._submit_current_slice()
        else:
            self._refresh_slice()

    def _submit_current_slice(self) -> None:
        """現在の切断面を断面のみ計算で更新する（slice モードの駆動経路）."""
        if self._last_plane is None:
            return
        normal, origin_mm = self._last_plane
        phases = self.service.last_phases
        if phases is None:
            phases = focus_phases(self.service.array, self.service.medium, self._focus)
        origin_m = tuple(np.asarray(origin_mm, dtype=float) / 1e3)
        self._submit_slice_request(phases, normal, origin_m)

    def _refresh_slice(self) -> None:
        if self.current_image is None or self._last_plane is None:
            return
        normal, origin = self._last_plane
        sliced = self.current_image.slice(normal=normal, origin=origin)
        if sliced.n_points == 0:
            return
        clim = self.current_image.get_data_range("value")
        self._slice_actor = self._plotter.add_mesh(
            sliced, cmap="viridis", clim=clim, name="slice_plane", **self._slice_bar_kwargs()
        )
        self._update_inset(sliced, normal, origin, clim)

    def _update_inset(self, sliced, normal, origin, clim) -> None:
        """断面を正面（法線方向）から描画した 2D 画像を右上に重ねて表示する.

        描画に使った平行投影カメラを記録し、インセット内の正規化位置から断面上の
        3D 座標を逆算できるようにする（インセット上での塗り・プローブ、design §2.2）。
        """
        self._last_inset_args = (sliced, normal, origin, clim)
        size = self._inset_pixel_size()
        if self._mini_plotter is None:
            self._mini_plotter = pv.Plotter(off_screen=True, window_size=size)
            self._mini_plotter.enable_parallel_projection()
            self._mini_plotter.background_color = "black"
        mini = self._mini_plotter
        if tuple(mini.window_size) != size:
            mini.window_size = size  # ロゴウィジェットの矩形と同じ縦横比にして歪みを防ぐ
        mini.add_mesh(sliced, cmap="viridis", clim=clim, show_scalar_bar=False, name="slice")
        # 断面の軸とスケール（mm 目盛。正面視では面内の 2 軸が読める）
        mini.show_bounds(
            xtitle="x [mm]",
            ytitle="y [mm]",
            ztitle="z [mm]",
            location="outer",
            ticks="outside",
            font_size=12,
            color="white",
        )
        n = np.asarray(normal, dtype=float)
        n /= np.linalg.norm(n)
        up = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        up -= np.dot(up, n) * n
        up /= np.linalg.norm(up)
        distance = max(self.current_image.length, 1.0)
        mini.camera_position = [
            tuple(np.asarray(origin) + n * distance),
            tuple(origin),
            tuple(up),
        ]
        mini.reset_camera()
        self._record_inset_view(mini, size)
        self._draw_inset_paint(mini, n)
        self._draw_inset_gravity(mini, n, sliced)
        shot = mini.screenshot(return_img=True)
        # スクリーンショット（上原点）を VTK 画像（下原点）へ変換
        image = pv.ImageData(dimensions=(shot.shape[1], shot.shape[0], 1))
        image.point_data["inset"] = shot[::-1].reshape(-1, shot.shape[2]).copy()
        image.point_data.active_scalars_name = "inset"
        if self.inset_widget is None:
            self.inset_widget = self._plotter.add_logo_widget(
                image, position=_INSET_RECT[:2], size=_INSET_RECT[2:], opacity=0.95
            )
            # 枠ウィジェットは既定でドラッグ移動・リサイズするため、インセット上の操作を
            # 塗り・プローブに使えるよう固定表示にする（ユーザー指摘 2026-09-15）
            self.inset_widget.ProcessEventsOff()
            self.inset_widget.SelectableOff()
            self.inset_widget.ResizableOff()
        else:
            representation = self.inset_widget.GetRepresentation()
            representation.SetImage(image)
            representation.Modified()
        self._plotter.render()

    def _inset_pixel_size(self) -> tuple[int, int]:
        """インセット画像の画素数（ウィジェット矩形と同じ縦横比。歪みと写像ずれを防ぐ）."""
        _x0, _y0, rect_w, rect_h = _INSET_RECT
        try:
            win_w, win_h = self._plotter.window_size
        except (AttributeError, TypeError, ValueError):
            win_w, win_h = (1024, 768)
        return (max(int(rect_w * win_w), 64), max(int(rect_h * win_h), 64))

    def _record_inset_view(self, mini, size: tuple[int, int]) -> None:
        """インセット描画カメラから面内の基底と可視範囲を記録する（逆写像用）."""
        camera = mini.camera
        focal = np.asarray(camera.focal_point, dtype=float)
        up = np.asarray(camera.up, dtype=float)
        up = up / np.linalg.norm(up)
        direction = focal - np.asarray(camera.position, dtype=float)
        direction = direction / np.linalg.norm(direction)
        right = np.cross(direction, up)
        right = right / np.linalg.norm(right)
        half_h = float(camera.parallel_scale)
        self._inset_view = (focal, right, up, half_h * size[0] / size[1], half_h)

    def _plane_paint_points(self, normal) -> np.ndarray | None:
        """現在の断面（軸平行）に乗る選択点の mm 座標。任意法線面・空なら None."""
        axis = plane_axis(normal)
        if axis is None or self.paint.count == 0 or self._last_plane is None:
            return None
        k = "xyz".index(axis)
        axis_values = self.paint.grid.axes("double")[k]
        position_m = float(self._last_plane[1][k]) * 1e-3
        plane_mm = float(axis_values[int(np.argmin(np.abs(axis_values - position_m)))]) * 1e3
        points_mm = self.paint.points() * 1e3
        return points_mm[np.isclose(points_mm[:, k], plane_mm)]

    def _draw_inset_paint(self, mini, normal) -> None:
        """現在の断面に乗る塗り・囲みをインセットへ重畳する（断面が動けば再投影）."""
        if self._inset_paint_actor is not None:
            mini.remove_actor(self._inset_paint_actor)
            self._inset_paint_actor = None
        points_mm = self._plane_paint_points(normal)
        if points_mm is None or len(points_mm) == 0:
            return
        # 断面メッシュと同一平面では隠れるため、カメラ側へわずかに浮かせる
        offset = np.asarray(normal, dtype=float) * max(self.current_image.length, 1.0) * 1e-3
        self._inset_paint_actor = mini.add_mesh(
            pv.PolyData(points_mm + offset),
            color="magenta",
            point_size=10,
            render_points_as_spheres=True,
            opacity=0.85,
            show_scalar_bar=False,
            name="inset_paint",
        )

    def _draw_inset_gravity(self, mini, normal, sliced) -> None:
        """断面が重力方向（−z）を含むとき、インセット左下に重力の向きを示す矢印を描く.

        横置きアレイのように音軸が水平な構成では、断面のどちらが「下」かを読み違えやすい
        ため（ユーザー要望 2026-09-28）。z に垂直な断面（XY）では描かない。
        重力が無効な粒子設定のときも描かない。
        """
        if self._inset_gravity_actor is not None:
            mini.remove_actor(self._inset_gravity_actor)
            self._inset_gravity_actor = None
        if self._inset_gravity_text is not None:
            mini.remove_actor(self._inset_gravity_text)
            self._inset_gravity_text = None
        particle = self.quantities.particle
        if particle is not None and not particle.gravity_enabled:
            return
        n = np.asarray(normal, dtype=float)
        if abs(n[2]) > 0.5 or sliced.n_points == 0:
            return  # 断面に z 成分がない（XY 断面など）
        b = sliced.bounds
        extent = max(b[1] - b[0], b[3] - b[2], b[5] - b[4], 1.0)
        length = 0.16 * extent
        # 面内の水平軸（法線と z の両方に直交）の負側の端、上端寄りに置く
        horiz = np.cross(n, np.array([0.0, 0.0, 1.0]))
        axis = int(np.argmax(np.abs(horiz)))
        lo = np.array([b[0], b[2], b[4]])
        hi = np.array([b[1], b[3], b[5]])
        start = np.asarray(sliced.center, dtype=float)
        start[axis] = lo[axis] + 0.08 * (hi[axis] - lo[axis])
        start[2] = hi[2] - 0.05 * extent
        # 断面メッシュと同一平面では隠れるため、カメラ側へわずかに浮かせる
        start = start + n * extent * 1e-3
        arrow = pv.Arrow(
            start=tuple(start),
            direction=(0.0, 0.0, -1.0),
            scale=length,
            tip_length=0.35,
            tip_radius=0.28,
            shaft_radius=0.11,
        )
        self._inset_gravity_actor = mini.add_mesh(
            arrow, color="white", show_scalar_bar=False, name="inset_gravity"
        )
        self._inset_gravity_text = mini.add_text(
            "g", position="upper_left", font_size=12, color="white", name="inset_gravity_text"
        )

    def _refresh_inset(self) -> None:
        """直近の断面でインセットを描き直す（塗りの重畳を更新する）."""
        if self._last_inset_args is not None:
            self._update_inset(*self._last_inset_args)

    def inset_uv_to_mm(self, u: float, v: float) -> tuple | None:
        """右上インセット内の正規化位置 (u, v) ∈ [0,1]² を断面上の 3D 座標 [mm] へ変換する.

        v は下辺が 0。インセット未描画なら None。
        """
        if self._inset_view is None:
            return None
        focal, right, up, half_w, half_h = self._inset_view
        point = (
            focal
            + right * ((float(u) - 0.5) * 2.0 * half_w)
            + up * ((float(v) - 0.5) * 2.0 * half_h)
        )
        return tuple(float(c) for c in point)

    def paint_at_inset(self, u: float, v: float, erase: bool = False) -> int:
        """右上インセット上の位置で塗る（3D ビューのクリックと同じ扱い）."""
        xyz = self.inset_uv_to_mm(u, v)
        if xyz is None:
            self._set_notice("inset is not ready yet")
            return 0
        return self.paint_at(xyz, erase=erase)

    def _inset_click_position(self) -> tuple | None:
        """直近のクリックがインセット内なら断面上の 3D 座標 [mm]、外・不明なら None."""
        if self._plotter is None or self._inset_view is None:
            return None
        try:
            px, py = self._plotter.iren.interactor.GetEventPosition()
            win_w, win_h = self._plotter.window_size
        except (AttributeError, TypeError, ValueError):
            return None
        if not win_w or not win_h:
            return None
        x0, y0, rect_w, rect_h = _INSET_RECT
        u = (px / win_w - x0) / rect_w
        v = (py / win_h - y0) / rect_h
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return None
        return self.inset_uv_to_mm(u, v)

    # ---- イベント ----

    def _on_focus_slider(self, axis: int, value_mm: float) -> None:
        focus = list(self._focus)
        focus[axis] = value_mm / 1e3
        self._focus = tuple(focus)
        phases = focus_phases(self.service.array, self.service.medium, self._focus)
        if self._interactive and self._last_plane is not None:
            # 操作中は現在の切断面のみ計算（design.md §4。ボリューム再計算なし）
            normal, origin_mm = self._last_plane
            origin_m = tuple(np.asarray(origin_mm, dtype=float) / 1e3)
            self._submit_slice_request(phases, normal, origin_m)
        else:
            self._submit_volume(phases, "low")
        self._request_highres_upgrade()

    def _on_slice_result(self, slice_result: SliceResult) -> None:
        """断面のみ計算の完了通知: 3D 断面アクターと右上インセットを更新する."""
        if self._plotter is None or slice_result.is_empty:
            return
        self._refresh_array_actor()
        field = self.quantities.slice_scalar(slice_result, self.quantity)
        nv, nu = slice_result.pressure.shape
        mesh = pv.StructuredGrid()
        mesh.points = slice_result.points.reshape(-1, 3) * 1e3  # m → mm
        mesh.dimensions = (nu, nv, 1)
        mesh.point_data["value"] = field.ravel().astype(np.float32)
        if self.current_image is not None:
            clim = self.current_image.get_data_range("value")
        else:
            clim = (float(field.min()), float(field.max()))
        self._slice_actor = self._plotter.add_mesh(
            mesh, cmap="viridis", clim=clim, name="slice_plane", **self._slice_bar_kwargs()
        )
        self._update_inset(mesh, tuple(slice_result.normal), tuple(slice_result.origin * 1e3), clim)
        self._plotter.render()

    def _request_highres_upgrade(self) -> None:
        # 操作停止後の高解像度化: 対話ループの次のタイマー刻みで実行
        self._highres_wanted = True

    def maybe_upgrade(self) -> None:
        """アイドル時に高解像度計算へ切り替える（タイマーから呼ぶ）.

        slice モードはボリュームを表示しないため高解像度計算を行わず、
        プローブ・カラーレンジの基準となる低解像度ボリュームのみ更新する。
        """
        if getattr(self, "_highres_wanted", False):
            self._highres_wanted = False
            phases = focus_phases(self.service.array, self.service.medium, self._focus)
            resolution = "low" if self.view_mode == "slice" else "high"
            self._submit_volume(phases, resolution)

    def _abort_event(self, obj, event: str) -> None:
        tag = self._inset_observer_tags.get(event)
        if tag is not None:
            obj.GetCommand(tag).SetAbortFlag(1)

    def _on_inset_press(self, obj, event) -> None:
        """インセット内の左押下: 塗り（ブラシ ON）かプローブ。インセット外は何もしない."""
        xyz = self._inset_click_position()
        if xyz is None:
            return
        self._abort_event(obj, event)
        self._on_probe_click(xyz)
        if self.paint_on:
            self._inset_dragging = True
            self._inset_last_paint_mm = np.asarray(xyz, dtype=float)

    def _on_inset_move(self, obj, event) -> None:
        """インセット内で押したままの移動: 軌跡に沿って塗る（ブラシ半径の半分未満は間引く）."""
        if not self._inset_dragging:
            return
        self._abort_event(obj, event)
        xyz = self._inset_click_position()
        if xyz is None or not self.paint_on:
            return
        point = np.asarray(xyz, dtype=float)
        last = self._inset_last_paint_mm
        if last is not None and np.linalg.norm(point - last) < self.paint.radius * 1e3 / 2.0:
            return
        self.paint_at(xyz)
        self._inset_last_paint_mm = point

    def _on_inset_release(self, obj, event) -> None:
        if not self._inset_dragging:
            return
        self._abort_event(obj, event)
        self._inset_dragging = False
        self._inset_last_paint_mm = None

    def _on_probe_click(self, position) -> None:
        if self.paint_on:
            self.paint_at(position)
            return
        xyz_m = tuple(p / 1e3 for p in position)
        result = self.service.current()
        field = self.quantities.scalar(result, self.quantity)
        value = probe_in_field(field, result.grid, xyz_m)
        label = _QUANTITY_LABELS[self.quantity]
        if value is None:
            text = f"probe ({position[0]:.1f}, {position[1]:.1f}, {position[2]:.1f}) mm: グリッド外"
        else:
            text = (
                f"probe ({position[0]:.1f}, {position[1]:.1f}, {position[2]:.1f}) mm"
                f" = {value:.2f} ({label})"
            )
        self.last_probe_text = text
        if self._probe_text is not None:
            self._plotter.remove_actor(self._probe_text)
        self._probe_text = self._plotter.add_text(text, position="lower_right", font_size=10)
        self._plotter.render()

    def _on_result(self, result: FieldResult) -> None:
        """FieldService からの完了通知（ダブルバッファ交換後にのみ届く）."""
        if self._plotter is None:
            return
        self._refresh_array_actor()  # 駆動位相の色を最新化
        self._rebuild_scene(result)
        self._plotter.render()

    # ---- 実行 ----

    def show(self) -> None:
        """独立ウィンドウを表示する（ブロッキング）."""
        self._plotter.add_timer_event(
            max_steps=1_000_000, duration=300, callback=lambda step: self.tick()
        )
        self._plotter.show()

    def screenshot(self) -> np.ndarray:
        """オフスクリーン検証用のスクリーンショット."""
        return self._plotter.screenshot(return_img=True)

    def close(self) -> None:
        if self.worker is not None:
            self.worker.stop()  # 実行中の計算を中断して join（上限 5 s、design §5）
        if self.gallery is not None:
            self.gallery.close()
            self.gallery = None
        if self._mini_plotter is not None:
            self._mini_plotter.close()
            self._mini_plotter = None
        if self._plotter is not None:
            self._plotter.close()
            self._plotter = None
