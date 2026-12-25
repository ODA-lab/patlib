"""T46〜T47: visualization.pyvista_view のスモークテスト（plan.md P10）.

表示層の自動テストはオフスクリーン描画の「例外が出ないこと」のみを検証する
（design.md §8）。プローブの補間読み値は表示に依存しないため通常テストする。
"""

import numpy as np
import pytest

from patlib.core.grid import Grid
from patlib.engine.field_service import FieldService
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.physics.focus import focus_phases
from patlib.visualization import pyvista_view as viz

BOUNDS = ((-0.02, 0.02), (-0.02, 0.02), (0.02, 0.08))


def make_service() -> FieldService:
    return FieldService(
        array=TransducerArray.square_grid(n=2, pitch=0.01),
        medium=Medium(),
        low_grid=Grid(bounds=BOUNDS, divisions=(8, 8, 8)),
        high_grid=Grid(bounds=BOUNDS, divisions=(12, 12, 12)),
    )


def computed_service() -> FieldService:
    service = make_service()
    service.submit(focus_phases(service.array, service.medium, (0, 0, 0.05)), "low")
    service.process_pending()
    return service


def horizontal_service() -> FieldService:
    """横置きプロジェクト（素子法線 ±x）のアレイで計算済みサービスを作る."""
    from pathlib import Path

    from patlib.data import project

    repo = Path(__file__).resolve().parent.parent
    loaded = project.load(repo / "examples" / "projects" / "opposed_horizontal_twin.yaml")
    grid = Grid(bounds=loaded.config.grid.to_grids()[0].bounds, divisions=(8, 8, 8))
    service = FieldService(loaded.array, loaded.config.medium, grid, grid)
    service.submit(focus_phases(service.array, service.medium, (0.0, 0.0, 0.085)), "low")
    service.process_pending()
    return service


class TestOffscreenSmoke:
    """T46: 全表示モードをオフスクリーンで生成して例外が出ない."""

    @pytest.mark.parametrize("quantity", ["spl", "rms", "instantaneous"])
    def test_build_all_display_modes(self, quantity):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, quantity=quantity, off_screen=True)
        viewer.build(interactive=False)
        image = viewer.screenshot()
        assert image is not None and image.size > 0
        viewer.close()

    def test_update_after_new_result(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=False)
        service.submit(focus_phases(service.array, service.medium, (0.01, 0, 0.06)), "high")
        service.process_pending()  # subscriber 経由で表示更新（例外が出ない）
        viewer.screenshot()
        viewer.close()


class TestHeadlessFailure:
    """T47: 表示初期化失敗は明示メッセージ付きのエラー."""

    def test_display_init_error(self, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("no display")

        monkeypatch.setattr(viz.pv, "Plotter", boom)
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        with pytest.raises(viz.DisplayInitError, match="表示"):
            viewer.build(interactive=False)


class TestProbeInterpolation:
    """プローブ読み値: 近傍格子からの線形補間（design.md §3）."""

    def test_probe_value_interpolates(self):
        service = computed_service()
        result = service.current()
        # 格子点上ではその点の値と一致する
        pts = result.grid.points()
        iz, iy, ix = 3, 4, 5
        xyz = tuple(pts[iz, iy, ix])
        expected = viz.scalar_field(result, "spl")[iz, iy, ix]
        assert viz.probe_value(result, "spl", xyz) == pytest.approx(expected, rel=1e-6)

    def test_probe_between_nodes_is_bounded_by_neighbors(self):
        service = computed_service()
        result = service.current()
        field = viz.scalar_field(result, "rms")
        pts = result.grid.points()
        a = field[2, 2, 2]
        b = field[2, 2, 3]
        mid = 0.5 * (pts[2, 2, 2] + pts[2, 2, 3])
        v = viz.probe_value(result, "rms", tuple(mid))
        assert min(a, b) - 1e-12 <= v <= max(a, b) + 1e-12

    def test_probe_outside_grid_returns_none(self):
        service = computed_service()
        assert viz.probe_value(service.current(), "spl", (1.0, 1.0, 1.0)) is None


class TestSliceInset:
    """断面分布の 2D インセット（ウィンドウ右上）表示."""

    def test_interactive_build_creates_inset(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        assert viewer.inset_widget is not None  # 右上インセットが生成されている
        viewer.close()

    def test_inset_follows_plane_moves_and_new_results(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        center = viewer.current_image.center
        viewer._on_slice_move((0, 1, 0), center)  # 任意法線へ変更しても例外が出ない
        service.submit(focus_phases(service.array, service.medium, (0.01, 0, 0.06)), "high")
        service.process_pending()  # 新しい結果でも断面・インセットが追従する
        viewer.screenshot()
        viewer.close()


class TestSliceAxisButtons:
    """X/Y/Z ボタンによる切断面の向き切替."""

    def test_three_axis_buttons_created(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        assert len(viewer.axis_buttons) == 3  # X / Y / Z
        viewer.close()

    @pytest.mark.parametrize(("axis", "normal"), [(0, (1, 0, 0)), (1, (0, 1, 0)), (2, (0, 0, 1))])
    def test_snap_sets_plane_normal(self, axis, normal):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(axis)
        assert viewer._last_plane[0] == pytest.approx(normal)
        viewer.screenshot()  # 断面・インセットが更新されても例外が出ない
        viewer.close()

    def test_snap_preserves_slice_origin(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        moved_origin = tuple(viewer.current_image.center + np.array([2.0, 0.0, 0.0]))
        viewer._on_slice_move((0, 0, 1), moved_origin)
        viewer.snap_slice_axis(0)  # 向きだけ変わり、断面の通過点は保たれる
        assert viewer._last_plane[1] == pytest.approx(moved_origin)
        viewer.close()


class TestSlicePositionSlider:
    """切断面の平行移動スライダー（カルーセル）."""

    def test_slider_created(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        assert viewer.slice_slider is not None
        viewer.close()

    def test_moves_plane_parallel_along_snapped_axis(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(2)  # Z 軸（XY 断面）
        viewer.set_slice_position(60.0)
        normal, origin = viewer._last_plane
        assert normal == pytest.approx((0, 0, 1))
        assert origin[2] == pytest.approx(60.0)  # mm
        viewer.close()

    def test_moves_along_tilted_normal_without_rotating(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        n = tuple(np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0))
        viewer._on_slice_move(n, viewer.current_image.center)
        viewer.set_slice_position(30.0)
        normal, origin = viewer._last_plane
        assert normal == pytest.approx(n)  # 向きは変わらない
        assert float(np.dot(origin, n)) == pytest.approx(30.0)  # 法線方向の位置のみ変化
        viewer.close()

    def test_slider_range_follows_axis(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(2)
        rep = viewer.slice_slider.GetRepresentation()
        zmin, zmax = viewer.current_image.bounds[4], viewer.current_image.bounds[5]
        assert rep.GetMinimumValue() == pytest.approx(zmin)
        assert rep.GetMaximumValue() == pytest.approx(zmax)
        viewer.close()


class TestAxesAndArrayDisplay:
    """3D・断面インセットの軸スケール表示とアレイ素子の描画."""

    def test_array_elements_are_rendered(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=False)
        assert viewer.array_actor is not None  # アレイ素子が 3D ビューに描画される
        viewer.screenshot()
        viewer.close()

    def test_bounds_axes_do_not_break_interactive_build(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(0)  # 軸表示ありでも断面操作が機能する
        viewer.set_slice_position(0.0)
        viewer.screenshot()
        viewer.close()


class TestQuantitySwitchUI:
    """T104: 表示物理量切替 UI（全物理量を順に切替して例外なし）."""

    def test_cycle_all_quantities(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        for quantity in viz.QUANTITIES:
            viewer.set_quantity(quantity)
            viewer.screenshot()
        assert viewer.quantity == viz.QUANTITIES[-1]
        assert len(viz.QUANTITIES) >= 8  # 音圧系 + 物理派生量（gorkov/u_eff/force/margin）
        # 切替のたびにカラーバーが積み重ならない（位相バー + 現在の物理量バーのみ）
        titles = list(viewer._plotter.scalar_bars.keys())
        assert len(titles) <= 2, titles
        viewer.close()

    def test_unknown_quantity_rejected(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=False)
        with pytest.raises(ValueError, match="未知の表示物理量"):
            viewer.set_quantity("vorticity")
        viewer.close()


class TestIsoThresholdSlider:
    """T105: 等値面の閾値スライダー."""

    def test_slider_created_and_updates(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        assert viewer.iso_slider is not None
        for fraction in (0.3, 0.6, 0.95):
            viewer.set_iso_fraction(fraction)
            viewer.screenshot()
        assert viewer.iso_fraction == pytest.approx(0.95)
        viewer.close()

    def test_invalid_fraction(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=False)
        with pytest.raises(ValueError):
            viewer.set_iso_fraction(1.5)
        viewer.close()


class TestSliceFastPath:
    """T106: 操作中は断面要求のみで全ボリューム再計算なし."""

    def test_focus_drag_uses_slice_request(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)

        volume_submits = []
        original_submit = service.submit
        service.submit = lambda *a, **k: (volume_submits.append((a, k)), original_submit(*a, **k))

        viewer._on_focus_slider(2, 55.0)  # スライダー操作中
        assert service.current_slice() is not None  # 断面要求が使われた
        assert not volume_submits  # ボリューム再計算なし

        viewer.maybe_upgrade()  # 操作停止後は高解像度ボリューム
        assert volume_submits
        args, kwargs = volume_submits[0]
        resolution = kwargs.get("resolution", args[1] if len(args) > 1 else None)
        assert resolution == "high"
        viewer.close()


class TestLevitationFilterUI:
    """T111: 浮揚領域フィルタの ON/OFF・閾値・カラーリング切替."""

    def test_toggle_thresholds_and_coloring(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        assert viewer.levitation_button is not None
        viewer.set_levitation_filter(True)
        viewer.screenshot()
        viewer.set_levitation_thresholds(beta=0.5, well_fraction=0.2)
        viewer.screenshot()
        viewer.set_levitation_coloring("depth")
        viewer.screenshot()
        viewer.set_levitation_filter(False)
        assert viewer.levitation_note is None
        viewer.close()

    def test_invalid_coloring(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=False)
        with pytest.raises(ValueError):
            viewer.set_levitation_coloring("rainbow")
        viewer.close()


class TestLevitationEmptyNotice:
    """T112: 浮揚領域が空のとき告知を表示（例外なし）."""

    def test_no_region_notice(self):
        from patlib.models.particle import Particle

        service = computed_service()
        medium = service.medium
        neutral = Particle(
            radius=0.5e-3,
            density=medium.density,
            compressibility=1.0 / (medium.density * medium.sound_speed**2),
        )
        viewer = viz.Phase0Viewer(service, off_screen=True, particle=neutral)
        viewer.build(interactive=True)
        viewer.set_levitation_filter(True)  # 中立粒子 → マスク全偽
        assert viewer.levitation_note is not None
        assert "no levitation region" in viewer.levitation_note
        viewer.screenshot()
        viewer.close()


class TestSliceOnlyView:
    """断面のみ可視化モード（--view slice、ユーザー要望 2026-08-21）.

    3D 表現（ボリューム・等値面・浮揚包絡面）を描画せず、断面と右上インセット
    のみを表示する。切断面の操作は断面のみ計算（直接計算）で駆動する。
    """

    def test_no_3d_actors_but_slice_present(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, view_mode="slice")
        viewer.build(interactive=False)
        assert viewer._volume_actor is None  # ボリューム描画なし
        assert viewer._contour_actor is None  # 等値面なし
        assert viewer._slice_actor is not None  # 断面は表示される
        viewer.screenshot()
        viewer.close()

    def test_invalid_view_mode(self):
        service = computed_service()
        with pytest.raises(ValueError, match="表示モード"):
            viz.Phase0Viewer(service, off_screen=True, view_mode="hologram")

    def test_interactive_slice_driven_and_3d_widgets_hidden(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, view_mode="slice")
        viewer.build(interactive=True)
        # 切断面は断面のみ計算（直接計算）で駆動される
        assert service.current_slice() is not None
        # 3D 表現専用の UI（等値面・浮揚領域）は生成しない
        assert viewer.iso_slider is None
        assert viewer.levitation_button is None
        # 断面操作（向きスナップ・平行移動）は従来どおり機能する
        viewer.snap_slice_axis(0)
        viewer.set_slice_position(0.0)
        assert viewer.inset_widget is not None
        viewer.screenshot()
        viewer.close()

    def test_idle_upgrade_stays_low_resolution(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, view_mode="slice")
        viewer.build(interactive=True)
        volume_submits = []
        original_submit = service.submit
        service.submit = lambda *a, **k: (volume_submits.append((a, k)), original_submit(*a, **k))
        viewer._on_focus_slider(2, 55.0)
        assert not volume_submits  # 操作中は断面のみ
        viewer.maybe_upgrade()  # アイドル時も高解像度ボリュームは計算しない
        assert volume_submits
        args, kwargs = volume_submits[0]
        resolution = kwargs.get("resolution", args[1] if len(args) > 1 else None)
        assert resolution == "low"
        viewer.close()

    def test_quantity_switch_keeps_slice_only(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, view_mode="slice")
        viewer.build(interactive=True)
        for quantity in ("rms", "gorkov"):
            viewer.set_quantity(quantity)
            assert viewer._volume_actor is None
            assert viewer._contour_actor is None
            viewer.screenshot()
        viewer.close()


class TestArrayPhaseDisplay:
    """アレイ円板の向き（面が法線方向を向く）と位相カラー表示."""

    def test_discs_are_flat_along_element_normal(self):
        # 全素子 +z 向き → 円板は水平（z 方向の厚みがほぼ 0、面内に広がる）
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=False)
        b = viewer._array_glyphs.bounds  # (xmin,xmax,ymin,ymax,zmin,zmax) [mm]
        assert (b[5] - b[4]) < 0.5  # 厚み < 0.5 mm
        assert (b[1] - b[0]) > 15.0  # 2 素子 + 半径ぶんの広がり
        viewer.close()

    def test_elements_colored_by_phase(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=False)
        glyphs = viewer._array_glyphs
        assert "phase" in glyphs.point_data
        phases = glyphs.point_data["phase"]
        assert phases.min() >= -np.pi - 1e-6
        assert phases.max() <= np.pi + 1e-6
        viewer.close()

    def test_phase_colors_follow_new_drive(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=False)
        before = np.array(viewer._array_glyphs.point_data["phase"])
        service.submit(focus_phases(service.array, service.medium, (0.015, 0.01, 0.03)), "low")
        service.process_pending()  # 新しい駆動位相で色が更新される
        after = np.array(viewer._array_glyphs.point_data["phase"])
        assert not np.allclose(before, after)
        viewer.close()


class TestValueRangeFilter:
    """3D ボリュームの表示値域フィルタ（--spl-range、ユーザー要望 2026-08-21）.

    指定範囲内の値だけを描画し、範囲外は完全透明にする。
    """

    def test_opacity_zero_outside_range(self):
        clim, opacity = viz.range_opacity(100.0, 170.0, 130.0, 150.0, n=71)
        levels = np.linspace(clim[0], clim[1], len(opacity))
        outside = (levels < 130.0) | (levels > 150.0)
        assert np.all(opacity[outside] == 0.0)
        assert np.all(opacity[~outside] > 0.0)
        assert clim == (100.0, 170.0)

    def test_clim_expands_to_contain_range(self):
        # データ範囲より広い指定でも範囲全体が表現できる clim になる
        clim, _ = viz.range_opacity(120.0, 140.0, 100.0, 160.0)
        assert clim == (100.0, 160.0)

    def test_invalid_range(self):
        service = computed_service()
        with pytest.raises(ValueError, match="表示値域"):
            viz.Phase0Viewer(service, off_screen=True, value_range=(150.0, 130.0))
        viewer = viz.Phase0Viewer(service, off_screen=True)
        with pytest.raises(ValueError, match="表示値域"):
            viewer.set_value_range((1.0, 1.0))

    def test_volume_built_with_range_and_can_clear(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, value_range=(110.0, 140.0))
        viewer.build(interactive=False)
        assert viewer._volume_actor is not None
        assert viewer.value_range == (110.0, 140.0)
        viewer.screenshot()
        viewer.set_value_range(None)  # 解除で通常表示へ
        assert viewer.value_range is None
        viewer.screenshot()
        viewer.close()

    def test_range_applies_only_to_its_quantity(self):
        # 値域は SPL 用。他の物理量へ切り替えても例外なく通常表示される
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, value_range=(110.0, 140.0))
        viewer.build(interactive=True)
        viewer.set_quantity("rms")
        viewer.screenshot()
        viewer.close()


class TestRegionOverlayAndProgress:
    """T144〜T150: 領域ボリューム重畳・進捗バー・計算スレッド接続（subvolume-analysis P6）."""

    @staticmethod
    def _region_grid():
        return Grid(bounds=((-0.01, 0.01), (-0.01, 0.01), (0.03, 0.05)), divisions=(4, 4, 4))

    @staticmethod
    def _phases(service):
        return focus_phases(service.array, service.medium, (0, 0, 0.05))

    def test_region_overlay_with_levitation(self):  # T144
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.set_levitation_filter(True)
        note_before = viewer.levitation_note
        service.submit_region("r", self._phases(service), self._region_grid())
        service.process_pending()
        assert "r" in viewer.region_actors
        assert viewer._volume_actor is not None
        assert viewer.levitation_note == note_before  # 浮揚オーバーレイは全体結果基準のまま
        viewer.screenshot()
        viewer.close()

    def test_value_range_applies_to_region(self):  # T145
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, value_range=(150.0, 170.0))
        viewer.build(interactive=False)
        service.submit_region("r", self._phases(service), self._region_grid())
        service.process_pending()
        otf = viewer.region_actors["r"].GetProperty().GetScalarOpacity()
        assert otf.GetValue(120.0) == 0.0  # 範囲外は透明
        assert otf.GetValue(160.0) > 0.0
        viewer.close()

    def test_progress_bar_updates(self):  # T146
        from patlib.engine.field_service import ProgressEvent

        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer._on_progress_event(ProgressEvent("started", "high", 0, 6, 0.0))
        assert viewer.progress_note is not None and "0%" in viewer.progress_note
        viewer._on_progress_event(ProgressEvent("chunk", "high", 3, 6, 2.0))
        assert "50%" in viewer.progress_note and "high" in viewer.progress_note
        viewer._on_progress_event(ProgressEvent("finished", "high", 6, 6, 4.0))
        assert viewer.progress_note is None
        viewer.screenshot()
        viewer.close()

    def test_failure_and_limit_notices(self):  # T147
        from patlib.engine.field_service import ProgressEvent

        service = FieldService(
            array=TransducerArray.square_grid(n=2, pitch=0.01),
            medium=Medium(),
            low_grid=Grid(bounds=BOUNDS, divisions=(8, 8, 8)),
            high_grid=Grid(bounds=BOUNDS, divisions=(8, 8, 8)),
            memory_limit_bytes=8 * 512,
        )
        service.submit(focus_phases(service.array, service.medium, (0, 0, 0.05)), "low")
        service.process_pending()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer._on_progress_event(ProgressEvent("failed", "high", 0, 0, 0.0, "boom"))
        assert viewer.notice is not None and "failed" in viewer.notice
        viewer.submit_region("big", Grid(bounds=BOUNDS, divisions=(32, 32, 32)))  # 上限超過
        assert viewer.notice is not None and "too large" in viewer.notice
        viewer.screenshot()
        viewer.close()

    def test_worker_mode_slice_during_compute(self):  # T148
        import time

        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, worker=True)
        viewer.build(interactive=True)
        viewer._submit_volume(self._phases(service), "high")
        viewer.snap_slice_axis(0)  # 計算中の断面操作
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not (
            service.current_slice() is not None and service.current().resolution == "high"
        ):
            viewer.tick()
            time.sleep(0.02)
        viewer.tick()
        assert service.current_slice() is not None
        assert service.current().resolution == "high"
        viewer.close()

    def test_close_interrupts_worker(self):  # T149
        import time

        from patlib.propagation.point_source import PointSourceModel

        class Slow(PointSourceModel):
            def compute_pressure_device(self, *a, **k):
                time.sleep(0.05)
                return super().compute_pressure_device(*a, **k)

        service = FieldService(
            array=TransducerArray.square_grid(n=2, pitch=0.01),
            medium=Medium(),
            low_grid=Grid(bounds=BOUNDS, divisions=(8, 8, 8)),
            high_grid=Grid(bounds=BOUNDS, divisions=(24, 24, 24)),
            model=Slow(),
            chunk_size=64,
        )
        service.submit(focus_phases(service.array, service.medium, (0, 0, 0.05)), "low")
        service.process_pending()
        viewer = viz.Phase0Viewer(service, off_screen=True, worker=True)
        viewer.build(interactive=True)
        viewer._submit_volume(self._phases(service), "high")
        time.sleep(0.2)
        t0 = time.monotonic()
        viewer.close()
        assert time.monotonic() - t0 < 5.0
        assert not viewer.worker.is_alive()

    def test_slice_mode_skips_region_volume(self):  # T150
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, view_mode="slice")
        viewer.build(interactive=True)
        service.submit_region("r", self._phases(service), self._region_grid())
        service.process_pending()
        assert viewer.region_actors == {}
        viewer.close()


class TestMultiSlice:
    """T154〜T155・T158: 複数スライスの 3D 積層・2D ギャラリー、領域の物理派生量."""

    @staticmethod
    def _region(service, name="r", div=4):
        grid = Grid(bounds=((-0.01, 0.01), (-0.01, 0.01), (0.03, 0.05)), divisions=(div,) * 3)
        service.submit_region(name, focus_phases(service.array, service.medium, (0, 0, 0.05)), grid)
        service.process_pending()

    def test_3d_stack(self):  # T154
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        slices = viewer.show_multislice("z", 3, gallery=False)
        assert len(slices) == 3 and len(viewer.multislice_actors) == 3
        viewer.screenshot()
        viewer.clear_multislice()
        assert viewer.multislice_actors == []
        viewer.close()

    def test_2d_gallery(self):  # T155
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        self._region(service)
        viewer.request_multislice("x", 6, region_name="r")
        assert viewer.gallery is not None and viewer.gallery.shape == (2, 3)
        viewer.gallery.screenshot(return_img=True)
        viewer.screenshot()
        viewer.close()
        assert viewer.gallery is None

    def test_pending_multislice_applied_on_region_arrival(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.request_multislice("z", 2, region_name="later")
        assert viewer.multislice_actors == []
        self._region(service, name="later")
        assert len(viewer.multislice_actors) == 2
        viewer.close()

    def test_invalid_requests(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=False)
        with pytest.raises(ValueError):
            viewer.show_multislice("w", 2)
        with pytest.raises(ValueError):
            viewer.show_multislice("z", 0)
        with pytest.raises(ValueError, match="対象"):
            viewer.show_multislice("z", 2, region_name="missing")
        viewer.close()

    def test_region_physics_quantity_with_progress_and_cache(self):  # T158
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, quantity="gorkov")
        viewer.build(interactive=False)
        viewer.PHYSICS_PROGRESS_POINTS = 1  # 小さい領域でも進捗経路を通す
        for i in range(5):  # キャッシュ keepalive（4 結果）を超える数の領域結果
            self._region(service, name=f"r{i}", div=3)
        assert len(viewer.region_actors) == 5
        assert viewer.progress_note is None  # 計算後は進捗表示が消える
        viewer.screenshot()
        viewer.close()


class TestDefaultSliceNormalAndGravityArrow:
    """既定断面（音軸に垂直）と重力矢印（2026-09-28 追加実装の補完テスト）."""

    def test_default_normal_follows_array_axis(self):
        # 横置き（素子法線 ±x）: 既定法線は x → YZ 断面が初期表示
        service = horizontal_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        assert viewer._default_normal == (1.0, 0.0, 0.0)
        viewer.build(interactive=True)
        assert viewer._last_plane is not None
        np.testing.assert_allclose(viewer._last_plane[0], (1.0, 0.0, 0.0))
        viewer.close()
        # 縦置き（素子法線 +z）: 従来どおり z
        vertical = viz.Phase0Viewer(computed_service(), off_screen=True)
        assert vertical._default_normal == (0.0, 0.0, 1.0)
        vertical.close()

    def test_gravity_arrow_hidden_on_xy_slice(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(2)  # 法線 z = XY 断面（面内に z が無い）
        assert viewer._inset_gravity_actor is None
        viewer.snap_slice_axis(1)  # 法線 y = XZ 断面（z が面内）
        assert viewer._inset_gravity_actor is not None
        viewer.snap_slice_axis(2)  # XY へ戻すと消える
        assert viewer._inset_gravity_actor is None
        viewer.close()


class TestPaintUI:
    """T192〜T197: ビューアの断面ブラシ操作と出力（optimization-loop P7）."""

    def test_paint_with_levitation_overlay(self):  # T192
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.set_levitation_filter(True)
        viewer.set_paint_mode(True)
        assert viewer.paint_button is not None
        viewer.snap_slice_axis(2)
        changed = viewer.paint_at((0.0, 0.0, 50.0))
        assert changed > 0 and viewer.paint.count == changed
        assert viewer._paint_actor is not None
        viewer.screenshot()
        viewer.close()

    def test_click_probe_when_paint_off(self):  # T193
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer._on_probe_click((0.0, 0.0, 50.0))
        assert viewer.paint.count == 0  # プローブとして動作
        viewer.set_paint_mode(True)
        viewer._on_probe_click((0.0, 0.0, 50.0))
        assert viewer.paint.count > 0
        viewer.close()

    def test_radius_slider(self):  # T194
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.set_brush_radius(3.0)
        assert viewer.paint.radius == pytest.approx(3e-3)
        viewer.close()

    def test_export(self, tmp_path):  # T195
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, paint_out=str(tmp_path / "r.json"))
        viewer.build(interactive=True)
        viewer.set_paint_mode(True)
        viewer.paint_at((0.0, 0.0, 50.0))
        paths = viewer.export_paint()
        assert paths is not None and all(p.exists() for p in paths)
        assert (tmp_path / "r.csv").exists()
        assert "saved" in viewer.notice
        viewer.undo_paint()
        assert viewer.paint.count == 0
        viewer.close()

    def test_box_selection_ui(self, tmp_path):  # 囲み方改善 2026-09-01
        import json

        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, paint_out=str(tmp_path / "b.json"))
        viewer.build(interactive=True)
        assert viewer.box_button is not None
        viewer.set_box_mode(True)
        # ウィジェットのドラッグ相当: bounds [mm]（xmin, xmax, ymin, ymax, zmin, zmax）を通知
        viewer._on_box_bounds((-6.0, 6.0, -6.0, 6.0, 44.0, 56.0))
        assert viewer.paint.count > 0
        assert viewer._paint_actor is not None
        assert "box" in (viewer.notice or "")
        paths = viewer.export_paint()
        assert paths is not None
        data = json.loads(paths[0].read_text())
        assert "box_bounds_mm" in data
        viewer.set_box_mode(False)  # ウィジェットを消しても選択は保持
        assert viewer.paint.count > 0
        viewer.close()

    def test_inset_uv_to_mm(self):  # 右上インセットで塗る 2026-09-01
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(2)  # z 断面（正面視）
        _normal, origin = viewer._last_plane
        center = viewer.inset_uv_to_mm(0.5, 0.5)
        np.testing.assert_allclose(center, origin, atol=1e-6)
        # 面内方向へずらしても法線成分（z）は断面位置のまま
        right = viewer.inset_uv_to_mm(0.8, 0.5)
        upper = viewer.inset_uv_to_mm(0.5, 0.8)
        assert right[2] == pytest.approx(origin[2])
        assert upper[2] == pytest.approx(origin[2])
        # 向きが反転していないこと（z 断面は +x が右、+y が上）
        assert right[0] > center[0] and right[1] == pytest.approx(center[1])
        assert upper[1] > center[1] and upper[0] == pytest.approx(center[0])
        # 面内の 2 方向は直交する
        v1 = np.asarray(right) - np.asarray(center)
        v2 = np.asarray(upper) - np.asarray(center)
        assert abs(float(np.dot(v1, v2))) < 1e-6
        viewer.close()

    def test_paint_via_inset(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(2)
        viewer.set_paint_mode(True)
        changed = viewer.paint_at_inset(0.5, 0.5)
        assert changed > 0 and viewer.paint.count == changed
        # 塗られた点はすべて現在の断面（z 一定）上にある
        _normal, origin = viewer._last_plane
        z_mm = viewer.paint.points()[:, 2] * 1e3
        assert np.allclose(z_mm, z_mm[0])
        assert abs(z_mm[0] - origin[2]) <= 5.0  # 最寄りの格子面へ丸められる
        assert viewer._inset_paint_actor is not None  # インセットにも重畳
        viewer.clear_paint()
        assert viewer._inset_paint_actor is None
        viewer.close()

    @staticmethod
    def _mouse_drag(viewer, u0, v0, u1, v1, steps=6):
        """インセット内の正規化位置 (u0,v0)→(u1,v1) を左ドラッグする擬似イベント."""
        iren = viewer._plotter.iren.interactor
        iren.Initialize()
        w, h = viewer._plotter.window_size
        x0, y0, rw, rh = viz._INSET_RECT

        def px(u, v):
            return int((x0 + rw * u) * w), int((y0 + rh * v) * h)

        iren.SetEventInformation(*px(u0, v0), 0, 0, "\0", 0)
        iren.InvokeEvent("LeftButtonPressEvent")
        for k in range(1, steps + 1):
            t = k / steps
            iren.SetEventInformation(*px(u0 + (u1 - u0) * t, v0 + (v1 - v0) * t), 0, 0, "\0", 0)
            iren.InvokeEvent("MouseMoveEvent")
        iren.InvokeEvent("LeftButtonReleaseEvent")

    def test_inset_widget_is_fixed(self):  # 枠がマウスでずれない 2026-09-15
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(2)
        assert viewer.inset_widget is not None
        assert viewer.inset_widget.GetProcessEvents() == 0
        before = tuple(viewer.inset_widget.GetRepresentation().GetPosition())
        viewer.set_paint_mode(True)
        self._mouse_drag(viewer, 0.5, 0.5, 0.2, 0.2)
        assert tuple(viewer.inset_widget.GetRepresentation().GetPosition()) == before
        viewer.close()

    def test_inset_press_paints_without_rotating_camera(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(2)
        viewer.set_paint_mode(True)
        camera = tuple(viewer._plotter.camera.position)
        self._mouse_drag(viewer, 0.5, 0.5, 0.5, 0.5, steps=1)  # その場クリック
        assert viewer.paint.count > 0
        assert np.allclose(camera, viewer._plotter.camera.position)  # 3D カメラは回らない
        viewer.close()

    def test_inset_drag_paints_along_path(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(2)
        viewer.set_paint_mode(True)
        viewer.set_brush_radius(0.5)  # 格子より細いブラシ: 1 回で 1 点
        self._mouse_drag(viewer, 0.5, 0.5, 0.5, 0.5, steps=1)
        single = viewer.paint.count
        viewer.clear_paint()
        camera = tuple(viewer._plotter.camera.position)
        self._mouse_drag(viewer, 0.3, 0.5, 0.7, 0.5, steps=8)  # 横方向になぞる
        assert viewer.paint.count > single  # 軌跡に沿って複数点
        assert np.allclose(camera, viewer._plotter.camera.position)
        viewer.close()

    def test_inset_press_probes_when_paint_off(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(2)
        camera = tuple(viewer._plotter.camera.position)
        self._mouse_drag(viewer, 0.5, 0.5, 0.5, 0.5, steps=1)
        assert viewer.paint.count == 0
        assert viewer.last_probe_text is not None and "probe" in viewer.last_probe_text
        assert np.allclose(camera, viewer._plotter.camera.position)
        viewer.close()

    def test_press_outside_inset_keeps_camera_interaction(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.set_paint_mode(False)
        iren = viewer._plotter.iren.interactor
        iren.Initialize()
        camera = tuple(viewer._plotter.camera.position)
        iren.SetEventInformation(200, 200, 0, 0, "\0", 0)
        iren.InvokeEvent("LeftButtonPressEvent")
        for k in range(1, 6):
            iren.SetEventInformation(200 + 15 * k, 200 + 10 * k, 0, 0, "\0", 0)
            iren.InvokeEvent("MouseMoveEvent")
        iren.InvokeEvent("LeftButtonReleaseEvent")
        assert not np.allclose(camera, viewer._plotter.camera.position)  # 従来どおり回転
        viewer.close()

    def test_inset_overlay_follows_slice(self):
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        viewer.snap_slice_axis(2)
        viewer.set_paint_mode(True)
        viewer.paint_at_inset(0.5, 0.5)
        assert viewer._inset_paint_actor is not None
        z_painted = viewer.paint.points()[0, 2] * 1e3
        viewer.set_slice_position(25.0)  # 塗りの無い断面へ動かすと消える
        assert viewer._inset_paint_actor is None
        viewer.set_slice_position(z_painted)  # 戻すと再投影されて再び出る
        assert viewer._inset_paint_actor is not None
        viewer.close()

    def test_tilted_plane_rejected(self):  # T196
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True)
        viewer.build(interactive=True)
        n = tuple(np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0))
        viewer._on_slice_move(n, viewer.current_image.center)
        viewer.set_paint_mode(True)
        assert viewer.paint_at((0.0, 0.0, 50.0)) == 0
        assert viewer.paint.count == 0 and "axis-aligned" in viewer.notice
        viewer.close()

    def test_export_empty_notice(self, tmp_path):  # T197
        service = computed_service()
        viewer = viz.Phase0Viewer(service, off_screen=True, paint_out=str(tmp_path / "r.json"))
        viewer.build(interactive=True)
        assert viewer.export_paint() is None
        assert "nothing painted" in viewer.notice
        assert not (tmp_path / "r.json").exists()
        viewer.clear_paint()
        viewer.close()
