"""T161〜T168: 断面ブラシの状態モデル PaintMask（optimization-loop P2、design §2.2）."""

import numpy as np
import pytest

from patlib.core.grid import Grid
from patlib.visualization.paint import PaintMask, plane_axis

GRID = Grid(bounds=((-0.02, 0.02), (-0.02, 0.02), (0.02, 0.06)), divisions=(9, 9, 9))  # 5 mm


class TestPaint:
    def test_paint_radius(self):  # T161
        pm = PaintMask(GRID, radius=5.5e-3)
        changed = pm.paint((0, 0, 1), (0.0, 0.0, 0.04))
        assert changed == 5  # 中心 + 上下左右（5 mm ピッチ、半径 5.5 mm）
        assert pm.count == 5
        pm2 = PaintMask(GRID, radius=0.1e-3)
        assert pm2.paint((0, 0, 1), (0.0, 0.0, 0.04)) == 1  # ちょうど 1 格子点

    def test_erase(self):  # T162
        pm = PaintMask(GRID, radius=5.5e-3)
        pm.paint((0, 0, 1), (0.0, 0.0, 0.04))
        pm.paint((0, 0, 1), (0.0, 0.0, 0.04), erase=True)
        assert pm.count == 0
        pm.paint((0, 0, 1), (0.0, 0.0, 0.04))
        pm2 = PaintMask(GRID, radius=0.1e-3)
        pm2.mask = pm.mask.copy()
        assert pm2.paint((0, 0, 1), (0.005, 0.0, 0.04), erase=True) == 1
        assert pm2.count == 4

    def test_undo_one_step(self):  # T163
        pm = PaintMask(GRID, radius=0.1e-3)
        pm.paint((0, 0, 1), (0.0, 0.0, 0.04))
        pm.paint((0, 0, 1), (0.01, 0.0, 0.04))
        assert pm.count == 2
        assert pm.undo() and pm.count == 1
        assert not pm.undo()  # 履歴は 1 手のみ

    def test_clear(self):  # T164
        pm = PaintMask(GRID, radius=5.5e-3)
        pm.paint((0, 0, 1), (0.0, 0.0, 0.04))
        pm.paint((1, 0, 0), (0.0, 0.0, 0.03))
        pm.clear()
        assert pm.count == 0 and not pm.mask.any()

    def test_union_of_planes_and_full_plane(self):  # T165
        pm = PaintMask(GRID, radius=0.1e-3)
        pm.paint((0, 0, 1), (0.0, 0.0, 0.04))  # z 断面の 1 点 (0, 0, 0.04)
        pm.paint((0, 1, 0), (0.005, 0.0, 0.045))  # y 断面の 1 点 (0.005, 0, 0.045)
        pts = pm.points()
        assert pts.shape == (2, 3)
        np.testing.assert_allclose(pts, [[0.0, 0.0, 0.04], [0.005, 0.0, 0.045]], atol=1e-12)
        big = PaintMask(GRID, radius=1.0)
        big.paint((1, 0, 0), (0.0, 0.0, 0.04))  # 全面塗り（x 断面）
        assert big.count == 81  # 9×9 の断面格子点数

    def test_arbitrary_normal_rejected(self):  # T166
        pm = PaintMask(GRID)
        n = (1.0 / np.sqrt(2.0), 0.0, 1.0 / np.sqrt(2.0))
        assert not pm.can_paint(n)
        assert pm.paint(n, (0.0, 0.0, 0.04)) == 0
        assert pm.plane_mask(n, 0.04) is None
        assert plane_axis((0, 0, 0)) is None

    def test_invalid_radius(self):  # T167
        with pytest.raises(ValueError):
            PaintMask(GRID, radius=0.0)
        pm = PaintMask(GRID)
        with pytest.raises(ValueError):
            pm.radius = -1.0
        with pytest.raises(ValueError):
            pm.radius = float("nan")

    def test_reprojection_after_slice_change(self):  # T168
        pm = PaintMask(GRID, radius=0.1e-3)
        pm.paint((0, 0, 1), (0.005, -0.005, 0.04))
        plane = pm.plane_mask((0, 0, 1), 0.041)  # 近傍の格子位置へ丸める（断面が動いても保持）
        assert plane.shape == (9, 9) and plane.sum() == 1
        iy, ix = np.argwhere(plane)[0]
        assert (ix, iy) == (5, 3)  # x=+5 mm → index 5、y=−5 mm → index 3
        assert pm.plane_mask((0, 0, 1), 0.05).sum() == 0  # 別の断面には無い
        xz = pm.plane_mask((0, 1, 0), -0.005)  # y 断面（z, x）
        assert xz.shape == (9, 9) and xz.sum() == 1


class TestBoxSelection:
    """直方体囲み（design §2.2 更新、ユーザーフィードバック 2026-09-01）."""

    def test_set_box_selects_inside_voxels(self):
        pm = PaintMask(GRID)
        n = pm.set_box((-0.006, -0.006, 0.033), (0.006, 0.006, 0.047))
        # x, y ∈ {−5, 0, +5} mm、z ∈ {35, 40, 45} mm → 3×3×3
        assert n == 27 and pm.count == 27
        pts = pm.points()
        assert pts.shape == (27, 3)
        assert pts[:, 0].min() == pytest.approx(-0.005)
        assert pts[:, 2].max() == pytest.approx(0.045)

    def test_box_replaces_previous_box(self):
        pm = PaintMask(GRID)
        pm.set_box((-0.006, -0.006, 0.033), (0.006, 0.006, 0.047))
        n = pm.set_box((-0.001, -0.001, 0.039), (0.001, 0.001, 0.041))
        # ドラッグで動かしても以前の直方体との和集合にはならない（置き換え）
        assert n == 1 and pm.count == 1

    def test_box_smaller_than_pitch_selects_nearest(self):
        pm = PaintMask(GRID)
        # 格子中心を 1 つも含まない小箱 → 箱中心に最寄りのボクセルを選ぶ
        n = pm.set_box((0.0011, 0.0011, 0.0401), (0.0019, 0.0019, 0.0409))
        assert n == 1 and pm.count == 1

    def test_box_invalid_bounds(self):
        pm = PaintMask(GRID)
        with pytest.raises(ValueError):
            pm.set_box((0.006, -0.006, 0.033), (-0.006, 0.006, 0.047))  # min >= max
        with pytest.raises(ValueError):
            pm.set_box((0.0, 0.0, float("nan")), (0.001, 0.001, 0.04))

    def test_box_union_with_brush_and_clear(self):
        pm = PaintMask(GRID, radius=0.1e-3)
        pm.paint((0, 0, 1), (0.015, 0.015, 0.055))  # 箱の外に 1 点
        pm.set_box((-0.006, -0.006, 0.033), (0.006, 0.006, 0.047))
        assert pm.count == 28  # 和集合
        pm.paint((0, 0, 1), (0.0, 0.0, 0.04))  # 箱の中に塗っても重複は数えない
        assert pm.count == 28
        pm.clear_box()
        assert pm.count == 2  # ブラシ分は残る
        pm.set_box((-0.006, -0.006, 0.033), (0.006, 0.006, 0.047))
        pm.clear()
        assert pm.count == 0  # 全消去は箱も消す

    def test_from_paint_includes_box(self):
        from patlib.analysis import region_points as rp

        pm = PaintMask(GRID)
        pm.set_box((-0.006, -0.006, 0.033), (0.006, 0.006, 0.047))
        region = rp.from_paint(pm)
        assert region.count == 27
        box_mm = region.metadata["box_bounds_mm"]
        np.testing.assert_allclose(box_mm[0], [-6.0, -6.0, 33.0])
        np.testing.assert_allclose(box_mm[1], [6.0, 6.0, 47.0])


class TestPointsOrder:
    def test_points_sorted_z_y_x(self):
        pm = PaintMask(GRID, radius=1.0)
        pm.paint((0, 0, 1), (0.0, 0.0, 0.04))
        pts = pm.points()
        order = np.lexsort((pts[:, 0], pts[:, 1], pts[:, 2]))
        np.testing.assert_array_equal(order, np.arange(len(pts)))
        np.testing.assert_allclose(pm.voxel_size(), [0.005, 0.005, 0.005])
