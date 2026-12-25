"""T4〜T7: core.grid の振る舞いテスト（design.md §4〜§6, plan.md P3）."""

import numpy as np
import pytest
from pydantic import ValidationError

from patlib.core.grid import Grid, GridMemoryError, default_grids

BOUNDS = ((-0.05, 0.05), (-0.04, 0.04), (0.0, 0.1))


class TestGridGeneration:
    """T4: グリッド生成 — 形状 (Nz, Ny, Nx, 3) と端点一致."""

    def test_points_shape(self):
        grid = Grid(bounds=BOUNDS, divisions=(2, 3, 4))
        assert grid.points().shape == (4, 3, 2, 3)

    def test_endpoints_match_bounds(self):
        grid = Grid(bounds=BOUNDS, divisions=(2, 3, 4))
        pts = grid.points()
        # pts[iz, iy, ix] = (x, y, z)
        assert pts[0, 0, 0] == pytest.approx([-0.05, -0.04, 0.0])
        assert pts[-1, -1, -1] == pytest.approx([0.05, 0.04, 0.1])

    def test_default_profiles(self):
        # 既定解像度を各軸 4 倍に引き上げ（ユーザー要望 2026-08-21）
        low, high = default_grids(BOUNDS)
        assert low.divisions == (128, 128, 128)
        assert high.divisions == (384, 384, 384)

    def test_default_high_within_memory_limit(self):
        # 4 倍後も音場 1 面のメモリ上限（2 GiB）内に収まること
        _, high = default_grids(BOUNDS)
        high.validate_memory("single")
        high.validate_memory("double")


class TestDegenerateRange:
    """T5: 範囲退化（min = max）は検証エラー."""

    def test_min_equals_max_raises(self):
        with pytest.raises(ValidationError):
            Grid(bounds=((0.0, 0.0), (-0.04, 0.04), (0.0, 0.1)), divisions=(2, 2, 2))

    def test_min_greater_than_max_raises(self):
        with pytest.raises(ValidationError):
            Grid(bounds=((0.05, -0.05), (-0.04, 0.04), (0.0, 0.1)), divisions=(2, 2, 2))


class TestSinglePoint:
    """T6: 各軸分割数 1 でも 1 点として正常生成."""

    def test_single_point_grid(self):
        grid = Grid(bounds=BOUNDS, divisions=(1, 1, 1))
        pts = grid.points()
        assert pts.shape == (1, 1, 1, 3)
        assert np.all(np.isfinite(pts))


class TestMemoryLimit:
    """T7: メモリ上限超過は計算前に例外＋対処メッセージ."""

    def test_oversized_grid_raises_with_hint(self):
        grid = Grid(bounds=BOUNDS, divisions=(4096, 4096, 4096))
        with pytest.raises(GridMemoryError, match="分割数"):
            grid.validate_memory()

    def test_normal_grid_passes(self):
        grid = Grid(bounds=BOUNDS, divisions=(96, 96, 96))
        grid.validate_memory()  # 例外が出ないこと

    def test_zero_division_rejected(self):
        with pytest.raises(ValidationError):
            Grid(bounds=BOUNDS, divisions=(0, 2, 2))


class TestRegionGrid:
    """T113〜T115: 部分空間の指定方法（subvolume-analysis plan P1、design §2.1）."""

    def test_from_center_size(self):  # T113
        grid = Grid.from_center_size((0.0, 0.01, 0.05), (0.02, 0.04, 0.06), (3, 5, 7))
        np.testing.assert_allclose(grid.bounds, ((-0.01, 0.01), (-0.01, 0.03), (0.02, 0.08)))
        assert grid.divisions == (3, 5, 7)

    def test_from_pitch(self):  # T114
        grid = Grid.from_pitch(BOUNDS, 0.01)  # 幅 0.1 / 0.08 / 0.1
        assert grid.divisions == (11, 9, 11)
        x, y, z = grid.axes("double")
        assert x[0] == pytest.approx(-0.05) and x[-1] == pytest.approx(0.05)
        assert y[1] - y[0] == pytest.approx(0.01)

    def test_from_pitch_non_divisible_keeps_endpoints(self):
        grid = Grid.from_pitch(((0.0, 0.025), (0.0, 0.025), (0.0, 0.025)), 0.01)
        assert grid.divisions == (3, 3, 3)  # floor(0.025/0.01)+1、端点は保持
        assert grid.axes("double")[0][-1] == pytest.approx(0.025)

    @pytest.mark.parametrize(
        ("factory", "kwargs", "match"),
        [
            (Grid.from_pitch, {"bounds": BOUNDS, "pitch": 0.0}, "pitch"),
            (Grid.from_pitch, {"bounds": BOUNDS, "pitch": -1.0}, "pitch"),
            (
                Grid.from_center_size,
                {"center": (0, 0, 0), "size": (0.0, 0.1, 0.1), "divisions": (2, 2, 2)},
                "x",
            ),
            (
                Grid.from_center_size,
                {"center": (float("nan"), 0, 0), "size": (0.1, 0.1, 0.1), "divisions": (2, 2, 2)},
                "x",
            ),
            (
                Grid.from_pitch,
                {"bounds": ((0.0, float("inf")), (0, 1), (0, 1)), "pitch": 0.1},
                "x",
            ),
        ],
    )
    def test_invalid_specs(self, factory, kwargs, match):  # T115
        with pytest.raises(ValueError, match=match):
            factory(**kwargs)


class TestMemoryLimitSetting:
    """T116: メモリ上限は設定値（既定 2 GiB）で、引数で上書きできる."""

    def test_default_limit_allows_512_cubed(self):
        from patlib.core.grid import DEFAULT_MEMORY_LIMIT_BYTES

        assert DEFAULT_MEMORY_LIMIT_BYTES == 2 << 30
        grid = Grid(bounds=BOUNDS, divisions=(512, 512, 512))
        grid.validate_memory("single")  # 1.07 GB < 2 GiB

    def test_explicit_limit_rejects(self):
        # 512³ × 8 B はちょうど 1 GiB（旧既定上限と等しく通過する）。1 GB（10^9）指定なら拒否
        grid = Grid(bounds=BOUNDS, divisions=(512, 512, 512))
        grid.validate_memory("single", limit_bytes=1 << 30)
        with pytest.raises(GridMemoryError, match="1.07 GB") as info:
            grid.validate_memory("single", limit_bytes=1_000_000_000)
        assert "上限 1.00 GB" in str(info.value)


class TestPointChunks:
    """T117〜T118: 観測点のチャンク生成（全点配列を作らない経路）."""

    def test_chunks_match_full_points(self):  # T117
        grid = Grid(bounds=BOUNDS, divisions=(3, 4, 5))
        full = grid.points("double").reshape(-1, 3)
        chunks = list(grid.iter_point_chunks(7, "double"))
        starts = [s for s, _ in chunks]
        assert starts == list(range(0, 60, 7))
        np.testing.assert_array_equal(np.concatenate([c for _, c in chunks]), full)
        assert all(c.dtype == np.float64 for _, c in chunks)

    def test_single_point_grid(self):  # T118
        grid = Grid(bounds=BOUNDS, divisions=(1, 1, 1))
        chunks = list(grid.iter_point_chunks(10))
        assert len(chunks) == 1 and chunks[0][1].shape == (1, 3)
        np.testing.assert_allclose(chunks[0][1][0], [-0.05, -0.04, 0.0])
        assert grid.points().shape == (1, 1, 1, 3)

    def test_invalid_chunk_size(self):
        grid = Grid(bounds=BOUNDS, divisions=(2, 2, 2))
        with pytest.raises(ValueError):
            list(grid.iter_point_chunks(0))
