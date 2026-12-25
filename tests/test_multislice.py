"""T151〜T155: 複数スライス並置（subvolume-analysis P7、design §2.4）."""

import numpy as np
import pytest

from patlib.core.grid import Grid
from patlib.visualization import multislice as ms

BOUNDS = ((-0.02, 0.02), (-0.01, 0.01), (0.03, 0.05))
GRID = Grid(bounds=BOUNDS, divisions=(5, 3, 9))  # (Nx, Ny, Nz)


def make_field():
    x, y, z = GRID.axes("double")
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    return 1000.0 * zz + 10.0 * yy + xx  # 値から座標を逆算できる場


class TestPositions:
    """T151: 等間隔で領域幅を覆う."""

    def test_equal_spacing_covers_span(self):
        pos = ms.slice_positions(GRID, "z", 5)
        np.testing.assert_allclose(pos, np.linspace(0.03, 0.05, 5))
        assert ms.slice_positions(GRID, "x", 1) == pytest.approx([0.0])  # 1 枚は中央
        np.testing.assert_allclose(
            ms.slice_positions(GRID, "z", 3, (0.04, 0.05)), [0.04, 0.045, 0.05]
        )

    def test_extract_z_slices(self):
        slices = ms.extract_slices(make_field(), GRID, "z", 5)
        assert len(slices) == 5
        assert [s.index for s in slices] == [0, 2, 4, 6, 8]
        first = slices[0]
        assert first.image.shape == (3, 5)  # (Ny, Nx)
        assert (first.row_axis, first.col_axis) == ("y", "x")
        assert first.position == pytest.approx(0.03)
        # 値 = 1000 z + 10 y + x → 断面内の値から z を逆算できる
        np.testing.assert_allclose(first.image[0, 0], 1000.0 * 0.03 + 10.0 * -0.01 + -0.02)
        assert first.extent == pytest.approx((-0.02, 0.02, -0.01, 0.01))

    def test_extract_x_and_y_slices(self):
        field = make_field()
        sx = ms.extract_slices(field, GRID, "x", 2)[1]
        assert sx.image.shape == (9, 3) and (sx.row_axis, sx.col_axis) == ("z", "y")
        assert sx.position == pytest.approx(0.02)
        sy = ms.extract_slices(field, GRID, "y", 1)[0]
        assert sy.image.shape == (9, 5) and (sy.row_axis, sy.col_axis) == ("z", "x")
        assert sy.position == pytest.approx(0.0)


class TestBoundaries:
    """T152〜T153: 枚数境界と軸不正."""

    def test_count_limits(self):  # T152
        assert len(ms.slice_positions(GRID, "z", 1)) == 1
        assert len(ms.slice_positions(GRID, "z", ms.MAX_SLICES)) == 64
        for bad in (0, 65, -1):
            with pytest.raises(ValueError, match="枚数"):
                ms.slice_positions(GRID, "z", bad)

    def test_invalid_axis(self):  # T153
        with pytest.raises(ValueError, match="軸"):
            ms.extract_slices(make_field(), GRID, "w", 2)

    def test_degenerate_span(self):
        with pytest.raises(ValueError, match="退化"):
            ms.slice_positions(GRID, "z", 2, (0.04, 0.04))


class TestGalleryShape:
    def test_shapes(self):
        assert ms.gallery_shape(1) == (1, 1)
        assert ms.gallery_shape(5) == (2, 3)
        assert ms.gallery_shape(6) == (2, 3)
        assert ms.gallery_shape(64) == (8, 8)
