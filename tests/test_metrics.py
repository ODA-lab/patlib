"""T175〜T180: 評価指標（optimization-loop P4、design §2.4）."""

import time

import numpy as np
import pytest

from patlib.analysis import metrics as mt
from patlib.analysis.region_points import RegionPoints
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.physics.focus import focus_phases
from patlib.physics.force import effective_potential
from patlib.propagation.point_source import PointSourceModel

MEDIUM = Medium(absorption_enabled=False)
PARTICLE = Particle(radius=0.5e-3)


def standing_wave_array():
    """対向 4×4・中心焦点（定在波）。振幅 3 倍で支持力 > 重力."""
    array = TransducerArray.opposed_pair(n=4, pitch=0.01, separation=0.06, amplitude=3.0)
    return array.with_drive(focus_phases(array, MEDIUM, (0.0, 0.0, 0.03)))


def well_center_z(array):
    """中心軸上の U_eff 最小（井戸）の z [m]."""
    z = np.linspace(0.024, 0.036, 481)
    pts = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=-1)
    u = np.asarray(effective_potential(array, MEDIUM, PARTICLE, pts, precision="double"))
    return float(z[np.argmin(u)])


def region_at(points, voxel=5e-4):
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    return RegionPoints(points=pts, voxel_size=np.array([voxel] * 3))


class TestKnownSolutions:
    def test_fz_sign_around_well(self):  # T175
        array = standing_wave_array()
        zw = well_center_z(array)
        below = mt.evaluate(array, MEDIUM, PARTICLE, region_at([0.0, 0.0, zw - 1e-3]), "double")
        above = mt.evaluate(array, MEDIUM, PARTICLE, region_at([0.0, 0.0, zw + 1e-3]), "double")
        assert below.fz_mean > 0.0  # 井戸の下では上向きの復元力
        assert above.fz_mean < 0.0  # 井戸の上では下向き
        assert below.fz_min == below.fz_mean and below.n_points == 1

    def test_spl_mean_matches_pointwise(self):  # T176
        array = standing_wave_array()
        pts = np.array([[0.0, 0.0, 0.028], [0.002, 0.0, 0.03], [0.0, 0.003, 0.032]])
        m = mt.evaluate(array, MEDIUM, PARTICLE, region_at(pts), "double")
        p = PointSourceModel().compute_pressure(array, MEDIUM, pts, "double")
        expected = (20.0 * np.log10(np.abs(p) / 20e-6)).mean()
        assert m.spl_mean == pytest.approx(expected, rel=1e-9)

    def test_well_depth_positive_and_monotone(self):  # T177
        array = standing_wave_array()
        zw = well_center_z(array)
        region = region_at([0.0, 0.0, zw], voxel=2.5e-4)
        m1 = mt.evaluate(array, MEDIUM, PARTICLE, region, "double", shell_layers=1)
        m2 = mt.evaluate(array, MEDIUM, PARTICLE, region, "double", shell_layers=2)
        assert m1.well_depth > 0.0
        assert m2.well_depth >= m1.well_depth  # 殻を広げても単調
        shell = mt.shell_points(region, 1)
        assert shell.shape == (26, 3)


class TestBoundaries:
    def test_empty_region(self):  # T178
        array = standing_wave_array()
        empty = RegionPoints(points=np.zeros((0, 3)), voxel_size=np.ones(3))
        with pytest.raises(ValueError, match="空"):
            mt.evaluate(array, MEDIUM, PARTICLE, empty)

    def test_unknown_voxel_size_gives_nan_depth(self):
        array = standing_wave_array()
        region = RegionPoints(points=np.array([[0.0, 0.0, 0.03]]), voxel_size=np.zeros(3))
        m = mt.evaluate(array, MEDIUM, PARTICLE, region, "double")
        assert np.isnan(m.well_depth) and np.isfinite(m.fz_mean)
        with pytest.raises(ValueError):
            mt.shell_points(region, 0)

    def test_deltas(self):  # T179
        array = standing_wave_array()
        zw = well_center_z(array)
        base = mt.evaluate(array, MEDIUM, PARTICLE, region_at([0.0, 0.0, zw - 1e-3]), "double")
        other = mt.evaluate(
            array, MEDIUM, PARTICLE, region_at([0.0, 0.0, zw - 2e-3]), "double", baseline=base
        )
        assert set(other.deltas) == set(mt.METRIC_KEYS)
        assert other.deltas["fz_mean"] == pytest.approx(other.fz_mean - base.fz_mean)
        table = mt.format_table(other)
        assert "F_z 平均" in table and "+" in table or "-" in table

    def test_performance_small_environment(self):  # T180
        array = TransducerArray.opposed_pair(n=8, pitch=0.01, separation=0.085)
        array = array.with_drive(focus_phases(array, MEDIUM, (0.0, 0.0, 0.0425)))
        # 塗り領域に近い連結ブロック（10×10×10 ボクセル、1 mm ピッチ）= 1,000 点
        ax = np.arange(10) * 1e-3
        zz, yy, xx = np.meshgrid(ax + 0.038, ax - 0.005, ax - 0.005, indexing="ij")
        pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
        region = RegionPoints(points=pts, voxel_size=np.array([1e-3] * 3))
        mt.evaluate(array, MEDIUM, PARTICLE, region)  # JIT ウォームアップ
        best = float("inf")
        for _ in range(3):  # 他プロセスの負荷で揺れるため最小値で判定
            t0 = time.perf_counter()
            m = mt.evaluate(array, MEDIUM, PARTICLE, region)
            best = min(best, time.perf_counter() - t0)
        assert best < 1.0, f"1 評価 {best:.2f} s"
        assert m.n_points == 1000 and np.isfinite(m.fz_mean)
