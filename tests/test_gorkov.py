"""T66〜T69: physics.gorkov の振る舞いテスト（plan.md P4、design.md §2.2・§8-2）."""

import numpy as np
import pytest

from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.physics.gorkov import gorkov_potential

MEDIUM = Medium(absorption_enabled=False)
WATER = Particle(radius=0.5e-3)


def opposed_array():
    return TransducerArray.opposed_pair(n=4, pitch=0.01, separation=0.06)


class TestStandingWaveMinima:
    """T66: 対向アレイ定在波で U 極小が音圧節（λ/2 間隔）に一致."""

    def test_axis_minima_at_pressure_nodes(self):
        from patlib.propagation.point_source import PointSourceModel

        array = opposed_array()
        zs = np.linspace(0.015, 0.045, 601)  # 中央部（両端の近接場を避ける）
        pts = np.column_stack([np.zeros_like(zs), np.zeros_like(zs), zs])

        u = gorkov_potential(array, MEDIUM, WATER, pts, precision="double")
        p = PointSourceModel().compute_pressure(array, MEDIUM, pts, precision="double")
        mag = np.abs(p)

        def interior_minima(values):
            idx = np.nonzero((values[1:-1] < values[:-2]) & (values[1:-1] < values[2:]))[0] + 1
            return zs[idx]

        u_minima = interior_minima(u)
        p_minima = interior_minima(mag)
        assert len(u_minima) >= 3

        wavelength = MEDIUM.sound_speed / 40e3
        # 各 U 極小が最寄りの音圧節と一致（有限開口の包絡変調による
        # 極小位置のずれを考慮し λ/8 以内）
        for zu in u_minima:
            assert np.min(np.abs(p_minima - zu)) < wavelength / 8.0

        # 極小間隔 ≈ λ/2（同上の理由で ±20 %）
        spacing = np.diff(u_minima)
        np.testing.assert_allclose(spacing, wavelength / 2.0, rtol=0.2)


class TestNeutralParticle:
    """T67: 中立粒子（f₁=f₂=0）で U ≡ 0."""

    def test_zero_everywhere(self):
        kappa0 = 1.0 / (MEDIUM.density * MEDIUM.sound_speed**2)
        neutral = Particle(radius=0.5e-3, density=MEDIUM.density, compressibility=kappa0)
        array = TransducerArray.square_grid(n=2)
        pts = np.random.default_rng(0).uniform(-0.02, 0.02, (20, 3)) + np.array([0, 0, 0.05])
        u = gorkov_potential(array, MEDIUM, neutral, pts, precision="double")
        np.testing.assert_allclose(u, 0.0, atol=1e-18)


class TestApplicabilityWarning:
    """T68: a > λ/10 で警告して計算続行."""

    def test_large_particle_warns(self):
        wavelength = MEDIUM.sound_speed / 40e3  # ≈ 8.6 mm
        big = Particle(radius=wavelength / 5.0)
        array = TransducerArray.square_grid(n=2)
        pts = np.array([[0.0, 0.0, 0.05]])
        with pytest.warns(UserWarning, match="λ/10"):
            u = gorkov_potential(array, MEDIUM, big, pts)
        assert np.isfinite(u).all()

    def test_small_particle_no_warning(self, recwarn):
        array = TransducerArray.square_grid(n=2)
        gorkov_potential(array, MEDIUM, WATER, np.array([[0.0, 0.0, 0.05]]))
        assert not [w for w in recwarn if "λ/10" in str(w.message)]


class TestShapeAndFiniteness:
    """T69: 形状・型・有限性."""

    def test_3d_grid_shape(self):
        array = TransducerArray.square_grid(n=2)
        pts = np.stack(
            np.meshgrid(
                np.linspace(-0.01, 0.01, 4),
                np.linspace(-0.01, 0.01, 3),
                np.linspace(0.04, 0.06, 5),
                indexing="ij",
            ),
            axis=-1,
        )  # (4, 3, 5, 3)
        u = gorkov_potential(array, MEDIUM, WATER, pts)
        assert u.shape == (4, 3, 5)
        assert np.isrealobj(u)
        assert np.isfinite(u).all()

    def test_mixed_frequency_rejected(self):
        base = TransducerArray.square_grid(n=2)
        mixed = base.model_copy(
            update={
                "transducers": [
                    base.transducers[0].model_copy(update={"frequency": 41e3}),
                    *base.transducers[1:],
                ]
            }
        )
        with pytest.raises(ValueError, match="周波数"):
            gorkov_potential(mixed, MEDIUM, WATER, np.array([[0.0, 0.0, 0.05]]))
