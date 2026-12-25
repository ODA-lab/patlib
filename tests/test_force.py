"""T70〜T72: physics.force の振る舞いテスト（plan.md P5、design.md §2.3・§8-4/5）."""

import numpy as np
import pytest

from patlib.core.units import GRAVITY_M_S2
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.physics.force import effective_potential, radiation_force
from patlib.physics.gorkov import gorkov_potential

MEDIUM = Medium(absorption_enabled=False)
WATER = Particle(radius=0.5e-3)
ARRAY = TransducerArray.square_grid(n=4)


def sample_points():
    rng = np.random.default_rng(1)
    return rng.uniform(-0.01, 0.01, (12, 3)) + np.array([0.0, 0.0, 0.05])


class TestForceMatchesFiniteDifference:
    """T70: F = −∇U が有限差分と一致（自動微分の検証）."""

    def test_central_difference(self):
        pts = sample_points()
        force = radiation_force(ARRAY, MEDIUM, WATER, pts, precision="double")
        h = 2e-6
        for axis in range(3):
            step = np.zeros(3)
            step[axis] = h
            u_plus = gorkov_potential(ARRAY, MEDIUM, WATER, pts + step, precision="double")
            u_minus = gorkov_potential(ARRAY, MEDIUM, WATER, pts - step, precision="double")
            fd = -(u_plus - u_minus) / (2.0 * h)
            np.testing.assert_allclose(force[:, axis], fd, rtol=1e-4, atol=1e-16)


class TestEffectivePotential:
    """T71: 重力 ON で U_eff − U = mgz、OFF で U_eff = U."""

    def test_gravity_on(self):
        pts = sample_points()
        u = gorkov_potential(ARRAY, MEDIUM, WATER, pts, precision="double")
        u_eff = effective_potential(ARRAY, MEDIUM, WATER, pts, precision="double")
        expected = WATER.mass * GRAVITY_M_S2 * pts[:, 2]
        np.testing.assert_allclose(u_eff - u, expected, rtol=1e-10)

    def test_gravity_off(self):
        no_g = Particle(radius=0.5e-3, gravity_enabled=False)
        pts = sample_points()
        u = gorkov_potential(ARRAY, MEDIUM, no_g, pts, precision="double")
        u_eff = effective_potential(ARRAY, MEDIUM, no_g, pts, precision="double")
        np.testing.assert_allclose(u_eff, u, rtol=1e-12)


class TestForceShape:
    """T72: 3D グリッドで (..., 3) ベクトル・有限値."""

    def test_grid_shape_and_finiteness(self):
        pts = np.stack(
            np.meshgrid(
                np.linspace(-0.01, 0.01, 3),
                np.linspace(-0.01, 0.01, 4),
                np.linspace(0.04, 0.06, 5),
                indexing="ij",
            ),
            axis=-1,
        )
        force = radiation_force(ARRAY, MEDIUM, WATER, pts)
        assert force.shape == (3, 4, 5, 3)
        assert np.isfinite(force).all()
        magnitude = np.linalg.norm(force, axis=-1)
        assert (magnitude >= 0).all()

    def test_mixed_frequency_rejected(self):
        mixed = ARRAY.model_copy(
            update={
                "transducers": [
                    ARRAY.transducers[0].model_copy(update={"frequency": 41e3}),
                    *ARRAY.transducers[1:],
                ]
            }
        )
        with pytest.raises(ValueError, match="周波数"):
            radiation_force(mixed, MEDIUM, WATER, np.array([[0.0, 0.0, 0.05]]))


class TestOnAxisFinite:
    """素子軸上（θ = 0）の点でも放射力が有限であること（2026-08-22 に NaN を検出・修正）."""

    def test_force_finite_on_element_axis(self):
        from patlib.models.array import TransducerArray
        from patlib.models.medium import Medium
        from patlib.models.particle import Particle
        from patlib.physics.focus import focus_phases
        from patlib.physics.force import radiation_force

        medium = Medium(absorption_enabled=False)
        array = TransducerArray.opposed_pair(n=8, pitch=0.01, separation=0.085)
        array = array.with_drive(focus_phases(array, medium, (0.0, 0.0, 0.0425)))
        axis_xy = array.positions()[0, :2]  # 素子 0 の軸上
        pts = np.array([[axis_xy[0], axis_xy[1], z] for z in (0.038, 0.0425, 0.05)])
        for precision in ("single", "double"):
            force = np.asarray(
                radiation_force(array, medium, Particle(radius=0.5e-3), pts, precision=precision)
            )
            assert np.isfinite(force).all(), force
