"""T83〜T86・T108〜T110: engine.quantities の振る舞いテスト（plan.md P9、design.md §2.4・§3）."""

import numpy as np
import pytest

from patlib.core.grid import Grid
from patlib.core.units import GRAVITY_M_S2
from patlib.engine.field_service import FieldResult
from patlib.engine.quantities import DEFAULT_PARTICLE, QuantityService, scalar_field
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.physics.focus import focus_phases
from patlib.physics.force import effective_potential, radiation_force
from patlib.physics.gorkov import gorkov_potential
from patlib.propagation.point_source import PointSourceModel

MEDIUM = Medium(absorption_enabled=False)
PARTICLE = Particle(radius=0.5e-3)


def make_result(array, grid, phases=None):
    driven = array.with_drive(phases) if phases is not None else array
    pressure = PointSourceModel().compute_pressure(
        driven, MEDIUM, grid.points("double"), precision="double"
    )
    return FieldResult(
        pressure=pressure,
        grid=grid,
        resolution="low",
        solve_seconds=0.0,
        transfer_seconds=0.0,
        phases=phases,
    )


def simple_setup():
    array = TransducerArray.square_grid(n=4)
    grid = Grid(bounds=((-0.01, 0.01), (-0.01, 0.01), (0.04, 0.06)), divisions=(5, 4, 6))
    return array, grid, make_result(array, grid)


def standing_wave_setup():
    """対向アレイ + 中心フォーカスの定在波（浮揚テスト用。振幅 3 倍で余裕率 > 1 を確保）."""
    array = TransducerArray.opposed_pair(n=4, pitch=0.01, separation=0.06, amplitude=3.0)
    phases = focus_phases(array, MEDIUM, (0.0, 0.0, 0.03))
    grid = Grid(bounds=((-0.003, 0.003), (-0.003, 0.003), (0.021, 0.039)), divisions=(3, 3, 81))
    return array, grid, make_result(array, grid, phases)


class TestCompatQuantities:
    """T83: rms/spl/instantaneous/phase が従来の導出と同値."""

    def test_pressure_derived(self):
        array, grid, result = simple_setup()
        p = result.pressure
        np.testing.assert_allclose(scalar_field(result, "rms"), np.abs(p))
        np.testing.assert_allclose(
            scalar_field(result, "spl"),
            20.0 * np.log10(np.maximum(np.abs(p), 1e-12) / 20e-6),
        )
        np.testing.assert_allclose(scalar_field(result, "instantaneous"), np.sqrt(2) * np.real(p))
        np.testing.assert_allclose(scalar_field(result, "phase"), np.angle(p))

    def test_unknown_quantity(self):
        _, _, result = simple_setup()
        with pytest.raises(ValueError, match="未知の表示物理量"):
            scalar_field(result, "vorticity")


class TestPhysicsQuantities:
    """T84: gorkov/u_eff/force_mag/levitation_margin が physics 直接計算と同値."""

    def test_matches_physics(self):
        array, grid, result = simple_setup()
        qs = QuantityService(array, MEDIUM, precision="double", particle=PARTICLE)
        pts = grid.points("double")

        np.testing.assert_allclose(
            qs.scalar(result, "gorkov"),
            gorkov_potential(array, MEDIUM, PARTICLE, pts, precision="double"),
            rtol=1e-10,
        )
        np.testing.assert_allclose(
            qs.scalar(result, "u_eff"),
            effective_potential(array, MEDIUM, PARTICLE, pts, precision="double"),
            rtol=1e-10,
        )
        force = radiation_force(array, MEDIUM, PARTICLE, pts, precision="double")
        np.testing.assert_allclose(
            qs.scalar(result, "force_mag"), np.linalg.norm(force, axis=-1), rtol=1e-10
        )

    def test_uses_result_phases(self):
        array, grid, _ = simple_setup()
        phases = focus_phases(array, MEDIUM, (0.0, 0.0, 0.05))
        result = make_result(array, grid, phases)
        qs = QuantityService(array, MEDIUM, precision="double", particle=PARTICLE)
        driven = array.with_drive(phases)
        np.testing.assert_allclose(
            qs.scalar(result, "gorkov"),
            gorkov_potential(driven, MEDIUM, PARTICLE, grid.points("double"), precision="double"),
            rtol=1e-10,
        )


class TestCache:
    """T85: 同一要求 2 回で再計算なし."""

    def test_no_recompute(self):
        array, _, result = simple_setup()
        qs = QuantityService(array, MEDIUM, precision="double", particle=PARTICLE)
        first = qs.scalar(result, "gorkov")
        count = qs.compute_count
        second = qs.scalar(result, "gorkov")
        assert qs.compute_count == count
        np.testing.assert_array_equal(first, second)

    def test_different_quantity_recomputes(self):
        array, _, result = simple_setup()
        qs = QuantityService(array, MEDIUM, precision="double", particle=PARTICLE)
        qs.scalar(result, "gorkov")
        count = qs.compute_count
        qs.scalar(result, "force_mag")
        assert qs.compute_count > count


class TestDefaultParticle:
    """T86: 粒子未指定は既定粒子で計算し、その旨を照会できる."""

    def test_default_particle_flag(self):
        array, _, result = simple_setup()
        qs = QuantityService(array, MEDIUM, precision="double")
        u = qs.scalar(result, "gorkov")
        assert qs.particle_is_default
        assert np.isfinite(u).all()
        np.testing.assert_allclose(
            u,
            gorkov_potential(
                array, MEDIUM, DEFAULT_PARTICLE, result.grid.points("double"), precision="double"
            ),
            rtol=1e-10,
        )

    def test_explicit_particle_flag(self):
        array, _, _ = simple_setup()
        qs = QuantityService(array, MEDIUM, precision="double", particle=PARTICLE)
        assert not qs.particle_is_default


class TestLevitationRegion:
    """T108: 定在波でトラップ点近傍がマスク真・音圧腹は偽、余裕率が F_z/(mg) と一致."""

    def test_margin_equals_force_over_weight(self):
        array, grid, result = standing_wave_setup()
        driven = array.with_drive(np.asarray(result.phases))
        qs = QuantityService(array, MEDIUM, precision="double", particle=PARTICLE)
        margin = qs.scalar(result, "levitation_margin")
        force = radiation_force(driven, MEDIUM, PARTICLE, grid.points("double"), precision="double")
        expected = force[..., 2] / (PARTICLE.mass * GRAVITY_M_S2)
        np.testing.assert_allclose(margin, expected, rtol=1e-10)

    def test_mask_at_trap_not_at_antinode(self):
        array, grid, result = standing_wave_setup()
        qs = QuantityService(array, MEDIUM, precision="double", particle=PARTICLE)
        mask = qs.levitation_mask(result)
        assert mask.dtype == bool and mask.shape == result.pressure.shape
        assert mask.any()

        mag = np.abs(result.pressure)
        z_axis = grid.axes("double")[2]
        wavelength = MEDIUM.sound_speed / 40e3
        center = (mag.shape[1] // 2, mag.shape[2] // 2)
        axis_mag = mag[:, center[0], center[1]]
        axis_mask = mask[:, center[0], center[1]]

        # 中心軸上の音圧節（グリッド内最小）の近傍 λ/4 にマスク真が存在
        node_z = z_axis[np.argmin(axis_mag)]
        assert axis_mask[np.abs(z_axis - node_z) < wavelength / 4.0].any()
        # 音圧腹（最大）ではマスク偽
        assert not axis_mask[np.argmax(axis_mag)]


class TestLevitationBoundaries:
    """T109: 重力 OFF / 中立粒子 / 定数場の境界処理."""

    def test_gravity_off_uses_well_only(self):
        array, grid, result = standing_wave_setup()
        no_g = Particle(radius=0.5e-3, gravity_enabled=False)
        qs = QuantityService(array, MEDIUM, precision="double", particle=no_g)
        mask = qs.levitation_mask(result)
        u = qs.scalar(result, "u_eff")
        u_min, u_max = u.min(), u.max()
        expected_well = u < u_min + 0.05 * (u_max - u_min)
        np.testing.assert_array_equal(mask, expected_well)
        assert mask.any()

    def test_neutral_particle_all_false(self):
        array, grid, result = standing_wave_setup()
        kappa0 = 1.0 / (MEDIUM.density * MEDIUM.sound_speed**2)
        neutral = Particle(radius=0.5e-3, density=MEDIUM.density, compressibility=kappa0)
        qs = QuantityService(array, MEDIUM, precision="double", particle=neutral)
        mask = qs.levitation_mask(result)
        assert not mask.any()
        assert np.isfinite(qs.scalar(result, "levitation_margin")).all()

    def test_constant_field_all_false(self):
        # 重力 OFF の中立粒子 → U_eff が定数場（レンジ 0）でも NaN・例外なし
        array, grid, result = standing_wave_setup()
        kappa0 = 1.0 / (MEDIUM.density * MEDIUM.sound_speed**2)
        neutral_no_g = Particle(
            radius=0.5e-3,
            density=MEDIUM.density,
            compressibility=kappa0,
            gravity_enabled=False,
        )
        qs = QuantityService(array, MEDIUM, precision="double", particle=neutral_no_g)
        mask = qs.levitation_mask(result)
        assert not mask.any()


class TestLevitationOverlay:
    """浮揚領域の対話表示用オーバーレイ（判定グリッドの粗視化 + 井戸近傍のみ力計算）."""

    def test_grid_is_decimated(self):
        array, grid, result = standing_wave_setup()  # divisions (3, 3, 81)
        qs = QuantityService(array, MEDIUM, precision="double", particle=PARTICLE)
        overlay = qs.levitation_overlay(result, max_divisions=27)
        assert overlay.grid.divisions == (3, 3, 27)
        np.testing.assert_allclose(overlay.grid.bounds, grid.bounds)
        assert overlay.mask.shape == (27, 3, 3)

    def test_matches_full_mask_when_not_decimated(self):
        array, grid, result = standing_wave_setup()
        qs = QuantityService(array, MEDIUM, precision="double", particle=PARTICLE)
        overlay = qs.levitation_overlay(result, max_divisions=81)
        np.testing.assert_array_equal(overlay.mask, qs.levitation_mask(result))
        # 井戸近傍では余裕率が physics 直接計算と一致し、遠方は 0（計算スキップ）
        margin_full = qs.scalar(result, "levitation_margin")
        computed = overlay.margin != 0.0
        np.testing.assert_allclose(overlay.margin[computed], margin_full[computed], rtol=1e-10)
        assert not computed.all()  # 全点計算はしていない

    def test_cached_and_beta_change_is_cheap(self):
        array, _, result = standing_wave_setup()
        qs = QuantityService(array, MEDIUM, precision="double", particle=PARTICLE)
        qs.levitation_overlay(result, max_divisions=27)
        count = qs.compute_count
        qs.levitation_overlay(result, max_divisions=27)  # 同一要求
        qs.levitation_overlay(result, beta=2.0, max_divisions=27)  # β 変更は再計算不要
        assert qs.compute_count == count

    def test_gravity_off_margin_untouched(self):
        array, _, result = standing_wave_setup()
        no_g = Particle(radius=0.5e-3, gravity_enabled=False)
        qs = QuantityService(array, MEDIUM, precision="double", particle=no_g)
        overlay = qs.levitation_overlay(result, max_divisions=27)
        assert overlay.mask.any()  # 井戸条件のみで判定
        np.testing.assert_array_equal(overlay.margin, 0.0)  # 力は計算しない


class TestLevitationThresholds:
    """T110: 閾値の検証エラー."""

    def test_invalid_thresholds(self):
        array, _, result = standing_wave_setup()
        qs = QuantityService(array, MEDIUM, precision="double", particle=PARTICLE)
        with pytest.raises(ValueError, match="beta"):
            qs.levitation_mask(result, beta=-0.1)
        for bad in (0.0, 1.5, -0.2):
            with pytest.raises(ValueError, match="well_fraction"):
                qs.levitation_mask(result, well_fraction=bad)
