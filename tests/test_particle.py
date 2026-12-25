"""T50〜T53: models.particle の振る舞いテスト（plan.md P1、design.md §2.2）."""

import pytest
from pydantic import ValidationError

from patlib.models.medium import Medium
from patlib.models.particle import Particle

AIR = Medium()  # 20 ℃, ρ₀=1.204, c₀≈343.42


class TestScatteringCoefficients:
    """T50 / T52: f₁・f₂ 係数."""

    def test_water_droplet_in_air_literature_values(self):
        # T50: 空気中の水滴では f₁ ≈ 1、f₂ ≈ 1（文献既知値）
        p = Particle()  # 既定 = 水滴相当
        assert p.f1(AIR) == pytest.approx(1.0, abs=1e-3)
        assert p.f2(AIR) == pytest.approx(1.0, abs=2e-3)

    def test_neutral_particle_has_zero_coefficients(self):
        # T52: 媒質と同一の音響特性 → f₁ = f₂ = 0
        kappa0 = 1.0 / (AIR.density * AIR.sound_speed**2)
        p = Particle(radius=1e-3, density=AIR.density, compressibility=kappa0)
        assert p.f1(AIR) == pytest.approx(0.0, abs=1e-12)
        assert p.f2(AIR) == pytest.approx(0.0, abs=1e-12)


class TestValidation:
    """T51: 不正パラメータ."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"radius": 0.0},
            {"radius": -1e-3},
            {"density": 0.0},
            {"compressibility": -1e-10},
        ],
    )
    def test_non_positive_parameters_rejected(self, kwargs):
        with pytest.raises(ValidationError):
            Particle(**kwargs)


class TestDefaults:
    """T53: 既定粒子（水滴相当）."""

    def test_default_is_water_droplet(self):
        p = Particle()
        assert p.radius == pytest.approx(1e-3)  # 1 mm
        assert p.density == pytest.approx(998.0)
        assert p.compressibility == pytest.approx(4.6e-10, rel=0.05)  # 水の圧縮率
        assert p.gravity_enabled is True

    def test_mass(self):
        p = Particle()
        # m = (4/3)πa³ρ
        assert p.mass == pytest.approx(4.0 / 3.0 * 3.14159265 * 1e-9 * 998.0, rel=1e-6)
