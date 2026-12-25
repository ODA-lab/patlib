"""T1〜T3: core.units の振る舞いテスト（design.md §3, plan.md P2）."""

import math

import pytest

from patlib.core import units


class TestSplPaConversion:
    """T1: SPL↔Pa 往復変換."""

    def test_spl_120_db_is_20_pa(self):
        assert units.spl_to_pressure(120.0) == pytest.approx(20.0, rel=1e-9)

    def test_spl_0_db_is_reference_pressure(self):
        assert units.spl_to_pressure(0.0) == pytest.approx(20e-6, rel=1e-9)

    def test_roundtrip(self):
        for spl in (0.0, 60.0, 120.0, 142.5):
            assert units.pressure_to_spl(units.spl_to_pressure(spl)) == pytest.approx(spl)


class TestVoltageAmplitude:
    """T2: 駆動電圧↔振幅スケール変換（基準 10 Vrms = 1.0）."""

    def test_reference_voltage_is_unit_amplitude(self):
        assert units.voltage_to_amplitude(10.0) == pytest.approx(1.0)

    def test_half_voltage_is_half_amplitude(self):
        assert units.voltage_to_amplitude(5.0) == pytest.approx(0.5)

    def test_roundtrip(self):
        assert units.amplitude_to_voltage(units.voltage_to_amplitude(7.07)) == pytest.approx(7.07)


class TestDisplayConversion:
    """T3: SI→表示単位変換."""

    def test_meters_to_millimeters(self):
        assert units.m_to_mm(0.01) == pytest.approx(10.0)

    def test_pascal_to_kilopascal(self):
        assert units.pa_to_kpa(2000.0) == pytest.approx(2.0)

    def test_phase_display_normalization(self):
        # 表示用の位相正規化は [-π, π) に収める（design.md §6: 内部では wrap しない）
        assert units.wrap_phase_for_display(3 * math.pi) == pytest.approx(-math.pi)
        assert units.wrap_phase_for_display(0.5) == pytest.approx(0.5)
        assert -math.pi <= units.wrap_phase_for_display(123.456) < math.pi
