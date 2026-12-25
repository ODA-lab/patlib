"""T26〜T37: propagation.point_source の振る舞いテスト（design.md §2, §8, plan.md P7）.

T31 は参照実装（docs/ma40s4s/ma40s4s_simulator.html の JS）を本テスト内へ
独立移植し、JAX 実装の出力と直接照合する。
"""

import cmath
import math

import numpy as np
import pytest

from patlib.core import units
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.transducer import Transducer
from patlib.propagation.point_source import PointSourceModel

MODEL = PointSourceModel()
MEDIUM = Medium()  # 20 ℃ / 50 %RH / 吸収 ON
MEDIUM_NO_ABS = Medium(absorption_enabled=False)


def single_element_array(**overrides) -> TransducerArray:
    t = Transducer(id=0, position=(0.0, 0.0, 0.0), **overrides)
    return TransducerArray(name="single", transducers=[t])


def pressure_at(array, medium, xyz, precision="double") -> complex:
    pts = np.array([[xyz]], dtype=np.float64)  # (1, 1, 3)
    field = MODEL.compute_pressure(array, medium, pts, precision=precision)
    return complex(field[0, 0])


class TestCalibration:
    """T26: 校正点再現 — 軸上 0.3 m・a=1 で SPL 120 dB."""

    def test_on_axis_reference_point(self):
        p = pressure_at(single_element_array(), MEDIUM, (0.0, 0.0, 0.3))
        assert units.pressure_to_spl(abs(p)) == pytest.approx(120.0, abs=1e-3)

    def test_amplitude_scales_linearly(self):
        p_full = pressure_at(single_element_array(amplitude=1.0), MEDIUM, (0.0, 0.0, 0.3))
        p_half = pressure_at(single_element_array(amplitude=0.5), MEDIUM, (0.0, 0.0, 0.3))
        assert abs(p_half) == pytest.approx(abs(p_full) / 2, rel=1e-6)


class TestDistanceDecay:
    """T27: 吸収 OFF で振幅 1/r 則."""

    def test_inverse_r(self):
        arr = single_element_array()
        p1 = pressure_at(arr, MEDIUM_NO_ABS, (0.0, 0.0, 0.2))
        p2 = pressure_at(arr, MEDIUM_NO_ABS, (0.0, 0.0, 0.4))
        assert abs(p1) / abs(p2) == pytest.approx(2.0, rel=1e-6)


class TestPropagationPhase:
    """T28: arg(p) = k·r + φ₀ (mod 2π)."""

    def test_phase_at_distance(self):
        phi0 = 0.7
        arr = single_element_array(phase=phi0)
        r = 0.123
        p = pressure_at(arr, MEDIUM, (0.0, 0.0, r))
        k = MEDIUM.wavenumber(40e3)
        expected = (k * r + phi0) % (2 * math.pi)
        actual = cmath.phase(p) % (2 * math.pi)
        assert actual == pytest.approx(expected, abs=1e-6)


class TestInterference:
    """T29〜T30: 2 素子干渉."""

    def _pair(self, phase2: float) -> TransducerArray:
        ts = [
            Transducer(id=0, position=(-0.005, 0.0, 0.0)),
            Transducer(id=1, position=(0.005, 0.0, 0.0), phase=phase2),
        ]
        return TransducerArray(name="pair", transducers=ts)

    def test_in_phase_doubles_amplitude(self):
        # T29: z 軸上は両素子から等距離・等角度 → 同位相なら振幅 2 倍（+6.02 dB）
        obs = (0.0, 0.0, 0.15)
        p_pair = pressure_at(self._pair(0.0), MEDIUM, obs)
        p_single = pressure_at(
            TransducerArray(name="s", transducers=[Transducer(id=0, position=(-0.005, 0.0, 0.0))]),
            MEDIUM,
            obs,
        )
        assert abs(p_pair) == pytest.approx(2 * abs(p_single), rel=1e-6)

    def test_anti_phase_cancels(self):
        # T30
        obs = (0.0, 0.0, 0.15)
        p_pair = pressure_at(self._pair(math.pi), MEDIUM, obs)
        p_single = pressure_at(single_element_array(), MEDIUM, obs)
        assert abs(p_pair) < 1e-9 * abs(p_single) + 1e-12


# ---- T31: 参照実装の独立移植（JS からの直訳） ----

_DIR_TABLE = [
    (0, 0.00),
    (5, -0.20),
    (10, -0.40),
    (15, -1.07),
    (20, -1.45),
    (25, -2.14),
    (30, -2.91),
    (35, -3.62),
    (40, -4.34),
    (45, -5.27),
    (50, -6.44),
    (55, -8.65),
    (60, -10.59),
    (65, -11.57),
    (70, -11.75),
    (75, -12.58),
    (80, -14.19),
    (85, -16.49),
    (90, -18.53),
]


def _ref_catmull_rom(p0, p1, p2, p3, u):
    u2, u3 = u * u, u * u * u
    return 0.5 * (
        2 * p1
        + (-p0 + p2) * u
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2
        + (-p0 + 3 * p1 - 3 * p2 + p3) * u3
    )


def _ref_dir_attenuation(theta_deg):
    t = min(90.0, abs(theta_deg))
    d = _DIR_TABLE
    for i in range(len(d) - 1):
        a, b = d[i], d[i + 1]
        if a[0] <= t <= b[0]:
            u = (t - a[0]) / (b[0] - a[0])
            p0 = d[max(0, i - 1)][1]
            p1, p2 = a[1], b[1]
            p3 = d[min(len(d) - 1, i + 2)][1]
            return _ref_catmull_rom(p0, p1, p2, p3, u)
    return d[-1][1]


def _ref_air_absorption(temp_c, hum_pct, f=40000.0):
    t = temp_c + 273.15
    t0 = 293.15
    pa = p0_ = 101325.0
    psat = p0_ * 10 ** (-6.8346 * (273.16 / t) ** 1.261 + 4.6151)
    h = hum_pct * psat / pa
    fr_o = (pa / p0_) * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    fr_n = (
        (pa / p0_) * (t / t0) ** -0.5 * (9 + 280 * h * math.exp(-4.17 * ((t / t0) ** (-1 / 3) - 1)))
    )
    return (
        8.686
        * f
        * f
        * (
            1.84e-11 * math.sqrt(t / t0) / (pa / p0_)
            + (t / t0) ** -2.5
            * (
                0.01275 * math.exp(-2239.1 / t) / (fr_o + f * f / fr_o)
                + 0.1068 * math.exp(-3352.0 / t) / (fr_n + f * f / fr_n)
            )
        )
    )


def _ref_source_pressure(r, theta_deg, temp_c=20.0, hum_pct=50.0, volt=10.0, phi=0.0):
    spl = (
        120.0
        + 20 * math.log10(volt / 10.0)
        - 20 * math.log10(r / 0.30)
        - _ref_air_absorption(temp_c, hum_pct) * (r - 0.30)
        + _ref_dir_attenuation(theta_deg)
    )
    p_rms = 20e-6 * 10 ** (spl / 20)
    c = 331.3 + 0.606 * temp_c
    k = 2 * math.pi / (c / 40000.0)
    return p_rms, k * r + phi


def _ref_field_at(x, y, spacing):
    """2 ソース同位相の合成 RMS 音圧（参照実装 fieldAt の直訳）."""
    r1 = math.hypot(x + spacing / 2, y)
    r2 = math.hypot(x - spacing / 2, y)
    t1 = math.degrees(math.atan2(x + spacing / 2, y))
    t2 = math.degrees(math.atan2(x - spacing / 2, y))
    p1, ph1 = _ref_source_pressure(r1, t1)
    p2, ph2 = _ref_source_pressure(r2, t2)
    total = p1 * cmath.exp(1j * ph1) + p2 * cmath.exp(1j * ph2)
    return abs(total)


class TestReferenceImplementation:
    """T31: 参照実装との照合（d=0.3 m、θ=0°/30°、間隔 10.24 mm、同位相）."""

    SPACING = 10.24e-3

    def _patlib_pair(self) -> TransducerArray:
        # 参照実装の配置: 素子は (±D/2, 0) で +y 向き
        ts = [
            Transducer(id=0, position=(-self.SPACING / 2, 0.0, 0.0), normal=(0.0, 1.0, 0.0)),
            Transducer(id=1, position=(self.SPACING / 2, 0.0, 0.0), normal=(0.0, 1.0, 0.0)),
        ]
        return TransducerArray(name="ref_pair", transducers=ts)

    @pytest.mark.parametrize("theta_deg", [0.0, 30.0])
    def test_spl_matches_reference(self, theta_deg):
        d = 0.30
        x = d * math.sin(math.radians(theta_deg))
        y = d * math.cos(math.radians(theta_deg))
        expected_p = _ref_field_at(x, y, self.SPACING)
        actual = pressure_at(self._patlib_pair(), MEDIUM, (x, y, 0.0))
        expected_spl = units.pressure_to_spl(expected_p)
        actual_spl = units.pressure_to_spl(abs(actual))
        assert actual_spl == pytest.approx(expected_spl, abs=0.01)


class TestPrecision:
    """T32: complex64 と complex128 の一致."""

    def test_single_vs_double(self):
        arr = TransducerArray.square_grid(n=4, pitch=0.01)
        pts = np.stack(
            np.meshgrid(
                np.linspace(-0.02, 0.02, 5),
                np.linspace(-0.02, 0.02, 5),
                np.linspace(0.05, 0.15, 5),
                indexing="ij",
            ),
            axis=-1,
        )
        f64 = MODEL.compute_pressure(arr, MEDIUM, pts, precision="double")
        f32 = MODEL.compute_pressure(arr, MEDIUM, pts, precision="single")
        assert f32.dtype == np.complex64
        assert f64.dtype == np.complex128
        rel_err = np.abs(f32.astype(np.complex128) - f64) / np.abs(f64).max()
        assert rel_err.max() < 1e-3


class TestEdgeCases:
    """T33〜T37: 境界条件."""

    def test_all_disabled_gives_zero_field(self):
        # T33
        arr = TransducerArray.square_grid(n=2, pitch=0.01, enabled=False)
        p = pressure_at(arr, MEDIUM, (0.0, 0.0, 0.1))
        assert p == 0

    def test_zero_amplitude_element_contributes_nothing(self):
        # T34
        ts = [
            Transducer(id=0, position=(-0.005, 0.0, 0.0)),
            Transducer(id=1, position=(0.005, 0.0, 0.0), amplitude=0.0),
        ]
        pair = TransducerArray(name="pair", transducers=ts)
        solo = TransducerArray(name="solo", transducers=[ts[0]])
        obs = (0.003, -0.002, 0.12)
        assert pressure_at(pair, MEDIUM, obs) == pytest.approx(
            pressure_at(solo, MEDIUM, obs), rel=1e-9
        )

    def test_observation_at_element_position_is_finite(self):
        # T35: r=0 → 最小距離クランプ（素子半径相当）で有限値
        p = pressure_at(single_element_array(), MEDIUM, (0.0, 0.0, 0.0))
        assert np.isfinite(p.real) and np.isfinite(p.imag)
        assert abs(p) > 0

    def test_spl_monotonic_and_continuous_across_r_ref(self):
        # T36: 近距離（r < 0.3 m）でも式が連続で、SPL は r とともに単調減少
        arr = single_element_array()
        rs = np.linspace(0.05, 1.0, 96)
        spls = [
            units.pressure_to_spl(abs(pressure_at(arr, MEDIUM, (0.0, 0.0, float(r))))) for r in rs
        ]
        assert np.all(np.diff(spls) < 0)
        p_lo = abs(pressure_at(arr, MEDIUM, (0.0, 0.0, 0.2999)))
        p_hi = abs(pressure_at(arr, MEDIUM, (0.0, 0.0, 0.3001)))
        assert p_lo / p_hi == pytest.approx(1.0, abs=1e-2)

    def test_side_angle_uses_90deg_attenuation(self):
        # T37: θ=90°（素子面内の点）は −18.53 dB
        arr = single_element_array()
        r = 0.3
        p_side = pressure_at(arr, MEDIUM_NO_ABS, (r, 0.0, 0.0))
        p_axis = pressure_at(arr, MEDIUM_NO_ABS, (0.0, 0.0, r))
        ratio_db = 20 * math.log10(abs(p_side) / abs(p_axis))
        assert ratio_db == pytest.approx(-18.53, abs=1e-3)
