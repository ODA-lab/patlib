"""T61〜T65: 円形ピストン指向性 M2 の振る舞いテスト（plan.md P3、design.md §2.1）."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import j1

from patlib.core import units
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.propagation.directivity import resolve
from patlib.propagation.point_source import PointSourceModel

KA = 8.0  # 第一ヌル（3.8317）と負ローブ（〜7.02）を含む十分大きな ka


def gain(model, theta, ka):
    return np.asarray(model.amplitude_gain(jnp.asarray(theta), jnp.asarray(ka)))


class TestPistonAxis:
    """T61: 軸上・極限で D=1（NaN なし）."""

    def test_on_axis(self):
        model = resolve("piston")
        assert gain(model, 0.0, KA) == pytest.approx(1.0, abs=1e-6)

    def test_zero_ka(self):
        model = resolve("piston")
        assert gain(model, 0.5, 0.0) == pytest.approx(1.0, abs=1e-6)

    def test_no_nan_over_sweep(self):
        model = resolve("piston")
        thetas = np.linspace(0.0, np.pi / 2, 181)
        values = gain(model, thetas, KA)
        assert np.all(np.isfinite(values))


class TestPistonNull:
    """T62: 第一ヌル ka·sinθ ≈ 3.8317 で D ≈ 0."""

    def test_first_null(self):
        model = resolve("piston")
        theta = np.arcsin(3.8317 / KA)
        assert abs(gain(model, theta, KA)) < 1e-4


class TestPistonMatchesScipy:
    """T63: θ 掃引で SciPy の J₁ と一致（負ローブ含む）."""

    def test_matches_scipy(self):
        model = resolve("piston")
        thetas = np.linspace(1e-4, np.pi / 2, 300)
        x = KA * np.sin(thetas)
        expected = 2.0 * j1(x) / x
        np.testing.assert_allclose(gain(model, thetas, KA), expected, atol=1e-6)
        assert expected.min() < 0  # 負ローブが掃引範囲に含まれていること

    def test_jit_and_grad(self):
        model = resolve("piston")
        f = jax.jit(lambda t: model.amplitude_gain(t, jnp.asarray(KA)))
        assert np.isfinite(float(f(jnp.asarray(0.3))))
        g = jax.grad(lambda t: model.amplitude_gain(t, jnp.asarray(KA)))(jnp.asarray(0.3))
        assert np.isfinite(float(g))


class TestExistingModelsCompat:
    """T64: omni / ma40s4s の (θ, ka) 境界が Phase 0 の dB 値と同値."""

    @pytest.mark.parametrize("name", ["omni", "ma40s4s"])
    def test_gain_equals_db(self, name):
        model = resolve(name)
        thetas = jnp.linspace(0.0, jnp.pi / 2, 91)
        expected = 10.0 ** (model.attenuation_db(thetas) / 20.0)
        np.testing.assert_allclose(gain(model, thetas, KA), np.asarray(expected), rtol=1e-6)

    def test_ka_is_ignored(self):
        model = resolve("ma40s4s")
        theta = jnp.asarray(0.4)
        assert gain(model, theta, 1.0) == pytest.approx(gain(model, theta, 100.0))


class TestPistonField:
    """T65: piston 素子の音場（校正維持）."""

    def test_on_axis_spl_calibration(self):
        array = TransducerArray(
            name="one",
            transducers=[
                t.model_copy(update={"directivity_model": "piston"})
                for t in TransducerArray.square_grid(n=1).transducers
            ],
        )
        medium = Medium(absorption_enabled=False)
        p = PointSourceModel().compute_pressure(
            array, medium, np.array([[0.0, 0.0, 0.3]]), precision="double"
        )
        spl = units.pressure_to_spl(abs(p[0]))  # |p| は RMS 規約（Phase 0 と同一）
        assert spl == pytest.approx(120.0, abs=0.05)
        assert np.isfinite(p).all()

    def test_off_axis_field_finite(self):
        array = TransducerArray.square_grid(n=4, directivity_model="piston")
        medium = Medium()
        pts = np.array([[0.02, -0.01, 0.1], [0.0, 0.05, 0.05], [0.0, 0.0, 0.001]])
        p = PointSourceModel().compute_pressure(array, medium, pts)
        assert np.isfinite(p).all()
