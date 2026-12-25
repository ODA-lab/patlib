"""T21〜T25: propagation.directivity の振る舞いテスト（design.md §2.2, plan.md P6）."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from patlib.models import ma40s4s
from patlib.propagation.directivity import UnknownDirectivityError, resolve


def _att(model, theta_deg):
    """度で与えた角度の減衰 [dB] をスカラーで返すヘルパ."""
    theta_rad = jnp.asarray(math.radians(theta_deg))
    return float(model.attenuation_db(theta_rad))


class TestMa40s4sInterpolation:
    """T21〜T23: MA40S4S テーブル補間."""

    def test_nodes_reproduced_exactly(self):
        # T21: 全 19 節点でテーブル値を厳密再現
        model = resolve("ma40s4s")
        for ang, db in zip(ma40s4s.DIRECTIVITY_ANGLES_DEG, ma40s4s.DIRECTIVITY_DB, strict=True):
            assert _att(model, ang) == pytest.approx(db, abs=1e-5), f"θ={ang}°"

    def test_even_symmetry(self):
        # T22
        model = resolve("ma40s4s")
        for ang in (7.5, 30.0, 62.0):
            assert _att(model, ang) == pytest.approx(_att(model, -ang), abs=1e-6)

    def test_backside_clamped_to_90deg_value(self):
        # T23
        model = resolve("ma40s4s")
        assert _att(model, 120.0) == pytest.approx(-18.53, abs=1e-5)
        assert _att(model, 180.0) == pytest.approx(-18.53, abs=1e-5)

    def test_interpolation_is_smooth_between_nodes(self):
        # 節点間で値がテーブル近傍に収まる（大回りしない）
        model = resolve("ma40s4s")
        att = _att(model, 57.5)  # 55°: -8.65, 60°: -10.59 の中間
        assert -10.59 <= att <= -8.65

    def test_vmap_and_grad_work(self):
        # design.md §2.2: jit / vmap / grad 可能な形式
        model = resolve("ma40s4s")
        thetas = jnp.linspace(0.0, math.pi / 2, 50)
        batched = jax.vmap(model.attenuation_db)(thetas)
        assert batched.shape == (50,)
        assert np.all(np.isfinite(batched))
        g = jax.grad(lambda t: model.attenuation_db(t))(jnp.asarray(0.5))
        assert np.isfinite(g)


class TestRegistry:
    """T24〜T25: 名前解決と無指向性モデル."""

    def test_unknown_name_raises_with_available_list(self):
        # T24
        with pytest.raises(UnknownDirectivityError, match="ma40s4s"):
            resolve("unknown")

    def test_omni_returns_zero_db(self):
        # T25
        model = resolve("omni")
        for ang in (0.0, 45.0, 90.0, 170.0):
            assert _att(model, ang) == pytest.approx(0.0, abs=1e-12)
