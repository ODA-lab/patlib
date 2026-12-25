"""T8〜T13: models.transducer / models.ma40s4s の振る舞いテスト（plan.md P4）."""

import numpy as np
import pytest
from pydantic import ValidationError

from patlib.models import ma40s4s
from patlib.models.transducer import Transducer


class TestDefaults:
    """T8: 素子既定値は MA40S4S."""

    def test_default_transducer_is_ma40s4s(self):
        t = Transducer(id=0, position=(0.0, 0.0, 0.0))
        assert t.frequency == pytest.approx(40e3)
        assert t.radius == pytest.approx(4.95e-3)
        assert t.directivity_model == "ma40s4s"
        assert t.amplitude == pytest.approx(1.0)
        assert t.phase == 0.0
        assert t.enabled is True
        assert t.normal == pytest.approx((0.0, 0.0, 1.0))


class TestValidation:
    """T9〜T12: Pydantic 検証."""

    def test_zero_frequency_rejected_with_field_name(self):
        # T9: 違反フィールド名がエラーメッセージに含まれる
        with pytest.raises(ValidationError, match="frequency"):
            Transducer(id=0, position=(0, 0, 0), frequency=0.0)

    def test_negative_radius_rejected(self):
        with pytest.raises(ValidationError, match="radius"):
            Transducer(id=0, position=(0, 0, 0), radius=-1e-3)

    def test_negative_amplitude_rejected(self):
        with pytest.raises(ValidationError, match="amplitude"):
            Transducer(id=0, position=(0, 0, 0), amplitude=-0.1)

    def test_zero_normal_rejected(self):
        # T10
        with pytest.raises(ValidationError, match="normal"):
            Transducer(id=0, position=(0, 0, 0), normal=(0.0, 0.0, 0.0))

    def test_unnormalized_normal_is_normalized(self):
        # T11
        t = Transducer(id=0, position=(0, 0, 0), normal=(0.0, 0.0, 2.0))
        assert t.normal == pytest.approx((0.0, 0.0, 1.0))

    def test_phase_beyond_two_pi_accepted_unwrapped(self):
        # T12: 内部では wrap しない
        t = Transducer(id=0, position=(0, 0, 0), phase=7.0)
        assert t.phase == pytest.approx(7.0)


class TestMa40s4sData:
    """T13: MA40S4S 特性データの内容と不変性."""

    def test_directivity_table_shape_and_endpoints(self):
        assert len(ma40s4s.DIRECTIVITY_ANGLES_DEG) == 19
        assert len(ma40s4s.DIRECTIVITY_DB) == 19
        assert ma40s4s.DIRECTIVITY_ANGLES_DEG[0] == 0.0
        assert ma40s4s.DIRECTIVITY_ANGLES_DEG[-1] == 90.0
        assert ma40s4s.DIRECTIVITY_DB[0] == pytest.approx(0.0)
        assert ma40s4s.DIRECTIVITY_DB[-1] == pytest.approx(-18.53)

    def test_calibration_constants(self):
        assert pytest.approx(120.0) == ma40s4s.SPL_REF_DB
        assert pytest.approx(0.30) == ma40s4s.R_REF_M
        assert pytest.approx(10.0) == ma40s4s.V_REF_RMS
        assert pytest.approx(40e3) == ma40s4s.NOMINAL_FREQUENCY_HZ

    def test_arrays_are_immutable(self):
        with pytest.raises(ValueError):
            ma40s4s.DIRECTIVITY_DB[0] = 1.0
        with pytest.raises(ValueError):
            ma40s4s.DIRECTIVITY_ANGLES_DEG[0] = 1.0

    def test_table_is_monotonically_decreasing(self):
        # データシート Fig.3: サイドローブなし単調減衰
        assert np.all(np.diff(ma40s4s.DIRECTIVITY_DB) < 0)
