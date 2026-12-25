"""T14〜T20, T49: models.array / models.medium の振る舞いテスト（plan.md P5）."""

import numpy as np
import pytest
from pydantic import ValidationError

from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.transducer import Transducer


class TestSquareGridFactory:
    """T14: 正方格子ファクトリ."""

    def test_element_count_and_pitch(self):
        arr = TransducerArray.square_grid(n=4, pitch=0.01)
        assert len(arr.transducers) == 16
        pos = arr.positions()
        assert pos.shape == (16, 3)
        # x 方向の隣接素子間隔が 10 mm
        xs = np.unique(np.round(pos[:, 0], 9))
        assert np.diff(xs) == pytest.approx([0.01, 0.01, 0.01])
        # 中心が原点（対称配置）
        assert pos.mean(axis=0) == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)

    def test_all_normals_identical(self):
        arr = TransducerArray.square_grid(n=3, pitch=0.01, normal=(0.0, 0.0, 1.0))
        normals = arr.normals()
        assert np.allclose(normals, [0.0, 0.0, 1.0])

    def test_ids_are_unique(self):
        arr = TransducerArray.square_grid(n=4, pitch=0.01)
        ids = [t.id for t in arr.transducers]
        assert len(set(ids)) == 16


class TestArrayValidation:
    """T15 / T49: アレイ検証."""

    def test_empty_array_rejected(self):
        # T15
        with pytest.raises(ValidationError):
            TransducerArray(name="empty", transducers=[])

    def test_zero_pitch_rejected(self):
        # T49（セルフレビュー追加）
        with pytest.raises((ValidationError, ValueError), match="pitch|ピッチ"):
            TransducerArray.square_grid(n=4, pitch=0.0)

    def test_negative_pitch_rejected(self):
        with pytest.raises((ValidationError, ValueError), match="pitch|ピッチ"):
            TransducerArray.square_grid(n=4, pitch=-0.01)


class TestArrayAccessors:
    """アレイの配列アクセサ（P7 で JAX へ渡す境界）."""

    def test_phases_amplitudes_enabled(self):
        ts = [
            Transducer(id=0, position=(0, 0, 0), phase=0.5, amplitude=0.8),
            Transducer(id=1, position=(0.01, 0, 0), phase=-0.5, enabled=False),
        ]
        arr = TransducerArray(name="pair", transducers=ts)
        assert arr.phases() == pytest.approx([0.5, -0.5])
        assert arr.amplitudes() == pytest.approx([0.8, 1.0])
        assert list(arr.enabled_mask()) == [True, False]


class TestMedium:
    """T16〜T20: 媒質の導出量と検証."""

    def test_sound_speed_at_20c(self):
        # T16
        assert Medium().sound_speed == pytest.approx(343.42, abs=0.01)

    def test_wavelength_at_20c_40khz(self):
        # T17: λ ≈ 8.58 mm（参照実装の表示値）
        m = Medium()
        assert m.wavelength(40e3) == pytest.approx(8.5855e-3, rel=1e-3)

    def test_absorption_matches_reference(self):
        # T18: 参照実装の ISO 9613-1 簡略式 @ 20 ℃, 50 %RH, 40 kHz
        m = Medium(temperature=20.0, humidity=50.0)
        assert m.absorption_db_per_m(40e3) == pytest.approx(1.3182, rel=1e-3)

    def test_absorption_disabled_gives_zero(self):
        # T19
        m = Medium(absorption_enabled=False)
        assert m.absorption_db_per_m(40e3) == 0.0

    def test_temperature_out_of_range_rejected(self):
        # T20: 有効域 −10〜40 ℃
        with pytest.raises(ValidationError, match="temperature"):
            Medium(temperature=-30.0)

    def test_humidity_out_of_range_rejected(self):
        # T20: 有効域 10〜90 %RH
        with pytest.raises(ValidationError, match="humidity"):
            Medium(humidity=95.0)

    def test_default_density(self):
        assert Medium().density == pytest.approx(1.204)
