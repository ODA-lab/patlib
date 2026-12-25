"""T54〜T60: data.array_io / OpposedPair の振る舞いテスト（plan.md P2、design.md §5.3）."""

import numpy as np
import pytest

from patlib.data import array_io
from patlib.models.array import TransducerArray


def write(tmp_path, text, name="array.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


class TestCsvMinimal:
    """T54: 最小列（x,y,z）は MA40S4S 既定値で補完."""

    def test_minimal_columns(self, tmp_path):
        path = write(tmp_path, "x,y,z\n0,0,0\n0.01,0,0\n")
        arr = array_io.read_csv(path)
        assert len(arr.transducers) == 2
        t = arr.transducers[0]
        assert t.frequency == pytest.approx(40e3)
        assert t.radius == pytest.approx(4.95e-3)
        assert t.directivity_model == "ma40s4s"
        assert t.normal == pytest.approx((0.0, 0.0, 1.0))
        assert [t.id for t in arr.transducers] == [0, 1]


class TestCsvRoundtrip:
    """T55: 全列往復."""

    def test_full_roundtrip(self, tmp_path):
        original = TransducerArray.square_grid(n=3, pitch=0.012, name="rt")
        original = original.with_drive(np.linspace(-3, 9, 9))  # wrap されない位相も含む
        path = tmp_path / "out.csv"
        array_io.write_csv(original, path)
        loaded = array_io.read_csv(path, name="rt")
        assert len(loaded.transducers) == 9
        for a, b in zip(original.transducers, loaded.transducers, strict=True):
            assert a.id == b.id
            assert a.position == pytest.approx(b.position)
            assert a.normal == pytest.approx(b.normal)
            assert a.phase == pytest.approx(b.phase)
            assert a.amplitude == pytest.approx(b.amplitude)
            assert a.enabled == b.enabled


class TestCsvErrors:
    """T56〜T57: 空・不正値は行番号付きエラー."""

    def test_empty_file(self, tmp_path):
        with pytest.raises(ValueError, match="0 件|素子が"):
            array_io.read_csv(write(tmp_path, ""))

    def test_header_only(self, tmp_path):
        with pytest.raises(ValueError, match="0 件|素子が"):
            array_io.read_csv(write(tmp_path, "x,y,z\n"))

    def test_missing_required_column(self, tmp_path):
        with pytest.raises(ValueError, match="[xyz]"):
            array_io.read_csv(write(tmp_path, "x,y\n0,0\n"))

    def test_non_numeric_with_row_number(self, tmp_path):
        with pytest.raises(ValueError, match="3"):  # データ 2 行目 = ファイル 3 行目
            array_io.read_csv(write(tmp_path, "x,y,z\n0,0,0\nabc,0,0\n"))

    def test_nan_with_row_number(self, tmp_path):
        with pytest.raises(ValueError, match="2"):
            array_io.read_csv(write(tmp_path, "x,y,z\nnan,0,0\n"))

    def test_zero_normal_with_row_number(self, tmp_path):
        with pytest.raises(ValueError, match="2"):
            array_io.read_csv(write(tmp_path, "x,y,z,nx,ny,nz\n0,0,0,0,0,0\n"))

    def test_duplicate_id_with_row_number(self, tmp_path):
        with pytest.raises(ValueError, match="3"):
            array_io.read_csv(write(tmp_path, "id,x,y,z\n5,0,0,0\n5,0.01,0,0\n"))


class TestJsonRoundtrip:
    """T58: JSON 往復."""

    def test_roundtrip(self, tmp_path):
        original = TransducerArray.square_grid(n=2, pitch=0.01, name="json_rt")
        path = tmp_path / "array.json"
        array_io.write_json(original, path)
        loaded = array_io.read_json(path)
        assert loaded == original


class TestOpposedPair:
    """T59〜T60: 対向アレイ生成器."""

    def test_generation(self):
        arr = TransducerArray.opposed_pair(n=4, pitch=0.01, separation=0.1)
        assert len(arr.transducers) == 32  # 2 × 4²
        ids = [t.id for t in arr.transducers]
        assert len(set(ids)) == 32  # id 一意
        normals = arr.normals()
        zs = arr.positions()[:, 2]
        # 下段: z=0 で +z 向き、上段: z=0.1 で −z 向き
        assert np.allclose(normals[zs < 0.05], [0, 0, 1])
        assert np.allclose(normals[zs > 0.05], [0, 0, -1])
        assert np.allclose(np.unique(np.round(zs, 12)), [0.0, 0.1])

    def test_invalid_parameters(self):
        with pytest.raises(ValueError):
            TransducerArray.opposed_pair(n=4, pitch=0.01, separation=0.0)
        with pytest.raises(ValueError):
            TransducerArray.opposed_pair(n=0, pitch=0.01, separation=0.1)
