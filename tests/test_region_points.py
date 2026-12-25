"""T169〜T174: 座標リスト RegionPoints の出力・読込（optimization-loop P3、design §2.3）."""

import json

import numpy as np
import pytest

from patlib.analysis import region_points as rp
from patlib.core.grid import Grid
from patlib.visualization.paint import PaintMask

GRID = Grid(bounds=((-0.02, 0.02), (-0.02, 0.02), (0.02, 0.06)), divisions=(9, 9, 9))


def painted(radius=0.012):
    pm = PaintMask(GRID, radius=radius)
    pm.paint((0, 0, 1), (0.0, 0.0, 0.04))
    pm.paint((0, 1, 0), (0.0, 0.0, 0.05))
    return pm


class TestRoundtrip:
    def test_json_roundtrip_and_order(self, tmp_path):  # T169
        region = rp.from_paint(painted(), source_project="p.yaml")
        assert (
            region.count == 39
        )  # z 断面 21 点 + y 断面 21 点 − 重複 3 点（半径 12 mm、5 mm 格子）
        order = np.lexsort((region.points[:, 0], region.points[:, 1], region.points[:, 2]))
        np.testing.assert_array_equal(order, np.arange(region.count))
        path = tmp_path / "r.json"
        rp.write_json(region, path)
        back = rp.read_json(path)
        np.testing.assert_array_equal(back.points, region.points)
        np.testing.assert_array_equal(back.voxel_size, region.voxel_size)
        assert back.metadata["source_project"] == "p.yaml"

    def test_write_failure_propagates(self, tmp_path, monkeypatch):
        region = rp.from_paint(painted())

        def boom(self, *a, **k):
            raise OSError("書込失敗（テスト）")

        monkeypatch.setattr(type(tmp_path), "write_text", boom)
        with pytest.raises(OSError, match="書込失敗"):
            rp.write_json(region, tmp_path / "r.json")

    def test_csv(self, tmp_path):  # T170
        region = rp.from_paint(painted())
        path = tmp_path / "r.csv"
        rp.write_csv(region, path)
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "x,y,z" and len(lines) == region.count + 1
        back = rp.read_csv(path)
        np.testing.assert_allclose(back.points, region.points)


class TestValidation:
    def test_empty(self):  # T171
        with pytest.raises(ValueError, match="領域が空"):
            rp.from_paint(PaintMask(GRID))

    def test_limit(self):  # T172
        pts = np.zeros((rp.MAX_POINTS + 1, 3))
        with pytest.raises(ValueError, match="上限"):
            rp._validate_points(pts)
        rp._validate_points(np.zeros((rp.MAX_POINTS, 3)))  # ちょうど上限は可

    def test_bad_json(self, tmp_path):  # T173
        bad_shape = tmp_path / "a.json"
        bad_shape.write_text(json.dumps({"points": [[0, 0], [1, 1]]}), encoding="utf-8")
        with pytest.raises(ValueError, match="\\(N, 3\\)"):
            rp.read_json(bad_shape)
        nan = tmp_path / "b.json"
        nan.write_text(json.dumps({"points": [[0, 0, 0], [1, None, 1]]}), encoding="utf-8")
        with pytest.raises(ValueError, match="2 行目"):
            rp.read_json(nan)
        broken = tmp_path / "c.json"
        broken.write_text("{not json", encoding="utf-8")
        with pytest.raises(ValueError, match="解析"):
            rp.read_json(broken)
        csv_bad = tmp_path / "d.csv"
        csv_bad.write_text("x,y,z\n0,0,0\n1,abc,1\n", encoding="utf-8")
        with pytest.raises(ValueError, match="3 行目"):
            rp.read_csv(csv_bad)

    def test_metadata(self, tmp_path):  # T174
        region = rp.from_paint(painted(), source_project="opt_small.yaml")
        path = tmp_path / "r.json"
        rp.write_json(region, path)
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in ("voxel_size", "grid", "created", "source_project"):
            assert key in data
        assert data["grid"]["divisions"] == [9, 9, 9]
        lo, hi = region.bounding_box()
        assert np.all(lo <= hi)
