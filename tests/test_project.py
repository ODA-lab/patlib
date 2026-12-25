"""T96〜T98: data.project の振る舞いテスト（plan.md P12、design.md §5.1・§6）."""

import numpy as np
import pytest

from patlib.data import array_io, project
from patlib.models.array import TransducerArray

YAML_BODY = """\
version: 1
array: arrays/main.csv
medium:
  temperature: 25.0
  absorption_enabled: false
particle:
  radius: 0.0005
grid:
  bounds: [[-0.02, 0.02], [-0.02, 0.02], [0.02, 0.06]]
  low_divisions: [8, 8, 8]
  high_divisions: [16, 16, 16]
algorithm:
  name: focus
  params:
    targets: [[0.0, 0.0, 0.04]]
solver:
  precision: double
output: fields/result.zarr
"""


def write_project(tmp_path, body=YAML_BODY):
    (tmp_path / "arrays").mkdir()
    array_io.write_csv(TransducerArray.square_grid(n=3), tmp_path / "arrays" / "main.csv")
    path = tmp_path / "project.yaml"
    path.write_text(body, encoding="utf-8")
    return path


class TestLoad:
    """T96: 正常読込・相対パス解決."""

    def test_load_and_resolve(self, tmp_path):
        loaded = project.load(write_project(tmp_path))
        assert loaded.config.version == 1
        assert loaded.config.medium.temperature == 25.0
        assert loaded.config.medium.absorption_enabled is False
        assert loaded.config.particle.radius == pytest.approx(5e-4)
        assert loaded.config.algorithm.name == "focus"
        assert loaded.config.solver.precision == "double"
        assert loaded.array_path == tmp_path / "arrays" / "main.csv"
        assert loaded.output_path == tmp_path / "fields" / "result.zarr"
        assert len(loaded.array.transducers) == 9
        low, high = loaded.config.grid.to_grids()
        assert low.divisions == (8, 8, 8)
        assert high.divisions == (16, 16, 16)
        np.testing.assert_allclose(low.bounds, ((-0.02, 0.02), (-0.02, 0.02), (0.02, 0.06)))


class TestVersionAndUnknownKeys:
    """T97: 未知 version は明示エラー、未知キーは警告して無視."""

    def test_unknown_version(self, tmp_path):
        body = YAML_BODY.replace("version: 1", "version: 999")
        with pytest.raises(ValueError, match="version"):
            project.load(write_project(tmp_path, body))

    def test_unknown_key_warns(self, tmp_path):
        body = YAML_BODY + "future_feature: enabled\n"
        with pytest.warns(UserWarning, match="future_feature"):
            loaded = project.load(write_project(tmp_path, body))
        assert loaded.config.version == 1


class TestMissingReference:
    """T98: 参照ファイル欠落は絶対パス付き例外."""

    def test_missing_array_file(self, tmp_path):
        path = tmp_path / "project.yaml"
        path.write_text(YAML_BODY, encoding="utf-8")  # arrays/main.csv を作らない
        with pytest.raises(FileNotFoundError, match=str(tmp_path / "arrays" / "main.csv")):
            project.load(path)


class TestSaveRoundtrip:
    """保存 → 読込の往復."""

    def test_roundtrip(self, tmp_path):
        loaded = project.load(write_project(tmp_path))
        out = tmp_path / "copy.yaml"
        project.save(loaded.config, out)
        again = project.load(out)
        assert again.config == loaded.config


REGIONS_BODY = (
    YAML_BODY
    + """\
regions:
  - name: bed
    bounds: [[-0.01, 0.01], [-0.01, 0.01], [0.03, 0.05]]
    divisions: [5, 5, 5]
  - name: focus_zone
    center: [0.0, 0.0, 0.04]
    size: [0.02, 0.02, 0.02]
    pitch: 0.005
"""
)


class TestRegions:
    """T134〜T138: project.yaml の regions（subvolume-analysis P4、design §2.5）."""

    def test_omitted_and_empty(self, tmp_path):  # T134
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        loaded = project.load(write_project(tmp_path / "a"))
        assert loaded.config.regions == [] and loaded.config.region_grids() == {}
        loaded = project.load(write_project(tmp_path / "b", YAML_BODY + "regions: []\n"))
        assert loaded.config.regions == []

    def test_bounds_and_center_size_normalize(self, tmp_path):  # T135
        loaded = project.load(write_project(tmp_path, REGIONS_BODY))
        grids = loaded.config.region_grids()
        assert list(grids) == ["bed", "focus_zone"]
        np.testing.assert_allclose(
            grids["bed"].bounds, ((-0.01, 0.01), (-0.01, 0.01), (0.03, 0.05))
        )
        np.testing.assert_allclose(
            grids["focus_zone"].bounds, ((-0.01, 0.01), (-0.01, 0.01), (0.03, 0.05))
        )

    def test_divisions_and_pitch(self, tmp_path):  # T136
        grids = project.load(write_project(tmp_path, REGIONS_BODY)).config.region_grids()
        assert grids["bed"].divisions == (5, 5, 5)
        assert grids["focus_zone"].divisions == (5, 5, 5)  # floor(0.02/0.005)+1

    @pytest.mark.parametrize(
        ("body", "match"),
        [
            (
                "regions:\n  - name: a\n    bounds: [[0, 0.01], [0, 0.01], [0, 0.01]]\n"
                "    divisions: [2, 2, 2]\n  - name: a\n"
                "    bounds: [[0, 0.01], [0, 0.01], [0, 0.01]]\n"
                "    divisions: [2, 2, 2]\n",
                "重複",
            ),
            (
                "regions:\n  - name: bad\n    bounds: [[0.01, 0.0], [0, 0.01], [0, 0.01]]\n"
                "    divisions: [2, 2, 2]\n",
                "bad",
            ),
            (
                "regions:\n  - name: both\n    bounds: [[0, 0.01], [0, 0.01], [0, 0.01]]\n"
                "    center: [0, 0, 0]\n    size: [0.01, 0.01, 0.01]\n    divisions: [2, 2, 2]\n",
                "どちらか一方",
            ),
            (
                "regions:\n  - name: nores\n    bounds: [[0, 0.01], [0, 0.01], [0, 0.01]]\n",
                "どちらか一方",
            ),
            (
                "regions:\n  - name: p\n    bounds: [[0, 0.01], [0, 0.01], [0, 0.01]]\n"
                "    pitch: 0\n",
                "pitch",
            ),
        ],
    )
    def test_invalid_regions(self, tmp_path, body, match):  # T137
        with pytest.raises(ValueError, match=match):
            project.load(write_project(tmp_path, YAML_BODY + body))

    def test_save_roundtrip_with_regions(self, tmp_path):  # T138
        loaded = project.load(write_project(tmp_path, REGIONS_BODY))
        out = tmp_path / "copy.yaml"
        project.save(loaded.config, out)
        (tmp_path / "arrays").exists()
        reloaded = project.load(out)
        assert reloaded.config == loaded.config
        assert reloaded.config.region_grids()["focus_zone"].divisions == (5, 5, 5)
