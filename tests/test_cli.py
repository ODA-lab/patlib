"""T99〜T103: CLI（simulate / render）の振る舞いテスト（plan.md P13、design.md §6）."""

import subprocess
import sys

import numpy as np
import pytest

from patlib.data import array_io, zarr_io
from patlib.models.array import TransducerArray

PROJECT_YAML = """\
version: 1
array: arrays/main.csv
medium:
  absorption_enabled: false
particle:
  radius: 0.0005
grid:
  bounds: [[-0.01, 0.01], [-0.01, 0.01], [0.03, 0.05]]
  low_divisions: [4, 4, 4]
  high_divisions: [6, 6, 6]
algorithm:
  name: focus
  params:
    targets: [[0.0, 0.0, 0.04]]
solver:
  precision: single
output: fields/result.zarr
"""


def write_project(tmp_path, body=PROJECT_YAML):
    (tmp_path / "arrays").mkdir()
    array_io.write_csv(TransducerArray.square_grid(n=2), tmp_path / "arrays" / "main.csv")
    path = tmp_path / "project.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "patlib.cli.main", *map(str, args)],
        capture_output=True,
        text=True,
    )


class TestSimulate:
    """T99: 正常系で Zarr 生成・終了コード 0."""

    def test_normal_run(self, tmp_path):
        proc = run_cli("simulate", write_project(tmp_path))
        assert proc.returncode == 0, proc.stderr
        ds = zarr_io.load(tmp_path / "fields" / "result.zarr")
        assert ds["pressure_complex"].shape == (6, 6, 6)
        assert ds.attrs["patlib_dataset_version"] == 1


class TestReproducibility:
    """T100: simulate 2 回でデータ変数がビット同一."""

    def test_bit_identical(self, tmp_path):
        project = write_project(tmp_path)
        assert run_cli("simulate", project).returncode == 0
        first = zarr_io.load(tmp_path / "fields" / "result.zarr")["pressure_complex"].values
        assert run_cli("simulate", project, "--force").returncode == 0
        second = zarr_io.load(tmp_path / "fields" / "result.zarr")["pressure_complex"].values
        np.testing.assert_array_equal(first, second)


class TestErrors:
    """T101: 異常系は stderr メッセージ + 終了コード非 0."""

    def test_missing_project(self, tmp_path):
        proc = run_cli("simulate", tmp_path / "none.yaml")
        assert proc.returncode != 0
        assert proc.stderr.strip()

    def test_unknown_algorithm(self, tmp_path):
        body = PROJECT_YAML.replace("name: focus", "name: not_an_algorithm")
        proc = run_cli("simulate", write_project(tmp_path, body))
        assert proc.returncode != 0
        assert "not_an_algorithm" in proc.stderr

    def test_no_arguments(self):
        proc = run_cli()
        assert proc.returncode != 0


class TestOverwrite:
    """T103: 出力既存は拒否、--force で上書き."""

    def test_force_flag(self, tmp_path):
        project = write_project(tmp_path)
        assert run_cli("simulate", project).returncode == 0
        denied = run_cli("simulate", project)
        assert denied.returncode != 0
        assert "force" in denied.stderr
        assert run_cli("simulate", project, "--force").returncode == 0


class TestRenderHeadless:
    """T102: 表示初期化失敗時は PNG 保存へフォールバック."""

    @pytest.fixture()
    def saved_result(self, tmp_path):
        project = write_project(tmp_path)
        assert run_cli("simulate", project).returncode == 0
        return tmp_path / "fields" / "result.zarr"

    def test_png_fallback(self, saved_result, monkeypatch, capsys):
        from patlib.cli import main as cli_main
        from patlib.visualization.pyvista_view import DisplayInitError

        def fail_interactive(result, quantity):
            raise DisplayInitError("表示を初期化できません（ヘッドレス環境）")

        monkeypatch.setattr(cli_main, "_show_interactive", fail_interactive)
        code = cli_main.main(["render", str(saved_result)])
        assert code == 0
        png = saved_result.with_suffix(".png")
        assert png.exists() and png.stat().st_size > 0

    def test_explicit_png(self, saved_result, tmp_path):
        proc = run_cli("render", saved_result, "--png", tmp_path / "out.png")
        assert proc.returncode == 0, proc.stderr
        assert (tmp_path / "out.png").stat().st_size > 0


REGION_YAML = (
    PROJECT_YAML
    + """\
regions:
  - name: bed
    bounds: [[-0.005, 0.005], [-0.005, 0.005], [0.035, 0.045]]
    divisions: [3, 3, 3]
  - name: top
    center: [0.0, 0.0, 0.045]
    size: [0.01, 0.01, 0.004]
    pitch: 0.002
"""
)


class TestSimulateRegions:
    """T139〜T142: simulate の領域計算・保存（subvolume-analysis P5、design §2.5）."""

    def test_region_zarrs_created(self, tmp_path):  # T139
        proc = run_cli("simulate", write_project(tmp_path, REGION_YAML))
        assert proc.returncode == 0, proc.stderr
        fields = tmp_path / "fields"
        assert (fields / "result.zarr").exists()
        bed = zarr_io.load(fields / "result_bed.zarr")
        assert bed["pressure_complex"].shape == (3, 3, 3)
        assert bed.attrs["resolution"] == "region"
        np.testing.assert_allclose(bed.coords["x"].values[[0, -1]], [-0.005, 0.005])
        top = zarr_io.load(fields / "result_top.zarr")
        assert top["pressure_complex"].shape == (3, 6, 6)  # pitch 2 mm: 4 mm→3, 10 mm→6

    def test_region_only(self, tmp_path):  # T140
        proc = run_cli("simulate", write_project(tmp_path, REGION_YAML), "--region", "bed")
        assert proc.returncode == 0, proc.stderr
        fields = tmp_path / "fields"
        assert (fields / "result_bed.zarr").exists()
        assert not (fields / "result.zarr").exists()  # 全体は計算しない
        assert not (fields / "result_top.zarr").exists()

    def test_unknown_region_name(self, tmp_path):  # T141
        proc = run_cli("simulate", write_project(tmp_path, REGION_YAML), "--region", "nope")
        assert proc.returncode == 1
        assert "nope" in proc.stderr and "bed" in proc.stderr and "top" in proc.stderr

    def test_overwrite_protection_and_partial_cleanup(self, tmp_path, monkeypatch):  # T142
        from patlib.cli.main import main
        from patlib.data import zarr_io as zio

        path = write_project(tmp_path, REGION_YAML)
        assert main(["simulate", str(path), "--region", "bed"]) == 0
        assert main(["simulate", str(path), "--region", "bed"]) == 1  # 上書き拒否
        assert main(["simulate", str(path), "--region", "bed", "--force"]) == 0

        def broken_save(ds, out, force=False):
            out = type(out)(out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "partial").write_text("x")
            raise OSError("ディスク書込失敗（テスト）")

        monkeypatch.setattr(zio, "save", broken_save)
        with pytest.raises(OSError, match="書込失敗"):
            main(["simulate", str(path), "--region", "top"])
        assert not (tmp_path / "fields" / "result_top.zarr").exists()  # 部分ファイルが残らない


class TestRenderRegion:
    """T143: render は領域 Zarr も PNG 化できる."""

    def test_render_region_png(self, tmp_path):
        proc = run_cli("simulate", write_project(tmp_path, REGION_YAML), "--region", "bed")
        assert proc.returncode == 0, proc.stderr
        png = tmp_path / "bed.png"
        proc = run_cli("render", tmp_path / "fields" / "result_bed.zarr", "--png", png)
        assert proc.returncode == 0, proc.stderr
        assert png.exists() and png.stat().st_size > 0


class TestEvaluate:
    """T188〜T191: `patlib evaluate`（optimization-loop P6、design §3）."""

    @staticmethod
    def _inputs(tmp_path):
        import json

        import numpy as np

        from patlib.analysis import region_points as rp

        project_path = write_project(tmp_path)
        region = rp.RegionPoints(
            points=np.array([[0.0, 0.0, 0.038], [0.0, 0.0, 0.04], [0.0, 0.0, 0.042]]),
            voxel_size=np.array([1e-3, 1e-3, 1e-3]),
        )
        rp.write_json(region, tmp_path / "region.json")
        (tmp_path / "phases.json").write_text(json.dumps({"phases": [0.0, 0.5, 1.0, 1.5]}))
        (tmp_path / "base.json").write_text(json.dumps({"phases": [0.0, 0.0, 0.0, 0.0]}))
        return project_path

    def test_evaluate_normal(self, tmp_path):  # T188
        project_path = self._inputs(tmp_path)
        proc = run_cli(
            "evaluate",
            project_path,
            "--phases",
            tmp_path / "phases.json",
            "--region",
            tmp_path / "region.json",
        )
        assert proc.returncode == 0, proc.stderr
        assert "F_z 平均" in proc.stdout and "点数 | 3" in proc.stdout

    def test_evaluate_errors(self, tmp_path):  # T189
        import json

        project_path = self._inputs(tmp_path)
        proc = run_cli(
            "evaluate",
            project_path,
            "--phases",
            tmp_path / "missing.json",
            "--region",
            tmp_path / "region.json",
        )
        assert proc.returncode == 1 and "missing.json" in proc.stderr
        (tmp_path / "short.json").write_text(json.dumps({"phases": [0.0, 0.1]}))
        proc = run_cli(
            "evaluate",
            project_path,
            "--phases",
            tmp_path / "short.json",
            "--region",
            tmp_path / "region.json",
        )
        assert proc.returncode == 1 and "素子数" in proc.stderr

    def test_baseline_deltas(self, tmp_path):  # T190
        project_path = self._inputs(tmp_path)
        proc = run_cli(
            "evaluate",
            project_path,
            "--phases",
            tmp_path / "phases.json",
            "--region",
            tmp_path / "region.json",
            "--baseline",
            tmp_path / "base.json",
        )
        assert proc.returncode == 0, proc.stderr
        rows = [ln for ln in proc.stdout.splitlines() if ln.startswith("| F_z 平均")]
        assert rows and ("+" in rows[0] or "-" in rows[0].split("|")[3])

    def test_prompt_and_accept_outputs(self, tmp_path):  # T191
        project_path = self._inputs(tmp_path)
        proc = run_cli(
            "evaluate",
            project_path,
            "--phases",
            tmp_path / "phases.json",
            "--region",
            tmp_path / "region.json",
            "--prompt-out",
            tmp_path / "prompt.md",
            "--accept-out",
            tmp_path / "accepted.json",
        )
        assert proc.returncode == 0, proc.stderr
        text = (tmp_path / "prompt.md").read_text(encoding="utf-8")
        assert "## 出力形式" in text and "## 強化領域" in text
        from patlib.analysis.proposal import load_accepted

        assert load_accepted(tmp_path / "accepted.json").metadata["algorithm"] == "manual"
