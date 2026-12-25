"""T48・T107: examples/phase0_demo の振る舞いテスト（plan.md P11 / Phase 1 P15）."""

import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent


class TestBenchMode:
    """T48 / T107: ベンチマークモードは断面計測を含むレポートを出力し終了コード 0."""

    def test_bench_runs_headless_and_reports(self):
        # 既定解像度（128³/384³）は CPU で数分かかるため、テストは縮小解像度で実行する
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "examples.phase0_demo",
                "--bench",
                "--repeats",
                "2",
                "--low-res",
                "12",
                "--high-res",
                "16",
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert proc.returncode == 0, proc.stderr
        for keyword in (
            "計測レポート",
            "solve_lowres",
            "solve_highres",
            "solve_slice",  # T107: 断面のみ計算の計測（目標 100 ms 以下の記録）
            "transfer",
            "backend",
        ):
            assert keyword in proc.stdout, proc.stdout


class TestArrayOption:
    """デモの片面 / 対向アレイ切替（--array、ユーザー要望 2026-08-18）."""

    def test_single_and_opposed_services(self):
        from examples.phase0_demo import build_service

        single = build_service(array_kind="single")
        assert len(single.array.transducers) == 16 * 16
        opposed = build_service(array_kind="opposed")
        assert len(opposed.array.transducers) == 2 * 16 * 16
        zs = opposed.array.positions()[:, 2]
        normals = opposed.array.normals()
        assert np.allclose(normals[zs < 0.05], [0, 0, 1])
        assert np.allclose(normals[zs > 0.05], [0, 0, -1])

    def test_unknown_array_kind(self):
        import pytest
        from examples.phase0_demo import build_service

        with pytest.raises(ValueError):
            build_service(array_kind="ring")


class TestResolutionOptions:
    """デモの解像度指定（--low-res / --high-res。既定 4 倍化に伴う調整口、2026-08-21）."""

    def test_default_resolutions_are_quadrupled(self):
        from examples.phase0_demo import build_service

        service = build_service()
        assert service.grid("low").divisions == (128, 128, 128)
        assert service.grid("high").divisions == (384, 384, 384)

    def test_resolution_overrides(self):
        from examples.phase0_demo import build_service

        service = build_service(low_res=24, high_res=48)
        assert service.grid("low").divisions == (24, 24, 24)
        assert service.grid("high").divisions == (48, 48, 48)

    def test_invalid_resolution(self):
        import pytest
        from examples.phase0_demo import build_service

        with pytest.raises(ValueError):
            build_service(low_res=0)


class TestViewOption:
    """デモの表示モード切替（--view volume|slice、ユーザー要望 2026-08-21）."""

    def test_view_option_reaches_viewer(self, monkeypatch):
        import examples.phase0_demo as demo

        calls = {}
        monkeypatch.setattr(
            demo,
            "run_viewer",
            lambda service, focus, view_mode, **kw: calls.update(view_mode=view_mode),
        )
        assert demo.main(["--view", "slice"]) == 0
        assert calls["view_mode"] == "slice"
        assert demo.main([]) == 0
        assert calls["view_mode"] == "volume"

    def test_unknown_view_rejected(self):
        import pytest
        from examples.phase0_demo import main

        with pytest.raises(SystemExit):
            main(["--view", "hologram"])


class TestExampleProjects:
    """examples/projects のプロジェクト一式が読込可能であること."""

    def test_example_projects_load(self):
        from patlib.data import project

        examples = sorted((REPO / "examples" / "projects").glob("*.yaml"))
        assert len(examples) >= 3  # 片面 focus / 対向 twin / 縮小環境 opt_small
        for path in examples:
            loaded = project.load(path)
            assert len(loaded.array.transducers) >= 128  # 縮小環境（対向 8×8）を含む


class TestSplRangeOption:
    """デモの SPL 表示範囲オプション（--spl-range LO HI、ユーザー要望 2026-08-21）."""

    def test_range_reaches_viewer(self, monkeypatch):
        import examples.phase0_demo as demo

        calls = {}
        monkeypatch.setattr(
            demo,
            "run_viewer",
            lambda service, focus, view_mode, value_range=None, **kw: calls.update(
                value_range=value_range
            ),
        )
        assert demo.main(["--spl-range", "130", "150"]) == 0
        assert calls["value_range"] == (130.0, 150.0)
        assert demo.main([]) == 0
        assert calls["value_range"] is None

    def test_invalid_range_rejected(self):
        import pytest
        from examples.phase0_demo import main

        with pytest.raises(SystemExit):
            main(["--spl-range", "150"])  # 値は 2 つ必要
        with pytest.raises(SystemExit):
            main(["--spl-range", "150", "130"])  # LO < HI が必要


class TestRegionAndSlicesOptions:
    """T156〜T157: デモの --region / --region-res / --slices（subvolume-analysis P7）."""

    def test_region_and_slices_reach_viewer(self, monkeypatch):
        import examples.phase0_demo as demo
        import numpy as np

        calls = {}
        monkeypatch.setattr(demo, "run_viewer", lambda service, focus, **kw: calls.update(kw))
        argv = ["--region", "-20", "20", "-20", "20", "70", "100", "--region-res", "16"]
        assert demo.main([*argv, "--slices", "z", "5"]) == 0
        grid = calls["region_grid"]
        np.testing.assert_allclose(grid.bounds, ((-0.02, 0.02), (-0.02, 0.02), (0.07, 0.10)))
        assert grid.divisions == (16, 16, 16)
        assert calls["slices"] == ("z", 5)
        assert demo.main([]) == 0
        assert calls["region_grid"] is None and calls["slices"] is None

    def test_invalid_region_and_slices(self):
        import pytest
        from examples.phase0_demo import main

        with pytest.raises(SystemExit):
            main(["--region", "-20", "20", "-20", "20", "70"])  # 6 値必要
        with pytest.raises(SystemExit):
            main(["--region", "20", "-20", "-20", "20", "70", "100"])  # min < max
        with pytest.raises(SystemExit):
            main(["--slices", "w", "5"])  # 軸不正
        with pytest.raises(SystemExit):
            main(["--slices", "z", "0"])  # 枚数 0


class TestScaledEnvironment:
    """T159〜T160: 縮小環境（optimization-loop P1）."""

    def test_small_project_is_fast(self):  # T159
        import time

        from patlib.data import project
        from patlib.engine.field_service import FieldService
        from patlib.physics.focus import focus_phases

        loaded = project.load(REPO / "examples" / "projects" / "opt_small.yaml")
        assert len(loaded.array.transducers) == 128
        low, high = loaded.config.grid.to_grids()
        service = FieldService(loaded.array, loaded.config.medium, low, high)
        service.warmup()
        t0 = time.perf_counter()
        service.submit(focus_phases(service.array, service.medium, (0, 0, 0.0425)), "low")
        service.process_pending()
        assert time.perf_counter() - t0 < 1.0

    def test_compare_scaled_node_spacing(self, tmp_path):  # T160
        from examples import compare_scaled

        results = compare_scaled.run(tmp_path, slice_div=96, save_figure=True)
        assert (tmp_path / "scaled_equivalence.png").exists()
        for r in results:
            assert 0.8 < r["spacing_ratio"] < 1.2, r  # 節間隔 = λ/2 ± 20 %
            assert r["bed_below_focus"]


class TestArrayOrientation:
    """アレイ姿勢の比較（縦置き / 横置き、ユーザー要望 2026-09-28）."""

    def test_compare_orientation(self, tmp_path):
        import pytest
        from examples import compare_orientation

        results = compare_orientation.run(tmp_path, slice_div=96, save_figure=True)
        assert (tmp_path / "orientation_comparison.png").exists()
        assert len(results) == 2
        for r in results:
            # 分割面（音圧ゼロ面）上の退化した断面を掴んでいないこと
            assert r["spl_max"] > 150.0, r
            assert 1.0 < r["spacing_m"] / r["half_wavelength_m"] < 1.4, r
        assert results[0]["axis"] == "z" and results[1]["axis"] == "x"
        # 横置き（分割面が y = 0）だけ断面を λ/2 ずらす
        assert results[0]["y_offset_mm"] == 0.0
        assert results[1]["y_offset_mm"] == pytest.approx(4.29, abs=0.1)


class TestResolutionComparison:
    """中央付近の低解像度／高解像度比較（ユーザー要望 2026-09-28）."""

    def test_compare_resolution(self, tmp_path):
        import pytest
        from examples import compare_resolution

        results = compare_resolution.run(tmp_path, low=21, high=41, save_figure=True)
        assert (tmp_path / "resolution_comparison.png").exists()
        assert len(results) == 2
        low, high = results
        assert low["pitch_mm"] > high["pitch_mm"]  # 高解像度のほうが刻みが細かい
        assert high["samples"][0] > low["samples"][0]  # 窓内の点数が増える
        assert high["spl"].max() > 150.0
        # 既定は XZ 面（横軸 x・縦軸 z）。横置き twin の分割面 y = 0 は避ける
        assert low["plane"] == "xz" and low["h_axis"] == "x"
        assert low["fixed_axis"] == "y" and abs(low["fixed_mm"]) > 1.0
        # 粗い格子が取った面へ高解像度側も合わせる（同じ物理面を比べる）
        assert high["fixed_mm"] == pytest.approx(low["fixed_mm"], abs=0.5)


class TestLevitationRegion:
    """浮揚領域の判定解像度依存性（ユーザー要望 2026-09-28）."""

    def test_levitation_region(self, tmp_path):
        from examples import levitation_region

        results = levitation_region.run(tmp_path, resolutions=(32, 81), save_figure=True)
        assert (tmp_path / "levitation_region.png").exists()
        coarse, fine = results
        # 判定グリッドが粗いほど支持条件（F_z >= mg）を取りこぼす
        assert fine["margin"].max() > coarse["margin"].max()
        assert int(fine["support"].sum()) > int(coarse["support"].sum())
        # 井戸条件は重力項に支配され、中央高さ（z = 85 mm）では満たされない
        assert int(coarse["well"].sum()) == 0
        assert int(coarse["mask"].sum()) == 0


class TestProjectAndPaintOptions:
    """T198〜T200: デモの --project / --paint-out（optimization-loop P8）."""

    def test_project_option(self, monkeypatch):  # T198
        import examples.phase0_demo as demo

        calls = {}

        def fake_viewer(service, focus, **kw):
            calls["service"] = service
            calls["focus"] = focus
            calls.update(kw)

        monkeypatch.setattr(demo, "run_viewer", fake_viewer)
        path = REPO / "examples" / "projects" / "opt_small.yaml"
        assert demo.main(["--project", str(path)]) == 0
        assert len(calls["service"].array.transducers) == 128
        # 表示グリッドはプロジェクトの 8³/16³ ではなくデモ既定（領域だけ引き継ぐ）
        assert calls["service"].grid("low").divisions == (128, 128, 128)
        assert calls["service"].grid("low").bounds[2] == (0.0025, 0.0825)
        assert calls["focus"] == (0.0, 0.0, 0.0425)
        assert calls["particle"].radius == 0.0005

    def test_paint_out_option(self, monkeypatch, tmp_path):  # T199
        import examples.phase0_demo as demo

        calls = {}
        monkeypatch.setattr(demo, "run_viewer", lambda service, focus, **kw: calls.update(kw))
        assert demo.main(["--paint-out", str(tmp_path / "r.json")]) == 0
        assert calls["paint_out"] == str(tmp_path / "r.json")
        assert demo.main([]) == 0 and calls["paint_out"] is None

    def test_missing_project(self, tmp_path):  # T200
        from examples.phase0_demo import main

        assert main(["--project", str(tmp_path / "nope.yaml")]) == 1


class TestPaintBoxOption:
    """--paint-box: ウィンドウなしで直方体領域を出力（囲み方改善 2026-09-01）."""

    def test_paint_box_headless(self, monkeypatch, tmp_path):
        import json

        import examples.phase0_demo as demo

        def fail_viewer(*_a, **_k):
            raise AssertionError("--paint-box ではビューアを起動しない")

        monkeypatch.setattr(demo, "run_viewer", fail_viewer)
        out = tmp_path / "box.json"
        rc = demo.main(
            [
                "--project",
                "examples/projects/opt_small.yaml",
                "--low-res",
                "16",
                "--paint-box",
                "-6",
                "6",
                "-6",
                "6",
                "38",
                "44",
                "--paint-out",
                str(out),
            ]
        )
        assert rc == 0
        data = json.loads(out.read_text())
        pts = np.asarray(data["points"])
        assert len(pts) > 0
        assert pts[:, 0].min() >= -0.0065 and pts[:, 0].max() <= 0.0065
        assert pts[:, 2].min() >= 0.0375 and pts[:, 2].max() <= 0.0445
        np.testing.assert_allclose(data["box_bounds_mm"], [[-6, -6, 38], [6, 6, 44]])
        assert (tmp_path / "box.csv").exists()

    def test_paint_box_invalid(self, tmp_path):
        import pytest
        from examples.phase0_demo import main

        out = str(tmp_path / "box.json")
        with pytest.raises(SystemExit):
            main(["--paint-box", "6", "-6", "-6", "6", "38", "44", "--paint-out", out])  # min<max
        with pytest.raises(SystemExit):
            main(["--paint-box", "-6", "6", "-6", "6", "38", "--paint-out", out])  # 6 値必要
        with pytest.raises(SystemExit):
            main(["--paint-box", "-6", "6", "-6", "6", "38", "44"])  # --paint-out 必須
