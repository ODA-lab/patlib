"""T181〜T187: プロンプト生成と提案の評価（optimization-loop P5、design §2.5〜§2.6）."""

import json

import numpy as np
import pytest

from patlib.analysis import metrics as mt
from patlib.analysis import prompt as pr
from patlib.analysis import proposal as pp
from patlib.analysis.region_points import RegionPoints
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.physics.focus import focus_phases

MEDIUM = Medium(absorption_enabled=False)
PARTICLE = Particle(radius=0.5e-3)
ARRAY = TransducerArray.opposed_pair(n=4, pitch=0.01, separation=0.06, amplitude=3.0)
PHASES = focus_phases(ARRAY, MEDIUM, (0.0, 0.0, 0.03))
N = len(ARRAY.transducers)


def region(count=8):
    z = np.linspace(0.028, 0.032, count)
    pts = np.stack([np.zeros(count), np.zeros(count), z], axis=-1)
    return RegionPoints(points=pts, voxel_size=np.array([5e-4] * 3))


class TestPrompt:
    def test_required_sections(self, tmp_path):  # T181
        reg = region()
        metrics = mt.evaluate(ARRAY.with_drive(PHASES), MEDIUM, PARTICLE, reg, "double")
        text = pr.build_prompt(ARRAY, MEDIUM, reg, PHASES, metrics)
        for section in pr.REQUIRED_SECTIONS:
            assert f"## {section}" in text
        assert f"[<{N} 個の rad 値>]" in text
        assert "全点 [m]:" in text  # 8 点は本文に全点
        saved = pr.save_prompt(text, tmp_path / "prompt.md")
        assert saved.read_text(encoding="utf-8") == text

    def test_large_region_is_summarized(self):  # T182
        big = RegionPoints(
            points=np.random.default_rng(0).uniform(-0.01, 0.01, size=(10_000, 3)),
            voxel_size=np.array([1e-3] * 3),
        )
        metrics = mt.Metrics(0.0, 0.0, 0.0, 0.0, 10_000)
        text = pr.build_prompt(ARRAY, MEDIUM, big, PHASES, metrics, attachment_name="reg.json")
        assert "点数: 10000" in text and "バウンディングボックス" in text
        assert "代表点" in text and "`reg.json`" in text
        assert text.count("\n  - [") <= 10  # 全点は本文に載せない

    def test_wrong_phase_length(self):
        with pytest.raises(ValueError, match="素子数"):
            pr.build_prompt(ARRAY, MEDIUM, region(), PHASES[:-1], mt.Metrics(0, 0, 0, 0, 1))


class TestProposal:
    def test_accept_manual_compatible_json(self, tmp_path):  # T183
        path = tmp_path / "p.json"
        phases = (PHASES + 7.0).tolist()  # wrap されていない値
        path.write_text(json.dumps({"phases": phases, "comment": "test"}), encoding="utf-8")
        prop = pp.load_proposal(path, N)
        assert prop.phases.shape == (N,)
        assert np.all(prop.phases >= -np.pi) and np.all(prop.phases < np.pi)
        np.testing.assert_allclose(np.exp(1j * prop.phases), np.exp(1j * np.asarray(phases)))
        assert prop.notes == {"comment": "test"}

    @pytest.mark.parametrize(
        ("data", "match"),
        [
            ({"phases": [0.0] * (N - 1)}, "素子数"),
            ({"phases": None}, "null"),
            ({"phases": []}, "素子数"),
            ({}, "欠落"),
        ],
    )
    def test_length_and_null(self, data, match):  # T184
        with pytest.raises(ValueError, match=match):
            pp.parse_phases(data, N)

    def test_non_finite_and_strings(self):  # T185
        bad = [0.0] * N
        bad[3] = float("nan")
        with pytest.raises(ValueError, match="非有限"):
            pp.parse_phases({"phases": bad}, N)
        with pytest.raises(ValueError, match="数値以外"):
            pp.parse_phases({"phases": ["abc"] * N}, N)
        with pytest.raises(ValueError, match="文字列"):
            pp.parse_phases({"phases": "0,1,2"}, N)

    def test_evaluate_with_baseline_and_table(self):  # T186
        reg = region()
        prop = pp.Proposal(phases=pp.normalize_phases(PHASES + np.pi))  # 全素子 π 反転
        evaluated = pp.evaluate_proposal(
            ARRAY, MEDIUM, PARTICLE, reg, prop, baseline_phases=PHASES, precision="double"
        )
        assert evaluated.metrics is not None
        assert set(evaluated.metrics.deltas) == set(mt.METRIC_KEYS)
        # 全素子同時に π 反転しても音場の |p| は不変 → SPL 平均の差分はほぼ 0
        assert evaluated.metrics.deltas["spl_mean"] == pytest.approx(0.0, abs=1e-6)
        table = mt.format_table(evaluated.metrics)
        assert "差分" in table and "F_z 平均" in table

    def test_accept_and_reload(self, tmp_path):  # T187
        reg = region()
        prop = pp.Proposal(phases=pp.normalize_phases(PHASES), source="llm")
        prop = pp.evaluate_proposal(ARRAY, MEDIUM, PARTICLE, reg, prop, precision="double")
        path = tmp_path / "accepted.json"
        state = pp.accept(prop, ARRAY, path)
        assert state.metadata["algorithm"] == "manual" and "fz_mean" in state.metadata["metrics"]
        back = pp.load_accepted(path)
        np.testing.assert_allclose(back.phases_array(), prop.phases)
        assert back.frequency == pytest.approx(40e3)
