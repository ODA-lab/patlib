"""T73〜T75: algorithms 基盤の振る舞いテスト（plan.md P6、design.md §2.5）."""

import numpy as np
import pytest

from patlib.algorithms.base import PATAlgorithm, PATState
from patlib.algorithms.registry import UnknownAlgorithmError, available, register, resolve
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium

ARRAY = TransducerArray.square_grid(n=3)
MEDIUM = Medium()


@register("_test_constant")
class ConstantAlgorithm(PATAlgorithm):
    """テスト用: 全素子同位相を返すだけのアルゴリズム."""

    def solve(self, array, medium, targets, **params):
        return PATState(
            phases=[0.5] * len(array.transducers),
            frequency=float(array.frequencies()[0]),
            metadata={"targets": np.asarray(targets).tolist()},
        )


class TestRegistry:
    """T73: 登録・名前解決・未知名."""

    def test_resolve_registered(self):
        algo = resolve("_test_constant")
        assert isinstance(algo, ConstantAlgorithm)
        assert "_test_constant" in available()

    def test_unknown_name_lists_available(self):
        with pytest.raises(UnknownAlgorithmError, match="_test_constant"):
            resolve("no_such_algorithm")


class TestPATState:
    """T74: 実行で PATState が返り runtime が記録される."""

    def test_run_records_runtime_and_phases(self):
        algo = resolve("_test_constant")
        state = algo.run(ARRAY, MEDIUM, [(0.0, 0.0, 0.05)])
        assert len(state.phases) == len(ARRAY.transducers)
        assert state.runtime > 0.0
        assert state.frequency == pytest.approx(40e3)
        assert state.objective_values == []
        assert state.convergence_history == []

    def test_phases_as_numpy(self):
        state = resolve("_test_constant").run(ARRAY, MEDIUM, [(0.0, 0.0, 0.05)])
        arr = state.phases_array()
        assert isinstance(arr, np.ndarray)
        assert arr.shape == (len(ARRAY.transducers),)


class TestMultiTargetInterface:
    """T75: 複数点ターゲットの受理（Phase 2 の GS-PAT と同一 I/F）."""

    def test_accepts_point_list(self):
        targets = [(0.0, 0.0, 0.05), (0.01, 0.0, 0.06), (-0.01, 0.0, 0.04)]
        state = resolve("_test_constant").run(ARRAY, MEDIUM, targets)
        assert len(state.metadata["targets"]) == 3
