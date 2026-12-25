"""T76〜T77: focus / manual アルゴリズムの振る舞いテスト（plan.md P7、design.md §2.5）."""

import numpy as np
import pytest

from patlib.algorithms.registry import resolve
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.physics.focus import focus_phases

ARRAY = TransducerArray.square_grid(n=4)
MEDIUM = Medium()
TARGET = (0.01, -0.005, 0.06)


class TestFocus:
    """T76: focus が physics.focus と同一位相."""

    def test_matches_physics_focus(self):
        state = resolve("focus").run(ARRAY, MEDIUM, [TARGET])
        np.testing.assert_allclose(state.phases_array(), focus_phases(ARRAY, MEDIUM, TARGET))
        assert state.frequency == pytest.approx(40e3)
        assert state.runtime > 0.0

    def test_uses_first_target_only(self):
        multi = resolve("focus").run(ARRAY, MEDIUM, [TARGET, (0.0, 0.0, 0.03)])
        single = resolve("focus").run(ARRAY, MEDIUM, [TARGET])
        np.testing.assert_allclose(multi.phases_array(), single.phases_array())


class TestManual:
    """T77: manual の恒等再現と長さ検証."""

    def test_identity(self):
        phases = np.linspace(-4.0, 7.0, len(ARRAY.transducers))  # wrap されない値も含む
        state = resolve("manual").run(ARRAY, MEDIUM, [TARGET], phases=phases)
        np.testing.assert_allclose(state.phases_array(), phases)

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="素子数"):
            resolve("manual").run(ARRAY, MEDIUM, [TARGET], phases=[0.0, 1.0])

    def test_missing_phases(self):
        with pytest.raises(ValueError, match="phases"):
            resolve("manual").run(ARRAY, MEDIUM, [TARGET])
