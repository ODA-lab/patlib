"""T38〜T39: physics.focus の振る舞いテスト（plan.md P8）."""

import numpy as np
import pytest

from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.transducer import Transducer
from patlib.physics.focus import focus_phases
from patlib.propagation.point_source import PointSourceModel

MODEL = PointSourceModel()
MEDIUM = Medium()


def field_at(array, xyz) -> complex:
    pts = np.array([[list(xyz)]], dtype=np.float64)
    return complex(MODEL.compute_pressure(array, MEDIUM, pts, precision="double")[0, 0])


class TestFocusPhases:
    """T38: Focus 位相で全素子寄与が焦点で同位相になる."""

    def test_focus_amplitude_equals_sum_of_individual_amplitudes(self):
        arr = TransducerArray.square_grid(n=4, pitch=0.01)
        focal = (0.005, -0.003, 0.08)
        phases = focus_phases(arr, MEDIUM, focal)
        driven = arr.with_drive(phases)

        # 各素子単独の寄与振幅の和 = コヒーレント和の振幅なら全寄与が同位相
        total = abs(field_at(driven, focal))
        individual_sum = sum(
            abs(field_at(TransducerArray(name="s", transducers=[t]), focal))
            for t in driven.transducers
        )
        assert total == pytest.approx(individual_sum, rel=1e-9)

    def test_focus_beats_unfocused_field(self):
        arr = TransducerArray.square_grid(n=4, pitch=0.01)
        focal = (0.0, 0.0, 0.08)
        driven = arr.with_drive(focus_phases(arr, MEDIUM, focal))
        assert abs(field_at(driven, focal)) >= abs(field_at(arr, focal))

    def test_phase_count_matches_elements(self):
        arr = TransducerArray.square_grid(n=3, pitch=0.01)
        assert focus_phases(arr, MEDIUM, (0.0, 0.0, 0.1)).shape == (9,)


class TestFocusOutsideGrid:
    """T39: 焦点はグリッド範囲外でも物理的に有効."""

    def test_far_focus_is_computed_normally(self):
        arr = TransducerArray.square_grid(n=2, pitch=0.01)
        focal = (1.0, 1.0, 2.0)  # 表示グリッドの外側
        phases = focus_phases(arr, MEDIUM, focal)
        assert np.all(np.isfinite(phases))
        driven = arr.with_drive(phases)
        total = abs(field_at(driven, focal))
        individual_sum = sum(
            abs(field_at(TransducerArray(name="s", transducers=[t]), focal))
            for t in driven.transducers
        )
        assert total == pytest.approx(individual_sum, rel=1e-9)


class TestSingleElement:
    """境界: 素子 1 個でも成立."""

    def test_single_element(self):
        arr = TransducerArray(name="one", transducers=[Transducer(id=0, position=(0, 0, 0))])
        phases = focus_phases(arr, MEDIUM, (0.0, 0.0, 0.1))
        assert phases.shape == (1,)
        assert np.isfinite(phases[0])
