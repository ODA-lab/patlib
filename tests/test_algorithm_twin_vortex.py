"""T78〜T82: twin / vortex アルゴリズムの振る舞いテスト(plan.md P8、design.md §2.5・§8-6/7)."""

import numpy as np
import pytest

from patlib.algorithms.registry import resolve
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.physics.gorkov import gorkov_potential
from patlib.propagation.point_source import PointSourceModel

ARRAY = TransducerArray.square_grid(n=8)
MEDIUM = Medium()
TARGET = (0.0, 0.0, 0.05)
MODEL = PointSourceModel()


def field_at(array, state, points):
    driven = array.with_drive(state.phases_array())
    return MODEL.compute_pressure(driven, MEDIUM, np.atleast_2d(points), precision="double")


class TestTwin:
    """T78: ターゲットで音圧ほぼ零・近傍に U 極小."""

    def test_pressure_null_and_trap(self):
        twin = resolve("twin").run(ARRAY, MEDIUM, [TARGET])
        focus = resolve("focus").run(ARRAY, MEDIUM, [TARGET])
        p_twin = abs(field_at(ARRAY, twin, TARGET)[0])
        p_focus = abs(field_at(ARRAY, focus, TARGET)[0])
        assert p_twin < 0.02 * p_focus  # 分割 π 加算で焦点が打ち消される

        # 分割面法線(x)方向の双璧の間、ターゲットに U 極小がある
        driven = ARRAY.with_drive(twin.phases_array())
        particle = Particle(radius=0.5e-3)
        delta = 1.5e-3
        offsets = [(0, 0, 0), (delta, 0, 0), (-delta, 0, 0)]
        pts = np.array([np.add(TARGET, o) for o in offsets])
        u = gorkov_potential(driven, MEDIUM, particle, pts, precision="double")
        assert u[0] < u[1] and u[0] < u[2]

    def test_split_offset_is_pi(self):
        twin = resolve("twin").run(ARRAY, MEDIUM, [TARGET])
        focus = resolve("focus").run(ARRAY, MEDIUM, [TARGET])
        diff = twin.phases_array() - focus.phases_array()
        assert set(np.round(np.unique(diff), 10)) == {0.0, np.round(np.pi, 10)}
        assert np.count_nonzero(diff) == len(ARRAY.transducers) // 2


class TestTwinDeterminism:
    """T79: 分割面上の素子は決定的に割り当てられる."""

    def test_repeated_runs_identical(self):
        # n=5(奇数)+ ターゲット x=0 で分割面(y-z 面)上に素子列ができる
        array = TransducerArray.square_grid(n=5)
        first = resolve("twin").run(array, MEDIUM, [TARGET])
        second = resolve("twin").run(array, MEDIUM, [TARGET])
        np.testing.assert_array_equal(first.phases_array(), second.phases_array())


class TestVortex:
    """T80〜T82: 位相巻数・軸上零・m=0・軸上素子."""

    def test_phase_winding_is_2pi_m(self):
        for charge in (1, 2):
            state = resolve("vortex").run(ARRAY, MEDIUM, [TARGET], charge=charge)
            # ターゲット軸まわりのリング上で音場位相を一周分積算
            angles = np.linspace(0.0, 2.0 * np.pi, 65)[:-1]
            radius = 2e-3
            ring = np.column_stack(
                [
                    TARGET[0] + radius * np.cos(angles),
                    TARGET[1] + radius * np.sin(angles),
                    np.full_like(angles, TARGET[2]),
                ]
            )
            p = field_at(ARRAY, state, ring)
            phase = np.angle(p)
            steps = np.diff(np.concatenate([phase, phase[:1]]))
            winding = np.sum(np.arctan2(np.sin(steps), np.cos(steps)))
            assert winding == pytest.approx(2.0 * np.pi * charge, abs=0.3)

    def test_axis_null_and_zero_charge(self):
        vortex = resolve("vortex").run(ARRAY, MEDIUM, [TARGET])
        focus = resolve("focus").run(ARRAY, MEDIUM, [TARGET])
        p_vortex = abs(field_at(ARRAY, vortex, TARGET)[0])
        p_focus = abs(field_at(ARRAY, focus, TARGET)[0])
        assert p_vortex < 0.02 * p_focus

        zero = resolve("vortex").run(ARRAY, MEDIUM, [TARGET], charge=0)
        np.testing.assert_allclose(zero.phases_array(), focus.phases_array())

    def test_element_on_target_axis(self):
        # T82: n=5(奇数)で原点素子がターゲット軸の真下 → 方位角 0 として有限値
        array = TransducerArray.square_grid(n=5)
        state = resolve("vortex").run(array, MEDIUM, [TARGET])
        assert np.isfinite(state.phases_array()).all()
