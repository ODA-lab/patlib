"""T40〜T45: engine.field_service / engine.timing の振る舞いテスト（plan.md P9）."""

import gc

import numpy as np
import pytest

from patlib.core.grid import Grid
from patlib.engine.field_service import FieldService
from patlib.engine.timing import TimingReport
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.physics.focus import focus_phases

BOUNDS = ((-0.02, 0.02), (-0.02, 0.02), (0.02, 0.08))
LOW = Grid(bounds=BOUNDS, divisions=(4, 4, 4))
HIGH = Grid(bounds=BOUNDS, divisions=(16, 16, 16))


def make_service(**kwargs) -> FieldService:
    arr = TransducerArray.square_grid(n=2, pitch=0.01)
    return FieldService(
        array=arr,
        medium=Medium(),
        low_grid=LOW,
        high_grid=HIGH,
        chunk_size=kwargs.pop("chunk_size", 100),
        **kwargs,
    )


def focus_for(service: FieldService, xyz) -> np.ndarray:
    return focus_phases(service.array, service.medium, xyz)


class TestDoubleBuffer:
    """T40: 表示中バッファは計算完了（交換）まで不変."""

    def test_current_unchanged_during_processing(self):
        service = make_service()
        service.submit(focus_for(service, (0, 0, 0.05)), resolution="low")
        first = service.process_pending()
        assert service.current() is first

        seen_during_compute = []
        service.on_chunk = lambda: seen_during_compute.append(service.current())
        service.submit(focus_for(service, (0.01, 0, 0.05)), resolution="high")
        second = service.process_pending()

        # 計算中に観測した current() はすべて交換前の結果のまま
        assert len(seen_during_compute) > 1
        assert all(r is first for r in seen_during_compute)
        assert service.current() is second


class TestLatestRequestWins:
    """T41: 要求連打では最新のみ実行され、順序逆転しない."""

    def test_only_latest_request_is_computed(self):
        service = make_service()
        stale = focus_for(service, (0, 0, 0.03))
        latest = focus_for(service, (0, 0, 0.07))
        service.submit(stale, resolution="low")
        service.submit(latest, resolution="low")

        result = service.process_pending()
        assert not service.has_pending()

        expected = service.compute_direct(latest, LOW)
        np.testing.assert_array_equal(result.pressure, expected)


class TestHighResInterruption:
    """T42: 高解像度計算中の新要求で高解像度を破棄し低解像度を優先."""

    def test_high_res_aborted_by_new_request(self):
        service = make_service()
        low_phases = focus_for(service, (0, 0, 0.05))

        fired = []

        def interrupt_once():
            if not fired:
                fired.append(True)
                service.submit(low_phases, resolution="low")

        service.on_chunk = interrupt_once
        service.submit(focus_for(service, (0.01, 0.01, 0.06)), resolution="high")
        result = service.process_pending()

        # 中断された高解像度は current にならず、低解像度が最新結果になる
        assert result.resolution == "low"
        assert service.current() is result
        np.testing.assert_array_equal(result.pressure, service.compute_direct(low_phases, LOW))


class TestIdempotency:
    """T43: 同一入力はビットレベルで同一結果."""

    def test_bitwise_identical_results(self):
        service = make_service()
        phases = focus_for(service, (0, 0, 0.05))
        service.submit(phases, resolution="low")
        r1 = service.process_pending()
        service.submit(phases, resolution="low")
        r2 = service.process_pending()
        np.testing.assert_array_equal(r1.pressure, r2.pressure)


class TestTimingReport:
    """T44: 計測レポートに全区間の統計と環境情報が含まれる."""

    def test_report_contains_sections_and_environment(self):
        ticks = iter(float(i) for i in range(10_000))
        report = TimingReport(clock=lambda: next(ticks))
        service = make_service(timing=report)
        service.submit(focus_for(service, (0, 0, 0.05)), resolution="low")
        service.process_pending()
        service.submit(focus_for(service, (0, 0, 0.05)), resolution="high")
        service.process_pending()

        text = report.format()
        for section in ("solve_lowres", "solve_highres", "transfer"):
            assert section in text, text
        # 環境情報: バックエンド・デバイス・グリッド・素子数
        assert "backend" in text
        assert "4" in text  # 素子数
        stats = report.stats()
        assert stats["solve_lowres"]["count"] >= 1
        assert stats["transfer"]["count"] >= 1
        assert all(v["mean"] >= 0 for v in stats.values())

    def test_measure_context_manager(self):
        ticks = iter([0.0, 1.5])
        report = TimingReport(clock=lambda: next(ticks))
        with report.measure("solve_lowres"):
            pass
        assert report.stats()["solve_lowres"]["max"] == pytest.approx(1.5)


class TestSubscriberLifecycle:
    """T45: 受け手消滅後の計算完了は例外なく破棄."""

    def test_dead_subscriber_is_ignored(self):
        service = make_service()

        class Receiver:
            def __init__(self):
                self.results = []

            def on_result(self, result):
                self.results.append(result)

        receiver = Receiver()
        service.subscribe(receiver.on_result)
        service.submit(focus_for(service, (0, 0, 0.05)), resolution="low")
        service.process_pending()
        assert len(receiver.results) == 1

        del receiver
        gc.collect()
        service.submit(focus_for(service, (0, 0, 0.06)), resolution="low")
        result = service.process_pending()  # 例外が出ないこと
        assert result is not None
        assert service.current() is result


class TestNoPending:
    """境界: 要求なしで process_pending を呼んでも安全."""

    def test_process_without_pending_returns_none(self):
        service = make_service()
        assert service.process_pending() is None
