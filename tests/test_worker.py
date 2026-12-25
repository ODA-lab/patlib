"""T128〜T133: 計算スレッド ComputeWorker（subvolume-analysis P3、design §2.3・§5）."""

import time

import numpy as np
import pytest

from patlib.core.grid import Grid
from patlib.engine.field_service import FieldService
from patlib.engine.worker import ComputeWorker
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.propagation.point_source import PointSourceModel

ARRAY = TransducerArray.square_grid(n=2)
MEDIUM = Medium()
BOUNDS = ((-0.02, 0.02), (-0.02, 0.02), (0.02, 0.06))
ZERO = np.zeros(len(ARRAY.transducers))
ONES = np.ones(len(ARRAY.transducers))


class _SlowModel(PointSourceModel):
    """チャンクごとに待つ伝播モデル（中断・停止の再現用）."""

    def __init__(self, delay: float):
        super().__init__()
        self.delay = delay

    def compute_pressure_device(self, *args, **kwargs):
        time.sleep(self.delay)
        return super().compute_pressure_device(*args, **kwargs)


class _FailOnce(PointSourceModel):
    def __init__(self):
        super().__init__()
        self.failed = False

    def compute_pressure_device(self, *args, **kwargs):
        if not self.failed:
            self.failed = True
            raise RuntimeError("伝播モデルの故障（テスト）")
        return super().compute_pressure_device(*args, **kwargs)


def make_service(model=None, chunk_size=100000):
    low = Grid(bounds=BOUNDS, divisions=(6, 6, 6))
    high = Grid(bounds=BOUNDS, divisions=(12, 12, 12))
    return FieldService(ARRAY, MEDIUM, low, high, model=model, chunk_size=chunk_size)


def drain_until(worker, predicate, timeout=10.0):
    """UI タイマー相当のポーリング。predicate(events) が真になるまでイベントを集める."""
    events = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        events.extend(worker.poll())
        if predicate(events):
            return events
        time.sleep(0.01)
    raise AssertionError(f"タイムアウト。受信イベント: {[(e.kind, e.label) for e in events]}")


def finished(events, label=None):
    return [e for e in events if e.kind == "finished" and (label is None or e.label == label)]


@pytest.fixture
def worker():
    service = make_service()
    w = ComputeWorker(service)
    w.start()
    yield w
    w.stop()


class TestCompletion:
    """T128: 要求→ポーリングで finished と結果が届く."""

    def test_finished_within_time(self, worker):
        worker.submit(ZERO, "low")
        events = drain_until(worker, lambda ev: finished(ev, "low"))
        assert worker.service.current() is not None
        assert worker.service.current().resolution == "low"
        assert events[0].kind == "started"


class TestLatestOnly:
    """T129: 連続要求は最後の 1 件のみ完了."""

    def test_three_requests_one_finished(self):
        service = make_service(model=_SlowModel(0.02), chunk_size=64)  # high 12³ → 27 チャンク
        worker = ComputeWorker(service)
        worker.start()
        try:
            worker.submit(ZERO, "high")
            worker.submit(ZERO * 0.5 + 0.5, "high")
            worker.submit(ONES, "high")
            events = drain_until(worker, lambda ev: finished(ev, "high"), timeout=30.0)
            assert len(finished(events, "high")) == 1
            np.testing.assert_array_equal(service.current().phases, ONES)
        finally:
            worker.stop()


class TestStopAndJoin:
    """T130: 実行中の stop() は中断して 5 s 以内に join する."""

    def test_stop_joins_quickly(self):
        service = make_service(model=_SlowModel(0.05), chunk_size=32)  # high 1728 点 → 54 チャンク
        worker = ComputeWorker(service)
        worker.start()
        worker.submit(ZERO, "high")
        drain_until(worker, lambda ev: any(e.kind == "chunk" for e in ev))
        t0 = time.monotonic()
        joined = worker.stop(timeout=5.0)
        assert joined and (time.monotonic() - t0) < 5.0
        assert not worker.is_alive()
        assert service.current() is None  # 完了前に中断された


class TestFailurePropagation:
    """T131: 計算例外は failed イベント。スレッドは生存し次の要求を処理できる."""

    def test_failed_then_recover(self):
        service = make_service(model=_FailOnce())
        worker = ComputeWorker(service)
        worker.start()
        try:
            worker.submit(ZERO, "low")
            events = drain_until(worker, lambda ev: any(e.kind == "failed" for e in ev))
            assert "故障" in [e for e in events if e.kind == "failed"][0].message
            assert worker.is_alive()
            worker.submit(ZERO, "low")
            drain_until(worker, lambda ev: finished(ev, "low"))
            assert service.current() is not None
        finally:
            worker.stop()


class TestIdempotent:
    """T132: 同一要求の再送は同一結果."""

    def test_same_request_same_result(self, worker):
        worker.submit(ONES, "low")
        drain_until(worker, lambda ev: finished(ev, "low"))
        first = worker.service.current().pressure.copy()
        worker.submit(ONES, "low")
        drain_until(worker, lambda ev: len(finished(ev, "low")) >= 1)
        np.testing.assert_array_equal(worker.service.current().pressure, first)


class TestSyncCompat:
    """T133: ワーカー未使用の同期 API は Phase 1 と同じ振る舞い."""

    def test_process_pending_without_worker(self):
        service = make_service()
        service.submit(ZERO, "low")
        result = service.process_pending()
        assert result is not None and service.current() is result


class TestRegionAndSliceThroughWorker:
    """領域・断面要求もワーカー経由で完了し、結果は名前で参照できる."""

    def test_region_and_slice(self, worker):
        grid = Grid(bounds=((-0.01, 0.01), (-0.01, 0.01), (0.03, 0.05)), divisions=(3, 3, 3))
        worker.submit_region("r", ZERO, grid)
        worker.submit_slice(ZERO, (0.0, 0.0, 1.0), (0.0, 0.0, 0.04))
        drain_until(worker, lambda ev: finished(ev, "region:r") and finished(ev, "slice"))
        assert worker.service.current_region("r") is not None
        assert worker.service.current_slice() is not None


class TestStopDuringSliceAndRegion:
    """stop() は中断された断面・領域要求を再キューしない（再計算が走り続けない）."""

    def test_stop_does_not_requeue(self):
        low = Grid(bounds=BOUNDS, divisions=(4, 4, 4))
        service = FieldService(
            ARRAY, MEDIUM, low, low, model=_SlowModel(0.02), chunk_size=16, slice_divisions=64
        )
        worker = ComputeWorker(service)
        worker.start()
        worker.submit_slice(ZERO, (0.0, 0.0, 1.0), (0.0, 0.0, 0.04))  # 64²/16 = 256 チャンク
        worker.submit_region("r", ZERO, Grid(bounds=BOUNDS, divisions=(8, 8, 8)))
        drain_until(worker, lambda ev: any(e.kind == "chunk" for e in ev))
        t0 = time.monotonic()
        assert worker.stop(timeout=5.0)
        assert time.monotonic() - t0 < 2.0
        assert not service.has_pending()
        assert service.current_slice() is None and service.current_region("r") is None
