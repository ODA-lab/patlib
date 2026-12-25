"""T119〜T127: FieldService 領域要求と進捗イベント（subvolume-analysis P2、design §2.2〜§2.3）."""

import numpy as np
import pytest

from patlib.core.grid import Grid, GridMemoryError
from patlib.engine.field_service import FieldService, ProgressEvent
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.propagation.point_source import PointSourceModel

ARRAY = TransducerArray.square_grid(n=2)
MEDIUM = Medium()
BOUNDS = ((-0.02, 0.02), (-0.02, 0.02), (0.02, 0.06))
ZERO = np.zeros(len(ARRAY.transducers))
ONES = np.ones(len(ARRAY.transducers))


def make_service(chunk_size=100000, **kwargs):
    low = Grid(bounds=BOUNDS, divisions=(8, 8, 8))
    high = Grid(bounds=BOUNDS, divisions=(16, 16, 16))
    return FieldService(
        ARRAY, MEDIUM, low, high, chunk_size=chunk_size, slice_divisions=8, **kwargs
    )


def region_grid(divisions=(4, 4, 4)):
    return Grid(bounds=((-0.01, 0.01), (-0.01, 0.01), (0.03, 0.05)), divisions=divisions)


def finished_labels(events):
    return [e.label for e in events if e.kind == "finished"]


class TestRegionMatchesVolume:
    """T119: 領域結果は同一点の全体結果と一致する（既知解）."""

    def test_values_match(self):
        service = make_service()
        # 低解像度 8³ の格子点の部分集合と一致する領域（x,y: index 2..5、z: index 2..5）
        x, y, z = service.grid("low").axes("double")
        grid = Grid(bounds=((x[2], x[5]), (y[2], y[5]), (z[2], z[5])), divisions=(4, 4, 4))
        service.submit(ONES, "low")
        service.submit_region("sub", ONES, grid)
        service.process_pending()
        low = service.current().pressure
        region = service.current_region("sub")
        assert region is not None and region.resolution == "region" and region.name == "sub"
        np.testing.assert_allclose(region.pressure, low[2:6, 2:6, 2:6], rtol=1e-5)
        direct = PointSourceModel().compute_pressure(ARRAY.with_drive(ONES), MEDIUM, grid.points())
        np.testing.assert_allclose(region.pressure, direct, rtol=1e-5)


class TestPriority:
    """T120: 完了順は 断面 > 低解像度 > 領域 > 高解像度."""

    def test_low_before_region_before_high(self):
        service = make_service()
        events = []
        service.on_progress = events.append
        service.submit(ZERO, "high")
        service.submit_region("r", ZERO, region_grid())
        service.submit(ZERO, "low")  # ボリューム要求は最新のみ（high は置き換わる）
        service.process_pending()
        assert finished_labels(events) == ["low", "region:r"]

    def test_slice_then_region_then_high(self):
        service = make_service(chunk_size=256)  # high 16³ → 16 チャンク
        events = []
        service.on_progress = events.append
        fired = {"done": False}

        def hook():
            if not fired["done"]:
                fired["done"] = True
                service.submit_region("r", ZERO, region_grid())
                service.submit_slice(ZERO, normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.04))

        service.on_chunk = hook
        service.submit(ZERO, "high")
        service.process_pending()
        assert finished_labels(events) == ["slice", "region:r", "high"]
        assert service.current().resolution == "high"
        assert service.current_region("r") is not None


class TestLatestPerName:
    """T121: 同名領域は最後の要求のみ。別名は両方計算."""

    def test_latest_only_per_name(self):
        service = make_service()
        events = []
        service.on_progress = events.append
        service.submit_region("a", ZERO, region_grid((2, 2, 2)))
        service.submit_region("a", ONES, region_grid((3, 3, 3)))
        service.submit_region("b", ZERO, region_grid((2, 2, 2)))
        service.process_pending()
        assert finished_labels(events) == ["region:a", "region:b"]
        assert service.current_region("a").grid.divisions == (3, 3, 3)
        np.testing.assert_array_equal(service.current_region("a").phases, ONES)


class TestInterruptAndRequeue:
    """T122: 領域計算中の断面要求はチャンク境界で中断し、断面後に領域を再実行."""

    def test_region_requeued_after_slice(self):
        service = make_service(chunk_size=64)  # 領域 8³=512 点 → 8 チャンク
        events = []
        service.on_progress = events.append
        fired = {"done": False}

        def hook():
            if not fired["done"]:
                fired["done"] = True
                service.submit_slice(ZERO, normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.04))

        service.on_chunk = hook
        service.submit_region("r", ZERO, region_grid((8, 8, 8)))
        service.process_pending()
        kinds = [(e.kind, e.label) for e in events]
        assert ("interrupted", "region:r") in kinds
        assert finished_labels(events) == ["slice", "region:r"]


class TestProgressEvents:
    """T123〜T124: 進捗イベントの順序・総数・中断."""

    def test_started_chunks_finished(self):  # T123
        service = make_service(chunk_size=100)  # low 8³=512 点 → 6 チャンク
        events = []
        service.on_progress = events.append
        service.submit(ZERO, "low")
        service.process_pending()
        kinds = [e.kind for e in events]
        assert kinds == ["started"] + ["chunk"] * 6 + ["finished"]
        assert events[0].total == 6 and events[0].label == "low"
        assert [e.done for e in events if e.kind == "chunk"] == list(range(1, 7))
        assert events[-1].done == 6 and events[-1].elapsed_s >= 0.0
        assert all(isinstance(e, ProgressEvent) for e in events)

    def test_interrupted_once_then_restart(self):  # T124
        service = make_service(chunk_size=256)
        events = []
        service.on_progress = events.append
        fired = {"done": False}

        def hook():
            if not fired["done"]:
                fired["done"] = True
                service.submit(ONES, "high")  # 新しいボリューム要求で中断

        service.on_chunk = hook
        service.submit(ZERO, "high")
        service.process_pending()
        kinds = [e.kind for e in events]
        assert kinds.count("interrupted") == 1
        assert kinds.index("interrupted") < len(kinds) - 1
        assert kinds[kinds.index("interrupted") + 1] == "started"
        np.testing.assert_array_equal(service.current().phases, ONES)


class _FailOnce(PointSourceModel):
    def __init__(self):
        super().__init__()
        self.failed = False

    def compute_pressure_device(self, *args, **kwargs):
        if not self.failed:
            self.failed = True
            raise RuntimeError("伝播モデルの故障（テスト）")
        return super().compute_pressure_device(*args, **kwargs)


class TestFailure:
    """T125: 計算の例外は failed イベントになり、サービスは次の要求を処理できる."""

    def test_failed_event_then_recover(self):
        low = Grid(bounds=BOUNDS, divisions=(4, 4, 4))
        service = FieldService(ARRAY, MEDIUM, low, low, model=_FailOnce())
        events = []
        service.on_progress = events.append
        service.submit(ZERO, "low")
        service.process_pending()  # 例外は伝搬しない
        failed = [e for e in events if e.kind == "failed"]
        assert len(failed) == 1 and "故障" in failed[0].message
        assert service.current() is None
        service.submit(ZERO, "low")
        service.process_pending()
        assert service.current() is not None

    def test_raises_when_no_listener(self):
        low = Grid(bounds=BOUNDS, divisions=(4, 4, 4))
        service = FieldService(ARRAY, MEDIUM, low, low, model=_FailOnce())
        service.submit(ZERO, "low")
        with pytest.raises(RuntimeError, match="故障"):
            service.process_pending()


class TestRegionBoundaries:
    """T126〜T127: 非交差領域・メモリ上限."""

    def test_region_outside_volume(self):  # T126
        service = make_service()
        outside = Grid(bounds=((0.1, 0.12), (0.1, 0.12), (0.1, 0.12)), divisions=(3, 3, 3))
        service.submit_region("far", ZERO, outside)
        service.process_pending()
        result = service.current_region("far")
        assert result.pressure.shape == (3, 3, 3)
        assert np.isfinite(result.pressure).all()
        assert result.grid == outside

    def test_memory_limit_rejects_before_compute(self):  # T127
        service = make_service(memory_limit_bytes=32 * 1024)  # 32 KiB（high 16³ がちょうど通る）
        with pytest.raises(GridMemoryError, match="上限"):
            service.submit_region("big", ZERO, region_grid((32, 32, 32)))  # 256 KiB
        assert not service.has_pending()
        service.submit_region("ok", ZERO, region_grid((8, 8, 8)))  # 4 KiB
        service.process_pending()
        assert service.current_region("ok") is not None
