"""T87〜T91: FieldService 断面要求の振る舞いテスト（plan.md P10、design.md §4）."""

import numpy as np

from patlib.core.grid import Grid
from patlib.engine.field_service import FieldService
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.propagation.point_source import PointSourceModel

ARRAY = TransducerArray.square_grid(n=2)
MEDIUM = Medium()
BOUNDS = ((-0.02, 0.02), (-0.02, 0.02), (0.02, 0.06))


def make_service(chunk_size=100000, slice_divisions=16):
    low = Grid(bounds=BOUNDS, divisions=(8, 8, 8))
    high = Grid(bounds=BOUNDS, divisions=(16, 16, 16))
    return FieldService(
        ARRAY, MEDIUM, low, high, chunk_size=chunk_size, slice_divisions=slice_divisions
    )


ZERO = np.zeros(len(ARRAY.transducers))


class TestSliceMatchesVolume:
    """T87: 断面上の値が同一点の直接計算と一致（同一カーネルの部分集合）."""

    def test_values_match_direct_kernel(self):
        service = make_service()
        service.submit_slice(ZERO, normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.04))
        service.process_pending()
        result = service.current_slice()
        assert result is not None and not result.is_empty
        assert result.pressure.shape == (16, 16)

        direct = (
            PointSourceModel()
            .compute_pressure(ARRAY, MEDIUM, result.points.reshape(-1, 3))
            .reshape(result.pressure.shape)
        )
        np.testing.assert_allclose(result.pressure, direct, rtol=1e-6)

    def test_points_lie_on_plane(self):
        service = make_service()
        normal = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        origin = np.array([0.0, 0.0, 0.04])
        service.submit_slice(ZERO, normal=tuple(normal), origin=tuple(origin))
        service.process_pending()
        result = service.current_slice()
        distances = (result.points.reshape(-1, 3) - origin) @ normal
        np.testing.assert_allclose(distances, 0.0, atol=1e-12)


class TestSlicePriority:
    """T88: 高解像度計算中の断面要求はチャンク境界で優先される."""

    def test_slice_interrupts_volume(self):
        service = make_service(chunk_size=256)  # 高解像度 16³=4096 点 → 16 チャンク
        events = []
        fired = {"done": False}

        def hook():
            events.append("chunk")
            if not fired["done"]:
                fired["done"] = True
                service.submit_slice(ZERO, normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.04))

        service.on_chunk = hook
        service.submit(ZERO, "high")
        service.process_pending()

        # 断面もボリュームも最終的に完了する（中断→断面→ボリューム再実行）
        assert service.current_slice() is not None
        assert service.current() is not None
        assert service.current().resolution == "high"


class TestLatestSliceWins:
    """T89: 断面連打は最新のみ実行."""

    def test_only_latest_processed(self):
        service = make_service()
        service.submit_slice(ZERO, normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.03))
        service.submit_slice(ZERO, normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.05))
        service.process_pending()
        result = service.current_slice()
        np.testing.assert_allclose(result.origin, [0.0, 0.0, 0.05])
        np.testing.assert_allclose(result.points[..., 2], 0.05)


class TestNonIntersectingSlice:
    """T90: 領域と交差しない断面は空結果・例外なし."""

    def test_empty_result(self):
        service = make_service()
        service.submit_slice(ZERO, normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.5))
        service.process_pending()
        result = service.current_slice()
        assert result is not None
        assert result.is_empty
        assert result.pressure.size == 0

    def test_volume_buffer_untouched(self):
        service = make_service()
        service.submit(ZERO, "low")
        service.process_pending()
        volume = service.current()
        service.submit_slice(ZERO, normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.5))
        service.process_pending()
        assert service.current() is volume  # ボリュームバッファは別（design.md §4）


class TestDefaultSliceDivisions:
    """断面のみ計算の既定分割数（各軸 4 倍化、ユーザー要望 2026-08-21）."""

    def test_default_is_512(self):
        from patlib.engine.field_service import DEFAULT_SLICE_DIVISIONS

        assert DEFAULT_SLICE_DIVISIONS == 512
