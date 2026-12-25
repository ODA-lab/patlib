"""フィールド計算サービス（design.md §1, §5〜§7）.

低解像度／高解像度の計算要求を管理する。

- 最新要求のみ実行: submit は保留中の要求を置き換える（スライダー連打対策）
- 中断: 高解像度計算はチャンク境界で新要求を検知して破棄する
- ダブルバッファ: 計算完了まで current() の結果を差し替えない
- 計測: solve（デバイス同期込み）と JAX→NumPy 転送を分離して記録する
- 受け手: subscriber は弱参照で保持し、消滅していれば通知を静かに破棄する
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from dataclasses import dataclass

import jax
import numpy as np

from patlib.core.grid import DEFAULT_MEMORY_LIMIT_BYTES, Grid
from patlib.core.types import Precision
from patlib.engine.timing import TimingReport
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.propagation.point_source import DEFAULT_CHUNK_SIZE, PointSourceModel

logger = logging.getLogger(__name__)

Resolution = str  # "low" | "high"

#: 断面のみ計算の既定分割数（512×512、cross-cutting.md）
#: 2026-08-21 ユーザー要望で 64 → 256 → 512 に引き上げ
DEFAULT_SLICE_DIVISIONS = 512


@dataclass(frozen=True)
class FieldResult:
    """1 回の場計算の結果（表示層へは NumPy のみ渡す）."""

    pressure: np.ndarray  # 複素音圧 (Nz, Ny, Nx) [Pa]
    grid: Grid
    resolution: Resolution
    solve_seconds: float
    transfer_seconds: float
    #: この結果を生成した駆動位相 (N,)（派生量の再計算用。不明なら None）
    phases: np.ndarray | None = None
    #: 領域結果の名前（resolution="region" のとき。全体結果は None）
    name: str | None = None


@dataclass(frozen=True)
class ProgressEvent:
    """計算進捗の通知（subvolume-analysis design §2.3。描画はエンジンが知らない）.

    kind: started / chunk / interrupted / finished / failed
    label: "low" / "high" / "slice" / "region:<name>"
    """

    kind: str
    label: str
    done: int
    total: int
    elapsed_s: float
    message: str = ""


@dataclass(frozen=True)
class SliceResult:
    """断面のみ計算の結果（design.md §4。3D ボリュームとは別バッファ）."""

    pressure: np.ndarray  # 複素音圧 (Nv, Nu) [Pa]（空断面は size 0）
    points: np.ndarray  # 観測点 (Nv, Nu, 3) [m]
    normal: np.ndarray  # 断面法線（単位ベクトル）
    origin: np.ndarray  # 断面通過点 [m]
    u_axis: np.ndarray  # 面内基底 u（単位ベクトル）
    v_axis: np.ndarray  # 面内基底 v（単位ベクトル）
    u_coords: np.ndarray  # origin からの面内座標 (Nu,) [m]
    v_coords: np.ndarray  # origin からの面内座標 (Nv,) [m]
    solve_seconds: float
    transfer_seconds: float
    phases: np.ndarray | None = None

    @property
    def is_empty(self) -> bool:
        """断面が表示領域と交差しなかったか."""
        return self.pressure.size == 0


def _plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """法線から面内正規直交基底 (n, u, v) を決定的に構成する."""
    n = np.asarray(normal, dtype=np.float64)
    length = np.linalg.norm(n)
    if length < 1e-12:
        raise ValueError(f"断面法線が零ベクトルです: {normal}")
    n = n / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, n)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    return n, u, v


class FieldService:
    """計算要求管理・ダブルバッファ・計測（engine 層の中核）."""

    def __init__(
        self,
        array: TransducerArray,
        medium: Medium,
        low_grid: Grid,
        high_grid: Grid,
        model: PointSourceModel | None = None,
        precision: Precision = "single",
        timing: TimingReport | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        slice_divisions: int = DEFAULT_SLICE_DIVISIONS,
        memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES,
    ) -> None:
        self.array = array
        self.medium = medium
        self._memory_limit = memory_limit_bytes
        self._grids: dict[Resolution, Grid] = {"low": low_grid, "high": high_grid}
        for grid in self._grids.values():
            grid.validate_memory(precision, limit_bytes=memory_limit_bytes)
        #: 名前付き領域要求（名前ごと最新のみ）と領域結果（design §2.2）
        self._pending_regions: dict[str, tuple[np.ndarray, Grid]] = {}
        self._front_regions: dict[str, FieldResult] = {}
        self._region_subscriber: weakref.ref | weakref.WeakMethod | None = None
        #: 進捗イベントの受け手（None なら通知せず、計算例外はそのまま伝搬する）
        self.on_progress: Callable[[ProgressEvent], None] | None = None
        self._model = model or PointSourceModel()
        self._precision: Precision = precision
        self.timing = timing or TimingReport()
        self._chunk_size = chunk_size
        self._front: FieldResult | None = None
        self.last_phases: np.ndarray | None = None
        self._pending: tuple[np.ndarray, Resolution] | None = None
        self._slice_divisions = slice_divisions
        self._pending_slice: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._front_slice: SliceResult | None = None
        self._slice_subscriber: weakref.ref | weakref.WeakMethod | None = None
        self._generation = 0
        self._cancelled = False
        self._subscriber: weakref.ref | weakref.WeakMethod | None = None
        #: チャンク完了ごとに呼ばれるフック（GUI のイベント処理・テスト用）
        self.on_chunk: Callable[[], None] | None = None

        self.timing.set_context(
            elements=len(array.transducers),
            grid_low=low_grid.divisions,
            grid_high=high_grid.divisions,
            precision=precision,
        )
        backend = jax.default_backend()
        if backend == "cpu":
            logger.info("JAX バックエンド: cpu（GPU なし。性能目標の判定対象外）")
        else:
            logger.info("JAX バックエンド: %s", backend)

    # ---- 要求管理 ----

    def submit(self, phases: np.ndarray, resolution: Resolution = "low") -> None:
        """計算要求を登録する。保留中の要求は最新のもので置き換えられる."""
        if resolution not in self._grids:
            raise ValueError(f"未知の解像度種別です: {resolution!r}（low / high）")
        if len(phases) != len(self.array.transducers):
            raise ValueError(
                f"位相数 {len(phases)} が素子数 {len(self.array.transducers)} と一致しません"
            )
        drive = np.array(phases, dtype=np.float64)
        self._pending = (drive, resolution)
        #: 最後に要求された駆動位相（表示層のアレイ位相カラー用）
        self.last_phases = drive
        self._generation += 1

    def submit_slice(
        self,
        phases: np.ndarray,
        normal: tuple[float, float, float],
        origin: tuple[float, float, float],
    ) -> None:
        """断面のみ計算の要求を登録する（design.md §4。最新のみ実行）.

        normal・origin は現在の切断面の法線と通過点 [m]。
        断面要求はボリューム要求より優先され、実行中のボリューム計算を
        チャンク境界で中断する（ボリューム要求は破棄されず後で再実行される）。
        """
        if len(phases) != len(self.array.transducers):
            raise ValueError(
                f"位相数 {len(phases)} が素子数 {len(self.array.transducers)} と一致しません"
            )
        drive = np.array(phases, dtype=np.float64)
        self._pending_slice = (
            drive,
            np.asarray(normal, dtype=np.float64),
            np.asarray(origin, dtype=np.float64),
        )
        self.last_phases = drive
        self._generation += 1

    def current_slice(self) -> SliceResult | None:
        """断面バッファの最新結果（3D ボリュームとは独立）."""
        return self._front_slice

    def subscribe_slice(self, callback: Callable[[SliceResult], None]) -> None:
        """断面結果の通知先を登録する（弱参照）."""
        if hasattr(callback, "__self__"):
            self._slice_subscriber = weakref.WeakMethod(callback)
        else:
            self._slice_subscriber = weakref.ref(callback)

    def submit_region(self, name: str, phases: np.ndarray, grid: Grid) -> None:
        """名前付き部分空間の計算要求を登録する（design §2.2。名前ごと最新のみ）.

        メモリ上限の検証は計算前（登録時）に行い、超過は GridMemoryError。
        優先度は 断面 > 低解像度 > 領域 > 高解像度。
        """
        if not name:
            raise ValueError("領域名が空です")
        if len(phases) != len(self.array.transducers):
            raise ValueError(
                f"位相数 {len(phases)} が素子数 {len(self.array.transducers)} と一致しません"
            )
        grid.validate_memory(self._precision, limit_bytes=self._memory_limit)
        drive = np.array(phases, dtype=np.float64)
        self._pending_regions.pop(name, None)
        self._pending_regions[name] = (drive, grid)
        self.last_phases = drive
        self._generation += 1

    def cancel(self) -> None:
        """保留中の要求を破棄し、実行中の計算をチャンク境界で中断させる（停止処理用）."""
        self._pending = None
        self._pending_slice = None
        self._pending_regions.clear()
        self._cancelled = True  # 中断された要求の再キューを抑止する
        self._generation += 1

    def current_region(self, name: str) -> FieldResult | None:
        """領域結果の最新（完了済みのみ）."""
        return self._front_regions.get(name)

    def region_names(self) -> list[str]:
        """完了済み領域結果の名前一覧."""
        return list(self._front_regions)

    def subscribe_region(self, callback: Callable[[str, FieldResult], None]) -> None:
        """領域結果の通知先（弱参照）。callback(name, result)."""
        if hasattr(callback, "__self__"):
            self._region_subscriber = weakref.WeakMethod(callback)
        else:
            self._region_subscriber = weakref.ref(callback)

    def has_pending(self) -> bool:
        return (
            self._pending is not None
            or self._pending_slice is not None
            or bool(self._pending_regions)
        )

    def grid(self, resolution: Resolution) -> Grid:
        """解像度種別に対応するグリッド定義を返す."""
        return self._grids[resolution]

    @property
    def precision(self) -> Precision:
        """計算精度（派生量サービスが同一精度で計算するための公開）."""
        return self._precision

    def current(self) -> FieldResult | None:
        """表示用の最新結果（交換完了済みのもののみ）."""
        return self._front

    def subscribe(self, callback: Callable[[FieldResult], None]) -> None:
        """結果通知先を登録する（弱参照。受け手消滅時は通知を破棄）."""
        if hasattr(callback, "__self__"):
            self._subscriber = weakref.WeakMethod(callback)
        else:
            self._subscriber = weakref.ref(callback)

    # ---- 計算 ----

    def process_pending(self) -> FieldResult | None:
        """保留中の要求を処理する。断面要求を優先し、中断時は新要求を続けて処理する.

        戻り値は最後に完了したボリューム結果（保留なしの場合 None）。
        断面結果は current_slice() / subscribe_slice で参照する。
        """
        completed: FieldResult | None = None
        self._cancelled = False
        while self.has_pending():
            if self._cancelled:
                # cancel(): 中断で再キューされた要求も含めてすべて破棄して終了
                self._pending = None
                self._pending_slice = None
                self._pending_regions.clear()
                self._cancelled = False
                break
            if self._pending_slice is not None:
                request = self._pending_slice
                self._pending_slice = None
                generation = self._generation
                slice_result, failed = self._guarded(
                    "slice", self._compute_slice, *request, generation
                )
                if failed:
                    continue
                if slice_result is None:
                    # 中断: 同種の新要求がなければ再キューして次ループで処理
                    if self._pending_slice is None:
                        self._pending_slice = request
                    continue
                self._front_slice = slice_result
                self._notify_slice(slice_result)
                continue

            # 優先度: 断面 > 低解像度 > 領域 > 高解像度（design §2.2）
            volume_now = self._pending is not None and (
                self._pending[1] == "low" or not self._pending_regions
            )
            if volume_now:
                phases, resolution = self._pending
                self._pending = None
                generation = self._generation
                result, failed = self._guarded(
                    resolution,
                    self._compute_grid,
                    phases,
                    self._grids[resolution],
                    resolution,
                    resolution,
                    None,
                    generation,
                )
                if failed:
                    continue
                if result is None:
                    # 断面・領域要求による中断ならボリューム要求は破棄せず再キュー（design.md §4）。
                    # 新しいボリューム要求による中断なら従来どおり破棄（最新のみ実行）
                    if self._pending is None and (
                        self._pending_slice is not None or self._pending_regions
                    ):
                        self._pending = (phases, resolution)
                    continue
                self._front = result
                completed = result
                self._notify(result)
                continue

            name = next(iter(self._pending_regions))
            phases, grid = self._pending_regions.pop(name)
            generation = self._generation
            label = f"region:{name}"
            result, failed = self._guarded(
                label, self._compute_grid, phases, grid, label, "region", name, generation
            )
            if failed:
                continue
            if result is None:
                # 中断: 同名の新要求がなければ再キュー（名前ごと最新のみ）
                if name not in self._pending_regions:
                    self._pending_regions[name] = (phases, grid)
                continue
            self._front_regions[name] = result
            self._notify_region(name, result)
        return completed

    def _guarded(self, label: str, fn: Callable[..., object], *args) -> tuple[object, bool]:
        """計算を実行し、例外は failed イベントに変換する（受け手が無ければ伝搬）."""
        try:
            return fn(*args), False
        except Exception as exc:
            self._emit("failed", label, 0, 0, 0.0, message=str(exc))
            if self.on_progress is None:
                raise
            logger.warning("計算 %s が失敗しました: %s", label, exc)
            return None, True

    def _emit(
        self, kind: str, label: str, done: int, total: int, elapsed_s: float, message: str = ""
    ) -> None:
        if self.on_progress is not None:
            self.on_progress(ProgressEvent(kind, label, done, total, elapsed_s, message))

    def compute_direct(self, phases: np.ndarray, grid: Grid) -> np.ndarray:
        """要求管理を介さない直接計算（検証・ベンチマーク用、同一計算経路）."""
        flat = grid.points(self._precision).reshape(-1, 3)
        chunks = [
            np.asarray(
                self._model.compute_pressure_device(
                    self.array.with_drive(phases),
                    self.medium,
                    flat[s : s + self._chunk_size],
                    precision=self._precision,
                )
            )
            for s in range(0, flat.shape[0], self._chunk_size)
        ]
        nx, ny, nz = grid.divisions
        return np.concatenate(chunks).reshape(nz, ny, nx)

    def warmup(self) -> None:
        """JIT ウォームアップ（初回コンパイル時間を別掲で記録する）."""
        probe = np.zeros((1, 3))
        with self.timing.measure("jit_warmup"):
            jax.block_until_ready(
                self._model.compute_pressure_device(
                    self.array, self.medium, probe, precision=self._precision
                )
            )

    # ---- 内部 ----

    def _compute(
        self, phases: np.ndarray, resolution: Resolution, generation: int
    ) -> FieldResult | None:
        """全体ボリュームの計算（Phase 1 互換の入口）."""
        return self._compute_grid(
            phases, self._grids[resolution], resolution, resolution, None, generation
        )

    def _compute_grid(
        self,
        phases: np.ndarray,
        grid: Grid,
        label: str,
        resolution: Resolution,
        name: str | None,
        generation: int,
    ) -> FieldResult | None:
        """任意グリッドの音圧計算（全体・領域共通）。観測点はチャンク生成で全点配列を作らない.

        チャンクごとに進捗イベントを発行し、新要求（generation 変化）をチャンク境界で検知して
        中断する（design §2.2〜§2.3、design.md(Phase 1) §5）。
        """
        driven = self.array.with_drive(phases)
        clock = self.timing.clock
        total = -(-grid.num_points // self._chunk_size)
        t_start = clock()
        self._emit("started", label, 0, total, 0.0)
        chunks: list[np.ndarray] = []
        solve_s = 0.0
        transfer_s = 0.0
        for index, (_start, pts) in enumerate(
            grid.iter_point_chunks(self._chunk_size, self._precision), start=1
        ):
            t0 = clock()
            device_chunk = jax.block_until_ready(
                self._model.compute_pressure_device(
                    driven, self.medium, pts, precision=self._precision
                )
            )
            t1 = clock()
            chunks.append(np.asarray(device_chunk))
            t2 = clock()
            solve_s += t1 - t0
            transfer_s += t2 - t1
            self._emit("chunk", label, index, total, clock() - t_start)
            if self.on_chunk is not None:
                self.on_chunk()
            if self._generation != generation:
                self._emit("interrupted", label, index, total, clock() - t_start)
                return None  # 新要求により破棄・再キュー（呼び出し側が判断）
        key = f"solve_{resolution}res" if resolution in ("low", "high") else "solve_region"
        self.timing.record(key, solve_s)
        self.timing.record("transfer", transfer_s)
        nx, ny, nz = grid.divisions
        self._emit("finished", label, total, total, clock() - t_start)
        return FieldResult(
            pressure=np.concatenate(chunks).reshape(nz, ny, nx),
            grid=grid,
            resolution=resolution,
            solve_seconds=solve_s,
            transfer_seconds=transfer_s,
            phases=np.array(phases, copy=True),
            name=name,
        )

    def _compute_slice(
        self,
        phases: np.ndarray,
        normal: np.ndarray,
        origin: np.ndarray,
        generation: int,
    ) -> SliceResult | None:
        """断面 2D 格子を生成して音圧計算する。非交差は空結果（design.md §4）."""
        n, u, v = _plane_basis(normal)
        bounds = self._grids["low"].bounds
        corners = np.array(
            [(x, y, z) for x in bounds[0] for y in bounds[1] for z in bounds[2]],
            dtype=np.float64,
        )
        signed = (corners - origin) @ n
        if signed.min() > 1e-12 or signed.max() < -1e-12:
            return SliceResult(
                pressure=np.zeros((0, 0), dtype=np.complex64),
                points=np.zeros((0, 0, 3)),
                normal=n,
                origin=origin,
                u_axis=u,
                v_axis=v,
                u_coords=np.zeros(0),
                v_coords=np.zeros(0),
                solve_seconds=0.0,
                transfer_seconds=0.0,
                phases=np.array(phases, copy=True),
            )

        m = self._slice_divisions
        proj_u = (corners - origin) @ u
        proj_v = (corners - origin) @ v
        u_coords = np.linspace(proj_u.min(), proj_u.max(), m)
        v_coords = np.linspace(proj_v.min(), proj_v.max(), m)
        points = (
            origin[None, None, :]
            + v_coords[:, None, None] * v[None, None, :]
            + u_coords[None, :, None] * u[None, None, :]
        )

        driven = self.array.with_drive(phases)
        flat = points.reshape(-1, 3)
        clock = self.timing.clock
        chunks: list[np.ndarray] = []
        solve_s = 0.0
        transfer_s = 0.0
        total = -(-flat.shape[0] // self._chunk_size)
        t_start = clock()
        self._emit("started", "slice", 0, total, 0.0)
        for index, start in enumerate(range(0, flat.shape[0], self._chunk_size), start=1):
            t0 = clock()
            device_chunk = jax.block_until_ready(
                self._model.compute_pressure_device(
                    driven,
                    self.medium,
                    flat[start : start + self._chunk_size],
                    precision=self._precision,
                )
            )
            t1 = clock()
            chunks.append(np.asarray(device_chunk))
            t2 = clock()
            solve_s += t1 - t0
            transfer_s += t2 - t1
            self._emit("chunk", "slice", index, total, clock() - t_start)
            if self.on_chunk is not None:
                self.on_chunk()
            if self._generation != generation:
                self._emit("interrupted", "slice", index, total, clock() - t_start)
                return None  # 新要求により中断（最新のみ実行）
        self.timing.record("solve_slice", solve_s)
        self.timing.record("transfer", transfer_s)
        self._emit("finished", "slice", total, total, clock() - t_start)
        return SliceResult(
            pressure=np.concatenate(chunks).reshape(m, m),
            points=points,
            normal=n,
            origin=origin,
            u_axis=u,
            v_axis=v,
            u_coords=u_coords,
            v_coords=v_coords,
            solve_seconds=solve_s,
            transfer_seconds=transfer_s,
            phases=np.array(phases, copy=True),
        )

    def _notify_slice(self, result: SliceResult) -> None:
        if self._slice_subscriber is None:
            return
        callback = self._slice_subscriber()
        if callback is None:
            self._slice_subscriber = None
            return
        callback(result)

    def _notify_region(self, name: str, result: FieldResult) -> None:
        if self._region_subscriber is None:
            return
        callback = self._region_subscriber()
        if callback is None:
            self._region_subscriber = None
            return
        callback(name, result)

    def _notify(self, result: FieldResult) -> None:
        if self._subscriber is None:
            return
        callback = self._subscriber()
        if callback is None:
            self._subscriber = None  # 受け手消滅: 静かに破棄（design.md §5）
            return
        callback(result)
