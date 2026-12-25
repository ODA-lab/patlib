"""計算スレッド（subvolume-analysis design §2.3・§5）.

FieldService の要求処理を 1 本のワーカースレッドで回し、進捗イベントをキューに積む。
UI スレッドは定期的に poll() でイベントを取り出し、finished を受けたら
service.current() / current_slice() / current_region(name) から結果を読む。

- VTK はスレッド非対応のため、描画はこのモジュールを使う側（UI スレッド）に限定する
- FieldService の subscriber（subscribe / subscribe_slice / subscribe_region）は
  ワーカースレッドで呼ばれる。描画を伴う受け手は登録せず、イベント経由で更新すること
- 要求は最新のみ（FieldService の規則を継承）。停止時は実行中の計算をチャンク境界で中断する
"""

from __future__ import annotations

import logging
import queue
import threading

import numpy as np

from patlib.core.grid import Grid
from patlib.engine.field_service import FieldService, ProgressEvent

logger = logging.getLogger(__name__)

#: 停止時の join 上限 [s]（design §5）
DEFAULT_STOP_TIMEOUT_S = 5.0


class ComputeWorker:
    """FieldService を別スレッドで駆動する."""

    def __init__(self, service: FieldService, poll_interval: float = 0.05) -> None:
        self.service = service
        self._poll_interval = poll_interval
        self._events: queue.SimpleQueue[ProgressEvent] = queue.SimpleQueue()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        service.on_progress = self._events.put

    # ---- ライフサイクル ----

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="patlib-compute", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = DEFAULT_STOP_TIMEOUT_S) -> bool:
        """実行中の計算を中断して停止する。join が timeout 内に終われば True."""
        if self._thread is None:
            return True
        self._stop.set()
        self.service.cancel()  # チャンク境界で中断させる
        self._wake.set()
        self._thread.join(timeout)
        joined = not self._thread.is_alive()
        if not joined:
            logger.warning(
                "計算スレッドが %.1f s 以内に停止しませんでした（daemon として放置）", timeout
            )
        return joined

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ---- 要求（UI スレッドから呼ぶ） ----

    def submit(self, phases: np.ndarray, resolution: str = "low") -> None:
        with self._lock:
            self.service.submit(phases, resolution)
        self._wake.set()

    def submit_slice(self, phases: np.ndarray, normal, origin) -> None:
        with self._lock:
            self.service.submit_slice(phases, normal, origin)
        self._wake.set()

    def submit_region(self, name: str, phases: np.ndarray, grid: Grid) -> None:
        with self._lock:
            self.service.submit_region(name, phases, grid)
        self._wake.set()

    def poll(self) -> list[ProgressEvent]:
        """溜まった進捗イベントをすべて取り出す（UI タイマーから呼ぶ）."""
        events: list[ProgressEvent] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                return events

    # ---- スレッド本体 ----

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=self._poll_interval)
            self._wake.clear()
            if self._stop.is_set():
                break
            if not self.service.has_pending():
                continue
            try:
                self.service.process_pending()
            except Exception as exc:  # 受け手（subscriber 等）の例外もスレッドを殺さない
                logger.exception("計算スレッドで例外が発生しました")
                self._events.put(ProgressEvent("failed", "worker", 0, 0, 0.0, str(exc)))
