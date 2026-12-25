"""性能計測（design.md §7）.

区間名ごとの経過時間を蓄積し、環境情報（JAX バックエンド・デバイス・
グリッド・素子数）とともに統計を出力する。時刻ソースは注入可能
（テストの決定性のため）。
"""

from __future__ import annotations

import platform
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import jax

import patlib


class TimingReport:
    """区間計測の記録と集計."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._records: dict[str, list[float]] = defaultdict(list)
        self._context: dict[str, object] = {}

    @property
    def clock(self) -> Callable[[], float]:
        """注入された時刻ソース（区間の手動計測用）."""
        return self._clock

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        """区間計測のコンテキストマネージャ."""
        start = self._clock()
        try:
            yield
        finally:
            self.record(name, self._clock() - start)

    def record(self, name: str, seconds: float) -> None:
        self._records[name].append(seconds)

    def set_context(self, **info: object) -> None:
        """グリッドサイズ・素子数などの実行条件を追記する."""
        self._context.update(info)

    def stats(self) -> dict[str, dict[str, float]]:
        return {
            name: {
                "count": len(values),
                "total": sum(values),
                "mean": sum(values) / len(values),
                "max": max(values),
            }
            for name, values in self._records.items()
            if values
        }

    def environment(self) -> dict[str, object]:
        """実行環境情報（再現性要件、specification.md §13）."""
        devices = jax.devices()
        return {
            "patlib": patlib.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "jax": jax.__version__,
            "backend": jax.default_backend(),
            "devices": ", ".join(d.device_kind for d in devices),
            **self._context,
        }

    def format(self) -> str:
        """人間可読なレポート文字列を返す."""
        lines = ["== 計測レポート =="]
        lines.append("-- 環境 --")
        for key, value in self.environment().items():
            lines.append(f"  {key}: {value}")
        lines.append("-- 区間統計 [s] --")
        stats = self.stats()
        if not stats:
            lines.append("  (計測なし)")
        for name, s in stats.items():
            lines.append(
                f"  {name}: count={s['count']} mean={s['mean']:.4f}"
                f" max={s['max']:.4f} total={s['total']:.4f}"
            )
        return "\n".join(lines)
