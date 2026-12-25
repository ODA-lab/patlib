"""FieldResult ↔ xarray Dataset 変換（design.md §5.2、specification.md §13）.

保存データの正本は「複素音圧 + 駆動値 + 構成」。派生量は併記可能だが、
読込側は複素音圧から再導出できること。冪等性のため、データ変数は同一入力で
ビット同一とし、日時などの可変メタデータは属性のみに置く。
"""

from __future__ import annotations

import functools
import importlib.metadata
import json
import platform
import subprocess
from datetime import UTC, datetime

import numpy as np
import xarray as xr

from patlib.core.grid import Grid
from patlib.core.types import Precision
from patlib.engine.field_service import FieldResult
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle

#: Dataset スキーマ版数（未知の版は読込時に明示エラー）
DATASET_VERSION = 1


@functools.lru_cache(maxsize=1)
def git_commit() -> str:
    """現在の Git commit。取得不能（git なし環境等）は "unknown"（design.md §6）."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = proc.stdout.strip()
    return commit if proc.returncode == 0 and commit else "unknown"


def reproducibility_attrs(precision: Precision) -> dict:
    """specification.md §13 の再現性メタデータ属性を収集する."""
    import jax

    try:
        version = importlib.metadata.version("patlib")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return {
        "patlib_dataset_version": DATASET_VERSION,
        "patlib_version": version,
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
        "precision": precision,
        "created_at": datetime.now(UTC).isoformat(),
    }


def to_dataset(
    result: FieldResult,
    *,
    array: TransducerArray | None = None,
    medium: Medium | None = None,
    particle: Particle | None = None,
    algorithm: dict | None = None,
    precision: Precision = "single",
    derived: dict[str, np.ndarray] | None = None,
) -> xr.Dataset:
    """FieldResult を xarray Dataset へ変換する（座標 x/y/z [m]、§13 属性付き）."""
    x_ax, y_ax, z_ax = result.grid.axes("double")
    data_vars: dict = {"pressure_complex": (("z", "y", "x"), result.pressure, {"units": "Pa"})}
    for name, values in (derived or {}).items():
        data_vars[name] = (("z", "y", "x"), values)

    attrs = reproducibility_attrs(precision)
    attrs["resolution"] = result.resolution
    attrs["solve_seconds"] = result.solve_seconds
    attrs["transfer_seconds"] = result.transfer_seconds
    if result.phases is not None:
        attrs["drive_phases"] = json.dumps(np.asarray(result.phases).tolist())
    if array is not None:
        attrs["array_config"] = array.model_dump_json()
        attrs["drive_amplitudes"] = json.dumps(array.amplitudes().tolist())
    if medium is not None:
        attrs["medium_config"] = medium.model_dump_json()
    if particle is not None:
        attrs["particle_config"] = particle.model_dump_json()
    if algorithm is not None:
        attrs["algorithm_config"] = json.dumps(algorithm)

    return xr.Dataset(
        data_vars,
        coords={
            "x": ("x", x_ax, {"units": "m"}),
            "y": ("y", y_ax, {"units": "m"}),
            "z": ("z", z_ax, {"units": "m"}),
        },
        attrs=attrs,
    )


def from_dataset(ds: xr.Dataset) -> FieldResult:
    """Dataset から FieldResult を復元する（表示・render 用）."""
    version = ds.attrs.get("patlib_dataset_version")
    if version != DATASET_VERSION:
        raise ValueError(f"未知の Dataset 版数です: {version!r}（対応: {DATASET_VERSION}）")
    coords = [np.asarray(ds.coords[k].values) for k in ("x", "y", "z")]
    grid = Grid(
        bounds=tuple((float(c.min()), float(c.max())) for c in coords),
        divisions=tuple(len(c) for c in coords),
    )
    phases_json = ds.attrs.get("drive_phases")
    phases = np.asarray(json.loads(phases_json)) if phases_json else None
    return FieldResult(
        pressure=np.asarray(ds["pressure_complex"].values),
        grid=grid,
        resolution=str(ds.attrs.get("resolution", "high")),
        solve_seconds=float(ds.attrs.get("solve_seconds", 0.0)),
        transfer_seconds=float(ds.attrs.get("transfer_seconds", 0.0)),
        phases=phases,
    )
