"""Zarr 保存 / 読込（design.md §5.2・§6）.

- 既存出力は既定で上書き拒否（force で明示上書き、cross-cutting.md）
- 読込失敗（破損・版数不一致）は明示エラー。部分読込はしない
- 単一プロセス書込を前提とする（ロックは実装しない、design.md §7）
"""

from __future__ import annotations

from pathlib import Path

import xarray as xr

from patlib.data.dataset import DATASET_VERSION


def save(ds: xr.Dataset, path: str | Path, force: bool = False) -> None:
    """Dataset を Zarr として保存する。既存パスは force なしで拒否."""
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(
            f"出力先が既に存在します: {path}（上書きするには force=True / --force を指定）"
        )
    # Zarr v3 では consolidated metadata が仕様外のため使わない（警告回避）
    ds.to_zarr(path, mode="w", consolidated=False)


def load(path: str | Path) -> xr.Dataset:
    """Zarr から Dataset を読み込む。破損・版数不一致は明示エラー."""
    path = Path(path)
    try:
        ds = xr.open_zarr(path, consolidated=False).load()
    except Exception as exc:
        raise ValueError(f"Zarr の読込に失敗しました: {path}（{exc}）") from exc
    version = ds.attrs.get("patlib_dataset_version")
    if version != DATASET_VERSION:
        raise ValueError(
            f"Zarr の Dataset 版数が不一致です: {path}: {version!r}（対応: {DATASET_VERSION}）"
        )
    return ds
