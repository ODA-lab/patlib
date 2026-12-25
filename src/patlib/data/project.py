"""project.yaml の読込 / 保存（design.md §5.1、specification.md §12）.

- スキーマ版数 version=1。未知の版は明示エラー
- 未知キーは警告して無視（前方互換）
- 参照パス（array / output）は YAML ファイルからの相対
- 参照ファイル欠落は解決後の絶対パスを示して例外
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from patlib.core.grid import Grid
from patlib.data import array_io
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.propagation.point_source import DEFAULT_CHUNK_SIZE

#: スキーマ版数
PROJECT_VERSION = 1

Bounds3 = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
Divisions3 = tuple[int, int, int]


class GridConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    bounds: Bounds3
    low_divisions: Divisions3
    high_divisions: Divisions3

    def to_grids(self) -> tuple[Grid, Grid]:
        """低解像度 / 高解像度の Grid を返す."""
        return (
            Grid(bounds=self.bounds, divisions=self.low_divisions),
            Grid(bounds=self.bounds, divisions=self.high_divisions),
        )


Vec3 = tuple[float, float, float]


class RegionConfig(BaseModel):
    """部分空間（subvolume-analysis design §2.1・§2.5）.

    位置は bounds または center+size、解像度は divisions または pitch [m] のどちらか一方で指定する。
    """

    model_config = ConfigDict(frozen=True)

    name: str
    bounds: Bounds3 | None = None
    center: Vec3 | None = None
    size: Vec3 | None = None
    divisions: Divisions3 | None = None
    pitch: float | None = None

    @model_validator(mode="after")
    def _validate(self) -> RegionConfig:
        if not self.name:
            raise ValueError("領域名が空です")
        has_bounds = self.bounds is not None
        has_center = self.center is not None or self.size is not None
        if has_bounds == has_center:
            raise ValueError(
                f"領域 {self.name!r}: 位置は bounds か center+size のどちらか一方で指定してください"
            )
        if has_center and (self.center is None or self.size is None):
            raise ValueError(f"領域 {self.name!r}: center と size は両方必要です")
        if (self.divisions is None) == (self.pitch is None):
            raise ValueError(
                f"領域 {self.name!r}: 解像度は divisions か pitch のどちらか一方で指定してください"
            )
        try:
            self.to_grid()  # 退化範囲・非有限・pitch ≤ 0 等をここで検出
        except ValueError as exc:
            raise ValueError(f"領域 {self.name!r}: {exc}") from exc
        return self

    def to_grid(self) -> Grid:
        """指定方法を正規化して Grid を返す."""
        if self.bounds is not None:
            bounds = self.bounds
        else:
            assert self.center is not None and self.size is not None
            for axis, s in zip("xyz", self.size, strict=True):
                if s <= 0.0:
                    raise ValueError(f"{axis} 軸の寸法は正が必要です: {s}")
            bounds = tuple(
                (c - s / 2.0, c + s / 2.0) for c, s in zip(self.center, self.size, strict=True)
            )
        if self.divisions is not None:
            return Grid(bounds=bounds, divisions=self.divisions)
        assert self.pitch is not None
        return Grid.from_pitch(bounds, self.pitch)


class AlgorithmConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    params: dict = Field(default_factory=dict)


class SolverConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    precision: str = "single"
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, gt=0)


class Project(BaseModel):
    """project.yaml のスキーマ（version 1）."""

    model_config = ConfigDict(frozen=True)

    version: int
    array: str
    medium: Medium = Medium()
    particle: Particle = Particle()
    grid: GridConfig
    algorithm: AlgorithmConfig
    solver: SolverConfig = SolverConfig()
    output: str
    #: 部分空間の一覧（省略可。前方互換）
    regions: list[RegionConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_region_names(self) -> Project:
        names = [r.name for r in self.regions]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"領域名が重複しています: {', '.join(duplicates)}")
        return self

    def region_grids(self) -> dict[str, Grid]:
        """領域名 → Grid（定義順）."""
        return {r.name: r.to_grid() for r in self.regions}


@dataclass(frozen=True)
class LoadedProject:
    """読込済みプロジェクト（相対パス解決・アレイ読込済み）."""

    config: Project
    base_dir: Path
    array_path: Path
    output_path: Path
    array: TransducerArray


def load(path: str | Path) -> LoadedProject:
    """project.yaml を読み込み、検証・パス解決・アレイ読込まで行う."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: YAML の解析に失敗しました: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: プロジェクト定義はキー・値のマップが必要です")

    version = raw.get("version")
    if version != PROJECT_VERSION:
        raise ValueError(f"{path}: 未知の version です: {version!r}（対応: {PROJECT_VERSION}）")

    known = set(Project.model_fields)
    unknown = sorted(set(raw) - known)
    if unknown:
        warnings.warn(
            f"{path}: 未知のキーを無視します（前方互換）: {', '.join(unknown)}",
            UserWarning,
            stacklevel=2,
        )
        raw = {k: v for k, v in raw.items() if k in known}

    try:
        config = Project.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"{path}: プロジェクト定義の検証に失敗しました: {exc}") from exc

    base_dir = path.parent
    array_path = (base_dir / config.array).resolve()
    output_path = (base_dir / config.output).resolve()
    if not array_path.exists():
        raise FileNotFoundError(f"{path}: アレイ定義ファイルがありません: {array_path}")
    if array_path.suffix.lower() == ".json":
        array = array_io.read_json(array_path)
    else:
        array = array_io.read_csv(array_path)
    return LoadedProject(
        config=config,
        base_dir=base_dir,
        array_path=array_path,
        output_path=output_path,
        array=array,
    )


def save(config: Project, path: str | Path) -> None:
    """Project を YAML として保存する（load と往復可能）."""
    path = Path(path)
    data = config.model_dump(mode="json")
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
