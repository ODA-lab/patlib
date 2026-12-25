"""超音波素子モデル（design.md §4、specification.md §5.1 の Phase 0 部分集合）.

既定値は Murata MA40S4S。位相は内部で wrap しない（表示時のみ正規化）。
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator

from patlib.models import ma40s4s

Vec3 = tuple[float, float, float]


class Transducer(BaseModel):
    """単一素子。位置・法線・駆動値を SI 単位で保持する."""

    model_config = ConfigDict(frozen=True)

    id: int
    position: Vec3
    normal: Vec3 = (0.0, 0.0, 1.0)
    radius: float = Field(default=ma40s4s.RADIUS_M, gt=0)
    frequency: float = Field(default=ma40s4s.NOMINAL_FREQUENCY_HZ, gt=0)
    amplitude: float = Field(
        default=1.0, ge=0, description="駆動振幅スケール（1.0 = 10 Vrms 相当）"
    )
    phase: float = Field(default=0.0, description="駆動位相 [rad]（wrap しない）")
    directivity_model: str = "ma40s4s"
    enabled: bool = True

    @field_validator("normal")
    @classmethod
    def _normalize(cls, v: Vec3) -> Vec3:
        norm = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        if norm < 1e-12:
            raise ValueError(f"法線が零ベクトルです: {v}")
        return (v[0] / norm, v[1] / norm, v[2] / norm)
