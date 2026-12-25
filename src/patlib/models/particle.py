"""粒子モデル（design.md §2.2、specification.md §5.3）.

Gor'kov ポテンシャルの散乱係数 f₁（単極子）・f₂（双極子）を媒質との
組み合わせで導出する。既定は空気中浮揚で標準的な水滴相当。
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field

from patlib.models.medium import Medium

#: 水の圧縮率 [1/Pa]（κ = 1/(ρc²)、ρ=998 kg/m³・c=1481 m/s）
WATER_COMPRESSIBILITY = 1.0 / (998.0 * 1481.0**2)


class Particle(BaseModel):
    """小粒子（a ≪ λ）近似の対象粒子。既定は半径 1 mm の水滴相当."""

    model_config = ConfigDict(frozen=True)

    radius: float = Field(default=1e-3, gt=0, description="粒子半径 [m]")
    density: float = Field(default=998.0, gt=0, description="粒子密度 [kg/m³]")
    compressibility: float = Field(
        default=WATER_COMPRESSIBILITY, gt=0, description="粒子圧縮率 [1/Pa]"
    )
    gravity_enabled: bool = True

    @property
    def mass(self) -> float:
        """粒子質量 [kg]."""
        return 4.0 / 3.0 * math.pi * self.radius**3 * self.density

    def f1(self, medium: Medium) -> float:
        """単極子散乱係数 f₁ = 1 − κₚ/κ₀."""
        kappa0 = 1.0 / (medium.density * medium.sound_speed**2)
        return 1.0 - self.compressibility / kappa0

    def f2(self, medium: Medium) -> float:
        """双極子散乱係数 f₂ = 2(ρₚ − ρ₀)/(2ρₚ + ρ₀)."""
        return 2.0 * (self.density - medium.density) / (2.0 * self.density + medium.density)
