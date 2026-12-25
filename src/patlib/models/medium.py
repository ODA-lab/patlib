"""媒質モデル（design.md §2.3）.

温度・湿度・大気圧から音速と空気吸収係数を導出する。
式は参照実装（docs/ma40s4s/ma40s4s_simulator.html）を正とする:
- 音速: c = 331.3 + 0.606·T（T: ℃）
- 空気吸収: ISO 9613-1 簡略式（Bass/Sutherland、Magnus 飽和水蒸気圧）
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field


class Medium(BaseModel):
    """空気媒質。既定は 20 ℃ / 50 %RH / 標準大気圧."""

    model_config = ConfigDict(frozen=True)

    temperature: float = Field(default=20.0, ge=-10.0, le=40.0, description="気温 [℃]")
    humidity: float = Field(default=50.0, ge=10.0, le=90.0, description="相対湿度 [%RH]")
    pressure: float = Field(default=101325.0, gt=0, description="大気圧 [Pa]")
    density: float = Field(default=1.204, gt=0, description="空気密度 [kg/m³]")
    absorption_enabled: bool = True

    @property
    def sound_speed(self) -> float:
        """音速 [m/s]（温度線形近似）."""
        return 331.3 + 0.606 * self.temperature

    def wavelength(self, frequency: float) -> float:
        """波長 [m]."""
        return self.sound_speed / frequency

    def wavenumber(self, frequency: float) -> float:
        """波数 [rad/m]."""
        return 2.0 * math.pi * frequency / self.sound_speed

    def absorption_db_per_m(self, frequency: float) -> float:
        """空気吸収係数 [dB/m]（ISO 9613-1 簡略式）。無効時は 0."""
        if not self.absorption_enabled:
            return 0.0
        t_kelvin = self.temperature + 273.15
        t0 = 293.15
        pa = self.pressure
        p0 = 101325.0
        # Magnus 式による飽和水蒸気圧から水蒸気モル濃度 h [%]
        psat = p0 * 10.0 ** (-6.8346 * (273.16 / t_kelvin) ** 1.261 + 4.6151)
        h = self.humidity * psat / pa
        f = frequency
        # 酸素・窒素の緩和周波数
        fr_o = (pa / p0) * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
        fr_n = (
            (pa / p0)
            * (t_kelvin / t0) ** -0.5
            * (9.0 + 280.0 * h * math.exp(-4.17 * ((t_kelvin / t0) ** (-1.0 / 3.0) - 1.0)))
        )
        # 吸収係数（Np/m → dB/m 換算係数 8.686）
        return (
            8.686
            * f
            * f
            * (
                1.84e-11 * math.sqrt(t_kelvin / t0) / (pa / p0)
                + (t_kelvin / t0) ** -2.5
                * (
                    0.01275 * math.exp(-2239.1 / t_kelvin) / (fr_o + f * f / fr_o)
                    + 0.1068 * math.exp(-3352.0 / t_kelvin) / (fr_n + f * f / fr_n)
                )
            )
        )
