"""単位変換（design.md §3）.

内部計算はすべて SI。ここにあるのは SPL/駆動電圧の校正変換と、
GUI 表示専用の単位変換のみ。物理計算コードから表示変換を呼ばないこと。
"""

from __future__ import annotations

import math

#: SPL 基準音圧 [Pa]（0 dB SPL = 20 µPa）
P0 = 20e-6

#: MA40S4S データシート基準駆動電圧 [Vrms]（振幅スケール a=1.0 に対応）
V_REF = 10.0

#: 標準重力加速度 [m/s²]（design.md §2.3）
GRAVITY_M_S2 = 9.80665


def spl_to_pressure(spl_db: float) -> float:
    """SPL [dB] → RMS 音圧 [Pa]."""
    return P0 * 10.0 ** (spl_db / 20.0)


def pressure_to_spl(pressure_pa: float) -> float:
    """RMS 音圧 [Pa] → SPL [dB]."""
    return 20.0 * math.log10(pressure_pa / P0)


def voltage_to_amplitude(volt_rms: float) -> float:
    """駆動電圧 [Vrms] → 振幅スケール（無次元、10 Vrms = 1.0）.

    音圧は駆動電圧に線形比例する（20·log10(V/V_ref) の dB 補正と等価）。
    """
    return volt_rms / V_REF


def amplitude_to_voltage(amplitude: float) -> float:
    """振幅スケール → 駆動電圧 [Vrms]."""
    return amplitude * V_REF


# ---- 表示専用変換（GUI 以外から呼ばない） ----


def m_to_mm(meters: float) -> float:
    """m → mm（表示用）."""
    return meters * 1e3


def pa_to_kpa(pascal: float) -> float:
    """Pa → kPa（表示用）."""
    return pascal * 1e-3


def wrap_phase_for_display(phase_rad: float) -> float:
    """位相を表示用に [-π, π) へ正規化する。内部状態は wrap しない（design.md §6）."""
    wrapped = math.remainder(phase_rad, 2.0 * math.pi)
    return -math.pi if wrapped >= math.pi else wrapped
