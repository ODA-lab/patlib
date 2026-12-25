"""LLM 最適化プロンプトの生成（optimization-loop design §2.5）.

テンプレート（Markdown）に、アレイ要約・媒質・周波数・現在の駆動位相・強化領域の要約と添付名・
現在の評価指標・目的と制約・出力形式を埋め込む。座標が多い場合は本文には要約のみ載せ、
全点は添付ファイル参照とする。生成物はファイルとして保存し人が編集できる。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from patlib.analysis.metrics import Metrics, format_table
from patlib.analysis.region_points import RegionPoints
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.physics.gorkov import single_frequency

#: 本文に全点を載せる点数の上限（超える場合は要約＋添付参照）
MAX_INLINE_POINTS = 50

#: プロンプトの必須見出し（テストで網羅を検査する）
REQUIRED_SECTIONS = (
    "アレイ要約",
    "媒質",
    "周波数",
    "現在の駆動位相",
    "強化領域",
    "現在の評価指標",
    "目的と制約",
    "出力形式",
)

DEFAULT_OBJECTIVE = (
    "指定領域における鉛直方向（+z、重力と逆向き）の音響放射力 F_z を最大化し、"
    "領域が液滴を支える『お椀（ベッド）』の底として機能するようにしてください。"
)


def array_summary(array: TransducerArray) -> str:
    pos = array.positions()
    normals = array.normals()
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    n_up = int(np.sum(normals[:, 2] > 0.5))
    n_down = int(np.sum(normals[:, 2] < -0.5))
    lines = [
        f"- 素子数: {len(array.transducers)}（法線 +z: {n_up}、−z: {n_down}）",
        f"- 位置範囲 [m]: x {lo[0]:.4f}〜{hi[0]:.4f}, y {lo[1]:.4f}〜{hi[1]:.4f}, "
        f"z {lo[2]:.4f}〜{hi[2]:.4f}",
        f"- 素子半径 [m]: {float(array.radii().mean()):.4g}、指向性: "
        f"{sorted({t.directivity_model for t in array.transducers})}",
    ]
    return "\n".join(lines)


def region_summary(region: RegionPoints, attachment_name: str) -> str:
    lo, hi = region.bounding_box()
    centroid = region.points.mean(axis=0)
    lines = [
        f"- 点数: {region.count}（ボクセル寸法 [m]: {np.round(region.voxel_size, 6).tolist()}）",
        f"- バウンディングボックス [m]: min {np.round(lo, 5).tolist()}, "
        f"max {np.round(hi, 5).tolist()}",
        f"- 重心 [m]: {np.round(centroid, 5).tolist()}",
    ]
    if region.count <= MAX_INLINE_POINTS:
        lines.append("- 全点 [m]:")
        lines.extend(f"  - {np.round(p, 5).tolist()}" for p in region.points)
    else:
        step = max(region.count // 10, 1)
        samples = region.points[::step][:10]
        lines.append(f"- 代表点（{len(samples)} 点抜粋）[m]:")
        lines.extend(f"  - {np.round(p, 5).tolist()}" for p in samples)
        lines.append(f"- 全点は添付ファイル `{attachment_name}` を参照")
    return "\n".join(lines)


def build_prompt(
    array: TransducerArray,
    medium: Medium,
    region: RegionPoints,
    phases: np.ndarray,
    metrics: Metrics,
    objective: str = DEFAULT_OBJECTIVE,
    attachment_name: str = "region.json",
    constraints: str | None = None,
) -> str:
    """最適化プロンプト（Markdown）を生成する."""
    phases = np.asarray(phases, dtype=np.float64)
    if phases.shape != (len(array.transducers),):
        raise ValueError(
            f"位相列の長さ {phases.shape} が素子数 {len(array.transducers)} と一致しません"
        )
    frequency = single_frequency(array)
    constraints = constraints or (
        "- 位相は各素子 1 値（rad）。振幅は現状維持（変更不可）\n"
        "- 指定領域外の SPL 最大値を現状より 3 dB 以上増やさない\n"
        "- 位相の変更量に上限はないが、連続する素子間で急変しない解を優先"
    )
    sections = [
        "# 音場最適化の依頼（patlib）",
        "",
        "## アレイ要約",
        array_summary(array),
        "",
        "## 媒質",
        f"- 温度 {medium.temperature} ℃、湿度 {medium.humidity} %RH、"
        f"音速 {medium.sound_speed:.1f} m/s、密度 {medium.density} kg/m³",
        "",
        "## 周波数",
        f"- {frequency / 1e3:.1f} kHz（波長 {medium.wavelength(frequency) * 1e3:.2f} mm）",
        "",
        "## 現在の駆動位相",
        "- 素子 id 順、単位 rad（wrap なし）:",
        f'```json\n{{"phases": {np.round(phases, 6).tolist()}}}\n```',
        "",
        "## 強化領域（座標）",
        region_summary(region, attachment_name),
        "",
        "## 現在の評価指標",
        format_table(metrics),
        "",
        "## 目的と制約",
        f"- 目的: {objective}",
        constraints,
        "",
        "## 出力形式",
        "- 次の JSON のみを出力してください（manual アルゴリズム互換。長さは素子数と同じ）:",
        f'```json\n{{"phases": [<{len(array.transducers)} 個の rad 値>]}}\n```',
        "- 変更の意図（どの素子群をどう動かしたか）を 3 行以内で添えてください",
    ]
    return "\n".join(sections) + "\n"


def save_prompt(text: str, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(text, encoding="utf-8")
    return path
