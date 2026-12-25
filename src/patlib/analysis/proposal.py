"""LLM 提案（位相列）の受理・評価・採用保存（optimization-loop design §2.6）.

- 入力: manual アルゴリズムのパラメータ形式 `{"phases": [...]}`（JSON ファイルまたは dict）
- 検証: 長さ = 素子数、有限値、[−π, π) へ正規化（入力の受理時のみ。内部規約は wrap しない）
- 評価: 指標を再計算し、baseline との差分を付ける
- 採用: PATState（JSON）として保存・再読込
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from patlib.algorithms.base import PATState
from patlib.analysis.metrics import Metrics, evaluate
from patlib.analysis.region_points import RegionPoints
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.physics.gorkov import single_frequency


@dataclass(frozen=True)
class Proposal:
    phases: np.ndarray
    source: str = "llm"
    metrics: Metrics | None = None
    accepted: bool = False
    notes: dict = field(default_factory=dict)


def normalize_phases(phases) -> np.ndarray:
    """[−π, π) へ正規化した float64 配列を返す."""
    arr = np.asarray(phases, dtype=np.float64)
    return np.mod(arr + np.pi, 2.0 * np.pi) - np.pi


def parse_phases(data, n_elements: int) -> np.ndarray:
    """`{"phases": [...]}`（または配列）を検証して位相列にする."""
    raw = data.get("phases") if isinstance(data, dict) else data
    if raw is None:
        raise ValueError("位相列がありません（'phases' が null または欠落）")
    if isinstance(raw, str | bytes):
        raise ValueError("位相列は数値の配列が必要です（文字列が渡されました）")
    try:
        arr = np.asarray(list(raw), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"位相列に数値以外が含まれています: {exc}") from exc
    if arr.ndim != 1 or arr.shape[0] != n_elements:
        raise ValueError(
            f"位相列の長さ {arr.shape[0] if arr.ndim == 1 else arr.shape} が"
            f"素子数 {n_elements} と一致しません"
        )
    if not np.all(np.isfinite(arr)):
        bad = int(np.nonzero(~np.isfinite(arr))[0][0])
        raise ValueError(f"位相列に非有限値があります（index {bad}）")
    return normalize_phases(arr)


def load_proposal(path: str | Path, n_elements: int, source: str = "llm") -> Proposal:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: JSON の解析に失敗しました: {exc}") from exc
    try:
        phases = parse_phases(data, n_elements)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    notes = {k: v for k, v in data.items() if k != "phases"} if isinstance(data, dict) else {}
    return Proposal(phases=phases, source=source, notes=notes)


def evaluate_proposal(
    array: TransducerArray,
    medium: Medium,
    particle: Particle,
    region: RegionPoints,
    proposal: Proposal,
    baseline_phases: np.ndarray | None = None,
    precision: str = "single",
) -> Proposal:
    """提案位相で指標を計算し、baseline 位相の指標との差分を付けた Proposal を返す."""
    baseline = None
    if baseline_phases is not None:
        base_array = array.with_drive(np.asarray(baseline_phases, dtype=np.float64))
        baseline = evaluate(base_array, medium, particle, region, precision)
    driven = array.with_drive(proposal.phases)
    metrics = evaluate(driven, medium, particle, region, precision, baseline=baseline)
    return Proposal(proposal.phases, proposal.source, metrics, proposal.accepted, proposal.notes)


def accept(proposal: Proposal, array: TransducerArray, path: str | Path) -> PATState:
    """提案を採用し PATState（JSON）として保存する."""
    state = PATState(
        phases=proposal.phases.tolist(),
        frequency=single_frequency(array),
        metadata={
            "algorithm": "manual",
            "source": proposal.source,
            "metrics": proposal.metrics.as_dict() if proposal.metrics is not None else None,
            **proposal.notes,
        },
    )
    Path(path).write_text(state.model_dump_json(indent=2), encoding="utf-8")
    return state


def load_accepted(path: str | Path) -> PATState:
    return PATState.model_validate_json(Path(path).read_text(encoding="utf-8"))
