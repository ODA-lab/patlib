"""アレイ定義の CSV / JSON 入出力（design.md §5.3、specification.md §12 arrays/）.

CSV は必須列 x, y, z（[m]）と任意列（id / nx, ny, nz / radius / frequency /
amplitude / phase / directivity_model / enabled）を持ち、省略時は MA40S4S
素子既定値で補完する。検証エラーはファイル行番号（ヘッダ = 1 行目）付きで報告する。
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from pydantic import ValidationError

from patlib.models.array import TransducerArray
from patlib.models.transducer import Transducer

#: CSV の必須列
REQUIRED_COLUMNS = ("x", "y", "z")

#: CSV の全列（write_csv の出力順）
ALL_COLUMNS = (
    "id",
    "x",
    "y",
    "z",
    "nx",
    "ny",
    "nz",
    "radius",
    "frequency",
    "amplitude",
    "phase",
    "directivity_model",
    "enabled",
)

_FLOAT_FIELDS = ("x", "y", "z", "nx", "ny", "nz", "radius", "frequency", "amplitude", "phase")

_TRUE_WORDS = {"true", "1", "yes"}
_FALSE_WORDS = {"false", "0", "no"}


def _parse_float(raw: str, column: str, line_no: int) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            f"{line_no} 行目: 列 '{column}' の値 '{raw}' を数値に変換できません"
        ) from None
    if math.isnan(value):
        raise ValueError(f"{line_no} 行目: 列 '{column}' が NaN です")
    return value


def _parse_bool(raw: str, column: str, line_no: int) -> bool:
    lowered = raw.strip().lower()
    if lowered in _TRUE_WORDS:
        return True
    if lowered in _FALSE_WORDS:
        return False
    raise ValueError(f"{line_no} 行目: 列 '{column}' の値 '{raw}' を真偽値に変換できません")


def _row_to_transducer(row: dict[str, str], row_index: int, line_no: int) -> Transducer:
    """1 データ行を Transducer に変換する。省略列・空欄は既定値."""

    def get(column: str) -> str | None:
        raw = row.get(column)
        if raw is None or raw.strip() == "":
            return None
        return raw.strip()

    kwargs: dict[str, object] = {}

    raw_id = get("id")
    kwargs["id"] = int(_parse_float(raw_id, "id", line_no)) if raw_id is not None else row_index

    position_values = []
    for column in REQUIRED_COLUMNS:
        value = get(column)
        if value is None:
            raise ValueError(f"{line_no} 行目: 必須列 '{column}' が空です")
        position_values.append(_parse_float(value, column, line_no))
    kwargs["position"] = tuple(position_values)

    normal_raw = [get("nx"), get("ny"), get("nz")]
    if any(value is not None for value in normal_raw):
        kwargs["normal"] = tuple(
            _parse_float(value if value is not None else "0", column, line_no)
            for column, value in zip(("nx", "ny", "nz"), normal_raw, strict=True)
        )

    for column in ("radius", "frequency", "amplitude", "phase"):
        value = get(column)
        if value is not None:
            kwargs[column] = _parse_float(value, column, line_no)

    directivity = get("directivity_model")
    if directivity is not None:
        kwargs["directivity_model"] = directivity

    enabled = get("enabled")
    if enabled is not None:
        kwargs["enabled"] = _parse_bool(enabled, "enabled", line_no)

    try:
        return Transducer(**kwargs)
    except ValidationError as exc:
        raise ValueError(f"{line_no} 行目: 素子の検証に失敗しました: {exc}") from exc


def read_csv(path: str | Path, name: str | None = None) -> TransducerArray:
    """CSV からアレイを読み込む。省略列は MA40S4S 既定値で補完する."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        if fieldnames is not None:
            missing = [c for c in REQUIRED_COLUMNS if c not in fieldnames]
            if missing:
                raise ValueError(
                    f"{path}: 必須列 {', '.join(missing)} がありません（必須: x, y, z）"
                )
        rows = list(reader)

    if not rows:
        raise ValueError(f"{path}: 素子が 0 件です（データ行がありません）")

    transducers: list[Transducer] = []
    seen_ids: dict[int, int] = {}
    for row_index, row in enumerate(rows):
        line_no = row_index + 2  # ヘッダが 1 行目
        transducer = _row_to_transducer(row, row_index, line_no)
        if transducer.id in seen_ids:
            raise ValueError(
                f"{line_no} 行目: id {transducer.id} が重複しています"
                f"（{seen_ids[transducer.id]} 行目と同一）"
            )
        seen_ids[transducer.id] = line_no
        transducers.append(transducer)

    return TransducerArray(name=name if name is not None else path.stem, transducers=transducers)


def write_csv(array: TransducerArray, path: str | Path) -> None:
    """アレイを全列 CSV として保存する（read_csv と往復可能）."""
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(ALL_COLUMNS)
        for t in array.transducers:
            writer.writerow(
                [
                    t.id,
                    repr(t.position[0]),
                    repr(t.position[1]),
                    repr(t.position[2]),
                    repr(t.normal[0]),
                    repr(t.normal[1]),
                    repr(t.normal[2]),
                    repr(t.radius),
                    repr(t.frequency),
                    repr(t.amplitude),
                    repr(t.phase),
                    t.directivity_model,
                    "true" if t.enabled else "false",
                ]
            )


def read_json(path: str | Path) -> TransducerArray:
    """JSON からアレイを読み込む（write_json と往復可能）."""
    path = Path(path)
    try:
        return TransducerArray.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ValueError(f"{path}: アレイ JSON の検証に失敗しました: {exc}") from exc


def write_json(array: TransducerArray, path: str | Path) -> None:
    """アレイを JSON として保存する."""
    Path(path).write_text(array.model_dump_json(indent=2), encoding="utf-8")
