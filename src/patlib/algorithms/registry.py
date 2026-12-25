"""PAT アルゴリズムのレジストリ（design.md §3、specification.md §7.3）.

登録デコレータと名前解決。GUI / CLI は available() で自動列挙する。
"""

from __future__ import annotations

from typing import TypeVar

from patlib.algorithms.base import PATAlgorithm

_REGISTRY: dict[str, type[PATAlgorithm]] = {}

A = TypeVar("A", bound=type[PATAlgorithm])


class UnknownAlgorithmError(KeyError):
    """未知のアルゴリズム名."""


def register(name: str):
    """PATAlgorithm サブクラスを名前でレジストリに登録するデコレータ."""

    def decorator(cls: A) -> A:
        if not (isinstance(cls, type) and issubclass(cls, PATAlgorithm)):
            raise TypeError(f"PATAlgorithm のサブクラスのみ登録できます: {cls!r}")
        if name in _REGISTRY:
            raise ValueError(f"アルゴリズム名 {name!r} は登録済みです（{_REGISTRY[name]!r}）")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return decorator


def available() -> list[str]:
    """登録済みアルゴリズム名の一覧（ソート済み）."""
    return sorted(_REGISTRY)


def resolve(name: str) -> PATAlgorithm:
    """名前からアルゴリズムのインスタンスを解決する。未知名は一覧付きで例外."""
    try:
        cls = _REGISTRY[name]
    except KeyError as exc:
        raise UnknownAlgorithmError(
            f"未知のアルゴリズム名です: {name!r}（登録済み: {', '.join(available())}）"
        ) from exc
    return cls()
