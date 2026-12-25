"""PAT アルゴリズム層（design.md §2.5、specification.md §7）.

共通インターフェース PATAlgorithm とレジストリ。実装モジュールの import が
登録の副作用を持つため、ここで初期搭載分を読み込む。
"""

# 初期搭載アルゴリズムの登録（import の副作用）
from patlib.algorithms import focus as _focus  # noqa: E402, F401
from patlib.algorithms import manual as _manual  # noqa: E402, F401
from patlib.algorithms import twin as _twin  # noqa: E402, F401
from patlib.algorithms import vortex as _vortex  # noqa: E402, F401
from patlib.algorithms.base import PATAlgorithm, PATState
from patlib.algorithms.registry import available, register, resolve

__all__ = ["PATAlgorithm", "PATState", "available", "register", "resolve"]
