"""テスト共通設定。

complex128 系のテスト（T32 等）のため JAX の 64bit を有効化する。
既定精度（complex64）のコードパスも明示 dtype 指定で共存できる。
"""

import jax

jax.config.update("jax_enable_x64", True)
