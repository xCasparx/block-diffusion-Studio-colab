"""适配器注册表。

加新模型 = 在这里加一行 + 写一个 adapter 文件 + 在 models.json 里加一条。
前端不用改。
"""

from .base import Adapter
from .zaya import ZayaAdapter
from .clover import CloverAdapter
from .basil import BasilAdapter
from .mock import MockAdapter
from .remote import RemoteAdapter

#: adapter 名 -> 类。models.json 的 "adapter" 字段指向这里。
# ── 可选模块：FLUNG-8B ────────────────────────────────────
# 它需要一份**单独构建**的 llama.cpp（打补丁的），所以整个模块放在仓库根的
# flung/ 目录里。删掉那个目录后这里会 ImportError，服务照常启动，只是模型
# 列表里少一个 —— 这就是「隔离」的意思。
try:
    import pathlib
    import sys as _sys

    _root = pathlib.Path(__file__).resolve().parents[2]
    if str(_root) not in _sys.path:
        _sys.path.insert(0, str(_root))
    from flung.adapter import FlungAdapter as _FlungAdapter
    _OPTIONAL = {"flung": _FlungAdapter}
except Exception:
    _OPTIONAL = {}

REGISTRY = {
    "zaya": ZayaAdapter,
    "clover": CloverAdapter,
    "basil": BasilAdapter,
    "mock": MockAdapter,
    "remote": RemoteAdapter,
}
REGISTRY.update(_OPTIONAL)      # FLUNG 装了就在，删了就自动消失


def build(cfg: dict) -> Adapter:
    """按配置构造适配器。"""
    key = cfg.get("adapter") or cfg.get("id")
    cls = REGISTRY.get(key)
    if cls is None:
        raise KeyError(f"未知适配器 {key!r}，已注册：{sorted(REGISTRY)}")
    return cls(cfg)
