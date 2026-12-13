"""适配器注册表。

加新模型 = 在这里加一行 + 写一个 adapter 文件 + 在 models.json 里加一条。
前端不用改。
"""

from .base import Adapter
from .zaya import ZayaAdapter
from .clover import CloverAdapter
from .basil import BasilAdapter
from .mock import MockAdapter

#: adapter 名 -> 类。models.json 的 "adapter" 字段指向这里。
REGISTRY = {
    "zaya": ZayaAdapter,
    "clover": CloverAdapter,
    "basil": BasilAdapter,
    "mock": MockAdapter,
}


def build(cfg: dict) -> Adapter:
    """按配置构造适配器。"""
    key = cfg.get("adapter") or cfg.get("id")
    cls = REGISTRY.get(key)
    if cls is None:
        raise KeyError(f"未知适配器 {key!r}，已注册：{sorted(REGISTRY)}")
    return cls(cfg)
