"""
DatasetCache
============
把经过预处理的 (X, y) 数据集根据 *参数指纹* 持久化到
data/interim/cache/ 下的 .pkl 文件，并维护一个索引。
"""
from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime as dt
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .settings import CACHE_DIR          # ← 相对导入，关键改动！

logger = logging.getLogger(__name__)

CACHE_INDEX_NAME = "cache_index.txt"


class DatasetCache:
    """Simple hash-based cache for datasets."""

    def __init__(self) -> None:
        self.timestamp = dt.now().strftime("%Y%m%d_%H%M%S")
        self.index_file = CACHE_DIR / CACHE_INDEX_NAME

        if self.index_file.exists():
            self.cache_index = pd.read_csv(
                self.index_file, index_col=0, names=["item", "params"], sep="\t"
            )
        else:
            self.cache_index = pd.DataFrame(columns=["item", "params"])

    # -------------------------------------------------- helpers
    @staticmethod
    def _filters2names(kwargs: dict[str, Any]) -> dict[str, Any]:
        """把可调用的过滤器函数转成 (func_name, param) 便于哈希"""
        if kwargs.get("filters"):
            kwargs["filters"] = [(f[0].__name__, f[1]) for f in kwargs["filters"]]
        return kwargs

    @staticmethod
    def _hash_key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    # -------------------------------------------------- public API
    def load(self, **kwargs):
        """按照参数尝试读取缓存，找不到就返回 None"""
        kwargs = self._filters2names(kwargs)
        cache_item_key = "__".join(f"{k}-{v}" for k, v in kwargs.items())
        item_key = self._hash_key(cache_item_key)

        if item_key not in self.cache_index.index:
            return None

        cached_row = self.cache_index.loc[item_key]
        pkl_path = CACHE_DIR / cached_row["item"]
        logger.info(f"Loading dataset cache → {pkl_path}")
        obj = joblib.load(pkl_path)
        return obj["X"], obj["y"]

    def save(self, X, y, **kwargs) -> None:
        """把 (X, y) 按参数指纹保存到新的 .pkl，并更新索引"""
        kwargs = self._filters2names(kwargs)
        cache_item_key = "__".join(f"{k}-{v}" for k, v in kwargs.items())

        pkl_name = f"{self.timestamp}.pkl"
        pkl_path = CACHE_DIR / pkl_name
        joblib.dump({"X": X, "y": y}, pkl_path)

        item_key = self._hash_key(cache_item_key)
        self.cache_index.loc[item_key] = [pkl_name, cache_item_key]
        self.cache_index.to_csv(self.index_file, header=False, sep="\t")
        logger.info(f"Dataset cached → {pkl_path}")