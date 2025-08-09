"""
全局路径配置
------------
把所有和数据相关的路径集中放在一个地方，其他模块只管
`from .settings import ...`，避免硬编码。
"""
from pathlib import Path
import os

# DeepSound 项目根目录（…/DeepSound）
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# data 目录
DATA_SOURCES_PATH = PROJECT_ROOT / "data"

# 缓存目录 data/interim/cache
CACHE_DIR = DATA_SOURCES_PATH / "interim" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)     # 确保存在