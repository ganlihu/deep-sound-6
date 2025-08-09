from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
#!/usr/bin/env python
"""
quick_launch.py —— 通用启动器
定位并调用 src/experiments/deep_sound.py 里最可能的入口
"""
import importlib, inspect, sys, yaml
from pathlib import Path

# ---------------- 元信息 ----------------
MODULE    = "src.experiments.deep_sound"   # 若文件名不同，只改这一行
CFG_FILE  = Path("config.yaml")            # 全局超参
CACHE_DIR = Path("data/interim/cache")     # 数据缓存目录
# ----------------------------------------

# 载入 yaml 配置
cfg = {}
if CFG_FILE.exists():
    with CFG_FILE.open() as f:
        cfg = yaml.safe_load(f)

# 找到最新的 .pkl 缓存
latest_cache = max(CACHE_DIR.glob("*.pkl"), key=lambda p: p.stat().st_mtime, default=None)
if latest_cache:
    cfg.setdefault("data", {})["cache"] = str(latest_cache)

# 动态导入实验模块
mod = importlib.import_module(MODULE)
candidates = {}

for name, obj in inspect.getmembers(mod):
    if inspect.isfunction(obj) and name in {"run_experiment", "main", "deep_sound"}:
        candidates[name] = obj
    if inspect.isclass(obj) and name.lower().endswith("experiment"):
        for m in ("fit", "run", "train"):
            if hasattr(obj, m):
                candidates[f"{name}.{m}"] = (obj, m)

if not candidates:
    sys.exit(f"[launcher]  ❌  NO runnable entry found in {MODULE}")

print(f"[launcher]  🚀  runnable entries → {', '.join(candidates)}")

try:
    # ① 函数入口优先

    for fn in ("run_experiment", "main", "deep_sound"):

        if fn in candidates:

            sig = inspect.signature(candidates[fn])

            call_str = "(config)" if sig.parameters else "()"

            print(f"[launcher]  → calling {fn}{call_str}")

            if sig.parameters:

                sys.exit(candidates[fn](cfg))

            else:

                sys.exit(candidates[fn]())

            if sig.parameters:

                sys.exit(candidates[fn](cfg))

            else:

                sys.exit(candidates[fn]())
    exp = cls(cfg)
    sys.exit(getattr(exp, method)())
except Exception:
    print("\n[launcher]  💥  crashed — full traceback below\n")
    raise
