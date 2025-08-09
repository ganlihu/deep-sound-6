"""
数据源工具
==========
负责在 data/raw/ 目录里查找数据集并列出
  1. 可用数据集名 → 路径
  2. 每个数据集下配对的 (wav, label) 文件列表
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

# 只需要 DATA_SOURCES_PATH；其他都不要 import
from .settings import DATA_SOURCES_PATH

logger = logging.getLogger(__name__)

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg"}
LABEL_EXT = {".txt", ".csv", ".lab"}

# 如果音频和标签不在同一目录，优先在这些子目录里找
LABEL_DIR_CANDIDATES = {"labels", "label", "annotation"}


# ----------------------------------------------------------------------
def list_datasets() -> Dict[str, Path]:
    """
    返回项目 data/raw/ 下所有数据集名称及其路径
    形如 {'jm2020': Path('data/raw/jm2020'), ...}
    """
    raw_root = DATA_SOURCES_PATH / "raw"
    if not raw_root.exists():
        raise FileNotFoundError(f"{raw_root} not found")

    return {p.name: p for p in raw_root.iterdir() if p.is_dir()}


# ----------------------------------------------------------------------
def _find_label_for_audio(audio_file: Path) -> Path | None:
    """
    根据音频文件位置和 stem，搜索配对的标签文件。
    搜索顺序：
        (1) 典型 labels 子目录
        (2) 与音频同目录
    """
    stem = audio_file.stem
    ds_root = audio_file.parents[1]    # 假设 audios/ 与 labels/ 同级

    # (1) labels 子目录
    for dname in LABEL_DIR_CANDIDATES:
        cand_dir = ds_root / dname
        if cand_dir.is_dir():
            for ext in LABEL_EXT:
                p = cand_dir / f"{stem}{ext}"
                if p.exists():
                    return p

    # (2) 同目录
    for p in audio_file.parent.glob(f"{stem}.*"):
        if p.suffix.lower() in LABEL_EXT:
            return p
    return None


# ----------------------------------------------------------------------
def get_files_in_dataset(ds_path: Path) -> List[Tuple[Path, Path]]:
    """
    扫描数据集目录，返回 [(wav_path, label_path), ...]
    规则：
        - 音频扩展名在 AUDIO_EXT
        - 标签文件可在 labels 子目录或音频同目录，与音频同 stem
    """
    pairs: List[Tuple[Path, Path]] = []

    audio_files = [
        f for f in ds_path.rglob("*")
        if f.is_file() and f.suffix.lower() in AUDIO_EXT
    ]

    for wav in sorted(audio_files):
        label = _find_label_for_audio(wav)
        if label is None:
            logger.warning(f"No label file for audio: {wav}")
            continue
        pairs.append((wav, label))

    if not pairs:
        logger.error(f"No valid (audio, label) pairs found in {ds_path}")
    else:
        logger.info(f"Found {len(pairs)} file pairs in {ds_path.name}")
    return pairs